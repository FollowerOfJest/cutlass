# 专题 1 · 完整 GEMM：CUTLASS 一层层封装如何调到最底层

> 主入口：example **14** `device::Gemm`（Ampere TF32 TensorOp，路径干净）  
> 可选对照：07 Volta、19 TensorOp canonical  
> 仓库：CUTLASS **v2.9.1** / 分支 `cutlass_v2`

---

## 状态

| 项 | 内容 |
|----|------|
| 开始 | 2026-09-14 |
| 讲法 | **放慢**：从 example 源文件从头看，一层一层往下，每小段停下来互动 |
| 当前 | ✅ 已收束（2026-09-15） |
| 总进度 | 站 1–6 完成 |

---

## 调用链总图（本专题要画清的）

```
example 14  (ampere_tf32_tensorop_gemm.cu)
  → cutlass::gemm::device::Gemm          // 宿主：Arguments → Params → cuda launch
    → cutlass::Kernel<GemmKernel>        // device_kernel.h 薄包装
      → kernel::Gemm                     // 一个 CTA：领 tile → MMA → Epilogue
        → threadblock::DefaultMma / MmaMultistage
          → warp::MmaTensorOp / DefaultMmaTensorOp
            → arch::Mma  (mma.sync / TF32)
        → epilogue::threadblock::* → thread::LinearCombination
```

---

## 站规划

| 站 | 内容 | 状态 |
|----|------|------|
| 1 | example 14 类型拼装 + `device::Gemm` 宿主路径（Arguments / initialize / launch） | ✅ |
| 2 | `kernel::DefaultGemm` 如何拼 Mma+Epilogue；`kernel::Gemm::operator()` 骨架 | ✅ |
| 3 | threadblock MMA（multistage / cp.async，example 14 的 Stages=4） | ✅ |
| 4 | warp TensorOp MMA | ✅ |
| 5 | `arch::Mma` / `mma_sm80.h`（需要时 PTX） | ✅ |
| 6 | epilogue：smem 换布局 + `acc2smem` + `LinearCombination` + 谓词写 D | ✅ |

---

## 站 1 · 宿主：从 example 14 到 `cudaLaunch`

### 1.1 这层负责什么

`device::Gemm` 源文件自己写了三件事（`include/cutlass/gemm/device/gemm.h` 注释）：

1. **编译期**：把数据类型、tile、架构标签映射成具体 kernel 类型 `GemmKernel`
2. **运行期**：把逻辑 `Arguments` 编成 kernel 的 `Params`
3. **运行期**：`<<<grid, block, smem>>>` 真正 launch

应用代码几乎只跟这一层说话；threadblock / warp / arch 都藏在 `DefaultGemm` 里。

### 1.2 example 14 选了什么类型

主文件：`examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu`

- 元素：A/B/C/D 都是 `float`，累加也是 `float`；Ampere 上 Tensor Core 走 **TF32**（`mma_sm80.h`），fp32 进来核内转，宿主不必先转 tf32。
- Layout：A **RowMajor**，B **ColumnMajor**，C/D **RowMajor**（kernel 层 epilogue 要求 C 为 RM 或 Affine2）。
- `OpClassTensorOp` + `Sm80`
- Tile：
  - Threadblock `128×128×16`
  - Warp `64×64×16` → CTA 内 **2×2 = 4 warp = 128 线程**
  - MMA 指令 `16×8×8`
- Epilogue：`LinearCombination`，向量宽 `128/sizeof_bits(float) = 4`
- `NumStages = 4`：Ampere `cp.async` 多级流水（站 3 细讲）
- Swizzle：`GemmIdentityThreadblockSwizzle<>`（按 M/N 简单切 tile，K 维 = split-K slices）

`using Gemm = cutlass::gemm::device::Gemm<...>` 把上面全部塞进设备层模板。

### 1.3 运行期调用顺序（example）

`run()` 里：

1. 填 `Gemm::Arguments`：`problem_size`、A/B/C/D 的 `device_ref()`、`{alpha,beta}`、`split_k_slices=1`
2. `Gemm::get_workspace_size`（本配置 SplitKSerial=false 且 slices=1，workspace 为 0）
3. `gemm_op.can_implement(arguments)` → 转到 `GemmKernel::can_implement` 查对齐
4. `gemm_op.initialize(arguments, workspace)`
5. 循环里 `gemm_op()` → `run()` launch

### 1.4 `device::Gemm` 如何接到 kernel

`GemmKernel` 不是手写的，而是：

```text
kernel::DefaultGemm<...>::GemmKernel
```

对 example 14（TensorOp + Sm80）特化里，它等于：

```text
kernel::Gemm<Mma, Epilogue, ThreadblockSwizzle, SplitKSerial>
```

其中 `Mma` 来自 `threadblock::DefaultMma<..., Sm80, Stages, ...>::ThreadblockMma`，`Epilogue` 来自 `DefaultEpilogueTensorOp`。

`initialize`：用 Identity swizzle 的 `get_tiled_shape` 得到 **tile 网格**  
`ceil(M/128) × ceil(N/128) × split_k_slices`，再填 `GemmKernel::Params`。

`run`：

- `grid = swizzle.get_grid_shape(grid_tiled_shape)`
- `block = (GemmKernel::kThreadCount, 1, 1)`，而 `kThreadCount = 32 * WarpCount`
- 动态 smem：`sizeof(GemmKernel::SharedStorage)`；≥48KB 时 `cudaFuncSetAttribute`
- `cutlass::Kernel<GemmKernel><<<...>>>(params_)`

`cutlass::Kernel`（`device_kernel.h`）只做：动态 smem 转成 `SharedStorage`，然后 `Operator op; op(params, shared_storage)`。

### 1.5 本站要点

- **Arguments（逻辑）≠ Params（给 kernel 的预计算状态）**：指针、layout params、`grid_tiled_shape`、`gemm_k_size`、semaphore 等都在 initialize 时算好。
- example 14 的 `gemm_op()` 无参重载 = 只用已 initialize 的 `params_` 再 launch，适合同一问题反复计时。
- 列主序输出会走 `device::Gemm` 的偏特化：交换 A/B、转置问题尺寸（站 2 若碰到再提）。本例 C 是 RM，走主模板。

---

## 站 2–5 摘要（会话中已过，不重讲）

- **站 2**：`kernel::Gemm` 领 tile → `mma(...)` → `epilogue(...)`。example 14 无 split-K。
- **站 3**：`MmaMultistage`，`kStages=4`，`cp.async` 流水；寄存器双缓冲；`transform` 把 fp32 打成 tf32。
- **站 4–5**：warp 循环 4×8 次 `arch::Mma` → `mma.sync.m16n8k8.row.col.f32.tf32.tf32.f32`。每线程 fragment：A 4 tf32、B 2 tf32、C 4 f32。`row.col` / `LayoutC=RowMajor` 是逻辑布局，**不是**「4 个寄存器 = 一行连续 4 个数」。

---

## 站 6 · Epilogue（`epilogue.h`）

### 6.1 最终干什么

把寄存器里的 \(AB\) 写成全局 **D**：\(D=\alpha\cdot AB+\beta\cdot C\)。本例默认 \(\beta=0\)，不读 C。

Shared **不是**结果存放处：和 MMA 那 ~64KB A/B 是 **union**，主循环结束后改用 ~17KB **条带** 做布局转换，方便 128bit 向量写 GMEM。

### 6.2 为什么寄存器不能直接当行主序写出去

一次 `m16n8k8`：线程 0 的 4 个 f32 是 `(0,0)(0,1)` 和 `(8,0)(8,1)`，不是 `D[0,0..3]`。一行上连续 4 个 float 分属两个线程，凑不齐 `st.global.v4.f32`。

### 6.3 入口：β=0 走 `compute_source_not_needed_`

```195:200:include/cutlass/epilogue/threadblock/epilogue.h
    if (!output_op.is_source_needed()) {
      compute_source_not_needed_(output_op, destination_iterator, accumulators);  
    }
    else {
      compute_source_needed_(output_op, destination_iterator, accumulators, source_iterator);
    }
```

### 6.4 外循环：一次一条带

`OutputTileIterator::kIterations` 次（步长 `kFragmentsPerIteration`，本配置通常为 1）。每次：

1. `__syncthreads`
2. `acc2smem_...::push`：当前条带的累加器 → smem（**MMA 布局写进去**）
3. `__syncthreads`
4. `shared_load_iterator_.load`：按 **输出对齐** 再读回来（这时一个线程手里才是连续几个 D 元素）
5. `apply_output_operator_source_not_needed_`：`LinearCombination`，\(\alpha\times acc\)
6. `destination_iterator.store`：写全局 D

```269:330:include/cutlass/epilogue/threadblock/epilogue.h
    for (int iter = 0; iter < OutputTileIterator::kIterations; iter += Base::kFragmentsPerIteration) {
      __syncthreads();
      acc2smem_source_not_needed<...>::push(iter, accum_fragment_iterator, this->warp_tile_iterator_);
      __syncthreads();
      shared_load_iterator_.load(aligned_accum_fragment[0]);
      apply_output_operator_source_not_needed_(...);
      destination_iterator.store(output_fragment);
      ++destination_iterator;
    }
```

### 6.5 `acc2smem` 在干什么（编译期选第 `iter` 条）

累加器 fragment iterator **不能**随便 `accum[iter]` 下标取。`push` 用 `index_sequence` 展开成：

「若 `pos == 第 Seq 条`，则从起点 `++` 恰好 `Seq` 次，`load` 这一片，`warp_tile_iterator.store` 进 smem」。

```237:246:include/cutlass/epilogue/threadblock/epilogue.h
    static void push(size_t pos, AccumulatorFragmentIterator const &iterator_begin,
                     WarpTileIterator &warp_tile_iterator) {
      int dummy[] = {
          (pos == (Seq * Base::kFragmentsPerIteration)) &&
          (helper<Seq * Base::kFragmentsPerIteration>(iterator_begin, warp_tile_iterator), 0)...};
```

`helper`：空转 `Advance` 步，再 `load` + `store`。每次都从 **iterator 起点** 走，好让 NVCC 完全展开；不要当成运行期真的 O(n²) 热路径去抠。

本例 `kPartitionsK==1`，没有 smem 上再把 K 切片加起来那一步。

### 6.6 谁调用 `LinearCombination`

`apply_output_operator_source_not_needed_` 把 smem 读回的 fragment 按 `kElementsPerAccess`（本例 **4 个 float**）切开，每次 `output_op(acc_vec)`。需要 C 时走另一个 helper，变成 `output_op(acc_vec, c_vec)`。

### 6.7 `LinearCombination`（`epilogue/thread/linear_combination.h`）

公式（文件头注释）：\(D = \alpha\cdot\mathrm{accum} + \beta\cdot\mathrm{source}\)。`source` 就是全局 C。example 14：

```200:207:examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,  // = 4
    ElementAccumulator,
    ElementComputeEpilogue>;
```

`Count=4` 与 128bit 写 D 对齐。`Scale` 默认 `ScaleType::Default`。命令行默认 `alpha=1`、`beta=0`（`beta()` 零初始化）。

**`is_source_needed()`**：`Default` 时看运行期 `beta_ != 0`。为 0 则整段 epilogue 不 load C。`OnlyAlphaScaling` 编译期永不读 C；`NoBetaScaling` 表示 \(D=\alpha\cdot\mathrm{accum}+C\)（β 固定为 1 的语义）。

两个 `operator()`：有 C 的先 `β*C` 再 `α*accum + 那项`；无 C 的只做 `α*accum`。中间可经 `NumericArrayConverter`（本例 accum/output/compute 都是 float，等于直通）。

`set_k_partition`：串行 split-K 里非第 0 片把 `beta_` 改成 1，把已写入的 D 当 source 做累加。example 14 不用。

支线（非主航道）：int8 写出用 `FastLinearCombinationClamp` + `FastNumericArrayConverter`（`numeric_conversion.h`）。本例 D 是 float，不走那条。

### 6.8 写回全局：`PredicatedTileIterator`

`kernel::Gemm` 用问题尺寸 `M×N` 和本 CTA 的 `threadblock_offset` 构造 `iterator_D` / `iterator_C`，再 `epilogue(..., iterator_D, accumulators, iterator_C)`。`destination_iterator.store` 就是这里。

构造时：线程在 tile 内的起点 = `ThreadMap::initial_offset(thread_idx) + threadblock_offset`。列方向谓词算一次：`col + Δ*c < N`。行是否越界在每次 store 里用 `row_guard` 查（`++` 会往下走）。指针按行主序：`row * stride + col * sizeof(AccessType)/kElementsPerAccess`。本例 `ScatterD=false`。

`store`：把 fragment 看成 `AccessType`（本例 4 个对齐 float = 128bit）。对每个 (cluster, group, row, column)：

```text
guard = (这一行 < M) && mask_.predicates[column]
arch::global_store<AccessType>(..., guard)
```

`guard==false` 时谓词 store 不写，避免 CTA 128×128 伸出问题矩阵。`++destination_iterator` 换下一条带，对应 epilogue 外循环的 `kIterations`。

---

## 专题 1 收束（2026-09-15）

example 14：fp32 A/B/C/D，TensorOp Sm80，TB `128×128×16`，warp `64×64×16`，MMA `16×8×8`，Stages=4，Identity swizzle，`LinearCombination`，默认 β=0。

```
example 14
  → device::Gemm（Arguments → Params → <<<grid,128,smem>>>）
    → Kernel<> → kernel::Gemm
      → MmaMultistage（cp.async 四级；fp32→tf32；寄存器双缓冲）
        → warp::MmaTensorOp → arch::Mma m16n8k8 f32.tf32
      → Epilogue：accum→smem 换布局 → ×α → PredicatedTileIterator 写 D
```

SharedStorage 是 **union**：主循环 ~64KB A/B，epilogue ~17KB 条带，时间上复用。  
主循环结束后结果在寄存器；smem 只为把 MMA 碎片排成可向量化的行主写。  
本例无 split-K、无 Gather/Scatter。

以后还会反复用到：

1. 分层是 **编译期** 拼出来的（`DefaultGemm` → `DefaultMma` / `DefaultEpilogueTensorOp`）。
2. 三种类型可以不同：进 MMA（本例 tf32）、累加（fp32）、写出（本例仍 fp32）。
3. 主循环 smem 藏 A/B；结果在寄存器。`row.col` / `LayoutC=RowMajor` 不是「4 个寄存器已经是一行连续 4 个数」。
4. β=0 整段不读 C。

下一专题：2 Grouped GEMM（example 24）。

---

## 追问精读（会话里问得比较细的点）

### Q1 · Epilogue 是不是把结果写进 smem 就完了？

不是。最终目的是写 **全局 D**。smem 只是中转：MMA 碎片布局 → 按行对齐 → 向量化 `store`。不是把整块 128×128 常驻 smem。

### Q2 · CUDA 对 b32 结果不也是行主序吗？为啥还要 shuffle？

`mma.sync.m16n8k8.row.col` 的 `row.col` 和 `LayoutC=RowMajor` 是 **逻辑矩阵** 方向（A 行主、B 列主喂给 Tensor Core）。每线程 4 个 f32 **不是** `D[row, col:col+4]`。

CUTLASS 映射（`MmaTensorOpAccumulatorTileIterator`）：`kElementsPerAccess = kN/4 = 2`，`quad = lane>>2`。线程 0：`(0,0)(0,1)` 和 `(8,0)(8,1)`。第 0 行 8 个数拆在 T0–T3，每人只有连续 **2** 个 float。要 `st.global.v4.f32` 必须跨线程凑齐，故进 epilogue smem。

### Q3 · `LinearCombination` 一般什么时候用？是全连接最后加一个数吗？

几乎 **每次 GEMM 都会用**，就是 BLAS \(D=\alpha AB+\beta C\)，不是少见插件。

| 设定 | 含义 |
|------|------|
| α=1, β=0 | 覆盖写 D（example 14 默认） |
| α=1, β=1 | 残差：整块 \(D=AB+C\)（C 与 D 同形状） |
| α≠1 | 缩放 |

全连接 **bias 向量**（按通道广播）是另一类 functor（如 `LinearCombinationBiasRelu`），不是这里的 `source`。`source` 是同形状的 C 矩阵。

### Q4 · 32bit 累加再写成 8/16bit，代码在哪？

同一套 epilogue，换模板：`ElementAccumulator` 宽、`ElementOutput` 窄。转换在 functor 末尾 `NumericArrayConverter` / `FastNumericArrayConverter`。

- **fp16 写出**：`LinearCombination<half_t, 8, float, float>`，见 `test/unit/gemm/device/gemm_f16n_f16n_f16t_tensor_op_f32_sm80.cu`。
- **int8 写出**：`FastLinearCombinationClamp` 或 `LinearCombinationClamp`，见 `gemm_s8t_s8n_s8t_tensor_op_s32_sm75.cu`。example **08** 是 int8 输入但 D 仍是 int32，不是压成 8bit。

流水：宽类型累加 →（float 上 ×α）→ 可选 clamp → convert 成 ElementOutput → 写 D。

### Q5 · int8 的 clamp / convert，以及为何用 min/max 而不是 sat 指令

测试走 `FastLinearCombinationClamp`：`ElementAccumulator=int`，`ElementCompute=float`，`Count=16`。注释：signed int8 建议 **K≤256**（累加要能精确进 fp32 尾数，且魔法转换要求 \(|n|<2^{22}\)）。

β=0 路径：

1. **int32→float**：见 Q6 特化 A（整数加 `0x4B400000`）。
2. **×α**，然后在 **float** 里 clamp：`kClamp=128`，收到 **[-128, 127]**。
3. **float→int8 打包**：见 Q6 特化 B（**浮点加** `12582912.0f`，再 bitcast、`__byte_perm`）。

为何不用 `cvt.rni.sat.s8.f32`：Fast 的 convert **没有 sat**（假定已在范围内）。`min/max` 是给这条廉价路径擦屁股。普通 `LinearCombinationClamp<..., int, float>` 则是 float 算完 → `__float2int_rn` → `cvt.pack.sat.s8.s32`，饱和在指令里，不必先 fmin/fmax。

### Q6 · `FastNumericArrayConverter` 从头

文件：`include/cutlass/numeric_conversion.h`。前提：源数据在「中心范围」。`Round` 在快路径特化里基本不用，舍入靠 IEEE 加法 RN。

**主模板**：无特化则退回 `NumericArrayConverter`。

**特化 A · `Array<int>`→`Array<float>`**（约 1444 行）—— **整数加法**：

```text
tmp = n + 0x4B400000;          // 0x4B400000 的比特 = float 12582912 = 1.5×2^23
result = bitcast_f32(tmp) - 12582912.0f
```

要求 \(|n|<2^{22}\)，加完仍停在指数=23、ULP=1 那一档。

**特化 B · 4 个 float→4 个 int8**（约 1469 行）—— **浮点加法**（不要和 A 搞混）：

```text
tmp_f = a_i + 12582912.0f;     // 浮点加；非整数会 RN 成整数
result[i] = bitcast_i32(tmp_f)
```

若 `a_i` 已是 [-128,127] 内的整数 \(n\)，比特恒等于 `0x4B400000+n`，**最低字节就是 int8(n)**。`0x4B400000+n` 是恒等式，不是 1469 行做的操作。

然后 `__byte_perm` 抽低字节。源字节：byte0–3 来自第一参数，byte4–7 来自第二参数；selector 半字节从低到高选输出四字节。

- `0x40` → 半字节 `0,4,0,0`：低 16 位 = `(b0,b1)` 或 `(b2,b3)`。
- `0x5410` → `0,1,4,5`：一个 uint32 小端为 `{b0,b1,b2,b3}`，即 bits[7:0]=int8(a0) … bits[31:24]=int8(a3)。例如四个 int8 为 1,2,3,4 则 word=`0x04030201`。

**特化 C**：N 必须是 4 的倍数；Count=16 则特化 B 跑 4 次。

### Q7 · Gather / Scatter（从谓词写 D 想起的支线；专题 4 另有日志）

本质：逻辑下标的跨步维改成 `indices[logical]`。公式：`offset = contiguous_offset + indices[strided_offset]*stride`。MMA 仍当 dense tile。

- **GatherA/B**：`PredicatedTileAccessIterator::get()`。example 36 列主 A：gather **列/K**，`A[m, indices[k_logic]]`。行主 A：gather **行/M**，逻辑行 = `block_m*kM + thread map + iteration_strided`，物理行 = `indices[logical_row]`，K 仍连续。
- **ScatterD**：epilogue iterator 构造时基址不加 `row*stride`，store 时加 `indices_[logical_row]*stride`。

网络场景：大词表按 id 取权重、MoE 选 token 行、采样注意力、`weight[index]`；普通 Dense Linear 不用。example 36 假定 index 唯一、无原子加。example 14 的 `ScatterD=false`。细 log 见 `04_Example36_GatherScatter.md`。

下一专题：2 Grouped GEMM（example 24）。
