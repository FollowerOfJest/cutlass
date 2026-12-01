# 专题 2 · Grouped GEMM：底层是怎么实现的

> 对照 example **24** `examples/24_gemm_grouped/gemm_grouped.cu`  
> 入口：`device::GemmGrouped` / `kernel::DefaultGemmGrouped` / `kernel::gemm_grouped.h`  
> 前置：专题 1 的 `device::Gemm`（example 14：一次 launch = 一个 MNK）

---

## 状态

| 项 | 内容 |
|----|------|
| 开始 | 2026-09-15 |
| 讲法 | 放慢：先 example 宿主，再 kernel 领 group |
| 当前 | ✅ 已收束（2026-09-15） |
| 总进度 | 站 1–2 完成（v2.9 无独立 GroupScheduleMode） |

---

## 站规划

| 站 | 内容 | 状态 |
|----|------|------|
| 1 | example 24：异尺寸、指针数组、一次 launch；对照 batched 分桶 | ✅ |
| 2 | kernel：`next_tile` / `advance`；领 group 后走和专题 1 类似的 MMA+Epilogue | ✅ |

---

## 站 1 · 宿主：这不是「再 launch 一次 example 14」

### 1.1 文件头在说什么

```32:48:examples/24_gemm_grouped/gemm_grouped.cu
    This workload computes a batch of GEMM operations with distinct problem sizes. Pointers to matrices
    in Global Memory are passed to the kernel in array (also held in Global Memory). Similarly,
    leading dimensions and problem sizes are stored in arrays in GMEM.

    This differs from "Batched Array" GEMM because the size of each GEMM problem in the Grouped GEMM
    concept may be distinct.
```

和专题 1 对比：

| | example 14 单 GEMM | Batched | **Grouped（本专题）** |
|--|--|--|--|
| 尺寸 | 一个 `(M,N,K)` | 各组 **相同** MNK，只是 batch | 各组 **可以不同** MNK |
| Launch | 一次，grid = tile 网格 | 同尺寸可一次 batched；异尺寸要多次或分桶多次 | **一次** kernel，吃尺寸/指针 **数组** |
| 指针 | 四个 TensorRef | 常 stride 或 ptr 数组但形状同 | `ptr_A[i]` 各指向一块，`lda[i]` 也可不同 |

MoE 直觉：每个 expert 的 token 数不同 → 每组 GEMM 的 M（或 N）不同，正好是 Grouped，不是 Batched。

### 1.2 问题从哪来

默认 `--groups=15`，M/N/K 各随机成 `alignment*(1..256)`；也可 `--m/--n/--k` 钉死（退化成「长得像 batched」）。`bin_problems()` 按相同 `(M,N,K)` 分桶，后面 `profile_batched()` 用 **多次** `GemmUniversal` batched 当对照（分桶本身不计时）。

### 1.3 类型：还是 TensorOp，但包进 `GemmGrouped`

```1386:1408:examples/24_gemm_grouped/gemm_grouped.cu
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    half_t, ColumnMajor, ..., 8,   // A
    half_t, ColumnMajor, ..., 8,   // B
    half_t, ColumnMajor,           // C/D
    float,                         // accum
    OpClassTensorOp, Sm80,
    GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,8,16>,
    LinearCombination<half_t, 8, float, float>,
    GemmBatchedIdentityThreadblockSwizzle, 4>::GemmKernel;

  using GemmGrouped = cutlass::gemm::device::GemmGrouped<GemmKernel>;
```

和专题 1 一样有 TB/warp/MMA/`LinearCombination`/Stages=4。★ 输出是 **fp16**、累加 **fp32**（专题 1 全是 fp32）。A/B/C 列主。Swizzle 是 `GemmBatchedIdentityThreadblockSwizzle`。

`DefaultGemmGrouped` 末尾 `4` 是 stages。v2.9.1 **没有** 后来的 `GroupScheduleMode`（`kDeviceOnly` / `kHostPrecompute`），调度就是 kernel 里的 visitor。

### 1.4 工作区：一块大 buffer + 指针数组

`initialize_()`：每组按自己的 MNK 算元素个数，**首尾相接**放进 `block_A/B/C/D`；`ptr_A[i] = block_A + offset_A[i]`。尺寸、lda、指针都 `copy_from_host` 到 device。

### 1.5 Arguments 和 launch（★ grid 不是 tile 网格）

```806:819:examples/24_gemm_grouped/gemm_grouped.cu
    typename Gemm::Arguments args(
      problem_sizes_device.get(),
      problem_count(),
      threadblock_count,
      epilogue_op,
      ptr_A.get(), ptr_B.get(), ptr_C.get(), ptr_D.get(),
      lda.get(), ldb.get(), ldc.get(), ldd.get()
    );
```

`threadblock_count = sufficient()` = `SM 数 × occupancy`，**不是** `Σ ceil(M_i/128)*ceil(N_i/128)`。

```225:245:include/cutlass/gemm/device/gemm_grouped.h
    dim3 grid(params_.threadblock_count, 1, 1);
    dim3 block(GemmKernel::kThreadCount, 1, 1);
    cutlass::Kernel<GemmKernel><<<grid, block, smem_size, stream>>>(params_);
```

专题 1：一个 CTA 固定负责大矩阵的一块 128×128。  
这里：CTA 数量≈填满 GPU，**内核里再去领「第几个 group 的哪一块 tile」**。一组 GEMM 可以多个 CTA；一个 CTA 干完一块可以接下一个 group。

---

## 站 2 · CTA 怎么领「第几组的哪一块 tile」

v2.9.1 **没有**后来的 `GroupScheduleMode`（`kDeviceOnly` / `kHostPrecompute`）。调度就是 `GemmGroupedProblemVisitor`：把所有 group 的 tile **在逻辑上排成一条长队**，CTA 做 persistent loop。

### 2.1 外循环

```479:614:include/cutlass/gemm/kernel/gemm_grouped.h
    GemmGroupedProblemVisitor<...> problem_visitor(..., blockIdx.x);
    while (problem_visitor.next_tile()) {
      problem_size / problem_idx / cta_idx  // 当前组、组内第几块
      ptr_A = params.ptr_A[problem_idx];    // 换这一组的指针、lda
      mma(...); epilogue(...);              // 和专题 1 同一套
      problem_visitor.advance(gridDim.x);   // 下一项 = 当前下标 + CTA 总数
    }
```

`gridDim.x` 就是填满 GPU 的那批 CTA。每个 CTA 的 `tile_idx` 起点是 `blockIdx.x`，每次加 `gridDim.x`：CTA0 做全局第 0, N, 2N… 块，CTA1 做 1, N+1, …（N=CTA 数）。

### 2.2 `next_tile`：下标落在哪一组

每组自己的 tile 数：`ceil(M/128)*ceil(N/128)`（K 不切开，一组的 K 由这一个 CTA 在 MMA 里扫完）。

```151:175:include/cutlass/gemm/kernel/gemm_grouped.h
    if (tile_idx < tile_count_sum) return true;   // 还在当前组的前缀和里
    do {
      ++problem_idx;
      if (problem_idx >= problem_count) return false;
      tile_count_sum += ceil(M/kM)*ceil(N/kN);
    } while (tile_count_sum <= tile_idx);
```

`threadblock_index() = tile_idx - problem_tile_start` 再拆成该组内的 `(tile_m, tile_n)`。

然后 `ptr_A[problem_idx]`、extent=`problem_size`，MMA+Epilogue 和专题 1 一样；半块 tile 仍靠谓词。

### 2.3 小例子

3 组 tile 数 2+3+1=6，4 个 CTA。扁平下标 0..5：CTA0 做 0→4；CTA1 做 1→5。

4+8 块、6 个 CTA：组0 下标 0–3，组1 为 4–11。`advance` 只加 `tile_idx`；落到哪一组靠下次 `next_tile` 前缀和。Launch：`grid(threadblock_count,1,1)`，只用 `blockIdx.x`。

### 2.4 领到一块之后

`cta_idx` → offset `( /grid_n *128, %grid_n *128)`。换 `ptr_A[problem_idx]`，`ceil(K/32)` 圈 MMA。persistent 所以 MMA 前 `__syncthreads`。example 24 列主 C → `kInternalTranspose`，swap(M,N)+交换 A/B。

数据：launch 前各组 payload 已在 GPU（本例 device 上随机填，紧凑 `packed`，不 pad 到 128）。半块 tile 靠谓词。

---

## 专题 2 收束（2026-09-15）

**在算什么：** 很多份 **互不依赖**、MNK **可以不同** 的 GEMM；尺寸/lda/指针数组在 GMEM；**一次** `<<<grid,block>>>`。默认 15 组（`--groups`）。不是 batched（batched 要求形状相同）。

**为啥不组组 launch：** launch 开销 + 小 GEMM 填不满 SM。该多次 launch 的情况：组很少且每组已经很大。

**调度思路：**

```text
总活 = Σ ceil(Mi/128)×ceil(Ni/128)   // 只切输出 M×N；K 在 CTA 内扫完
CTA 数 = SM × occupancy              // 铺满 GPU；occupancy 不一定是 2
grid = (threadblock_count, 1, 1)     // 只用 blockIdx.x / gridDim.x

每个 CTA：tile_idx = blockIdx.x, +N, +2N, …
  next_tile：用前缀和判断落在哪一组、组内第几块
  换 ptr_A[i] → 专题 1 同款 MmaMultistage + Epilogue
```

同一波 CTA 可以分别在 problem 0/1/2 上。块数 < CTA 数则多余 CTA 退出；块数更多则 persistent 再领。

**和用户对齐过的理解：** 对；须用 **ceil**；不是「看有几个 problem 选组号」，而是全局块号对前缀和。

**场景：** MoE（每 expert token 数不同）、变长/ragged batch、推荐多塔小 MLP。大 Dense Linear 用单 GEMM；同尺寸多份用 Batched。组之间若有依赖（后一组要用前一组输出）不能塞进这一个 kernel 里当独立问题扫。

下一专题：3 Softmax（example 35）。

---