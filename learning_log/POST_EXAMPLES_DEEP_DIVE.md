# CUTLASS 深挖待办（examples 全部看完之后）

> 与 `LEARNING_LOG.md` 分开：那边跟 examples 进度；这边记 **学完编号路线后的专题深挖**。  
> 建于：2026-07-28 · 专题 1–8 已登记

---

## 状态

| 前置条件 | 内容 |
|----------|------|
| 何时开始 | **examples 按约定路径全部过完之后**，并按需补完理论（尤其 Attention / Flash），再认真回访各专题 |
| 当前 | **专题 5 进行中**（站 1–5 已讲，细节待定）；1–4 已收 |
| 用户约定 | 每专题单独一份日志：`learning_log/01_…` … `08_…`；本文件仍是总清单 |

---

## 专题清单

### 1. 完整 GEMM：CUTLASS 一层层封装如何调到最底层 ★

**目标：** 选一个已经熟悉的高层入口（例如 `device::Gemm` / `GemmUniversal`），顺着模板实例化把调用链画清：

```
应用 / example
  → cutlass::gemm::device::Gemm（或 GemmUniversal）
    → gemm::kernel::DefaultGemm* / 内核入口
      → threadblock::Mma*（含 multistage / cp_async 等）
        → warp::Mma* / DefaultMmaTensorOp
          → arch::Mma（mma.sync / PTX 或内建）
      → epilogue::threadblock::* → thread::LinearCombination*
```

**建议做法（届时）：**

- 以 **07 或 14** 的 `device::Gemm` 为主线（已学、路径干净）  
- 可选对照：**19 TensorOp canonical**（已经露出 warp 层）  
- 产出：一张调用/类型层次图 + 每个层次「负责什么」的短注  
- 需要时下钻到 `include/cutlass/arch/mma_*.h` 与 PTX

**日志：** [`01_full_gemm_stack.md`](01_full_gemm_stack.md)

**状态：** ✅ 已收（2026-09-15）

---

### 2. Grouped GEMM：底层是怎么实现的 ★

**目标：** 在 example **24** 已建立「异尺寸、一次 launch、尺寸/指针数组」直觉之后，深挖 **Grouped GEMM 内核内部** 怎么干活，例如：

- `device::GemmGrouped` / `kernel::DefaultGemmGrouped` / `gemm_grouped.h` 里 CTA 如何领 group、领 tile  
- `GroupScheduleMode`（`kDeviceOnly` vs `kHostPrecompute`）在设备侧分别怎么调度  
- 一个 CTA 如何读 `problem_sizes` / `ptr_A[]` / `lda[]`，再落到和普通 GEMM 类似的 threadblock MMA  
- 与「分桶 Batched / 多次 launch」在实现上差在哪（不只是 API 对比）

**建议入口（届时）：**

- `include/cutlass/gemm/device/gemm_grouped.h`  
- `include/cutlass/gemm/kernel/gemm_grouped.h`、`default_gemm_grouped.h`  
- 对照 example 24 的 `Arguments` 与 `Gemm::sufficient` / `sort_problems`

**状态：** ✅ 已收（2026-09-15；v2.9 visitor 调度，无 GroupScheduleMode）

---

### 3. Example 35 Softmax：底层到底怎么实现的 ★★

**背景：** example **35**（`gemm_softmax`）表面已学完——三阶段流水、Epilogue Visitor、Norm/Sum partial 槽。学完全部 examples 之后要 **回来把 Softmax 这条链挖到底**（用户 2026-07-28 明确要求）。

**目标：** 弄清「行 Softmax」在设备上逐步怎么算，而不只是 API / 三 kernel 名字：

1. **`EpilogueVisitorSoftmax`**（`include/cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h`）  
   - 写 \(D\) 时如何维护 `accum_max_` / `accum_sum_`  
   - warp 内 `warp_reduce_max_` / `warp_reduce_sum_`  
   - 行内 max 更新时的 `updater = exp(M_old - M_new)` 数值稳定技巧  
   - partial 结果如何写到 `ptr_Max` / `ptr_Sum`（按 CTA 列块）

2. **`ApplySoftmaxFinalReduction`**（`include/cutlass/reduction/kernel/reduce_softmax_final.h`）  
   - 如何把 `block_num × M` 的 partial 收成最终每行 max / inv_sum

3. **`ApplySoftmax`**（example 内 `gemm_with_softmax.h` 的 `kernel::ApplySoftmax`）  
   - `exp(D - N) * inv_sum` 的向量化路径、`ApplyShape` 如何切线程

4. **编排：** `GemmWithEpilogueVisitor` 如何把 visitor 挂进 epilogue；`GemmSoftmax::run()` 三次 launch 的依赖与缓冲布局

**建议入口（届时）：**

- 复习：`examples/35_gemm_softmax/gemm_with_softmax.h`、`gemm_with_epilogue_visitor.h`  
- 深挖：`epilogue_visitor_with_softmax.h` → `reduce_softmax_final.h` → `ApplySoftmax::operator()`  
- 可选对照：之后若学过 **41 FMHA**，对比「三 kernel Softmax」vs attention 内核内 online softmax

**状态：** ✅ 已收（2026-12-01）。本仓库是 **两次** launch：`EpilogueVisitorBiasMax` 用 `atomicMax` 收行 max，`ApplySoftmax` 再算 sum 并写 softmax。不是清单草稿里的三 kernel / online softmax。细节与追问见 `03_Example35_Softmax.md`。

---

### 4. Example 36 Gather / Scatter：底层怎么实现 ★★

**背景：** example **36**（`gather_scatter_fusion`）表面已学完——`GemmUniversal` 三个编译期 bool、`index_size` vs 物理 \(N\)、Arguments 末尾三个 index 指针。学完全部 examples 之后要 **回来挖 Gather/Scatter 在迭代器与 epilogue 里怎么算地址**（用户 2026-07-28 明确要求）。

**目标：** 弄清「按 indices 间接寻址」如何嵌进同一 GEMM，而不只是 API 开关：

1. **模板开关如何传到 MMA / Epilogue**  
   - `device::GemmUniversal` 的 `GatherA` / `GatherB` / `ScatterD`  
   - → `kernel::DefaultGemmUniversal` / `default_mma.h` 等如何把 bool 传给 tile iterator  
   - Scatter 如何传到 epilogue 的 output iterator

2. **Gather 读路径**  
   - Predicated / gather 版 `PredicatedTileAccessIterator`（或等价迭代器）如何：`logical (m,k)/(k,n)` → `indices[j]` → 全局地址  
   - 为何 CM 选列 / RM 选行更容易保住 alignment；非法 layout 组合卡在哪一层

3. **Scatter 写路径**  
   - epilogue 写 \(D\)（及读 \(C\)）时如何用 `ptr_scatter_D_indices` 改列/行下标  
   - 与 Gather 共用同一 indices 向量时的约定（例 36：GatherB + ScatterD 同指针）

4. **对照**  
   - 朴素「先 gather 拷贝 → GEMM → scatter 拷贝」与融合路径在访存/寄存器上的差别  
   - 可选：和 **24 Grouped**（多 problem）对比——索引间接寻址 ≠ 多 group 调度

**建议入口（届时）：**

- 复习：`examples/36_gather_scatter_fusion/gather_scatter_fusion.cu`  
- `include/cutlass/gemm/device/gemm_universal.h`  
- `include/cutlass/gemm/threadblock/default_mma.h`（`GatherA`/`GatherB`）  
- 搜 `Gather` / `Scatter` / `ptr_gather_*` / `ptr_scatter_D_indices` 相关 iterator、epilogue tile iterator  
- 对照例 36 的 `Arguments` 三个 index 指针与 `problem_size_real`

**状态：** ✅ 已收（2026-12-01）。Gather 是线程用 `indices[]` 算地址后走 `cp.async.cg.shared.global`；Scatter 是 epilogue 用 `indices[logical_row]*stride` 算地址后 `st.global`。用途与公式见 `04_Example36_GatherScatter.md`。

---

### 5. Example 37 GEMM + LayerNorm + GEMM：底层深挖 ★★★

**背景：** example **37**（`gemm_layernorm_gemm_fusion`）主线已学完——三阶段流水、Visitor partial、Mean/Var 打包成 `inv_std` / `-μ·inv_std`、γ/β、与 Softmax 例对照。用户要求 **后续认真深看**（2026-07-29），尤其 LLM/Transformer 相关。

**目标：** 在表面「GEMM0 → reduce → GEMM1」之上，把两条融合路径挖到底：

1. **`EpilogueVisitorLayerNorm`**（example 内 `gemm_with_layernorm.h`）  
   - `visit` / `end_row`：sum、sumsq、`inv_scalar`、warp `__shfl_xor`  
   - partial 写到 `ptr_Variance` / `ptr_Mean` 的下标与 `block_num` 布局  
   - `kIsShiftedVariance` / `ptr_Shifted_K` 路径  
   - `kInternalTranspose`：CM 输出时如何仍按 RM 归约语义写

2. **`ApplyFinalReduction`**  
   - 跨 CTA 合并 partial → 就地写成 `variance=rsqrt(...)`、`mean=-mean*variance`  
   - 与 host reference「两遍法」的数值差从哪来

3. **`device::GemmLayernormMainloopFusion`**（重点 ★）  
   - `default_gemm_layernorm_mainloop_fusion.h` / 相关 threadblock MMA  
   - 加载 \(C_0\)（作 A 或 B）时如何读 Mean/Var/γ/β 做 elementwise  
   - 与「先写 LN 矩阵再普通 GEMM」在寄存器/smem/带宽上的差别  
   - `ElementScaleBias`、layout、与 `problem_size1` 的对应

4. **编排与对照**  
   - `GemmLayernorm::run()` 三次 launch 依赖  
   - 对照 **35 Softmax**（第三段独立 apply vs 本例第三段 mainloop fusion）  
   - 可选对照：`tools/util/.../device_layernorm.h` 独立 LN；之后 **41 FMHA** 里的归一化/缩放

**建议入口（届时）：**

- 复习：`examples/37_gemm_layernorm_gemm_fusion/gemm_layernorm.cu`、`gemm_with_layernorm.h`、`gemm_with_epilogue_visitor.h`  
- `include/cutlass/gemm/device/gemm_layernorm_mainloop_fusion.h`  
- `include/cutlass/gemm/kernel/default_gemm_layernorm_mainloop_fusion.h`（及 threadblock 实现）  
- Visitor / `ApplyFinalReduction` 仍在 example 的 `gemm_with_layernorm.h`

**状态：** 🔄 进行中（2026-12-01）。三炮结构、第一炮统计量槽、第二炮 `ApplyFinalReduction`、第三炮 `LayernormScaleBiasTransform` 融合点已记入 `05_Example37_LayerNorm.md`；线程映射与数值细节未细看。

---

### 6. Example 41 FMHA：Fused Multi-Head Attention 深挖 ★★★★

**背景：** example **41**（`fused_multi_head_attention`）站 1 只扫了算法直觉（FlashAttention 族、online softmax、`si` 在 smem、对照 35）。**偏复杂**；用户 2026-07-29 决定先补相关知识，再回来系统深看。站 2/3（`AttentionKernel` 主循环、Params/causal/变长）**尚未讲**。

**回访前建议补的知识（非代码）：**

- 标准 MHA：\(O=\mathrm{softmax}(QK^{T}/\sqrt{d})V\)，多头 / causal mask  
- **Online softmax**（running max `m`、running sum `s`，新块到来时 rescale 已有输出）  
- FlashAttention /「Self-Attention Does Not Need \(O(n^2)\) Memory」：为何不物化全 attention 矩阵  
- （可选）xFormers FMHA 概念，与本例同源

**目标（回来之后）：** 把 fixed_seqlen 前向内核走通，再视需要看 variable：

1. **`AttentionKernel`（`kernel_forward.h`）主循环**  
   - 第一段 GEMM：\(Q\cdot K^{T}\)（带 scale）→ epilogue 写出 **`si` 到 smem**  
   - 更新 `mi` / `m_prime` / `s_prime`；`O *= exp(m_prime - mi)`（见 `epilogue_rescale_output.h`、`attention_scaling_coefs_updater.h`）  
   - 第二段 GEMM：**从 smem 读 `si`** × \(V\)（`mma_from_smem.h`）累加 `accum_o`  
   - `head_size_v <= 128` 时 \(O\) 寄存器累加 vs 更大时走全局

2. **并行与问题描述**  
   - 如何按 batch × heads × query tile 切 CTA  
   - `Options` / Params：`seq_length` vs `seq_length_kv`、`causal`  
   - fixed_seqlen vs `fused_multihead_attention_variable_seqlen.cu` / `fmha_grouped*`

3. **与已学例子对照**  
   - **35**：完整 Softmax 矩阵 + 三 kernel vs 本例内核内 online softmax  
   - **37**：融合是「GEMM+LN+GEMM」编排 vs 本例「单 kernel 双 GEMM + smem 桥」  
   - 深挖专题 3（Softmax 底层）可与本专题交叉看

**建议入口（届时）：**

- 复习站 1：`fused_multihead_attention_fixed_seqlen.cu` 文件头伪代码  
- 主线：`kernel_forward.h` → `AttentionKernel::attention_kernel` 主循环  
- `epilogue_rescale_output.h`、`mma_from_smem.h`、`attention_scaling_coefs_updater.h`  
- 变长：`fmha_grouped.h`、`variable_seqlen.cu`

**状态：** ⬜ 暂停/延后（站 1 已扫；**全部 examples 过完 + 补理论后再认真回访**；勿提前开干）

---

### 7. Example 45 Dual-GEMM：双路 GEMM + SiLU×Mul 融合 ★★★

**背景：** example **45**（`dual_gemm`）站 1 已扫——共享 \(X\) 的 \(D0=X@B0\)、\(D1=X@B1\)，再 \(D2=\mathrm{SiLU}(D0)\odot D1\)（SwiGLU / gated FFN 前半）；`kStoreD0/D1` 可选不落全局。用户 2026-07-29 要求 **登记 deep dive，后续再认真看**；站 2/3（`DualGemm` 类型拼装、DualMma/DualEpilogue、non-fused 对照）**尚未讲**。

**目标（回来之后）：**

1. **`device::DualGemm` / `kernel::DualGemm`**（example 内 `device/`、`kernel/`）  
   - 如何共用对 \(X\)（A）的加载、两套对 \(B0/B1\) 的 MMA（`DualMma` / `dual_mma_multistage.h`）  
   - `Epilogue0` / `Epilogue1` / `Epilogue2`（`LeftSiLUAndMul`）如何接到 `DualEpilogue`  
   - `kStoreD0` / `kStoreD1`：中间结果是否写 gmem；与 split-K 约束

2. **线程级算子**  
   - `thread/left_silu_and_mul.h`：`SiLU(lhs)*rhs`  
   - 与 `LinearCombination` bias（`NoBetaScaling`）的组合顺序

3. **对照**  
   - `NonFusedDualGemmRun`：两次 `device::Gemm` + 宿主侧逐元 vs 单核融合的带宽差  
   - 和大模型 FFN：`W_gate` / `W_up` / 再 `W_down`（本例不含 down 投影）  
   - 可选对照：12 Bias+ReLU（单路）、37 GEMM+LN+GEMM（多 launch 编排）

**建议入口（届时）：**

- 复习：`examples/45_dual_gemm/dual_gemm.cu` 文件头与三个 `EpilogueOutputOp*`  
- `device/dual_gemm.h` → `kernel/dual_gemm.h` → `threadblock/dual_mma_*.h`、`dual_epilogue.h`  
- `thread/left_silu_and_mul.h`、`dual_gemm_run.h`（fused / non-fused）

**状态：** ⬜ 延后（**站 1 概念已扫；全部 examples 过完后再回访**）

---

### 8. Example 47 Stream-K：工作量中心的 GEMM 并行分解 ★★★

**背景：** example **47**（`ampere_gemm_universal_streamk`）站 1 已扫——对比 Data-parallel / Split-K / Stream-K；API 上几乎只换 `ThreadblockSwizzleStreamK`，Arguments 多 `avail_sms`。用户 2026-07-29 要求 **登记 deep dive，后续再认真看**；站 2/3（`avail_sms` 负载均衡、四种对比实验、与 Identity swizzle 内部差别）**尚未讲**。

**回访前建议补的知识（可选）：**

- GEMM CTA 网格：输出 tile 与 wave quantization（尾波）  
- Split-K：沿 K 切开 + partial reduce / workspace  
- 论文 [Stream-K](https://arxiv.org/abs/2301.03598) 的 work-centric 直觉

**目标（回来之后）：**

1. **`ThreadblockSwizzleStreamK`**  
   - 如何把「tile × K 工作」流式分给 CTA  
   - 与 `GemmIdentityThreadblockSwizzle` 在 grid / tile 领取上的差别  
   - 相关 `include/cutlass/gemm/threadblock/` 下 StreamK swizzle / kernel 路径

2. **运行时旋钮**  
   - `avail_sms`：`-1` 用满设备；`=1` 模拟经典 DP（例中实验）  
   - `split_k_factor`：StreamK 如何 emulate Split-K  
   - workspace / 跨 CTA 归约（若有）与基本 Split-K 的异同

3. **对照实验（例中 main）**  
   - Basic DP vs StreamK default  
   - StreamK emulate DP / emulate Split-K  
   - 何时 StreamK 赢：形状、SM 数、尾波严重程度

4. **与已学例子**  
   - **06** Split-K GEMM；**24** Grouped（多 problem 调度 ≠ 单 GEMM 内 Stream-K）

**建议入口（届时）：**

- 复习：`examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu`  
- `DeviceGemmBasic` vs `DeviceGemmStreamK`；`args_from_options` 的 `avail_sms`  
- `ThreadblockSwizzleStreamK` 及 GemmUniversal 在 StreamK 下的 kernel 特化

**状态：** ⬜ 延后（**站 1 概念已扫；全部 examples 过完后再回访**）

---

## 与 LEARNING_LOG 的关系

| 文件 | 用途 |
|------|------|
| `LEARNING_LOG.md` | examples 进度、讲法约定、跳过列表 |
| **本文件** | examples 收尾后的专题深挖清单 |

开场可说：「看深挖笔记」或「开始专题 1…8」。
