# 专题 5 · Example 37 GEMM + LayerNorm + GEMM：底层怎么融合

> example **37** `examples/37_gemm_layernorm_gemm_fusion/`（v2.11.0 才有；v2.9.1 没有这个目录）  
> 对照专题 3（example 35 的 softmax）：同样是沿一个方向的整行归约，但这里把归一化直接融进了第二个 GEMM 的主循环  
> 对照专题 1：GEMM1 的 MMA 仍是 `mma.sync`，只是在送进 MMA 之前改了 A 的片段

---

## 状态

| 项 | 内容 |
|----|------|
| 开始 | 2026-12-01 |
| 当前 | 三炮的结构、统计量的槽布局、第三炮融合的位置已讲；**未细看** 各 kernel 的线程映射和 `ApplyFinalReduction` 的数值细节 |
| 总进度 | 🔄 站 1–3 已讲（概览到融合位置），细节待定 |

---

## 站 1 · 在算什么

默认是 Transformer FFN 前半段，列主输出，`hidden_dim=768`，`valid_word_num=4096`，`intermediate_scale=4`（见 `gemm_layernorm.cu` 的 `Options`）：

| | M | N | K |
|--|--|--|--|
| GEMM0 | 768（hidden） | 4096（token） | 768 |
| GEMM1 | 3072（hidden×4） | 4096 | 768 |

\[
C_0 = A_0B_0,\qquad
\hat C_0 = \gamma\odot\frac{C_0-\mu}{\sigma}+\beta,\qquad
C_1 = E\cdot\hat C_0
\]

- \(\mu\)、\(\sigma\) 是 **每个 token 在 768 个 hidden 上** 算的。所以一个 token 是一整列（列主）或一整行（内部行主视角），归约必须看完整的 768 个数。
- \(\gamma\)、\(\beta\) 长度是 hidden，按通道取，不是按 token 取。
- 方差用 \(E[x^2]-E[x]^2\)（one-pass）。文件头提醒了数值稳定性问题；`kIsShiftedVariance` 可选先减一个 shift K 再算，默认关闭。

---

## 站 2 · 三炮

`GemmLayernorm::run()` 在同一条 stream 上串行发三次 launch：

```text
1. GemmEpilogueFusion      GEMM0 + EpilogueVisitorLayerNorm
                           写 C0，并把每个 token 在本 CTA 那段列上的部分和、部分平方和写入槽
2. ApplyFinalReductionKernel
                           把各槽加成最终的 1/σ 和 −μ/σ，就地覆盖原来的槽
3. GemmLayernormMainloopFusion   GEMM1；读 C0 进主循环时在寄存器里做 LayerNorm，再与 E 相乘
```

- 第 1 炮结束时，每个 token 的统计量还没有完成。整行 768 列分在 6 个 CTA 上（`768/128`），各自只写自己那一槽。
- 第 2 炮要等第 1 炮全部结束，才能读到 6 个槽。
- 第 3 炮要等第 2 炮全部结束，才有可用的 \(1/\sigma\)、\(-\mu/\sigma\)。

三次 launch 是串行的，没有并行开算 GEMM1。融合的是 **归一化后的矩阵**：它不写出来，而是在寄存器里归一化完立刻进入乘加。

---

## 站 3 · 第一炮：统计量的槽

`EpilogueVisitorLayerNorm::visit` 里对每个累加向量做两件事：部分和 \(\sum x\)、部分平方和 \(\sum x^2\)。两者先乘 \(1/768\)，再在 warp 内用 `__shfl_xor_sync` 归约，所以每个槽里存的是该 CTA 那 128 列对均值与 \(E[x^2]\) 的贡献：

```545:553:examples/37_gemm_layernorm_gemm_fusion/gemm_with_layernorm.h
    accum_sum_element_ *= inv_scalar;
    accum_sum_square_ *= inv_scalar;

    // After performing the in-thread reduction, we then perform cross-thread / in-warp reduction
    CUTLASS_PRAGMA_UNROLL
    for (int i = kHalfThreadsPerRow; i > 0; i >>= 1) {
      accum_sum_element_ += __shfl_xor_sync(0xFFFFFFFF, accum_sum_element_, i);
      accum_sum_square_ += __shfl_xor_sync(0xFFFFFFFF, accum_sum_square_, i);
    }
```

每行的第一个线程把结果写到 `ptr_Variance` / `ptr_Mean` 的 `[列块][token]` 位置：

```570:580:examples/37_gemm_layernorm_gemm_fusion/gemm_with_layernorm.h
    bool is_write_thread = (thread_offset_.row() < extent_.row() && (threadIdx.x % kThreadsPerRow) == 0);
    int row_offset = thread_offset_.row() + blockIdx.y * extent_.row();
```

`blockIdx.y * extent_.row()` 选择 6 个列块中的哪一块，6 个 CTA 写不同位置，没有原子操作。

---

## 站 4 · 第二炮：ApplyFinalReduction

- 一线程一个 token，`block=128`（或 hidden 较小时用 32），grid 约 `ceil(4096/128)=32`。
- 循环 6 次（`threadblock_num = 768/128`），每次读一个槽的 mean 和 variance，累加成 \(E[x]\)、\(E[x^2]\)。
- 方差 \(=\frac{1}{\sqrt{E[x^2]-E[x]^2+\epsilon}}\)，`mean = -mean * variance`。
- 结果就地写回同一个槽：`ptr_Variance` 里是 \(1/\sigma\)，`ptr_Mean` 里是 \(-\mu/\sigma\)。

这样第三炮每个元素只需要一次乘加：\((x-\mu)/\sigma = x\cdot\frac1\sigma+(-\frac\mu\sigma)\)。

---

## 站 5 · 第三炮：融合在 mma 前面

第三炮是 `GemmLayernormMainloopFusion`，device 层把列主问题转成行主，内部 A 就是 \(C_0\)，B 是权重 \(E\)。LayerNorm 只作用在 A 的片段上。

普通 multistage 的顺序是：shared memory load → `warp_mma.transform` → `mma.sync`。融合版在两者之间插入一次 `elementwise_transform`：

```702:707:include/cutlass/gemm/threadblock/mma_layernorm_mainloop_fusion_multistage.h
    warp_mma.transform(warp_transformed_frag_A[0], warp_transformed_frag_B[0],
                       warp_loaded_frag_A[0], warp_loaded_frag_B[0]);

    elementwise_transform(warp_transformed_frag_A[0],
                         warp_loaded_frag_var_mean,
                         warp_loaded_frag_A_gamma_beta[0]);
```

两套向量的来源不同：

- **\(1/\sigma\)、\(-\mu/\sigma\)**：按 token 取，整段 K 不变。prologue 里每个 warp 只 `global_load` 一次自己负责的那部分，放在寄存器中，整个 K 循环复用。加载时同一个值复制进 `half2` 的两个位置。
- **\(\gamma\)、\(\beta\)**：按 hidden（K）取，K 往前走就要换。走 `cp.async` 进 shared memory，每个 K tile 更新一次。

融合的核心指令在 `LayernormScaleBiasTransform`：

```100:108:include/cutlass/gemm/warp/layernorm_scale_bias_transform.h
    asm volatile(
        "{\n\t"
        " fma.rn.f16x2 %0, %1, %2, %3;\n"
        " fma.rn.f16x2 %0, %4, %0, %5;\n"
        "}\n"
        : "=r"(ptr_activations[0])
        : "r"(ptr_var_mean[0]), "r"(ptr_activations[0]),
          "r"(ptr_var_mean[1]),
          "r"(ptr_gamma_beta[0]), "r"(ptr_gamma_beta[1]));
```

第一条做 \(x\cdot\frac1\sigma+(-\frac\mu\sigma)\)，第二条用结果乘 \(\gamma\) 加 \(\beta\)，都是 `f16x2`，一条指令处理两个元素。结果留在同一个寄存器里，紧接着 `warp_mma(...)` 用它做 `mma.sync`。归一化后的矩阵不写回 global，也不写回 shared memory。

---

## 还没细看的

- 第一炮 `visit` 里线程到 token 的映射（`kThreadsPerRow`、`kHalfThreadsPerRow` 的具体数值）。
- `kIsShiftedVariance` 路径的数值效果。
- 第三炮 `predicated_scale_bias_vector_iterator.h` 里 `γ/β` 的 `cp.async` 地址与 mask。
- `device/gemm_layernorm_mainloop_fusion.h` 里 `transposed_problem()` 对各个指针和 ldm 的重排。

---

下一专题：6 Example 41 FMHA（`06_Example41_FMHA.md`，v2.11.0 下要先确认目录是否存在）。
