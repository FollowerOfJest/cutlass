# 专题 6 · Example 41 FMHA：Fused Multi-Head Attention

> 站 1 只扫过算法直觉；补完 Attention / online softmax / Flash 后再系统走 `AttentionKernel`

## 状态

| 项 | 内容 |
|----|------|
| 进度 | ⬜ 未开始（主线站 1 已扫，深挖未开） |
| 计划 | `kernel_forward.h` 双 GEMM + smem `si`；rescale；fixed vs variable seqlen |
