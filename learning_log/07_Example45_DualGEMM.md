# 专题 7 · Example 45 Dual-GEMM：双路 GEMM + SiLU×Mul

> 站 1 概念已扫（SwiGLU / gated FFN 前半）；深挖 DualMma / DualEpilogue

## 状态

| 项 | 内容 |
|----|------|
| 进度 | ⬜ 未开始 |
| 计划 | 共用 A 加载、两套 B MMA；`LeftSiLUAndMul`；`kStoreD0/D1`；对照 non-fused |
