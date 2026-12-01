# CUTLASS 学习记录

> 仓库版本：CUTLASS **v2.9.1**  
> 环境：无 GPU；方案 A：先 examples，Tensor Core / 日后可下钻 PTX  
> **目标：大模型相关为主；除卷积外按编号都学（除非用户特意跳过）**

---

## ★ 讲法约定（跨会话必须遵守）

用户确认的学习方式（2026-07-28）。**每次重新打开本仓库陪学时，先读本节，再按此讲。**

1. **按站推进**：每个 example 拆成若干站；一站内再拆小章节。
2. **每小节 = 可点击代码 + 中文细讲**  
   - 用 Cursor 代码引用贴出该小节相关代码，方便一点跳到源文件。  
   - 代码下方用中文逐点解释；讲解里可写旁注；**不要改仓库源代码**。
3. **不要**：只给行号链接却几乎不贴代码；也不要整文件无脑粘贴却没有中文讲解。
4. **对照已学内容**：相同套路可简写，但仍要有代码 + 说明；新点加 ★。
5. **进度**：讲完站/课后更新本文件「当前进度」。

### 路径约定

- examples **按编号顺序**（可跳）。
- **延后深看（deep dive）：** `41` FMHA、`45` Dual-GEMM、`47` StreamK 等 → 见专题清单。
- **Deep dive：** **全部 examples 主线过完 + 补理论后再认真做**。
- **60** cutlass_import：可跳（非内核学习主线）。

---

## 当前进度 ★ 下次打开从这里继续

| 项目 | 内容 |
|------|------|
| **阶段** | **深挖进行中** · 专题 5 LayerNorm（站 1–5 已讲，细节待定） |
| **当前专题** | [`05_Example37_LayerNorm.md`](05_Example37_LayerNorm.md) · 三炮、统计量槽、第三炮融合位置已记 |
| **专题日志** | `01`…`08` 各一份，见本目录；总清单仍见 [`POST_EXAMPLES_DEEP_DIVE.md`](POST_EXAMPLES_DEEP_DIVE.md) |
| **建议回访顺序（可调）** | 1 完整 GEMM 栈 → 2/24 Grouped → 3/35 Softmax → 4/36 Gather → 5/37 LN → 6/41 FMHA → 7/45 Dual → 8/47 StreamK |

**下次开场可以说：**「继续专题 5 LayerNorm 细节」或「专题 5 收束」

**上次停在：** 2026-12-01 · 专题 4 已收（example 36：Gather 用索引算地址再 `cp.async`，Scatter 用索引算地址再 `st.global`）。

---

## 学习时间线摘要

| 课 | 内容 | 状态 |
|----|------|------|
| …37 | Softmax / Layernorm 等 | ✅ |
| 38–44 | … | ⏭ / ⏸41 |
| 45 | Dual-GEMM | ⏸ → 专题 7 |
| 46 | conv | ⏭ |
| 47 | StreamK | ⏸ 站 1 → **专题 8** |
| 60 | cutlass_import | ⬜ 可跳 |

**深挖待办：** 见 [`POST_EXAMPLES_DEEP_DIVE.md`](POST_EXAMPLES_DEEP_DIVE.md)（专题 1–8；**现在起可进入收尾→理论→深挖**）

---

## Examples 路径

| 编号 | 状态 |
|------|------|
| 主线 | ✅ / ⏭ / ⏸（深挖回访） |
| 47 | ⏸ → 专题 8 |
| 60 | ⬜ 可跳 |

---

## 使用说明

跨会话：**先看讲法约定 + 当前进度**。  
**深挖清单：** [`POST_EXAMPLES_DEEP_DIVE.md`](POST_EXAMPLES_DEEP_DIVE.md)  
**专题分日志：**

| 文件 | 专题 |
|------|------|
| [`01_full_gemm_stack.md`](01_full_gemm_stack.md) | 1 完整 GEMM |
| [`02_Grouped_GEMM.md`](02_Grouped_GEMM.md) | 2 Grouped |
| [`03_Example35_Softmax.md`](03_Example35_Softmax.md) | 3 Softmax |
| [`04_Example36_GatherScatter.md`](04_Example36_GatherScatter.md) | 4 Gather/Scatter |
| [`05_Example37_LayerNorm.md`](05_Example37_LayerNorm.md) | 5 LayerNorm |
| [`06_Example41_FMHA.md`](06_Example41_FMHA.md) | 6 FMHA |
| [`07_Example45_DualGEMM.md`](07_Example45_DualGEMM.md) | 7 Dual-GEMM |
| [`08_Example47_StreamK.md`](08_Example47_StreamK.md) | 8 Stream-K |
