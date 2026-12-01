# 专题 3 · Example 35 Softmax：底层到底怎么实现

> example **35** `examples/35_gemm_softmax/gemm_with_softmax.h`  
> 算 \(D=\alpha AB+\beta C\)，再对 **D 的每一行** 做 softmax  
> 对照专题 1（单 GEMM 的 128×128 tile）/ 专题 2（多问题互不依赖）  
> 本专题一行沿 N **有依赖**：max 和 sum 都要看完整一行

---

## 状态

| 项 | 内容 |
|----|------|
| 开始 | 2026-09-15 |
| 收束 | 2026-12-01 |
| 总进度 | ✅ 主线已收（两次 launch、行 max、ApplySoftmax） |

深挖清单里的 `EpilogueVisitorSoftmax` + `ApplySoftmaxFinalReduction` + 三次 launch **不是** 本仓库 example 35 的实现。v2.9.1 的 `GemmSoftmax::run()` 只有两炮，max 用 `EpilogueVisitorBiasMax` 的 `atomicMax`。

---

## 专题 3 收束（2026-12-01）

**在算什么（第 m 行）：**

\[
N_m=\max_n D_{m,n},\quad
S_m=\sum_n\exp(D_{m,n}-N_m),\quad
\mathrm{Soft}_{m,n}=\exp(D_{m,n}-N_m)/S_m
\]

先减 max 再 exp，防止溢出。**不是 online softmax**（没有 running max、也不用 \(\exp(m-m')\) 缩放旧 sum）。Online 在 example 41。

教学尺寸 **M=256，N=512**。类型：A/B/C/D/Soft 为 half，累加与 \(N_m\) 为 float。`ElementN=float` 是为了 epilogue 里的原子归约。C/D/Soft 行主。Tile：`ThreadblockShape<128,128,32>`，warp `64×64×32`，MMA `16×8×16`，Stages=3，Sm80。

```text
第一炮  GemmKernel + EpilogueVisitorBiasMax
        grid = ceil(M/128) × ceil(N/128) = 2×4 = 8 个 CTA
        每个 CTA 写出 D 的 128×128，并交出这 128 列上每行 1 个局部 max
        同一行 4 个 CTA atomicMax → ptr_Max[m]     // 256 个 float，每行 1 个
        不算 sum，不算 exp

第二炮  ApplySoftmax    Shape<1,1024>，block=(1024,1)
        grid.x = M = 256（一行一个 CTA）；N=512 时 grid.y = 1
        读 D 和 Nm，smem 上求 Sm，再写 ref_Soft
        D 读两遍；softmax 不写回 D
```

两炮同一条 stream，只靠 **global** 交接。第一炮的 smem / 寄存器第二炮看不见。Host 把 `ref_N.data()` 同时交给 GEMM 的 `ptr_Max` 和 softmax 的 `ref_N`（`Arguments` 构造函数）。

MMA 与专题 1 相同，本专题不重讲。

---

## 追问精读（会话里问得比较细的点）

### Q1 · 第一炮为什么要 `atomicMax`？

同一行的最大值有多个写入者，目标地址只有一个。

- **CTA 内：** 一行 128 列分给多个线程。每线程先在寄存器里得到自己那几列的 max，再对 smem `reduction[这一行]` 做 `atomicMax`（`visit` 末尾）。
- **CTA 间：** M=256、N=512 时一行被 4 个 CTA 各拿 128 列。`end_epilogue` 里各自把局部 max `atomicMax` 到同一个 `ptr_Max[m]`。这 4 个 CTA 没有共享的 smem，结束顺序也不固定。

普通 store 后写的会盖掉先写的。`atomicMax` 是一次不可拆的「读、比、留下较大值」。float 按 bit 当成 `int` 做原子操作；非负 float 的 IEEE 位序和数值大小一致。

### Q2 · 第一炮写到哪？第二炮读什么？

都在 global。

| 缓冲 | 谁写 | 谁读 | 256×512 时 |
|------|------|------|------------|
| `ref_D` | 第一炮 `iterator_D_.store` | 第二炮 `global_load` 两遍 | 256×512 half |
| `ref_N` / `ptr_Max` | 第一炮 `atomicMax` | 第二炮每行读一次 | 256 个 float |
| `ref_Soft` | 第二炮 `global_store` | — | 256×512 half |

`reduction[]` 只是 CTA 内部的草稿纸，不交给第二炮。

### Q3 · global 里每行是 128 个最大值吗？128 列怎么收成 1 个？

**每行只有 1 个数。** `reduction` 长度 128 是这个 tile 的 **128 行**，一行一个槽，不是一行里的 128 列。`begin_epilogue` 把每个槽写成 `-FLT_MAX`（`0xff7fffff`）。

本配置（half、128×128、warp 64×64）下，epilogue 换布局之后的线程映射：

- 一次访问 8 个连续列（`kElementsPerAccess=8`）。
- `kAccessWidth=16`：同一行的 128 列正好由 **16 个相邻线程**各拿 8 列，一次 `visit` 铺满。
- `Iterations::kColumn = 1`。所以 `column_idx` 既是 0 又是最后一个：**寄存器里跨多段列再取 max 的那一层，在这个配置上不发生**。向量内 `fast_max` 之后直接 `atomicMax` 进 `reduction[row]`。
- 一个 CTA 的 epilogue 分 8 步，每步 16 行；128 行各被这样处理一次。
- `end_epilogue`：线程 `i` 读 `reduction[i]`，写到 `ptr_Max[threadblock_row + i]`。128 线程对应该 tile 的 128 行。

比大小用的是累加器 `accum`。写成 D 的是 `result = alpha*accum + beta*C`。常见 `alpha=1、beta=0` 时两者是同一组数。

**更正过的误解：** 一个 CTA 不是 4 个 SM。一个 CTA 在一个 SM 上，128 线程 = 4 个 warp。同一行另外 3 块是另外 3 个 CTA。

### Q4 · 每个 CTA 在结果矩阵上是多大？

`GemmShape<128,128,32>` 的前两个数是输出块：**128 行 × 128 列**。32 是沿 K 每步推进的长度，结果矩阵没有 K 这一维，CTA 把整个 K 循环乘完。

```text
D 256×512

            列 0–127   128–255   256–383   384–511
行 0–127    CTA(0,0)   CTA(0,1)  CTA(0,2)  CTA(0,3)
行 128–255  CTA(1,0)   CTA(1,1)  CTA(1,2)  CTA(1,3)
```

第 5 行的列 0–127 只在 `CTA(0,0)` 里。它求出的 max 只是这 128 列的 max。整行 max 要等 4 个 CTA 都打完 `ptr_Max[5]`。

### Q5 · 第二炮一个 CTA 是不是就有 N 那么宽？起了多少个 CTA？

不是。`block=(1024, 1)`，线程用 `threadIdx.x`。M=256 时 **256 个 CTA**，一个 CTA 一行。

列下标 `thread_n = threadIdx.x * 8`。N=512 时只有线程 0–63 读到数据（线程 0 是列 0–7，线程 63 是列 504–511），线程 64–1023 的部分和记 0，仍然参加加法。循环步长 `1024*8=8192`，N=512 时只跑一圈。

三阶段（`operator()`，中间 `__syncthreads`）：

1. `reduce_partial`：读 `ref_N[m]`，对各自 8 个 half 做 `exp(D-N)`，加成 1 个 float，写入 `exchange[threadIdx.x]`。
2. `reduce_final`：1024 路树归约，见 Q6。
3. `apply`：同样的线程再 `global_load` 一遍 D，`exp(D-N)*inv_sum`，`global_store` 到 `ref_Soft`。阶段 1 的 exp 没有留着。

这一行的 sum **不跨 CTA**。一行已经整个在这个 CTA 里。

### Q6 · 1024 个部分和怎么加成一个 \(S_m\)？

`kReduceVector=4`，`kAccesses=2`，每步缩小 8 倍。线程 `t` 读 `exchange[4t .. 4t+3]` 和 `exchange[4t + tidx_limit*4 ..]` 共 8 个数，写成 1 个，写回数组开头。两次 `__syncthreads`：先等大家都读完旧值再覆盖开头，再等新值写完才进入下一步。

```text
tidx_limit:  128  →  16  →  2  →  循环结束
槽数:       1024 → 128 → 16 → 2
```

N=512 时只有 `exchange[0..63]` 非零。第 1 步只有线程 0–15 得到非零结果。

`log2(1024) % log2(8) = 1`，线程 0 再把剩下的 2 个数（`exchange[0]` 与 `exchange[1]`）相加，得到 \(S_m\)，`inv_sum[0] = 1/S_m`。那些 0 不改变和。阶段 3 每个线程乘的就是这个倒数。

---

下一专题：4 Gather / Scatter（example 36）。站 1 已在 `04_Example36_GatherScatter.md`。
