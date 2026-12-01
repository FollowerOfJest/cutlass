# 专题 4 · Example 36 Gather / Scatter：底层怎么实现

> example **36** `examples/36_gather_scatter_fusion/gather_scatter_fusion.cu`  
> 一次 GEMM 里按索引读 A/B、按索引写 D。MMA 仍是稠密 tile  
> 对照专题 2：Grouped 是换整块问题指针；这里指针不变，变的是元素的行/列号

---

## 状态

| 项 | 内容 |
|----|------|
| 开始 | 2026-09-15 |
| 收束 | 2026-12-01 |
| 总进度 | ✅ 已收（用途、地址、指令） |

---

## 专题 4 收束（2026-12-01）

**在算什么。** 默认 `M=248, N=1024, K=1024, index_size=240`。交给 kernel 的问题是 `{248, 240, 240}`。物理矩阵更大：A 是 248×1024，B 是 240×1024，C/D 是 248×1024。`indices` 长 240，取自 `0..1023` 的不重复随机数。A、B、D 三个开关共用这一条索引。`alpha=1`，`beta=1`。

参考循环：

```text
D[i, indices[j]] += alpha * A[i, indices[k]] * B[k, indices[j]]
D[i, indices[j]] += beta  * C[i, indices[j]]
```

A/B/C 都是列主，所以被换掉的是**列**。连续的行仍按向量访问。索引唯一，本例没有原子加。

三个编译期 `bool`（默认 false）从 `device::GemmUniversal` 传到 `DefaultGemm`：`GatherA`/`GatherB` 进 `PredicatedTileAccessIterator`，`ScatterD` 进 `DefaultEpilogueTensorOp`。C 为列主时有偏特化：内部改成行主 GEMM，A/B 对调，**GatherA 与 GatherB 对调**，`ScatterD` 不动。本例三个都是 true，对调后仍都是 true。

---

## 用来干什么

Gather 是按索引**读**，Scatter 是按索引**写**。普通全连接两边都不用。

**只有 Gather：** 下游要的是按「这次选中的顺序」排好的紧凑结果。

- Embedding 前向：用 token id 读词表的行，写出紧挨着的 `[batch, hidden]`。
- 从大权重里按 id 抽若干行再做 GEMM，输出已经按这个 batch 排好。

**要 Scatter：** 结果必须回到大表里原来的位置。

- MoE：先把分到某个 expert 的 token gather 成连续缓冲，GEMM 之后按原 token 序号 scatter 回去。
- Embedding 反向：梯度按 id 加回词表行。id 可重复，那种写要原子加；本例索引唯一，不走原子加。
- 本例：逻辑上只算 240 列，物理 D 仍是 248×1024，结果写在 `indices[j]` 这些列上。下游若仍用原来的列号读 D，就要 scatter；若只认「第 j 个选中项」，写成紧凑的 248×240 即可。

行主时同一套机制换的是行（embedding、MoE 按 id 取整行）。列主时换的是列。

---

## 读地址（Gather）

没有单独的 gather 指令。每个线程自己算地址，再发和普通 GEMM 一样的拷贝。

`PredicatedTileAccessIterator::get()`，`Gather=true`：

```text
strided_index  = gather_offset_strided + iteration_strided * Delta::kStrided
strided_offset = indices[strided_index] * stride * sizeof(Element)
addr           = pointer + contiguous_offset + strided_offset
```

- `indices[strided_index]`：每个线程一次普通 `ld.global`，读一个 `int`。`gather_offset_strided` 来自该线程自己的坐标，所以是线程级索引。
- 列主 A：contiguous = 行，strided = 列。同一逻辑列的线程查同一个 `indices[k]`，差在行上。
- 数据搬运：`MmaMultistage` 里 `iterator_A.get()` 交给 `cp.async` / `cp.async_zfill`，PTX 是 `cp.async.cg.shared.global`（16 字节且开 L2 prefetch 时带 `L2::128B`）。一次仍是连续 16 字节（列主时是同一物理列上连续的几行）。索引只选列，不把互不相邻的元素收进一条向量加载。
- 沿 K 前进时加的是 `gather_offset_strided`，不把物理列加进指针。越界 `valid()==false` 时 `get()` 返回空，`cp.async` 被谓词关掉。

GatherB 是同一迭代器，模板参数换成 `GatherB`。本例 B 的行就是逻辑 k（0..239），被索引换掉的是 B 的列：`B[k, indices[j]]`。

---

## 写地址（Scatter）

Epilogue 的 `PredicatedTileIterator`，`ScatterD=true`。内部行主视图里，逻辑行才是被索引的那一维（列主输出经过转置后，这对应用户看到的列）。

构造时基址**不加** `row * stride`，只留连续维上的列偏移：

```text
byte_pointer = base + thread_offset.column * sizeof(AccessType) / kElementsPerAccess
```

`store_with_byte_offset` / 读 C 的 `load_with_byte_offset` 再补上索引：

```text
memory_pointer = byte_pointer + byte_offset
               + indices[row_offset + thread_start_row] * stride
```

然后 `arch::global_store`。D 是 float、向量宽度 4，16 字节走 `st.global.v4.u32`（带谓词）。读 C 是对应的 `global_load`，地址算法与写 D 相同。`ScatterD` 时步进行不再给指针加 `increment_row`，行距全靠上面的 `indices[...] * stride`。

---

下一专题：5 LayerNorm（example 37）。
