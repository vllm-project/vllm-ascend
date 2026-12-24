# Pool DU：预计算真实 slot 的穿刺实验

> 历史归档：本文实验接口及编译开关已从生产删除；旧命令仅适用于旧 commit。
> 最新构建、默认算法与绑核要求见 [DU 生产基线](remote_du_merge_sibling.md)。

目的：用顺序读取真实 slot 替代 residency 扫描或 token→slot 随机访问，验证查找路径
是否为 ClassifyUnion 的主要成本。不使用全 hit mock，不删除 marks/misses 写入。

现场结果已归档至 [预热结果与默认索引预取](remote_du_warmup_results.md)。该历史版本默认
flat＋MergePair 索引预取；模式 1..5 自动关闭新增预取，保持历史 probe 语义。

## 编译开关与计时边界

`DU_PRECOMPUTE_SLOTS` 默认 0；仅在构建 Pool 时生效。

| 值 | 计时前 | ClassifyUnion 计时内 |
| --- | --- | --- |
| 0 | 不预计算 | 原扫描/flat 查找，生产基线 |
| 1 | 生成本轮真实 `preparedSlots[unionIndex]` | 顺序读取 preparedSlots，完整分类输出 |
| 2 | 与 1 相同的预计算 | 仍使用原扫描/flat 查找，同预计算对照 |
| 3 | 顺序读取全部 TopK，累计校验和 | 原扫描/flat 查找 |
| 4 | 两次 MergePair 写入 merge_，不做最终归并或查索引 | 原扫描/flat 查找 |
| 5 | 读取 TopK 并查 tokenSlots，累计校验和，不做归并 | 原 flat 查找；要求 DU_FLAT_LOOKUP=1 |

`DU_FLAT_LOOKUP=0/1` 选择原查找结构，也决定预计算从哪个结构取得真实 slot。
模式 1/2 具有相同 State 布局和预计算代码；比较它们时固定 DU_FLAT_LOOKUP。
不要只比较 0 与 1，否则会混入预计算带来的缓存预热差异。
模式 3/4/5 只预热，不替换计时内查找；保留与 1/2 相同的 State 布局，但不填 preparedSlots。

```text
同一 worker、当前 request/layer 的当前状态：
PrecomputeSlots(TopK)                   ← 不计入 classify_union
    两次 MergePair → 最终 union → 真实 slot / -1
start = Clock::now()
ClassifyUnion(TopK)                     ← 计入 classify_union
    重做两次 MergePair → 最终 union → 查 slot → marks/misses/计数
end = Clock::now()
AllocateMissSlots → Gather/回包 → 原 Commit
```

预计算只修改 scratch，不修改 owners/residents、marks、misses、hit/miss 计数、generation。
`preparedSlots` 是每个 State 的固定 8192 个 int32 缓冲，额外 32KiB，按唯一 union 的升序
写入真实 slot；miss 为 -1。计时内无动态分配、无全 hit 假设、无删除写入。

预计算函数为 noinline，末尾有一次编译器屏障，防止模式 2 中不被消费的预计算被删掉；
屏障在计时区外，不在逐 token 循环内。ClassifyUnion 保持 noinline，便于分别反汇编。
关闭 Classify 计时时，PrepareUpdate 同样先预计算再分类，功能不依赖计时开关。

## 拆分预热范围（模式 3/4/5）

现场已有结果：flat 底座下，模式 0 约 118μs，模式 1 约 40μs，模式 2 约 50μs。
这说明预热后的真实查找并不必然昂贵，但不能仅据此判定某一级 cache miss。
以下三次实验固定 `DU_FLAT_LOOKUP=1`，同样每次停止旧 Pool、重编并重启：

```bash
# 只读 8192 个 TopK，不查索引、不写 merge_。
DU_FLAT_LOOKUP=1 DU_PRECOMPUTE_SLOTS=3 PROFILE=1 bash test/urma_mock_pool/build.sh

# 读 TopK，执行两次 MergePair 并写 merge_，不查索引。
DU_FLAT_LOOKUP=1 DU_PRECOMPUTE_SLOTS=4 PROFILE=1 bash test/urma_mock_pool/build.sh

# 读 TopK，查 tokenSlots，不归并、不写 merge_ 或 marks/misses。
DU_FLAT_LOOKUP=1 DU_PRECOMPUTE_SLOTS=5 PROFILE=1 bash test/urma_mock_pool/build.sh
```

模式 3/5 将读取结果累计为校验和，用计时外的一次编译器屏障保留计算；模式 4
通过同类屏障保留 merge_ 写入。没有逐 token 屏障、volatile 数组或新增内层打点。
模式 5 对四路原始 TopK 共查 8192 次，包含跨 query 重复 token，并不是只查 union；
访问的索引元素集合与真实分类一致，但顺序、次数和预热时长不同。

观察同 layer/group 的完整 classify_union：

- 3 接近 2：仅预读输入就有帮助，但仍需排除执行前状态变化，不能断言只有 TopK cache 问题。
- 4 明显优于 3：重点考虑 merge_、归并代码和分支预热；不是单独的 merge_ 读写延迟。
- 5 明显优于 3：重点考虑索引数据的预热效果。
- 仅 2 显著改善：可能需要组合工作集或最终归并/分支预热，不能简单相加各组收益。

所有预热都在真实服务时间内；这组实验定位首次访问成本，不直接给出端到端收益。

## 服务器运行

先停止旧 Pool，再构建并按原命令启动。以下是互斥的三次实验，不是一次顺序构建后运行。

```bash
# A：生产 flat 基线，无预计算。
DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=0 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 bash test/urma_mock_pool/build.sh

# B：同预计算对照，计时内仍查 flat table。
DU_FLAT_LOOKUP=1 DU_PRECOMPUTE_SLOTS=2 PROFILE=1 bash test/urma_mock_pool/build.sh

# C：实验版，计时内只顺序读取预计算 slot。
DU_FLAT_LOOKUP=1 DU_PRECOMPUTE_SLOTS=1 PROFILE=1 bash test/urma_mock_pool/build.sh
```

Pool 原启动命令增加 `--du-classify-timing --du-overlap-csv <本次独立文件.csv>`；
部署和 CSV 统计见 [最小打点](remote_du_overlap.md)。保持相同绑核、TopK、miss 数、层数、
warmup/iterations。重点比较 B/C 的同 layer/group classify 均值及最大值。
如需以扫描版为底座，三组都改成 `DU_FLAT_LOOKUP=0`。

预计算耗时仍真实存在于 Pool 服务和 Consume 等待中，只从 classify_union 计时中排除。
**这是诊断实验，不能将 C 的 classify 降低宣称为端到端优化，也不能删除完整客户端校验。**
B/C 的差值包含查找方式及相关指令依赖的变化，不是精确的纯内存访问延迟。

两次 MergePair、最终归并、hit/miss 顺序、marks 的真实 slot 地址、miss token 和分配/Commit
语义保持一致。若 C 明显变快，应研究真实索引查找；若 B/C 接近，应进一步检查归并和输出。

无需重编 NPU、Torch extension 或 hcomm；不改变协议、注册地址或线程同步。
恢复生产时将 `DU_PRECOMPUTE_SLOTS=0` 后重编并重启 Pool。

## 本地回归

```bash
python3 -m unittest discover -s test -p test_remote_du_replay.py
```

扫描/flat 两种底座均覆盖预计算模式 1/2，以及计时开启/关闭、多 worker、多层多轮、
真实 miss token/slot、淘汰重载、owners 和完整 656B payload 对照。
预热模式 3/4 同时覆盖扫描/flat 底座，模式 5 覆盖 flat；非法的模式 5＋扫描组合拒绝编译。
