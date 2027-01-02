# 当前 Pool DU / Gather 的 CPU-only benchmark

入口为 `test/run_remote_du_bench.sh`，直接编译 `test/remote_du_bench.cpp` 并调用
`host_offload/remote_du_session.h` 的生产 Session；不是历史 `remote_du_reference`，
不使用 SDK stub，不需要 NPU、URMA、Pool server 或 capture 文件。不修改生产代码。

## 运行

```bash
# 默认：BS32，32主worker＋32持久化merge helper，G0/G1各16请求并行。
# 每请求四路有序Top2048，union=3072，656B/token；每轮union miss保持指定值。
bash test/run_remote_du_bench.sh \
  --bs 32 --workers 32 --concurrency 2 \
  --misses 100,500,1000,2048 --warmup 5 --iterations 20 \
  --source-capacity 131072 --slots 8192 --layers 1 \
  --csv tmp/pool_b32_w32.csv

# 服务器推荐显式绑核；以下编号仅适用于已经确认2n/2n+1为SMT配对的机器。
bash test/run_remote_du_bench.sh \
  --bs 32 --workers 32 --concurrency 2 --misses 100,500,1000,2048 \
  --cpus "$(seq -s, 4 2 66)" --sibling-cpus "$(seq -s, 5 2 67)" \
  --main-cpu 2 --classify-timing --csv tmp/pool_b32_pinned.csv

# 同样BS32和输入，改为一个主worker处理两组；用于对比并行扩展性。
bash test/run_remote_du_bench.sh \
  --bs 32 --workers 1 --concurrency 2 --misses 100,500,1000,2048 \
  --cpus 4 --sibling-cpus 5 --main-cpu 2 --csv tmp/pool_b32_w1.csv
```

CPU列表由生产亲和性逻辑校验、实际读回并打印 `CPU_PLACEMENT`。省略列表表示不绑核，
仅适合功能穿刺；不能用开发机的未绑定结果判断服务器性能。`--main-cpu` 必须配合
显式主worker列表，且不允许与worker共用物理核。helper默认尝试主CPU+1并核对拓扑；
不是所有服务器都满足这个编号规律，可通过 `--sibling-cpus` 指定。

`--workers 32` 是 **32主线程＋32辅助线程**，此外还有一个调度/观察线程。
生产主worker负责最终 union/classify、分配slot、gather、commit，helper仅做一路MergePair。
`--concurrency 1` 仅允许最多16主worker；BS32两组串行复用同一上下文。
`--concurrency 2` 下两组尽快同时提交，不模拟LISSend的真实到达间隔。
默认主/辅线程在整段warmup和测量期间持久化，不逐轮创建任务线程。

## 输入、校验和缓存口径

- 全部 TopK trace 在 Session 创建前生成，用独立状态推进victim，随后销毁该状态。
  不在计时前扫描被测Session的owners或token→slot表来选择输入。
- 每个请求四路各2048个唯一、递增token；四路 union 固定3072，可用
  `--union-tokens` 改为2048..4096。相同seed/shape/miss在w1/w32间生成相同trace。
- miss 从当前非驻留token中随机选，hit 从驻留token中选，四路重叠窗口覆盖全部union。
  每轮都检查真实Session返回的union miss数；不会首轮miss、后续全部变hit。
- 源KV由真实Session按 `[layer][request][token][656]` 分配、初始化，worker通过生产
  页表解析和 `std::memcpy(...,656)` gather。每层/请求有独立源区，没有用一个小buffer
  冒充整个序列。源布局为当前fixture路径，不是网络注册区或共享Store的碎片分配布局。
- 源区默认BS32、128K为约2.56GiB/层；`--layers 4` 约10.25GiB，另有trace、索引、回包区。
  NUMA first-touch由创建Session的主线程决定。跨NUMA实验需要明确控制内存放置，
  不能仅绑worker后认为数据已经在本地NUMA。
- 初始化、输入生成、线程创建、回包区首次触页、warmup、CSV写入不计时。
  不逐轮flush cache，也不恢复同一份KV；不同轮的随机数据可能重用，属于连续工作负载。
- 最后一层最后一轮，在全部worker完成后验证每请求records/victim、656B payload、
  安装路由及唯一install标记、最终目标slot。验证使用独立预生成计划和字节模式；
  算法全边界正确性仍由已有 `test_remote_du_clean.cpp` 覆盖。

## 输出和计时范围

执行前打印可复现命令；每个miss完成输出性能，末尾再次输出纯性能汇总。
文件：

- `--csv FILE`：每个测量step/layer/group一行。
- `FILE.summary.csv`：每个miss一行，mean/p50/p95；不保存命令。
- 终端 `POOL_CPU_BENCH_OK` 表示运行和末轮校验成功。

| 指标 | 计时范围 |
| --- | --- |
| `prepare_us` | Start前 → PollPrepare成功；含dispatch、主/辅DU、slot分配、reply offsets整理 |
| `gather_us` | Prepare完成 → PollGather成功；含dispatch、routes打包、Install records生成、656B memcpy |
| `commit_us` | Gather完成 → PollCommit成功；含dispatch、双向索引commit及marks清理 |
| `group_ready_us` | 本组Start前 → 本组Gather完成 |
| `group_total_us` | 本组Start前 → 本组Commit完成 |
| `batch_ready_us` | 本层首组提交前 → 所有组Gather完成 |
| `batch_total_us` | 本层首组提交前 → 所有组Commit完成 |
| `classify_mean_us/max_us` | 可选生产worker内部Classify首尾计时，按本组请求聚合 |

组阶段计时由调度线程观察，包含观察/调度开销，不是纯worker memcpy耗时。
没有新增每条IO时钟、没有拆分生产gather内部循环。主/辅并行时间不额外累加。
零miss沿用生产Pump语义跳过Gather，`gather_us=0`，仍跑Prepare和Commit。

summary的 `group_*` 汇总所有layer/step/group；G0/G1差异看原始CSV。
`batch_*` 每个layer/step只统计一次，**不能把G0/G1时延加起来**。
summary中 `batch_cpu_*` 对应原始CSV的 `batch_total_us`，不是整模型所有layer之和。
默认不打开worker内部计时，classify列为空；`--classify-timing`启用现有生产两次读时钟，
这部分已包含在Prepare，不能再加一次。尾延迟需要更多iterations，默认20轮仅用于穿刺。

本测试在Gather完成后立即提交CPU索引；没有真正URMA post、CQE、metadata/completion发布，
也没有NPU安装或APPLIED等待。因此 `batch_ready` 是CPU阶段数据备妥时间，
不是完整 `pool_service_us`、`reply_us` 或端到端延迟；更不能把该结果当作网络流水验证。

## 验证状态

- [x] 本机真实C++生产Session构建、BS1串行以及BS24/双层/部分组回归，覆盖零miss到2048。
- [x] BS32/32主worker/双上下文功能回归（缩小source capacity到8192）；本机未绑定且严重
  oversubscription，时延不作为性能结论。BS2/双层的ASan＋UBSan及CSV计时/字节量检查通过。
- [ ] 服务器32主worker＋32helper的固定绑核性能数据。

编译产物和本地诊断CSV默认放根目录忽略的 `tmp/`，不提交。此入口是用户要求保留的
生产CPU算法benchmark，不替代NPU算子或URMA通信回归。
