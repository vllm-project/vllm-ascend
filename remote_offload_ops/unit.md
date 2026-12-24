# 远端卸载功能与性能测试计划

本计划在当前共享 Store / LISSend / PoolDU / CopySFA 功能链跑通之后执行。
这里只固定测试矩阵与统计口径，不表示所有穿刺入口已经实现或性能已经通过。
当前应用若仍存在功能问题，应先保存错误与运行配置，修复后再进入性能矩阵。

相关文档：

- [分步编译与运行](docs/mempool_validation.md)
- [实施进度与已知限制](mempool-issues.md)
- [内存池设计](mempool.md)
- [代码变更清单](mempool-detail.md)

## 1. 测试目标

1. 验证真实满块 PUT、DU 计划、URMA 回包、KV 安装、mirror 更新与 attention 正确性。
2. 对比不同 batch size、不同 union miss 数量下的远端服务与数据传输开销。
3. 同 session 比较 LI＋原生 SFA 与 LISSend＋远端 DU/回包＋CopySFA 的完整链时延。
4. 区分本地新增工作、远端服务时间、调度重叠与最终暴露到链上的增量。

本文件的端到端首先指上述**单层/多层算子功能链**，不是整个模型的请求时延。
整网吞吐提升需要后续结合模型、HBM预算和更大batch验证，不能由本矩阵直接推出。

## 2. 固定条件与术语

| 项目 | 第一轮固定值/规则 |
|---|---|
| KV布局 | 紧凑656B/token，完整页128 token |
| MTP | MTP3，每请求4路query，每路Top2048 |
| 四路union token | 每请求2500–4000；采集实际值 |
| miss | 每请求四路去重后的union miss，不是四路miss引用数之和 |
| 性能SeqLen | 128K，即131072；功能冒烟先用16K |
| SFA heads | 32；64 heads/TP2待适配后独立扩展 |
| dense tail | 配置256，保留当前MTP逐query因果边界 |
| 输入 | correlated；多轮保留residency演进，记录实际miss而非只记录目标值 |
| 传输 | 真实Store、最大聚合率、不限制每WQE的subIO数 |
| URMA资源 | jetty=1，pipeline-mib=0 |
| 主矩阵切分 | lis-microbatch-size=0 |
| 不纳入变量 | 盘IO参数、direct_read对照、pipeline粒度扫描 |

每次运行记录实际Pool concurrency/workers、poll/worker/sibling绑核、设备/EID、
输入seed、代码版本和编译选项。第一轮不同时扫描这些参数；在固定资源策略下比较B和miss。
如果不同B需要不同worker配置，必须明确记录，不能当作完全相同资源条件下的扩展性结果。

初始PUT、输入校准、正确性oracle、Host D2H检查与清理全部位于性能计时区间之外。
PUT功能必须验证，但其初始化耗时不混入decode加载链，也不据此宣称PUT没有成本。

## 3. 主矩阵

主矩阵为4个batch size × 3个miss目标，共12个工作负载。每个点包含第4节的路径对照。

| Batch | 每请求union miss目标 | 每层总union miss目标 | 每层KV payload目标 |
|---:|---|---|---|
| 1 | 100 / 200 / 400 | 100 / 200 / 400 | 总miss × 656B |
| 4 | 100 / 200 / 400 | 400 / 800 / 1600 | 总miss × 656B |
| 16 | 100 / 200 / 400 | 1600 / 3200 / 6400 | 总miss × 656B |
| 32 | 100 / 200 / 400 | 3200 / 6400 / 12800 | 总miss × 656B |

例如BS32、每请求400个union miss，目标payload为8,396,800B/层，不含TopK、metadata与协议头。
校准存在允许误差，带宽和IOPS的分子一律取实际完成的miss/payload。

优先执行的最小性能子集：

- BS={1,16,32} × miss={100,400}，共6点。
- 确认功能、计时与解析口径后，再扩展完整12点。

补充边界：

- miss=0：测本地固定开销；当前联合脚本只支持100–500，需要补输入支持。
- miss=500：先在BS16/32测试，观察较高miss下的增长趋势。

## 4. 路径对照及实现状态

| 路径 | 执行内容 | 要回答的问题 | 当前状态 |
|---|---|---|---|
| 不卸载基线 | LI＋原生SFA | 正常计算链需要多久 | 已有同session入口 |
| Ready对照 | 真实LISSend＋预置reply的CopySFA | 去除远端等待后，本地增加多少工作 | 已有copy-source=ready入口 |
| 真实卸载 | LISSend＋Pool DU/gather/URMA回包＋CopySFA | 有多少远端开销最终暴露到完整链 | 已有copy-source=pool及store-endpoint入口，实机待验 |
| IO-only穿刺 | LISSend＋仅等待真实回包的AIV WaitReady | 从索引计算开始到拿齐回包需要多久 | 待补最小WaitReady路径 |

Ready对照仍真实发送命令，但CopySFA读取独立预置的completion/payload；真实回包必须在
链外等齐后才能安全复用。它不是已经实现通信完全掩盖的证据。

IO-only中的WaitReady不执行install、mirror更新或SFA。其msprof首尾区间包含等待核自身的
启动/收尾成本，需要另行说明。没有安装/消费时，不能为了重复测试伪造APPLIED：
须在计时外完成真实安装/消费，或使用新Session重新开始。

比较方法：

- `真实卸载链 − 基线链`：总体卸载增量。
- `Ready对照链 − 基线链`：本地融合、排序、发送等新增工作的综合影响。
- `真实卸载链 − Ready对照链`：在该调度下暴露的远端服务增量，**不是纯网络时延**。
- 各路径涉及资源竞争与流水变化，不把上述差值机械解释为互不重叠的阶段成本。

前三条沿用相同数学输入、状态起点和同session基线。Ready与真实卸载的状态轨迹也必须匹配；
只使用相同seed并不能保证校准结果相同，需要保存/核对输入标识及实际工作量。

## 5. 功能准入与调度扩展

| 阶段 | 配置 | 主要检查 |
|---|---|---|
| 无池算子回归 | CopySFA单测，BS1、miss100/400 | attention、656B安装、mirror、routes |
| 真实链冒烟 | BS1、16K、miss100、1层、eager | PUT_DONE、v4绑定、真实回包、APPLIED、DRAIN/CLOSE |
| 功能扩展 | BS4/16/32、miss100/400、4层、多轮 | 请求/层隔离、generation与物理槽复用、状态演进 |
| 主性能矩阵 | 第3节，128K、1层 | 单层稳定性能及相对基线增量 |
| 调度对照 | BS32、miss100/400、4层 | 一次BS32与两次BS16 LISSend，G0/G1重叠 |
| 多服务检查 | 两个独立DU端口、两个客户端 | 共享Store身份、连接隔离；通过后再测资源竞争 |
| GraphEx | eager功能通过后，同配置capture/replay | FX外部地址、实际流、跨轮依赖与正确性 |

调度对照中，基线LI采用相同microbatch切分，不要求单BS32和双BS16输出的TopK逐项相同。
多服务性能必须使用明确的CPU分配；不能把两个服务绑在同一批CPU的功能结果当作扩展性能。

先单步验证，再增加warmup/iterations。每次采集前核对SQ/CQ累计提交容量、reply槽复用和
输入轨迹长度；当前队列回收未完成，不预先给出可能越过容量上限的大迭代数。

## 6. 时延与吞吐统计

### 6.1 主要时延

设备性能以msprof为主，不以Python提交时间或Host等待函数时间代替设备链时延。

- 基线链：首个LI开始，到本次对应SFA结束。
- 卸载链：首个LISSend开始，到最后一个必需的消费者/完成节点结束。
  当前若APPLIED仍为独立节点，应计入完整功能链，同时可另报截至CopySFA的子区间。
- IO-only：首个LISSend开始，到所有本轮回包被WaitReady观察完成。
- 多层链按本次整段首尾计算，不把各kernel持续时间简单相加。

Pool侧计时使用Pool自己的时钟。两端绝对时间不能直接相减；按session、generation、layer、group
对应样本。Pool CQE是本地发送完成口径，不等同于NPU已观察completion或完成消费。

同session配对时去掉warmup、校准和oracle；保留相同的基线/卸载执行顺序并记录它。
重复采集检查稳定性，避免仅比较两次独立运行的最好样本。
统计报告包含mean、p50、p95；低样本数的p95仅供观察，不作可靠尾延迟结论。

### 6.2 带宽与IOPS

采用十进制GB/s；656B逻辑token IO与WQE数量是两个概念。

```text
IO-only payload_GBps = 实际KV payload字节数 / IO-only区间秒数 / 1e9
IO-only token_IOPS   = 实际union miss token数 / IO-only区间秒数
```

IOPS最终显示为整数。上述指标含索引计算与远端处理，是业务有效吞吐，不是裸链路带宽。
若另报按完整offload链计算的吞吐，应使用不同列名并明确分母，不能混用。
多样本吞吐优先按累计实际工作量/累计对应时长计算，而不是平均各样本的瞬时比值。
miss=0的IO带宽/IOPS标为不适用。

TopK字节、metadata字节、KV payload字节和总wire字节分开统计。
当前TopK每请求为4×2048×4B；v4首版仍保留原TopK offset对应的padding，
计算wire时须包含实际header、padding及发布写入，不能直接把payload当作总传输量。

### 6.3 细粒度诊断

诊断采集与主要性能采集分开，默认不开额外细粒度打点。详细表覆盖：

- LISSend设备时长、Pool classify/union、gather、回包提交及CQE。
- G0/G1的arrival/start gap、queue、reply区间、overlap与pair span。
- CopySFA实际miss wait、install/mirror推进与最终drain。

现有trace没有直接提供的阶段标为“待补”，不能由几个不相干的时间戳推算替代。
不同核的最大值不能相加；G0/G1的reply_us也不能直接相加当成整批IO时延。
CopySFA wait是各参与核开始运行后的局部等待，不代表整个网络往返。

## 7. 输出文件与终端约定

主CSV只保留关键数据，不写命令。建议字段为：

```text
bs,actual_union_tokens_mean_per_request,actual_union_misses_mean_per_request,
layers,microbatch_size,
baseline_chain_mean_us,baseline_chain_p50_us,baseline_chain_p95_us,
ready_chain_p50_us,
offload_chain_mean_us,offload_chain_p50_us,offload_chain_p95_us,
overhead_us,overhead_pct,
io_chain_p50_us,payload_bytes,io_payload_GBps,io_token_IOPS,status
```

`overhead_us`及`overhead_pct`按配对样本的完整链差值汇总，不能混用不同运行的分位数。
payload_bytes应注明为每层或整段累计口径；默认使用本条统计对应的完整区间。
实际union值分别报告每请求均值，详细表保留逐请求/逐轮计数。
尚未实现或未采集的IO-only指标留空，不填0；功能失败样本不进入性能聚合。

辅助文件保存完整配置、代码/编译版本、原始trace和详细诊断；不把它们全部塞进主CSV。
终端按以下方式输出：

1. 每条命令执行前打印等效复现命令，随后打印该case性能/错误。
2. 所有case结束后，重新集中打印纯性能汇总，不重复命令。

目前自动化矩阵调度和上述统一CSV仍属待实现项，先按现有脚本单点运行并确认采样格式。

## 8. 准入与待办

功能准入要求TopK/计划、payload、安装、mirror、attention及生命周期全部正确。
性能目标保持同工作负载下，卸载完整链相对基线回退不超过1%；同时报告尾延迟，
不能只凭单个kernel变快或p50改善宣布通过。细粒度诊断数据不用于取代主性能采集。

- [ ] 当前远端应用与共享Store联合功能链通过。
- [ ] 无池CopySFA与真实Store多服务连接检查点通过。
- [x] 缓存生成与独立索引测试入口支持BS=8/24（不拆microbatch）；单测按实际末组请求数读取并校验回包，日志输出group_requests。
- [ ] 在NPU上生成BS8/24缓存并运行QLI/LIS/LISSend对照，确认分组分别为[8]/[16,8]及多步正确性；联合链入口另行扩展。
- [ ] 最小6点矩阵完成，核对实际miss与输入轨迹。
- [ ] 补miss=0输入支持。
- [ ] 补IO-only WaitReady及计时外安全消费流程。
- [ ] 接入msprof解析、配对warmup剔除和合并CSV。
- [ ] 扩展完整12点、miss500边界与BS32调度对照。
- [ ] 多层、多轮、GraphEx与多服务功能验证。
- [ ] 在持续队列/框架接入完成后评估整网时延与batch提升。

## 9. CopySFA ready矩阵的现有入口

`copy-sfa-profile.sh`复用真实`test/test_copy_sfa_mtp_c8.py`，无Pool、无LISSend，
不生成或读取校准缓存。每轮在kernel外预置独立reply/payload/completion，并恢复固定
每请求union miss；依次运行CopySFA和原生SFA，保留attention、KV和mirror正确性检查。
这是单算子对照，不是第4节真实LISSend＋ready CopySFA联合链。

```bash
# 默认30点：BS=1/8/16/24/32，miss=0/100/300/500/1000/2048。
# 固定source-capacity=131072、MTP3、heads=32、dense-tail=256、单层eager、预置ready。
bash copy-sfa-profile.sh run npu:2 copy_sfa_run01

# 先验证非满16请求组；不修改默认矩阵。
BATCHES="8 24" MISSES="0 300" WARMUP=1 ITERATIONS=3 \
  bash copy-sfa-profile.sh run npu:2 copy_sfa_smoke01

# 已采集完成后，只重新汇总（子集采集应传相同BATCHES/MISSES）。
bash copy-sfa-profile.sh collect npu:2 copy_sfa_run01
```

默认warmup=1、iterations=3，与LI采集示例一致；正式尾延迟评估应增加样本。
先输出命令、每case性能和错误，末尾集中打印SFA/CopySFA平均设备时延，生成
`<输出目录>/sfa_results.csv`（时延、配对增量、payload、有效吞吐与status，无命令）。原始数据和日志位于
`<输出目录>/b<BS>_m<miss>/`，case失败继续下一点，汇总保留失败行、不填0时延。
`status=ok`只表示功能和解析完成，不表示性能达标；单算子gate也不代表整网准入。
miss=0的payload为0，IOPS/带宽留空；其余有效吞吐采用完整CopySFA kernel作为分母。

这次扩展只有Python/Shell与解析器，无需重编算子；BS8/24及miss300/1000入口已补齐，
仍需在NPU验证所有30点，不能把本地CLI、脚本和CSV解析检查当作设备通过。

## 10. 当前Pool CPU算法独立性能测试

入口与口径见[生产CPU benchmark](docs/remote_du_cpu_bench.md)。无需NPU或内存池服务：

```bash
bash test/run_remote_du_bench.sh --bs 32 --workers 32 --concurrency 2 \
  --misses 100,500,1000,2048 --warmup 5 --iterations 20 --csv tmp/pool_cpu.csv
```

直接使用生产Session，真实656B gather；32 worker另有32个固定merge helper。
每轮union miss保持指定值，输出Prepare/Gather/Commit及整批mean/p50/p95，
原始CSV和汇总CSV不含命令。生产gather包含routes打包及Install records生成；
不计URMA发送/CQE/NPU等待，不把历史replay或1152B gather微测当作当前生产基线。
