# Pool 单 worker ROI + SPE 闭环诊断

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](../README.md)。

目标是解释真实推理里 Classify/Gather 比单测慢的位置，采样本身不改算法、数据或绑核。
通过`--mode`选择远端卸载、本地卸载或不卸载，覆盖子进程的`ENABLE_OFFLOAD`，其它模型配置
仍由环境/SmokeConfig决定。默认开启DU reader预触页，允许off/read对照；不自动执行 A/B，
也不自动挑最慢端口。
默认启动A/B两个NUMA Pool、共八个DU端口，只采默认`19090/worker0`的主线程，helper仅
保留wall ROI、不采SPE/缺页。可用`--sample-threads main-helper`恢复旧主/辅双线程采样。
2026-10-20起，运行默认切到每DU内嵌Store和`urma_read + next_step_local`；旧数据若来自
shared/immediate，比较时须显式恢复相同路径，不能把后端变化当成采样本身的收益。

## 运行

需要 SPE 时应使用带符号的 Pool 构建。

```bash
cd /home/w00919836/scp-opt
PROFILE=1 bash test/urma_mock_pool/build.sh
python3 tools/profile_pool_inference.py --dry-run
python3 tools/profile_pool_inference.py --preflight-only --output tmp/pool-spe-check01
python3 tools/profile_pool_inference.py --output tmp/pool-roi-run01
```

## DU回包分段与旧高带宽基线

启动器支持`--du-pipeline-mib 0/0.5/1..64`，默认0.5，在DU_AND_GATHER和GATHER_ONLY均
启用固定MiB切段＋全部worker按token均分。`--du-reply-segments 1|2`默认1，
仅在前者设0时控制两种GET的原按请求job模式。两项均透传到A/B全部DU child，
放在wrapper的`--`之后。不修改模型JSON、DU并行度、worker数量、绑核、wire或NPU算子。
当前仍为`du-concurrency=1`、默认7个worker；本项没有顺带打开G0/G1并行。
`--no-perf`同样支持；local/baseline不启动Pool，因此该选项不生效。

在原有命令上仅变更该选项，保留自己的framework/remote-config/层数/容量等参数：

```bash
# 这里只展示新增选项；正式运行沿用原命令的其余配置，先dry-run检查。
python3 tools/profile_pool_inference.py --no-perf --du-pipeline-mib 0 \
  --output tmp/pool-pipeline-off --dry-run
python3 tools/profile_pool_inference.py --no-perf --du-pipeline-mib 0.5 \
  --output tmp/pool-pipeline-half --dry-run
python3 tools/profile_pool_inference.py --no-perf --du-pipeline-mib 1 \
  --output tmp/pool-pipeline-one --dry-run
```

确认后移除`--dry-run`。输出目录保持独立，不重复使用backing/连接。本轮需重编Pool；
旧二进制缺少`--du-pipeline-mib`或只支持GATHER_ONLY流水时，会在模型加载前报错；重编命令是
`bash test/urma_mock_pool/build.sh`（采SPE仍用`PROFILE=1`）。不用重编OPP/extension/框架。
`raw/commands.json`和`run-status.json`记录粒度和原段数选项；`raw/pool-a.log`/`pool-b.log`的
`REMOTE_DU_CONFIG ... du_pipeline_mib=0.5 pipeline_ops=DU_AND_GATHER,GATHER_ONLY`
以及`gather_chunk_tokens=799 gather_tasks=token_balanced`确认新路径生效。
旧`pipeline_mib=0`仅指旧benchmark，不能用它判断新流水是否关闭。

原两段模式沿用完整reply源区，按整组union miss数等分为前后两段；worker release发布进度，
poll确认该段涉及的请求都准备好后提前提交payload。两段仍严格按前半、后半顺序发送；前半有
慢请求会挡住后半。所有Gather和metadata准备结束后才发布一个最终completion；末条CQE
之前不复用源区，NPU不按段提前消费。新固定MiB路径也只有一个最终completion，不用中间
CQE复用源区。细节见[Pool说明](../test/urma_mock_pool/README.md)。

### 与high-bw-baseline的源码对照

本地标签`high-bw-baseline`解析到`c9dc4b4ae447d756a5c589581ed010bfee99ad5e`
（2026-07-30）。以下为该标签的`ProcessCommand`、`PostAggregateWrite`、`GatherExecutor`
与当前`Session/GatherRange`、`BasicPump`、`PollRemoteDu`的实现对照，不是本轮设备性能结果。

| 项目 | high-bw-baseline | 当前真实DU路径 |
|---|---|---|
| 请求内容 | NPU准备的block GVA＋block内token offset | DU_AND_GATHER收TopK；GATHER_ONLY复用已冻结plan |
| 数据布局 | 1024B CKV＋128B KPE，合计1152B/token | packed C8，656B/token |
| Gather分工 | 每个segment的token数量均分给全部Gather线程 | 两种GET默认每段token均分给全部worker；Classify/Allocate/Commit仍每请求独占 |
| CPU复制 | libc/NEON/SVE2可选，专用1024B和128B复制 | `GatherRange`逐token `std::memcpy(...,656)`；是否内联/向量化需看真实二进制 |
| 分段单位 | `--pipeline-mib`固定1..64MiB，段数随总量增长 | 两种GET的`--du-pipeline-mib`默认0.5MiB；设0才回退1/2段 |
| 供数及复用 | 两份注册bounce buffer交替复用 | 每context完整reply注册区；前后段直接写既定NPU offset，不再复制到另一份buffer |
| 流水顺序 | 发segment k后启动k+1 Gather；poll k的CQE，与Gather重叠；Gather完成才发k+1 | worker推进Gather，poll提前发就绪前缀；不等待中间成功CQE |
| 通道及完成 | 最多4个Jetty/lanes分条，每段每lane有CQE；最后另发completion并等CQE | 单Jetty，payload/metadata不单独报告成功CQE；最终有序completion有CQE |
| 索引与存储管理 | benchmark路径无当前Pool DU/共享plan/Store生命周期 | 含DU或共享plan、逻辑page查址、metadata及POST_REPLY；真实KV工作集可能大得多 |
| 工作量与统计 | 旧例支持BS64、最多32768 token/命令，单次传输可较大 | 每条网络命令最多G16；BS32分G0/G1，不能拿模型BS代替单包大小 |

两种GET均迁移固定MiB和token均分，不恢复旧SIMD、多Jetty或双bounce buffer。
DU_AND_GATHER的Classify/Allocate/Commit仍保持原任务划分。旧版按线程启动到最晚完成累加Gather时间；
当前`gather_window_us`含段间扫描其它context等空隙。旧`wire_GBps`包含poll观察延迟，当前
`completion_post_us`又仅标最终completion提交，不能拿两者当相同的纯网络带宽。

先在同版本、相同输入/IO桶/CPU分配下比较pipeline0/0.5/1的`reply_us/total_us` p50/p95/p99、
真实CopySFA剩余等待及完整chain；Gather GB/s单独计算，不能把网络重叠当成memcpy变快。
本机已验证生产Host状态机/字节及真实Store组合，未验证真实URMA流水、设备可见性或性能收益。

### 两种GET的任务划分

为复现用户此前确认的pipeline收益，优先迁移固定字节分段和token均分，而不是优先改
Jetty数量。DU/Classify/Allocate/Commit继续每请求独占；两种GET的Gather数据任务改为全组token序列。
Prepare后已知每请求miss前缀offset，在每个连续发送段内按token数划分W份，由原有W个
常驻worker执行；一个大miss请求也能由多个worker共同搬运，不再受每请求单job限制。
跨请求边界先定位一次offset并顺序推进，不能每token重新二分或扫描全部请求。

固定0.5/1MiB等粒度必须取整到完整656B token，并独立处理小尾段；不更改wire中的record
ordinal、staging偏移或实际IO顺序。GATHER_ONLY读取冻结plan，不再执行DU/索引更新；
DU_AND_GATHER在同一互斥token区间生成records和payload，routes由Prepare的原请求owner
在首段打包一次，不增加dispatch。State保持只读到最终CQE后的原Commit，不提前改owners。
段k完整release发布后poll提交WRITE，worker推进k+1；复用现有完整reply区而非另加一次
bounce copy。仍只在全部payload/metadata准备完成后发布最终有序completion，并在最终
CQE及原POST_REPLY/APPLIED边界后复用。零miss、小IO及正常退出必须有独立收尾路径。

首版可先保持顺序发送和现有单Jetty，不同时引入work-stealing或按段NPU消费。均分可缓解
请求IO不均、BS小于线程数及worker轮询多个请求的失衡，但不能消除线程被调度走或某段
自身访存长尾；这些仍需按Gather、最后发送尾巴和完整chain分别评估。
本轮优化不改变DU本身；必须将`du_us`与Gather/回包尾巴分开看，不能用GATHER_ONLY的带宽
直接推算含Classify的DU_AND_GATHER总时延。

## 单机／双机入口选择

不传`--node-rank`时仍运行`examples/dsa_demo/simple_test_1p.py`，不因继承了节点环境变量
自动变成双机。传`--node-rank 0`或`--node-rank 1`时，本机改运行`simple_test_2p.py`。
两台各执行一次本工具；不通过SSH启动对端、不共享backing，也不关闭另一台的Pool。
框架原有跨节点DP／EP通信及退出barrier保持不变，本工具只管理本机子进程。

双机参数：

| 参数 | 来源与校验 |
|---|---|
| `--node-rank` | 显式0/1才选择2p；CLI优先于继承的`VLLM_ASCEND_SMOKE_NODE_RANK` |
| `--master-addr` | 两台都填节点0可达地址；省略时读取`VLLM_ASCEND_SMOKE_MASTER_ADDR`，正式运行／dry-run不能为空 |
| `--master-port` | CLI → `VLLM_ASCEND_SMOKE_MASTER_PORT` → 29500 |
| `--sync-port` | CLI → `VLLM_ASCEND_SMOKE_SYNC_PORT` → 29600；必须与master端口不同 |

两个端口必须在1..65535；不传node-rank时不能单独指定这些CLI双机参数。
CPU-only的`--preflight-only`和`--analyze-only`不要求主节点地址，不发起跨机连接。
已解析的节点参数同步传入子进程argv和相应既有SMOKE环境变量，避免两者不一致；
父进程环境、DP/TP/MTP、模型／输入／图／profiler配置不改。

下面以DP16/TP1、每机8卡为例，两台均先设置相同模型／输入等配置：

```bash
export VLLM_ASCEND_SMOKE_DATA_PARALLEL_SIZE=16
export VLLM_ASCEND_SMOKE_TENSOR_PARALLEL_SIZE=1
export VLLM_ASCEND_SMOKE_MAX_NUM_SEQS=1
```

节点0在算子仓执行：

```bash
python3 tools/profile_pool_inference.py --node-rank 0 --master-addr <节点0可达IP> \
  --no-perf --framework-repo /home/w00919836/scp-va \
  --remote-config /path/remote-shared-node0.json \
  --payload-layers 78 --output tmp/pool-dp16-node0 --dry-run
```

节点1执行：

```bash
python3 tools/profile_pool_inference.py --node-rank 1 --master-addr <节点0可达IP> \
  --no-perf --framework-repo /home/w00919836/scp-va \
  --remote-config /path/remote-shared-node1.json \
  --payload-layers 78 --output tmp/pool-dp16-node1 --dry-run
```

两端核对后各自移除`--dry-run`启动。示例78层需替换为实际层数；backing容量仍需手工
按实际BS／长度配置，不随双机或数据集自动扩大。两台各用本机EID、NUMA／CPU／UB设备，
本机物理卡号均可为0～7，不能把节点1写成8～15；端口可以跨主机重复。
运行JSON副本补入`node_count=2`，源文件不修改；已有显式node_count必须是整数2，
否则在加载模型前拒绝。单机配置省略此字段即可同时用于1p/2p，设备/EID仍必须属于本机。

默认输出目录双机附加`-node0/1`，显式`--output`原样保留；共享输出盘也应选不同目录。
`Inference launch`、`raw/commands.json`和`run-status.json`记录host／入口／节点／rendezvous。
两端报告分别解析，本机ROI时钟校准不能拿来直接对齐另一台的SPE／时间戳。
`--mode local/baseline`同样支持node-rank选择2p，但仍不启动任何Pool。

本次只更新启动器及文档，不改框架、协议、注册buffer／FX参数或设备算子，不需要重编。
本地只验证CLI／命令、真实框架dry-run及配置路由，不能作为双机NPU／URMA／HCCL验收。

### 不加载模型的双机通信穿刺

在装有兼容PyTorch／torch_npu／CANN的环境，两台各选一张空闲NPU执行
[`tools/probe_ub_domain.py`](../tools/probe_ub_domain.py)。不启动Pool、不加载权重，不需要
EID JSON或重编我们的算子。它使用独立的两rank HCCL通信组，默认校验4KiB／1MiB／8MiB
的AllReduce与All-to-All；不是Host URMA连通性测试。

```bash
# 节点0：master-addr是节点0可被节点1访问的Host IP，不是NPU EID。
python3 tools/probe_ub_domain.py --node-rank 0 --master-addr <节点0可达IP> \
  --device npu:0 --physical-device 0 --output tmp/ub-node0

# 节点1：另一个终端／服务器执行。
python3 tools/probe_ub_domain.py --node-rank 1 --master-addr <节点0可达IP> \
  --device npu:0 --physical-device 0 --output tmp/ub-node1
```

默认TCP建链端口29700，两端可用`--master-port`改成相同空闲端口；两端的
`--sizes`／`--warmup`／`--iterations`必须相同。`--device`为当前进程
逻辑卡号，`--physical-device`仅用于npu-smi查询；设置了设备可见性时二者可能不同。
无法确定物理卡号可省略后者，不猜测映射。输出目录必须不存在，重跑请换新目录。
可先用`--dry-run`检查参数，或用`--inventory-only --physical-device 0`仅采本机拓扑。

两端分别查看`summary.txt`；失败会标出IMPORT／SET_DEVICE／TCP／HCCL／具体collective等
阶段，更多信息在`worker.log`。默认通信超时120秒，另有worker总时长180秒门禁；
通过`--timeout`调整，硬门禁为该值加60秒。超时仅终止本工具自己的worker进程组。

**成功仍标为`HCCL_PASS_UB_UNCONFIRMED`**：只说明选中两卡的HCCL操作及数据校验通过，
不证明实际走UB、不认证MC2或全部卡的互通。拓扑命令不可用会记录UNAVAILABLE；
`spod-info`在不同产品／版本的支持有差异，查询不到不能判定不在同一域。非默认的
Super Pod ID只作参考，还需核对实际跨机通道及物理／逻辑域配置。
`channel-evidence.txt`从独立日志目录筛出少量候选行；支持列表里出现UB不代表本次使用UB，
没筛到也不代表未使用UB。工具不强制协议或伪造SuperPod ID，继承现有HCCL配置。

传结果时只需两端的`summary.txt`、`topology.txt`、`channel-evidence.txt`、`result.json`；
原始`plog/`和`worker.log`留在本机。INFO日志和Python同步会影响计时，报告中的wall时延
仅作粗略穿刺，不作纯链路性能或模型MoE性能结论。本地仅验证CLI／报告／失败路径，
真实跨机设备正确性与实际UB通道仍待远端验证。

## 默认新路径与显式回退

JSON省略策略字段时，框架和本工具均采用：

```json
{
  "graph_capture": "startup_pad",
  "put_transport": "urma_read",
  "put_visibility": "next_step_local"
}
```

这是策略片段，不是完整EID配置。已有JSON显式指定的字段不会被覆盖；要使用新默认，
删除旧`put_visibility=immediate`等字段或显式改成上面的值。budget仍需按原规则提供
`reserve_budget_tokens`，设备/EID仍使用原probe结果。

默认`--store-mode embedded`，每个DU child自持独立Store及长期MR。启动器从原JSON
生成`<output>/raw/remote-shared.json`：给本次DU端口对应条目填写同一DU host上的配对
Store端口，并补齐缺省策略；模型实际读取此副本。原JSON不改，物理卡/EID/DU endpoint
不改，未在本次启动列表中的条目不改。`--dry-run`打印实际映射但不写副本、不启动服务。
直接手动运行模型时不会经过此端口适配，必须自行在JSON里填写正确的每卡Store endpoint。

回退只改需要的部分：

- 只回退本步绑定等待：JSON设置`"put_visibility":"immediate"`，可继续使用内嵌Store。
- 回退旧parent共享Store：脚本加`--store-mode shared`，JSON设置`"put_visibility":"immediate"`。
- 回退TCP PUT：JSON同时设置`"put_transport":"tcp", "put_visibility":"immediate"`；
  如需旧runtime捕获，再显式设置`"graph_capture":"runtime"`。可同时选择shared后端。

`shared + next_step_local`、`tcp + next_step_local`在加载模型前拒绝，不静默降级。
`--mode local/baseline`仍完全忽略这些Pool/JSON参数，不读远端配置，不改变原生路径。

## 同入口运行不卸载与本地卸载基线

每次调用只启动一次模型，三种模式分别运行，不并发加载三份权重。

| `--mode` | 推理路径 | 子进程 `VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD` | Pool / 远端 JSON |
|---|---|---|---|
| `remote`（默认） | hbm_full_remote_shared，LISSend/远端回包/CopySFA | `1` | 启动Pool、传入remote-shared.json |
| `local` | 本地DRAM卸载，LIDU/KSC/SFA | `1` | 不启动、不读取 |
| `baseline` | 原生DSA，LI/SFA，不卸载 | `0` | 不启动、不读取 |

例如保持同一模型、DP/TP、prompt、BS、生成长度与target图设置，仅切换路径：

```bash
# 模型内部profiler可同时用于三条路径；不需要Pool SPE采样时远端加--no-perf。
export VLLM_ASCEND_SMOKE_ENABLE_PROFILE=1
python3 tools/profile_pool_inference.py --mode baseline \
  --framework-repo /home/w00919836/scp-va --output tmp/model-baseline-01
python3 tools/profile_pool_inference.py --mode local \
  --framework-repo /home/w00919836/scp-va --output tmp/model-local-01
python3 tools/profile_pool_inference.py --mode remote --no-perf \
  --framework-repo /home/w00919836/scp-va \
  --remote-config /home/w00919836/scp-opt/tmp/eid-probe-run01/remote-shared.json \
  --payload-layers 18 --output tmp/model-remote-01
```

先加`--dry-run`查看命令及生效的卸载开关。`--mode`优先于继承的`ENABLE_OFFLOAD`；
双机节点／rendezvous按上节解析。其余环境不改，包括模型路径、DP/TP、MTP、BS、
数据集、图模式、LAUNCH_BLOCKING与模型profiler。
`local/baseline`自动跳过Pool采样，不需要`--no-perf`、Pool二进制、perf、EID文件、Pool端口或
Store backing容量；不检查或关闭已经运行的其它Pool。误带`--remote-config`时打印忽略提示，
不把它传给模型。Pool部署/采样参数在这两个模式下不生效。

输出保留`raw/model.log`、`raw/commands.json`（实际模式和模型配置环境）、`raw/build.json`、
`run-status.json`与小型`summary.txt`。无Pool模式明确标记`POOL_DISABLED`，不调用SPE解析器，
也不将缺失的ROI/overlap视为零时延。模型内部profile与输出token仍按SmokeConfig自身的
`profile_dir/result_dir`落盘；既有`run_name`区分baseline、本地offload和remote shared。
这些日志与模型结果路径不同，不把模型加载总耗时当作稳态decode时延。

当前SmokeConfig的**原生不卸载基线不启用draft MTP图**，卸载模式则可能开启。
若要仅对比卸载带来的差异，可在三次运行前统一设置
`VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=0`，target图仍由`VLLM_ASCEND_SMOKE_RUN_MODE`控制。
脚本不擅自替你改变该开关；比较前核对模型日志中的`mtp_graph_enabled`。
三条路径生成结果不保证逐token一致，TopK顺序和浮点累积差异需单独按正确性流程对拍。

## Reader 预触页与缺页 A/B

当前历史数据已固化到 [pool_gather_baseline.md](pool_gather_baseline.md)。新版本在Bind后
预触PUT_DONE有效KV页；Refresh复用原映射并仅预触新增页。不预触未使用backing、
不锁页、不保证TLB/cache常驻、不修改Gather，也不增加逐ROI系统调用。
所有DU进程各处理自己的映射，同进程worker共享页表，不各自预触。

```bash
python3 tools/profile_pool_inference.py --du-store-prefault off --output tmp/pool-prefault-off01
python3 tools/profile_pool_inference.py --du-store-prefault read --output tmp/pool-prefault-read01
```

两次保持模型、输入、CPU/NUMA、SPE period等参数不变，分别使用全新输出/backing。
默认read；直接启动wrapper时同样在`--`之前加`--du-store-prefault read|off`。
直接启动DU二进制可设置`REMOTE_OFFLOAD_DU_STORE_PREFAULT=read|off`；wrapper显式选项
优先于继承环境。只需重编Pool/Store Host程序，不需重编NPU算子或框架。

冷路径日志`DU_STORE_PREFAULT_BEGIN/END`含PID、bind/refresh、实际方法、新增系统页数、
字节数和耗时。优先`MADV_POPULATE_READ`；不支持时回退逐系统页只读触页并标记fallback，
其它失败返回控制面错误。范围按系统页对齐、合并、去重；不代表申请了同等字节的新物理内存。
重复Refresh应显示新增0；有新PUT页时仅处理增量。大绑定可能增加启动耗时，应观察日志。

脚本默认`--page-faults on`，自动另启一个perf进程，在与SPE相同的目标TID上采
`minor-faults,major-faults`、period=1、`--clockid mono`，独立保存`faults.data`。
所有请求的采集器收到enable ACK后才放行Session；无热路径syscall。
软件事件本身仍有采集干扰，on/off两组必须用相同设置；可用`--page-faults off`关闭。
它和SPE的DTLB事件是不同指标。预触发生在冷绑定，通常早于worker采集启动，
因此此报告用于确认Gather残留缺页，不是统计预触阶段全部缺页。

看`page-faults.txt`：按stage/op/layer/row/IO桶统计缺页数量、有缺页ROI比例、
有/无缺页的exclusive wall分布、Gather有效payload GB/s，以及最慢20个Gather。
嵌套ROI只归属最内层，helper不加到主线程；IO分布不同时不能仅比组分位数。
先比较minor faults，再比较Gather wall和`hotspots-gather.txt`中的DTLB条件weight。
有缺页不等于这些缺页解释了全部时延，内核SPE样本数更不等于缺页数/内核时间。

缺页时间戳加本轮校准delta后关联ROI（不使用历史7ms常量），沿用fixed-delta假设；
边界附近可能误归属。LOST、采样THROTTLE、提前退出、解码数量或时钟不匹配标为INCOMPLETE。
旧数据没有fault记录时输出NOT_COLLECTED，不输出0。
`--analyze-only`支持重解析；`--partial`只裁剪SPE，缺页依然读取独立记录并明确标识范围。
原始逐ROI结果在`raw/roi/<session>/roi-page-faults.csv`，上传64KiB封顶的小型报告即可。
`raw/commands.json`、`build.json`保留模式、命令、仓库revision/dirty状态及Pool build ID；
不覆写历史基线，不提交巨大的perf或解码JSON。

`build.sh` 会继续调用 `build_store.sh` 构建 wrapper。运行前停掉**自己**占用相同端口的旧
Pool；工具只报告端口冲突，不会停止其它进程。需要 Linux ARM64、SPE PMU、带 Python
scripting/SPE decode 的 perf，以及 readelf/addr2line/objdump。perf 权限不足会在模型加载
前报错，不自动改 sysctl。libc 缺少 debuginfo 时仍显示 DSO/IP/可用符号和短反汇编；源代码
行号可能是 `??`，不能把它当成“没有热点”。

新机器先跑 `--preflight-only`：需要 C++17 编译器（默认 `c++`，可用 `--cxx` 指定），
工具在 output/raw/preflight 中编译独立 CPU 探针，执行8段约12ms的真实读写，每段间隔27ms。
每段使用独占256KiB地址范围，按样本地址识别阶段，而不是先按时间认领再证明时间正确。
它使用与 Pool 相同的 CNTVCT/Frequency 实现，验证目标线程身份、时间尺度、阶段边界、
起止 monotonic 偏移的稳定性；不是 Pool/Gather 性能测试。此模式不需要模型、EID配置或
Pool 二进制，不启动任何服务；仍需按机器指定有效的A/B CPU集合与`--profiler-cpu`，
单池机器可传`--pool-count 1`。
完整运行也自动执行同样预检，失败时不会开始加载模型。短预检不能替代真实 worker 的
绑核与长窗口质量检查，实际采集结束仍会再次校验 Session 起点。
不加 `--preflight-only` 时，通过预检自动继续启动 Pool 和整网，无需人工第二次启动。

## 两组 NUMA Pool 与采样端口

默认部署如下，每组一个wrapper，内部每DU一个独立Store/backing；不跨NUMA分配。

| 组 | NUMA | Host UB / EID index | Store端口 | DU端口 | CPU集合 |
|---|---:|---|---:|---|---|
| A | 0 | udmac0d1e3 / 0 | 19080–19083 | 19090–19093 | 2-17,21-36,40-55,59-74,78-93 |
| B | 2 | udmac1d1e3 / 0 | 19084–19087 | 19094–19097 | 192-207,211-226,230-245,249-264,268-283 |

每组总预算默认64GiB、128 requests，因此两组共128GiB容量；embedded按DU数量均分
字节预算并向下页对齐，requests采用ceil配额（四DU时各32）。不是每个DU各64GiB。
启动会实际写预触并注册整个预算；不是只预留VA，注意物理内存/pin容量和启动耗时，
可先缩小`--store-bytes`并增加`--pool-start-timeout 300`。共同使用18层、
C=131072、c1/w7、TopK L3、index default、THP madvise。`--store-bytes`设定A及B默认容量，
`--pool-b-store-bytes`可独立覆盖B。每组NUMA/cpuset由wrapper再次检查、绑定；不跨节点借核。

原有`--numa-node/--pool-cpus/--store-port/--du-ports/--du-devices/--du-eid-indices`用于A；
B用`--pool-b-numa-node/--pool-b-cpus/--pool-b-store-port/--pool-b-du-ports/--pool-b-du-devices/--pool-b-du-eid-indices`。
`--pool-count 1`只启动A，恢复单Pool部署；默认`--pool-count 2`。
embedded中`--store-port`是起始端口，逐DU递增，B未指定时紧接A的最大Store端口。
也可用`--store-ports 20080,20082,20084,20086`及`--pool-b-store-ports ...`指定非连续端口，
长度必须与对应DU列表一致，同下标配对；不能同时传同组起始端口和列表。
所有Store/DU端口跨A/B检查冲突并等待就绪，采样记录使用目标DU自己的Store端口。
shared回退保留A19080/B19081的默认值，所有DU指向各组首Store端口。

```bash
# 两组都启动，只有19094对应的worker0主线程被采集；模型仍只启动一次。
python3 tools/profile_pool_inference.py --sample-port 19094 --dry-run
python3 tools/profile_pool_inference.py --sample-port 19094 --output tmp/pool-b-worker0-01
# 只用A（单池旧部署）
python3 tools/profile_pool_inference.py --pool-count 1 --output tmp/pool-a-only01
```

`--sample-port`必须对应本轮实际会连接的NPU；脚本不根据卡号猜测连通性，也不修改EID。
选择的是该端口的`--sample-worker`主线程，不是poll线程；端口只存在于配置文件却未被本轮
使用时，不会自动切换其它端口，结束报告会提示目标worker未连接/没有ROI。
框架`remote-shared.json`的`devices`仍以**物理NPU号**索引。默认DU19090→Store19080、
DU19091→Store19081、…、DU19097→Store19087；运行副本自动按本次端口列表适配，旧probe
文件中共用一个Store endpoint也可作为输入，不需要重新扫描EID。
同一条目的`pool_eid`必须来自对应Host UB设备的真实探测结果；不能照抄另一组EID。
可用卡不需要连续。启动前校验本次服务端口涉及的全部条目；JSON里其它端口的条目不改动。
`--dry-run`在配置文件存在时也会打印并检查该映射；不会连接任何DU端口。

默认通过`-t worker_tid`采样一个已绑核的线程，不使用system-wide `-C`采整核其它进程。
启动采集时读回目标TID affinity，确认只含所选Pool CPU集合中的一个逻辑CPU。
`sample-target.json`保存实际TID/CPU、Pool、NUMA与端口；helper的wall仍可观察，
缺页CSV将未采线程标成NOT_SAMPLED，而非0。旧报告无此文件时按原主/辅采样解析。
profiler进程的CPU从两组Pool及其SMT siblings之外选择。

每组独立保存`raw/pool-a.log`、`pool-b.log`和对应dry-run日志。脚本等待两组全部端口
就绪后只启动一次模型，任一组异常会停止本次模型并清理本次启动的两组进程。
embedded的每DU backing保留，不删除、不停止其它用户的进程；路径带`.du-PORT`。
`commands.json`记录模式、输入JSON路径、配对端口、各backing及实际启动命令。

模型在 `/home/w00919836/scp-va` 下只启动一次：

```bash
python3 examples/dsa_demo/simple_test_1p.py \
  --remote-shared-config /absolute/output/raw/remote-shared.json
```

**除卸载分支外原样继承远端环境**；`--mode remote`显式设置子进程`ENABLE_OFFLOAD=1`，
不设置 DP/TP、batch、MTP、prompt、采样或 profile 配置。
这些配置仍由用户的远端环境/SmokeConfig 决定。主日志在 `raw/model.log`，脚本每30秒
打印一次存活状态。默认启动/模型/收尾超时分别120/3600/60秒，可用对应 `--*-timeout` 更改。
先前开启的 LAUNCH_BLOCKING、框架 debug、profiling 会影响测量，脚本不会擅自关闭。

可更改 `--framework-repo`、`--remote-config`、`--pool-wrapper`、`--pool-binary`、
`--sample-port`、`--sample-worker`、`--period`。用 `--help` 查看其它部署参数。
perf 自动选择 Pool 物理核之外且在当前 cpuset 内的 CPU，也可以指定 `--profiler-cpu`；
这不保证它与框架 CPU affinity 不重叠，需结合保存的 CPU_PLACEMENT/threads.txt 核对。

每次使用全新 output 目录与各组独立的 `/dev/shm/offload-numa-N-roi-...` backing，绝不执行
`rm -rf /dev/shm/offload-numa-0`。为避免异常 DMA 未排空就 unlink，backing **保留**，路径写在
`precheck.txt`。正常断链及进程退出确认后，手工删除该次记录的backing文件即可。

## 暂停perf，只运行Pool与推理

```bash
python3 tools/profile_pool_inference.py --no-perf \
  --remote-config /home/w00919836/scp-opt/tmp/eid-probe-run01/remote-shared.json \
  --output tmp/pool-no-perf-01
```

仍自动启动两组Pool和一次模型、检查端口/NUMA配置、保存日志并清理本次进程；
单池仍用`--pool-count 1`。`--no-perf`跳过SPE与minor/major fault采样、时钟校准、
profiler CPU选择、debug符号门禁及perf后处理，不需要perf可用。
不会传`--du-profile-dir/port/worker`，因此worker不等待ROI采样握手。
采样端口/worker参数在该模式下不生效，但Store/DU配置映射仍会检查。

保留`--du-classify-timing`与`raw/overlap-{port}.csv`，因此这不是“关闭所有打点”的基线。
`summary.txt`明确标记`PERF_DISABLED`及运行成败，不把缺失采样当成零事件或时钟校准通过。
不与`--preflight-only`或`--analyze-only`组合使用；框架自身的msprof/torch profiling配置
仍原样继承，不会被此开关关闭。不需要为这个Python开关重新编译Pool。

## 时序和干扰边界

1. 只读检查二进制选项/符号、SPE、perf 权限/解码/TIME_CONV、磁盘、tmpfs、THP、绑核配置。
2. 启动 Pool；通过本机监听状态检查，不向 DU 端口发送 TCP 健康探测，避免消耗建链。
3. 启动模型一次；目标 Session 的主/辅线程创建后，图外写 `ready.json` 并等待采集器。
4. 自动 `perf record -t main_tid -D -1 --control=fd:...`（可选包含helper），收到 `enable` ACK 后，
   写 `enabled` 放行最终建链确认。其它端口不等、不记录新增 ROI。
5. SPE 连续采完整窗口（包括轮询），离线以 TID+ROI 时间过滤。默认采样 period=2048，
   **不是2048Hz**；load/store、jitter、虚拟计数器 timestamp 均启用，不预先筛 miss。
6. 正常客户端 DRAIN/关闭并完成推理后，停止本次 Pool；Session join 主/辅线程后写 ROI。
   最后 SIGINT 停本次 perf 完成解析。不以“一段时间没有请求”推断推理完成。

启停、文件、TID查询都在冷路径。热路径仅计数器读数及线程私有的预分配记录写入，
没有新增逐 token 打点、锁、malloc、printf 或系统调用。每个主/辅线程固定65536条，
溢出丢弃并记录 dropped，不能覆盖旧条目后伪装完整。

ARM ROI 用 `CNTVCT_EL0`，SPE 用 `ts_enable=1,pct_enable=0`。解析读取 perf 原生
`PERF_RECORD_TIME_CONV` 做相同转换，并用启动时的 monotonic 区间及 CNTFRQ 检查尺度。
缺少转换、不一致、丢包、ROI未落盘均标为 INCOMPLETE，不拿两个不同时间域直接相减。
转换按 perf 的 uint64 运算处理回绕。新采集不要求 perf 与 monotonic 原点相同：
分阶段预检通过后，将本轮起止锚点测得的 `perf - monotonic` 均值保存为 fixed delta。
SPE和ROI始终使用同一份TIME_CONV，不做额外平移；只有关联overlap.csv时为命令时间加delta。
`--clock-tolerance-us` 默认20，控制阶段关联证据精度、锚点读取窗口、起止偏移变化、
真实Session起点相对预检的偏移变化。旧数据没有分阶段校准证据时仍保留原5ms检查，不能
把其它机器或其它运行的校准文件复制进来绕过检查。
**当前明确假定整网采集期间delta固定**：报告标注 `clock_policy=fixed_delta_assumed`。
阶段预检和Session起点可验证，但未独立验证整个推理窗口的漂移；不能将其表述为全程已证明。
时间校验与解码独立：即使时钟无法关联，也保留解码样本数、目标线程样本数、时间范围、
TIME_CONV参数、ready锚点和偏差。此时 ROI association=NOT_RUN，不再误报“没有SPE样本”。
SPE AUX 由标准 `perf script --itrace=M` 解码，只统计 memory events，不混合 instruction、
cache、TLB 合成事件重复计数；Python callback 输出明确字段，避免从对齐文本猜列号。
部分服务器 perf 的 `i1i` 导出缺失数据地址，即使采到大量样本也不能按地址关联阶段。
新解码缓存为 `samples-memory-v1.jsonl`，保留但不再读取旧 `samples.jsonl`，无需删除原始数据。

## 单独验证时钟关联

只验证CPU，不启动Pool/推理，不要求EID或vLLM：

```bash
python3 tools/correlate_pool_spe_clock.py --cpu 0 --output tmp/spe-clock01
# 保留原始数据后，可按更严格的误差要求离线重新判断，无需重新采集
python3 tools/correlate_pool_spe_clock.py --analyze-only tmp/spe-clock01 --tolerance-us 5
# 完整采集脚本的预检失败目录也可直接重分析，不启动 Pool/模型
python3 tools/correlate_pool_spe_clock.py --analyze-only tmp/pool-spe-check0
```

重分析结果看目录根部的 `clock-summary.txt`、`clock-details.txt`；原始 `summary.txt`/
`diagnostics.txt` 属于之前的运行，不由此命令更新。完整采集目录的校准结果会更新到
`raw/preflight/clock-result.json`。预检通过后，使用新的 output 目录启动原整网采集命令；
重分析本身不会恢复先前已终止的 Pool/模型启动流程。

CPU必须在当前cpuset内且尽量空闲；容器建议 `--pid=host`。仅认证此次测试的CPU/配置，
不能自动推广为所有NUMA/所有CPU都没有偏移。异构PMU可显式指定 `--pmu arm_spe_0`。
探针用内核预触页，避免用户态初始化目标地址的样本污染；各段地址始终独占且不复用，
读写前后用屏障限定操作，访存地址先决定阶段，再与该段CNTVCT边界比较。

对于某段，若SPE相对ROI的偏移为d，则所有该地址段样本必须满足：

```text
max(sample_time) - F(phase_end) <= d <= min(sample_time) - F(phase_begin)
```

报告每段的这个可行区间、边界差、样本数，以及所有段的交集。不会拟合一个偏移再把
样本强行移回ROI。每段至少100条样本，且每段可行偏移区间都落入默认±20us才PASS；
可行区间与容许误差不相交或无共同偏移为FAIL，样本不足、边界证据不紧、身份/采集失败
为INCONCLUSIVE。PASS表示在指定精度内获得支持，不代表零误差，更不是任意短ROI的保证。

独立脚本只需回传 `clock-summary.txt`（16KiB）与 `clock-details.txt`（32KiB）。完整采集
通过相同算法自动预检，证据保存在 `raw/preflight/clock-result.json`，摘要归入diagnostics.txt；
不需要手工复制独立验证结果。工具不更改系统权限、时钟、THP、Pool算法或业务热路径。

## 采集区域

| ROI | 内容 |
| --- | --- |
| FULL_PREPARE | 工作区 Activate、ClassifyUnion、AllocateMissSlots |
| CLASSIFY_UNION | 主/辅归并、等待helper、ClassifyMerged；不含 Activate/Allocate |
| HELPER_WAIT | 主线程真正等待本次 helper 的区间；不是空闲轮询 |
| MERGE_HELPER | helper 实际 MergeQueries；不含等待新任务 |
| GATHER | GatherPayload，含token寻址、records写入及656B memcpy；区分 DU_AND_GATHER/GATHER_ONLY |
| COMMIT_PREFETCH | 索引提交和下一状态的 Prefetch；含可能的工作区 memcpy/锁 |

DU 路径 phase2 的 routes 打包、Poll线程处理、其它worker、URMA下发/传输均不在 GATHER
区间内。本轮不把它们伪装成 memcpy。每条ROI记录 generation、layer、group、stable row、
io_count，PID/worker/session由目录和ready.json确定。分类结束前的helper/wait尚不知道
最终miss数，其io_count为0，不以这个0推断请求没有IO。

Prepare包含Classify，Classify包含Wait：报告同时列 inclusive/exclusive wall time；
SPE样本只归属最内层区间。helper与主线程并行，不能把两者时长再相加。
GATHER的GB/s以**该worker这条请求**的 `io_count*656 / gather_us` 计算，不套用整组IO量。

## 输出与判断

只需传回五个文件，总计不超过384KiB：

- `summary.txt`（64KiB）：阶段/层的wall分布、同IO量桶内样本分类、质量检查、已有overlap指标。
- `slow_requests.txt`（64KiB）：最慢ROI与命令，包含generation/row/layer，便于定位。
- `hotspots.txt`（128KiB）：ROI内PC/DSO/符号、可用源行与短反汇编；**不排除libc**。
- `precheck.txt`（64KiB）：预检、配置、日志尾部及失败原因。
- `diagnostics.txt`（64KiB）：预检与真实 Session 的采集/解码/时钟/ROI独立状态、
  TIME_CONV、ready.json、样本数量及线程/事件分布、样本时间范围、ROI数量/丢失、
  perf/decode日志尾部。即使ROI关联失败，也优先传回这个文件。

短预检只需传回 `summary.txt`、`diagnostics.txt`、`precheck.txt`；编译失败的完整日志在
`raw/preflight/build.log`。诊断为 decode=OK 且 decoded_samples=0 才表示解码输出确实为空；
decode=FAILED 时不能当成零样本。主采集的时间错误不阻止其他端口 overlap CSV 的统计。

可关联到同轮命令时，还输出 `after_this_worker_gather_to_CQE_us`。它包含其它worker尚未
完成的工作和Poll/回包/完成观察，不是纯网络时延；未匹配时为 `n=0`，不猜对应关系。

服务器 `raw/` 保留完整日志、perf.data、samples-memory-v1.jsonl、ROI CSV、内存映射、CPU位置、
全部端口的原overlap CSV。不要把这些大文件推送进Git。重新分析不启动模型或Pool：

```bash
python3 tools/profile_pool_inference.py --analyze-only tmp/pool-roi-run01
```

完整模式扫描JSON时打印 `SPE_SCAN_BEGIN/END`，中途约每10秒打印已读字节/总字节、
百分比、累计样本数与经过时间。`stage=DIAGNOSTIC` 是质量诊断的第一遍扫描，
`stage=ROI_ANALYSIS` 是ROI关联的第二遍扫描；每遍计数独立，不能将其相加当样本总量。
partial保留原 `PARTIAL_SCAN` 进度，筛选后的小文件扫描显示 `stage=ROI_FILTERED`。
如果没有完整缓存，先显示 `SPE_DECODE_BEGIN`；perf解码成功后才开始JSON扫描。

### 分阶段热点（完整与 partial 共用）

`hotspots.txt` 不再取跨阶段的全局 Top30。每个 Session 中，ClassifyUnion 和 Gather
分别输出用户态 Top12 PC，其它阶段用户态各 Top4；内核态和未知域分别另列 Top3，
不让内核样本挤掉用户态热点，也不展开内核反汇编。同一PC跨层、跨IO桶聚合，避免复制循环的样本被
分散后挤出榜单。partial 的时间包络内与边界ROI仍分开排名，不混淆覆盖情况。
另外生成 `hotspots-classify.txt`、`hotspots-gather.txt`，各最多64KiB，方便直接回传。

每个PC包含：该阶段样本占比、load/store、DTLB/L3 miss及支持字段的样本数、latency
weight分布、op/layer/io_count桶分布、访存区域和代表地址、源码行与短反汇编。相同PC的
符号解析在Session内复用。保留libc；无法定位符号时仍输出PC，不把它过滤掉。
零/缺失地址与非零但不在region/maps中的地址分别计数，不再统一显示unknown/zero。

首轮、大miss全部保留；`io_bucket=2000`表示该worker当前请求的 `io_count` 在
2000–2099，不是整组总IO。Classify尚未得到最终miss数，桶仍为NA。PC的sample_share
不是耗时占比，latency weight不是wall ns，supported=0表示NA，不表示没有miss。

### 访存条件分布与快慢 ROI 对比

已有 `samples-memory-v1.jsonl` 可直接重新 `--analyze-only`，不需要重新采样或解码。
新增统计不改变 Pool 热路径，也不默认丢弃首轮：

1. `hotspots-gather.txt`、`hotspots-classify.txt` 中，每个热点PC按访问区域、load/store、
   DTLB hit/miss/NA/other拆分样本数与weight分布。保留weight=0；缺失weight不填0。
   因此可以比较同一源加载PC在DTLB hit和miss条件下的latency，而不是混合不同指令。
2. 阶段开头分别汇总user/kernel/unknown域的样本及地址分类（backing、reply、索引等）。
   旧缓存没有cpumode，域由DSO名称判断；不能确认的保留unknown，不能据此判断系统调用来源。
   地址归属优先使用regions，其次采集时maps；非零未映射地址不当成缺失地址。
3. `roi-memory-compare.txt`（最多128KiB）在同session/stage/op/layer内比较快慢ROI。
   Gather按每请求IO数每100一桶；Classify不按尚未可靠提供的miss数分桶。
   每组至少8个ROI，使用排序后下标 `floor((n-1)/4)` 与 `floor(3*(n-1)/4)` 的wall值
   作为Q25/Q75；fast为不高于Q25，slow为不低于Q75。阈值相同的组不强行拆分。
   展示各组wall和实际io_count分布、有样本ROI数、样本密度、域分布，及快慢共用的
   Top4用户态地址类别和Top3用户态PC的条件weight。无样本ROI保留在分母中。
   为限制回传大小，最多展示Q75最高的32组，并打印全部/有效/展示组数；其余仍留在原数据中。

DTLB miss与数据缓存miss可能同时发生，条件weight差异不是TLB的独立成本，
更不能相加成wall time。稀疏KV读取缺乏跨token/跨层复用，LLC miss高本身不是失败指标；
L3信息仅辅助观察，而且NA不能当成命中。重点是同IO量下源读取/目的写入的等待变化，
以及是否能用足够多的并发访存掩盖延迟。所有样本比例均不是精确PMU事件率。

partial输出 `roi-memory-compare-partial.txt`，只比较WITHIN_SAMPLE_SPAN内ROI，
仍不认证完整采样；不能用部分前缀的快慢分组推断整个运行。

### 解码超时后的 partial 分析

若 `perf script` 超时但已经生成大量 `samples-memory-v1.partial`，可直接使用其已完成前缀：

```bash
python3 tools/profile_pool_inference.py \
  --analyze-only tmp/pool-spe-check-full0 --partial
# 手动解码使用其它文件名时，显式指定各 Session 目录下的文件名
python3 tools/profile_pool_inference.py \
  --analyze-only tmp/pool-spe-check-full0 --partial samples-memory-v1.manual.partial
```

此模式不会运行 `perf script`，不重命名 partial，也不生成完整解码缓存。开始读取时固定
文件长度，只处理该字节前缀；末尾未换行的残行忽略，中间损坏的 JSON 报错。允许原解码
继续追加，但不要同时重新启动解码、截断或覆盖输入文件。每约10秒打印扫描字节数、
完整样本数与ROI样本数。整个前缀只扫描一遍，仅ROI内样本写入临时磁盘文件供后续分析，
退出时关闭删除；不会把全部样本加载进内存，也不另存全量JSON副本。

输出为 `summary-partial.txt`、`diagnostics-partial.txt`、`hotspots-partial.txt` 和
`slow_requests-partial.txt`，不会覆盖原完整报告。质量标记始终为 `PARTIAL` 或
`PARTIAL_INCOMPLETE`；命令成功退出只说明 partial 分析成功，不认证完整采集。
分阶段文件对应 `hotspots-classify-partial.txt`、`hotspots-gather-partial.txt`。

每个线程分别统计样本时间包络，ROI标为 `WITHIN_SAMPLE_SPAN`、`BOUNDARY_OVERLAP`、
`OUTSIDE_SAMPLE_SPAN` 或 `NO_THREAD_SAMPLES`。包络不等于连续覆盖证明，不能排除
空洞/乱序解码；边界ROI单独汇总热点。报告列出各stage/tid的覆盖数量及实际有样本的
首尾ROI（generation/layer/group/row）。未覆盖的ROI不能解释成“没有访存”。
wall time和overlap统计仍来自完整CSV，SPE热点仅来自已解码前缀，两者范围不同；
不能据此推断整轮热点占比或整个尾延迟分布。时钟、PID/TID、ROI丢失门禁仍然保留。

建议先看 GATHER_ONLY 相近 io_count 的层间 wall time，再看对应ROI的 DTLB/cache样本和
访存地址属于KV backing、reply、token→slot、owners还是工作区；最后看热点PC是否落在
memcpy实际load/store、索引查询或helper等待。只得到libc符号时，不凭猜测归因。

SPE是采样，不是perf stat：不输出伪精确miss率/IPC；硬件或perf不支持的字段标NA，
样本少于100标low_sample。latency weight不是wall ns，不能求和解释总耗时。
L3字段只有解码确实报告L3的样本才计数，L1命中不能被解释成“L3 miss=0”的完整统计。
单worker没有覆盖的时间仍可能来自其它worker、调度或回包；无法从一次采集独立证明
TLB因果，也不能把Pool CQE当成NPU已观察completion。

本地验证覆盖生产CPU回归与临时解析/启停检查；Mac开发机不能执行真实SPE/URMA/NPU，
服务器首次运行仍需确认TIME_CONV、样本质量和正常DRAIN。未改变模型图、设备地址或wire ABI。

参考：[perf ARM SPE说明](https://man7.org/linux/man-pages/man1/perf-arm-spe.1.html)、
[perf控制通道](https://man7.org/linux/man-pages/man1/perf-record.1.html)、
[Linux perf时间转换](https://github.com/torvalds/linux/blob/master/tools/perf/util/tsc.c)。
