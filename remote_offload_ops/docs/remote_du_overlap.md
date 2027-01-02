# Pool Gather/DU 统计、G0/G1 重叠与最小 Classify 计时

## 0. 只看每条KVGet命令耗时

不需要开启Classify或内部细分。当前四个Poll时间戳配合成功提交时复制的IO/字节计数，
没有向DU/gather/URMA热路径添加额外时钟调用、日志或同步。适用于当前真实Pool的
DU_AND_GATHER和GATHER_ONLY，原始CSV不区分操作码，按端口/连接/generation/layer/group定位。
离线分析可用模型拓扑或显式层号拆分两类，不改Pool采集格式，见0.1.3。

在wrapper现有启动命令的 `--` **之后**加入：

```bash
--du-overlap-csv '/tmp/kvget-run01-{port}.csv'
```

wrapper将 `{port}` 替换为DU端口，例如20000、20001分别生成
`/tmp/kvget-run01-20000.csv`、`/tmp/kvget-run01-20001.csv`。
多端口未写占位符时，也会自动在扩展名前添加 `.端口`，例如 `kvget.csv` →
`kvget.20000.csv`；单端口未写占位符则保留原路径。目录须预先存在，避免多个子进程
写同一CSV。`--dry-run`中的 `REPRODUCE_COMMAND` 可以检查实际路径。
直接启动 `urma_mock_pool` 时传实际文件名，它不展开占位符。

完成本轮推理、正常停止或断开连接落盘后：

```bash
python3 test/analyze_du_overlap.py /tmp/kvget-run01-*.csv \
  --per-command --warmup-steps 0 --output /tmp/kvget_latency.csv
```

支持只有G0的小batch，不需要凑G0/G1。输出每条完整命令一行，保留来源文件、session、
generation、layer、group及原四个时间戳；各端口和总体打印p50/p95/p99/max，并列出
总耗时最大的10条命令。不同输入文件独立统计warmup/连接身份，不会跨端口配对。
warmup按每个文件/session/layer/group的前N条命令排除；定位启动长尾时先用0。

`KVGET_SLOW`只是按 `total_us` 降序选出的最多10条记录，**不是超时、错误或超过阈值的
告警**；只有两条完整命令时，两条都会显示这个标签。输出CSV始终包含全部保留的完整
命令，不受终端10条上限影响。需要终端也逐条打印时使用：

```bash
python3 test/analyze_du_overlap.py overlap.csv \
  --per-command --print-all --warmup-steps 0 --output kvget_latency.csv
```

此时标签改为 `KVGET_COMMAND`，按来源文件、连接、first_seen时间排序，不再重复打印
最慢10条；仍保留分位数汇总。`commands`是保留的完整命令数，`warmup_skipped`和
`incomplete`分别报告剔除预热与缺少完成时间的数量；采集端容量丢弃仍看 `dropped`。
这只是离线解析输出开关，不向Pool热路径加入逐请求打印，无需重编任何二进制。

| 输出 | 定义 |
| --- | --- |
| total_us | 首次看到命令commit generation → 观察到末条completion WRITE成功CQE |
| reply_us | Start接收成功返回 → 上述CQE；与原G0/G1的reply_us口径一致 |
| queue_us | 首次看到generation → Start接收成功返回；包含上下文等待及Start内部校验/发布，不是纯排队 |

同一条命令满足 `total_us = queue_us + reply_us`。这里一条命令是一个network group，
可以包含最多16个请求；不是单个token IO、单个batch row的worker时间，也不能除以batch
就当作单请求时延。样本从Pool首次观察开始，不能测到此前的网络传输或poll线程未被调度
的时间；终点是Host观察CQE，不是NPU观察ready或SFA完成。CQE之后的CPU Commit也不计入，
它若延误后续命令可体现在后续queue中。缺少时间戳的未完成命令保留在原CSV，解析时单列
`incomplete`，不补零；容量耗尽仍以原 `dropped` 报告。

每个DU端口对应一个子进程；建链后的DU/selection路径固定一个Poll线程，独占本连接
SQ/CQ，负责命令观察、G0/G1状态推进、回包提交和CQE回收。
`du-concurrency=2`只增加在途上下文，不新增Poll线程；DU/gather由该连接自己的常驻worker
池执行。八个端口就是八个Poll线程，与使用一个或两个Host UB设备无关。
`--cpu-affinity auto`优先给每端口独立的poll物理核；允许集合核数不足时与本服务worker0
共用逻辑CPU，日志标记`poll_shared=1`，不会借用其它端口的worker核。手工模式会把同一个 `--poll-cpus` 列表
复制给所有端口，可能让八个Poll线程争抢一个核。可通过 `MEMPOOL_CPU_PLAN` 和连接建立后
的 `CPU_PLACEMENT role=poll` 核对。当前真实DU路径只用 `--poll-threads 1`，不是增加该值
就能并行推进同一条SQ/CQ。

只解析旧延迟数据无需重编。要采集下述IO/字节计数，需重编Pool：
`bash test/urma_mock_pool/build.sh`，重启服务并使用新CSV文件名；OPP/extension/框架无需重编。
解析器兼容旧CSV，新增计数列留空，不从配置猜测实际miss数量。

### 0.1 逐命令IO数量与传输字节

开启`--du-overlap-csv`即记录，不依赖`--du-classify-timing`。计数只在回包链post成功后
由Poll线程复制到预分配Host记录；不改wire ABI、注册区或发送顺序。

| 字段 | 定义 |
| --- | --- |
| requests | 当前命令实际包含的请求数（不是配置的最大BS） |
| io_count | 当前回包`missCount`：各请求四路query去重后的搬运token数之和 |
| payload_bytes | 本次提交的有效KV字节；当前为`io_count × 656` |
| metadata_bytes | 实际metadata WRITE长度，包括header、offsets、records、routes及其对齐padding |
| completion_bytes | 末条completion WRITE长度，当前为8B，不是completion slot的分配尺寸 |
| reply_bytes | `payload_bytes + metadata_bytes + completion_bytes` |
| write_wqes | 当前命令全部URMA WRITE WQE数；1段有payload时3，2段且至少2条miss时4；零payload时2 |

`io_count`不是query的miss引用次数，也不是WQE数；跨请求不去重。GATHER_ONLY每层
搬运自己的KV，所以各层都计数，即使它们复用同一selection plan。零miss仍有metadata
和completion传输。这里的字节仅统计Pool→NPU的URMA应用数据，不含入站TopK/命令、
TCP控制面/PUT、链路包头、重传、注册区未发送的空洞或整块预留容量。

`--per-command`的CSV和逐条终端输出保留以上字段；每个输入文件及多文件ALL汇总输出
`KVGET_TRAFFIC`，给出IO/字节/WQE总量。汇总仅包括剔除warmup后、具有完整时间戳和
全部计数的命令；`counted_commands/unknown_commands`区分新旧CSV，未知不补成零。
原始CSV中成功post但未收到CQE的记录仍保留提交量，不纳入完成命令汇总；post失败
可能部分发送，但计数保持空，不声称掌握实际成功字节数。G0/G1配对CSV也保留
`g0_*/g1_*`计数列，避免将两组不同负载的时延直接比较。

分段模式下计数在最终metadata/completion提交成功后汇总，包含此前成功提交的payload段；
若只提交部分payload后失败，整条命令的计数仍为空。`completion_post_us`仍是最终
completion提交时刻，不是第一段payload开始时刻；不能用post到CQE的区间推算整份payload
的传输带宽。`reply_us/total_us`保持原起止口径，不新增分段时钟或改变CSV列。

例如BS16、每请求100个union miss，对应`requests=16, io_count=1600,
payload_bytes=1049600`，不是1600个WRITE WQE。多个命令可重叠，不能用IO总量除以
各命令reply_us之和冒充整体吞吐；下面的速率明确按命令服务区间定义，不是整机链路吞吐。

### 0.1.1 带宽、KVOp/s 与 DU 时延

无需重编或重新采集，更新分析脚本即可处理已有`overlap-{port}.csv`。在算子仓根目录运行：

```bash
mkdir -p tmp
python3 test/analyze_du_overlap.py overlap-*.csv \
  --per-command --model-config /path/to/model/config.json \
  --output tmp/du_commands.csv \
  | tee tmp/du_bandwidth.txt
```

每个输入文件是一个独立端口身份，`source`保留输入路径；不同目录下相同端口号的文件
不会自动合并。一个文件中的不同session仍分别识别命令和预热。逐命令模式**默认
`--warmup-steps 1`**，按文件/session/layer/group去掉第一条；`--warmup-steps 0`
恢复全部首轮加载，原G0/G1配对模式仍默认0。缺少完成时间的保留记录单列
`incomplete`。这些数量同时按输入文件和总体报告，空文件也保留在端口表内。
这里比较的是已记录的完整命令，不能把空记录直接解释成服务空闲。

逐命令CSV追加以下字段，原有列及G0/G1配对模式保持不变：

| 字段 | 计算与单位 |
| --- | --- |
| payload_reply_GBps | `payload_bytes / (reply_us × 1000)`，不含queue的有效服务带宽 |
| payload_total_GBps | `payload_bytes / (total_us × 1000)`，含queue的有效服务带宽 |
| kv_reply_Mops | `io_count / reply_us`，单位百万KVOp/s |
| kv_total_Mops | `io_count / total_us`，单位百万KVOp/s |
| accepted_to_final_post_us | `completion_post_us - accepted_us` |
| final_post_to_cqe_us | `completion_cqe_us - completion_post_us` |

GB/s为十进制，按有效KV payload计一次，不把读写乘二，也不含metadata。
一个KVOp是一个请求、一个layer的一个token条目搬运；四路query共享miss去重后只计一次，
不同请求、layer、TP rank各自实际发生的传输分别计数。它不是命令数/s，也不是生成token/s。
当前656B布局下，`GB/s = MKVOp/s × 0.656`；实现分别读取实际`payload_bytes`和
`io_count`，不会用656强行补齐缺失字段。

各端口和ALL的`KVGET_RATE`输出每种速率的`samples/mean/p50/p95/p99/max`，以及：

```text
service_weighted_GBps = Σ有效payload_bytes / (Σ对应服务时间_us × 1000)
service_weighted_Mops = Σ有效io_count / Σ对应服务时间_us
```

分子和分母始终取同一批有效样本；零payload且耗时大于0的命令计为0速率并纳入均值。
`unknown_commands`表示缺少该计数，`zero_duration_commands`表示计数已知但对应耗时为0；
它们的速率为NA、CSV留空，不产生inf或虚假的零带宽。旧CSV仍可分析延迟。
`service_weighted`是时间加权的**命令服务速率**，不是整个进程或并发端口的实际吞吐，
不与各端口带宽相加来推算整机吞吐；ALL也按所有有效命令计算，不取端口均值的均值。
统计不依赖不同端口绝对时钟对齐。

原`KVGET_TRAFFIC`仍只汇总全部traffic字段已知的命令；有命令但计数全部未知时总量为NA。
端口表的IO/payload覆盖率分别计数，不要求其它traffic字段齐全；只要某端口的对应计数
存在缺失，其完整总量显示NA，不把已知子集当完整负载。空端口的已完成命令/流量总量为0，
服务速率和时延为NA。

DU开销读取已有`classify_union_mean_us/max_us`、可选classify detail和index workspace计时，
逐命令模式也保留detail。`KVGET_DU`分别列出recorded/missing/zero/positive数量，并单独
报告非零样本的mean/p50/p95/p99/max，避免shared层的零值稀释Classify数据。
它不会通过零值猜测操作码，也不会补出未开启`--du-classify-timing`的历史数据。
Classify字段是每命令内请求worker的mean/max，**不等于整组完整DU时延**，也不包含全部
slot分配、路由构建等工作；index字段只覆盖当前实现已有的索引工作区阶段，不能当完整Commit。
跨命令的分位数和均值以命令为样本，不按请求数重新加权，不累加不同worker的最大值。

两段新增时间与queue相加得到total，但它们不是纯CPU/网络分解：分段流水的
`accepted_to_final_post_us`内部已经可能发生payload传输，`final_post_to_cqe_us`
只覆盖最终post返回到Host观察CQE，包含poll观察延迟，不能用来除整份payload计算链路带宽。
自动整组Gather中，后续shared继承同组初始first_seen，queue含内部串行排队；
后续layer的total增长不直接表示该层Gather或传输自身变慢。

### 0.1.2 端口均衡与文本结果

终端可重定向为上面的`tmp/du_bandwidth.txt`，无需上传逐命令大文件也能先看：

- `KVGET_PORT_SERVICE_TABLE`：命令数、IO/payload完整总量、计数已知的命令数、零payload数，
  以及两种加权GB/s和两种加权MKVOp/s。
- `KVGET_PORT_LATENCY_TABLE`：total/reply的p50/p95/p99，Classify mean/max非零样本数和p50/p95。
- `KVGET_PORT_BALANCE`：命令数、IO/payload总量、加权服务速率和total p95的跨端口均衡；
  `min_source/max_source`分别标出对应极值文件，便于找到重负载、低带宽和高尾时延端口。

这里CV是**Coefficient of Variation（变异系数）**，不是covariance（协方差）：

```text
cv_pct = 100 × population_stddev(各有效端口的指标) / mean(各有效端口的指标)
max_over_mean = max(各有效端口的指标) / mean(各有效端口的指标)
```

各端口等权；CV越接近0、max/mean越接近1，指标越均衡。有效端口少于2个或均值为0时
两项均为NA；未知指标不补零，`valid_ports/missing_ports`给出覆盖率。
例如`cv_pct=1～8`表示端口指标的总体标准差是均值的1%～8%，不是某条命令耗时
波动1%～8%，也不意味着每个端口都落在均值±8%内。整段汇总的离散通常不大，仍可能
存在少量高尾时延或同一轮的跨端口失衡；需要同时看max/mean、p95/p99和具体命令。
流量均衡、服务速率均衡、尾时延均衡是不同维度：不同负载或不同layer组成的端口不能
仅凭CV判断谁更快，所有端口一起慢也可以有低CV。未完成命令、丢失采集及预热过滤也会
影响端口可比性，应先看`KVGET_INPUT`和采集端`dropped`。
上述`KVGET_PORT_BALANCE`标为`scope=whole_run_NOT_step_layer`，只供总体核对。
要判断某一步某层的单端口加载长尾，应该使用0.1.4的逐次离散度，不能用总体CV代替。

完整命令始终写入CSV，终端默认只列最慢10条；需要逐条终端数据时再加`--print-all`。
正式CPU解析回归沿用已有入口：

```bash
python3 -m unittest discover -s test -p test_du_overlap.py
```

这些验证检查Host记录器及离线统计，不代替真实URMA通信、NPU可见性或算子性能验证。

### 0.1.3 分开看纯Gather与DU，默认剔除首轮

主要关注两项，不把混合结果当成同一工作量：

- **纯Gather**：`kind=GATHER_ONLY`的`reply_us`分位数、`payload_reply_GBps`和
  `kv_reply_Mops`，以及对应跨端口CV。reply仍包含Gather、流水发送和CQ观察，
  不是单独CPU memcpy时间；后续shared继承组起点，优先看reply而不是含内部等待的total。
- **DU＋Gather中的DU**：`kind=DU_AND_GATHER`的`KVGET_DU`、Classify detail及已有
  index工作区计时；这些并不覆盖完整DU。不能用DU＋Gather的reply减去另一层纯Gather的
  reply来估算DU，也不能用不同命令的分位数相减，或把不同worker的最大值相加。

已有CSV没有操作码，脚本**不会用Classify为0/缺失猜测纯Gather**。需要二选一：

```bash
# 当前hbm_full_remote_shared路径：从实际模型config的indexer_types推导。
python3 test/analyze_du_overlap.py overlap-*.csv --per-command \
  --model-config /path/to/model/config.json --output tmp/du_commands.csv \
  | tee tmp/du_bandwidth.txt

# 没有模型config时，明确列出所有运行DU_AND_GATHER的CSV payload层号。
# 例：full/full/full/shared/shared/shared/full/shared/shared：DU层为3、7。
python3 test/analyze_du_overlap.py overlap-*.csv --per-command \
  --du-layers 3,7 --output tmp/du_commands.csv | tee tmp/du_bandwidth.txt
```

`--model-config`支持顶层或`text_config`下的`indexer_types`，只适用于当前
`hbm_full_remote_shared`拓扑：每个full开一组，**首个shared的回包运行DU_AND_GATHER**，
后续shared为GATHER_ONLY（包括无需独立命令触发的自动Gather）。CSV的`layer`是
**接收KV的payload层**，不是发起LISSend的full源层。例如full/full/full/shared/shared中，
第2层发起选择，但CSV第3层才是DU_AND_GATHER，第4层是GATHER_ONLY。

两种配置不能同时使用。显式`--du-layers`会把其它观察到的层视为GATHER_ONLY，调用者须
提供完整正确的DU层列表；模型拓扑模式则将full层或超出模型范围的记录列为UNKNOWN并警告。
不提供配置时全部为UNKNOWN，只保留旧的混合汇总，不能据此声称区分了Gather与DU。
不要将该拓扑推导直接套用到full卸载本地、只上传miss plan等其它placement。

终端保留`kind=ALL`混合汇总供总量核对，同时追加两类各自的总体统计、逐端口服务/时延表
及均衡度；异常层另列UNKNOWN，不混入两类统计。逐命令CSV和`KVGET_COMMAND/KVGET_SLOW`
追加`command_kind`，原始输入CSV和G0/G1配对CSV不改。
均衡度增加`reply_p95_us`、`classify_union_mean_p50_us`和`classify_union_max_p95_us`；
后两项仅取有记录的正值，不将shared的零值稀释进去。Classify未开启时对应数据为NA，
需要重采才有该计时，不会从服务时间反推。

默认首轮过滤在按类型拆分之前，独立应用于每个文件/session/layer/network group，
并按generation顺序取前一条，不是假定`generation=1`就代表整模型的第一步。
两组网络命令和每个shared层的首轮加载均会剔除；`warmup_skipped`按原始命令计数，
不因两种类型或ALL汇总而重复累计。这里只是“每个序列首个已采集命令”的代理：
CSV没有显式decode-step，若中途开始采集，就不一定对应真正的首个decode step，
此时应显式用0或按所需窗口预筛选，不能称为准确剔除了模型首轮。

### 0.1.4 先比较同一步同一层，再汇总离散度

诊断“某一次加载过慢，可能拖累其它rank的MoE”时，应先计算同一次加载的跨端口
离散度，再对这些离散度取平均、最大和分位数，而不是先把每个端口整段平均。
例如两端口的两层时延为`A=[1000,100]us、B=[100,1000]us`，两个端口整段指标相同，
总体CV为0；逐层均是均值550us、总体标准差450us、**CV约81.8%**，最大−平均450us、
最大−最小900us。逐层CV的平均值和最大值也都是81.8%，不会相互抵消。

```bash
python3 test/analyze_du_overlap.py overlap-*.csv --per-command \
  --model-config /path/to/model/config.json --sequence-balance \
  --output tmp/commands.csv | tee tmp/sequence_report.txt
```

无需重编或修改Pool。逐命令模式原统计保持不变，额外生成
`tmp/commands_sequence.csv`（也可用`--sequence-output`指定），每行是某个
`forward_epoch/layer/command_kind/metric`的跨端口比较。只比较同层，不将不同shared层
或DU＋Gather层混在同一次比较里；DU和纯Gather的离散度分别汇总。
没有模型config时可用`--num-layers 78 --du-layers ...`，层数必须是target模型实际层数，
不能从观察到的最大payload layer猜测。

**对齐边界：**当前真实remote_shared/SelectionSession约定：

```text
G = 连接固定network group数（1或2）
P = ceil(num_layers × G / 8) × 8
generation = forward_epoch × P + layer × G + group + 1
```

脚本按每个输入文件的全部原始记录（含被过滤首轮与未完成命令）校验并推断G，
有歧义时要求`--network-groups 1`或`2`，不擅自选择；该显式参数应用于所有输入连接。
不匹配此generation编码的旧协议/单算子测试CSV不能强行套用。
每个文件必须只有一个session；追加了重连/多轮运行的文件需要先按session拆开。
输入端口必须来自**同一次推理、相同forward epoch语义**，不能把不同运行或不同起点
凭行号凑在一起。编码校验本身不能证明文件来自同一轮运行。
forward epoch不是生成token编号，也不一定从0连续出现；缺失步骤、PAD capture或
prefill造成的空洞不会以“第N个完整命令”方式补齐，因此不会使后续步骤错配。

一个cohort是同一forward epoch、同一payload层的所有预期端口。
BS32时每端口须有该层G0/G1的完整记录；端口层级`reply_us`取最早accepted到最晚CQE，
`total_us`取最早first_seen到最晚CQE，**不把G0/G1并行时长相加**。
IO和payload按两组求和；Classify max取两组最大值，Classify mean按实际requests加权，
缺少组大小则mean留空。只有G0时保持原逐命令口径。
固定G=2的连接若因动态B/PAD而不再发送某组，当前CSV无法单独证明它与采集缺失的区别；
该端口层级仍按不完整处理，不擅自补零，稳态比较优先采用各端口有效组数稳定的窗口。

逐cohort CSV保留：

- `mean/stddev/cv_pct/max_over_mean/min/max/spread/max_minus_mean`：
  `spread=max-min`，`max_minus_mean=max-mean`，时延指标的单位为us；
  不同metric单位不同，IO为token数，带宽为GB/s。
- `min_source/max_source`及最大值端口的`io_count/payload_reply_GBps/reply_us`：
  对照是否因为它搬得更多，还是相近IO下服务明显更慢。对于带宽指标，max端口是最快者，
  不是最慢者；判断加载长尾以reply/total时延指标为主。
- `expected_ports/observed_ports/valid_ports/complete/missing_sources`：
  某个端口缺组、缺完成时间或某指标未知时，该metric不纳入总体离散度汇总，不补零。
  不完整cohort仍留在CSV供诊断；所有端口都没有完整命令的事件无法从完成记录重建，
  还须看原CSV的`incomplete`和采集端`dropped`。

终端`KVGET_SEQUENCE_BALANCE`对每种层类型、每个metric分别输出逐cohort CV、
最大−最小、最大−平均、最大/平均、最慢时延等统计量的**mean/max及p50/p95/p99**，
每个完整cohort等权，不按IO量或耗时加权，不先平均端口。`complete/incomplete`
给出有效比较覆盖率；全零均值的CV留NA。
`KVGET_SEQUENCE_SLOW`分别列出CV与最大−平均最大的前5项，直接定位epoch/layer/端口。

若**确认这些文件来自同一Host monotonic时钟域**，可再加`--same-host-clock`，输出：

- `arrival_skew_us`：跨端口最早/最晚first_seen的差。
- `completion_skew_us`及`last_completion_source`：跨端口最终CQE的偏斜及最后完成端口。

绝对时间按`session_ns + timestamp_us × 1000`重建，不直接比较各进程相对时间列。
未显式确认时偏斜留NA；跨主机不能直接比较monotonic时间。
最长服务时延端口不一定最后完成：可能另一个端口晚到，或后续shared在Pool内排队。
Host CQE也不等于CopySFA消费完成。高逐次CV/大绝对差是优化候选，不是已证实的MoE等待
或可实现收益；尤其自动Gather可能已被前面层的计算掩盖。应将候选epoch/layer/端口
对应到同轮设备时间线，确认数据ready和CopySFA/MoE等待的关系后再判断收益。

### 0.2 在线慢 Gather 门禁（可选）

重编 Pool `bash test/urma_mock_pool/build.sh`，在 wrapper 原命令的 `--` 后追加
`--du-slow-io`。不需要重编 OPP、Torch extension 或框架，也不要求开启 overlap CSV；
两者可以一起用，原 CSV 列和起止语义不变。
日志带 `pid/session_ns/layer/group/generation`，多个端口及重连不会只靠 generation 混在一起。

门禁固定为：**GATHER_ONLY，3000 ≤ io_count ≤ 4000，total_us > 200**。
这里 io_count 是一条命令中所有请求的搬运 token 总数，不是每请求数量，也不是 WQE 数。
例如 16 请求各 200 miss 是 3200 IO、2,099,200B；不是 3200 个 URMA WRITE。
仅对成功观察到最终 CQE 的完整命令输出 `KVGET_SLOW_ONLINE`；它不是在途超时探针，
长期未完成/失败的命令不会靠这个门禁输出。`DU_AND_GATHER` 不在本轮门禁内。

输出分为以下互不重叠的墙钟区间，按下表顺序相加得到 `total_us`（显示值有舍入）：

| 字段 | 范围 |
| --- | --- |
| queue_us | 首次观察命令 → Start 返回；包含上下文/plan 等待、metadata 快照复制及唤醒 |
| dispatch_us | Start 返回 → 本组 Gather 开始发布 worker job |
| worker_start_us | 开始发布 → 第一个 worker 进入 Gather |
| gather_window_us | 第一个 worker 进入 Gather → 最后一个 worker 离开 Gather |
| gather_observe_us | 最后一个 worker 离开 Gather → poll 观察全组完成；包含 worker 完成发布、poll 调度/循环延迟 |
| reply_prepare_us | poll 观察完成 → 最终回包 post 开始；包含 header 写入和诊断计时快照汇总 |
| final_post_us | 构造并提交最终 WRITE 链的 Host 调用时间 |
| cq_observe_us | 最终 post 返回 → poll 观察最终 CQE；不能当成纯网络传输时间 |

`reply_us = total_us - queue_us`。额外的细分字段是上述区间的子集或重叠视角，**不要再次相加**：

- `metadata_copy_us`：StartFrozen 中复制有效 metadata 前缀的时间，是 queue 的一部分。
- `worker_max_us`：最长单个 worker Gather 墙钟；`worker_start_max_us`：最晚进入 Gather
  的 worker 相对 dispatch 的延迟。二者未必属于同一请求，不可相加。
- `last_worker/last_request/last_row`：最后完成 Gather 的主 worker 编号、命令内请求位置、
  stable pool row；对应 `last_worker_start_us` 和 `last_worker_gather_us` 才属于同一请求。
  worker 编号可用该进程 `CPU_PLACEMENT role=du` 查回 TID/绑定 CPU。慢者不一定是 Gather
  最长者，也可能只是启动最晚。
- `post_calls_us`：该命令所有 post 调用之和。分段回包时可能与 worker Gather 重叠，
  不能再加到总时间；`final_post_us` 只含最后一次 post。

CPU Gather 的有效带宽定义为：

```text
payload_bytes = io_count × 656
gather_GBps = payload_bytes / gather_window_ns
           = payload_bytes / (gather_window_us × 1000)
```

这是十进制 GB/s、按有效 payload 计一次，不用 `total_us/reply_us` 代替 Gather 时间，
也不把读+写乘二冒充有效吞吐。它包含 worker 分批启动及 Gather 期间被抢占造成的空隙；
不是线程 CPU time、内存控制器带宽，也不能证明慢因是 DRAM。其他组的 Gather/URMA DMA
可能同时进行，因此它是本命令服务带宽，不是整个设备的饱和带宽。

实现约束：

- 默认关闭。worker 启动时选择模板，关闭时 Gather 内无读时钟调用。
- 开启后，poll 在每条新命令首次观察时读时钟；只有符合 IO 范围的 GATHER_ONLY 才采集
  worker/metadata/post 边界。每个活跃请求只在 GatherPayload 前后各读一次时钟，不逐 token 打点，
  不读取 thread CPU clock、getrusage 或 sched_getcpu。
- worker 计时随已有 completed release/acquire 发布；不新增 worker 锁、通知或日志。
- poll 只复制固定大小记录到容量 256 的 Host SPSC 队列；满则丢诊断，继续服务。
  后台线程每 10ms 查看并打印 stderr；记录中的时间是事件时间，不是打印时间。
  它在 poll 单核绑核之前创建，继承当时的允许 CPU 集合，不保证有独占核。
- 退出打印 `KVGET_SLOW_SUMMARY selected=... dropped=...`。输出阻塞只阻塞日志线程，
  但日志线程仍会消耗 CPU/缓存；关闭连接时 join 也需等待日志排空，不能让输出接收方无限阻塞。
  因此仍建议比较关闭/开启结果，不声称诊断零开销。
- 不修改 wire、注册 buffer、CQ 顺序、worker 分工或休眠策略。

### 0.3 Worker 全路径：切出、等待与竞争审计

当前生产路径是 `PollRemoteDu → SelectionSession/Session → Job → Worker → completed →
PollRemoteDu → URMA/CQE → POST_REPLY`，不是旧独立算法 harness，也不是普通 GatherExecutor。

| 位置 | 主动阻塞/切出风险 | 竞争或串行因素 |
| --- | --- | --- |
| 线程初始化 `BindAndReport` | affinity/gettid/getcpu、sysfs 读取、stdio 可进内核 | 仅启动执行，不是逐请求成本 |
| 步边界 `StepGate::WaitIfParked/Wake/Park` | mutex + condition_variable；Linux 上可能 futex 睡眠/唤醒 | 主 worker 和 merge helper 共享门；一次 notify_all 唤醒全组，恢复执行受调度影响 |
| 步内扫描 `Job::submitted/completed` | 忙轮询，无 sleep/yield | 一个 worker 按固定顺序扫描其多个 job；同 worker 上的前一个任务未返回，后任务就不能开始 |
| DU phase 1：可选 `IndexWorkspace::Activate` | `normal/l3` 模式有 lock_guard，可等待 | 未命中会复制整张 C×4B 索引，消耗缓存/内存带宽；default 不走该工作区 |
| DU ClassifyUnion | helper `Wait()` 是 acquire 忙等，不是条件变量 | 主线程 q0/q1 与 SMT sibling q2/q3 并行；helper 被抢占会拉长主线程等待 |
| GATHER_ONLY phase 2 | GatherRange 中没有显式锁/分配/系统调用；每条 memcpy 656B | page table/token 随机读、连续写回包；缓存/TLB、NUMA、worker/其它进程/DMA 共享带宽 |
| completed 发布及 poll 观察 | worker release、poll acquire，不休眠 | 等所有请求；submitted/completed 同处 Job 头部会有 cache-line 所有权交接，不能宣称完全无核间通信 |
| 回包 SQ/CQ | provider post/poll 内部是否 syscall/锁需在服务器核实 | 同连接一个 poll 独占 SQ/CQ，无 worker 争 CQ mutex；c2 并不增加 poll 线程 |
| CQE 后 phase 3 | `IndexWorkspace::Commit` 可等待 mutex；Prefetch 用 try_lock 不等锁 | Commit/下一层 Prefetch 占 worker；context 未 Finish 不复用，可拖下一条 queue；另一组也会争带宽 |
| poll 每 256 轮控制面 Tick | `recv(MSG_DONTWAIT)` 是系统调用但不是等待数据的阻塞读 | 无数据也有系统调用开销；收齐 REFRESH 后 BindPages/Store RPC/映射和 ACK 可阻塞，不是仅一个非阻塞 recv |

特别注意四点：

1. helper 在 **GATHER_ONLY 时也会忙轮询**，并未自动让出其 SMT 执行资源。
   当前主核与 helper 被要求是同一物理核的不同逻辑 CPU；因此“worker 各绑独立物理核”
   不代表该 worker 独占物理核。BS 小、Gather 不需要 helper 时仍要考虑这项竞争。
2. `normal` 和 `l3` 都启用双槽索引工作区；`default` 才是不复制工作区。GATHER_ONLY 自身
   不做 DU/commit，但最后一个 payload 层仍可能触发下一 selection group 预取。
   它发生在 CQE 后，不计入本条 total，却可能延误后续请求或与其它组争资源。
3. 步间 parking 仅在收到 STEP_BEGIN 后启用；纯 Host 单测若未发此控制消息，一直忙等，
   不能用该单测排除真实链路的唤醒长尾。poll 不在 condition_variable 上等待，但 Wake/Park
   自身仍需取得同一把 mutex，不能字面理解成“poll 永远无锁”。
4. 没有系统调用也会被调度器/IRQ 抢占；用户态内存访问还可能触发缺页、回收/换页。
   taskset 不是独占核，NUMA 亲和也不排除进程间内存带宽竞争。本次计时只能定位区间，
   不能直接区分 off-CPU 和慢访存。
   Store PUT 写过 backing，也不代表每个 DU 子进程通过 BindPages 建立的新映射都已建立页表；
   首次触达某层/某页仍需检查 minor faults，而不是仅用“数据已经在 DRAM”排除缺页。

关于时钟：`steady_clock` 在 Linux 通常通过 `CLOCK_MONOTONIC`/vDSO 读取，AArch64 有
对应入口，但实际库/内核仍可能回退 syscall。一次进入内核不等于一定发生任务切换；
vDSO 调用不会出现在 strace 中。参考 [Linux vDSO](https://man7.org/linux/man-pages/man7/vdso.7.html)。

建议先根据在线记录的最后 worker，结合启动输出找到 TID，再单独观察：

```bash
pidstat -w -t -p <POOL_PID> 1
sudo perf stat -t <WORKER_TID> \
  -e task-clock,context-switches,cpu-migrations,page-faults -- sleep 10
```

`context-switches`/缺页只是时间窗内计数，仍不能与某一条慢 IO 直接画等号。
确需确认系统调用时，另起短诊断轮次，对 poll TID（不要混入日志线程）使用：

```bash
sudo timeout -s INT 5s strace -c \
  -e trace=clock_gettime,futex,recvfrom,recvmsg,sendto,sendmsg,write,writev,ioctl \
  -p <POLL_TID>
```

strace 会扰动微秒级延迟，采样时的 total 不用于性能结论；它也看不到硬件缓存 miss。
先比较 worker_start/gather_window/gather_observe/final_post/cq_observe，定位后再选 off-CPU
跟踪或内存热点采样，不同时改绑核、预取和线程数。

## 1. 开关与构建

默认保持无打点路径；不修改 pairwise_unchecked/无预取算法、URMA 协议、NPU 地址或组图。

- `--du-overlap-csv FILE`：仅网络线程记录每组四个时刻。
- 再加 `--du-classify-timing`：每请求仅在 Classify 入口/出口读取两次 steady_clock；
  不恢复内部阶段、thread CPU time、MSTX、Prepare/Gather/Commit 计时。
- `--du-classify-detail`：自动开启classify计时，追加下述六项细分；仍必须指定
  `--du-overlap-csv`。只为定位长尾开启，性能结论需和仅首尾计时的运行对照。

Classify 范围以当前实现为准：派发辅助线程、主线程归并q0/q1、等待辅助线程的q2/q3结果、
最终归并/residency分类及miss plan生成。辅助线程Wait属于Classify wall time，
并不等同于主线程一直在做索引计算；忙等时主线程CPU time也可能接近wall time。
不含 slot 分配。State 只将原 Prepare 拆成两个直接调用，算法不变；计时在 worker 外层。
worker 启动时选择有/无计时模板，关闭时内层没有运行时计时分支或时钟调用。
开启时 worker 写自己的 job 标量，沿用已有 release/acquire，不新增锁或通知。
网络线程在完成写提交时复制计时值；退出后才计算组内 mean/max、输出 CSV。

```bash
PROFILE=1 bash test/urma_mock_pool/build.sh

numactl -N 0 ./test/urma_mock_pool/urma_mock_pool \
  --device udmac1d1e2 --eid-index 0 --jetty-count 1 \
  --blocks 16384 --hold-seconds 600 --control-port 19090 \
  --poll-threads 1 --poll-cpus 2 \
  --gather-threads 32 --gather-cpus "$(seq -s, 4 2 66)" \
  --du-concurrency 2 --du-workers 32 --pipeline-mib 0 \
  --du-overlap-csv du_overlap.csv --du-classify-timing \
  2>&1 | tee pool.log
```

设备名/CPU 列表按机器调整。`PROFILE=1` 只增加符号和帧指针，并非开启源代码计时。
先用相同 workload 分别运行：无开关、仅 overlap、overlap+classify，比较 Consume/msprof，
评估打点本身的扰动。代码生成/缓存布局也可能受编译影响，不能先假定计时零开销。

## 2. 何时落盘

每连接预分配 65536 条 Host 本地记录，新增的阶段sum/max约增加6MiB；
运行期间不扩容、不覆写、不落盘。
超量记录被丢弃，结束时打印 `dropped`；必须检查它为 0。

**客户端跑完后，在 Pool 终端 Ctrl-C，让 Poll 线程停止并落盘。** 也可等 hold 时间结束；
连接关闭/重连使Poll退出时也会保存旧连接。当前真实Store路径有独立DU控制连接，
不能沿用旧echo路径“建链后控制TCP关闭”的假设。是否已落盘以以下SAVED日志为准；
如果连接保持且Poll尚未退出，CSV只有表头是正常现象。不要使用 kill -9。
退出时若仍有未完成 DMA，先走原有 drain；失败时尽量保存已有记录，未完成时间留空。

落盘标志：

```text
REMOTE_DU_OVERLAP_SAVED path=du_overlap.csv records=... dropped=0
```

每连接使用独立 session ID，同一文件追加多连接记录，不跨连接配对。
建议每组实验用新文件，避免把不同配置混在同一份统计中。
新增细分后CSV表头已扩展；不能向旧表头文件追加，新程序会明确拒绝，需换新文件名。
解析脚本兼容旧CSV；新CSV未采集的阶段列为空，不填0。

## 3. 时间戳与分析

所有时刻来自同一 Pool 进程的 steady_clock，CSV 单位为 μs，相对本连接计时原点。

| 字段 | 位置 |
| --- | --- |
| first_seen_us | Poll 首次看到该 command slot 的新 commit generation；不是硬件到达时间 |
| accepted_us | 上下文接收成功、Prepare 任务发布返回后 |
| completion_post_us | completion WRITE 提交成功返回后 |
| completion_cqe_us | 网络线程观察到该 completion WRITE 的成功 CQE |
| classify_union_mean/max_us | 本命令组内请求的 Classify 平均/最大耗时；未开启时为空 |

两次派发前后的读时钟不是一条全局 NPU 时间轴，不能与 msprof 的绝对时间直接相减。
本地 CQE 不是 NPU Consume 已观察到 completion；这里衡量的是 Pool 服务区间重叠。
completion_post 与 CQE 两个口径都输出，以免把本地轮询观察延迟误判为设备并发。
原线协议 `duNs/gatherNs` 仍为 0，不向 NPU 回传这些计时。

```bash
python3 test/analyze_du_overlap.py du_overlap.csv \
  --warmup-steps 5 --output du_overlap_summary.csv
```

warmup 按每个 session/layer 的前 N 对 G0/G1 排除；脚本不知道客户端 warmup 参数，
必须手动传一致的值。BS32 使用当前 `g1.generation=g0.generation+1` 契约配对，
不依赖日志行顺序，不会跨层、跨连接配对。缺失/未完成的配对单列统计，不补零。

设 `s0/s1=accepted`，`e0/e1=completion_cqe`：

```text
g0_reply = e0-s0
g1_reply = e1-s1
overlap  = max(0, min(e0,e1)-max(s0,s1))
overlap_pct = overlap / min(g0_reply,g1_reply) × 100%
pair_span   = max(e0,e1)-min(s0,s1)
queue       = accepted-first_seen
```

判断顺序：

1. `g1_seen_before_g0_post=0`：没有观测到 G1 提前到 Pool；先查发送/图依赖。
2. G1 早已 seen，但 `g1_queue_us` 很大：查上下文占用、前轮 Commit/APPLIED；
   不能把这段算作 Classify。
3. `overlap_pct` 高：两组服务确实重叠；上层仍暴露两份延迟时，查 Consume 编排或时间累加口径。
4. `overlap_pct` 低且两组 Classify 高：结合真实 Pool perf，检查 worker 执行热点。

100% 表示较短区间完全被较长区间覆盖，不表示吞吐翻倍，也不证明 CPU 计算全程并行。
若组间存在空隙，`pair_span` 还包含 `idle_gap_us`；不要简单用两组 reply 相加作端到端时间。
解析器终端输出 p50；Classify 的该 p50 是“每命令组内 mean/max 的中位数”，不是全部请求 p50。

### 3.1 Classify内部细分

在现有Pool启动参数后追加（使用wrapper时放在 `--` 后）：

```bash
--du-overlap-csv du_overlap_detail_run01.csv --du-classify-detail
```

每项输出 `_mean_us` / `_max_us`，保留原session/generation/layer/group定位：

| 字段前缀 | 精确范围 |
|---|---|
| classify_submit | Classify入口→发布helper任务返回 |
| classify_main_merge | 主线程MergeQueries(q0/q1)，含来源tag准备 |
| classify_sibling_wait | 主线程进入Wait→acquire观察helper完成并返回 |
| classify_final | ClassifyMerged：最终归并、residency分类、miss plan生成 |
| sibling_start_delay | Classify入口（发布前）→helper观察任务并开始归并；含派发及唤起/观察延迟，不是纯调度时间 |
| sibling_merge | helper的MergeQueries(q2/q3)入口→出口wall time |

主线程5次时钟形成4个相邻区间，因此每请求前四项之和严格等于classify_union；
同一命令四个mean之和也等于union mean（CSV舍入可能有微小误差）。各max可能来自
不同请求，不能相加。helper的两次读钟与主线程归并重叠，不能再加到总时延上。
helper计时覆盖实际函数的wall time，仍可能包含函数执行期间被抢占，不能叫纯CPU time。

helper在既有completed的release之前发布两个耗时，主worker在原Wait的acquire之后
复制到自己的Job；Poll在原Prepare/Gather完成的acquire之后采集到预分配记录。
这些数据只在CPU内存，无新锁、通知或URMA数据，不改变Commit/APPLIED边界。
未开启detail时helper与主worker均采用无细分时钟的模板路径。

针对BS32、4层、microbatch=0：`generation=step×8+layer×2+group+1`。
1–8、9–16、17–24分别是step0/1/2，不是三个layer。先保留warmup样本观察
1→9→17→25等同layer/group序列，再决定是否剔除预热；本次定位不要先丢掉step0。

```bash
python3 test/analyze_du_overlap.py du_overlap_detail_run01.csv \
  --warmup-steps 0 --output du_overlap_detail_summary.csv
```

新增字段会保留在配对CSV，终端也打印各G0/G1阶段的p50。判断优先顺序：

1. sibling_wait高、helper merge短且start_delay高：helper迟迟没有开始；查绑核冲突、
   多server重叠CPU分配及helper调度。32 DU worker还对应32 helper，不是总共32线程。
2. helper merge本身高：查该函数访存/计算或执行期间抢占，Wait只是下游表现。
3. main_merge或final占主导：继续针对对应算法采perf，不先归因于URMA/gather。
4. 全部请求的mean/max一起增长：优先核对共同阶段、输入/state轨迹和资源竞争，
   不能仅凭现象断言NUMA或cache是根因。

记录每轮实际union/miss，与相同输入缓存重复运行对照。detail会改变时钟调用和
CPU数据布局，不能把开启detail的绝对时延直接当作无打点性能。只需重编Pool；
NPU OPP、extension、hcomm和wire ABI均不变。

## 4. 直接 perf 真实 Pool

先用 `PROFILE=1` 编译并启动 Pool，运行足够多 iteration 的客户端。看到当前连接的
`CPU_PLACEMENT role=du ... tid=...` 后，在另一终端采样。采样期间不要重连：
重连会更换 worker TID。空闲时采样主要得到 worker 忙轮询，不代表 Classify 成本。

```bash
python3 test/profile_urma_pool_du.py \
  --pid <当前Pool进程PID> --pool-log pool.log \
  --workers 0,15,16,31 --seconds 30 --output pool_du_perf
```

脚本从日志解析所选 worker，核对其 TID 仍属于该 Pool，再用
`perf record -t TID列表 -e cycles:u -F 999 --call-graph fp` 采样。
不采网络 Poll 或其它进程；但会采所选 worker 的忙等待、Classify、Gather、Commit，
**不是仅按函数过滤采样**。所有执行命令先打印，可等效复现。
权限不足时使用有 perf 权限的账户，不自动修改内核权限。

输出同一层目录：

- `perf.data`：原始样本。
- `report.txt`：按线程、DSO、符号的 Self 样本，先看总热点。
- `source_report.txt`：按源码行分组。
- `annotate.txt`：Pool 符号的汇编/源码；内联后可能落在 Worker，不能只搜 ClassifyUnion。
- `target.json`：当次 PID/TID 和二进制路径。

只重新解析，不再采样：

```bash
python3 test/profile_urma_pool_du.py --report-only --output pool_du_perf \
  --symbol '<从 report.txt 复制完整符号>'
```

从采样到 annotate 之间不要重编/替换对应二进制及源码。脚本不会自动重编。
函数内 annotate 百分比不能与其它函数百分比直接相加；采样位置也不等于精确的访存归因。
可另跑支持的 cache 事件对照，但先用 `perf list` 核对服务器 PMU，不能跨 CPU 硬套 raw event。

建议两轮独立实验：

1. Classify/overlap 开关确认时间区间。
2. 关闭这两个开关，在同一真实 Pool workload 下采 perf，避免时钟调用进入热点。

多核场景选 worker 0/15/16/31；单核场景选 `--workers 0`，保持每请求输入规模、
层轮换和算法相同。不要将 BS32/worker1 的串行总时长和 BS1 的单请求时长混比。

参数语义参考 [perf record 手册](https://man7.org/linux/man-pages/man1/perf-record.1.html)
与 [perf report 手册](https://man7.org/linux/man-pages/man1/perf-report.1.html)。

## 5. Pool普通调度优先级A/B

建链、worker/helper创建完成后，使用`test/set_pool_priority.py`调整明确指定的
`urma_mock_pool`子进程全部现存线程，包括Poll、DU worker和helper。不要传wrapper或vLLM
PID到`--pid`，也不自动匹配机器上的其他服务。可以改用`--server-pid`指定wrapper PID，
自动递归发现它的全部`urma_mock_pool`子进程，不调整wrapper、Store或其他服务。
默认nice=-5，不修改affinity、NUMA或调度策略；只有显式`--policy rr`才启用实时轮转。
不提供FIFO模式。建议以root执行，先用dry-run检查：

```bash
python3 test/set_pool_priority.py --pid 12345 12346 --dry-run
python3 test/set_pool_priority.py --pid 12345 12346 --nice -5 --state /tmp/pool-nice-run1.json

# 实验结束恢复各线程原值，而非一律设成0：
python3 test/set_pool_priority.py --restore /tmp/pool-nice-run1.json
```

也可以只提供server PID（与`--pid`二选一）：

```bash
python3 test/set_pool_priority.py --server-pid 12000 --dry-run
python3 test/set_pool_priority.py --server-pid 12000 --nice -5 --state /tmp/pool-nice-server.json
python3 test/set_pool_priority.py --restore /tmp/pool-nice-server.json
```

替换示例PID；JSON默认不覆盖，必须使用新文件名。原值在任何修改前保存，部分失败时
也可执行restore；实际修改后逐线程读回核对。记录boot ID、PID/TID启动时间，避免恢复
到重启或ID复用后的另一个进程。dry-run不创建文件、不调整线程。
实验期间不要重连/重建线程：恢复仅覆盖快照线程，新线程可能继承调整后的nice，
不在快照中时会告警并返回非零；需要正常重启Pool恢复干净基线，不能将告警当成完整恢复。
nice模式只调整CPU调度权重，不消除SMT/LLC/NUMA/内存带宽/URMA竞争或cgroup CPU限额。
如与vLLM共核，Pool变快也可能导致vLLM变慢，必须同时比较整网step时延。

### 实时轮转调度穿刺（显式开启）

```bash
python3 test/set_pool_priority.py --server-pid 12000 --policy rr --priority 1 --dry-run
python3 test/set_pool_priority.py --server-pid 12000 --policy rr --priority 1 --state /tmp/pool-rr-run1.json
python3 test/set_pool_priority.py --restore /tmp/pool-rr-run1.json
```

RR默认实时优先级1，越大越优先；所有已发现DU进程的现存线程统一设置，保留原nice。
新快照v2记录逐线程原nice、策略和实时优先级，restore完整恢复并读回；旧v1只恢复nice，
不能用于撤销RR。`target_policy_priority`输出Linux策略编号及优先级，通常RR为2、OTHER为0。
脚本不修改wrapper/Store/vLLM、不调整全局RT预算，也不会自动提高自身优先级。

这是短时诊断，不是默认性能配置。必须给管理终端保留测试CPU之外的运行空间；不要在
`poll_shared=1`或多个忙轮询线程争同一逻辑核的情况下直接启用。实时线程可挤压普通
线程，RR轮转也可能引入大长尾；忙轮询耗尽RT预算后仍会被限流。先读取
`kernel.sched_rt_period_us`、`kernel.sched_rt_runtime_us`和`kernel.sched_rr_timeslice_ms`，
不要自动将RT预算设成-1。部分线程设置失败时退出码非零，使用保存的快照恢复；
恢复期间线程必须保持稳定，重连产生的新线程不属于原快照。

## 6. 验证边界

CPU 单测验证了区间交叠/串行/包含、generation 配对、连接隔离、warmup、未完成记录、
上下文复用，以及有/无 Classify 计时的输出等价。开发机无 Linux perf/URMA/NPU，
真实采样和设备端 overlap 仍待服务器验证；只需重编 Pool，不需重编 OPP/hcomm。
