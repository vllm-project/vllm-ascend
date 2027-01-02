# CPU 与注意力组件实验设计（历史记录）

当前 Host SDMA 测试见[独立基准](../microbench/offload-components/sdma/README.md)。

## 4. C2：Native SFA、带 Scatter、Resident

新增稳定入口的无mirror融合对照：`--c2-suite fusion`复用
`test/test_copy_sfa_mtp_c8.py`同一fixture，采集原生SFA、独立Scatter、
真实Scatter→SFA链和ScatterSFA；以Event完整调用/链单独输出
`attention_fusion_results.csv`及Markdown表，不混入本节原来的带mirror/msprof主表。
旧`test_fused_copy_sfa_c8.py`首次调用超时仍未定位，更换入口不视为修复。

### 4.1 对照与矩阵

| 路径 | 被测内容 |
| --- | --- |
| Native SFA | 原生 attention，读取已就绪的同一批逻辑 KV；不做远端等待、安装和 mirror 管理 |
| SFA＋Scatter | reply/payload/completion 预置 ready，执行真实 staging 读取、解量化、安装、attention 和内置 mirror 更新 |
| Resident SFA | KV 在计时外预装到 resident，保留负数 miss、slot routes、attention 与内置 mirror 更新，实际安装数为0 |

H32主矩阵：B=1/2/4/8/12/16/24/32 × M=100/200/300/400/500/1024/2048，共56个配置。首轮一次独立运行，warmup5/iterations50/seed41。BS64及H64代表点后置；已有M0/M1000及H64数据保留为补充，不算主覆盖。source capacity=131072、resident slots=8192、tail容量256、单层eager。矩阵唯一来源为`plot/matrix.json`，由采集和绘图共用。

主表固定 `miss-pattern=random`、`index-slots=random`、`install-owner=first`、`record-order=sorted`、`tail-tokens=256`、`tail-start=127`，seed=41。当前 profile shell 与总驱动默认布局不同，必须显式传参并写入清单，不能混合。contiguous/boundary/free/interleaved等额外布局只作功能冒烟或独立敏感性结果。

每轮恢复相同 miss/KV/mirror；三路径数学输入与 attention 输出一致。两次运行使用相同 kernel 名的 Scatter/resident 时，必须依靠配置、resident_input 与静态 key 区分，不能从名称猜测。

| BS | Union miss/请求 | Native/Scatter参考 μs | Native/Resident参考 μs | ＋Scatter μs | Resident μs | Scatter−Native μs | Resident−Native μs | Scatter−Resident μs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

sfa_results.csv：

~~~csv
run_id,case_id,repeat_id,fixture_id,seed,bs,heads,source_capacity,resident_slots,tail_tokens,tail_start,miss_pattern,index_slots,install_owner,record_order,union_misses_per_request,warmup,iterations,valid_samples,scatter_native_mean_us,resident_native_mean_us,scatter_mean_us,resident_mean_us,scatter_minus_native_mean_us,resident_minus_native_mean_us,scatter_minus_resident_mean_us,scatter_over_native_pct,resident_over_native_pct,status
~~~

每个repeat使用两个子运行：Scatter＋Native、resident＋Native，分别保留50次原生参考与对应变体。Scatter−Native和Resident−Native各用自己的同轮原生参考计算；不把两份Native静默合成一个基线。先比较两份原生参考的漂移，再解释跨子运行的Scatter−Resident。该差值包含数据源、安装及静态流水变化，不直接当作纯 MTE 指令成本；resident 预装在计时外，不代表完整远端加载没有搬运成本。Resident 不填安装带宽或 URMA 带宽。

### 4.2 可复用入口与验收

复用 test/test_copy_sfa_mtp_c8.py、test/analyze_copy_sfa_msprof.py、copy-sfa-profile.sh，语义见 [CopySFA 文档](copy_sfa_mtp_c8.md)。保持内置 mirror，不把 no-update-mirror 或 AICPU mirror 混入主矩阵。

正式采集用 perf 固定负载和 with-msprof；细粒度 profile、resident-payload-check 另作功能诊断。验收 attention、656B KV、mirror、routes、安装计数及完成状态；PAD、随机物理页、非满G16请求组在冒烟中覆盖。需要修改图/共享地址时，先按 AGENTS.md 完整阅读对应经验文档。

该真实算子测试已覆盖B≤32矩阵的miss、heads和G16拆组；这部分不需新增生产kernel，BS64不在已有覆盖内。扩展范围为显式seed、参数固化、独立重复与严格解析；本轮先采一次，再补重复。attention使用当前 `atol=0.08, rtol=0.03` 并记录，KV字节/mirror整数/routes/安装计数严格一致；不要把浮点容差通过写成逐bit一致。`resident-payload-check` 和 `check-index-reuse` 会增加调用，只用于单独功能运行。

## 5. C3：CPU Session 当前可测阶段，独立 DU/Plan 后置

本组不依赖 NPU 或 URMA，复用真实生产 Session，不能使用历史 Torch CPU DU 或简化 memcpy 代替。首轮只在 benchmark 加 `--execution phased`，不抽取或改动生产函数；保留原逐context异步推进并标 `production_async`，两种执行模式分别报告。

### 5.1 当前阶段边界与不能测的部分

| 阶段 | 当前可测内容 | 不可作出的解释 |
| --- | --- | --- |
| Prepare | Start派发、归并/命中分类、slot分配、PollPrepare布局 | 不是纯DU，也不是纯Plan |
| Gather | records/routes物化、源页解析、payload复制、派发与完成检查 | 不是纯memcpy；不能改名为Plan |
| Commit | 索引提交、marks复位及Finish收尾 | 不含URMA或NPU消费 |
| 独立DU/Plan | 当前生产接口无法严格分离，首轮留空 | 不用请求classify均值/最大值代替批次DU |

当前 `ClassifyMerged` 内生成query routes，slot分配在其后；`PollPrepare` 才完成回包布局，`PackRoutes`、records和Token页寻址又与Gather交织。因此不为每token加时钟、不复制一份简化算法、不以减法反推纯Plan。后续若另行批准生产接口抽取，再单独设计严格消融。

### 5.2 仅测试驱动增加批次阶段屏障

~~~text
t0：第一个Start前，随后发布全部group
  → 每个context首次PollPrepare成功，全部完成记t1
  → 对非零IO context全部StartGather，全部PollGather完成记t2
  → 全部StartCommit，PollCommit完成并Finish，记t3
~~~

`prepare_batch=t1−t0`、`gather_batch=t2−t1`、`commit_batch=t3−t2`、`batch_total=t3−t0`。全批零miss时不调用Gather，令t2=t1、Gather为0，但必须Commit/Finish，不能遗留marks或generation状态。每个context的PollPrepare成功后只记录一次，不在等待另一个context时反复布局。

phased必须有足够context容纳全部group：B24/32强制concurrency=2，B1..16为1；不能用concurrency=1准备两个group后等待批次屏障，否则会死锁，也不能静默改为分波执行。Session现有独立context/epoch接口足够，不需生产改动。

矩阵为 B=1/2/4/8/12/16/24/32 × M=100/200/300/400/500/1024/2048，共56个配置，首轮一次独立运行。source capacity=131072、slots=8192、四路union=3072、layers=1。显式使用seed41、warmup5、iterations50、7 worker＋7 helper＋1观察线程；单worker参考另列，不能沿用现有workers32/iterations20/seed7默认值。补采必须沿用同一机器、同一算子部署构建和原C3资源绑定。

当前bench为 `Init.version=3/reserved=0`，使用Session内部连续fixture backing和 `AllocateMissSlots`。结果标 `source_layout=fixture_contiguous, cache_mode=staging`，是实际生产代码的参考路径，不是Store页交错布局，也不是最新mixed/resident的块分配完整成本；后者需另扩测试fixture，首轮后置。

| BS | M/请求 | 执行模式 | 主/helper | Prepare批次 μs | Gather批次 μs | Commit批次 μs | 总批次 μs |
| --- | --- | --- | --- | --- | --- | --- | --- |

cpu_session_results.csv：

~~~csv
run_id,case_id,repeat_id,seed,execution,source_layout,cache_mode,bs,source_capacity,slots,union_tokens,union_misses_per_request,workers,helpers,concurrency,warmup,iterations,valid_samples,prepare_batch_mean_us,du_batch_mean_us,plan_batch_mean_us,gather_batch_mean_us,commit_batch_mean_us,batch_total_mean_us,status
~~~

首轮phased的独立du/plan列留空，在清单记录 `not_isolated_by_current_api`；不因留空把其它已完成阶段也标失败。production_async只填真实可得的批次总时间，group阶段放raw/诊断表，不填成相加后的批次阶段。

复用 test/run_remote_du_bench.sh、test/remote_du_bench.cpp，现有计时说明见 [CPU benchmark](remote_du_cpu_bench.md)。B>16原始CSV每group一行且重复附带batch时间，collect按step/layer去重，不能把G0/G1当两个批次或相加。主/辅线程CPU时间、classify_mean/max和最长请求仅作诊断，不与批次墙钟混合。

## 6. C4：两类页表消融

### 6.1 KV 逻辑页表与 Plan 地址解析

**本项整体后置，首轮不开发/采集。** 当前生产寻址与payload复制交织，在“不改生产接口”的边界下没有严格的纯resolve入口。以下保留为后续目标，不是当前可运行矩阵。

固定真实 Store/PageSource、Top-k/DU 结果、miss token、源布局、目标与 CPU 预算。比较生产页表解析与该输入的预解析地址参考；后者只替换 source address resolution，其余布局、records/routes、分段和字节保持不变。

预解析参考在计时外生成，但必须另报生成耗时和额外地址表大小。它是归因参考，不是已实现的生产优化；地址数组本身可能改变缓存行为，差值按整个地址解析路径变化解释。

主矩阵取 B=16/32、M=100/300/1000、128K；实现中先确认所复用生产入口支持对应网络分组。

现有 interval fixture 的offset准备不是生产Session的独立Plan接口，不拿它填写本表。`unique_kv_pages`按 `(layer,row,token/128)` 统计逻辑KV页，不能把它当成4KiB/2MiB实际映射页或DTLB工作集；跨进程共享时仍须传文件offset，不能传播某个进程的VA。

| BS | M/请求 | 地址来源 | 预解析成本 μs | 地址解析 μs | 完整Plan μs | Gather μs | 地址表 B |
| --- | --- | --- | --- | --- | --- | --- | --- |

page_lookup_results.csv：

~~~csv
run_id,case_id,repeat_id,bs,union_misses_per_request,address_mode,unique_kv_pages,precompute_mean_us,address_table_bytes,warmup,iterations,valid_samples,resolve_mean_us,plan_mean_us,gather_mean_us,status
~~~

## 7. C5：SharedGather 的真实分布与受控偏斜

### 7.1 量化与要证明的范围

令 m_i 为请求i的实际 union miss：

\[
CV_{\mathrm{req}}=\frac{\operatorname{std}(m_i)}{\operatorname{mean}(m_i)}.
\]

令 M_p 为端口p的请求 miss 之和：

\[
CV_{\mathrm{port}}=\frac{\operatorname{std}(M_p)}{\operatorname{mean}(M_p)}.
\]

std 使用总体标准差；CSV存比例，例如0.5，展示为百分数时明确标注。另存 max/mean；全零负载的 CV/比值留空。初轮使用 miss-only staging，因此真实payload=656×总miss；resident 的 reloaded hits/fetch_tokens 若加入，需另计，不能继续用逻辑miss冒充实际IO。

当前 port＋pipeline 已按每段token区间给worker分工，SharedGather进一步跨同NUMA端口领取128-token任务。请求CV和端口CV必须分别控制，不能把已有端口内均衡收益全部归给跨port共享。实现依据见 [SharedGather](shared_gather_pool.md)。

### 7.2 40K trace 指导的 batch 内分布

用户已有40K实测数据，但本轮仓内尚未登记实际目录及采集配置，不要把现有 overlap-19090.csv 自动认定为这份40K数据。优先读取框架 `vllm_ascend/dsa_offload/remote_shared_debug.py` 已输出的 `summary.csv`：已有step/epoch、dp/tp、source/payload layer、selection/command group、generation/plan_generation、batch_position、pool_row/request_id、union_misses/reloaded_hits/fetch_tokens。

summary覆盖所选rank/step的所有active rows；`topk_rows`只控制额外TopK/KV快照，不限制summary行。默认debug可能只有DP0/TP0、3步，必须核对实际覆盖窗口。其 `performance_valid=False`，只用作负载分布来源，不能拿debug运行的时延填性能表。

现有 `test/analyze_du_overlap.py` 的标准逐命令输出只有 io_count/requests，不能还原每请求miss向量。实现计数导入器时登记以下规范化输入，先盘点已有summary，不先新增Pool逐token打点：

~~~csv
trace_id,batch_id,step,epoch,dp,tp,layer,selection_group,network_group,generation,plan_generation,batch_position,pool_row,request_id,union_misses,reloaded_hits,fetch_tokens
~~~

实际文件不含某个关联字段时，保留可验证的session/generation/row映射并记录换算依据，不猜step或请求身份。按rank/epoch/selection group重建完整batch；B>16按batch_position合并G0/G1并分别校验其plan generation，不把两个network group或TP副本误当成同一请求。只取每组首个payload的DU_AND_GATHER计数，后继GATHER_ONLY/AUTO_GATHER不重复计为独立batch。

如果具备逐请求计数，默认使用 trace40k_counts：按原B与batch边界保留向量，另生成合法KV backing和miss集合，明确这是实测负载分布指导的单测，不是原始token地址重放。只有同时具备token、缓存和目录状态并完成校验时，才能标trace40k_replay。

从resident实测提取时，主负载仍按union_misses生成miss-only staging，原fetch_tokens/reloaded_hits保留溯源；这不是原resident流量的逐字节重放。真实计数超过其它组件的2048档位时不截断，应按生产每请求容量验证，无法承载则明确标不支持。

基准层组按可用完整batch样本数最多的层组选取，并记录选择；并列取较小层组号。每个实际B分别统计CV，选接近P10/P50/P90的完整非零batch作为固定输入重复采样；并列取最早batch，重复选中则去重并报告。零miss单列。单测保留请求顺序、均值、CV和总字节量；50轮重复测同一fixture不写成50个独立实测trace batch。

比较三种分工：

| strategy | 含义 | 归因 |
| --- | --- | --- |
| request_owner | 原请求owner处理完整Gather | 请求粒度分工参考 |
| port_token | 固定端口内按token分工，分段粒度0.5MiB | 端口内均衡 |
| shared_numa | 同NUMA的SharedGather，128-token任务，分段0.5MiB | 动态任务与跨端口共享 |

batch内分布主测单端口，shared_numa仅允许自身端口worker领取任务，不借用额外资源。单端口对照可以显示任务切分及其额外成本，不能据此宣称跨port收益。使用原trace已有B，不为凑主BS伪造请求。

只有命令总量时，先给出命令级统计指导，并把“逐请求miss向量”列为缺口；补充采集只需每请求/每轮的计数，不新增逐token打点，不从命令总量随机拆分后标为真实分布。

没有已登记的40K目录时，先采synthetic_port_skew，并在清单将实测分布项标未提供数据；不阻塞其它独立实验。

### 7.3 合成的跨port不均衡

实测用例目前不包含port间不均衡，本组明确标 synthetic_port_skew。固定4端口×8请求、16个miss150请求与16个miss450请求，总miss=9600，总有效payload=6,297,600 B：

| level | 各端口总miss | 请求CV | 端口CV |
| --- | --- | --- | --- |
| balanced | 2400/2400/2400/2400 | 0.5 | 0 |
| moderate | 3000/3000/1800/1800 | 0.5 | 0.25 |
| skewed | 3600/3600/1200/1200 | 0.5 | 0.5 |

仅重分配相同请求集合，port_token/shared_numa使用同一输入、KV集合和初始状态。三个重复轮换热点端口；每次保存完整request→port映射和输入hash。全端口同NUMA，每端口7主worker＋7helper＋1观察线程，总预算32物理核/60服务线程；两策略不增加worker，单测均保持常驻，排除parking唤醒差异。两者预留相同双context容量，实际只投递每端口一组8请求，内存预算与真实大页数单独记录。

CPU-only驱动复用真实Store/Session/SharedGather，不需要NPU或URMA，使用明确的Host消费边界保护复用，不能伪称已验证设备可见性。当前 interval-gather 驱动只有单命令且miss相同，跨端口与非均匀向量支持需补。

最小实现通过现有 `Session::StartFrozen` 输入同一份冻结records/offset：request_owner设pipeline=0，port_token设0.5MiB，shared_numa同为0.5MiB并接SharedGather。只新增测试编排，不抽取生产接口或写三份Gather。三策略reply都使用相同的显式hugetlb，不能仅shared策略用大页。四端口双context的完整共享reply预留约680MiB、340个2MiB页，最终以实际分配长度为准；不按本次6.3MB有效payload估算预留需求。

### 7.4 最后完成时间、表头与图

先构造并校验输入，所有服务就绪后，用同一Host时钟记录批次release。各端口保存实际数据准备完成时间：

\[
T_{\mathrm{last}}=\max_p(t_{\mathrm{ready},p})-t_{\mathrm{release}}.
\]

主结果从首个 `StartFrozen` 前统一release起算，包含每种调度必需的metadata复制/job绑定、offset物化、任务派发和Gather，到所有端口数据ready，不含DU、网络及NPU消费；消费/Finish在计时外完成并保护下一轮复用。零IO context跳过Gather但保留正常收尾。诊断另给准备完成后的Gather区间；不能把SharedGather新增准备移到主计时之外。

每轮同时保存 `T_p=t_ready,p−t_release`、`completion_cv=std(T_p)/mean(T_p)` 与 `completion_max_over_mean=max(T_p)/mean(T_p)`，std用总体口径；它们是服务完成时间离散度，不是输入miss的CV。T_last、完成时间CV及max/mean逐轮计算后再汇总，不能先把各端口跨轮平均再求CV，否则可能掩盖热点端口轮换。相同fixture的 `speedup_last=mean(T_last,port_token)/mean(T_last,shared_numa)` 作为共享调度的主效果量；同时报告balanced负载下的额外成本，不能只选高偏斜受益点。

| 负载来源 | strategy | 请求CV | 端口CV | 总miss | 准备 μs | 最后完成均值 μs | 完成时间CV均值 | 完成max/mean均值 | 跨port任务占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

gather_balance_results.csv：

~~~csv
run_id,case_id,repeat_id,workload_source,trace_id,batch_id,strategy,ports,requests,total_misses,payload_bytes,request_cv,port_cv,port_max_over_mean,cpu_threads,warmup,iterations,valid_samples,prepare_mean_us,last_ready_mean_us,completion_cv_mean,completion_max_over_mean_mean,foreign_task_fraction,foreign_scope,status
~~~

raw保存每轮release、逐端口ready和请求分配。SharedGather没有逐轮计数getter，首轮不为此加生产接口：在所有端口任务已ready且不再发布任务的两个ROI外检查点（预热后、正式50轮后），调用现有 `Print(workers)`，用累计tasks/foreign_tasks/bytes之差报告repeat总体比例，`foreign_scope=repeat_aggregate`。无法取得时留空，不能把shared的未知值填0；逐轮/逐worker字段暂缺。foreign_tasks按执行worker归属统计，不能当作端口请求数。

主图为 comp05a_trace_batch_balance（实测分布指导的分工对照）与 comp05b_port_skew（端口CV对最后完成均值，port_token/shared_numa两曲线）；初轮不以50轮宣称p99收益。
