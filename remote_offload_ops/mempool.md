# 共享内存池：离线推理生命周期、PUT 与 DU/Get 接入计划

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](README.md)。

> 状态：讨论稿，接口名称、参数及线协议布局尚未冻结，不表示已实现。
> 本文只整理设计，不修改当前 Pool、算子或框架的行为。
> 当前优先目标：兼容已有测试，先打通单个 TP2 replica 的真实 KV PUT 与 GLM5.2 离线推理；
> 多 DP、异步预取与 PD 请求交接分阶段验收，不作为首次闭环的前置条件。
> 2026-09-10 审计修订：明确 TP replica 协调、row/handle 分离、消费者绑定水位、
> remote_page_table 获取方式和共享计划快照。以下均为拟实施合同，不表示能力已交付。
> 2026-09-11 生命周期修订：补齐预热、prefill、dense→sparse、MTP、EOS、shared plan、
> 队列/槽回收和退出流程；详见第11.3节。本文更新不表示64/128-head或整网能力已实现。
> 2026-09-11 字段映射修订：第2.4节为Pool/wire与框架变量的唯一主表；明确656B latent KV
> 在普通TP下为replica而非payload shard，并拆分静态容量、存储水位与attention边界。
> 2026-09-11 术语修订：原manifest统一称为远端页表（remote_page_table）；第6.0节明确
> 页表项、版本快照及DU本地地址视图。只修改设计名称，不宣称已升级代码或wire。
> 2026-09-11 性能目标修订：固定采用“LISSend→远端PoolDU生成唯一计划；full层本地取数，
> shared层远端取数”的主路径，并用可拆分的Q投影覆盖计划往返；详见第12.1节。
> 2026-09-12 PoC完成语义修订：取消独立PUBLISH操作；PUT_DONE同时表示
> KV数据、页记录及目标连续页前缀已可读，并返回可供BIND/REFRESH使用的页表版本。
> PUT_DONE是最小可观测的happens-before边界，不得以sleep或“经过足够时间”代替。
> 2026-09-18 placement修订：以§12.1为准。新增full保持完整HBM的策略；
> `local_full_remote_shared`改为本地LIDU管理索引、Pool只搬运，取代旧的Pool统一DU方案。
> 自动计划与CPU搬运计划缓存已开始实现，但新远端整网backend尚未接通；详见
> [本阶段审查](docs/shared_placement_review.md)。不通过删除门禁来假装完成。

阅读顺序：先看第2.3–2.6节的**现状/字段/接口对照**，再看第7.9节的**实现位置与参数索引**，
第6.0节用于查远端页表的翻译类型和快照语义，第6.1–7.8节用于查其余类型和协议语义；
随后看第11.3节的一次离线推理全流程，最后按需查第10节共享计划及第13节验收；
不了解PD交接时先看第11.0节的现有Mooncake流程，再看11.1节共享Pool目标流程。
“已有代码”不等于已完成服务器、整网或PD验收。

## 1. 一句话理解

**PUT 服务负责“某个请求的 KV 存在哪里、是否已经可读”；DU/Get 服务负责“目标 D 的
HBM 里有哪些 token，以及本轮需要加载哪些 token”。**

二者共享 KV backing，通过请求身份关联，但不共享各 D 的 HBM residency。

```text
Prefill dump ─┐
              ├→ PUT 服务 → 共享 DRAM KV + 请求存储目录
Decode dump  ─┘                        │
                           PUT_DONE页表 / 请求交接
                                       │
NPU/D0 ← URMA → DU/Get服务0 ────────────┤
NPU/D1 ← URMA → DU/Get服务1 ────────────┤
...                                    │
NPU/D7 ← URMA → DU/Get服务7 ────────────┘
```

这里称为 **PUT 模式 / DU 模式**，不称 P 模式 / D 模式：P 和 D 都可能上传 KV，
PUT 不只服务 prefill。

## 2. 已有能力与尚未实现的部分

### 2.1 算子/Pool 仓库

- 当前 Pool 是单 active session。新客户端建链会停止并替换旧 session，不是多连接服务。
- 当前 Session 自己分配 KV backing，并用 `FillToken()` 初始化 fixture。
- 当前 Get：CPU DU → gather → URMA WRITE → NPU CopySFA 安装和计算。
- 当前 CopySFA 独立单测可使用预置 reply/payload/completion，不需要真实 Pool。
- 共享 backing、真实请求级 PUT/PUT_DONE/BIND 不应被当作现有能力。

### 2.2 框架仓库

参考目录：`../vLLM-ascend-DSA-remote-offload`。

框架已经具有：

- 稳定 resident pool row，以及 batch row 到稳定 row 的投影；
- dump jobs：请求行、逻辑块号、HBM 源物理块号；
- 本地 DRAM store 和连续满块水位；
- 普通 PD connector，例如 Mooncake、Layerwise、AscendStore。

但 **DSA sparse offload 当前明确拒绝 KV transfer connector**。普通 PD 已有代码，
不代表 DSA + 当前 URMA Pool 已经接通。不能仅删除配置检查就声称支持 PD。

主要审计入口：

- [框架远端集成草案](../vLLM-ascend-DSA-remote-offload/README-remote-offload.md)
- [本地 DRAM store](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/dram_store.py)
- [dump plan 与执行](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/runtime.py)
- [稳定请求行](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/resident_pool.py)
- [配置准入](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/config.py)
- [PD 请求交接参考](../vLLM-ascend-DSA-remote-offload/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py)

### 2.3 审计范围与能力对照

2026-09-10原始审计按本地源码核对：算子/Pool仓库HEAD `6d97c4e1e`，框架仓库HEAD `83109d813`，
包含审计时可见的工作区；这不是两个仓库的发行兼容性声明，也未重新执行设备测试。
下文的“框架已有”特指实际Python实现，不能由 `README-remote-offload.md` 或旧PoC草案中的
函数签名推断功能已经实现。
2026-09-11补充的是生命周期合同；不是对两个仓库最新HEAD的全量重新验收。

| 能力 | 算子/Pool当前实现 | 框架当前实现 | 远端接入缺口 |
| --- | --- | --- | --- |
| 请求稳定row | 收取row+1，按layer/row定位DU | `DSAResidentTokenPool.acquire()` 分配、`release()` 回收稳定行 | row→存储handle绑定；首版远端禁止row复用 |
| KV来源 | Session私有backing、`FillToken()`、`pageBases_` | 本机DRAM store与真实HBM dump | 共享backing、真实PUT、存储目录；不能把fixture当上传结果 |
| Get | Classify/Allocate/Gather、URMA WRITE、真实completion | 本地LIDU/KSC选择与加载 | 用binding解析远端页；框架调用LISSend/CopySFA适配 |
| Decode满块 | 没有真实请求级PUT/PUT_DONE handler | `_prepare_dump_plan()`、dump算子、durable水位 | 远端PUT_DONE→REFRESH成功后提交bound |
| GLM5.2 full/shared | 当前独立layer DU；共享FETCH尚未接通 | `selection_state_id/selection_source_layer_id`、full结果复用、新鲜度检查、shared层KSC；新增自动计划 | 按§12.1分HBM full/本地DRAM full两策略，DU分别在Pool/NPU；共享同一计划、各shared层取自己的KV |
| TP replica | fixture Init没有多endpoint共享Store合同 | 每个TP worker当前各自保存、加载完整`[1,656]` latent KV | Store只保存一份payload；选定一个producer上传，各TP DU endpoint独立维护residency并确认bound |
| PD | raw URMA连接不等于vLLM connector | 普通Mooncake等connector存在；DSA sparse配置明确拒绝KV transfer | DSA专用交接适配、Indexer/tail、调度完成通知与回收 |
| 图内通信资源 | runtime隐藏command/reply/completion，显式generation/ticket | 本地DSA执行及图相关路径 | 把远端后端接入模型边界，不能仅换Python函数名 |
| 持续队列与槽复用 | 当前LISSend PoC累计提交，独立CQ wait不推进队列回收；八个回包槽 | 整网多层、多step需要长期运行 | SQ/CQ回收、层级消费credit、跨图/跨step复用；不能只扩大generation |
| 请求结束与作业退出 | fixture连接收尾不等于真实请求生命周期 | scheduler可结束、重排请求 | 停发、drain、解绑、组级错误传播、作业数据回收 |

框架本地已有GLM5.2的shared选择复用，并不表示Pool已有共享DU；普通PD connector有
TP适配，也不表示共享Store的TP PUT_DONE协议已经存在。两者均只能复用设计和部分实现。

### 2.4 Pool/wire与框架变量主表

以 [remote_du_protocol.h](aiv_urma/remote_du_protocol.h)、
[Session](host_offload/remote_du_session.h) 为准。这里R是session容量，B是当前batch，
L是payload层数，C是sourceCapacity，S是HBM slot预算，G是网络组数。本节是全文字段
映射的唯一主表；后续章节只展开生命周期、接口和实现位置，不重新定义这些字段。

长度必须先区分为：

| 符号 | 语义 | 静态/动态 | 基本约束 |
| --- | --- | --- | --- |
| `C` | 每请求最大逻辑token容量；决定有效token域，不等于对齐后的物理row stride `W` | session静态 | `A <= C` |
| `D_done` | Store最新经PUT_DONE确认、可读的连续前缀 | 请求动态 | `D_bound <= D_done` |
| `D_bound` | 当前DU session已安装remote_page_table所覆盖的连续前缀 | 请求/DU动态 | `H <= D_bound` |
| `H` | 本轮LI历史候选右边界，同时是本地attention tail起点 | 每forward动态 | `0 <= H <= A` |
| `A` | 本轮四路query开始前，已接受且确实生成KV的右边界 | 每forward动态 | `A <= C` |
| `Vq` | 第q路query的因果可见右边界 | 每forward动态 | 通常为`A+q+1` |

`D_done/D_bound`是存储与绑定水位，`H`是计算边界。已经PUT_DONE的页仍可属于dense tail并保留在
HBM，因此不能默认`H=D_bound`。首版若为了简化选择二者相等，也必须把它写成显式策略，
不能再把它们与静态`C`混用。
远端链路使用LISSend，性能与功能对照使用现有LIDU基线；LIDU不发送wire命令，也不参与
Pool请求生命周期。本文不另设第三种Indexer发送算子或简称。

本节的名称属于当前mock Pool/DU实现，不是vLLM原生对象：

- `remote_du::Init` 是客户端建链时发给Pool的固定配置报文；每条连接发送一次。
- `remote_du::Session` 是Pool进程中服务一条NPU连接的C++对象，当前同时持有fixture KV、
  CPU DU状态、worker线程和最多两组在途任务。
- `Pool` 指运行`urma_mock_pool`及后续Store/DU服务的远端CPU进程；当前尚未拆成共享Store和
  多个DU session。
- vLLM只负责创建并持有远端backend/连接，将自己的稳定request row绑定到Pool返回的
  request handle；vLLM scheduler/request生命周期不等于上述C++ `Session`生命周期。

正式接入时建议将wire的`Init`明确命名为`DuSessionInit`，保留“一个NPU endpoint对应一个
DU session”的语义；共享KV Store的生命周期独立于该session，断开DU连接不能删除请求数据。

| Pool/wire字段或对象 | 当前PoC值/行为 | 目标语义 | 框架变量、来源与适配状态 |
| --- | --- | --- | --- |
| `Init.sourceCapacity` | 当前fixture要求128对齐 | 目标改为逻辑token容量`C=max_model_len`；Store页容量另算`ceil(C/128)` | 远端kernel另从隐藏runtime取得原生resident pool的物理row stride`W`；不能继续把页对齐容量、W和C混为一个值 |
| `Init.requests/layers/slots/batch` | fixture固定值 | session的row容量、payload层数、HBM slot预算、图bucket最大batch | 分别来自resident pool容量、模型层映射、冻结的sparse budget和capture bucket |
| `Init.tailTokens/seed` | 固定256；seed生成fixture KV | 只属于fixture；真实tail是动态`[H,A)`，真实Store不使用seed造数据 | 正式OPEN/Connect合同删除或仅保留为测试配置 |
| 建链`owners: CPU INT32[L,R,S]` | 初始化Pool DU | 某DU endpoint的slot→token初态；属于Pool DU私有实现，不属于共享Store payload | 框架、Torch Schema和数据面wire均不可见；cold bind初始化为空，warm bind由Pool从已验证的本D residency恢复 |
| Torch `req_pool_entries: INT32[B]` | session-local row | 图内`request_rows` | 直接来自`resident_pool_indices[batch_row]`；不是全局storage handle |
| wire `Descriptor.requestHandle` | 实际写`row+1`，Session直接减1 | 旧ABI中的`request_row+1` | 正式全局handle保留在图外`bindings[session][row]`，不能写进旧字段 |
| wire `kvVersion` | 固定1，DU不查remote_page_table | 当前binding使用的remote_page_table version | 来自`Bind/Refresh`成功结果；不得读取Store最新版本替代 |
| `candidate_lens: INT32[B]` | QLI已消费连续向量，但LISSend外围强制每项等于`C` | 每请求LI历史候选边界`H`，搜索`[0,H)`；**只在NPU本地使用，不进入Pool wire** | 框架已有动态候选/本地durable信息；remote backend须结合`D_bound`与dense-tail策略生成，不能直接取`C`或`D_done` |
| v3 wire `tailBegin` | 固定`C`，Pool只校验常量 | **目标协议删除**；本地attention tail起点`H`由CopySFA/SFA消费 | 与`candidate_lens`同源；当前fixture令`H=C`，不是正式语义 |
| v3 wire `committedTokens` | 固定`C+256`，Pool只校验常量 | **目标协议删除**；`A`只在框架与CopySFA/SFA本地使用 | 从accepted-and-computed bookkeeping取得；具体框架取值仍需联调验证 |
| v3 wire `queryLengths[4]` | 固定`C+257+q`，Pool只校验常量 | **目标协议删除**；`Vq`只用于NPU侧因果边界 | 从真实query positions/accepted状态产生；不能由TND行offset推导 |
| v3 wire `validTopk[4]` | 固定2048，Pool只接受2048 | 首版目标协议删除并把每路Top2048作为session capability | `H<2048`不进入首版远端稀疏路径；未来支持短历史时用新协议版本增加计数，不能复用已删除字段 |
| `actual_seq_lengths_query: INT32[B]` | MTP3为`4,8,…,4B`；拆分调用从4重新累计 | 当前TND query Tensor的累计行结束位置 | 框架`cum_query_lens`；只描述Tensor分段，不是`H/A/Vq` |
| LISSend `block_table: INT32[B,C/128]` | QLI的Indexer寻址表 | 最大宽度保持`C/128`，每请求只使用覆盖`H`的有效项 | 来自Indexer block table；不是resident KV表或远端remote_page_table |
| LISSend可选`dram_block_table` | wrapper只允许`None` | 删除占位或继续禁用 | 远端页目录由Store持有，不传入LISSend |
| LIDU `cache_slots_pool: INT32[SG,R+1,W]`（当前远端代码内部名`mirror`） | 本地LIDU已有的token→slot输入/原地输出；选择SG平面后由`req_pool_entries[b]`选择稳定row，`-1`表示未驻留 | 某D、某selection group已经完成安装、可供计算使用的HBM residency表；有效token域为`[0,C)`，最后一列保留本地LIDU metadata；远端方案不新增第二张mirror | 直接复用`DSAResidentTokenPool`同一Tensor，不切片复制、不通过wire发送；LISSend只读，selection group最终消费者原地更新；不得跨TP endpoint或D实例共享 |
| `attention_slots: INT32[4B,1,2308]` | hit slot/负数miss token及fixture尾部 | caller-owned prepared slots | 目标框架布局为2304；改动须同步wrapper、tiling、kernel和CopySFA |
| `generation: INT64[G]` / `ticket: INT64[G,2]` | 已实现发送、消费和错误依赖 | 每层transfer代次/图内依赖 | remote backend固定地址管理；不是remote_page_table version或模型参数 |
| wire `layer/group/generation` | payload层、每组至多16请求、连接内代次 | 层级传输路由 | `group`是G0/G1网络组，不是GLM selection group |
| LISSend TopK | 直接写command区`INT32[4B,2048]` | 四路逻辑token ID | QLI输出与发送共用HBM区域；不携带远端GVA |
| `Install{token,slot,victim_token}` / routes / payload | v3已实现；record 12B、payload每条656B | Pool DU生成的不可变安装计划及KV数据 | CopySFA消费；完成真实HBM安装后更新`cache_slots_pool`；destination slot与该表按D endpoint隔离，payload字节可共享 |
| `Response.*`与completion | 回显generation、状态、计数和可选诊断；completion发布reply可见 | 一次层级Get完成 | 不是PUT_DONE、BoundBatch或PD完成通知 |
| `appliedGeneration` / APPLIED | 已实现独立AIV节点确认 | 释放DU计划、reply槽及victim保护的消费确认；目标由最后一个CopySFA写完成ring，常驻AICPU异步发布 | 不能由`status==0`、Pool completion或Host断链替代；请求收尾必须drain |

目标协议必须守住以下边界：

- `H/A/Vq/actual_seq_lengths_query`是NPU本地计算metadata，不序列化到Pool命令。
- Pool从binding取得`D_bound/C/remote_page_table_version`，只按显式TopK token做DU，并校验
  `0 <= token < D_bound`；Pool不推导tail或因果mask。
- 首版远端稀疏路径固定四路、每路Top2048，因此不传`validTopk`。短历史继续走dense路径。
- v3 `Descriptor`保留到fixture测试下线；真实Store接入使用新协议版本，不能在同一version中
  重新解释被删除字段。

目标DU请求的每请求描述符收敛为32B：

```cpp
struct alignas(32) DuRequestDescriptorV4 {
    uint64_t request_row_plus_one;  // session-local row，不是Store handle
    uint64_t applied_generation;    // 上轮设备消费确认
    uint64_t remote_page_table_version;      // binding指定的版本
    uint64_t reserved;
};
```

Store handle、`D_bound`和页表由图外binding持有；descriptor不重复发送。若后续证明需要短历史
或额外校验，必须升级协议版本，而不是把attention本地metadata重新塞回Pool wire。

当前 `Session::Start()` 信任fixture命令，不能声称已经实现“未绑定/越界row拒绝”控制。
第3.1节的拒绝条件属于新增共享模式必须实现的入口检查，不是现有热路径的已交付能力。

### 2.5 拟议控制接口：两端实现责任

**以下名称目前均为拟议接口，不是可以直接调用的已注册API。** 相近的本地方法、
旧文档里的 `remote_pool_*` 名称，或AIV TopK echo建链均不构成这些接口的实现。

| 接口/关键参数 | Store/DU端需要实现 | 框架/客户端需要实现 |
| --- | --- | --- |
| `open_remote_store(endpoint, layout)` | 656B布局校验和存储实例身份 | 配置解析、连接封装；TP producer选择是框架控制策略，不是payload shard |
| `create_request(namespace, request_id, token_capacity)` | 身份目录、幂等CREATE、非负INT64 handle | TP leader创建并广播；保存request→handle，namespace区分运行实例/DP |
| `put_blocks(region_id,dst_block_ids,block_bytes)` | Store内部通用块写入、范围/完成检查 | 不向框架暴露远端物理块；不是独立的一轮框架RPC，见7.9 |
| `put_packed_pages(layer_id,handles,logical_block_ids,packed_pages)` | 分配DRAM页、按layer放置、记录写完状态 | 选定producer批量构造CPU字节；完整签名/shape见7.2 |
| `dump_packed_pages(layer_id,packed_hbm,source_block_ids,request_handles,logical_block_ids)` | 框架封装，复用PUT服务，不需要另建DU逻辑 | 等HBM producer、按源块提取、不做FP8数值cast；完整参数/shape见7.9.3 |
| `wait_put_done(handles,full_blocks) → PutDoneBatch` | 等待全部required layers的目标连续页前缀完成，取得已生成的可读版本 | 选定producer提交上传后等PUT_DONE；TP组保存相同done结果，不提前修改bound |
| `bind_requests(rows,handles,versions) → BoundBatch` | 从Store查询指定remote_page_table，建pageBases和cold DU | 绑定稳定row、核对返回顺序/handle/版本/前缀 |
| `refresh_requests(rows,versions) → BoundBatch` | 静止点增量安装并向worker发布；不清空residency | 等forward/共享计划完成，全TP成功后更新bound |

新字段归属也需分开：

- `layout/producer_rank`：layout只描述一份656B payload；producer rank仅是框架上传所有权，
  不进入Store页身份或remote_page_table维度。
- `store_identity/request_handle/remote_page_table_version`：存储身份；框架保留确认副本，不持有远端页表权威副本。
- `planned/done/bound_full_blocks`：拟议三段水位；当前本地 `durable_full_block_counts` 不能同时充当三者。
- `layer_to_selection_group/plan_generation`：DU session与共享计划；不是Store物理布局维度。
- `request_meta: INT32[B,6]`：第9节拟议框架输入，当前LISSend没有该参数；不能直接传给现有schema。
- `PutDoneBatch/BoundBatch`：新控制返回结构；不是现有Response，也不是Torch图内算子输出。

### 2.6 当前可以测什么，哪些不能宣称通过

- [x] 入口存在：真实LISSend→fixture Pool DU/Get→CopySFA/Consume，含generation和安装校验。
- [x] 框架实现存在：本地DRAM dump、稳定row、full/shared选择复用、普通PD connector。
- [ ] `urma_pool_server` C++ wrapper：一份共享Store、独立Store/PUT端口及多个互不替换的DU endpoint。
- [ ] 新Store真实PUT/PUT_DONE、BIND、REFRESH及共享backing闭环。
- [ ] 同一个推理worker上传真实prefill后，用Pool连续decode。
- [ ] GLM5.2远端共享计划、真实长度、TP heads、目标图模式联调。
- [ ] 连续SQ/CQ回收、层级回包槽复用、预热隔离、EOS及异常退出。
- [ ] 跨P/D请求交接，Indexer/tail搬运，TP bound确认与源页安全回收。

特别区分“远端数据可读”和“attention历史/本地tail分界”。第6/9节的`D_bound→H`策略须与框架
`_refresh_candidate_lens()` 的实际规则联调：当前fixture固定tail=256，而框架按durable
前缀及逐query可见长度组织tail；如果目标要求保留固定dense窗口，不能仅因新页bound就
立即缩短窗口或释放其HBM副本。这是语义验收项，不是已由PUT_DONE实现的功能。

## 3. 四种身份，不要混淆

| 身份 | 范围 | 用途 |
| --- | --- | --- |
| `producer_namespace + request_id` | 跨 P/D 的请求交接 | 区分不同生产者的请求 |
| `request_handle` | 存储服务内唯一 | 定位远端请求数据与 remote_page_table |
| `request_row` | 某个 D session 内 | 图内紧凑索引，复用框架已有稳定 row |
| `slot` | 某个 D、某个 selection group 的 HBM cache | 本轮 SFA 使用/安装 KV 的逻辑位置 |

例如 P0 上传请求 A，最后由 D7 接手：

```text
P0 的 request_id=A
    → 存储 request_handle=H
    → D7 把 H 绑定到自己的 request_row=3
    → LISSend 仍用紧凑 row 3
    → Pool 找到 H 的远端页表，以及 D7/row3 的 DU 状态
```

P0 的本地 row、HBM block ID 或 slot 编号，不直接成为 D7 的编号。

### 3.1 旧 wire 字段的兼容边界

当前 `remote_du::Session::Start()` 直接用
`layer * requests + descriptor.requestHandle - 1` 定位 DU 状态。
因此旧 wire 字段 `Descriptor.requestHandle` 实际编码的是 **session-local row + 1**，
不是本节定义的全局存储 handle。不能把 CREATE_REQUEST 返回的 handle 直接写进去。

第一阶段保留 fixture wire 布局，共享存储模式按以下方式解析：

```text
设备请求：旧 requestHandle 字段 = request_row + 1
DU 状态： selection_group × request_row（共享计划接入后）
存储绑定：bindings[request_row] → storage request_handle / remote_page_table version
远端页：  storage handle → payload layer / logical page
```

全局存储 handle 仅通过图外 BIND 传入。未绑定或越界 row 必须拒绝，不能继续索引状态数组。
后续升级设备协议时可将旧字段明确命名为 local row，但不能在同一协议版本中混用两种含义。

### 3.2 生命周期身份与两类 generation

| 对象 | 有效范围/身份 | 结束条件 |
| --- | --- | --- |
| 离线作业 | run namespace；包含本次运行与DP replica身份 | 全请求结束、全部session安全关闭 |
| 连接 | session身份及其注册资源 | 不再有图执行、设备访问或在途DMA |
| 请求 | store identity + request handle；绑定到session-local row | 停止调度、在途操作排空、解绑 |
| 选择计划 | session、row、selection group、plan generation | 所有相关payload层成功消费并确认，或失败后安全排空 |
| 层级传输 | session、transfer generation、reply slot | 传输完成且该层消费者不再读取reply |

当前wire的generation用于层级传输，不能直接充当未来shared计划身份。一份计划对应多个
payload层/transfer generation；同一slot跨次使用的generation不可相同。remote_page_table version
是远端目录版本，ordering ticket是图依赖载体，也都不是上述generation的替代品。
连接内计数单调递增，warmup与正式请求之间不清零；计数空间耗尽前停止并安全关闭session，
不在活跃连接中做整数回绕。slot取模复用不等于generation可以重复。

### 3.3 当前vLLM框架已经提供的映射链

当前框架已经有一条可以复用的请求映射链，但各层编号作用域不同：

```text
vLLM request_id (string，scheduler生命周期)
    │ DSAResidentTokenPool.acquire(request_id)
    ▼
stable resident_pool_row (INT32，整个请求生命周期稳定)
    ▲
    │ resident_pool_indices[current_batch_row]
current InputBatch row (每step可压缩、重排或暂时消失)
```

`resident_pool_indices` 的精确定义是：

```cpp
// active前缀长度为B；Tensor实际容量为max_num_reqs。
// PAD行取padding_pool_index == max_num_reqs。
resident_pool_indices[batch_row] = stable_pool_row;
```

它来自 `DSAInputBatchCacheLayout` 的七列 `CpuGpuBuffer`，CPU端为NumPy `int32` view，
设备端为连续NPU `torch.int32[max_num_reqs]` view。worker在vLLM完成本轮InputBatch
remove/add/condense/reorder后，以`request_id`重新投影；稳态行序一致时直接批量刷新，只有
请求增删或重排才走字典查找。相关实现见
[input_batch.py](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/input_batch.py)。

稳定row进一步索引两类本地状态：

```cpp
// NPU HBM，按selection state隔离；最后一列保存初始化/预算状态。
cache_slots[selection_state_id][stable_pool_row][token_position]
    -> hbm_slot_or_minus_one;

// CPU，本地DRAM store；同一block id索引所有layer各自的arena。
logical_block_table[stable_pool_row][logical_page]
    -> local_dram_block_id;

// 为本轮InputBatch整理出的临时视图，当前本地路径会H2D。
active_dram_block_table[batch_row][logical_page]
    = logical_block_table[resident_pool_indices[batch_row]][logical_page];
```

因此当前本地路径的完整寻址为：

```text
batch row
  → resident_pool_indices[batch row]
  → logical_block_table[stable row][logical page]
  → layer_arena[dram block id][token offset]
```

远端路径应保留前半段、替换后半段：

```text
batch row
  → request_rows[batch row] = stable row
  → Pool binding[session_id][stable row]
  → {request_handle, remote_page_table_version, bound_full_pages}
  → remote_page_table[payload_layer][logical_page]
  → Pool region + offset
```

这样图内只传`request_rows: NPU INT32[B]`；全局handle、remote_page_table和远端地址都留在Pool控制面。
当前wire的`Descriptor.requestHandle = stable_row + 1`正是在传这个local row，只是字段名错误；
正式协议应重命名为`requestRowPlusOne`或直接传有明确无效值的`int32_t request_row`。

#### 3.3.1 远端residency直接复用原生DSAResidentTokenPool

远端方案不新增一张`remote_mirror`，直接复用本地DRAM卸载已经分配的
`DSAResidentTokenPool._cache_slots`。文中的`cache_slots_pool[R,C]`只是单个selection state的
逻辑简写；实际物理布局为：

```text
cache_slots_pool: NPU INT32[SG, R+1, W]

SG = 紧凑selection state数量；GLM5.2只为full Indexer层分配
R  = max_num_reqs；第R行是Graph/PAD专用行
C  = 逻辑token容量max_model_len，合法token索引范围为[0,C)
raw_W = C+1
aligned_W = align_up(raw_W, 256)
W  = aligned_W（若aligned_W-1不超过LIDU容量），否则为raw_W；是物理row stride
metadata_index = W-1
```

每个TP rank拥有自己的这张HBM表；同一selection group的full/shared payload层使用相同
`selection_state_id`和逻辑slot编号，但各层KV物理cache仍然独立。当前框架已有：

```text
request_id --acquire()--> stable_pool_row
batch_row --resident_pool_indices--> stable_pool_row
selection_state_id --get_cache_slots()--> INT32[R+1,W]
```

远端接入直接沿用上述分配、稳定row、padding row、请求回收和Graph固定地址。kernel按原始
backing及物理stride寻址：

```cpp
row = cache_slots_base
    + selection_state_id * (R + 1) * W
    + stable_pool_row * W;
slot = row[token];                 // 只允许0 <= token < C
```

不能把`cache_slots[:, :C].contiguous()`作为远端mirror：它会产生第二份HBM状态和隐式复制，
破坏LISSend读取、最终消费者更新同一地址的合同，也可能被GraphEx当作普通中间Tensor处理。
`C`和`W`必须分开；连接初始化/隐藏runtime保存二者，不能把包含对齐padding及metadata的`W`
误当成Pool可查询的token容量。

最后一列`metadata_index`保留本地LIDU的`0/-budget/+budget`初始化状态。`local_all`和
`local_full_remote_shared`的LIDU继续使用；`hbm_full_remote_shared`的LISSend/ScatterSFA
不使用该列。BIND、plan generation、
APPLIED和错误状态留在DU/runtime中，不能复用此列编码另一套状态机。

按§12.1的两种策略，目标读写关系为：

| 阶段 | 对cache_slots_pool的行为 |
| --- | --- |
| `acquire(request_id)` | 复用原实现，清空该稳定row为-1 |
| HBM full模式的LISSend | 只读shared residency，将token转换为hit slot或负token；另外保留full原生TopK |
| HBM full模式的PoolDU | 不直接访问HBM Tensor；维护对应D endpoint的CPU residency并生成plan |
| 本地full模式的LIDU | 唯一DU和mirror写者；保留初始化metadata语义；Pool不重做索引决策 |
| full本地KSC、shared ScatterSFA | 按本模式的唯一plan安装各自层KV；本地模式的ScatterSFA不写mirror |
| HBM full模式的末shared消费者 | 按records一次提交victim清理和token→slot新映射 |
| 下一轮LISSend | 只看到已完整提交的上一代映射 |
| `DrainRows`后release | 复用原请求行生命周期；未排空前不得绑定新request handle |

因此HBM full模式的Pool CPU可保留`owners/tokenSlots/victim/free/pending plan`作为DU实现细节，
本地full模式的Pool只缓存不可变搬运计划。但框架/NPU
只有上述一张residency表。CopySFA写、下一轮LISSend读必须在Torch alias和设备依赖上指向同一
持久Tensor。Graph warmup除恢复该NPU row外，还必须排空/恢复对应Pool session；只调用
`restore_after_graph_capture()`不能撤销已经发送的DU命令。

### 3.4 其它现有映射及其作用域

| 映射 | 当前表示 | 生命周期 | 远端接入方式 |
| --- | --- | --- | --- |
| `request_id → stable_pool_row` | worker内请求稳定状态行 | 从首次acquire到`finished_req_ids` | 复用；再增加row→remote handle的BIND |
| `batch_row → stable_pool_row` | `resident_pool_indices` | 每个forward重新投影 | 直接作为LISSend的`request_rows` |
| `selection_state_id → cache_slots plane` | full Indexer选择状态 | 模型初始化时固定 | 初始化时传`layer_to_selection_group`给DU session |
| `payload_layer → selection source` | full层自身或最近一个full层 | 模型初始化时固定 | GLM5.2生成SELECT_PLAN/GATHER_ONLY关系 |
| `batch_row,logical_page → HBM block` | vLLM各cache group block table | vLLM block allocator生命周期 | PUT只用resident表找源；LISSend只用Indexer表 |
| `stable_row,logical_page → local DRAM block` | 本地DRAM `logical_block_table` | 请求生命周期 | 远端改为Pool remote_page_table，不做H2D镜像 |
| `mapping_version` | 当前batch row投影是否变化 | worker本地单调计数 | 仅用于刷新本地cache，不是remote_page_table版本或wire generation |
| `candidate_lens[batch_row]` | 本轮Indexer历史候选边界`H` | 每个forward更新 | remote backend按`D_bound`和dense-tail策略生成，满足`H<=D_bound`；不直接令其等于容量或最新`D_done` |
| `row_modes[batch_row]` | PAD/DENSE/SPARSE | 每个forward投影 | 控制是否进入远端路径，不作为Pool全局请求状态 |

`selection_state_id`不是payload layer：普通模型可以一层一组；GLM5.2的full层分配一个紧凑
state id，后续shared层只保存`selection_source_layer_id`并复用该选择结果。当前映射在模型
初始化绑定`DSALayerOffloadContext`时建立，不需要每step传给Pool。远端DU session初始化时应
一次性接收`layer_to_selection_group: CPU INT32[payload_layers]`，后续wire只携带当前
payload layer/plan generation。

vLLM原生block table也有不同物理组：Indexer表覆盖完整上下文；resident MLA表在SPARSE阶段
固定为`[budget blocks][tail parity0][tail parity1]`。PUT从resident表解析当前满页的HBM源块，
LISSend从Indexer表读取历史key；两张表不能互换，也都不是Pool远端remote_page_table。

### 3.5 映射创建、重排与释放边界

当前框架行为是：

1. 请求首次进入worker active batch时，`acquire(request_id)`分配稳定row并清空全部
   selection-state的cache row。
2. InputBatch每步可以改变`batch_row`；`resident_pool_indices`按最终行序重建，但稳定row不变。
3. 请求本轮暂未调度、临时离开persistent InputBatch时，不释放稳定row。
4. 只有scheduler发出`finished_req_ids`时，当前本地实现才释放row，并通过callback立即回收
   对应本地DRAM ledger。

远端接入必须修改第4步的时序，而不是修改映射含义：

```text
finished_req_id
  → 标记stable row停止新PUT/SELECT/FETCH
  → Pool DrainRows(row)
  → 等待DU计划、reply读取、URMA DMA和最终消费确认归零
  → Pool返回UNBOUND
  → resident_token_pool.release(request_id)
  → stable row才可分给新请求
```

否则新请求可能复用同一个row，而Pool仍将旧请求的迟到命令或completion路由到该row。
首版允许请求从InputBatch暂时消失后再次出现，因为BIND仍存活；不支持在没有drain的情况下
把同一个stable row绑定到另一个request handle。

## 4. 状态归属

| 状态 | 权威所有者 | 是否跨 D 共享 |
| --- | --- | --- |
| PUT_DONE历史 KV 字节 | PUT/存储服务 | 可以读取同一 backing |
| 请求远端 DRAM block table | PUT/存储服务 | 由PUT_DONE确认的版本快照共享 |
| done 历史前缀 | PUT/存储服务，框架保留已确认副本 | 随请求交接 |
| bound 历史前缀及remote_page_table版本 | 对应 DU session，框架保留确认副本 | 各消费者分别安装 |
| Pool DU的token→slot、`owners`、victim/free及pending install | 对应D的DU服务；全部是Pool私有实现 | 不共享，也不向框架/Torch/wire暴露 |
| NPU `cache_slots_pool[SG,R+1,W]`（当前远端代码内部名`mirror`） | 直接复用`DSAResidentTokenPool`；框架持有，selection group最终消费者提交 | 对应D、selection group，不跨D共享；有效token域`[0,C)`不含padding/metadata |
| Indexer block table/cache | 框架/NPU | 不因 KV 卸载而移入 Pool |
| command/reply/completion、SQ/CQ、generation/APPLIED | 对应连接 | 不共享 |

**PUT提交只证明作业已入队；PUT_DONE确认数据、页记录和目标连续前缀已可读，
BIND/REFRESH才确认目标DU已安装该版本。以上任何一步都不证明NPU已安装KV。**
PUT_DONE不修改DU residency、NPU `cache_slots_pool`或APPLIED。

## 5. 服务编排、进程与共享内存

首个整网闭环使用一个TP2 replica、两个DU endpoint以及独立PUT入口。推荐先新增一个
`urma_pool_server` C++外层服务编排器：进程内只创建一份共享KV Store，同时监听Store控制、
PUT和多个DU endpoint端口。它不是简单地通过`system()`启动多份现有`urma_mock_pool`，也不能
让每个端口各自创建fixture backing、allocator和请求页表。

目标DP4 × TP2扩展为八个单连接DU/Get endpoint，各自固定服务一个worker endpoint：

```text
DU端口19090 → D0
DU端口19091 → D1
...
DU端口19097 → D7

PUT入口 → 独立控制/数据上传处理，不替换以上 active session
```

以上端口仅示意。DP 与 NPU 不一定一一对应：若有 TP，endpoint 仍需按实际 worker/shard
配置；同一个 DP 内的 TP ranks 不能按“不同请求”处理。

### 5.1 C++ wrapper与服务边界

推荐的对象关系如下：

```text
UrmaPoolServer
├── RemoteKvStore                 # 唯一共享的KV数据、allocator和PUT_DONE目录
├── StoreControlService          # OPEN/CREATE/PUT/PUT_DONE/CLOSE与页表查询
├── PutService                   # 同步TCP PUT；后续承载URMA READ描述符处理
├── DuService[0]                 # endpoint 0的连接、DU、gather与URMA WRITE
├── DuService[1]                 # endpoint 1的独立状态
└── AdminService（可选）         # READY、统计、drain；不进入数据热路径
```

各对象的资源所有权必须固定：

- `RemoteKvStore`唯一拥有共享DRAM arena、allocator、待完成页、PUT_DONE远端页表快照及版本。
- 每个`DuService`独立拥有其TCP bootstrap连接、URMA context/jetty/channel、reply/completion
  注册区、DU residency、poll/gather线程和session状态；不同endpoint不能共享active session。
- `PutService`可以修改Store，但新PUT连接不得关闭、重置或替换任何DU session。
- `UrmaPoolServer`负责配置校验、端口监听、Store创建、服务启动顺序、READY发布及退出排空；
  不实现DU算法或KV布局。
- 首版不要假定UMDK context能被多个服务线程无锁共享。每个endpoint先独立持有当前已验证的
  建链资源；确认底层线程安全和资源上限后，再考虑共享device context。

建议的端口划分为：

| 服务 | 示例端口 | 端口上的内容 |
| --- | ---: | --- |
| Store control | 19080 | Store/请求生命周期、PUT元数据、PUT_DONE和指定版本页表查询 |
| PUT data | 19081 | 首版CPU/TCP页数据上传；避免大payload阻塞Store控制请求 |
| DU endpoint 0..N | 19090.. | 每个NPU worker独立的资源交换、DU命令与完成协议 |
| Admin（可选） | 19070 | health、READY、统计快照和优雅drain，不承载KV数据 |

这些端口主要承载TCP bootstrap、资源交换和控制协议；DU/Get的KV payload仍走URMA。一个
DU端口对应一个可独立重连的endpoint，不代表另建一份Store。Store control与PUT data首版也可
共用一个端口并通过opcode区分，但大页上传会造成控制面队头阻塞，整网性能验证建议分开。

配置对象保持图外、进程级：

```cpp
struct DuEndpointConfig {
    std::string name;
    uint16_t control_port;
    std::string device;                 // 例如"npu:6"
    std::string local_eid;
    std::vector<int> poll_cpus;
    std::vector<int> gather_cpus;
    uint32_t worker_count;
    uint32_t concurrency;
};

struct PoolServerConfig {
    uint16_t store_control_port;
    uint16_t put_data_port;
    uint16_t admin_port;
    std::vector<DuEndpointConfig> du_endpoints;
};

class PoolService {
public:
    virtual void Start() = 0;
    virtual void StopAccepting() = 0;
    virtual void Drain() = 0;
    virtual void Join() = 0;
    virtual ~PoolService() = default;
};
```

端口、EID、channel、jetty、socket和runtime指针均不得进入Torch算子schema。框架在GraphEx
capture外调用C++ client完成连接；设备算子继续从隐藏runtime取得caller-owned command、reply、
completion和注册GVA。wrapper只改变服务端部署，不改变这一图内地址约束。

### 5.2 启停和重连语义

启动顺序固定为：创建/恢复Store backing，打开全部监听端口，启动PUT和各DU service，最后
发布READY。任一必需端口绑定或资源初始化失败时不得发布部分READY。

退出顺序固定为：停止接收新请求，停止产生新PUT/DU工作，排空DU的DMA与APPLIED，完成或取消
在途PUT，关闭各session并注销URMA资源，最后卸载Store backing。`SIGTERM`必须走这条路径；
不能先析构共享Store再等待DU线程退出。

DU endpoint断链仅销毁该endpoint的连接资源和私有residency，不删除Store中的请求、payload或
已PUT_DONE页表。重连后通过`Bind/Refresh`恢复指定版本。当前`urma_mock_pool`的“新raw客户端替换
全局active session”只能保留在单连接兼容入口中，不能进入`urma_pool_server`。

首版采用单进程、多service对象，减少Store查询IPC并保证只有一个allocator。后续若需要故障
隔离，可演进为supervisor＋多个子进程，共享mmap backing和`region_id + offset`目录；子进程
必须在初始化URMA context和工作线程前由supervisor启动并`exec`，不能在设备资源初始化后
直接`fork()`。两种部署应复用相同的Store/DU/PUT接口，不改变wire协议。

示意启动命令：

```bash
./urma_pool_server \
  --device npu:6 \
  --store-control-port 19080 \
  --put-data-port 19081 \
  --du-endpoint tp0:19090 \
  --du-endpoint tp1:19091 \
  --poll-cpus 2,4 \
  --gather-cpus 6-68:2 \
  --du-workers 32 \
  --du-concurrency 2
```

命令仅定义目标CLI；实际解析应支持配置文件或重复的endpoint参数，并在启动日志中打印展开后的
等效配置、监听地址、device/EID、CPU绑定和Store identity。日志不得打印裸KV内容。

### 5.3 backing

同一内存池服务器上的进程可映射同一个文件，例如 `/dev/shm/remote_kv_pool`。

- 共享同一 backing/offset 空间，不要求各进程映射到同一虚拟地址。
- 不同机器的同名 `/dev/shm` 文件不是同一份内存。
- 共享记录使用 `region_id + offset`，不能存某个进程的裸 CPU VA/GVA。
- 每个 DU 服务将需要访问的区域映射到本地，通过本地基址解析页地址。
- 首版单 PUT writer，或每个 writer 独占分配区；不实现全局并发 allocator。
- PUT_DONE后的页只读；固定请求测试结束前不回收、不覆盖。
- backing 的创建、定尺寸、删除由统一生命周期管理，子进程不能各自 truncate/unlink。
- 容量、NUMA 放置、内存驻留和 URMA 注册要分别核对，不能把 mmap 等同于 DMA 注册。

### 5.4 Get 不必注册整个共享 backing

保留现有路径即可：

```text
共享backing的CPU VA → CPU gather → 本进程注册reply区 → URMA WRITE
```

各进程维护自己的注册资源，不跨进程传注册句柄。
未来 PUT 改为 URMA READ 拉取 HBM 时，再决定注册目标分区还是使用已注册中转区。

## 6. 请求级远端存储模型

```text
RequestStore[request_handle]
    layout / token_capacity / allocation identity
    remote_page_table_version
    done_full_blocks
    done_snapshot.remote_page_table[payload_layer][logical_page]
        → RemotePageRef{region_id, offset}
```

布局仍为 Layer-first，逻辑管理单位仍为 page。
当前 C8 契约为128 token/page、656B/token，每页每层83,968B，即82KiB。

Store内部页目录至少区分：未完成写入、数据已完成、已被某次PUT_DONE纳入可读远端页表版本。
分配了地址不等于可读；已完成的个别页也不意味着连续前缀可以直接越过缺页。

首版每请求采用所有相关payload layers都就绪的共同前缀，不做逐层不同水位的调度。
这里的“done/durable”表示远端 DRAM 可读，不承诺掉电持久化。

框架区分三个水位，均以完整 page 数记录：

| 水位 | 含义 | 推进时机 |
| --- | --- | --- |
| planned | 本轮准备上传到的前缀 | dump plan 生成 |
| done | 存储服务已经PUT_DONE确认的连续可读前缀 | PUT_DONE 成功 |
| bound | 当前 DU 已安装、可供本次 Get 使用的前缀 | BIND/REFRESH 成功 |

设备metadata中的`H`由当前`D_bound`与dense-tail策略共同决定，不直接取Store最新
`D_done`。同一个请求的TP workers采用一致的计算边界；一方REFRESH失败，不得让另一方
单独推进`D_bound/H`。

### 6.0 远端页表：名称、翻译类型与版本快照

本文原先称为manifest的对象，统一称为**远端页表快照**，其中负责地址映射的数组称为
**远端页表（remote_page_table）**。不是仅把一个地址数组改名：请求身份、PUT_DONE版本和
连续可读前缀仍属于快照合同，不能在重命名时删除。

#### 6.0.1 页表的逻辑索引

在指定Store实例、指定请求已PUT_DONE版本的上下文内：

```text
remote_page_table[request_handle][payload_layer][logical_page]
    -> RemotePageRef{region_id, offset}

logical_page = token_id / 128
token_in_page = token_id % 128
```

- 第一维是存储`request_handle`，不是active batch下标或`req_pool_entries`中的row。
  handle是不透明身份，上述方括号表示逻辑查找，不要求用大handle直接索引一个稠密数组。
- 最后一维是**请求内逻辑页号**，不是Pool物理block ID，也不是HBM block table里的物理块号。
- `payload_layer`对应KV物理层，不是selection group。shared层共享选择计划，不共享KV字节。
- 当前656B latent KV合同不增加TP shard维度；TP rank是消费者/副本身份，不改变页身份。
- `region_id`定位Store共享backing区域，`offset`是该页相对region起点的字节偏移。
  它不是CPU VA、NPU地址或URMA GVA；数据布局由StoreLayout确定。

#### 6.0.2 固定宽度的页表项与快照头

下面是逻辑类型，不可直接按C++自然布局发送；页表数据只在Store与DU控制面之间传递。

```cpp
struct RemotePageRef {
    StoreRegionId region_id;       // uint32；Store内backing身份，0表示无有效页
    uint32_t reserved;             // 必须为0
    uint64_t offset;               // 页基址的字节偏移；offset=0本身合法
};

struct RemotePageTableSnapshotHeader {
    StoreId store;
    RequestHandle request;
    RemotePageTableVersion version;
    uint32_t payload_layers;       // L
    uint32_t page_capacity;        // P=ceil(token_capacity/page_tokens)
    uint32_t done_full_blocks;     // K；所有相关payload层共同可读的页前缀
    uint32_t reserved;             // 必须为0
};

// 每个请求快照的CPU逻辑视图，layer-first；不是Torch图内Tensor。
// RemotePageRef remote_page_table[L][P];
// [layer][0:K]必须全部有效；[layer][K:P]在此快照中不可读。
```

这是语义上的完整视图，不要求每次PUT_DONE复制L×P项，或每次REFRESH传输完整容量。
首次可只传已确认的L×K项，追加更新可只传各层`[old_K,new_K)`；增量必须携带请求身份、
基准版本和目标版本，DU确认与当前绑定匹配后才能安装。版本号不等于K，也不等于transfer
generation。旧快照可共享不可变页项，但它自己的版本、有效前缀和读取范围不能被后续追加改变。

#### 6.0.3 DU热路径：解析为本进程page_base

DU在BIND/REFRESH时将页表项解析成本地地址视图，热路径仍直接查数组：

```text
bindings[session][row] = {request_handle, remote_page_table_version, bound_full_pages}

ref = 指定版本的remote_page_table[request_handle][layer][logical_page]
local_page_bases[row][layer][logical_page]
    = local_region_base[ref.region_id] + ref.offset

token_cpu_va = local_page_bases[row][layer][token_id / 128]
             + (token_id % 128) * 656
```

`local_region_base`与`local_page_bases`均为DU进程私有的CPU地址；只对已绑定、可读页有效。
实际实现可保持当前`pageBases_`的扁平布局，不要求按上述书写顺序重新排内存。
不同DU进程可以把同一region映射到不同VA，不能把一个进程算出的page_base发给另一个进程。
这里查到的是CPU gather源地址；后续仍为CPU gather到注册reply区，再URMA WRITE回NPU。

因此用户所说的`table[req][layer][page] = page_base`适合描述**DU解析后的本地视图**；
跨进程的权威远端页表必须保存`RemotePageRef`。这两张视图不是两份可独立更新的权威表。

#### 6.0.4 原manifest承担的功能全部保留

| 阶段 | 远端页表相关行为 | 明确不表示什么 |
| --- | --- | --- |
| CREATE | 建立请求身份/容量；尚无有效PUT_DONE版本 | 不分配HBM、不初始化warm residency |
| PUT提交 | 分配页、写入数据并记录单页READY状态 | 单页READY不等于目标前缀PUT_DONE |
| PUT_DONE | 确认数据完成，检查各层`[0,K)`连续可读，原子产生页表版本与K | 不改变D的现有绑定，不搬运KV到D |
| BIND/REFRESH | DU查询指定页表版本、解析本地pageBases，成功后ACK版本/K | 不隐式追随最新版本；REFRESH不重置DU residency |
| SELECT/GATHER_ONLY | 计划固定handle、页表版本及selection代次 | follower不能中途改用新版本 |
| PD交接 | 传Store身份、handle、页表版本与长度；D自行绑定 | 不传P的裸地址，也不继承P的HBM slot |
| 关闭/回收 | 旧版本引用、计划和DMA排空后按生命周期回收 | 不因换了最新版本就释放旧读者的页 |

PUT正在写入的页属于**待完成页目录**，不放进当前可读快照。Store是PUT_DONE的唯一写入者；框架只
持有handle/version/水位确认副本；DU的地址视图只能从成功安装的快照构建。页表版本既不
描述HBM命中情况，也不替代owners/mirror或cold/warm初始DU状态。

#### 6.0.5 术语与拟议接口字段迁移

| 原名称 | 本文统一名称 | 类型/语义 |
| --- | --- | --- |
| manifest | remote page table snapshot／远端页表快照 | 页表＋Store/请求身份＋版本＋可读前缀 |
| ManifestVersion | RemotePageTableVersion | uint64，0无效 |
| manifest_version | remote_page_table_version | 单请求页表版本；Torch控制列用非负INT64 |
| manifest_versions | remote_page_table_versions | CPU INT64[N]，顺序与输入请求/row一致 |
| manifest中的地址映射 | remote_page_table | RemotePageRef的layer-first逻辑数组 |
| DU已解析页地址 | local_page_bases（现有实现为pageBases_） | 本进程CPU地址；不进入控制wire或Torch schema |

本次同步更新本文的PutDoneBatch、BoundBatch、BIND/REFRESH与拟议wire字段命名，不新增
一套兼容别名。现有fixture wire的`kvVersion`仍是现有代码字段，不能宣称已完成重命名；
将来真正升级时需同时修改公共协议头、客户端、Pool及框架适配，不能只改Python关键字。
本节不新增独立发布RPC；PUT_DONE/BIND/REFRESH仍是三个不同的完成语义，不恢复框架侧远端物理页表。

### 6.1 固定宽度类型与无效值

双方 ABI 不使用 `size_t`、裸指针、C++ `bool` 或自然布局枚举。以下是**逻辑 C++ 合同**；
控制 wire 仍须逐字段编码为小端并显式对齐，不能直接 `send(sizeof(struct))`：

```cpp
using StoreId = uint64_t;          // 存储进程实例；重启后必须变化
using SessionId = uint64_t;        // 一个NPU endpoint与DU服务的连接
using RequestHandle = uint64_t;    // Store内全局请求身份
using RemotePageTableVersion = uint64_t;  // PUT_DONE确认的远端页目录版本，0无效
using OperationId = uint64_t;      // 图外控制命令幂等/诊断身份
using Generation = uint64_t;       // 图内传输代次，0无效
using PlanGeneration = uint64_t;   // shared selection计划代次，0无效

using RegionId = uint32_t;         // 连接内注册内存身份，0无效
using StoreRegionId = uint32_t;    // Store共享backing身份，0无效；与连接RegionId命名空间独立
using RequestRow = int32_t;        // 某个session内稳定紧凑行，-1无效
using LogicalPage = int32_t;       // 请求内逻辑页号，-1无效
using PoolBlockId = uint32_t;      // Pool物理块号，0为空块
using PayloadLayer = uint32_t;     // KV payload层，不等于selection group
using SelectionGroup = uint32_t;   // Indexer选择状态组
using TokenId = int32_t;           // 请求内逻辑token位置
using HbmSlot = int32_t;           // 某D实例的逻辑resident slot，-1无效
```

Torch CPU 控制 Tensor 使用 `INT64` 承载所有 `uint64_t` 身份，并限制值不超过
`INT64_MAX`；NPU 图内 `generation/ticket/status` 同样使用 `torch.int64`。页、row、token、
slot 与计数统一使用 `torch.int32`。KV payload 是 opaque bytes：C8 packed 的物理存储统一
按 `torch.int8`/`uint8_t` 搬运，不执行 FP8 数值转换；只有计算算子把同一字节解释为
FP8 CKV、BF16 KPE 与 FP32 scale。

### 6.2 vLLM提供给Pool的身份和数据

vLLM 是请求生命周期与 HBM 源块的权威，至少提供以下控制对象：

```cpp
enum class KvFormat : uint32_t {
    kPackedC8_656 = 1,     // 当前GLM5.2目标
    kSplitCkvKpe1152 = 2,  // GLM5.1/兼容路径，首版可拒绝
};

struct StoreLayout {
    uint32_t abi_version;
    KvFormat format;
    uint32_t page_tokens;          // 当前为128
    uint32_t token_bytes;          // C8为656
    uint32_t payload_layers;
    uint32_t max_requests;
    uint32_t max_tokens_per_request;
};

// request_id可为字符串；客户端先与run namespace一起规范化为两个非负INT64。
struct RequestKey {
    uint64_t namespace_id;
    uint64_t request_id;
};

struct CreateRequestSpec {
    RequestKey key;
    uint32_t token_capacity;
    uint32_t flags;
};

// 图内异步PUT的拉取描述；同步CPU上传不要求注册源region。
struct PutPageDesc {
    RequestHandle request;
    LogicalPage logical_page;
    PayloadLayer payload_layer;
    uint32_t bytes;                // C8固定83968
    RegionId source_region;        // 已注册HBM/Host region；不是裸GVA
    uint64_t source_offset;
};
```

框架已有值到新合同的映射如下。只有第一列是 vLLM 当前能实际提供的内容：

| vLLM来源 | ABI类型 | Pool用途 | 禁止混用 |
| --- | --- | --- | --- |
| scheduler `request_id` + run/DP namespace | `RequestKey` | 幂等CREATE | 不用batch row或Python hash作全局身份 |
| `resident_pool_indices_cpu` | `RequestRow` / CPU `INT32[N]` | session内BIND及图内寻址 | 不是`RequestHandle` |
| `num_computed_tokens`、accepted长度 | `INT32[N]` | committed/visible边界 | MTP draft不能推进done水位 |
| `_prepare_dump_plan()` 的逻辑块号 | `LogicalPage` / CPU或NPU `INT32[N]` | PUT页身份 | 不把HBM block id传成逻辑页 |
| resident block table中的源物理块 | NPU `INT32[N]` | PUT源地址解析 | 仅客户端有效，Pool不保存 |
| `packed_kv` layer view | NPU byte storage `[P,128,1,656]` | PUT的URMA READ源、CopySFA目标 | Indexer cache不进入该Store |
| `actual_seq_lengths_query` | NPU `INT32[B]` | MTP3 TND边界 | 不等于候选长度 |
| 历史候选`H`/committed`A`/四路visible`Vq` | NPU `INT32[B,6]` | LISSend/Pool DU真实长度 | `H<=D_bound`；不直接使用Pool最新`D_done` |
| Indexer TopK | NPU `INT32[4B,2048]`，与发送命令共用HBM区 | 远端DU输入 | 不携带远端GVA |

`request_id` 在 vLLM 中可能是字符串，因此 `RequestKey` 的生成规则必须在框架适配层冻结；
首版可由控制面分配单调 `request_id` 并保存字符串映射，不依赖有碰撞风险的临时哈希。

### 6.3 Pool提供给vLLM的身份、状态和数据

Pool 是远端块分配、remote_page_table 与每个 D session 的 DU residency 权威，返回以下对象：

```cpp
struct CreatedRequest {
    RequestHandle request;
    uint32_t token_capacity;
    uint32_t reserved;
};

struct PutDoneRequest {
    RequestHandle request;
    RemotePageTableVersion version;
    uint32_t done_full_pages;
    uint32_t reserved;
};

struct BoundRequest {
    RequestRow row;
    uint32_t reserved0;
    RequestHandle request;
    RemotePageTableVersion version;
    uint32_t bound_full_pages;
    uint32_t reserved1;
};

enum class RegionMemory : uint32_t {
    kHostDram = 1,
    kNpuHbm = 2,
};

enum RegionAccess : uint32_t {
    kPoolRead = 1U << 0,
    kPoolWrite = 1U << 1,
};

struct RegisteredRegion {
    RegionId id;
    RegionMemory memory;
    uint64_t bytes;
    uint32_t access;
    uint32_t alignment;
};

// 请求可以一边保留旧PUT_DONE版本，一边写下一批页，因此写入/完成不能放进
// 一个互斥的RequestState枚举。
enum class RequestLife : uint32_t {
    kOpen = 1,
    kDraining = 2,
    kClosed = 3,
    kFailed = 4,
};

enum class PageState : uint32_t {
    kFree = 0,
    kReserved = 1,
    kWriting = 2,
    kReady = 3,
    kReclaimable = 4,
};

enum class BindingState : uint32_t {
    kEmpty = 0,
    kBound = 1,
    kDraining = 2,
    kClosed = 3,
};

struct InstallRecord {
    TokenId token;
    HbmSlot destination_slot;
    TokenId victim_token;          // -1表示空slot
};

struct DuReplyHeader {
    Generation generation;
    uint32_t status;
    uint32_t unique_misses;
    uint32_t route_count;
    uint32_t metadata_bytes;
    uint64_t payload_bytes;
};
```

Pool 内部页目录条目至少包含
`{request, version, payload_layer, logical_page, region_id, offset, state}`；框架只保存
`request/version/full_pages` 的确认副本，不接收 `region_id/offset/GVA`。DU reply 继续沿用当前
`InstallRecord + routes + payload[M,656]`；`routes` 为 `uint32_t`，高位为 install bit，低位为
本组 record ordinal。Pool 不向框架暴露 CPU VA、pageBases、owners 或 free-list。
`RegisteredRegion` 是连接初始化返回的稳定身份：PUT源HBM通常只有`kPoolRead`，
reply/completion/staging通常只有`kPoolWrite`。GVA只存在于客户端runtime与Pool transport内部，
连接控制协议用`RegionId+offset`描述注册源/目标；远端页表用独立的
`StoreRegionId+offset`描述共享backing。Torch schema不暴露这两套region ID或GVA，
由隐藏runtime持有并解析，不能把Store region当成URMA注册句柄。

三条生命周期彼此正交：

```text
请求：   OPEN ─────────────→ DRAINING → CLOSED
页：     FREE → RESERVED → WRITING → READY → RECLAIMABLE
DU绑定： EMPTY → BOUND ────→ DRAINING → CLOSED
```

- `PUT_DONE`仅在目标数据和页记录已READY，且所有required payload layers的`[0,K)`
  连续可读时成功；它原子产生新页表版本与done水位。
- 请求保持OPEN时可以继续为下一版本写新页，旧页表快照仍可被DU读取。
- `BIND/REFRESH`只改变某个session的binding，不改变页生命周期；多个D可绑定同一页表版本。
- `CopySFA/APPLIED`只确认一次DU计划已消费，不发布页，也不关闭请求。
- `DrainRows`先停止新DU并等reply/DMA/计划归零；`CloseRequests`还要等全部binding和PUT归零。
- 首版不做在线页回收；CLOSED请求的页在作业关闭时统一进入RECLAIMABLE并归还free-list。

### 6.4 复用本地DRAM方案的Tensor外观

本地 `DSAHotDRAMStore` 已经提供可复用的四个核心抽象：固定容量 block-id 空间、
`row×logical_page→block_id` 表、批量 `reserve_blocks()`、连续 durable full-page 水位。
远端后端应复用 dump plan、水位和 layer view，不复制 scheduler 算法。

为尽量保持框架形态一致，每个远端 layer 可以暴露：

```cpp
struct PackedArenaView {
    at::Tensor logical_tensor;     // Meta INT8[capacity+1,128,1,656]
    StoreId store;
    StoreRegionId region_id;       // backend私有，不交给scheduler/模型作为远端页表
    uint32_t capacity_blocks;
};
```

这里的 `logical_tensor` 只是**大 Tensor 外观**：用于 shape/dtype/capacity 校验，不分配本地
DRAM/HBM，禁止 `data_ptr()`、普通 `copy_()` 或进入 GraphEx。真实远端身份由持有它的
`RemotePackedArena` Python/C++对象保存，图内算子只接收真实 HBM 源 Tensor和页ID。
不能用 `mmap(PROT_NONE)` 或伪造外部指针构造“看起来可访问”的普通Tensor；一旦框架或
编译器插入通用TensorMove会直接出错。

因此本地和远端后端共享的是以下语义接口，而不是强迫二者返回完全相同的可解引用对象：

```cpp
class PackedKvStoreBackend {
public:
    // 框架backend内部方法，不注册为Torch算子；CPU Tensor要求见7.9.3。
    virtual PackedArenaView AddPackedLayer(PayloadLayer layer, const at::Tensor& hbm_layer) = 0;
    virtual void ReservePages(const at::Tensor& request_rows, const at::Tensor& logical_pages) = 0;
    virtual void SubmitDump(PayloadLayer layer, const at::Tensor& request_rows,
        const at::Tensor& logical_pages, const at::Tensor& source_blocks) = 0;
};
```

本地实现的 `logical_tensor` 是真实 swapped-memory arena，`SubmitDump` 调用现有
`kv_cache_full_block_dump_c8`；远端实现使用 Meta 外观，首版 `SubmitDump` 调用同步
`dump_packed_pages`。
本地durable更新与远端PUT_DONE/REFRESH仍分开编排；远端后端通过
`WaitPutDone()`取得确认结果。
`active_dram_block_table` 对远端热路径不再 H2D：远端页目录由Pool持有。

## 7. Torch/Python 侧图外接口（拟议）

以下控制方法放在 Python store/session 封装与 C++ binding，不注册为图内计算算子。
所有动态分配、字符串解析、网络控制和同步 PUT 均在 capture/replay 之外。

### 7.0 API分层与返回载体

图外控制面通过 pybind/C++ runtime 暴露，批量返回连续 CPU Tensor；不使用设备算子伪装
socket RPC。OPEN必须先返回能力，不能由客户端根据版本号猜功能：

```cpp
enum PoolFeature : uint64_t {
    kPutCpuBytes       = 1ULL << 0,
    kPutPullUrma       = 1ULL << 1,
    kSelectGet         = 1ULL << 2,
    kFetchShared       = 1ULL << 3,
    kPackedC8_656      = 1ULL << 4,
    kSplitCkvKpe1152   = 1ULL << 5,
    kSelectPlan        = 1ULL << 6,
    kAsyncApplied      = 1ULL << 7,
};

struct PoolCapabilities {
    uint32_t abi_version;
    uint32_t wire_version;
    uint64_t features;
    uint32_t max_requests;
    uint32_t max_pages_per_put;
    uint32_t max_batch_per_group;
    uint32_t max_unique_misses_per_group;
    uint32_t max_inflight_transfers;
    uint32_t required_alignment;
};

struct OpenStoreResult {
    StoreId store;
    PoolCapabilities capabilities;
};
```

远端全量功能对照至少要求`kPutCpuBytes | kSelectGet | kPackedC8_656`；GLM5.2固定性能路径要求
`kSelectPlan | kFetchShared | kAsyncApplied | kPackedC8_656`。异步PUT只有在`kPutPullUrma`存在时
启用。shared层未必具有独立LI输入/权重，不能默认通过逐层重做SELECT降级。建议最小接口为：

```cpp
class RemoteKvStore {
public:
    // 图外连接 Store 控制服务、校验布局并返回实例身份/真实能力；不创建请求或 DU 连接。
    // ShardId 是固定存储合同字段，不能把 TP replica rank 自动解释成 latent KV 分片。
    OpenStoreResult Open(const std::string& endpoint, const StoreLayout&, ShardId);
    // 图外批量建立 namespace/request_id→handle，结果与输入同序。
    // 相同身份、相同容量/layout 幂等；冲突失败。仅创建目录，不上传 KV 或初始化 residency。
    std::vector<CreatedRequest> Create(c10::ArrayRef<CreateRequestSpec>);
    // 同步上传一个 payload layer 的 N 个完整页；handles/pages 两列按条目一一对应。
    // handles 是 Store 请求身份，pages 是请求内逻辑页号；目的物理块由服务端分配。
    // packed_bytes 是 N*128*656 个连续 CPU 原始字节，不做 FP8→UINT8 数值转换。
    // 返回时本批数据及单页 READY 记录已写完，CPU 源 buffer 可复用。
    // Store 自动检查所有 required layers 的连续前缀，满足条件时产生 PUT_DONE；
    // 本次单层 PUT 成功不保证目标前缀完整，仍需 WaitPutDone 确认。
    // 不推进 DU binding/D_bound，不更新 HBM mirror，不覆盖已 PUT_DONE 的页。
    void PutPackedPages(PayloadLayer, c10::ArrayRef<RequestHandle>,
        c10::ArrayRef<LogicalPage>, c10::ArrayRef<uint8_t> packed_bytes);
    // 图外等待每请求达到 full_pages[i] 指定的目标连续页数，单位为 page。
    // 同序返回 handle/version/实际完成前缀，实际前缀允许超过目标。
    // 只查询/等待 PUT 自动产生的完成状态，不再搬 KV，不另发发布提交，不推进 bound。
    std::vector<PutDoneRequest> WaitPutDone(
        c10::ArrayRef<RequestHandle>, c10::ArrayRef<uint32_t> full_pages);
    // 停发并 drain 后关闭指定请求；确认 binding/PUT/plan/DMA 无引用后逻辑关闭。
    // 物理页可按作业规则延迟回收；不关闭 Store 或其他 session。
    void CloseRequests(c10::ArrayRef<RequestHandle>);
};

struct BindRequestSpec {
    RequestRow row;
    uint32_t reserved;
    RequestHandle request;
    RemotePageTableVersion version;
};

struct RefreshRequestSpec {
    RequestRow row;
    uint32_t reserved;
    RemotePageTableVersion version;
};

struct DuSessionConfig {
    uint32_t max_rows;
    uint32_t max_slots;
    uint32_t max_groups;
    uint32_t source_capacity;
    uint32_t max_inflight_transfers;
    // layer_to_selection_group是初始化时一次性CPU INT32[payload_layers]。
};

class RemoteDuSession {
public:
    // DU控制/数据建链与Store remote_page_table查询分开，不假设两者同一endpoint。
    // 图外固定 NPU、Store 实例和层→selection group 映射，创建隐藏通信资源。
    // 返回新 session 身份；此时尚未绑定任何请求 row，不继承生产者的 HBM residency。
    SessionId Connect(const std::string& du_endpoint, const std::string& store_endpoint,
        StoreId, const std::string& device, const std::string& device_eid,
        const DuSessionConfig&, c10::ArrayRef<int32_t> layer_to_selection_group);
    // 静止点绑定 stable row→Store handle/指定页表版本，解析 page_base 并初始化 cold DU。
    // 返回同序的 row/handle/version/已安装前缀；ACK 后框架才可推进对应 D_bound。
    std::vector<BoundRequest> Bind(c10::ArrayRef<BindRequestSpec>);
    // 静止点为已绑定 row 安装指定新版本；保留既有 DU residency。
    // 返回实际安装结果，不隐式追随 Store 最新版本，不在 shared plan 中途刷新。
    std::vector<BoundRequest> Refresh(c10::ArrayRef<RefreshRequestSpec>);
    // 框架先停发并完成本地消费者；等待真实最终 APPLIED、plan/gather/回包 DMA 排空。
    // 成功后逻辑解绑这些 row，首版作业内不复用；不删除共享 payload，不伪造设备成功。
    void DrainRows(c10::ArrayRef<RequestRow>);
    // 对本 session 全部行执行 drain；图已不再 replay 后释放连接/注册资源。
    // 失败不授权释放仍可能被 DMA 使用的内存；不关闭其他 session 或 Store。
    void Close();
};
```

上述同步控制接口只在成功返回后授予注释中的完成保证；失败向调用者传播错误，
不承诺回滚已经写完的部分页。框架不能据部分成功推进整批 done/bound，亦不能将
返回 `None` 解释成后台仍在执行。详细清单中的同名接口遵循本节合同。

Python binding 可用 `Tensor` tuple 避免逐对象开销：CREATE 输入
`INT64[N,2]+INT32[N]`，返回 `INT64[N]+INT32[N]`；PUT_DONE/BIND/REFRESH 的精确列布局
沿用7.3/7.4。字符串 endpoint、Channel、jetty、EID只在 `Open/Connect` 出现。

### 7.0.1 热路径分配合同

`vector` 本身不代表每轮分配。固定下来：SELECT/DU/PLAN_READY/FETCH/Gather/回包/Commit/
APPLIED 的成功数据路径只访问预分配容量及有效计数，不执行容器扩容、临时 owning 容器构造
或整份 plan 复制。本文返回 `std::vector` 的 CREATE/PUT_DONE/BIND/REFRESH 是图外控制接口，
可保留现有返回形式；它们的分配和同步耗时仍计入 prefill/满页 step，不能因图外执行而忽略。

| 数据 | 预分配时机与容量 | 运行期行为 |
| --- | --- | --- |
| Store region/backing 与空闲块表 | Store 启动，按准入容量 | PUT 从已有块池领块，不逐页 malloc；不要求把全部 KV 放入本地框架 Tensor |
| 每请求 `RequestDirectory.pages/ready` | CREATE，`L × ceil(C/128)` 项 | PUT 按下标更新；每层连续前缀游标增量推进，不每次扫描整个目录 |
| DU `bindings/pageBases` | Connect 预留 row 槽；首次 BIND 为该 row 分配 `L × ceil(C/128)` 地址项 | REFRESH 在静止点补已确认增量，地址数组不移动；不逐层/逐 token 访问全局请求目录 |
| DU owners/marks/misses/free/tokenSlots/merge scratch | Connect 或 cold BIND，按 S/C/TopK 上限 | 沿用生产 `sorted_du::State` 的预分配方式；只改内容和计数 |
| 每个在途 worker job 的 `MissPlan` | Connect，按并发 job 数 | 固定 origins/routes/counts；FETCH 不引用下一 job 会覆盖的 scratch |
| immutable plan 的 records/routes/rows/offsets | Connect，按可同时存活的 plan 槽数 | SELECT 直接写入槽或仅打包一次有效区；FETCH 持有只读视图，不复制、不逐 miss 查 plan |
| command/reply/staging、WQE 与完成队列资源 | Connect，按握手容量/credit | 按真实完成归还；不得通过 resize 改变注册源/目的地址 |
| generation/ticket/status/prepared slots/模型临时 workspace | backend/图 bucket 初始化 | caller-owned，按有效长度复用；热调用不隐式创建 contiguous/clone 副本 |
| dump jobs、PUT 编解码与 CPU 字节暂存 | runtime/PUT 连接初始化，按最大批量页数 | 顺序填充；超大 prefill 分批，源暂存槽等 ACK/DMA 后才复用 |
| endpoint/CPU affinity/layer mapping 的 vector | 初始化 | 后续只读，不按请求重建 |

容量使用合法工作负载上限，而非性能测试的 `miss=400`：四路 Top2048 的单请求 union 上限
`Umax=min(C,4×2048)`，route 引用上限 `Rmax=4×2048`，每网络组最多16请求。plan 槽至少可放
`bmax×Umax` 条12B records、`bmax×Rmax` 条4B routes，以及请求/query offsets和绑定快照。
HBM slot 还必须足够容纳本轮受保护 union；slot 不足属于容量错误，不能静默裁剪或扩容掩盖。
reply 的 payload 容量为 `bmax×Umax×656B`，与 plan metadata 分开预算；shared 层共用 plan，
不为每层复制一份 records/routes。实际能力小于上述理论上限时，必须明确限制并在准入/接单时
拒绝超限，不能承诺任意 cold-start。

`PlanKey` 只表示身份。session 由连接确定；预分配紧凑索引表将 selection group/network group
定位到计划槽，并核对 generation。需要多笔在途计划时使用有界槽表；不能用全局
`unordered_map<PlanKey,...>` 或为每个 token 查找。一次 FETCH 定位并固定一个 plan 引用后，
worker 直接使用 records/routes/pageBases。plan 内容不可变，消费者计数/错误/APPLIED 放在
独立控制头；尾部复用只清有效计数和状态，不把整个最大容量清零。

plan 槽容量必须按实际调度中尚未 APPLIED 的存活计划数确定，包含跨 selection group 和迟到
确认；不能直接等同于2个worker context或8个reply槽，也不能随历史generation无限增长。
背压必须保留推进旧计划 FETCH/APPLIED/credit 的能力；不会靠接入一个必须等待新SELECT才能
释放的槽形成循环依赖。详细的对象预算和查找规则见 `mempool-detail.md` §5.4。

页表快照也不在每次 PUT_DONE 复制 `L×P` 全表：复用已确认不可变页项、记录版本对应前缀；
REFRESH 传输已确认增量。版本记录可在图外管理，首版至少按请求最大页数预算容量。
控制 RPC 的小返回数组允许分配；编解码、数据暂存和 worker 输入容量复用。
后续若控制面分配实际影响满页 step，再做内部优化，不为预分配新增公开 Torch Schema。

### 7.1 初始化存储与创建请求

```python
store = open_remote_store(
    endpoint,
    layout,              # 一份共享656B latent KV的存储布局
)

request_handle = store.create_request(
    producer_namespace,
    request_id,
    token_capacity,
)
```

layout包含packed format、page tokens、token bytes和payload layer数。
`layer_to_selection_group: CPU INT32[L]` 移至 DU session 初始化；普通存储服务不依赖
selection 算法，也不以 group 作为 KV 物理存储维度。
协议使用 uint64 handle；首版分配在非负 INT64 范围，便于 Torch CPU Tensor 承载。
模型名称只用于诊断，能力和布局才是兼容契约。

CREATE_REQUEST 的身份键为 `(producer_namespace, request_id)`。重复创建时，layout 与
token_capacity 一致则返回同一 handle，不一致则报错；这不意味着 PUT/PUT_DONE 已实现自动重试。
首版不允许两个writer同时写同一request/layer/page。

### 7.1.1 TP2 replica协调与DP4扩展

- namespace区分运行实例和DP replica，不包含TP rank；不同TP rank共享同一个请求身份。
- TP leader创建一次request handle，并在本TP组广播。
- 当前656B latent KV在普通TP下是完整replica，不是payload shard。首版固定一个producer rank
  上传完整页，Store只保存一份`request/layer/page`数据；其他rank不得重复上传同一页。
- producer完成本轮相关层上传并收到PUT_DONE后广播结果；各rank的DU session分别BIND/REFRESH，
  确认全部完成后才能执行target。
- 每个TP rank的TopK、destination slot、mirror和completion仍按DU endpoint隔离；共享payload
  不等于共享residency。Pool可向各rank分别URMA WRITE同一份payload。
- 所有控制协调位于图外；发生错误时全组结束测试，不允许仅一个 rank 提前退出而让其他 rank 无界等待。

DP replicas之间独立协调，不能把八个worker当成八个独立请求生产者。单replica首验也遵守
同一TP合同；减少DP数量不等于省略producer选举、各DU endpoint绑定与错误协调。

### 7.2 上传多请求 packed 页

```python
store.put_packed_pages(
    layer_id,
    request_handles,    # CPU INT64[N]
    logical_block_ids,  # CPU INT32[N]
    packed_pages,       # CPU UINT8[N,128,656]，contiguous
) -> None
```

一次可包含多个请求，复用框架紧凑 dump jobs，不逐请求增加调用。
首版同步 TCP 上传；成功返回表示对应数据与单页记录已写完，源可供本次传输后复用。
单层PUT ACK不自动推进请求done前缀，也不修改DU/HBM residency；连续前缀由PUT_DONE确认。

框架提供薄封装：

```python
store.dump_packed_pages(
    layer_id,
    packed_hbm,         # NPU FP8 storage[P,128,1,656]
    source_block_ids,   # CPU INT32[N]
    request_handles,    # CPU INT64[N]
    logical_block_ids,  # CPU INT32[N]
) -> None
```

封装负责等待真实 producer stream 完成、提取指定页、暂存并调用 PUT。
packed 数据只作字节搬运，不能做 FP8→UINT8 数值 cast。
HBM物理块号只在客户端用于找源；服务端自行分配共享 DRAM 位置。
后续可替换底层为 pool 发起 URMA READ，不要求改变PUT_DONE和请求绑定语义。

### 7.2.1 可复用 PUT 层

请求级 packed API 下保留通用块写入接口，不复制另一套传输与 ACK 实现：

```python
put_blocks(
    region_id,
    dst_block_ids,  # CPU INT32[N]
    block_bytes,    # CPU UINT8[N,block_size_bytes]，contiguous
) -> None
```

region 由 Store内部管理，块大小来自 region 描述符；**服务端**KV包装解析请求与逻辑页后调用它。
它是内部写入原语，不是要求框架取得目的地址后再发起的第三个公开RPC；成功结果由外层PUT
handler回复。同步路径只传输一次KV数据，不能实现成三次客户端→服务端上传。
该层不依赖 TopK、MTP、DU 或固定 656B，便于后续其他用途复用。
首版不要求对框架开放动态 allocator；KV经PUT_DONE确认后保持只读，普通 region
仅允许在无读者时串行覆盖。

### 7.3 PUT_DONE：PUT的可读完成点

首版不定义独立发布RPC。框架提交各层PUT后，等待Store返回：

```python
done = store.wait_put_done(
    request_handles,    # CPU INT64[N]
    done_full_blocks,   # CPU INT32[N]，本次要求的目标连续前缀K
)
```

返回`PutDoneBatch`，各列均为连续CPU Tensor，顺序与输入一致：

```text
request_handles:                INT64[N]
remote_page_table_versions:     INT64[N]
done_full_blocks:               INT32[N]
```

这里N是本次控制操作的请求数，不是固定session容量R。`full_blocks`始终以page为
单位，只有生成设备metadata时才换算为token数。PUT_DONE只在以下条件全部成立后成功：

1. 该请求的目标`[0,K)`无缺页。
2. 所有required payload layers的对应页数据及页记录均已写完。
3. Store先完成数据/页表写入，再以release语义推进done水位和版本；DU在
   BIND/REFRESH中以acquire语义观察该结果。
4. 服务端只返回成功的整批结果；部分失败不推进框架的done/bound水位。

PUT_DONE同时是PUT的**数据完成点**和**可见性提交点**，但不是另一次KV搬运。它保留了
原独立发布阶段所需的三个最小不变量：同一selection plan/FETCH使用同一页表版本；
DU热路径不逐token检查READY；旧版本在读者/plan/DMA排空前不回收。

`wait_put_done()`是等待/查询，不是另一个改变可见性的提交RPC。Store在每个PUT数据
与单页记录完成后，自动计算：

```text
K_done(request) = min over required payload layers(该层从page 0开始的连续READY页数)
```

若`K_done`向前推进，Store会先完成页表项，再原子更新版本/水位并产生PUT_DONE。
多个页或多个前缀推进可合并成一次PUT_DONE；`wait_put_done(handles, target_K)`只等到
`K_done >= target_K`并返回覆盖该前缀的版本。

对当前单NPU、单进程、单writer PoC，允许同步PUT在最后一层写完后直接返回
`PutDoneBatch`；异步URMA READ路径则由`wait_put_done()`等真实DMA/CQE及Store页状态。
两者都不得用sleep或固定延时推断完成。

当新满页在step `i`结束后上传，首版要求的存储顺序只是：

```text
Produce(page, i) -> PUT(page, i) -> PUT_DONE(K, i)
PUT_DONE(K, i) -> BIND/REFRESH(K) -> SELECT/GET(step i+1)
```

在一个selection group内，只要本轮`H`所覆盖的历史页已在进入SELECT前PUT_DONE，
full/shared各层GET便不需要额外存储发布操作。本轮新生成的MTP token经accepted后才能进入PUT，
它们只能成为下一step的可读历史，不回填本轮selection plan。

存储完成与DU消费是两条独立的偏序，不得用PUT_DONE代替APPLIED：

```text
存储：Produce -> PUT -> PUT_DONE -> BIND/REFRESH -> SELECT/GET
DU：  SELECT -> PLAN_READY -> FETCH/DATA_READY -> CopySFA/Consume -> APPLIED -> next SELECT
```

同步TCP PUT中，PUT_DONE的前置是服务端`memcpy`和页记录写入完成；异步URMA READ中，
前置是Pool已观察到覆盖本批传输的真实CQE，并完成本地可见性处理。两条路径均是
“先数据，后PUT_DONE”，不依赖Host休眠时间。

### 7.4 D 绑定与增量刷新

```python
bound = du_session.bind_requests(
    request_rows,       # CPU INT32[N]，D已有稳定row
    request_handles,    # CPU INT64[N]
    remote_page_table_versions,  # CPU INT64[N]
)

bound = du_session.refresh_requests(
    request_rows,       # CPU INT32[N]
    remote_page_table_versions,  # CPU INT64[N]
)
```

两者返回 `BoundBatch`，顺序与输入一致：

```text
request_rows:          INT32[N]
request_handles:       INT64[N]
remote_page_table_versions:     INT64[N]
done_full_blocks:      INT32[N]
```

返回值表示该 DU 实际安装的版本与前缀，不是服务端“最新可用版本”的提示。
框架核对handle、版本和前缀；TP组全部确认后才更新共同`D_bound`，各rank再按主表策略生成`H`。

- bind：建立请求存储映射，初始化本 D 的 cold DU。
- refresh：decode 新满块PUT_DONE后加载页表增量，不能重置已有 DU residency。
- session初始化时绑定`store_identity/PUT控制地址`，供解析remote_page_table；不逐次重复传递。
- 首版限定有限请求集合，不复用row、不跨D迁移；支持集合内请求结束、active batch缩小/重排。
  请求结束先停发、排空并逻辑解绑，row与存储可保留到作业退出统一回收，详见11.3.8。
- warm attach 如有需要，必须显式声明 D 已实际安装的 token→slot，不能使用 P 的 slot 快照。

远端字节来自选定producer写入的共享页；绑定关系与最终由哪个D/TP rank消费无关。

### 7.5 远端页表快照与 REFRESH 同步边界

首版固定由 **DU 控制线程向存储服务查询指定版本的远端页表快照**，框架只转交 handle/version，
不携带或维护 region/offset 页表。返回不可变快照，或带明确起始/目标版本的追加页增量。
存储服务是目录唯一权威；已PUT_DONE页地址不变，首版不回收旧版本仍引用的数据。

`store_identity` 包含存储实例标识，不能仅用 endpoint 字符串。相同端口重启出新存储实例时，
必须拒绝旧 handle/version，不能误绑定到新数据。

BIND/REFRESH 只在 session 静止点执行：当前 target forward/selection groups 已结束，
无在途 DU/gather、URMA 回包源使用和未完成的 NPU 消费。
DU 安装本地页表、版本和前缀，并向 worker 建立内存可见性后才返回 ACK。
不同 socket、共享 mmap 或数据页只读均不自动提供这个同步边界。
不在一个 shared group 消费到一半时刷新 binding；失败不继续下一次 replay。

### 7.6 请求关闭与作业关闭的控制合同

首版仍需请求停发/解绑及session关闭的完成语义；拟定的DrainRows/Close/CloseRequests
参数见7.9.4–7.9.5，wire编码待冻结：

- 框架先停止该请求的新SELECT/FETCH/PUT，等待本地消费者与远端在途任务排空。
- DU确认无活跃计划、gather和回包源DMA后，将binding标为不可再接单；不立即复用row。
- 请求页可延迟到本作业所有session关闭后统一回收，不实现在线prefix缓存淘汰。
- 最后一个请求没有新TopK可捎带确认，因此须有图外最终消费确认/drain路径，不能只依赖
  “下一次LISSend携带上一轮成功generation”。确认必须依据设备实际成功结果。
- 关闭失败不释放可能仍被DMA访问的内存；异常退出见11.3.10。关闭控制不允许踢掉其他session。

上述是必需行为，不表示当前fixture close已实现请求级解绑或shared-plan关闭。

### 7.7 CopySFA 等待、安装并计算

下列是**拟改造后的schema**，不是当前schema可原样调用：2304列、非H32输入及status末列
语义都需要升级；现有fixture为2308列、H32，status末列记录layer。参数顺序可以沿用，
但不能把语义变更当成仅更新Python注释。

```cpp
copy_sfa_mtp_c8_out(
    Tensor query,                   // NPU BF16 [4B,H_attn,576]
    Tensor(a!) packed_kv,           // NPU byte storage [P,128,1,656]
    Tensor prepared_slots,          // NPU INT32[4B,1,2304]
    Tensor block_table,             // NPU INT32[B,hbm_pages]
    Tensor actual_q,                // NPU INT32[B]
    Tensor request_rows,            // NPU INT32[B]
    Tensor generation,              // NPU INT64[G]
    Tensor(b!) ordering_ticket,     // NPU INT64[G,2]
    Tensor(c!) mirror,              // NPU INT32[R,C]
    float scale,
    Tensor(d!) attention_out,       // NPU BF16 [4B,H_attn,512]
    Tensor(e!) softmax_max,         // NPU FP32[1]，沿用当前占位ABI，不承诺输出逐query统计
    Tensor(f!) softmax_sum,         // NPU FP32[1]，同上
    Tensor(g!) status               // NPU INT64[B,4]
) -> ()
```

`status[row]`四列固定为
`{generation, error_code, installed_misses, consumed_payload_bytes}`；错误行不能推进消费确认。

CopySFA通过隐藏runtime解析reply/completion；`packed_kv/mirror/status`为caller-owned。
组内非末层只完成本层安装和计算，末层在所有错误均为0时提交mirror并向隐藏完成ring发布
plan generation；常驻AICPU异步发送APPLIED。独立AIV APPLIED只保留为迁移期功能回退。

### 7.8 能力接口与已有实现复用表

| 目标能力 | 对框架的入口 | 复用内容 | 尚缺实现 |
| --- | --- | --- | --- |
| 本地DRAM PUT | 现有dump wrapper | dump plan、block reserve、swapped arena、C8 dump算子 | 无 |
| 远端同步PUT | 图外`put_packed_pages` | 同一dump jobs与水位 | Store页目录、数据上传、ACK |
| PUT_DONE/BIND/REFRESH | 图外C++/pybind | stable row、durable/bound水位 | request remote_page_table与多session控制 |
| shared Get | `pool_fetch_shared` | 当前records/routes/payload | immutable plan缓存、layer消费计数 |
| Consume+SFA | `copy_sfa_mtp_c8_out` | 当前隐藏reply、安装、mirror、SFA | TP1/TP2 heads与shared最终提交联调 |
| 异步APPLIED | CopySFA完成ring＋常驻AICPU | 现有generation/APPLIED wire语义 | ring credit、cache维护、错误锁存、退出drain |
| close/drain | 图外session方法 | 当前连接close骨架 | 请求级停发、最终确认、资源安全复用 |

### 7.9 实施索引：实现在哪、谁调用、参数传什么

本节是对第6/7/12节草案的**落点与缺参修订**，不是新增一套并行API，也不表示代码已经存在。
`Open/Create/PutPackedPages/WaitPutDone/Bind/Refresh` 是C++方法名；下划线名称是同一能力的
Python facade。私有框架方法、RPC和Torch算子必须分开，不能都注册进 `torch.ops`。
所有“拟新增文件”只是计划中的落点，本次文档修改不会创建这些源文件。

#### 7.9.1 抽象层级与文件归属

路径前缀：`F/` 指框架仓库 `../vLLM-ascend-DSA-remote-offload/`，`O/` 指当前算子/Pool仓库。

| 层级/简称 | 实现文件 | 状态与职责 |
| --- | --- | --- |
| F-编排 | `F/vllm_ascend/dsa_offload/runtime.py`、`config.py` | **改现有**：placement校验、共用dump plan、TP协调、三个水位、生命周期；保留local_all |
| F-Store | `F/vllm_ascend/dsa_offload/remote_store.py` | **拟新增**：RemoteKvStore facade、row→handle确认副本、同步dump封装；不维护远端物理目录 |
| F-算子 | `F/vllm_ascend/dsa_offload/remote_backend.py` | **拟新增**：每层上下文、固定Tensor、图内LISSend/FETCH/CopySFA调用；持有私有generation/ticket |
| O-客户端 | `O/torch_extension/csrc/remote_pool_client.h/.cpp`、`remote_pool_binding.cpp` | **拟新增**：图外RPC、固定宽度校验/编码、批量CPU Tensor pybind；框架不直接操作socket |
| O-协议 | `O/aiv_urma/remote_store_protocol.h` | **拟新增**：Store控制协议、RemotePageRef/快照头编码、能力、列布局；Get已有 `remote_du_protocol.h` 单独升级，不能混用版本 |
| O-Store | `O/host_offload/remote_kv_store.h/.cpp` | **拟新增**：共享backing、allocator、待完成页目录、PUT_DONE远端页表快照、内部PutBlocks；FixtureStore从现有Session构造路径抽出 |
| O-控制 | `O/host_offload/remote_store_control.h/.cpp` | **拟新增**：OPEN/CREATE/PUT/CLOSE handler、PUT_DONE完成事件及指定版本页表查询；调用O-Store，不实现DU算法 |
| O-服务编排 | `O/host_offload/urma_pool_server.h/.cpp`、`O/test/urma_mock_pool/urma_pool_server.cpp`；现有`urma_mock_pool.cpp`、`build.sh` | **拟新增C++ wrapper并改构建**：一份共享Store＋Store/PUT/多个DU service；旧`urma_mock_pool`保留单endpoint兼容入口；禁止新连接替换其他endpoint |
| O-DU | `O/host_offload/remote_du_session.h`、`remote_du_pump.h` | **改现有**：binding、RemotePageRef解析为本进程pageBases、共享计划、layer/plan确认；Classify算法与WQE提交分别保留原职责 |

现有 `host_offload/metadata_store.*` 是另一条参考元数据事务实现；不能仅因名字相似就宣称
它已提供这里的Store remote_page_table/多进程目录。接入应使用明确的新Store类型，不重定义旧类语义。

注册与构建也属于实施范围：`torch_extension/csrc/ops_def_registration.cpp` 的
`PYBIND11_MODULE` 调用新增控制binding的注册函数；这些控制接口不写入Torch算子schema。
现有 `torch_extension/setup.py` 自动收集 `csrc/*.cpp`，但新增的 `host_offload/*.cpp`
需要显式加入编译源或链接公共库；Pool可执行文件也须链接同一份实现。新设备算子则同时
补齐wrapper中的schema/实现注册及对应OPP构建，不能只新增一个C++文件就视为接口可用。

同步PUT只有一次数据上传，调用关系为：

```text
F runtime.SubmitDump
  → F remote_store.dump_packed_pages    # HBM→CPU字节，等源生产完成
  → O客户端.PutPackedPages             # 只发送逻辑请求/页身份＋数据
  → O控制.PUT handler
  → O-Store分配物理页、内部PutBlocks    # CPU写共享backing
  → 外层PUT ACK → F等PUT_DONE → REFRESH
```

#### 7.9.2 公共参数约定

- `N`：一次控制批量的条目数；`B`：当前推理batch；`R`：session最大请求行；
  `L`：payload层数；`SG`：selection group数；`G=ceil(B/16)`：本次网络命令组数。
  **SG、G和Pool concurrency是三个不同维度。**
- 下文 `CPU I32[N]` / `CPU I64[N]` 是连续 `torch.int32/int64`；`CPU U8` 是
  `torch.uint8`。框架现有 `np.intp` row必须图外转换一次，不能按I32指针解释64位数据。
- 所有并列数组按同一条目索引对齐，返回顺序与输入相同；重复row/重复页的行为首版拒绝，
  空批量PUT/PUT_DONE可在客户端直接返回空结果，不下发device任务。
- 全部控制调用在图外，同步成功返回/失败抛异常；不通过返回None表示“还在执行”。
  异步仅指明确标出的设备提交接口；`submit_status`不是最终成功结果。
- `endpoint`：图外 `host:port` 字符串，客户端解析成地址和端口；`device`：`npu:<逻辑号>`；
  `device_eid`：该设备建链EID字符串。session固定NPU、Store实例与消费shard，不随step变化。
- `layer_id/payload_layer` 是KV层号 `[0,L)`；`shard` 是该连接允许读写的存储shard。
  同步PUT通过store对象固定producer shard，调用时不重复传。
- 初版 `StoreLayout.required_shards` 定义为数量，ID连续为 `[0,required_shards)`；全体
  shard使用同一page/token布局。不支持任意稀疏shard ID集合或隐式重分片。
  `selection_groups` 已从StoreLayout移除，仅属于DuSessionConfig/层映射。
- `CreateRequestSpec.flags` 首版必须为0；所有reserved字段编码为0；C8下页为128 token、
  每token656B、每页83,968B。控制结构声明不代表已经冻结字节offset，wire编码另行验收。

#### 7.9.3 框架内部接口：不跨网络、不进入Torch Schema

以下方法由F-编排调用，在F-Store实现；本地分支适配原 `dram_store.py`，不改变其公开行为。

| 方法与全部参数 | 参数语义 | 返回/副作用 |
| --- | --- | --- |
| `AddPackedLayer(layer_id, packed_hbm)` | Python int层号；NPU连续byte storage `[P,128,1,656]`，由原框架分配 | `PackedArenaView`；记录层与真实HBM view，远端logical_tensor仅Meta，不执行传输 |
| `ReservePages(request_rows, logical_pages)` | CPU I32[N]稳定row、CPU I32[N]请求内页号 | `None`；本地调用原reserve；远端只检查handle/规划，**不在本地分配假DRAM块**，实际远端分配在PUT handler |
| `SubmitDump(layer_id, request_rows, logical_pages, source_blocks)` | int层号＋三列CPU I32[N]；source_blocks索引本层已登记HBM `[P,...]` | 首版同步`None`，复用dump_packed_pages；此方法返回后只确认该层页写完，不代表目标前缀PUT_DONE或bound |
| `dump_packed_pages(layer_id, packed_hbm, source_block_ids, request_handles, logical_block_ids)` | int层号；NPU `[P,128,1,656]`；CPU I32[N]源块；CPU I64[N]存储handle；CPU I32[N]逻辑页 | 同步`None`；从指定producer stream完成后的源页提取CPU U8[N,128,656]，调用一次PutPackedPages |

`dump_packed_pages` 是框架方便函数，不另注册一个RPC。调用者必须处于产生KV的实际流，
或由已保存的producer事件建立完成依赖；不能默认“当前流就是所有源页的producer”。
实现若把提取放到另一条流，等待由F-Store负责，不由Pool猜测HBM何时写完。

#### 7.9.4 Store公开控制接口与内部块写入

调用者为F-Store；Python facade委托O-客户端，服务端为O-控制→O-Store。下列均为**拟新增**。

| Python接口与全部参数 | 参数/返回 | 实现与完成边界 |
| --- | --- | --- |
| `open_remote_store(endpoint, layout)` | endpoint字符串；6.2的StoreLayout值对象；返回Store客户端对象，含`store_id/capabilities` | O-客户端.Open→OPEN handler；不分配请求，不建NPU数据流；与DU Connect分开。producer rank由框架TP组选择，不写入Store布局 |
| `create_requests(request_keys, token_capacities)` | CPU I64[N,2]，列为namespace/request整数ID；CPU I32[N]容量；返回`(handles: I64[N], capacities: I32[N])` | 对应C++ Create；服务端分配/复用身份。已有单条`create_request(namespace,id,capacity)`仅包装N=1，不是第二种RPC |
| `put_packed_pages(layer_id, request_handles, logical_block_ids, packed_pages)` | int层；CPU I64[N]；CPU I32[N]；CPU U8[N,128,656]；返回None | C++ PutPackedPages；服务端解析目的页、写共享DRAM及READY记录后ACK；源数据不要求URMA注册 |
| `wait_put_done(request_handles, done_full_blocks)` | CPU I64[N]＋CPU I32[N]目标前缀；返回7.3三列PutDoneBatch | C++ WaitPutDone；等数据完成并取得Store自动产生的连续前缀/可读版本。PUT_DONE不绑定D、不安装HBM |
| `close_requests(request_handles)` | CPU I64[N]；返回None | C++ CloseRequests；禁止新PUT，确认所有binding/PUT/计划已排空后关闭；页面按作业回收规则处理 |

`create_request` 接受框架原始字符串ID时，必须先由F-Store使用作业内稳定映射转换成
RequestKey，TP leader广播同一结果；不能用Python hash或每rank独立计数生成不同身份。

`put_blocks(region_id, dst_block_ids, block_bytes)` **只属于O-Store内部**：

- `region_id: StoreRegionId/uint32`：Store管理的目标backing region ID，不是客户端HBM源注册region；
- `dst_block_ids: span<uint32>[N]`：该region中的已分配物理块，0不可写；
- `block_bytes: span<uint8>[N×block_size_bytes]`：按条目紧凑排列，块长由region决定；
- 返回成功/异常给PUT handler；不新增对框架的ACK，不返回物理ID给框架；
- 若同次PUT分配落在多个region，由Store内部按region拆分写入，仍只有一个外层批量ACK。

原Python样式的 `CPU INT32[N]` 仅表示列式数据外观，不意味着要暴露一个同名pybind。
异步PutPageDesc里的 `source_region/source_offset` 与这里的目的region/物理块是两套语义，
不能把源注册ID拿来索引Store allocator。

#### 7.9.5 DU连接、绑定、确认与关闭

F-Store/F-算子调用O-客户端 `RemoteDuSession`；控制handler接入现有O-DU进程，但不能走
“接入新raw客户端就替换active session”的路径。图外控制连接与NPU数据连接分别管理。

| 方法与全部参数 | 参数/返回 | 所需改造 |
| --- | --- | --- |
| `Bind(request_rows, request_handles, remote_page_table_versions)` | CPU I32[N]、CPU I64[N]、CPU I64[N]；返回7.4四列BoundBatch | O-DU取得指定remote_page_table、初始化cold状态；不得解释handle为row |
| `Refresh(request_rows, remote_page_table_versions)` | CPU I32[N]＋CPU I64[N]；返回相同BoundBatch，包含已绑定handles | 静止点精确安装目标版本；成功版本须等于请求版本，不隐式追随最新版本 |
| `DrainRows(request_rows)` | CPU I32[N]稳定row；同步返回None | 框架先停发并完成本地消费者；O-客户端读取真实最终状态/确认，O-DU等全部层级DMA和共享计划结束，再解绑；不是单纯TCP断开 |
| `Close()` | 无参数；同步返回None | 对本session全部行执行相同排空约束，图不再可replay后关闭连接；不关闭Store或其他session |

DuSessionConfig所有字段：`max_rows=R`、`max_slots=S`、`max_groups=SG`、
`source_capacity=C`、`max_inflight_transfers`，均为uint32；映射长度L来自StoreLayout，
每项为 `[0,SG)`。同一group的slot编号契约必须一致；每层仍有各自HBM物理表。
`max_inflight_transfers` 不能超过握手能力，不能用它冒充SG或Pool worker数。
绑定结果的 `done_full_blocks` 列在BoundBatch中表示**该已安装版本的前缀**，
不是查询时Store最新值；C++ `bound_full_pages` 与该列是一项数据的两种命名，不新增水位。

最终消费确认保留APPLIED的**语义**，但目标实现不再把独立AIV APPLIED节点放在关键路径上。
selection group最后一个CopySFA成功完成数学、payload读取和KV安装后，在kernel epilogue向
caller-owned完成ring写入`{session,row,selection_group,plan_generation,error}`；图外已经常驻的
AICPU worker轮询该ring并异步向Pool发布APPLIED。F-算子只负责建立最后消费者到ring写入的
真实设备依赖，O-客户端`DrainRows`只排空和核对，不伪造device成功。

该优化不能变成“看到`status==0`就提前确认”：Pool completion只表示回包可读，CopySFA status
也只有在kernel退出前才代表本层成功。共享模式必须锁存各层错误，并且只有组内最后一个成功
消费者可以发布；请求结束时若没有下一轮LISSend，仍由`DrainRows`等待AICPU/Pool确认链排空。
AICPU轮询按`experience/aicpu.md`执行cache maintenance与acquire load，ring项用generation防止
ABA；AIV是记录写入者，AICPU是记录读取者和确认写入者，Pool是最终消费者。ring槽在AICPU已
提交确认且Pool允许复用前不能覆盖。若AICPU异步通路尚未实现，独立AIV APPLIED仅作为功能基线。

#### 7.9.6 图内算子：明确“改哪里”和隐式参数来源

全部普通Tensor的shape见7.7；它们都返回 `()`。NPU输出由F-算子预分配，C++ wrapper
只解析运行时并调用ACLNN，不能在kernel内部/Host tiling读取动态Tensor值决定任务量。

| 算子 | 调用方/实现落点 | 当前到目标的必要改造 |
| --- | --- | --- |
| `pool_plan_wait_local` | F-算子的full层；拟新增轻量消费者或并入本地KSC wrapper | 只等PLAN_READY并读取records/routes，不等待shared payload；将Pool计划适配成现有本地KSC的source token/destination slot/count输入 |
| `copy_sfa_mtp_c8_out` | F-算子的shared层；现有wrapper＋`csrc/src/copy_sfa_mtp_c8/` | 2304布局、真实tail、H_attn能力和status列语义；消费固定records/routes；最后shared层成功时写异步APPLIED ring |

关键参数不能靠猜：

- `request_meta`六列按7.7/9节为H、A、V0–V3。H由`D_bound`和tail合同产生；A来自真实已生成KV；
  Vq来自本次query因果可见位置；actual_q只表示TND行边界。各列不是Host tiling常量。
- `plan_generation`：full层SELECT_PLAN取该次full transfer generation作为计划号；后续
  FETCH显式引用此号，但另分配唯一transfer generation。remote_page_table version仍由session绑定。
- `generation`：PUT为INT64[1]；Get/FETCH/CopySFA为INT64[G]。由各连接后端分配，不由模型
  自行传任意层号或重复常量。`ordering_ticket`同组两列为generation/error，是真实图依赖载体。
- payload层通过初始化登记的普通layer Tensor view选择：PUT/FETCH/CopySFA用packed_hbm/packed_kv，
  LISSend用该full selection group独占mirror映射到其源payload层。多个full group不得共用
  同一mirror storage来作身份；每层view在连接初始化后地址固定，关闭前不重分配。
- 这份“view→静态层上下文”表由F-算子初始化、O-客户端持有，不发送整张表给Pool，也不交给
  GraphEx复制；实际注册动作及缺参合同见下一小节。动态query指针不作为层身份。
- `scale`为Python float/ACLNN标量的attention缩放因子，不是KV反量化scale；后者在656B内。
  `softmax_max/sum`暂保留当前FP32[1]占位，不可供框架当成有效逐query统计使用。
- CopySFA目标 `status[B,4]` 四列为generation/error/installed_misses/consumed_payload_bytes；
  FETCH的submit status采用generation/error/submitted_requests/0，不能按CopySFA状态解释。
  PUT状态见7.7。调用者按算子类型解释，升级时须同步OPP与解析器。

#### 7.9.7 不能隐藏掉的初始化缺口与异步PUT参数

下列是让7.7目标ABI可实施所需的**后端私有初始化/等待方法**，不是新模型算子。
实现归O-客户端和F-算子；涉及注册的部分复用现有transport，而不是框架直接调用HCCP。

| 后端方法（拟定） | 全部参数/返回 | 用途与限制 |
| --- | --- | --- |
| `register_layer(layer_id, packed_hbm, mirror)` | int `[0,L)`；NPU连续byte `[P,128,1,656]`；NPU I32[R,C]，同SG层可共享；返回None | 根据Connect时SG映射记录layer view；仅启用异步PUT时，在PUT连接注册源HBM为PoolRead并持有资源，普通DU层映射不要求这项注册；镜像只是普通HBM，不注册给Pool作写入目标；重复登记不允许冲突 |
| `bind_producer_rows(request_rows, request_handles)` | CPU I32[N]＋CPU I64[N]；返回None | CREATE后、首次异步PUT前登记row→handle到隐藏producer表；不需要已PUT_DONE的remote_page_table，不初始化DU residency；首版同步PUT可不使用此方法 |
| `wait_put_done(generations, request_handles, done_full_blocks)` | CPU I64[K]加CPU I64[N]/I32[N]目标前缀；返回PutDoneBatch | C++等待真实DMA/CQE和Store自动产生的PUT_DONE；全部成功后允许源buffer复用和REFRESH |

`register_layer`和`bind_producer_rows`由backend调用，而非业务模型调用。前者不可在capture
过程中第一次分配/注册，后者不可在还有旧代次命令使用该row时替换。PUT completion、源region
和Get reply分别保持所有权；源注册生命周期覆盖所有在途URMA READ。

异步PUT必须先做producer binding，不能要求第一次PUT前先成功BIND一个尚未存在的PUT_DONE
remote_page_table，否则CREATE→PUT→PUT_DONE→BIND会形成循环依赖。两种binding明确分开：

```text
producer binding：row→handle，允许上传，CREATE之后即可；不证明任何远端页可读
DU binding：      row→handle/version/pageBases，允许Get，PUT_DONE之后才能建立
```

异步PUT与DU分属不同服务端口时，各自使用自己的transport connection/RegionId命名空间；
`bind_producer_rows`、`wait_put_done`属于PUT连接，Bind/Refresh/DrainRows属于DU连接，不能跨连接
混用generation或注册句柄。F-Store统一持有两个客户端，对模型隐藏这个区别。

#### 7.9.8 实施顺序与部署边界

1. **先只做同步存储控制面**：O-Store/O-控制/O-客户端及F-Store，接入现有dump plan；
   不改图内PUT，不要求将上述三个PUT封装都变成RPC。
2. **再改Get的真实binding**：O-DU替换fixture页来源，先保留`remote_all`功能对照，
   同步升级LISSend/CopySFA wrapper、OPP及wire；旧fixture入口继续独立工作。
3. **实现GLM5.2固定性能路径**：LISSend→Pool唯一计划、PLAN_READY、本地full KSC、shared
   FETCH/CopySFA、可拆分Q投影窗口和最终drain；不再实现第二套PLAN_ONLY/LIDU状态。
4. **把APPLIED移出关键路径**：最后CopySFA写完成ring，常驻AICPU异步发布；独立AIV节点保留
   到新完成链通过多step、错误注入和退出drain验收后再下线。
5. **最后接异步PUT**：source registration、producer binding、AIV描述提交、Pool READ及wait_put_done；
   同步接口保留作正确性基线。PD connector按第13节另行验收。

只改F-Store Python不需要重编算子；新增pybind/注册runtime要重编extension；新增/修改
Torch/ACLNN ABI 变化时须同时部署 extension 与相应 OPP。协议变化还需匹配 Pool 并重建
连接与图。以上是设计中的部署责任，不表示这次文档编辑已经产生任何二进制改动。

## 8. 控制协议（拟议）

存储控制协议独立版本管理；第一阶段不改变现有 fixture TopK/DU v3 回包布局。

公共 header 的逻辑字段：

```text
magic / protocol_version
opcode / body_bytes
command_id
```

回复回显 command_id 并携带 status。字节序、字段宽度、对齐和偏移在实现前冻结，
不能直接依赖 C++ struct 的自然布局。

| 操作 | 主体 | 成功语义 |
| --- | --- | --- |
| OPEN_STORE | layout | 656B共享payload布局和存储实例匹配 |
| CREATE_REQUEST | namespace、request ID、容量 | 分配全局存储handle |
| PUT_PAGES | layer、请求/逻辑页描述符、数据 | 数据与单页记录已完成 |
| PUT_DONE（完成事件/回复） | handle、已完成前缀、页表版本、status | 全部required layers的该前缀已完成，新remote_page_table版本可读；客户端不发送同名提交命令 |
| BIND_REQUESTS | D row、handle、version | 返回已安装版本/前缀，本地页映射及cold DU就绪 |
| REFRESH_REQUESTS | D row、新version | 返回已安装版本/前缀，原DU状态保留 |

PUT_PAGES 主体示意：

```text
payload_layer_id
page_count = N
entries[N]:
    request_handle : uint64
    logical_page   : uint32
data[N][83968]
```

逻辑描述符12B/页，另有公共header与明确的对齐。656B latent KV不以TP rank作为页目录维度。
跨P/D的payload layout不匹配时首版拒绝，不在此接口隐式重排或格式转换。

真实DU/Get数据面使用新协议版本，目标每请求描述符以第2.4节为准，只包含
`request_row_plus_one/applied_generation/remote_page_table_version/reserved`。v3中的
`tailBegin/committedTokens/queryLengths/validTopk`全部删除；`candidate_lens`和
`actual_seq_lengths_query`本来就只属于LIS计算输入，不得新增到wire。Pool通过图外binding
取得`D_bound`并校验TopK token范围。首版固定四路Top2048，短历史不进入该远端路径。

BIND/REFRESH 由目标 DU 控制入口处理，在图外向 PUT 服务获取指定版本的 remote_page_table 快照/增量。
框架不转交整张 remote_page_table；查询不进入每层/每 token 热路径。具体编码待共同协议头冻结。
该控制入口不能复用现有“任何新连接都替换active session”的处理逻辑。
请求最终确认、逻辑解绑和session drain/close也必须有控制返回结果；其编码尚未冻结，
不能将TCP断开本身当成所有NIC/设备访问已经结束的ACK，完成合同见7.6与11.3.10。

## 9. 图内请求路由与真实长度

```text
LISSend的request_row
    → session内binding
    → request_handle对应的远端pageBases
    + 本D/本selection group的DU状态
```

图内不传字符串request ID、remote_page_table全表、PUT endpoint、Channel/jetty或注册arena。
模型/attention 调用契约不暴露 generation/ticket，也不负责分配它们。
remote backend 持有 session、generation 与 ticket；私有 Torch/ACLNN ABI 暂时保留显式
ticket 及真实 mutable 注解，以保留发送错误检查和图依赖。
外部 command/reply/completion 地址仍由 runtime 隐藏持有；从模型接口隐藏 ticket 不等于
删除底层同步机制。原生 FULL graph 继续在受控的 mla_forward 边界内捕获设备调用。

真实框架入口需要区分容量与有效长度，拟议普通NPU metadata：

```text
request_meta: INT32[B,6]
    [history_candidate_end H,
     committed_kv_tokens A,
     visible_tokens_q0, visible_tokens_q1, visible_tokens_q2, visible_tokens_q3]
```

- H：本轮历史TopK候选为`[0,H)`，同时是本地tail起点；由remote backend按
  `D_bound`与dense-tail策略生成，必须满足`H<=D_bound`。
- A：已接受且确实生成了 KV 的长度，不是所有已采样token的数量。
- Vq：本query的因果可见边界；本地tail为`[H,Vq)`。
- 本地必须持有完整 tail；PUT_DONE水位滞后不能靠缩小候选范围静默丢弃数据。

这六列只在NPU本地由LIS/CopySFA/SFA消费，不进入Pool command。Pool不需要知道`H/A/Vq`：
它从binding取得`D_bound`，并对LISSend产生的显式TopK逐项执行DU/Get。NPU侧必须在发布命令
前保证TopK来自`[0,H)`；Pool侧的存储安全检查只要求token落在`[0,D_bound)`。

该metadata与框架已有bookkeeping衔接，在replay前刷新，不在算子内读取CPU状态。

`request_meta[:,0]` 虽然形状为 `[B]`，通常 stride=6，不满足当前 LISSend 对连续候选向量的要求。
拟议框架入口原生解析 `[B,6]`；vendor QLI 如仍需要连续 `[B]`，由 backend 准备固定 scratch。
不能将非连续列按紧凑数组寻址，也不在每层隐式重复分配 contiguous 副本。
actual_q 仍单独表示 TND 累计 query 行数，与四个 visible_tokens 字段不同。

主要Tensor目标形状：

| Tensor | dtype / shape |
| --- | --- |
| LISSend query | FP8 `[4B,H_idx,128]` |
| CopySFA query | BF16 `[4B,H_attn,576]` |
| packed KV | FP8 byte storage `[P,128,1,656]` |
| cache_slots_pool / mirror backing | INT32 `[SG,R+1,W]`；算子选择一个SG平面，逻辑token域`[0,C)`，物理row stride为W |
| prepared slots | INT32 `[4B,1,2304]`，框架目标 |
| actual_q / request_rows | INT32 `[B]` |
| generation / ticket | 后端私有 INT64 `[G]` / `[G,2]`，`G=ceil(B/16)` |
| status | INT64 `[B,4]` |

当前fixture仍为2308列、固定`257+q`的tail和H32 CopySFA，不能仅改shape就接真实框架。
本节是后续框架适配需求，不是共享backing第一阶段必须改动的算子ABI。

## 10. GLM5.1/5.2：请求状态与共享计划分开

- 没有共享Indexer的模型，每层独立selection group。
- GLM5.2按实际full/shared拓扑，一个group生成一次DU计划，各payload layer取自己的KV。
- group数、layer数、H_idx/H_attn由实际配置决定，不写死模型名或某份模型配置的常数。

后续共享计划协议：

```text
SELECT_PLAN：request_row + selection_group + plan_generation
             + generation + TopK

GATHER_ONLY：request_row + selection_group + plan_generation
              + payload_layer + generation
```

请求身份回答“读谁的数据”；plan身份回答“本轮用哪些token/slot”。二者不能合并。

创建计划时固定 session、row→storage handle、remote_page_table_version、selection_group 和
plan_generation。后续 GATHER_ONLY 必须使用同一 binding/版本；组内不允许 REFRESH。

回包保留：

```text
records[M] = {token, destination_slot, victim_token}
routes[q][j] = ordinal | install_bit
shared_payload[M][656]  // 仅GATHER_ONLY回包携带
```

full层本地KSC和每个shared层各自安装本层KV；共享group最后一个成功消费者提交共享mirror并
异步完成group APPLIED。
PUT_DONE不提交该计划；NPU owners不重新引入。

### 10.1 victim 与 routes 必须是计划快照

当前独立 DU 在 gather 阶段从 `state.owners()[destination_slot]` 读取 victim。
共享计划不能在 CPU 索引已提交后，为 follower 再从更新后的 owners 重建 victim。
首次 DU 确定安装计划时，即保存以下不可变内容：

```text
InstallPlan:
    token / destination_slot / victim_token
    per-query routes
```

full层本地KSC和所有shared payload层复用完全相同的records/routes；只有shared层重新gather
本层656B payload。
最后成功消费者使用原始 victim 快照提交共享 mirror；不需要恢复 NPU owners 表。
CPU DU 只提交一次，计划至少存活到最后一个 payload 取数结束，下一轮需匹配 group APPLIED。
shared计划不混入最小共享存储改造，但它是GLM5.2真实闭环的必需增量，不能等整网验收后再补。

### 10.2 层消费完成与组消费完成

- 层完成：本层CopySFA数学、KV安装及reply读取结束，允许归还本层reply slot。
- 组完成：计划所需全部payload层成功消费，才允许提交共享mirror并确认下一轮选择可推进。
- Pool可以提前准备CPU索引，但未组完成前不能把新状态交给下一轮SELECT，也不能重新选择victim。
- 计划快照独立于有限的回包ring保存；回收某层reply不能销毁后续shared层所需的records/routes。
- 当前CopySFA每次调用更新mirror，需要适配为组内非末层只安装KV、最终成功消费者更新共享mirror。
  组内本轮寻址继续使用既定prepared slots/plan，不重新读取正在变化的mirror。

目标不再依赖独立AIV APPLIED节点：最后一个CopySFA在epilogue写generation化完成ring，常驻
AICPU worker异步发布Pool APPLIED。该ring属于隐藏runtime，不得被GraphEx提升为普通placeholder；
AICPU按外部HBM polling规则执行cache maintenance。shared场景锁存各层错误并检查完整消费，
最后一层status=0不能覆盖前层失败。若没有shared层或最终消费者不是CopySFA，可暂时使用下一轮
LISSend捎带确认；请求结束没有下一轮时必须走7.6的显式drain，不能丢失最后一代。独立AIV节点
在新链路完成多step、失败和退出验收前保留为功能回退。本文的“group APPLIED”指完成语义，
不要求存在同名图内算子。

### 10.3 shared层预取的范围

首版按层GATHER_ONLY确保正确，再实验有界的下一层预取；不默认一次推回全部shared层。
预取必须受空闲reply槽、源区生命周期和共享链路带宽约束；没有credit就暂停提交。
GLM5.2的共享选择能减少重复DU，但更大的掩盖窗口只有在FETCH确实早于消费者时才成立，
不能仅凭模型名或理论计算量承诺零暴露。首个full层仍需要承担首次选择和数据返回。

## 11. 完整时序

最小框架闭环先采用同一个推理 worker 上传自身 prefill，并绑定自己的 DU session，
跑通连续 decode。完整 PD connector 与跨 P/D 的 Indexer/tail 交接不是这个闭环的前置条件。
下述交接路径是独立扩展，不能用共享 backing 单测代替整网 PD 验收。

### 11.0 先理解当前vLLM-Ascend的普通PD交接

PD不是“把请求对象整个从P进程搬到D进程”。通常分三条线：HTTP/router把逻辑请求及
交接描述送到D；connector控制面交换来源位置和完成通知；传输引擎实际搬运KV。
vLLM以connector分离调度侧的外部token/块分配决策和worker侧的数据传输，见
[官方PD说明](https://docs.vllm.ai/en/latest/features/disagg_prefill/)及
[KVConnector接口](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/)。
外部文档用于解释通用分工；下面的具体字段与顺序以本地Mooncake实现为准，不假设所有
connector都采用相同协议，也不把最新在线文档当成本地部署版本的验收依据。

#### 11.0.1 现有Mooncake非layerwise流程

参考 [proxy示例](../vLLM-ascend-DSA-remote-offload/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)
的 `build_prefill_request()` / 请求转交，以及
[Mooncake connector](../vLLM-ascend-DSA-remote-offload/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py)。

```text
用户 → Proxy → P执行prefill
                 │ 返回请求交接描述，暂缓释放需要传输的KV块
                 ↓
              Proxy → D接收原请求＋kv_transfer_params
                         │ Scheduler识别外部token、分配D本地块
                         ↓
                     D worker向P拉取KV → 收到完成结果
                         │                    └→ 通知P可结束传输占用
                         ↓
                     D继续计算/生成 → 用户
```

| 阶段 | 现有代码入口/字段 | 实际含义 |
| --- | --- | --- |
| 1. 发给P | proxy设置 `do_remote_decode=True`、`do_remote_prefill=False`；max_tokens/min_tokens=1 | 让P完成prefill并进入可交接的结束路径；不是发给Pool的PUT |
| 2. 生成交接描述 | P的 `request_finished()` 返回delay_free及 `kv_transfer_params` | 满足正常长度结束等条件时保留所需KV块，返回来源；HTTP返回不等于KV已到D |
| 3. 转交D | proxy从P响应取 `kv_transfer_params` 加到D请求 | HTTP传的是描述，不是KV字节；P/D各自有本地调度状态 |
| 4. D调度分配 | `get_num_new_matched_tokens()` 返回可外部加载token数及异步标志；`update_state_after_alloc()` 记录D目的块 | 命中外部KV是需要加载，不是已完成；P物理块号不能作为D块号 |
| 5. 下发worker | `build_connector_meta()` 生成ReqMeta；`start_load_kv()` 安排接收任务 | scheduler负责请求/块计划，worker负责传输；多rank按现有connector规则拆分 |
| 6. 真正搬运 | 注册本地KV、获取对端地址/布局，接收线程调用 `batch_transfer_sync_read()` 等传输路径 | 同步read在后台接收任务中执行，相对engine可异步；不是我们的LISSend/DU wire |
| 7. 完成与回收 | D接收跟踪器完成，`get_finished()` 上报；`DONE_RECVING_MSG` 通知P并ACK | D才可按调度契约使用已加载状态，P在发送生命周期结束后释放；不是仅看HTTP响应 |

这里描述的是 `MooncakeConnector`。它的 `save_kv_layer()`、`wait_for_layer_load()`、
`wait_for_save()` 在此实现中是空操作，不能据此画出逐层发送/等待流水；
`MooncakeLayerwiseConnector` 是另一条实现，需要单独核对。

最后一个prompt token是否重算、P返回的 `last_token_id` 如何衔接，由具体模型与connector
决定。本地还有 `need_truncate/_state_prefill_token_count()` 分支，因此不要把
“P生成一个token”解释成“D必然完全不再执行prompt相关计算”，更不能把采样出的token
直接计入已生成KV的accepted水位。DSA/MTP交接须另验最终有效长度。

#### 11.0.2 普通PD字段与拟议Pool字段不是一套标识

| 当前Mooncake交接字段 | 含义 | 共享Pool目标对应物 |
| --- | --- | --- |
| `remote_request_id` | P端传输请求标识，用于任务/完成追踪 | 仍可用于交接追踪，但不是存储handle或D row |
| `remote_engine_id/remote_host/remote_port` | P端引擎及传输控制位置 | Store用独立 `store_identity/endpoint`；Indexer/tail传输仍可能需要P endpoint |
| `remote_block_ids` | P端需搬运的物理KV块列表 | 普通历史KV改为handle/version查Store；不能把handle塞进这个数组 |
| `local_block_ids`（D内部） | D分配出的接收目的块 | D自己的Indexer/tail/HBM cache地址；不继承P slot |
| `remote_ptp_size/remote_pcp_size/remote_dcp_size/remote_block_size` | 现有connector拆分和布局信息 | 不等于Store required_shards；首版共享Pool要求布局兼容 |
| `do_remote_prefill/do_remote_decode` | 请求由哪侧提供prefill/后续decode的路由意图 | 不表示PUT_DONE/BIND已经完成 |
| `last_token_id` | P侧返回的token衔接信息 | 不能替代committed KV长度、remote_page_table版本或bound水位 |

普通PD完成、Pool completion、APPLIED和BoundBatch的层次分别是：

```text
PD finished：目标D所需交接状态已完成，允许调度推进/源释放
BoundBatch ：DU已安装某份远端目录，可以发起Get（不是KV已在D的HBM）
completion ：本轮Get的reply/payload已按协议到达NPU
APPLIED    ：本轮安装和消费已完成，可以推进或复用相关状态
```

四者不能互相替代。尤其不能把 `bound_full_blocks*128` 直接冒充普通connector已经
搬到D本地HBM的token数量；共享Pool必须适配DSA的存储/调度语义，而非只改字段名字。

#### 11.0.3 改为共享Pool后：哪些可以复用，哪些必须新增

| 部分 | 可复用的机制 | 需要新增/重新验收 |
| --- | --- | --- |
| 请求路由 | proxy选择P/D、携带kv_transfer_params、错误回传 | 在交接描述中携带Store身份、handle、指定版本/前缀；具体编码尚未冻结 |
| 普通历史KV | 框架已有dump jobs的row/逻辑页/源块规划 | P上传Store；D只绑定目录、按需Get，不把整段历史预装回D HBM |
| Indexer与本地tail | connector注册/传输/完成追踪的基础设施可借鉴 | 支持DSA分离cache布局、只交接所需Indexer/tail和真实有效长度，不能原样套全部KV传输 |
| 请求行与DU | D本地稳定row、full/shared拓扑 | D独立cold/warm residency、row→handle、远端共享计划 |
| 调度就绪 | scheduler/worker元数据分工、异步完成及错误反馈 | 将所有TP的bound确认、Indexer就绪、tail就绪汇总成DSA交接成功，不能只看一个read完成 |
| P端源回收 | 现有delay-free与传输完成通知机制 | 分别证明历史KV的PUT完成、仍需直传部分完成、无本地在途消费者；备份不等于马上淘汰 |

目标D的就绪条件是三者同时成立：**共同bound版本已确认、Indexer cache已在D HBM、
当前因果可见tail已在D HBM**。本地cache block table由D构造，绝不能直接复制P的物理表。
跨P/D还应核对请求token上下文、接受长度和layout；仅转发handle不能恢复这些信息。

当前 [DSA配置校验](../vLLM-ascend-DSA-remote-offload/vllm_ascend/dsa_offload/config.py)
明确拒绝KV transfer connector；因此上述DSA远端PD路径均是待实现，不应直接给出
“打开kv_transfer_config即可使用”的启动命令。先验收本worker PUT→BIND→连续decode，
再单独验收跨P/D，可避免同时排查存储、DU与交接三类问题。

### 11.1 Prefill跨DP交接

```text
P产生真实KV
→ 现有dump plan找出请求/逻辑页/HBM源页
→ TP leader CREATE_REQUEST（首次），广播handle
→ 各TP rank逐层PUT本shard满页
→ TP组确认上传全部成功
→ leader等PUT_DONE，广播remote_page_table版本/前缀
→ 请求路由层把store identity + handle + version交给目标D
→ D各worker的固定Pool端口BIND到本地request row，核对BoundBatch
→ 目标TP组确认全部绑定完成，更新共同bound前缀
→ Indexer cache及本地dense tail到达D
→ D开始LISSend/DU/Get/CopySFA
```

Indexer cache和未PUT_DONE tail的P→D交接仍需实现；共享普通KV不能代替它们。
PUT_DONE也不能单独授权释放仍被本地消费者使用的HBM源页。

### 11.2 Decode增量上传

```text
确认accepted且已产生KV的新增满块
→ 等待当前forward和共享计划完成，在parity tail覆盖前保护源页
→ 各TP rank PUT本shard相关层，交换成功/失败状态
→ leader等共同前缀PUT_DONE，广播PutDoneBatch
→ 各D Pool REFRESH指定版本（不重置DU），返回BoundBatch
→ TP组确认全部安装完成，框架更新bound D与图metadata
→ 下一次replay
```

首版同步PUT可能阻塞decode，必须在性能报告中计入。先完成正确性，再用URMA拉取、
异步PUT和计算窗口掩盖优化；不以“图外”作为排除真实推理开销的理由。

### 11.3 一次离线推理：从启动到退出

本节是首个整网PoC的执行合同；第11.0–11.1节PD交接留作后续扩展。

#### 11.3.1 范围与容量准入

首验为一个GLM5.2 TP2 replica、有限prompt列表、原生prefill和MTP3连续decode。
Indexer cache、本地dense tail及MTP proposer沿用框架本地路径；普通历史KV进入Pool。
不支持故障恢复、在线请求迁移或作业内row复用；正常EOS、长度上限、active batch变化必须支持。

固定的是请求集合上限，不是每步活跃请求数。按下列资源做启动前准入：

- 请求总数不超过可用稳定row数；预热请求另留容量或独立session，不挤占正式绑定。
- 每请求prompt及最大生成长度不超过token容量；容量不作为当前可见长度。
- Pool容量覆盖所有请求、相关层及TP shard的历史KV，另计页对齐、页表、DU和计划scratch。
  不复用row且延迟回收时按作业累计占用预算，不能只按峰值active batch估算。
- HBM覆盖模型、Indexer、proposer、cache/tail、普通metadata、通信ring及算子workspace。
- cold-start容量按真实四路TopK union校验，不按稳态400 miss设上限；slot不足应明确拒绝，
  不能截断union或写越界。

超过容量时首版拒绝启动，或由调用端拆成独立作业/session；不能中途静默复用请求身份。
TP2实际H_attn=64的CopySFA适配是接入依赖，128另行验收；H_idx与H_attn分别检查，
不通过裁剪heads或修改模型拓扑来绕过能力检查。

#### 11.3.2 启动与资源归属

```text
读取模型/TP配置与prompt容量
→ 加载模型，确定实际layout、selection拓扑和算子能力
→ 创建run namespace，协商Store身份及各TP shard
→ 分配DU状态、页目录、HBM cache和通信ring，建立连接
→ 捕获/预热受控路径（或先使用eager）
→ 正式请求入场
```

Pool共享backing由统一管理者创建、定尺寸和回收；DU进程各自持有本地VA及注册reply源区。
NPU connection持有注册command/reply/completion和SQ/CQ，图只绑定其稳定runtime地址。
普通KV/mirror/status仍显式表达读写依赖，不因为是PoC就隐藏所有可变状态。
PUT使用独立入口，不得触发旧mock“新连接替换active DU session”的逻辑。

#### 11.3.3 捕获与预热隔离

LISSend预热或编译时的实际执行会发送命令、推进DU、安装KV和修改mirror；不能对正式请求
重复warmup之后只清generation，声称状态已恢复。先核对后端capture是否实际执行通信。

建议使用独立预热请求/绑定，所有实际产生的发送都按正常流程完成回包、消费和drain。
正式请求使用干净的cold residency；预热请求只有在两端静止后才能解绑。
若共享连接，transfer generation从预热继续递增，不能回到1；若重建session，旧图中的
注册地址失效，必须重新捕获。复用同一张图时，连接/外部地址不变，只更新允许变化的普通metadata。

不同active batch使用经过验证的图bucket或明确的eager路径。首次功能验收可先不用图，
但最终GraphEx验收必须覆盖warmup→正式请求、多step和退出，不只验证一次replay。

#### 11.3.4 请求创建与prefill

TP leader创建request handle并广播，各rank把同一逻辑请求绑定到自己的DU row/shard。
入场时done/bound为0；HBM prefill块不自动等于稀疏slot residency。

```text
原生prefill/chunked prefill产生真实KV
→ 等对应producer stream完成
→ 规划已接受且已计算的完整历史页
→ PUT各层/shard字节
→ TP汇合成功后等PUT_DONE
→ DU BIND/REFRESH指定版本，全TP确认bound
→ 返回允许源页回收/覆盖的调度结果
```

这里需保护的是被释放或覆盖的历史页，不是强制每个prefill chunk都上传所有KV。
prefill仍需使用的历史不得提前从HBM删除；部分页保留本地。packed上传只做byte view，
不能把FP8数值cast成UINT8。同步PUT中用到的CPU暂存也必须存活到传输完成。

除第6节planned/done/bound页数外，框架维护真实accepted-and-computed token前缀A：

```text
128 × bound_full_blocks ≤ 128 × done_full_blocks ≤ A
planned_full_blocks ≤ floor(A / 128)
```

A不是已采样/已输出token数，也不是本轮验算过的所有draft token数。
规划成功不等于数据完成；`_prepare_dump_plan()`的本地reserve/durable提交要在远端路径拆开。
PUT_DONE后仍属于dense tail的页继续留HBM；bound水位不能单独决定attention窗口和释放时机。

#### 11.3.5 dense→sparse状态转换

首次sparse前核对：将移出HBM的历史已bound，下一步所需tail完整，Indexer有效，
HBM slot物理页表建立，Pool DU与mirror一致，旧dense消费者已经结束。
首版cold attach将DU/mirror初始化为空，不继承prefill的物理块号；warm attach必须额外
证明每个slot的数据、Pool私有映射和NPU `cache_slots_pool`完全一致。

冷启动的union miss可能接近四路TopK的全部union，应正常完成Get/安装，并单列cold-start指标。
不能只跑400 miss的预置fixture，就认为真实prefill→首次sparse已经通过。

#### 11.3.6 一个MTP step

1. **提交上一轮接受结果。** 沿用框架target/rejection/proposer顺序，确定哪些token被接受、
   哪些KV已经计算、哪些请求结束；不是简单地A加4。
2. **上传即将失去本地副本的满页。** 从现有dump计划取得源物理页，保护parity tail，
   等前轮设备工作结束后PUT、等PUT_DONE、再REFRESH；全TP成功才推进共同bound。
3. **刷新普通metadata。** active rows、真实D/A/Vq、实际query长度、block table、
   plan/transfer generation与ticket在图外准备；不在每层插入D2H/TCP。
4. **执行target full/shared层。** full发SELECT_PLAN创建一次计划，并用可拆分Q投影覆盖往返；
   PLAN_READY后full层由本地KSC安装并运行原生SFA。shared发GATHER_ONLY，读取远端payload并由
   CopySFA安装/计算。只有组完整成功才提交共享mirror/消费确认。
5. **采样并更新请求状态。** 使用真实模型输出执行原有接受判定；结果供下一step的第1项使用。

被拒绝的draft按框架本地cache规则作废，不进入PUT_DONE不可变历史，因此不需要对远端已PUT_DONE页
做回滚。若PUT尚未完成，下一replay必须等，不得覆盖源tail。首版允许同步阻塞，但计入整网时延。
短请求、实际不足四路query与图padding必须有明确适配；无效行不发送命令、不更新真实row，
不能将当前固定4query/固定候选长度接口直接当成已经支持这些边界。

#### 11.3.7 计划、层级传输和槽的复用

组内顺序见第10节。生命周期示意：

```text
SELECT_PLAN → 不可变plan → full层本地KSC/SFA → shared层FETCH/CopySFA → 异步组确认
                           │                      │
                           └─各层独立归还reply槽──┘
plan保留到所有取数/消费结束；不随某个reply槽回收而销毁
```

| 资源 | 写入/读取者 | 可复用条件 |
| --- | --- | --- |
| command源槽 | LISSend/AIV写，NIC读 | 本次发送源已不再被NIC读取；设备端依赖也已结束 |
| Pool reply源区 | CPU worker/Poll写，NIC读 | 覆盖该源区的DMA完成；当前末条CQE是回收依据 |
| NPU reply/staging | Pool NIC写，CopySFA读 | 本层消费者全部读完、KV安装完成，不仅是completion到达 |
| completion槽 | Pool NIC写，设备轮询 | 前次使用结束，再以新的唯一transfer generation使用 |
| shared plan/快照 | Pool生成，各payload层读取 | 全部层取数结束、组级消费确认，无待引用任务 |
| mirror/status | 设备消费者写，下一选择/确认读取 | 完整依赖完成；status未被读取/确认前不得清零覆盖 |

当前八槽只是物理ring容量，不是整网总层数上限；不能要求一个step的所有reply一直留到最后。
需要显式层级credit/依赖和有界在途数量；不能仅用generation取模覆盖，亦不能等全部层完成
才归还前八槽而形成死锁。层级credit允许回包buffer复用，不授权下一轮选择淘汰本组slot。
新映射须使传输slot与payload layer/selection group解耦，不直接沿用fixture的generation解码。

SQ/CQ是另一套容量：当前LISSend累计提交的PoC及独立CQ wait并未完成队列回收。
真实多层、多step必须推进已完成的SQ/CQ消费位置并保持单producer及源存活规则；
不是把ring调大或达到上限后重连。部署前验证多次绕ring、低credit及错误drain，CQ模式选择另行实测。

#### 11.3.8 EOS、长度上限与active batch变化

有限离线prompt列表也会有不同prefill/输出长度。EOS或max_tokens结束后：

```text
停止该请求的新调度/SELECT/FETCH/PUT
→ 排空已提交的传输、消费者和计划
→ 完成最终确认并逻辑解绑
→ row和远端数据保留到作业统一安全回收
```

其他请求继续执行，active batch可以缩小/重排；LISSend按稳定row寻址而非沿用旧batch下标。
结束行及padding不能产生虚假发送；首次预热绑定不被当成真实请求。无新请求时必须停止replay。
首版不在线复用row，作业内尚未开始的请求可使用事先保留的不同row；不扩展成无限动态入场服务。

若请求已经结束且不保留prefix/PD数据，无需补传最终partial tail或只为归档而上传新满页。
但已经发起的PUT/Get不能因EOS而直接释放源/目的区。最终确认不能依赖一个永远不会来的下一次TopK。

#### 11.3.9 正常退出

1. 停止新调度和后台预取/PUT提交，等待所有请求逻辑结束。
2. 等待设备消费者完成；收齐在途DMA/CQE并完成最终消费确认，关闭活跃plan/binding。
3. 销毁不再执行的图，停止并join持有页表/reply指针的worker及辅助线程。
4. 释放导入资源、注销通信内存并关闭连接；之后才释放其HBM/Host分配。
5. 全TP/所有消费session安全关闭后，由Store管理者回收本作业页与namespace。

层级buffer回收、解绑、图销毁及连接关闭必须一致，不能让析构顺序偶然承担协议。
共享Pool进程可以继续服务后续作业；不能删除其他namespace或仍有消费者引用的backing。

#### 11.3.10 失败与取消

- 任一rank检测到PUT、Get、kernel或状态错误即停止新业务提交，并通知整个TP组结束。
  使用有界错误协调；只让单rank抛异常、其他rank继续等collective不算正确退出。
- 已部分成功的PUT可以留下未纳入PUT_DONE前缀的READY页；不推进done/bound，
  不在首版自动重试或恢复。
- status错误须锁存并传播，不能只静默不发包，让后续消费者无界轮询completion。
- 尝试有界drain。超时不等于DMA已结束；不能在finally直接free、解绑注册区或复用相同地址。
- 无法确认drain时走经runtime/驱动确认的设备资源终止流程；必要时中止作业/服务并隔离该分配，
  在访问终止有保证之前不重新分配。进程消失或TCP断开本身不是充分证明。
- 重新运行使用新的session/run身份；旧命令不能访问新请求。首版不提供故障恢复承诺。

上述控制/资源边界不可作为“防御性检查”删除。CPU长尾诊断暂缓，不影响这些功能准入条件。

## 12. 实施范围与兼容方式

| 模式 | KV来源 | 保留情况 |
| --- | --- | --- |
| 现有Pool默认模式 | 私有DRAM + FillToken | 原命令不变 |
| 现有CopySFA单测 | 独立预置reply/completion | 原单测不变 |
| 新共享模式 | PUT写入的共享backing | 显式开启，不自动切换 |

Pool存储抽象只保留两个实现：

```text
FixtureStore：现有分配、FillToken、pageBases
SharedStore：共享映射、请求绑定、pageBases
```

共享模式不初始化/清空已有KV。DU继续访问本地pageBases，Classify/Gather/Commit、
worker和URMA回包链不因存储来源变化而重写。

框架远端store复用现有 `_dump_pool_indices`、`_dump_logical_indices`、
`_dump_source_blocks`，不再把本地DRAM物理块号分配器作为远端地址权威。
现有本地store路径保持不动。

当前框架 `_prepare_dump_plan()` 在规划时调用本地 reserve 和 durable commit，不能将该
完成语义照搬到远端。接口分派边界为：

```text
共用：pool row / logical page / HBM source block 的规划
本地：原DRAM reservation / dump路径
远端：row→handle → 批量dump/PUT → PUT_DONE → REFRESH → 提交bound水位
```

远端不分配占位的本地 DRAM block ID。prefill 返回 scheduler、释放源页前完成上传；
decode 的同步 PUT/refresh 在下一次 model forward/replay 前完成，不放进逐层捕获区。

### 12.1 当前目标：按full的KV放置确定唯一DU所有者

放置策略仍使用单个枚举，避免多个布尔开关形成非法组合：

```python
class DsaKvPlacement(str, Enum):
    LOCAL_ALL = "local_all"                         # 现有LIDU基线
    HBM_FULL_REMOTE_SHARED = "hbm_full_remote_shared"
    LOCAL_FULL_REMOTE_SHARED = "local_full_remote_shared"
```

两条远端策略使用不同的索引管理者，不能混用。`remote_all`仍可用于描述旧单算子测试，
但不是本轮框架配置枚举。没有shared后继的full层不发送任何远端命令。

```text
hbm_full_remote_shared:
  source full: LISSend(D) ─→ DU_AND_GATHER：PoolDU一次选择 + 首shared层回包
                  └──────→ 完整HBM上的SFA（历史TopK＋causal tail），不等待Pool
  singleton full: 原生LI(V) → 原生SFA，不发命令
  shared: 首层直接ScatterSFA；后续层GATHER_ONLY同一计划 → ScatterSFA
  末shared层: 更新mirror → 组内错误汇总/APPLIED

local_full_remote_shared:
  full: LIDU → MissPlanSend ─→ Pool接收token/slot计划 + 首shared层gather/回包
                 └────────→ 本地KSC → 原生SFA，不等待Pool
  shared: 首层直接ScatterSFA；后续层GATHER_ONLY同一计划 → ScatterSFA
  末shared层: 组内错误汇总/APPLIED；所有shared层均不写mirror
```

因此三种策略的静态路由为：

| placement | full indexer layer | shared indexer layer |
| --- | --- | --- |
| `local_all` | LIDU + 本地DRAM加载 + 原生SFA | 复用本地选择结果 + 本地DRAM加载 + 原生SFA |
| `hbm_full_remote_shared` | 无shared后继：原生LI/SFA；有后继：LISSend + 原生SFA，KV完整留HBM | Pool管理共享resident计划，远端payload + ScatterSFA |
| `local_full_remote_shared` | LIDU + MissPlanSend（有shared后继才发）+ 本地KSC + 原生SFA | Pool只地址解析/gather/回包，ScatterSFA不维护mirror |

选择域必须区分：没有shared后继的原生LI以实际可见长度V执行原生causal mask；
LISSend源full的四路query全部选择历史`[0,D)`，不能把D当作V再裁成D−3/D−2/D−1/D。
第q路tail为`[D,V−Q+q+1)`，随后由本层完整HBM的原生SFA内核消费。
因此“复用原生SFA内核”不表示两种full层的选择集合相同。C仅为容量，不替代D/V。
当前这些动态输入和LISSend双输出尚待实现，不能拿旧fixture的C/257+q当作框架语义。

ScatterSFA固定指本仓`copy_sfa_mtp_c8_out`（`A5CopySfaMtpC8`），不是旧MTE CopySFA，
也不是独立Consume＋普通SFA。两条策略均保留显式generation/ticket。
第一阶段使用合成远端KV和真实URMA，不接Store/PUT、不宣称模型精度通过；保留本地真实dump。
本阶段不拆Prolog、不新增AICPU；APPLIED实现另行接到同一计算流，不能提前确认消费。

模型初始化时按`model_capabilities.indexer_types`和placement自动生成不可变表；
不能要求用户填写layer列表。代码为框架仓`dsa_offload/execution_plan.py`：

```cpp
// Python冻结dataclass中的关键逻辑字段；不是wire结构。
layer, group, source_layer, role, kv_backend, du_owner;
path, selection_domain; // 固定派发枚举；原生causal、durable+tail、复用来源计划
ops;                    // 该层有序算子名列表
first_payload_layer;    // full发送命令时提前请求的shared层
plan_command;           // 同一组复用的选择代次
transfer_command;       // 当前payload的独立代次
send_command;           // 当前层是否真正发命令
mirror_writer, applied;
```

该表绑定进每层`DSALayerOffloadContext`，不作为每step Tensor，也不进入Pool wire。Graph capture
前策略固定；切换策略必须重建Store、DU状态、runtime和GraphEx图。channel、jetty、command、
reply、completion、完成ring和GVA均由隐藏runtime持有，不出现在Torch schema或FX placeholder中。

`full/full/full/shared/shared`自动形成三组：`{0}`、`{1}`、`{2,3,4}`。
只有最后一组联网：layer2生成计划并取layer3；layer4只GATHER_ONLY，不再DU；最后确认该组消费完成。
不同step/network group/传输命令使用不同generation。计划代次与传输代次分离，
不能继续用旧`generation→payload layer`公式猜测共享计划所属层。

绑定器必须核对真实模型full/shared模块、完整HBM分配、算子/Pool能力，然后才允许capture。
当前绑定器仅开放`local_all`，两个新策略生成计划后会明确报backend能力缺失。

#### 12.1.1 计划所有权、首填充与完成语义

`hbm_full_remote_shared`中Pool是唯一DU，LISSend需要同时保留原生full SFA的逻辑TopK与
shared cache的hit-slot/负miss-token输入。full层完整HBM的地址表不能当作shared residency。
Pool records仍包含victim，只有最后一个shared消费者写mirror。

`local_full_remote_shared`中LIDU是唯一DU。发送已有搬运计划的有效前缀，不传TopK，
不重新排序、去重、分配victim或slot；Pool不建立该模式的`sorted_du::State`：

```cpp
struct CopyRecord { int32_t token, slot; }; // Pool内部类型，8B；尚不是新wire ABI
// LIDU已有source/destination INT32[B,1,16384]和counts INT32[B]。
// 命令只需stable rows、counts以及有效token/slot对；不发送16384容量的无效尾部。
```

本地LIDU初始化可能填充整个resident budget，搬运数量可超过8192，且包含没有query引用的
填充token。必须全部安装；不能只沿SFA query的miss routes写回，也不能截断成union TopK上限。
16请求×16384条×8B=2MiB，超过旧TopK command容量；新容量协商/分段须先实现。
初次填充的ordinal不保证按token排序，不能直接复用sorted miss的顺序匹配。

两条模式共用一张框架`cache_slots_pool[SG,R+1,W]`，不复制为第二张mirror。
LISSend/CopySFA现已编码支持完整连续行的W步长（W≥C且64B对齐），只访问前C个token项；
允许额外dummy row的存储，但有效/无效query分派仍需实现。设备编译与图地址检查未完成。
本地模式由full LIDU提前更新，shared ScatterSFA全部设置`update_mirror=False`；
HBM full模式仅末shared层设True。该参数默认True，原单算子行为不变。
关闭mirror更新不等于关闭completion检查、KV安装或安装完成后的buffer复用等待。

- Plan在Pool中固定到组末；各shared层从自己的KV页读取，不能复用上一层payload。
- DATA_READY必须在该层payload可见后发布；本地CQE和NPU消费确认分别跟踪。
- 同流最终APPLIED仅在所有shared层成功消费后发布，必须携带/汇总中间错误。
- 收到NPU确认但尚未观察到本地CQE仍不可复用reply/源backing；反之亦然。
- 未来META_READY早发是单独优化，不通过删completion或以时间推断完成代替。

CPU计划缓存`TransferPlanCache`预分配records/offsets/逐层transfer状态，固定PageSource生命期。
另有`SelectionSession`复用真实CPU DU与常驻worker，实现一次分类、多层冻结计划gather，
以及逐层Consumed、组Applied、CQE和commit独立门禁；这是Host内部组件，尚未接网络server。
现有v3/v4线协议保持不变；不能仅重编Pool就向它发送新分组命令。进度和验证入口见
[`docs/shared_placement_review.md`](docs/shared_placement_review.md)第6节。
它已可单独验证搬运与回收，但尚未连接真实URMA命令分派；不能据此宣称FETCH已实现。

#### 12.1.2 GLM5.2投影选择与算子顺序

以下为历史掩盖窗口探索，不是§12.1当前首版的必需改动；先保持现有Prolog不动。
其中Pool产生本地KSC计划的路线已由§12.1.1取代，不作为新local模式的执行顺序。

目标框架中不存在始终独立、名字固定为`mla_proj`的单一算子：

- A5且`enable_mlapo=true`时，当前路径执行`torch_npu.npu_dynamic_mx_quant`后调用
  `torch_npu.npu_mla_prolog_v3`。它融合的是MLA/SFA侧：Q下投影与RMSNorm、Q上投影、
  `W_UK_T`吸收、Q RoPE，以及KV投影/RMSNorm/RoPE/cache写入；`query_norm_flag=true`时还返回
  中间`q_c`供Indexer使用。它**不执行**Indexer的`wq_b(q_c)`、Indexer Q RoPE/Hadamard/量化，
  也不执行Indexer K的`wk_weights_proj(hidden_states)`、`k_norm`、RoPE/Hadamard/量化。
- native路径的可移动部分是`_q_proj_and_k_up_proj(q_c)`：`self.q_proj`后执行
  `torch.bmm(q_nope, W_UK_T)`，再执行`rope_single(q_pe, cos, sin)`。msprof看到的是其底层
  Linear/MatMul/BMM/ROPE任务，而不一定有名为`mla_proj`的kernel。

因此第一版固定选择native/split-proj编排：先单独完成Q下投影/RMSNorm并产生`q_c`，再执行
Indexer Q/K准备和LISSend；随后在计算流执行SFA侧Q上投影、`W_UK_T`吸收和Q RoPE，并与PoolDU
计划往返并行。KV分支可按真实依赖放在LISSend前或与后段一起执行。不能仅在Python中交换两个
调用：当前`npu_mla_prolog_v3`虽然返回`q_c`，但它返回时SFA Q上投影也已完成；若继续使用该融合
算子，必须新增可分段的Prolog接口并验证数值、KV写入、量化参数和GraphEx依赖，否则没有可用的
60us窗口。

固定设备顺序为：

```text
Q下投影/RMSNorm → q_c；Indexer Q/K准备
  → LISSend(sorted TopK)
  ├─ communication scope: PoolDU → PLAN_READY
  └─ compute scope: SFA Q上投影 + W_UK_T BMM + Q RoPE（及可并行KV分支）
  → wait PLAN_READY
  → local KSC
  → native SFA
  → shared FETCH/CopySFA ...
  → last CopySFA写完成ring
```

GraphEx必须核对实际FX中communication/compute scope、Event和设备stream；命令区与LIS输出共用
注册HBM时仍由隐藏runtime锚定，不能被编译器复制成普通Tensor。

##### 后备优化：Prolog＋LI/LISSend核内融合

该方案只记录为non-shared/full层掩盖不足时的后备路线，当前不实施，也不改变上述固定接口。
先用native/split-proj验证Q上投影窗口；只有在相同BS32负载下，`PLAN_READY`等待仍明显暴露且
导致端到端超过1%准入线时，才启动更高风险的融合。

融合目标利用A5分离的AIC/AIV流水：AIC完成Q下投影并产出`q_c`，随后完成Indexer Q投影与LI
score；当AIV执行TopK/Sort/Merge及URMA发送时，已经空闲的AIC继续执行SFA Q上投影和
`W_UK_T`吸收，最后由AIV完成Q RoPE/量化等后处理。逻辑顺序为：

```text
AIC: Q-down → q_c → Indexer Q/LI score ─────→ SFA Q-up/W_UK_T
                         │                         │
AIV:        q_c norm ────┴→ TopK/Sort/Send ──────┴→ Q RoPE/后处理
```

选择核内融合而非仅新增并行stream，是因为独立mix kernel可能在AIV处理TopK时仍占有其AIC任务
资源，不能保证另一个Cube kernel稳定并发。进入该路线前必须先用msopprof确认当前Prolog的
`aic_time/aiv_time`、Cube MAC、Vector和MTE利用率，并证明LIS的TopK阶段确有可复用AIC空窗。
验收需分别覆盖数值、KV cache写入、Indexer Q/K、TopK、URMA发送、GraphEx隐藏地址和无死锁；
不能为了获得重叠而修改Pool wire、PLAN_READY或CopySFA接口。

#### 12.1.3 TopK与计划回包字节量、压缩优先级

当前MTP3每请求四路、每路Top2048，INT32 TopK字节数为：

```text
TopK bytes = B * 4 * 2048 * 4
BS32       = 1,048,576 B = 1 MiB
BS16 group =   524,288 B = 512 KiB
```

只算链路序列化，1MiB在20GB/s约52.4us、40GB/s约26.2us；512KiB分别约26.2us和13.1us。
实际PLAN_READY还包含AIV发布、Pool收取、Classify/Allocate、回包和completion，不能用这些理论值
替代实测。若“LISSend结束→PLAN_READY”为100us，而可移动Q投影为60us，则暴露约40us。
与本地LIDU 164us比较的正确条件是：

```text
T_remote_control = T_LISSend + max(0, T_plan_ready - T_movable_proj)
break-even: T_remote_control < T_LIDU
```

这里`T_plan_ready`必须从TopK发布完成计到PLAN_READY可消费，不能把整个LISSend重复计入。

压缩按以下顺序推进：

1. **P0固定格式不压缩**：LIS输出和URMA command共用HBM，按BS16/G0-G1各一个连续大包发送，
   不增加逐token header、TensorCopy或Host中转；优先把首组尽早发布和PLAN_READY提前做实。
2. **P0延迟优化**：若LIS内部能够在单路sorted TopK完成时发布，则先发送q0，让Pool预建请求
   scratch并增量合并q1–q3；总字节不变，PLAN_READY仍只能在最后一路完成后发布，但可掩盖部分
   Pool classify。多WQE/doorbell成本必须计入；该方案与按BS16提前发布G0/G1可以独立A/B。
3. **P1 union＋四路membership**：若实测链路仍是瓶颈，LISSend将四个有序TopK归并成`U`个
   INT32 token和每token一个UINT8 query mask（只使用低4bit）。实际`U=2500..4000`时，每请求
   约`5U=12.5..20KB`，
   BS32约400..640KB，为当前1MiB的38%..61%。Pool直接消费union和mask，不重建四份TopK。
   该方案会把一次四路merge移到NPU，必须证明额外LISSend时延小于节省的传输/Pool merge时间。
4. **不优先17-bit/变长delta编码**：128K token需要17bit；理论可把1MiB降到544KiB，但非对齐
   unpack、分支和可变长度解析可能吃掉几十微秒，并使wire、Graph replay和错误定位复杂。没有
   A/B证据前不进入固定协议。

Pool plan回包不返回完整`INT32[4B,2048]` resolved slots，只返回union miss records和routes。
以每请求400个union miss粗算，records为`32*400*12=153,600B`；若四路每路均引用400个miss，
UINT32 routes上界为`32*4*400*4=204,800B`，合计约350KiB，20GB/s纯序列化约17.5us。
真实共享率会改变route数量，因此profiling必须分别报告TopK command bytes、plan metadata bytes、
payload bytes及PLAN_READY往返，不能只报总带宽。

#### 12.1.4 APPLIED的AICPU异步发布

这里的“AICPU异步”特指**session建链时已经启动的常驻worker**，不是在SFA后再入队一个AICPU
算子；后者仍会在图中产生task launch和stream占用，无法消除十几微秒关键路径开销。

每个group/parity使用分离cache line的doorbell与credit：

```cpp
struct alignas(64) AppliedDoorbell {
    uint64_t plan_generation;
    uint32_t selection_group;
    uint16_t network_group;
    uint16_t request_count;
    int32_t  error_code;
    uint32_t reserved0;
    uint64_t ready_generation;     // AIV最后写
    uint8_t  padding[32];
};

struct alignas(64) AppliedCredit {
    uint64_t consumed_generation;  // AICPU提交/确认后写
    uint8_t  padding[56];
};
```

Pool已经用`session + selection_group + plan_generation + network_group`保存该组request集合，
doorbell不重复携带rows。最后一个CopySFA先完成全部GM写和错误归并，再写其余字段，最后发布
`ready_generation`；AICPU对doorbell执行`dc civac + dsb sy`后acquire读取，发送小型APPLIED
command，随后推进独占的credit cache line。Pool收到成功APPLIED才释放victim保护和plan引用。

ring深度必须覆盖AICPU与Pool的尾延迟，AIV不能为了等一个credit在当前SFA关键路径自旋；credit
不足应在下一次复用该parity之前形成背压。AICPU异常、断链或Pool拒绝确认时，runtime锁存错误，
停止后续计划并由`DrainRows`收尾。该ring、地址和transport资源全部由runtime拥有，不进入Torch
schema；GraphEx验收需确认它们未成为FX placeholder，并核对最后CopySFA确实是doorbell写入者。

## 13. 交付步骤与验收

### 13.1 分阶段交付

按下面顺序交付；共享存储单测不等于整网生命周期已完成。

| 阶段 | 范围 | 完成标准 |
| --- | --- | --- |
| P0 合同与容量 | layout、请求/session身份、真实长度、所有权与关闭合同 | 明确能力、容量上限和错误行为，不静默裁剪 |
| P1 真实Store | PUT/PUT_DONE/BIND/REFRESH、shared backing | 非连续页、多请求/层的完整656B真实Get与安装校验 |
| P2 连续运行底座 | SQ/CQ回收、层级credit、预热隔离、EOS/失败drain | 多次ring复用，无覆盖、资源泄露或挂死 |
| P3 GLM5.2 eager | 单TP2、实际64 heads、shared plan、真实prefill和MTP decode | 不同长度请求跨满页边界、EOS和接受/拒绝正确 |
| P4 图与性能 | GraphEx bucket、连续replay、可选提前FETCH/异步PUT | 地址/流依赖正确，同口径完整step及吞吐对照 |
| P5 扩展 | DP4 × TP2、多消费endpoint、PD | 分别验收shard协调、交接、Indexer/tail与源页回收 |

待交付项：

- [ ] 固定共享backing生命周期，实现FixtureStore/SharedStore选择，旧测试不回退。
- [ ] 实现独立同步PUT入口，以及请求身份、page记录和PUT_DONE。
- [ ] 实现DU侧BIND/REFRESH、请求最终确认和逻辑解绑；作业内不复用row。
- [ ] 冻结旧wire row+1与storage handle的边界，未绑定/越界row拒绝访问。
- [ ] 单TP2的leader CREATE/PUT_DONE、shard上传、BoundBatch确认与全组错误退出。
- [ ] 固定DU查询remote_page_table、存储实例身份、不可变版本与REFRESH静止点。
- [ ] 一个PUT、一个DU：非连续页、多个请求/层，校验完整656B。
- [ ] SQ/CQ持续回收与层级reply credit；实际提交数超过ring容量后仍正确运行。
- [ ] 预热与正式请求状态隔离；generation不回退、图地址稳定。
- [ ] 框架prefill dump、decode增量、真实长度和parity tail联调。
- [ ] CopySFA实际64 heads正确性与32-head回归；128-head另行验收。
- [ ] GLM5.2不可变shared计划、逐层slot回收、组级mirror/status/消费确认。
- [ ] 不同prompt/输出长度、EOS、MTP拒绝、active batch缩小/重排及padding适配。
- [ ] 正常退出、取消、部分PUT失败、设备错误、drain超时的有界全组收尾。
- [ ] FULL GraphEx与多step验证，实际FX/注册地址/流及复用依赖核对。
- [ ] DP4 × TP2扩展：八DU endpoint、session隔离、总容量和CPU线程预算。
- [ ] 跨进程：PUT入口0写入、DU入口7读取，验证同一backing、不同本地映射。
- [ ] 单独接入PD connector、Indexer/tail交接与源页回收约束，不阻塞同worker闭环。

交付结果分别标注：共享存储可用、持续队列/生命周期可用、GLM5.2 TP2连续eager可用、
GraphEx可用、DP4 × TP2可用、PD可用。
共享backing/PUT/BIND完成不能代替真实长度、parity tail、共享DU和heads支持的验收。

### 13.2 必须覆盖的功能边界

- 不同生产者同名request、不同行重排，不能串请求；
- 同一请求的两个TP shard取得同一handle；不同DP隔离，单shard未完成不能产生PUT_DONE；
- 全局handle不被用作DU数组下标，未绑定row被拒绝；
- 数据完成前不能产生PUT_DONE，缺页/缺层不能推进前缀；
- PUT_DONE后源buffer复用不改变已确认数据；
- REFRESH不清空已有DU状态；cold attach不继承P的slot；
- REFRESH返回指定版本/前缀，done领先bound时设备D不提前推进；
- 重启后的store identity拒绝旧handle，组内有在途计划时不能切换remote_page_table；
- CPU提交后follower仍使用原victim/routes快照，最后一层正确清理旧mirror映射；
- MTP部分接受/拒绝，以及128/256边界、覆盖前上传；
- cold-start实际union超出400 miss仍正确；slot容量不足明确失败；
- 同一请求前层失败、末层成功时不错误发布group APPLIED；
- 最后一个请求没有后续TopK，仍能最终确认、drain并退出；
- 正式请求不继承warmup residency；结束行/padding不发送、batch重排不串row；
- 多层超过八个传输、SQ/CQ多次回绕、credit耗尽及慢消费者下不覆盖源/目的区；
- PUT入口不踢掉现有D连接；在途URMA源区不能提前释放；
- 一个TP rank失败时其他rank有界退出；未知DMA状态的内存不得复用；
- Indexer、KV layout和shard不兼容时明确拒绝；
- 单算子、真实URMA链路、整网PD分别报告，不能互相替代验证。

### 13.3 首个离线作业与性能口径

先运行一个TP2 replica、少量不同长度真实prompts：原生prefill→真实PUT→cold sparse
decode→至少跨一次新增128-token满页→MTP接受/拒绝与提前EOS→所有请求结束→安全退出。
若自然EOS导致没有覆盖满页边界，另设明确的边界用例，不把强制固定长度当成EOS覆盖。
对照不卸载路径的相同模型、量化、输入与采样配置，检查attention/logits和生成结果；
随机采样下不只以文本相等判定数值正确，分开报告数值容差与采样差异。

之后再切GraphEx并放大batch。分别报告模型加载/图预热、prefill及上传、cold-start、
稳态decode、满页PUT step和退出；整次离线作业吞吐包含真实PUT及控制同步开销。
局部kernel指标用msprof与关闭侵入式打点的运行；不能用event或Pool union时间替代完整step。
性能目标仍是同BS/seqlen相比不卸载回退不超过1%，并通过增加batch取得吞吐收益；
这是后续性能准入，不阻塞先交付标明状态的功能PoC。PUT/尾块/元数据单项首验只看功能，
但它们对实际端到端性能的贡献必须如实统计。

## 14. 尚待讨论，不在首版隐式加入

1. PUT先使用TCP同步，何时切换到URMA READ及源注册接口？
2. remote_page_table已确定由DU查询；快照/增量的最终wire编码与公共结构偏移如何冻结？
3. 请求逻辑解绑和作业关闭为首版必需；之后如何增加在线页回收、row复用、prefix共享引用？
4. 是否需要共享prefix、动态容量借用、跨D迁移？首版不需要。
5. P/D不同TP/layout是否需要重分片？首版要求兼容，不自动转换。
6. 按本文TP与bound水位合同，如何完成整网Indexer/tail交接和共享计划的正式验收？
7. 层级credit、SQ/CQ回收与最终消费确认的具体wire/运行时接口如何冻结？这些机制不能推迟到
   连续整网运行之后；第11.3节给出必需完成语义，不预先假定某个CQ模式已验证可用。
8. 完成ring的credit/复用确认、AICPU异常恢复，以及无shared层时捎带APPLIED和退出drain如何
   收敛？无论采用哪种传输者，都要保留完整消费确认，不能把它简化为`status!=0`检查。

**首版结论：共享KV及请求存储目录；DU状态和NPU连接私有。PUT提交数据与页映射，
PUT_DONE确认它们已完成且可读，BIND/REFRESH确认目标D已安装的版本与前缀；框架据bound更新D，
图内继续走紧凑数组寻址，ticket等通信状态由后端私有管理。**

**首个整网闭环还必须覆盖：请求身份、PUT_DONE/绑定水位、shared-plan生命周期、持续队列与槽回收、
结束/失败drain。先证明一次真实离线作业能从启动运行到退出，再讨论更大掩盖窗口和吞吐。**
