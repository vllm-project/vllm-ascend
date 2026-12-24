# 共享内存池：离线推理生命周期、PUT 与 DU/Get 接入计划

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](README.md)。

> 状态：讨论稿，接口名称、参数及线协议布局尚未冻结，不表示已实现。
> 本文只整理设计，不修改当前 Pool、算子或框架的行为。
> 当前优先目标：兼容已有测试，先打通单个 TP2 replica 的真实 KV PUT 与 GLM5.2 离线推理；
> 多 DP、异步预取与 PD 请求交接分阶段验收，不作为首次闭环的前置条件。
> 2026-09-10 审计修订：明确 TP shard 协调、row/handle 分离、消费者绑定水位、
> manifest 获取方式和共享计划快照。以下均为拟实施合同，不表示能力已交付。
> 2026-09-11 生命周期修订：补齐预热、prefill、dense→sparse、MTP、EOS、shared plan、
> 队列/槽回收和退出流程；详见第11.3节。本文更新不表示64/128-head或整网能力已实现。

阅读顺序：先看第2.3–2.6节的**现状/字段/接口对照**，再看第6.1–7.8节的双方类型与接口，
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
Decode dump ─┘                         │
                           发布描述 / 请求交接
                                      │
NPU/D0 ← URMA → DU/Get服务0 ────────────┤
NPU/D1 ← URMA → DU/Get服务1 ────────────┤
...                                   │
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
- 共享 backing、真实请求级 PUT/PUBLISH/BIND 不应被当作现有能力。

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
包含审计时可见的工作区；这不是两个仓库的发布兼容性声明，也未重新执行设备测试。
下文的“框架已有”特指实际Python实现，不能由 `README-remote-offload.md` 或旧PoC草案中的
函数签名推断功能已经实现。
2026-09-11补充的是生命周期合同；不是对两个仓库最新HEAD的全量重新验收。

| 能力 | 算子/Pool当前实现 | 框架当前实现 | 远端接入缺口 |
| --- | --- | --- | --- |
| 请求稳定row | 收取row+1，按layer/row定位DU | `DSAResidentTokenPool.acquire()` 分配、`release()` 回收稳定行 | row→存储handle绑定；首版远端禁止row复用 |
| KV来源 | Session私有backing、`FillToken()`、`pageBases_` | 本机DRAM store与真实HBM dump | 共享backing、真实PUT、存储目录；不能把fixture当上传结果 |
| Get | Classify/Allocate/Gather、URMA WRITE、真实completion | 本地LIDU/KSC选择与加载 | 用binding解析远端页；框架调用LISSend/CopySFA适配 |
| Decode满块 | 没有真实请求级PUT/PUBLISH handler | `_prepare_dump_plan()`、dump算子、durable水位 | 远端PUT→PUBLISH→REFRESH成功后提交bound |
| GLM5.2 full/shared | 当前独立layer DU；没有共享计划命令 | `selection_state_id/selection_source_layer_id`、full结果复用、新鲜度检查、shared层KSC | SELECT_GET/FETCH_SHARED、固定victim/routes、组级APPLIED |
| TP shard | fixture Init没有存储shard契约 | 推理TP和普通connector的rank/块拆分逻辑存在 | 同handle多shard上传、required-shards发布、全TP bound协调 |
| PD | raw URMA连接不等于vLLM connector | 普通Mooncake等connector存在；DSA sparse配置明确拒绝KV transfer | DSA专用交接适配、Indexer/tail、调度完成通知与回收 |
| 图内通信资源 | runtime隐藏command/reply/completion，显式generation/ticket | 本地DSA执行及图相关路径 | 把远端后端接入模型边界，不能仅换Python函数名 |
| 持续队列与槽复用 | 当前LISSend PoC累计提交，独立CQ wait不推进队列回收；八个回包槽 | 整网多层、多step需要长期运行 | SQ/CQ回收、层级消费credit、跨图/跨step复用；不能只扩大generation |
| 请求结束与作业退出 | fixture连接收尾不等于真实请求生命周期 | scheduler可结束、重排请求 | 停发、drain、解绑、组级错误传播、作业数据回收 |

框架本地已有GLM5.2的shared选择复用，并不表示Pool已有共享DU；普通PD connector有
TP适配，也不表示共享Store的TP发布协议已经存在。两者均只能复用设计和部分实现。

### 2.4 当前设备接口与wire字段：有字段不等于有完整语义

以 [remote_du_protocol.h](aiv_urma/remote_du_protocol.h)、
[Session](host_offload/remote_du_session.h) 为准。这里R是session容量，B是当前batch，
L是payload层数，C是sourceCapacity，S是HBM slot预算，G是网络组数。

| 字段/参数 | 当前实际含义与状态 | 框架侧对应物/尚缺部分 |
| --- | --- | --- |
| `Init.version/requests/layers/sourceCapacity/slots/tailTokens/batch/seed` | 已实现fixture建链，version=3、tailTokens=256；C为分配容量 | 框架有请求/层/预算等配置，但没有据此OPEN远端存储的实现；seed仅生成测试KV |
| 建链 `owners: CPU INT32[L,R,S]` | 已实现：初始化Pool DU；不是传到NPU的owners表 | 框架本地有驻留状态；cold/warm attach如何转换仍需适配 |
| Torch `req_pool_entries: INT32[B]` | 已实现：session-local row | 框架 `resident_pool_indices` 可提供语义来源，不是storage handle |
| wire `Descriptor.requestHandle: UINT64` | **已实现但名实不同**：固定row+1；Session直接减1作数组索引 | 拟议CREATE返回的全局handle必须留在图外binding |
| wire `kvVersion: UINT64` | **字段存在、真实版本语义未实现**：LISSend写1，当前DU不查询manifest | PUBLISH/REFRESH返回版本尚未实现；不能当成版本校验已完成 |
| `candidate_lens: INT32[B]` | 连续向量已实现；当前LISSend要求每请求等于C | 框架有动态candidate_lens和本地durable长度；绑定远端真实长度待适配 |
| `tailBegin/committedTokens/queryLengths[4]/validTopk[4]` | wire存在；当前分别由C、C+256、C+257+q、2048构造；DU未用其实现真实长度边界 | 框架有accepted/可见长度信息，但不会自动变成当前wire的动态值 |
| `actual_seq_lengths_query: INT32[B]` | 已实现TND累计行数，MTP3为4、8、…；拆分调用重新从4累计 | 框架已有累计query长度；不能与逻辑token可见长度混用 |
| LIS `block_table: INT32[B,C/128]` | 已实现Indexer寻址；**不是KV远端目录** | 框架Indexer block table可适配，Indexer仍留HBM |
| LIS可选 `dram_block_table` | **仅占位**，wrapper明确只允许None | 框架本地DRAM表不能直接传入；远端权威目录在Store |
| `mirror: INT32[R,C]`、`attention_slots: INT32[4B,1,2308]` | 已实现token→slot以及hit slot/负数miss token编码 | 框架本地cache_slots/selection输出语义相关，但布局和生命周期不是即插即用 |
| `generation: INT64[G]`、`ticket: INT64[G,2]` | 已实现私有Torch ABI与发送/消费依赖 | 拟由框架remote backend管理；不是模型业务参数，也不是manifest版本 |
| wire `layer/group/generation` | 已实现payload层、至多16请求一组、连接内代次 | wire group是G0/G1网络分组，**不是GLM selection group** |
| `Install{token,slot,victim_token}`、query routes、payload | 已实现v3，每条record 12B，payload每条656B；victim当前在Gather读取owners | 本地shared结果复用不能代替远端不可变InstallPlan |
| `Response.generation/status/missCount/routeCount/routesOffset/metadataBytes` | 已实现回包布局、计数与状态；duNs/gatherNs为可选诊断字段 | 不是PublishedBatch/BoundBatch，也不含存储发布水位 |
| completion、`appliedGeneration`、APPLIED节点 | 已实现每轮回包完成与安装/消费确认；completion与APPLIED不同 | 不能与PUT_DONE、manifest发布ACK、PD接收完成通知互换 |

当前 `Session::Start()` 信任fixture命令，不能声称已经实现“未绑定/越界row拒绝”控制。
第3.1节的拒绝条件属于新增共享模式必须实现的入口检查，不是现有热路径的已交付能力。

### 2.5 拟议控制接口：两端实现责任

**以下名称目前均为拟议接口，不是可以直接调用的已注册API。** 相近的本地方法、
旧文档里的 `remote_pool_*` 名称，或AIV TopK echo建链均不构成这些接口的实现。

| 接口/关键参数 | Store/DU端需要实现 | 框架/客户端需要实现 |
| --- | --- | --- |
| `open_remote_store(endpoint, layout, producer_shard_id)` | 布局/required shards校验、存储实例身份、上传shard约束 | 配置解析、连接封装；TP rank不能偷偷变成另一个request |
| `create_request(namespace, request_id, token_capacity)` | 身份目录、幂等CREATE、非负INT64 handle | TP leader创建并广播；保存request→handle，namespace区分运行实例/DP |
| `put_blocks(region_id,dst_block_ids,block_bytes)` | 通用块传输、范围/完成ACK | 传输binding；不同于现有本地reserve_blocks |
| `put_packed_pages(layer_id,handles,logical_block_ids,packed_pages)` | 分配DRAM页、按layer/shard放置、记录写完状态 | 批量构造CPU字节；完整签名/shape见7.2 |
| `dump_packed_pages(...)` | 复用PUT服务，不需要另建DU逻辑 | 等HBM producer、按源块提取、不做FP8数值cast；现有dump规划可复用 |
| `publish_requests(handles,full_blocks) → PublishedBatch` | 检查全部required layers/shards连续完成，发布不可变版本 | TP上传结果汇合；保存published，不提前修改bound |
| `bind_requests(rows,handles,versions) → BoundBatch` | 从Store查询指定manifest，建pageBases和cold DU | 绑定稳定row、核对返回顺序/handle/版本/前缀 |
| `refresh_requests(rows,versions) → BoundBatch` | 静止点增量安装并向worker发布；不清空residency | 等forward/共享计划完成，全TP成功后更新bound |

新字段归属也需分开：

- `layout/required_shards/producer_shard_id`：存储兼容与写入域；当前fixture没有这份合同。
- `store_identity/request_handle/manifest_version`：存储身份；框架保留确认副本，不持有远端页表权威副本。
- `planned/published/bound_full_blocks`：拟议三段水位；当前本地 `durable_full_block_counts` 不能同时充当三者。
- `layer_to_selection_group/plan_generation`：DU session与共享计划；不是Store物理布局维度。
- `request_meta: INT32[B,6]`：第9节拟议框架输入，当前LISSend没有该参数；不能直接传给现有schema。
- `PublishedBatch/BoundBatch`：新控制返回结构；不是现有Response，也不是Torch图内算子输出。

### 2.6 当前可以测什么，哪些不能宣称通过

- [x] 入口存在：真实LISSend→fixture Pool DU/Get→CopySFA/Consume，含generation和安装校验。
- [x] 框架实现存在：本地DRAM dump、稳定row、full/shared选择复用、普通PD connector。
- [ ] 新Store真实PUT、PUBLISH、BIND、REFRESH及共享backing闭环。
- [ ] 同一个推理worker上传真实prefill后，用Pool连续decode。
- [ ] GLM5.2远端共享计划、真实长度、TP heads、目标图模式联调。
- [ ] 连续SQ/CQ回收、层级回包槽复用、预热隔离、EOS及异常退出。
- [ ] 跨P/D请求交接，Indexer/tail搬运，TP bound确认与源页安全回收。

特别区分“远端数据可读”和“attention历史/本地tail分界”。第6/9节的D转换须与框架
`_refresh_candidate_lens()` 的实际规则联调：当前fixture固定tail=256，而框架按durable
前缀及逐query可见长度组织tail；如果目标要求保留固定dense窗口，不能仅因新页bound就
立即缩短窗口或释放其HBM副本。这是语义验收项，不是已由PUBLISH实现的功能。

## 3. 四种身份，不要混淆

| 身份 | 范围 | 用途 |
| --- | --- | --- |
| `producer_namespace + request_id` | 跨 P/D 的请求交接 | 区分不同生产者的请求 |
| `request_handle` | 存储服务内唯一 | 定位远端请求数据与 manifest |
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
存储绑定：bindings[request_row] → storage request_handle / manifest version
远端页：  storage handle → payload layer / shard / logical page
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
payload层/transfer generation；同一slot跨次使用的generation不可相同。manifest version
是远端目录版本，ordering ticket是图依赖载体，也都不是上述generation的替代品。
连接内计数单调递增，warmup与正式请求之间不清零；计数空间耗尽前停止并安全关闭session，
不在活跃连接中做整数回绕。slot取模复用不等于generation可以重复。

## 4. 状态归属

| 状态 | 权威所有者 | 是否跨 D 共享 |
| --- | --- | --- |
| 已发布历史 KV 字节 | PUT/存储服务 | 可以读取同一 backing |
| 请求远端 DRAM block table | PUT/存储服务 | 通过版本化发布描述共享 |
| published 历史前缀 | PUT/存储服务，框架保留已确认副本 | 随请求交接 |
| bound 历史前缀及manifest版本 | 对应 DU session，框架保留确认副本 | 各消费者分别安装 |
| DU token→slot、slot→token、victim/free | 对应 D 的 DU 服务 | 不共享 |
| NPU mirror | 对应 D、selection group | 不跨 D 共享 |
| Indexer block table/cache | 框架/NPU | 不因 KV 卸载而移入 Pool |
| command/reply/completion、SQ/CQ、generation/APPLIED | 对应连接 | 不共享 |

**PUT 完成只证明数据与页记录写完；PUBLISH 才确认可读版本，BIND/REFRESH 才确认目标
DU 已安装该版本。以上任何一步都不证明 NPU 已安装 KV。**
PUT/PUBLISH 不修改 DU residency、NPU mirror 或 APPLIED。

## 5. 进程与共享内存：首验部署与扩展

首个整网闭环使用一个TP2 replica、两个DU endpoint以及独立PUT入口。目标DP4 × TP2
扩展为八个单连接DU/Get进程，各自固定服务一个worker endpoint：

```text
DU端口19090 → D0
DU端口19091 → D1
...
DU端口19097 → D7

PUT入口 → 独立控制/数据上传处理，不替换以上 active session
```

以上端口仅示意。DP 与 NPU 不一定一一对应：若有 TP，endpoint 仍需按实际 worker/shard
配置；同一个 DP 内的 TP ranks 不能按“不同请求”处理。

### 5.1 backing

同一内存池服务器上的进程可映射同一个文件，例如 `/dev/shm/remote_kv_pool`。

- 共享同一 backing/offset 空间，不要求各进程映射到同一虚拟地址。
- 不同机器的同名 `/dev/shm` 文件不是同一份内存。
- 共享记录使用 `region_id + offset`，不能存某个进程的裸 CPU VA/GVA。
- 每个 DU 服务将需要访问的区域映射到本地，通过本地基址解析页地址。
- 首版单 PUT writer，或每个 writer 独占分配区；不实现全局并发 allocator。
- 发布后的页只读；固定请求测试结束前不回收、不覆盖。
- backing 的创建、定尺寸、删除由统一生命周期管理，子进程不能各自 truncate/unlink。
- 容量、NUMA 放置、内存驻留和 URMA 注册要分别核对，不能把 mmap 等同于 DMA 注册。

### 5.2 Get 不必注册整个共享 backing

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
    manifest_version
    published_full_blocks
    dram_block_table[payload_layer][shard][logical_page]
        → region_id + offset
```

布局仍为 Layer-first，逻辑管理单位仍为 page。
当前 C8 契约为128 token/page、656B/token，每页每层83,968B，即82KiB。

页条目至少区分：未完成写入、数据已完成、被某个 manifest 版本发布。
分配了地址不等于可读；已完成的个别页也不意味着连续前缀可以直接越过缺页。

首版每请求采用所有相关 payload layers/shards 都就绪的共同前缀，不做逐层不同 D 的调度。
这里的“published/durable”表示远端 DRAM 可读，不承诺掉电持久化。

框架区分三个水位，均以完整 page 数记录：

| 水位 | 含义 | 推进时机 |
| --- | --- | --- |
| planned | 本轮准备上传到的前缀 | dump plan 生成 |
| published | 存储服务已发布的连续前缀 | PUBLISH 成功 |
| bound | 当前 DU 已安装、可供本次 Get 使用的前缀 | BIND/REFRESH 成功 |

设备 metadata 的 `D = bound_full_blocks * 128`，不直接取存储服务最新 published 值。
同一个请求的 TP workers 采用共同已安装前缀；一方 REFRESH 失败，不得让另一方单独推进 D。

### 6.1 固定宽度类型与无效值

双方 ABI 不使用 `size_t`、裸指针、C++ `bool` 或自然布局枚举。以下是**逻辑 C++ 合同**；
控制 wire 仍须逐字段编码为小端并显式对齐，不能直接 `send(sizeof(struct))`：

```cpp
using StoreId = uint64_t;          // 存储进程实例；重启后必须变化
using SessionId = uint64_t;        // 一个NPU endpoint与DU服务的连接
using RequestHandle = uint64_t;    // Store内全局请求身份
using ManifestVersion = uint64_t;  // 已发布远端页目录版本，0无效
using OperationId = uint64_t;      // 图外控制命令幂等/诊断身份
using Generation = uint64_t;       // 图内传输代次，0无效
using PlanGeneration = uint64_t;   // shared selection计划代次，0无效

using RegionId = uint32_t;         // 连接内注册内存身份，0无效
using RequestRow = int32_t;        // 某个session内稳定紧凑行，-1无效
using LogicalPage = int32_t;       // 请求内逻辑页号，-1无效
using PoolBlockId = uint32_t;      // Pool物理块号，0为空块
using PayloadLayer = uint32_t;     // KV payload层，不等于selection group
using SelectionGroup = uint32_t;   // Indexer选择状态组
using ShardId = uint32_t;          // TP/存储shard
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
    uint32_t selection_groups;
    uint32_t tp_size;
    uint32_t required_shards;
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

// 图外或图内PUT最终都收敛为同一页描述。
struct PutPageDesc {
    RequestHandle request;
    LogicalPage logical_page;
    PayloadLayer payload_layer;
    ShardId shard;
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
| `num_computed_tokens`、accepted长度 | `INT32[N]` | committed/visible边界 | MTP draft不能推进published |
| `_prepare_dump_plan()` 的逻辑块号 | `LogicalPage` / CPU或NPU `INT32[N]` | PUT页身份 | 不把HBM block id传成逻辑页 |
| resident block table中的源物理块 | NPU `INT32[N]` | PUT源地址解析 | 仅客户端有效，Pool不保存 |
| `packed_kv` layer view | NPU byte storage `[P,128,1,656]` | PUT的URMA READ源、CopySFA目标 | Indexer cache不进入该Store |
| `actual_seq_lengths_query` | NPU `INT32[B]` | MTP3 TND边界 | 不等于候选长度 |
| bound/committed/四路visible长度 | NPU `INT32[B,6]` | LIS/DU真实长度 | 不直接使用Pool最新published |
| Indexer TopK | NPU `INT32[4B,2048]`，与发送命令共用HBM区 | 远端DU输入 | 不携带远端GVA |

`request_id` 在 vLLM 中可能是字符串，因此 `RequestKey` 的生成规则必须在框架适配层冻结；
首版可由控制面分配单调 `request_id` 并保存字符串映射，不依赖有碰撞风险的临时哈希。

### 6.3 Pool提供给vLLM的身份、状态和数据

Pool 是远端块分配、manifest 与每个 D session 的 DU residency 权威，返回以下对象：

```cpp
struct CreatedRequest {
    RequestHandle request;
    uint32_t token_capacity;
    uint32_t reserved;
};

struct PublishedRequest {
    RequestHandle request;
    ManifestVersion version;
    uint32_t published_full_pages;
    uint32_t reserved;
};

struct BoundRequest {
    RequestRow row;
    uint32_t reserved0;
    RequestHandle request;
    ManifestVersion version;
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

// 请求可以一边保留旧published版本，一边写下一批页，因此写入/发布不能放进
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
    kPublished = 4,
    kReclaimable = 5,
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
`{request, version, payload_layer, shard, logical_page, region_id, offset, state}`；框架只保存
`request/version/full_pages` 的确认副本，不接收 `region_id/offset/GVA`。DU reply 继续沿用当前
`InstallRecord + routes + payload[M,656]`；`routes` 为 `uint32_t`，高位为 install bit，低位为
本组 record ordinal。Pool 不向框架暴露 CPU VA、pageBases、owners 或 free-list。
`RegisteredRegion` 是连接初始化返回的稳定身份：PUT源HBM通常只有`kPoolRead`，
reply/completion/staging通常只有`kPoolWrite`。GVA只存在于客户端runtime与Pool transport内部，
控制协议和Torch schema只引用`RegionId+offset`。

三条生命周期彼此正交：

```text
请求：   OPEN ─────────────→ DRAINING → CLOSED
页：     FREE → RESERVED → WRITING → READY → PUBLISHED → RECLAIMABLE
DU绑定： EMPTY → BOUND ────→ DRAINING → CLOSED
```

- `PUT_DONE` 只把页推进到READY；`PUBLISH`原子产生新manifest并把目标连续前缀变为PUBLISHED。
- 请求保持OPEN时可以继续为下一版本写新页，旧manifest仍可被DU读取。
- `BIND/REFRESH`只改变某个session的binding，不改变页生命周期；多个D可绑定同一manifest。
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
    uint32_t region_id;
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
    virtual PackedArenaView AddPackedLayer(const at::Tensor& hbm_layer) = 0;
    virtual void ReservePages(/* request rows + logical pages */) = 0;
    virtual void SubmitDump(/* HBM source blocks + reserved pages */) = 0;
    virtual void Publish(/* confirmed page watermark */) = 0;
};
```

本地实现的 `logical_tensor` 是真实 swapped-memory arena，`SubmitDump` 调用现有
`kv_cache_full_block_dump_c8`。远端页目录由 Pool 持有。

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

首版至少要求 `kPutCpuBytes | kSelectGet | kPackedC8_656`；异步PUT只有在
`kPutPullUrma`存在时启用；GLM5.2 shared层只有在`kFetchShared`存在时启用，否则框架按层重做
SELECT_GET或直接拒绝目标配置。建议最小接口为：

```cpp
class RemoteKvStore {
public:
    OpenStoreResult Open(const std::string& endpoint, const StoreLayout&, ShardId);
    std::vector<CreatedRequest> Create(c10::ArrayRef<CreateRequestSpec>);
    void PutPages(c10::ArrayRef<PutPageDesc>, const uint8_t* packed_bytes);
    std::vector<PublishedRequest> Publish(
        c10::ArrayRef<RequestHandle>, c10::ArrayRef<uint32_t> full_pages);
    void CloseRequests(c10::ArrayRef<RequestHandle>);
};

struct BindRequestSpec {
    RequestRow row;
    uint32_t reserved;
    RequestHandle request;
    ManifestVersion version;
};

struct RefreshRequestSpec {
    RequestRow row;
    uint32_t reserved;
    ManifestVersion version;
};

struct DuSessionConfig {
    uint32_t max_rows;
    uint32_t max_slots;
    uint32_t max_groups;
    uint32_t shard;
    // layer_to_selection_group是初始化时一次性CPU INT32[payload_layers]。
};

class RemoteDuSession {
public:
    SessionId Connect(StoreId, const DuSessionConfig&);
    std::vector<BoundRequest> Bind(c10::ArrayRef<BindRequestSpec>);
    std::vector<BoundRequest> Refresh(c10::ArrayRef<RefreshRequestSpec>);
    void DrainRows(c10::ArrayRef<RequestRow>);
    void Close();
};
```

Python binding 可用 `Tensor` tuple 避免逐对象开销：CREATE 输入
`INT64[N,2]+INT32[N]`，返回 `INT64[N]+INT32[N]`；PUBLISH/BIND/REFRESH 的精确列布局
沿用7.3/7.4。字符串 endpoint、Channel、jetty、EID只在 `Open/Connect` 出现。

### 7.1 初始化存储与创建请求

```python
store = open_remote_store(
    endpoint,
    layout,              # 描述全部 required shards，而不只是当前 rank
    producer_shard_id,    # 本上传连接绑定的 shard
)

request_handle = store.create_request(
    producer_namespace,
    request_id,
    token_capacity,
)
```

layout 包含 packed format、page tokens、token bytes、payload layer 数和 shard 描述。
`layer_to_selection_group: CPU INT32[L]` 移至 DU session 初始化；普通存储服务不依赖
selection 算法，也不以 group 作为 KV 物理存储维度。
协议使用 uint64 handle；首版分配在非负 INT64 范围，便于 Torch CPU Tensor 承载。
模型名称只用于诊断，能力和布局才是兼容契约。

CREATE_REQUEST 的身份键为 `(producer_namespace, request_id)`。重复创建时，layout 与
token_capacity 一致则返回同一 handle，不一致则报错；这不意味着 PUT/PUBLISH 已实现自动重试。
首版不允许两个 writer 同时写同一 request/layer/shard/page。

### 7.1.1 TP2协调与DP4扩展

- namespace 区分运行实例和 DP replica，不包含 TP rank；不同 TP rank 共同生产一个请求。
- TP leader 创建一次 request handle，并在本 TP 组广播。
- 两个 rank 的上传连接分别绑定 shard_id，写同一个 handle 的不同 shard。
- layout 明确 required shards；首版即使某些 KV 是复制数据，也按 shard 分开存储，不隐式去重。
- 各 rank 上传完本轮相关层后，交换成功/失败状态；全部成功才由 leader 执行 PUBLISH。
- leader 广播发布结果，各 rank 的 DU session 分别 BIND/REFRESH，确认全部完成后才能执行 target。
- 所有控制协调位于图外；发生错误时全组结束测试，不允许仅一个 rank 提前退出而让其他 rank 无界等待。

DP replicas 之间独立协调，不能把八个 worker 当成八个独立请求生产者。
单replica首验也遵守同一TP合同；减少DP数量不等于省略shard一致性与错误协调。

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
首版同步 TCP 上传；成功返回表示对应数据与页记录已写完，源可供本次传输后复用。
不自动推进请求 published 前缀，也不修改 DU/HBM residency。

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
后续可替换底层为 pool 发起 URMA READ，不要求改变发布和请求绑定语义。

### 7.2.1 可复用 PUT 层

请求级 packed API 下保留通用块写入接口，不复制另一套传输与 ACK 实现：

```python
put_blocks(
    region_id,
    dst_block_ids,  # CPU INT32[N]
    block_bytes,    # CPU UINT8[N,block_size_bytes]，contiguous
) -> None
```

region 由 store/传输对象管理，块大小来自 region 描述符；KV 包装解析请求与逻辑页后调用它。
该层不依赖 TopK、MTP、DU 或固定 656B，便于后续其他用途复用。
首版不要求对框架开放动态 allocator；KV 已发布页保持只读，普通 region 仅允许无读者时串行覆盖。

### 7.3 发布请求版本

```python
published = store.publish_requests(
    request_handles,         # CPU INT64[N]
    published_full_blocks,   # CPU INT32[N]
)
```

返回 `PublishedBatch`，各列均为连续 CPU Tensor，顺序与输入一致：

```text
request_handles:       INT64[N]
manifest_versions:     INT64[N]
published_full_blocks: INT32[N]
```

这里 N 是本次控制操作的请求数，不是固定 session 容量 R。
full_blocks 始终以 page 为单位，只有生成设备 metadata 时转换为 token 数。
服务端确认所需 layers/shards 的连续页均完成后才成功。
失败不能推进框架的 published 水位；首版中断后结束测试，不自动重试或回滚整批数据。
该结果只推进 published 副本，尚不能推进 bound 或设备 D。

### 7.4 D 绑定与增量刷新

```python
bound = du_session.bind_requests(
    request_rows,       # CPU INT32[N]，D已有稳定row
    request_handles,    # CPU INT64[N]
    manifest_versions,  # CPU INT64[N]
)

bound = du_session.refresh_requests(
    request_rows,       # CPU INT32[N]
    manifest_versions,  # CPU INT64[N]
)
```

两者返回 `BoundBatch`，顺序与输入一致：

```text
request_rows:          INT32[N]
request_handles:       INT64[N]
manifest_versions:     INT64[N]
published_full_blocks: INT32[N]
```

返回值表示该 DU 实际安装的版本与前缀，不是服务端“最新可用版本”的提示。
框架核对 handle、版本和前缀；TP 组全部确认后才更新共同 bound 水位和设备 D。

- bind：建立请求存储映射，初始化本 D 的 cold DU。
- refresh：decode 新满块发布后加载页表增量，不能重置已有 DU residency。
- session 初始化时绑定 `store_identity/PUT控制地址` 和消费 shard，供解析 manifest；不逐次重复传递。
- 首版限定有限请求集合，不复用row、不跨D迁移；支持集合内请求结束、active batch缩小/重排。
  请求结束先停发、排空并逻辑解绑，row与存储可保留到作业退出统一回收，详见11.3.8。
- warm attach 如有需要，必须显式声明 D 已实际安装的 token→slot，不能使用 P 的 slot 快照。

远端字节可以从任意 PUT writer 的分区读取；绑定关系与最终由哪个 D 消费无关。

### 7.5 manifest 与 REFRESH 同步边界

首版固定由 **DU 控制线程向存储服务查询指定版本的 manifest**，框架只转交 handle/version，
不携带或维护 region/offset 页表。返回不可变快照，或带明确起始/目标版本的追加页增量。
存储服务是目录唯一权威；已发布页地址不变，首版不回收旧版本仍引用的数据。

`store_identity` 包含存储实例标识，不能仅用 endpoint 字符串。相同端口重启出新存储实例时，
必须拒绝旧 handle/version，不能误绑定到新数据。

BIND/REFRESH 只在 session 静止点执行：当前 target forward/selection groups 已结束，
无在途 DU/gather、URMA 回包源使用和未完成的 NPU 消费。
DU 安装本地页表、版本和前缀，并向 worker 建立内存可见性后才返回 ACK。
不同 socket、共享 mmap 或数据页只读均不自动提供这个同步边界。
不在一个 shared group 消费到一半时刷新 binding；失败不继续下一次 replay。

### 7.6 请求关闭与作业关闭的控制合同

首版仍需请求停发/解绑及session关闭的完成语义，具体API名称和wire编码待冻结：

- 框架先停止该请求的新SELECT/FETCH/PUT，等待本地消费者与远端在途任务排空。
- DU确认无活跃计划、gather和回包源DMA后，将binding标为不可再接单；不立即复用row。
- 请求页可延迟到本作业所有session关闭后统一回收，不实现在线prefix缓存淘汰。
- 最后一个请求没有新TopK可捎带确认，因此须有图外最终消费确认/drain路径，不能只依赖
  “下一次LISSend携带上一轮成功generation”。确认必须依据设备实际成功结果。
- 关闭失败不释放可能仍被DMA访问的内存；异常退出见11.3.10。关闭控制不允许踢掉其他session。

上述是必需行为，不表示当前fixture close已实现请求级解绑或shared-plan关闭。

### 7.7 CopySFA 等待、安装并计算

当前schema可继续使用：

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
    Tensor(e!) softmax_max,
    Tensor(f!) softmax_sum,
    Tensor(g!) status               // NPU INT64[B,4]
) -> ()
```

`status[row]`四列固定为
`{generation, error_code, installed_misses, consumed_payload_bytes}`；错误行不能推进消费确认。

CopySFA通过隐藏runtime解析reply/completion；`packed_kv/mirror/status`为caller-owned。
它完成miss HBM安装、mirror提交与SFA后，status才可支持下一次LISSend确认消费。是否保留独立
APPLIED节点属于图依赖实现选择，不改变Pool的消费确认语义。

### 7.8 能力接口与已有实现复用表

| 目标能力 | 对框架的入口 | 复用内容 | 尚缺实现 |
| --- | --- | --- | --- |
| 本地DRAM PUT | 现有dump wrapper | dump plan、block reserve、swapped arena、C8 dump算子 | 无 |
| 远端同步PUT | 图外`put_packed_pages` | 同一dump jobs与水位 | Store页目录、数据上传、ACK |
| PUBLISH/BIND/REFRESH | 图外C++/pybind | stable row、durable/bound水位 | request manifest与多session控制 |
| shared Get | `pool_fetch_shared` | 当前records/routes/payload | immutable plan缓存、layer消费计数 |
| Consume+SFA | `copy_sfa_mtp_c8_out` | 当前隐藏reply、安装、mirror、SFA | TP1/TP2 heads与shared最终提交联调 |
| close/drain | 图外session方法 | 当前连接close骨架 | 请求级停发、最终确认、资源安全复用 |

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
| OPEN_STORE | layout、producer shard | 布局、分片和存储实例匹配 |
| CREATE_REQUEST | namespace、request ID、容量 | 分配全局存储handle |
| PUT_PAGES | layer、请求/逻辑页描述符、数据 | 数据与页记录已完成 |
| PUBLISH_REQUESTS | handle、目标前缀 | 新manifest版本可读 |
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

逻辑描述符12B/页，另有公共header与明确的对齐。shard在存储连接初始化时绑定。
跨 P/D 的 TP/layout 不匹配首版拒绝，不在此接口隐式重分片。

BIND/REFRESH 由目标 DU 控制入口处理，在图外向 PUT 服务获取指定版本的 manifest 快照/增量。
框架不转交整张 manifest；查询不进入每层/每 token 热路径。具体编码待共同协议头冻结。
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

图内不传字符串request ID、manifest全表、PUT endpoint、Channel/jetty或注册arena。
模型/attention 调用契约不暴露 generation/ticket，也不负责分配它们。
remote backend 持有 session、generation 与 ticket；私有 Torch/ACLNN ABI 暂时保留显式
ticket 及真实 mutable 注解，以保留发送错误检查和图依赖。
外部 command/reply/completion 地址仍由 runtime 隐藏持有；从模型接口隐藏 ticket 不等于
删除底层同步机制。原生 FULL graph 继续在受控的 mla_forward 边界内捕获设备调用。

真实框架入口需要区分容量与有效长度，拟议普通NPU metadata：

```text
request_meta: INT32[B,6]
    [bound_history_tokens D,
     committed_kv_tokens A,
     visible_tokens_q0, visible_tokens_q1, visible_tokens_q2, visible_tokens_q3]
```

- D：当前 DU 已安装版本中的已发布前缀；历史 TopK 候选为 `[0,D)`，不取最新 published 值。
- A：已接受且确实生成了 KV 的长度，不是所有已采样token的数量。
- Vq：本 query 的因果可见边界；本地 tail 为 `[D,Vq)`。
- 本地必须持有完整 tail；发布滞后不能靠缩小候选范围静默丢弃数据。

该metadata与框架已有bookkeeping衔接，在replay前刷新，不在算子内读取CPU状态。

`request_meta[:,0]` 虽然形状为 `[B]`，通常 stride=6，不满足当前 LISSend 对连续候选向量的要求。
拟议框架入口原生解析 `[B,6]`；vendor QLI 如仍需要连续 `[B]`，由 backend 准备固定 scratch。
不能将非连续列按紧凑数组寻址，也不在每层隐式重复分配 contiguous 副本。
actual_q 仍单独表示 TND 累计 query 行数，与四个 visible_tokens 字段不同。

主要Tensor目标形状：

| Tensor | dtype / shape |
| --- | --- |
| LIS query | FP8 `[4B,H_idx,128]` |
| CopySFA query | BF16 `[4B,H_attn,576]` |
| packed KV | FP8 byte storage `[P,128,1,656]` |
| mirror | INT32 `[R,C]`，每selection group独立 |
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
SELECT_GET：request_row + selection_group + plan_generation
            + payload_layer + generation + TopK

FETCH_SHARED：request_row + selection_group + plan_generation
              + payload_layer + generation
```

请求身份回答“读谁的数据”；plan身份回答“本轮用哪些token/slot”。二者不能合并。

创建计划时固定 session、row→storage handle、manifest_version、selection_group 和
plan_generation。后续 FETCH_SHARED 必须使用同一 binding/版本；组内不允许 REFRESH。

回包保留：

```text
records[M] = {token, destination_slot, victim_token}
routes[q][j] = ordinal | install_bit
payload[M][656]
```

每层安装自己的KV；共享group最后一个成功消费者提交共享mirror并完成group APPLIED。
PUT/PUBLISH不提交该计划；NPU owners不重新引入。

### 10.1 victim 与 routes 必须是计划快照

当前独立 DU 在 gather 阶段从 `state.owners()[destination_slot]` 读取 victim。
共享计划不能在 CPU 索引已提交后，为 follower 再从更新后的 owners 重建 victim。
首次 DU 确定安装计划时，即保存以下不可变内容：

```text
InstallPlan:
    token / destination_slot / victim_token
    per-query routes
```

所有 payload 层复用完全相同的 records/routes，仅重新 gather 本层的 656B payload。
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

独立APPLIED算子不是固定架构要求：可评估让下一次LISSend直接读取成功status中的generation，
减少status→applied复制。但必须保持完整消费者→下一次读取的图依赖、错误不确认、status复用保护；
不能缓存普通GraphEx Tensor的裸地址代替受控输入。shared场景需锁存各层错误并检查完整消费，
最后一层status=0不能覆盖前层失败。最终请求结束没有下一次发送时，仍需7.6的显式收尾路径。
本文的“group APPLIED”指完成语义，不要求一定由名为APPLIED的独立算子实现。

### 10.3 shared层预取的范围

首版按层FETCH_SHARED确保正确，再实验有界的下一层预取；不默认一次推回全部shared层。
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
| `do_remote_prefill/do_remote_decode` | 请求由哪侧提供prefill/后续decode的路由意图 | 不表示PUT/PUBLISH/BIND已经完成 |
| `last_token_id` | P侧返回的token衔接信息 | 不能替代committed KV长度、manifest版本或bound水位 |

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
→ leader PUBLISH，广播manifest版本/前缀
→ 请求路由层把store identity + handle + version交给目标D
→ D各worker的固定Pool端口BIND到本地request row，核对BoundBatch
→ 目标TP组确认全部绑定完成，更新共同bound前缀
→ Indexer cache及本地dense tail到达D
→ D开始LISSend/DU/Get/CopySFA
```

Indexer cache和未发布tail的P→D交接仍需实现；共享普通KV不能代替它们。
PUT_DONE也不能单独授权释放仍被本地消费者使用的HBM源页。

### 11.2 Decode增量上传

```text
确认accepted且已产生KV的新增满块
→ 等待当前forward和共享计划完成，在parity tail覆盖前保护源页
→ 各TP rank PUT本shard相关层，交换成功/失败状态
→ leader PUBLISH共同前缀，广播PublishedBatch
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
入场时published/bound为0；HBM prefill块不自动等于稀疏slot residency。

```text
原生prefill/chunked prefill产生真实KV
→ 等对应producer stream完成
→ 规划已接受且已计算的完整历史页
→ PUT各层/shard字节
→ TP汇合成功后PUBLISH
→ DU BIND/REFRESH指定版本，全TP确认bound
→ 返回允许源页回收/覆盖的调度结果
```

这里需保护的是被释放或覆盖的历史页，不是强制每个prefill chunk都上传所有KV。
prefill仍需使用的历史不得提前从HBM删除；部分页保留本地。packed上传只做byte view，
不能把FP8数值cast成UINT8。同步PUT中用到的CPU暂存也必须存活到传输完成。

除第6节planned/published/bound页数外，框架维护真实accepted-and-computed token前缀A：

```text
128 × bound_full_blocks ≤ 128 × published_full_blocks ≤ A
planned_full_blocks ≤ floor(A / 128)
```

A不是已采样/已输出token数，也不是本轮验算过的所有draft token数。
规划成功不等于数据完成；`_prepare_dump_plan()`的本地reserve/durable提交要在远端路径拆开。
发布后仍属于dense tail的页继续留HBM；bound水位不能单独决定attention窗口和释放时机。

#### 11.3.5 dense→sparse状态转换

首次sparse前核对：将移出HBM的历史已bound，下一步所需tail完整，Indexer有效，
HBM slot物理页表建立，Pool DU与mirror一致，旧dense消费者已经结束。
首版cold attach将DU/mirror初始化为空，不继承prefill的物理块号；warm attach必须额外
证明每个slot的数据、CPU映射和NPU mirror完全一致。

冷启动的union miss可能接近四路TopK的全部union，应正常完成Get/安装，并单列cold-start指标。
不能只跑400 miss的预置fixture，就认为真实prefill→首次sparse已经通过。

#### 11.3.6 一个MTP step

1. **提交上一轮接受结果。** 沿用框架target/rejection/proposer顺序，确定哪些token被接受、
   哪些KV已经计算、哪些请求结束；不是简单地A加4。
2. **上传即将失去本地副本的满页。** 从现有dump计划取得源物理页，保护parity tail，
   等前轮设备工作结束后PUT/PUBLISH/REFRESH；全TP成功才推进共同bound。
3. **刷新普通metadata。** active rows、真实D/A/Vq、实际query长度、block table、
   plan/transfer generation与ticket在图外准备；不在每层插入D2H/TCP。
4. **执行target full/shared层。** full发SELECT_GET创建一次计划；shared发FETCH_SHARED，
   各层读取自己的payload并由CopySFA安装/计算。只有组完整成功才提交共享mirror/消费确认。
5. **采样并更新请求状态。** 使用真实模型输出执行原有接受判定；结果供下一step的第1项使用。

被拒绝的draft按框架本地cache规则作废，不发布到不可变历史，因此不需要对远端已发布页
做回滚。若PUT尚未完成，下一replay必须等，不得覆盖源tail。首版允许同步阻塞，但计入整网时延。
短请求、实际不足四路query与图padding必须有明确适配；无效行不发送命令、不更新真实row，
不能将当前固定4query/固定候选长度接口直接当成已经支持这些边界。

#### 11.3.7 计划、层级传输和槽的复用

组内顺序见第10节。生命周期示意：

```text
SELECT_GET → 不可变plan → full层Get/Consume → shared层Get/Consume → 组确认
                          │                   │
                          └─各层独立归还reply槽─┘
plan保留到所有取数/消费结束；不随某个reply槽回收而销毁
```

| 资源 | 写入/读取者 | 可复用条件 |
| --- | --- | --- |
| command源槽 | LIS/AIV写，NIC读 | 本次发送源已不再被NIC读取；设备端依赖也已结束 |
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
- 已部分成功的PUT可以留下未发布页；不推进published/bound，不在首版自动重试或恢复。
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
远端：row→handle → 批量dump/PUT → PUBLISH → REFRESH → 提交bound水位
```

远端不分配占位的本地 DRAM block ID。prefill 返回 scheduler、释放源页前完成上传；
decode 的同步 PUT/refresh 在下一次 model forward/replay 前完成，不放进逐层捕获区。

## 13. 交付步骤与验收

### 13.1 分阶段交付

按下面顺序交付；共享存储单测不等于整网生命周期已完成。

| 阶段 | 范围 | 完成标准 |
| --- | --- | --- |
| P0 合同与容量 | layout、请求/session身份、真实长度、所有权与关闭合同 | 明确能力、容量上限和错误行为，不静默裁剪 |
| P1 真实Store | PUT/PUBLISH/BIND/REFRESH、shared backing | 非连续页、多请求/层的完整656B真实Get与安装校验 |
| P2 连续运行底座 | SQ/CQ回收、层级credit、预热隔离、EOS/失败drain | 多次ring复用，无覆盖、资源泄露或挂死 |
| P3 GLM5.2 eager | 单TP2、实际64 heads、shared plan、真实prefill和MTP decode | 不同长度请求跨满页边界、EOS和接受/拒绝正确 |
| P4 图与性能 | GraphEx bucket、连续replay、可选提前FETCH/异步PUT | 地址/流依赖正确，同口径完整step及吞吐对照 |
| P5 扩展 | DP4 × TP2、多消费endpoint、PD | 分别验收shard协调、交接、Indexer/tail与源页回收 |

待交付项：

- [ ] 固定共享backing生命周期，实现FixtureStore/SharedStore选择，旧测试不回退。
- [ ] 实现独立同步PUT入口，以及请求身份、page记录和PUBLISH。
- [ ] 实现DU侧BIND/REFRESH、请求最终确认和逻辑解绑；作业内不复用row。
- [ ] 冻结旧wire row+1与storage handle的边界，未绑定/越界row拒绝访问。
- [ ] 单TP2的leader CREATE/PUBLISH、shard上传、BoundBatch确认与全组错误退出。
- [ ] 固定DU查询manifest、存储实例身份、不可变版本与REFRESH静止点。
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
- 同一请求的两个TP shard取得同一handle；不同DP隔离，单shard未完成不能发布；
- 全局handle不被用作DU数组下标，未绑定row被拒绝；
- 数据完成前不能发布，缺页/缺层不能推进前缀；
- PUT后源buffer复用不改变已发布数据；
- REFRESH不清空已有DU状态；cold attach不继承P的slot；
- REFRESH返回指定版本/前缀，published领先bound时设备D不提前推进；
- 重启后的store identity拒绝旧handle，组内有在途计划时不能切换manifest；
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
2. manifest已确定由DU查询；快照/增量的最终wire编码与公共结构偏移如何冻结？
3. 请求逻辑解绑和作业关闭为首版必需；之后如何增加在线页回收、row复用、prefix共享引用？
4. 是否需要共享prefix、动态容量借用、跨D迁移？首版不需要。
5. P/D不同TP/layout是否需要重分片？首版要求兼容，不自动转换。
6. 按本文TP与bound水位合同，如何完成整网Indexer/tail交接和共享计划的正式验收？
7. 层级credit、SQ/CQ回收与最终消费确认的具体wire/运行时接口如何冻结？这些机制不能推迟到
   连续整网运行之后；第11.3节给出必需完成语义，不预先假定某个CQ模式已验证可用。
8. status替代独立APPLIED的具体实现，以及shared组错误锁存/末层提交接口如何收敛？
   无论是否融合，首版都要保留完整消费确认，不能把它当作可选优化删除。

**首版结论：共享KV及请求存储目录；DU状态和NPU连接私有。PUT建立数据与页映射，
PUBLISH确认可读版本，BIND/REFRESH确认目标D已安装的版本与前缀；框架据bound更新D，
图内继续走紧凑数组寻址，ticket等通信状态由后端私有管理。**

**首个整网闭环还必须覆盖：请求身份、发布/绑定水位、shared-plan生命周期、持续队列与槽回收、
结束/失败drain。先证明一次真实离线作业能从启动运行到退出，再讨论更大掩盖窗口和吞吐。**
