# RFC 草案：PD 异构 KV 传输设计

本文为 RFC 讨论准备，介绍 Mooncake V2 上的 PD 异构 KV 传输。目标读者不需要先阅读实现代码，也能理解服务如何启用该特性、布局如何协商、请求如何完成转换，以及接入新模型需要扩展哪些位置。

## 摘要

Prefill（P）和 Decode（D）服务可能使用不同的 KV 物理格式。Mooncake V2 PD 异构传输让 P 端发布 KV cache 布局，D 端根据源布局和目标布局选择传输路线。

- 两端布局相同且物理几何校验通过时，沿用 Mooncake V2 直接传输。
- 两端布局不同时，只有注册了明确方向的转换路线，才使用 D 侧 staging 和模型专属转换策略。
- metadata 缺失、布局不一致、转换器不存在或物理几何不合法时，在提交 READ 前失败。

该设计把通用的请求与 rank 生命周期留在 Mooncake V2，将模型语义、payload 选择和格式转换放到独立的 cache schema provider 与 transfer strategy 中。

## 范围与约束

首阶段支持 Mooncake V2 pull。P、D 两侧均需打开异构开关。Push、MemFabric、HiSparse 和 SFA offload 尚不在支持范围内。

当前已注册的异构路线是 DeepSeek V4-Flash DSA INT8/BF16 source 到 FP8 packed target。该路线还要求 layer/group 对应关系满足实现约束，当前 DSA 转换要求 P、D 的配对 layer 使用相同 group index。不同模型权重之间的 KV 语义兼容不由物理格式转换自动保证。

关闭开关时不启用异构协商，普通 Mooncake V2 的既有行为保持不变。开启开关后，同布局仍走直接路径，异构格式只有在精确注册路线支持时才执行转换。

## 服务启动命令

以下命令展示 Prefill 和 Decode 进程需要设置的 connector 字段。模型路径、设备并行参数、网络地址和其他服务参数应替换为部署中的实际值。示例中的拓扑为 Prefill TP=4、Decode TP=1。

### Prefill 服务

~~~bash
vllm serve "$P_MODEL" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 4 \
  --kv-transfer-config \
  '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30000,"engine_id":"pd-prefill-0","kv_connector_extra_config":{"enable_heterogeneous_kv_transfer":true,"prefill":{"dp_size":1,"tp_size":4},"decode":{"dp_size":1,"tp_size":1}}}'
~~~

### Decode 服务

~~~bash
vllm serve "$D_MODEL" \
  --host 0.0.0.0 \
  --port 8001 \
  --tensor-parallel-size 1 \
  --kv-transfer-config \
  '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30001,"engine_id":"pd-decode-0","kv_connector_extra_config":{"enable_heterogeneous_kv_transfer":true,"prefill":{"dp_size":1,"tp_size":4},"decode":{"dp_size":1,"tp_size":1}}}'
~~~

P_MODEL 和 D_MODEL 是 shell 命令中的模型路径占位符，不是 vLLM-Ascend 新增的环境变量。两端的 prefill、decode 拓扑描述必须与实际部署一致。kv_port、engine_id、模型路径和服务端口应按部署规划设置。

enable_heterogeneous_kv_transfer 是 kv_connector_extra_config 中的 JSON boolean，不是环境变量。两侧都设置为 true 才会进行版本化布局协商。配置只在一侧开启时，metadata 不完整或不匹配会导致拒绝，不会静默按原始字节格式传输。

可选的 `heterogeneous` 子对象只调整 D 侧 staging 池，不参与握手：`staging_buffer_count`（默认 8，范围 1–32）和 `staging_batch_blocks`（默认 64，范围 1–512）。缺省即保持原有行为；`staging_buffer_count` 为 1 时有效批量降为 1（串行慢路径）。producer 接受并忽略该子对象；类型错误、未知 key 或越界值在启动阶段直接失败；开关未开启时配置被忽略并打印 warning。

## 领域模型设计

领域对象可以分成模型语义、wire descriptor、协商规划和执行四层。下面的图给出它们之间的主要关联。

~~~mermaid
flowchart TB
    subgraph Semantics[模型语义与布局身份]
        Config[模型配置和已分配 cache tensors]
        Provider[CacheLayoutPlugin]
        Descriptor[CacheLayoutDescriptor<br/>model family / cache schema / physical encoding]
        Group[CacheGroupLayout<br/>group schema / physical layout / signature]
        Kind[layout kind<br/>model.schema.encoding.version]
        Registry[CacheLayoutRegistry]
        Route[KVTransferRoute<br/>homogeneous / heterogeneous / unsupported]
        Config --> Provider
        Provider --> Descriptor
        Descriptor -->|包含 group 摘要| Group
        Descriptor --> Kind
        Kind -->|source 和 target identity| Registry
        Registry --> Route
    end

    subgraph Wire[worker 发布的布局和拓扑]
        Component[KVCacheTensorLayout<br/>name / region / offset / shape / stride / dtype]
        WorkerLayout[WorkerLayout<br/>version / kind / group_sizes / layers]
        Offer[LayoutOffer<br/>version / kind]
        MooncakeMetadata[Mooncake transfer metadata<br/>地址 / rank topology / layer ownership]
        Component --> WorkerLayout
        WorkerLayout --> Offer
        WorkerLayout -.随 worker metadata 发布.-> MooncakeMetadata
    end

    subgraph Planning[route 与计划构建]
        Adapter[MooncakeHeterogeneousAdapter<br/>staging / strategy / planner bridge]
        Planner[TransferPlanner]
        Peer[PeerLayout<br/>local / remote / sources / pairs / candidates]
        Strategy[CacheTransferStrategy]
        Plan[TransferPlan]
        Adapter --> Planner
        Planner --> Peer
        WorkerLayout --> Peer
        MooncakeMetadata --> Peer
        Route --> Planner
        Peer --> Strategy
        Strategy --> Plan
    end

    subgraph Execution[执行]
        V2[Mooncake V2 pull worker<br/>请求 / rank / bucket / completion]
        PlanExecutor[TransferPlanExecutor]
        Payload[DeepSeekV4PeerPayload<br/>本次传输使用的 source components]
        Materializer[DeepSeekV4CacheMaterializer<br/>READ / staging / conversion]
        Target[Decode target KV cache]
        V2 --> PlanExecutor
        PlanExecutor --> Plan
        Plan --> Payload
        Plan --> Materializer
        Materializer --> Target
    end

    Kind --> WorkerLayout
    Offer --> Planner
    Adapter --> Strategy
    V2 --> Adapter
~~~

### 对象职责

| 对象 | 描述内容 | 用途 |
| --- | --- | --- |
| CacheLayoutPlugin | 如何识别模型 cache schema，并从配置和 tensor 布局生成描述 | 隔离模型/缓存语义 |
| CacheLayoutDescriptor | model family、cache schema、physical encoding 和 group 摘要 | 生成 worker-level layout identity |
| CacheGroupLayout | 一个 group 的 schema、物理布局和兼容签名 | 为 provider 保留 group 粒度的布局摘要 |
| KVCacheTensorLayout | 一个 component 在注册 region 内的 offset、shape、stride 和 dtype | 校验具体 tensor/page 几何 |
| WorkerLayout | 单个 worker 的 group sizes、layer components 和 layout kind | 经 metadata 发布给对端 |
| LayoutOffer | WorkerLayout 的版本和 kind | 握手时声明 source/target 布局 |
| KVTransferRoute | 两个 layout identity 的路线结果 | 表示 direct、registered conversion 或拒绝 |
| PeerLayout | local/remote metadata、worker layouts、layer pairs 和 rank candidates | 为 strategy 构建计划提供完整上下文 |
| CacheTransferStrategy | 对特定 target kind 计算 workspace、创建 converter、构造计划 | 封装模型专属转换能力 |
| TransferPlan | 一次已协商的转换方案 | 映射物理页并执行选定 payload |
| DeepSeekV4PeerPayload | 远端 region、stride、component layouts 和 transfer endpoint | 描述 converter 本次具体读取的 payload |
| DeepSeekV4CacheMaterializer | Mooncake READ、staging、转换 kernel 和完成 fence | 将 source payload 写入 D 侧目标 cache |

WorkerLayout.version 表示 metadata contract 版本，当前由 LAYOUT_METADATA_VERSION 管理。kind 末尾的 .v1 表示 layout identity 版本，两者用途不同。CacheLayoutDescriptor 和 CacheGroupLayout 是 provider 侧描述对象，实际 worker wire descriptor 的主体是 WorkerLayout 及其 KVCacheTensorLayout。

举例描述：

### 用 A2 Prefill → A5 Decode 举例

假设 P 端使用 DeepSeek V4-Flash 的 INT8/BF16 DSA cache，D 端使用 FP8 packed cache。传输某个请求的 KV 时，各对象的关系可以这样理解。

#### 1. 从实际 cache 得到 layout 描述

P、D 两端都先完成 KV cache 分配。`CacheLayoutPlugin` 根据模型配置和实际 tensor 布局，分别生成 `CacheLayoutDescriptor`。

示意结果：

```text
P: model_family=deepseek_v4_flash
   cache_schema=dsa
   physical_encoding=int8_bf16

D: model_family=deepseek_v4_flash
   cache_schema=dsa
   physical_encoding=fp8_packed
```

`CacheLayoutDescriptor` 是 provider 侧的描述结果。它用于形成稳定的 `kind`，例如：

```text
P kind: deepseek_v4_flash.dsa.int8_bf16.v1
D kind: deepseek_v4_flash.dsa.fp8_packed.v1
```

每个 `CacheGroupLayout` 则概括一个 group 的 schema、物理布局和兼容签名。它帮助 provider 表达 group 粒度的布局信息，但当前 worker 之间实际交换的详细 tensor descriptor 主体是 `WorkerLayout`。

#### 2. `KVCacheTensorLayout` 描述某个具体 tensor

以 P 端某层的 indexer key 为例，它的 `KVCacheTensorLayout` 大致描述：

```text
name         = 某层的 indexer key 名称
region_index = 该 key 所在的注册内存区域
offset       = key 相对该区域起始地址的字节偏移
shape/stride = key 的元素形状和步长
dtype        = torch.int8
group_ids    = [对应的 KV group]
tensor_index = 该 layer 内的 component 序号
```

同层的 FP16 scale 也会有自己的 component descriptor。由此，descriptor 能说明“有哪些 component、各自在哪里、物理上如何排列”。

#### 3. `WorkerLayout` 和 `LayoutOffer` 分别负责详细描述与握手

每个 worker 把自己的 layout 汇总为 `WorkerLayout`：

```text
WorkerLayout
├── version
├── kind
├── group_sizes
└── layers
    └── layer name
        └── KVCacheTensorLayout components
```

可以把 `WorkerLayout` 理解为某个 worker 的详细布局清单。它会随 worker metadata 发布给对端。

握手时不需要先发送整份清单来表达意图，因此 `LayoutOffer` 只带：

```text
(version, kind)
```

也就是说：

- `LayoutOffer` 用于协商“我是什么布局”
- `WorkerLayout` 用于验证“我实际有哪些 tensor、地址几何是否合理”

两者不能互相替代。

#### 4. 路由由 source 和 target 两种 layout identity 共同决定

P 端是 source，D 端是 target。`CacheLayoutRegistry` 查找有方向的组合：

```text
source kind: deepseek_v4_flash.dsa.int8_bf16.v1
target kind: deepseek_v4_flash.dsa.fp8_packed.v1
```

如果这个方向注册了 converter，就返回对应的 `KVTransferRoute`，并带上 converter key。只有 P→D 注册成功，不代表 D→P 也自动支持。

路由有三类结果：

- **homogeneous**：布局身份相同，且后续物理几何校验通过，继续走 V2 原有直接传输。
- **heterogeneous**：布局不同，但精确的 source→target 转换路线已注册。
- **unsupported**：路线不存在或信息不一致，拒绝传输，不回退为不安全的直接 DMA。

#### 5. `PeerLayout` 把一次计划需要的信息汇总起来

D 端收到 P 的 Mooncake metadata 和各 worker 的 `WorkerLayout` 后，`TransferPlanner` 校验信息，并构造 `PeerLayout`。它可理解为某次 P/D 配对的工作上下文：

```text
PeerLayout
├── D 的本地 metadata 和 target WorkerLayout
├── 各 P worker 的 metadata 和 source WorkerLayout
├── 本地 layer ↔ 远端 layer 的 pairs
└── 每个 layer pair 可选择的 rank candidates
```

Mooncake metadata 提供地址、rank topology、layer ownership 等传输信息；layout descriptor 提供格式和 tensor 几何。Planner 把二者结合起来校验。它们分别回答“数据从哪个 worker、哪个地址来”和“这个地址上的数据是什么布局”。

#### 6. Strategy 产生计划，Plan 负责映射和执行

如果路由是异构转换，D 端匹配 `CacheTransferStrategy`。以 DeepSeek V4 为例，strategy 会：

1. 校验 source/target 的 layer、group 和 component 布局。
2. 选择本次需要的 payload。
3. 创建 `DeepSeekV4TransferPlan`。
4. 将计划交给 V2 的请求路径执行。

在这个例子中，payload 可能包括：

```text
BF16 KV
INT8 indexer key + FP16 scale
FP32 compressor state（若该层包含）
```

具体哪些 component 参与转换、哪些可直接复制，由模型策略按布局约束决定。`DeepSeekV4PeerPayload` 保存 converter 本次执行需要的远端 region、stride、component layout 和传输端口；它是模型策略的执行数据，不是所有模型共用的通用 payload 类型。

请求到来后：

```text
TransferPlan.map_blocks()
    -> 把请求映射为 D/P 两侧要传的物理 block

TransferPlan.execute()
    -> 按已选 rank 和 payload 执行传输

DeepSeekV4CacheMaterializer
    -> Mooncake READ 到 D 侧 staging
    -> 复制或调用设备转换 kernel
    -> 写入 D 的目标 cache
    -> 确认写回完成后返回
```

D 侧 staging 是临时中转区，不是最终 KV cache。只有 materializer 确认目标 cache 写入完成，V2 才继续完成请求。

#### 对象关系图

```mermaid
flowchart LR
    Tensors[P/D 已分配的 KV tensors] --> Plugin[CacheLayoutPlugin]
    Plugin --> Descriptor[CacheLayoutDescriptor]
    Descriptor --> Kind[layout kind]
    Descriptor --> Group[CacheGroupLayout 摘要]

    Tensors --> Components[KVCacheTensorLayout components]
    Kind --> Worker[WorkerLayout]
    Components --> Worker
    Worker --> Offer[LayoutOffer]

    Offer --> Registry[CacheLayoutRegistry]
    Registry --> Route[有方向的 source-to-target route]

    Worker --> Planner[TransferPlanner]
    MooncakeMeta[Mooncake metadata: 地址、rank、layer ownership] --> Planner
    Route --> Planner
    Planner --> Peer[PeerLayout]
    Peer --> Strategy[CacheTransferStrategy]
    Strategy --> Plan[TransferPlan]
    Plan --> Payload[模型专属 payload]
    Plan --> Materializer[converter / materializer]
    Materializer --> Target[D 端 target KV cache]
```

#### 最容易混淆的几个边界

| 对象 | 关注的问题 | 不负责什么 |
|---|---|---|
| `CacheLayoutDescriptor` | 这个模型 cache 的 schema 和物理编码是什么？ | 不保存传输地址 |
| `KVCacheTensorLayout` | 某个 tensor component 的物理几何是什么？ | 不决定请求由哪个 rank 处理 |
| `WorkerLayout` | 这个 worker 实际持有哪些 layer/component？ | 不执行转换 |
| `LayoutOffer` | 对端希望按什么版本和 layout kind 协商？ | 不包含完整 tensor 几何 |
| `KVTransferRoute` | 这对 source/target layout 是否有合法路线？ | 不映射请求 block |
| `PeerLayout` | 这次 P/D 配对有哪些布局、层映射和 rank 候选？ | 不执行设备 kernel |
| `TransferPlan` | 请求 block 如何映射，已选 rank bucket 如何执行？ | 不接管 V2 的请求完成生命周期 |
| `DeepSeekV4PeerPayload` | DeepSeek 转换本次要读取哪些 source component？ | 不是通用 payload 规范 |

总的来说，**provider 描述布局，registry 决定路线，planner 组织两端上下文，strategy 创建模型专属计划，plan/materializer 完成这次转换；Mooncake V2 仍负责通用请求、rank 和完成生命周期。**

### 主要关系

1. CacheLayoutPlugin 从模型配置和已分配 tensors 得到 CacheLayoutDescriptor，并形成 worker-level kind。
2. WorkerLayout 同时保存 kind 和每个 tensor component 的实际几何。kind 用于选路线，component 几何用于安全校验和转换。
3. LayoutOffer 只带版本与 kind。绝对地址、rank topology 和 layer ownership 仍由 Mooncake metadata 提供。
4. TransferPlanner 解码并校验各远端 worker 的 WorkerLayout，组合成 PeerLayout，再选择 direct route 或调用对应 strategy 构建 TransferPlan。
5. V2 负责调度与请求完成。转换策略只处理该路线对应的 block mapping、payload 和 materialization。

## 服务初始化与首次协商

布局注册发生在 KV cache 分配后。P、D 两侧各自启动并注册本地 cache。与远端交换 layout 的握手由 D 在首次获取该 P engine 的 metadata 时触发，因此图中把服务初始化和首次 peer 协商放在同一时序里。图中的浅红色区域标出异构特性接入 V2 的 hook。

~~~mermaid
sequenceDiagram
    autonumber
    participant Launch as vLLM service
    participant Connector as MooncakeConnectorV2
    participant PWorker as Prefill V2 worker
    participant DWorker as Decode V2 worker
    participant AdapterP as P MooncakeHeterogeneousAdapter
    participant AdapterD as D MooncakeHeterogeneousAdapter
    participant Provider as CacheLayoutPlugin
    participant Engine as Mooncake transfer engine
    participant Scheduler as P metadata scheduler
    participant Planner as TransferPlanner
    participant RegistryP as P CacheLayoutRegistry
    participant RegistryD as D CacheLayoutRegistry

    Launch->>Connector: 创建 V2 connector
    rect rgb(255, 226, 226)
        Note over Connector,AdapterD: HOOK A：按配置给 P/D V2 pull worker 安装可选 adapter
        Connector->>PWorker: 创建 P pull worker 并注入 adapter
        Connector->>DWorker: 创建 D pull worker 并注入 adapter
    end

    par Prefill worker registration
        PWorker->>PWorker: 收集已分配 tensors、groups 和注册地址
        rect rgb(255, 226, 226)
            Note over PWorker,AdapterP: HOOK B：cache 注册后构造 P WorkerLayout
            PWorker->>AdapterP: register(config, cache_config, caches, ...)
            AdapterP->>Provider: resolve_cache_layout(config, tensor layouts)
            Provider-->>AdapterP: CacheLayoutDescriptor 和 kind
            AdapterP-->>PWorker: 编码 source WorkerLayout
        end
        PWorker->>Engine: 注册 P cache regions
        PWorker->>Scheduler: 发布 worker metadata 和 transfer_layout
    and Decode worker registration
        DWorker->>DWorker: 收集已分配 tensors、groups 和注册地址
        rect rgb(255, 226, 226)
            Note over DWorker,AdapterD: HOOK B：cache 注册后构造 D target WorkerLayout
            DWorker->>AdapterD: register(config, cache_config, caches, ...)
            AdapterD->>Provider: resolve_cache_layout(config, tensor layouts)
            Provider-->>AdapterD: target descriptor 和 target kind
            AdapterD->>AdapterD: 按 target kind 匹配 strategy 并分配 staging
            AdapterD-->>DWorker: 将 staging region 加入注册集合并编码 target WorkerLayout
        end
        DWorker->>Engine: 注册 D cache 和 staging regions
    end

    Note over Scheduler,Planner: 首次请求需要 P metadata 时开始 peer negotiation
    DWorker->>Scheduler: GET_META_MSG + D target LayoutOffer
    rect rgb(255, 226, 226)
        Note over Scheduler,RegistryP: HOOK C：P 校验 worker offers 并计算 source 到 target route
        Scheduler->>Scheduler: 汇总一致的 P source LayoutOffer
        Scheduler->>RegistryP: 查询精确 source/target route
        RegistryP-->>Scheduler: route 和 converter key
        Scheduler-->>DWorker: source offer + target offer + route key + metadata
    end
    rect rgb(255, 226, 226)
        Note over DWorker,Planner: HOOK D：D 解包协商结果并构建 peer plan
        DWorker->>DWorker: 校验返回的 offer 和 route key
        DWorker->>RegistryD: 重新计算 source/target route 并核验 converter key
        RegistryD-->>DWorker: route 验证结果
        DWorker->>AdapterD: resolve_peer_plan(local, remote, pairs, candidates)
        AdapterD->>Planner: 委托校验和计划构建
        Planner->>Planner: 校验每个 P worker 的 WorkerLayout 和 page 几何
        alt 相同布局且物理校验通过
            Planner-->>AdapterD: 返回 None，继续 V2 direct path
        else 精确注册的异构路线且策略可用
            Planner->>AdapterD: strategy.build_plan(PeerLayout, converter)
            AdapterD-->>DWorker: 返回 TransferPlan
        else 不支持或 metadata 不一致
            Planner--x DWorker: 在提交 READ 前拒绝
        end
    end
~~~

Hook 对应当前代码边界如下。

| Hook | 接入点 | 特性职责 |
| --- | --- | --- |
| A | mooncake/connector.py 的 _create_worker() | 仅在 opt-in 时创建 MooncakeHeterogeneousAdapter，不选择模型 kernel |
| B | mooncake/base_worker.py 的 register_kv_caches() | 生成本地 WorkerLayout，D 侧按需分配并注册 staging |
| C | mooncake/pull_scheduler.py 的 update_metadata() 和 _metadata_reply() | 聚合 P worker layout，并根据 D offer 返回协商结果 |
| D | mooncake/pull_worker.py 的 _get_remote_metadata() | 解包并核验 handshake，再委托 TransferPlanner 构建计划 |

P worker 之间的 kind 必须满足 scheduler 的一致性检查。D 端会再次校验 producer offer、每个 rank 的 worker layout 和路线 key，不因 scheduler 返回 route 就跳过本地验证。

## 推理请求执行

握手通过后，普通请求仍由 V2 pull worker 负责挑选远端 worker、并行 rank、维护 future 和完成状态。计划只接管两处：将请求 block 转为目标物理页映射，以及执行已选中的 rank bucket。

~~~mermaid
sequenceDiagram
    autonumber
    participant Scheduler as D scheduler
    participant Pull as MooncakePullRecvingThread
    participant Plan as DeepSeekV4TransferPlan
    participant Executor as TransferPlanExecutor
    participant Materializer as DeepSeekV4CacheMaterializer
    participant Engine as Mooncake transfer engine
    participant Cache as D target KV cache
    participant Producer as P worker

    Scheduler->>Pull: 提交带 ReqMeta 的 KV pull 请求
    Pull->>Pull: 读取已验证的远端 metadata 和 rank candidates
    rect rgb(255, 226, 226)
        Note over Pull,Plan: HOOK E：V2 将 layer pair 和 request 交给 plan 映射 block
        Pull->>Plan: map_blocks(stage, layer_pair, request)
        Plan-->>Pull: local physical blocks + remote physical blocks
    end
    Pull->>Pull: 按 V2 rank candidates 选择 PP / PCP / TP worker
    Pull->>Pull: 组装按 rank / spec / layer pair 分桶的 Bucket
    Pull->>Pull: 在线程池提交 selected rank bucket
    rect rgb(255, 226, 226)
        Note over Pull,Executor: HOOK F：V2 把已选 rank bucket 委托给 TransferPlanExecutor
        Pull->>Executor: execute(plan, pp_rank, pcp_rank, tp_rank, bucket)
        Executor->>Plan: plan.execute(rank, bucket)
    end
    Plan->>Materializer: transfer(request metadata, 已校验的 DeepSeekV4PeerPayload)
    Materializer->>Engine: 同步 READ source spans 到 D staging
    Engine->>Producer: 读取已注册的 P source regions
    Engine-->>Materializer: READ 完成
    Materializer->>Materializer: 按 payload 选择直接复制或设备转换 kernel
    Materializer->>Cache: 写入目标 KV slots / state
    Materializer->>Materializer: 等待写回 fence，安全释放 staging
    Materializer-->>Plan: 该 bucket 的数据写入已完成
    Plan-->>Executor: bucket 执行结束或抛出错误
    Executor-->>Pull: 返回执行结果
    Pull->>Pull: 汇总 future、标记失败 block 并更新 request 状态
    Pull-->>Scheduler: 完成通知沿用 V2 原有生命周期
~~~

Hook 对应当前代码边界如下。

| Hook | 接入点 | 特性职责 |
| --- | --- | --- |
| E | pull_worker.py 的 _build_transfer_block_buckets() | 调用 TransferPlan.map_blocks()，将请求页映射成转换路线使用的物理 block |
| F | pull_worker.py 的 _execute_tp_transfer_bucket() | 通过 TransferPlanExecutor 执行计划，隔离原 direct READ 路径 |

需要转换的 payload 先 READ 到 D 侧已注册的 staging buffer，再由 materializer 写入目标 cache。通过策略校验的 FP32 state 或同 dtype BF16 payload 可以直接 READ 到目标 cache。无论采用哪种方式，converter 返回前都必须确保目标写入完成，V2 才能按原有逻辑报告请求完成。转换错误通过 V2 transfer future 传播并进入既有错误/invalid block 处理，不允许把异构请求回退成 direct DMA。

staging 池的 buffer 数量和每批 block 数由 `kv_connector_extra_config.heterogeneous` 提供，默认保持 8 / 64。adapter 用同一个有效批量同时计算 workspace 和创建 converter，materializer 在构造时校验单个 buffer 能容纳一个 batch，因此配置与分配不会不一致。

同布局路径没有 plan，V2 继续走原有地址组装和 READ。未知 layout、没有 converter 或 geometry 不匹配时，不进入 E/F 的转换执行路径。

## 新增模型的扩展点

新增模型不应在 MooncakeConnectorV2、pull_worker.py 或通用 transport 中增加模型名分支。建议沿以下顺序扩展。

### 1. 定义 cache 语义和兼容边界

确认 source 与 target 的逻辑 cache 是否对应，包括 layer/group 对应、token/block 语义、sharding、量化尺度和辅助状态。物理 dtype 相同不足以证明 cache 语义兼容。

### 2. 实现 cache layout provider

在 pd_heterogeneous/cache_schemas/ 新增模型 provider，继承 CacheLayoutPlugin 并定义：

- matches() 如何识别模型配置
- model_family() 如何给出稳定模型族身份
- cache_schema() 如何区分 KV 语义
- physical_encoding() 如何表达真实 cache component 格式
- 必要的 descriptor 验证和 group-level 描述

将 provider 加到 cache_schemas/__init__.py 的 CACHE_LAYOUT_PLUGINS。provider 应结合模型配置和真实 tensor layout 判断，不应仅根据 dtype 猜测模型族。仅新增 provider 可以形成该模型的 layout identity；若没有注册 source/target converter route，该模型的异构组合仍会被拒绝。

### 3. 注册精确且有方向的路线

通过 CacheLayoutRegistry 登记明确的 source kind、target kind 和 converter key，并在 cache_schemas/__init__.py 的内建 registry 构建过程中注册。只注册已经验证的方向；若需要反向转换，应独立实现并独立注册。没有路线时保持 fail-closed。

### 4. 实现 transfer strategy 和 plan

在 pd_heterogeneous/strategies/ 新增策略并注册到 strategies/registry.py。策略至少负责：

- 为目标 cache 计算受限 workspace 大小和 buffer 数量
- 创建对应 converter/materializer
- 校验 layer pair、group、component 数量、dtype、offset、shape、stride 和 page extent
- 定义 payload 选择与 source/target component 对应关系
- 实现请求 block/token span 的映射
- 构造可执行的 TransferPlan

复用通用 span 或 staging 能力前，需要确认其 page ABI 和同步语义与新模型相同。模型专属量化、打包或 kernel 调用留在策略/执行器中。

### 5. 补齐测试和支持说明

新增测试优先覆盖有信息量的行为：

- provider 对已知/未知配置的匹配和 descriptor 结果
- 双向协商、未知 route、旧版本和 metadata 不一致时拒绝
- payload 组件、stride、边界和不同 block size 的映射
- READ 错误、kernel 错误和 staging fence 的完成语义
- CPU mock 单测，以及目标 NPU 上的真实精度和端到端 P/D 验证

更新模型/硬件支持范围、用户配置说明和本 RFC。性能结论需记录实际硬件、模型、拓扑、版本、工作负载、吞吐/时延及 staging 开销。

## 讨论中需要确认

- 新模型首发支持哪些 source/target 组合和硬件代际。
- 每个 route 所依赖的 kernel、Mooncake READ backend 和 staging memory type 是否都有目标设备验证。
- layer/group 映射、TP/DCP/PCP 限制应作为策略拒绝条件还是后续版本扩展能力。
- descriptor 和 route 的升级策略如何覆盖新旧 worker 混部。
- 精度验收集、并发/故障测试和性能回归指标由哪些 CI 或硬件任务承载。

## 实现导航

| 关注点 | 当前代码 |
| --- | --- |
| V2 connector 与 opt-in | vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py |
| cache 注册和 worker metadata | vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py、metadata.py |
| P 侧 metadata handshake | vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py |
| D 侧 metadata 和请求 bucket | vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py |
| layout、offer、plan/strategy contracts | vllm_ascend/distributed/kv_transfer/pd_heterogeneous/transfer_contract.py |
| cache schema provider 和 route registry | vllm_ascend/distributed/kv_transfer/pd_heterogeneous/cache_schema.py、cache_schemas/、layout_compatibility.py |
| peer plan 构建 | vllm_ascend/distributed/kv_transfer/pd_heterogeneous/planning.py |
| 模型专属 plan 与 materializer | vllm_ascend/distributed/kv_transfer/pd_heterogeneous/strategies/ |
| V2 到 plan 的执行边界 | vllm_ascend/distributed/kv_transfer/pd_heterogeneous/execution.py |
