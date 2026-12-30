# Mooncake PD 异构能力并入 V2：重构设计

## 1. 目标与边界

以 `MooncakeConnectorV2` 为唯一调度、握手、rank 拓扑、传输引擎和请求完成生命周期的所有者。PD 异构能力是 V2 pull path 的可选 transfer policy，而不是平行 connector。同 layout 且物理布局校验通过时继续使用原 V2 DMA；精确支持的 source/target layout pair 才使用 staging + conversion；未协商、schema 不兼容或没有 converter 时，在提交 READ 前拒绝。

将 backend-neutral route、cache schema、transfer plan 和 model strategy 放在 `vllm_ascend/distributed/kv_transfer/pd_heterogeneous/`；Mooncake staging 注册及 transport adapter 放在 `pd_heterogeneous/heterogeneous_adapter.py`。不把 model-specific logic 搬进 V2 scheduler、rank mapper 或 transport。移除独立 connector 文件及其重复的 scheduler/worker/lifecycle；V2 接管这些通用责任。

首阶段仅支持 V2 pull。Push、MemFabric 或其他 backend 未完成验证时显式拒绝异构开关，不静默降级。相同 KV schema 和 layer/group 语义必须先得到验证；“物理 layout 可转换”不代表不同模型权重或不同逻辑 cache 可直接复用。

## 2. 架构

```text
MooncakeConnectorV2
  └─ existing MooncakePullConnectorWorker
       ├─ existing scheduler / topology / rank selection / completion
       ├─ existing Mooncake transfer engine and homogeneous DMA path
       └─ optional MooncakeHeterogeneousAdapter
            ├─ Mooncake staging allocation/registration and runtime bridge
            └─ pd_heterogeneous.TransferPlanner
                 ├─ versioned layout contract and exact-route registry
                 ├─ per-model cache schema and transfer strategy
                 └─ transfer plan for existing V2 rank bucket

same compatible layout ───────────────────────> original direct DMA
explicitly supported layout pair + backend ───> READ to staging -> convert -> V2 completion
unsupported or mismatched metadata ───────────> fail before READ
```

仅在 worker cache registration、handshake metadata、pull execution 三个边界接入 hook。V2 保持请求入队、remote worker/rank 选择、request block mapping 的通用部分、task tracking、failed block、lease/ack 与 shutdown 生命周期；异构策略只决定 layout-aware payload 计划和 target materialization。

## 3. 职责划分与文件落点

| 文件/目录 | 重构后职责 |
| --- | --- |
| `mooncake/connector.py` | 保留 `MooncakeConnectorV2`，按已存在的 extra-config 开关为 pull worker 装配可选 policy；无模型分支。 |
| `mooncake/base_worker.py` | 使用已注册 KV tensors/spec 构建本地物理描述；按 policy 请求 staging region 并纳入现有注册；通过现有 worker metadata 发布可选 descriptor。 |
| `mooncake/metadata.py`、`mooncake/base_scheduler.py` | 增加可版本化、可选的 per-worker/per-rank layout 字段；保留现有地址与并行拓扑字段为传输地址唯一来源。校验每个 shard 自己的 layout，不错误要求 TP shards shape 相同。 |
| `mooncake/pull_worker.py` | 继续管理 metadata 获取、rank bucket、READ futures 和完成路径；根据解析后的 plan 执行原 direct path 或委托 converter。不得根据 model name 选择 kernel。 |
| `pd_heterogeneous/layout_compatibility.py` | 保留 model-neutral layout identity、exact source/target route registry、fail-closed route resolution。 |
| `pd_heterogeneous/cache_schema.py`、`cache_schemas/` | 提供 cache-layout descriptor 和 provider contract、component/geometry validation，以及各 cache schema。 |
| `pd_heterogeneous/transfer_contract.py`、`planning.py` | 定义 wire descriptors、strategy/plan contracts，并协商 peer layout、选择 route 和构建 transfer plan。 |
| `pd_heterogeneous/strategies/` | 声明受支持模型的 source-target capability、payload 映射及 format strategy；`deepseek_v4_executor.py` 保存 DSA span、staging reuse/event 和设备转换实现。 |
| `pd_heterogeneous/heterogeneous_adapter.py` | 做 V2 transfer-policy bridge：注册 staging、创建 converter，并委托 backend-neutral planner；不创建第二套 connector worker、scheduler、socket 或 request queue。 |
| `pd_heterogeneous/execution.py` | 为现有 V2 rank bucket 提供 transfer-plan execution 边界。 |
| `mooncake_pd_heterogeneous_connector.py` | 删除；不把原独立 connector 实现迁入 `connector.py`。如果旧名称已进入 release，短期在 connector registry 将旧 config name 指向 V2 facade 并发 deprecation；若尚未发布，则不保留兼容 alias。需在实施 PR 核实 release 状态。 |

`mooncake_hybrid_connector.py` 继续独立、不得增加本方案的 heterogeneous route、descriptor 或 converter 分支。

## 4. 泛化策略接口

具体名称可按代码约定调整，职责和分层保持不变：

```python
class ModelKVLayoutStrategy(Protocol):
    def matches(self, vllm_config, kv_cache_specs, registered_caches) -> bool: ...
    def describe_layout(self, kv_cache_specs, registered_caches) -> LayoutDescriptor: ...
    def build_transfer_plan(self, source, target) -> TransferPlan | UnsupportedRoute: ...

class TransferPlan(Protocol):
    def map_source_target_layers_and_groups(self) -> LayerGroupMapping: ...
    def select_source_payload(self, group, layer) -> tuple[PayloadComponent, ...]: ...
    def transfer_and_convert(self, request_spans, peer_metadata, target_slots, workspace) -> None: ...

class HeterogeneousAdapter(Protocol):
    def describe_and_register_local_resources(self, kv_cache_config, kv_caches) -> WorkerLayoutMetadata: ...
    def resolve_peer_plan(self, local, remote, transport_capabilities) -> TransferPlan | None: ...
    def execute(self, plan, v2_rank_bucket, requests) -> None: ...
```

- `ModelKVLayoutStrategy` 属于异构包内 provider/plugin；V2 facade/worker 不依赖具体 provider 类。provider 必须基于实际注册 tensor/spec 做显式匹配，不得仅凭 dtype 推断 layout。
- `LayoutDescriptor` 区分逻辑 schema 与物理编码。逻辑字段涵盖 cache kind、layer/group correspondence、token/block semantics 和必要 sharding semantics；物理字段涵盖 component index/name、dtype、shape/stride、byte offset、quantization/scale metadata 和 format version。地址、endpoint 和临时 rank 分配不参与 layout identity。
- `TransferPlan` 明确列举传输 payload 和顺序，并定义源物理页到目标 slot 的 block/token 对齐、组件重组/转换、workspace 上限、stream/event fence 和可报告完成时刻。不同模型可以传不同张量组合并采取不同 layout 转换，而不改 V2 request lifecycle。
- `MooncakeHeterogeneousAdapter` 是通用 glue：descriptor encode/decode/version validation、route lookup、有限容量 plan cache、staging ownership 与 V2 hook。它不包含 GLM/DeepSeek 等模型条件分支，不实现量化 kernel。
- V2 只把已选中的 rank bucket、peer transfer endpoint/address metadata 和 request block span 交给 plan。初期仍使用 V2 现有 rank ownership 算法；超出该算法可表示的并行方式必须明确 unsupported，不允许 provider 私自重写 scheduler。

## 5. 版本化 handshake 与执行顺序

1. **本地注册：** worker 完成原 V2 cache registration 后，从 KV cache specs + 已分配 tensors 构造 layout descriptor。policy 只有在 opt-in 且实际 plan 需要时才按有界尺寸/alignment 创建 staging，并将 buffer 纳入原 transfer-engine registration。
2. **元数据发布：** 将可选的 descriptor version、logical schema ID、physical layout ID、provider capability 和 adapter contract ID 放在现有 worker metadata。详细 component metadata与真正地址按 V2 现有 per-rank address table对应，不另建一套 scheduler topology。
3. **协商：** consumer 获取源端 metadata 后，校验 local/remote 协议版本、schema、layer/group 映射、exact format-pair 支持和 transport/memory capability。响应须可确定性重算并带 route/plan identity；缺失、过期、不一致或未知字段在 READ 前失败。
4. **执行：** V2 生成现有 worker rank bucket。相同 layout/兼容物理表示调用完全相同 direct path。异构路径由 plan 选出 source components、将 READ 写入注册 staging，再调用 D 端转换器写 target cache/slot。
5. **完成：** 等待所有 READ 和 target conversion 写入/fence 完成，再沿用原 V2 transfer results、失败 block 标记和 P 端 lease/ack。异常不得 fallback 到原始字节 DMA，也不得提前回收在途 source/destination block 或复用 staging。

Wire contract 需有显式 schema version/migration。旧 peer 仅可进入经物理 metadata 验证的原 homogeneous path；缺少 layout descriptor 绝不能解释成“相同 layout”。不得依赖 msgpack/default field 约定但没有 mixed-version tests。

## 6. 各模型的 payload 与 layout 抽象

当前异构实现中特有的 payload/layout 细节继续由 `pd_heterogeneous/strategies/` 下对应 strategy 声明。以现有 DSA 转换为例，strategy 而不是 V2 pull worker 负责识别每层哪些主 KV tensors、indexer INT8 key + FP16 scale components、FP32 compressor state 等需要传送；校验 component 数目/offset/stride/quant metadata；选择普通 copy、sidecar 原样 copy 或 BF16 canonicalization；映射 P/D physical blocks 到同一 logical token spans；调用已有设备 kernel 完成目标 FP8 cache/slot 写入。

现有 `iter_block_token_spans`、物理页地址、staging pool、转换 kernel 及同步测试应在 `pd_heterogeneous/strategies/` 与 Mooncake adapter 间保留/复用。重构先用 adapter 把既有实现组合进显式 plan；只有证明公共行为后，才把可证明为模型无关的 span/synchronization primitive 抽成共享 helper。不要一边迁移文件一边重写数值公式或缓存打包假设。

每个 strategy 对以下情况做策略级校验并给可诊断拒绝原因：未支持 source/target pair、同名但 schema 不同、layer/group 缺失/重复、payload component 缺失/重复、scale/state 形状或 stride 不合约、physical block/token span 越界、目标 cache 缺失、workspace 超限、kernel/backend 能力不可用。未知模型可得到 generic layout identity，但没有 registered conversion strategy 时不允许 heterogeneous conversion。

## 7. 配置与兼容策略

复用已有 `kv_connector_extra_config.enable_heterogeneous_kv_transfer` 严格 boolean 和默认关闭行为；不增加 environment variable 或第二套 connector config。新部署使用 `MooncakeConnectorV2`。开关是 negotiation opt-in，不强制同 layout peer 转换。开关开启但所选 V2 execution backend 暂不支持时，启动阶段报清楚错误。

staging 池大小通过同一 `kv_connector_extra_config` 下的 `heterogeneous` 子对象配置（`staging_buffer_count` 默认 8、`staging_batch_blocks` 默认 64），不新增独立配置文件，也不进入 wire 契约。buffer 数量属于 adapter 的资源策略，策略只声明「每 buffer 需要多少字节」；adapter 用同一个有效批量驱动 workspace 分配和 converter 构造，materializer 构造时校验容量，避免分配与分批不一致。

移除独立文件后，同步更新 connector factory registration/class-name alias、metrics handler、feature guide、相关 source-level tests 和 release note。旧 connector name 的存留只由是否曾经进入 release artifact 决定，不要默认为必须永久保留。V2 的普通 pull/push、SFA selection、MemFabric selection 均须保持原测试覆盖与既有职责边界。

## 8. 实施顺序与验收

1. 先核对目标设备间 Mooncake engine、buffer registration、memory type/跨代 READ 和 staging 可达性。无法证明后端能力时暂停转换功能，不以架构设计代替 hardware evidence。
2. 在异构包稳定 descriptor、策略 registry、TransferPlan 和针对既有 DSA 转换的 adapter；原目录内容保持可用，给现有映射/数值/同步语义加行为测试。
3. 在 `base_worker`、metadata merge/handshake 和 V2 pull execution 接入最小 hook；不引入 `mooncake_pd_heterogeneous_connector.py`，不改 hybrid connector，不复制 scheduler/worker 生命周期。
4. CPU/mock 测试覆盖：descriptor/schema、每 worker/rank layout、启停协商、direct path 不变、unsupported pair 零 READ、不同 block size、multi-component payload、scale/state ordering、staging 并发/fence、read/conversion failure、invalid block 和 lease 生命周期、legacy wire metadata 与 connector factory/metrics registration。
5. 真实 NPU 验证准确性、并发/取消、故障恢复、P/D 不同 physical formats 以及同 layout baseline；记录转换时间、transfer latency/bandwidth、staging bytes、TTFT/TPOT 和资源利用率，不报告未实际测量的提升。

完成标准：新功能只配置 V2 + opt-in；异构目录继续持有并复用 model-layout/transfer implementation；新模型仅增加 strategy/provider 与测试，不增加 V2 模型分支；V2 homogeneous path、rank、completion 与 failure semantics 不变；不支持组合在 READ 前失败。
