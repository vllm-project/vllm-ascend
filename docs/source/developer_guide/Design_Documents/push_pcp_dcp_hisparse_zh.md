# Prefill PCP 和 DCP Push 到 Decode HiSparse 的设计

本文介绍 Prefill 同时启用 Prefill Context Parallelism（PCP）、Decode
Context Parallelism（DCP）和 AscendStore layerwise KV offload，并将就绪层
Push 到启用 HiSparse 的 Decode 实例时，代码的原有行为、改动设计和改动原因。

本文范围是 `MooncakeConnectorV2` 通过 `use_layerwise: true` 和 MemFabric
传输选择的 layerwise Push 路径。Pull 有独立的实现和配置。

本文以 HiSparse 重构 PR #26137 为基线。该版本的 main KV 和 Indexer
已经共用同一套页遍历逻辑。

部署步骤见
[开启 PCP、DCP 和 Prefill KV offload 的 Layerwise Push 配置](../../user_guide/feature_guide/hisparse.md#layerwise-push-with-pcp-dcp-and-prefill-kv-offload)。
并行布局说明见[组合 PCP 和 DCP](../../user_guide/feature_guide/context_parallel.md#combining-pcp-and-dcp)。
英文版本见[Prefill PCP and DCP Push to Decode HiSparse](push_pcp_dcp_hisparse.md)。

## 目标和范围

实现需要保证以下行为：

- Prefill 通过 AscendStore 管理的复用缓冲区恢复并计算 KV，然后将就绪层
  Push 到 Decode。
- Prefill 可以同时使用 PCP 和 DCP 对 KV 分片。每对 P/D worker 只传输自己负责的页。
- Decode 将 main KV 保存在 HiSparse Host Source 中，并将 Indexer KV 保存在 NPU 缓存中。
- 首尾不完整页只传输请求范围内的 token。没有持有边界页的 DCP 分片会完整传输自己持有的中间页。
- 复用 Prefill 缓冲区前，必须等待读取该缓冲区的远端写入完成。
- 每个可缓存的 attention DCP 分片都有独立的 AscendStore 缓存项和一致的写入者。

Prefill 支持的组合布局为 `DCP = PCP` 和 `DCP = PCP × TP`。Prefill 与
Decode 的 TP 大小相同。Decode 使用单级 PP，并且 PCP、DCP 均为 1。Prefill
使用 eager 模式。两端的 KV block size、KV dtype 和 Indexer dtype 必须一致。
HiSparse Push 要求 Prefill interleave 与 KV block size 一致。HiSparse 和
`additional_config.sparse_kv_offload_config.enabled` 不能同时启用。

## 数据流

在开始写入层数据前，调度器和 worker 会建立 Push 请求并取得 Decode 端地址信息。
Decode 需要先启动，以便注册 HiSparse Host Source 和 Indexer 区域，再由 Prefill
使用这些区域。

```mermaid
sequenceDiagram
    participant DS as Decode 调度器和 worker
    participant PS as Prefill 调度器和 worker
    participant AS as AscendStore layerwise pool
    participant MF as MemFabric Push
    participant HS as HiSparse Host Source 和 Indexer

    DS->>PS: 发布请求和目标地址元数据
    PS->>AS: 将前缀恢复到复用层缓冲区
    PS->>AS: 计算并更新一层
    AS->>MF: 标记该层就绪
    MF->>MF: 选择 P 和 DCP 所有的页
    MF->>HS: 写入 main KV 和 Indexer KV
    MF-->>AS: 写入完成后释放缓冲区
    MF-->>DS: 必需的层写入完成后报告请求完成
```

在 Prefill 端，`MooncakeConnectorV2` 为每个目标 worker 构建 Push 请求，并跟踪各层
的传输进度。通用 Push worker 根据 Prefill 和 Decode 的 DCP 布局映射逻辑 block
范围。HiSparse 专用 worker 再将映射后的 block 转为 Decode Host Source 和 Indexer
区域的字节地址。

Main MLA KV 可以存放在一个打包的源区域，也可以分布在多个源组件中。Host Source
按 token 排列，因此每个组件会写入对应 token 行和字节偏移。Indexer key 以及可选的
scale 数据会写入 Decode Indexer 缓存。这些地址构造逻辑使用相同的页映射，因此遵守
相同的首尾页所有权规则。

当 AscendStore 和 Push 共用 layerwise 缓冲区时，Push worker 会在层就绪时记录设备
事件并提交写入。组合 connector 会在缓冲区生命周期中调用
`wait_for_layer_reuse`。该钩子等待缓冲区相关的远端写入完成，之后 AscendStore 才会
复用缓冲区写入新数据。目标所需的层写入完成后，Push 才会报告请求完成。

## 改动前的代码行为

### 通用 Push 已有 DCP block 映射

Mooncake 通用 Push worker 已能根据本地和远端 DCP 的 size、rank、interleave，将全局
kernel block 区间映射到当前 P/D worker 对。映射时会过滤掉本 worker 对不持有的 block，
同时保留全局 token 进度，使所有目标都能完成同一请求。即使一个 DCP stripe 没有
映射到任何 block，它也会推进进度并保留完成状态跟踪。

HiSparse Push worker 的元数据检查更严格。它会拒绝 Prefill `DCP > 1` 的配置，即使通用
block mapper 已经能够筛出该 worker 负责的页，且 Decode 端只有一个符合要求的
HiSparse 目标。因此组合模式在传输开始前就会被拦截。

### DCP 过滤后，哪些页需要裁剪

HiSparse 地址构造逻辑收到的是过滤后的本地和远端 block ID 列表，以及全局的
`start_token` 和 `end_token`。改动前，`_append_push_pages` 会把全局起止偏移
应用到每份映射的首尾页。如果只放开 Prefill 的 DCP 限制，就会误裁剪全局区间内的完整页。

例如，每页包含 4 个 token，请求的全局范围是 `[1, 21)`。当 DCP 有两个 rank，且
interleave 为一页时，rank 0 持有全局首页 0，rank 1 持有全局末页 5。rank 1 的首页 1
和 rank 0 的末页 4 都要完整写入。下表中的行号从 0 开始，区间右端不包含在内。

| DCP rank | 持有的全局页 | 映射首页的有效行 | 映射末页的有效行 |
| --- | --- | --- | --- |
| 0 | 0、2、4 | 页 0，`[1, 4)` | 页 4，`[0, 4)` |
| 1 | 1、3、5 | 页 1，`[0, 4)` | 页 5，`[0, 1)` |

### PCP 与 DCP 叠加时 AscendStore 可能共用缓存对象

改动前，MemCache 仅在较窄的 TP=1 且 PCP/DCP 布局匹配的情况下为 DCP 分片建立独立
key。TP 大于 1 且 PCP、DCP 叠加时，多个上下文分片可能指向同一个 GVA 对象。DCP
分片各自提交，因此一个分片可能在其他分片保存完之前发布 key。之后命中该缓存项时，
可能读到不完整对象或其他分片的数据。

GVA layerwise 写入者选举还会在当前 TP 组内寻找满足 `tp_rank % dcp_size == dcp_rank`
的 peer。如果某个 DCP 分片没有这样的 TP peer，旧逻辑会回退为让所有 TP 副本都成为
写入者。比如 `DCP = PCP` 且 DCP 分片数大于 TP rank 数时，同一 DCP 分片的多个 TP
副本可能同时写入。

GVA 分配大小和 layer offset 原本按 standalone DCP 的布局计算。在该布局中，多个 DCP
分片共用一个对象。如果将这种 offset 用于每片独立的 GVA 对象，分片数据就会从自身
对象的非零偏移开始写入。

## 设计

### 握手期预构建写入计划并按 DCP stripe 裁剪边界页

通用 Mooncake Push worker（`push_worker.py`）保持不变：它按整块传输，无需在
`LayerTransferRequest` 上新增 HiSparse 专用的行裁剪字段。

相应地，`_MemFabricPushWorker._get_remote_metadata` 在每个 Decode 实例首次握手时，
一次性校验所有 HiSparse Host Source 和 Indexer 层的布局，并按 `(remote_rank, layer_name)`
缓存不可变的写入计划（`_PageWritePlan` 与 `_ComponentMajorMLAWritePlan`），随远端元数据
快照原子替换。每个计划保存静态几何、目标地址区域，以及在 `local_dcp_size > 1` 时
保存 `_PushDcpStripe(dcp_size, dcp_rank, interleave_tokens)`（Decode 端强制 `DCP = 1`）。

在 KV 传输热路径上，`_build_attention_transfer_arrays` 只需一次 O(1) 查表取出预构建计划，
避免每层每步重复校验布局和构造区域对象。对携带 `_PushDcpStripe` 的非空请求，
`page_row_bounds(req, B)` 通过两次整除取模判断当前 rank 是否持有全局首尾 stripe：

- `owns_first = (start_token // interleave_tokens) % dcp_size == dcp_rank`
- `owns_last = ((end_token - 1) // interleave_tokens) % dcp_size == dcp_rank`

| 行边界 | 当前 rank 持有对应的全局边界 stripe | 未持有 |
| --- | --- | --- |
| 映射首页的起始行 | `start_token % B` | `0` |
| 映射末页的结束行（右开） | `(end_token - 1) % B + 1` | `B` |

`_append_push_pages` 跳过空映射。仅有一页时，两个边界作用在同一页上。多页时，
依次处理不完整的首页、完整页和不完整的末页。Token-fused MLA 和 Indexer 共用
`_PageWritePlan` 并合并相邻完整页的写入。Component-major MLA 通过
`_ComponentMajorMLAWritePlan` 按相同的有效行范围，将 NoPE 和 RoPE 逐行写入 Decode
的 Host Source。

由于握手期已校验 `local_interleave` 是 kernel block size `B` 的正整数倍，
`(token // interleave_tokens) % dcp_size` 与 `map_push_blocks` 中的
`((token // B) // (interleave_tokens // B)) % dcp_size` 数学上完全等价。将行裁剪
归属判定收敛在 `hisparse_pd.py` 内部，既避免向通用 Mooncake Push 泄漏 HiSparse 细节，
又把静态布局校验从热路径挪到了低频握手期。

### 允许 Prefill DCP 并保留 Decode 约束

HiSparse Push 的元数据检查不再拒绝 Prefill DCP。它仍要求 Decode 的 DCP、PP、PCP size
都为 1，也继续验证两端的传输层名称。Prefill DCP 分片与单一 Decode 目标之间的 block
选择由通用 Push mapper 完成。

限制对应 Decode HiSparse 的存储布局。Decode 使用单一 Host Source 页序列，Prefill 则
将全局页面分布在多个 DCP worker 上。发送端先把这些分片映射回 Decode 的单一页面序列，
再执行写入。

### 为每个叠加的 DCP 分片隔离 AscendStore 缓存

当 PCP 和 DCP 都大于 1 时，MemCache key builder 现在会为可缓存 KV group 的每个 DCP
分片建立独立 key。上下文布局 namespace 会区分新对象和旧的共享 key 布局，避免复用
内容可能互相覆盖的历史对象。已经按 PCP 分片的循环状态 group 继续使用原有 PCP key。

每个叠加 PCP/DCP 的 GVA 对象现在只分配一个分片的数据，并从对象偏移 0 开始写入。
Standalone DCP 仍使用原有对齐后的 shard-major 布局，因为多个 DCP 分片继续共用一个
GVA 对象，每个分片在该对象内占用一个独立的对齐区域。

新的写入者规则同时适用于 GVA 和 block-key layerwise backend。当 `DCP = PCP` 时，
同一 DCP 分片的 TP 副本按现有 `put_step` 分组选择一个写入者。当
`DCP = PCP × TP` 时，每个物理 rank 持有不同分片并负责写入。该规则消除重复写入，
同时保证每个不同分片都会保存。

由于 namespace 会改变 MemCache key，升级使用 TP 大于 1 的 PCP/DCP 组合部署后，需要
重新预热缓存。

### 保留复用缓冲区的完成栅栏

Push worker 在 layer 保存钩子处提交共享层写入，并跟踪对应的 future。
`wait_for_layer_reuse` 会等待同一物理缓冲区上的写入完成，再允许该缓冲区被覆盖。空的
DCP 映射也保留 event 和完成 future，因此每个目标仍沿用相同的请求进度生命周期。

Prefill 源地址属于复用缓冲区。MemFabric 还在读取源数据时，如果缓冲区被提前覆盖，
仅有正确的 block 映射无法保证数据正确，因此必须保留该完成栅栏。

## 设计理由

这些改动修复了原有假设在端到端数据路径中失效的位置：

- 移除 Prefill DCP 限制以开放目标拓扑，由通用 mapper 决定每个发送端负责哪些页面。
- 在元数据握手期预校验并缓存 HiSparse 写入计划，将静态 MLA、Indexer 和 DCP interleave
  检查移出传输热路径并尽早暴露配置错误。
- 在 `hisparse_pd.py` 内部按 DCP stripe 计算边界行范围，保留全局进度并只写有效 token 行，
  同时不修改通用 Mooncake 的 `LayerTransferRequest`。
- 让 main KV 和 Indexer plane 使用同一套页边界规则，确保 Decode 两种数据布局对应相同
  请求范围。
- 为每个叠加的 DCP 分片分配独立缓存 key，避免一个分片的提交提前发布不完整对象。
- 让 GVA 分配偏移和写入者选举遵循缓存 key 布局，避免写入越界和重复写入。
- 保留写入完成栅栏，确保 MemFabric 读取完成前 Prefill 源缓冲区保持有效。

只移除元数据检查仍会保留错误的首尾页裁剪。只修复 Host Source 会让 Indexer key 或
scale 遇到相同的问题。只修复写入者选举仍会让 DCP 分片共用一个可被提前发布的缓存
对象。因此设计贯穿逻辑映射、两类目标字节写入和持久化缓存布局。

## 验证

相关单测使用合成内存区域检查 block 映射和实际字节写入。HiSparse Push 测试覆盖 PCP、
TP、DCP 组合布局、Indexer KV 复制、打包和拆分的 main KV、前缀和 replay 部分区间、空
stripe、写入完成后复用缓冲区、握手期写入计划缓存与 fail-fast 校验，以及 DCP 边界 stripe
行裁剪。AscendStore 测试检查叠加 DCP 的 key 隔离和每个分片的唯一写入者。

对于上面的 `[1, 21)` 示例，`test_push_offloaded_dcp_to_hisparse` 逐字节检查目标
区域，包括应保持原样的行，并核对写入的总字节数。即使重复写入相同数据，字节数检查也能
发现问题。CPU 单测模拟了传输过程，实际硬件路径仍需 NPU 端到端验证。

## 相关实现和测试

- `vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py`
  负责验证 HiSparse 目标布局、握手期预构建写入计划、计算 DCP 边界 stripe 行范围，并构造
  Host Source 和 Indexer 写入地址。
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py`
  负责叠加 DCP 分片的 MemCache key。
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py`
  负责每个 key 对应的 GVA payload 分配。
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py`
  负责 layer 偏移和保存写入者选举。
- `tests/ut/distributed/kv_transfer/kv_p2p/test_hisparse_pd.py`
  检查 HiSparse Push 的数据内容、握手期计划缓存与 fail-fast 校验及 DCP 边界行裁剪。
- `tests/ut/distributed/ascend_store/test_memcache_pcp_dcp_cpu.py` 和
  `tests/ut/distributed/ascend_store/test_layerwise_dcp_sharding.py`
  检查叠加 DCP 的 key 隔离和写入者选举。
