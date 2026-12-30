# Context Parallel Guide

## Overview

Context Parallel (CP) serves long-context requests by splitting work or KV-cache storage along the sequence dimension:

- Prefill Context Parallel (PCP) splits the prefill tokens of a long prefill request across additional ranks. Each rank computes a different part of the sequence, reducing time to first token (TTFT).
- Decode Context Parallel (DCP) shards the KV cache across ranks in a DCP group, which may reuse ranks from the PCP group, the Tensor Parallel (TP) group, or both, depending on the parallel configuration. It reduces duplicated KV-cache storage and can increase decode throughput.

For a general introduction to these two strategies, see the upstream [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/) guide.

!!! warning "GQA DCP Support Removed"

    Decode Context Parallel (DCP) for GQA models has been removed. GQA draft models maintain native TP sharding under target DCP. DCP for MLA and SFA models remains fully supported. See [RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305).

## Supported Scenarios

### Prefill Context Parallel { #prefill-context-parallel }

PCP support is experimental. The following table shows the basic backend support and whether each feature can be combined with PCP:

| Attention Backend | Basic PCP | Prefix Caching + PCP | Chunked Prefill + PCP | MLAPO + PCP | Graph Mode + PCP | Speculative Decoding + PCP | P/D Disaggregation + PCP | KV Cache Pool + PCP | Sequence Parallelism (SP) + PCP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, see [layerwise support](#kv-cache-transfer)) | ✅ Full compatibility |
| GQA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (Eagle3) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| SFA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP and DSpark) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, see [layerwise support](#kv-cache-transfer)) | ✅ Full compatibility |
| DSA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP and DSpark) | ✅ Full compatibility (`MooncakeHybridConnector`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| DSA V4.1 | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeHybridConnector`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| KDA + SFA/KPool (GLM-5.3-Flash) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| GDN + QSA + PLE (Qwen3.8-Flash-Next) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |

- ✅ **Full compatibility**: The basic path or feature combination is supported.
- 🟠 **Partial compatibility**: The basic path or feature combination is supported with the stated limitations.
- **Not applicable**: The feature does not apply to the attention backend.
- **Unverified**: No system validation is recorded for the feature combination.

KDA PCP requires its head count to be divisible by `TP × PCP`. Qwen3.8-Flash-Next PCP requires `DCP=1`, with GDN key/value head counts divisible by `TP × PCP`.

!!! note "Legacy DSA-CP"

    DSA-CP was supported only with Model Runner V1. Model Runner V2 does not support it.
    When upgrading to V2, remove `enable_dsa_cp` from `--additional-config` and follow the
    [PCP setup instructions](#pcp-usage) for supported configurations.

### Decode Context Parallel { #decode-context-parallel }

DCP supports eager and graph execution, prefix caching, chunked prefill, speculative decoding, P/D disaggregation, and stacking with PCP on the model and hardware combinations documented by vLLM Ascend. The following table shows whether each feature can be combined with DCP across devices and attention backends:

| Device | Attention Backend | Chunked Prefill + DCP | Prefix Caching + DCP | Graph Mode + DCP | P/D Disaggregation + DCP | Speculative Decoding + DCP | PCP + DCP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ascend A2/A3 | MLA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility |
| Ascend A2/A3 | GQA | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported |
| Ascend A2/A3 | SFA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility |
| Ascend A3 | KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | Unverified |
| Ascend A3 | KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility |
| 950PR&950DT Products | MLA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility |
| 950PR&950DT Products | GQA | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported |
| 950PR&950DT Products | SFA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility |
| 950PR&950DT Products | KDA + SFA/KPool (GLM-5.3-Flash) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ❌ Not supported | ❌ Not supported | ❌ Not supported |
| 950PR&950DT Products | DSA V4.1 producer | ✅ Full compatibility | 🟠 Partial compatibility | ❌ Not supported | 🟠 Partial compatibility (P-side DCP) | 🟠 Partial compatibility (fixed-length DSpark) | ✅ Full compatibility |
| 950PR&950DT Products | KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | Unverified |
| 950PR&950DT Products | KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility |

- ✅ **Full compatibility**: Combining the feature with DCP is supported.
- 🟠 **Partial compatibility**: Combining the feature with DCP is supported with the stated limitations.
- ❌ **Not supported**: Combining the feature with DCP is not supported on the listed device and attention backend.

On Ascend 950, GLM-5.3-Flash DCP with an FP8 KPool indexer requires the [CANN PoolKeyIndexer score fix](https://github.com/hicann/ops-transformer/commit/b3cf9aabb02021287ce9e2cb7e4b5aeb0e82082d). Use the CANN 9.3.0.P253 operator package or another build that includes this fix. The earlier 9.3.0 build `V100R001C13B060` can pair candidate IDs with incorrect scores during the cross-rank Top-K merge.

## Usage { #usage }

### Prefill Context Parallel { #pcp-usage }

Set `prefill_context_parallel_size` to the number of PCP ranks:

```bash
vllm serve <supported-model> \
    --tensor-parallel-size <tp-size> \
    --prefill-context-parallel-size <pcp-size> \
    --enforce-eager
```

Unlike DCP, PCP adds extra ranks: `world_size_with_pcp = prefill_context_parallel_size * original_world_size`.

With `--data-parallel-multi-port-external-lb`, each local data-parallel rank gets
`TP × PP × PCP` devices. If you pass `--device-ids`, list the devices for all
local ranks in the order you want them assigned.

For supported models, decode requests are sharded when
`--prefill-context-parallel-size` is greater than 1 and
`--decode-context-parallel-size` is 1. Each decode request in a batch is
assigned to one PCP rank in round-robin order, including during speculative
target verification. When `--decode-context-parallel-size` is greater than 1,
decode requests remain replicated across PCP ranks.

When PCP size is greater than 1, PCP stores embedding and LM Head weights as TP × PCP resident shards by default for every supported attention backend. Set `enable_pcp_embedding_lmhead_weight_sharding` to `false` to disable this behavior.

With PCP enabled, O-projection weight sharding is on by default for SFA-PCP O-projection and DSA-PCP two-stage O-projection (`wo_a`/`wo_b`). If the weight method or PCP partition does not support sharding, the option is disabled with a warning. Set `enable_pcp_o_proj_weight_sharding` to `false` to disable it. Other attention backends do not use this option. O-projection sharding is incompatible with fine-grained TP for the same modules.

#### Speculative Decoding

PCP supports MTP with MLA, SFA, and DeepSeek-V4 DSA models, Eagle3 with
GQA models, and DSpark with SFA, Kimi-K3, DeepSeek-V4 DSA, and DeepSeek-V4.1 DSA models. The target
model runs with the configured PCP topology, while the draft model is replicated on every PCP rank
and runs with a logical PCP size of `1`. Configure PCP only for the target
model. DFlash and DFlash2 also use a replicated draft with logical PCP size `1`.
DFlash2 candidate selection merges the target LM head's vocabulary shards across
both PCP and TP before computing the global candidate TopK.
For replicated DFlash/DFlash2 with `TP=1` and `DP=1`, keep EPLB disabled.

For general speculative decoding configuration and model requirements, see [Speculative Decoding](speculative_decoding.md).

##### MTP with MLA

```bash
vllm serve <mtp-capable-mla-model> \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --enable-chunked-prefill \
    --enforce-eager \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

##### Eagle3 with GQA

```bash
vllm serve <gqa-target-model> \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --enable-chunked-prefill \
    --enforce-eager \
    --speculative-config '{"method": "eagle3", "model": "<eagle3-draft-model>", "num_speculative_tokens": 3}'
```

For either method, remove `--enforce-eager` and add the following option to use a supported graph mode such as `PIECEWISE` or `FULL_DECODE_ONLY`:

```bash
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
```

#### Constraints

- In P/D disaggregation, enable PCP only on the prefill (`kv_producer`) engine; the decode (`kv_consumer`) engine must use `prefill_context_parallel_size=1`.
- With PCP, `MooncakeConnectorV1` and `MooncakeHybridConnector` do not support PP. `MooncakeHybridConnector` does not support DCP.
- For PP+PCP, use `MooncakeConnectorV2` on [supported models](pipeline_parallel.md).
- KV cache pooling with PCP supports `AscendStoreConnector`. With KVPP, Mooncake layerwise pooling (`backend="mooncake"`, `use_layerwise=true`) additionally requires `load_async=false`; see [KVPP](kvpp.md) for the supported pooling modes.
- PCP speculative decoding supports MTP with MLA, SFA, and DeepSeek-V4 DSA models,
  Eagle3 with GQA models, DSpark with SFA, Kimi-K3, DeepSeek-V4 DSA, and DeepSeek-V4.1 DSA models,
  and replicated DFlash/DFlash2 drafts.
- PCP does not support `FULL` CUDA graphs; use eager mode, `PIECEWISE`, `FULL_AND_PIECEWISE`, or `FULL_DECODE_ONLY`.
- Encoder-decoder models and LoRA are not supported with PCP.
- PCP and DCP can be stacked for MLA, SFA, and DSA V4.1 producers on Ascend 950. GQA does not support DCP. See
  [Combining PCP and DCP](#combining-pcp-and-dcp) for the supported sizes.
- Adaptive verification is not supported with PCP speculative decoding.
- Dynamic draft lengths are outside the currently validated scope.

### Decode Context Parallel { #dcp-usage }

#### Standalone DCP (PCP=1)

Use the following topology when PCP is disabled (`prefill_context_parallel_size=1`):

```bash
vllm serve <glm-5.2-model> \
  --tensor-parallel-size <N> \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size <N> \
  --block-size <B> \
  --cp-kv-cache-interleave-size <B>
```

Standalone DCP reuses only the TP ranks and does not increase the world size.

- For an MLA model:
    - `tensor_parallel_size >= decode_context_parallel_size`
    - `tensor_parallel_size % decode_context_parallel_size == 0`
- For a sparse SFA model with DCP enabled (`decode_context_parallel_size>1`):
    - `decode_context_parallel_size == tensor_parallel_size`
- For GQA/MQA models:
    - Decode Context Parallelism (DCP) is not supported. GQA/MQA models must keep `decode_context_parallel_size=1`.

#### On-demand KV gathering { #on-demand-kv-gathering }

For long prefills, several sparse attention layers can reuse the same top-k indices. With `sfa_dcp_on_demand_kv` enabled, the layer that computes the indices (the leader) still gathers full pages. Each eligible layer that reuses the indices (a follower) gathers its own KV rows for the union of the selected positions. This changes communication between DCP ranks. It leaves the persistent KV shards, host cache loading and decode unchanged.

Set both TP and DCP to the same size (2, 4 or 8) and keep PCP=1. Use the same build and settings on every DCP rank. This path requires Ascend A3 (Ascend910_9382 or Ascend910_9391), 128-token kernel pages and a replicated indexer.

On-demand gathering requires separate BF16 or FP16 main KV and RoPE fields. An INT8 indexer cache or W8A8 quantization does not affect eligibility. For supported INT8 or FP8 main KV caches, the backend selects standard full-page DCP at startup even when the option is enabled. Standard hardware and cache format checks still apply, so Ascend A3 rejects FP8 caches at startup.

All ranks must agree on layer roles, request order, top-k indices, the union of valid selected positions and the compact page mapping. This requirement also applies when using a KV connector, including layerwise loading. Each rank computes its own plan without a runtime AllReduce. A mismatch can cause incorrect results or a stalled AllGather. The KV loading path must handle failed or partial loads consistently across ranks before attention runs. Leave `sfa_dcp_on_demand_kv` disabled if your deployment cannot guarantee this.

The backend groups layers by their shared index buffer in model order. Each follower needs a leader that writes that buffer, or an input from the preceding pipeline stage when the stage starts with a shared layer. Layers sharing a buffer must use the same tensor object. Separate views of the same storage are rejected during initialization. Each new write waits for outstanding readers on other streams and replaces the previous selection plan.

The on-demand path uses Triton to mark selected positions, build slot mappings and pack KV rows. PyTorch counts the selected rows and computes running totals on the NPU. With DCP=8 and separate BF16 fields of width 512 (KV) and 64 (RoPE), the backend can use `npu_scatter_nd_update_sk` to restore KV data after AllGather. In mixed batches, it groups 16 rows per write for transfers of 1–80 full pages per rank. It selects the operator for the remaining rows independently. Triton handles each transfer when the operator is unavailable or the transfer shape is unsupported.

After the worker selects its NPU, each on-demand metadata builder checks the exact device name, Triton availability and buffer layout. It combines one INT32 support flag across the DCP CPU group with a MIN AllReduce. If any rank lacks support or an eligible follower, the entire group uses standard DCP for that builder. Disabling the feature skips this collective. Layers with a sharded indexer, NoPE or TurboQuant keep their standard path.

The transfer preserves the stored bits. Use the standard cache allocator on every rank. Fields must use ordinary ND or NCHW storage with a contiguous last dimension. Padding between rows or pages and different local alignments are supported.

On-demand gathering is off by default. To enable it with the default thresholds, include the following settings in `--additional-config`.

```json
{
  "sfa_dcp_on_demand_kv": true,
  "sfa_dcp_on_demand_min_seq_len": 102400,
  "sfa_dcp_on_demand_min_prefix_hit_rate": 0.99
}
```

The metadata builder checks each request at every prefill step. Let `L` be the sequence length through the current step and `Q` the number of new tokens in that step. The prefix hit rate is `(L - Q) / L`. The computed prefix includes earlier prefill chunks of the same request even when prefix caching is disabled.

With the default thresholds, a request qualifies when `L` is at least 102,400 tokens (100K) and the prefix hit rate is at least 99%. For example, at `L = 102400`, a query of 1,024 tokens qualifies at exactly 99%. A query of 1,025 tokens uses full pages.

In a prefill batch that uses both routes, ranks gather full pages first and exclude those pages from the selected rows, including pages shared by several requests. Both results use the same compact block table and one attention call per layer. Batches that include decode tokens, full graph execution and stream capture keep the standard DCP path. Attention running eagerly in `PIECEWISE` mode can use on-demand gathering.

When the first follower's on-demand metadata is available, the leader starts planning as soon as it publishes the top-k indices, even if only some requests qualify. The device marks selected positions and excludes pages gathered in full. For each DCP rank, `count_and_scan` counts the remaining rows in each 2048-row tile and computes a running total. The device asynchronously copies one INT32 total per rank to the host. If the batch uses both routes, the first follower starts the full-page AllGather once its KV is ready, before waiting for the counts. The first follower uses the largest count to size the selected-row AllGather and builds the slot mappings. Later followers reuse the mappings and send their own KV data.

Within a step, each attention metadata group can retain one pair of send and receive buffers for reuse if their combined size is at most 1 GiB. Larger transfers use temporary buffers. This threshold does not limit peak memory.

The potential savings depend on the union of top-k positions across the query rows and the busiest rank. A long history alone does not guarantee a speedup. Compare forward latency and peak device memory with the option off and on for the same prompts, chunk sizes and cache state.

#### Combining PCP and DCP { #combining-pcp-and-dcp }

When both PCP and DCP are enabled (`prefill_context_parallel_size>1` and `decode_context_parallel_size>1`), their supported sizes depend on the attention backend. The standalone DCP constraints above do not apply to this topology. Here, `PCP_SIZE` is `prefill_context_parallel_size`, `DCP_SIZE` is `decode_context_parallel_size`, and `TP_SIZE` is `tensor_parallel_size`:

- **MLA and SFA**: Support `DCP_SIZE = PCP_SIZE` and `DCP_SIZE = PCP_SIZE * TP_SIZE`.
- **GQA**: Decode Context Parallelism (DCP) is not supported for GQA models.

DCP reuses the ranks introduced by PCP and TP, so stacking DCP does not add ranks beyond the PCP world size. For example, `TP2 + PCP2 + DCP4` is a supported MLA/SFA topology.

With PCP and DCP enabled together, Model Runner V2 routes a prompt extension through decode when the request has a computed prefix and only one new prompt token is scheduled. Speculative draft tokens do not count toward this limit. For example, a 4,097-token prompt with 4,096 cached tokens uses the decode layout. A two-token extension still uses prefill. An uncached one-token prompt also uses prefill unless a disaggregated decode worker is recomputing that token.

#### KV-cache Transfer { #kv-cache-transfer }

These settings apply to standalone DCP and PCP+DCP with KV pooling or P/D disaggregation.

- **Automatic.** Omit `--cp-kv-cache-interleave-size` and the legacy `--dcp-kv-cache-interleave-size`. vLLM Ascend uses the final KV cache block size.

    ```shell
    vllm serve deepseek-ai/DeepSeek-V2-Lite \
        --tensor-parallel-size 2 \
        --decode-context-parallel-size 2 \
        --kv-transfer-config '{...}'
    ```

- **Manual.** Set `--cp-kv-cache-interleave-size` to the final KV cache block size. For Kimi-K3.1-Pro with FP8 KV cache and Mooncake pull, a smaller value also works if it divides the KV cache block size and is a positive multiple of the kernel block size.

- Mooncake block-key layerwise KV pooling supports standalone DCP. Models with `use_mla=True`, including sparse MLA models that use SFA, also support both topologies in [Combining PCP and DCP](#combining-pcp-and-dcp). Instances sharing layerwise objects must use the same TP, PCP, DCP, PP partition and KV interleave size. Each cache group must scale its block size with DCP, which excludes sliding-window, recurrent/align-state and circular-buffer groups. The smallest cache-group block size must divide every other group block size, and `--prefix-match-unit` must be unset with DCP. GQA/MQA models do not support DCP. Hybrid DCP support is experimental. See [Mooncake Layerwise KV Cache Pooling](mooncake_layerwise_adaptation_and_optimization.md#decode-context-parallelism-dcp).

- For disaggregated SFA serving with DCP on Prefill and HiSparse on Decode, see [Prefill DCP with HiSparse on Decode](hisparse.md#prefill-dcp-with-hisparse-on-decode).

For implementation details, see the [Context Parallel design document](../../developer_guide/Design_Documents/context_parallel.md).
