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
`--decode-context-parallel-size` is 1. Each decode request stays on one PCP
rank during target verification, including when adaptive verification is
enabled. Fixed-width batches use round-robin assignment. Adaptive batches
can use the admitted query lengths to balance work across ranks.
When `--decode-context-parallel-size` is greater than 1, decode requests
remain replicated across PCP ranks.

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

##### Adaptive verification with PCP

Model Runner V2 can retain a different number of draft tokens per verification
request. Set `enable_adaptive_verification` in the speculative configuration of
a supported SFA or DeepSeek-V4 DSA model, and use `FULL_DECODE_ONLY` graphs:

```bash
--speculative-config '{"method": "mtp", "num_speculative_tokens": 5, "enable_adaptive_verification": true}' \
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
```

TP and PCP ranks agree on the cost model, total draft budget and per-request
admitted draft counts. The scheduler keeps real drafts and avoids adding
synthetic drafts to prompt tails. The original scheduling limits remain
available for capacity planning and sampling.

With PCP alone, each rank verifies only its assigned decode requests. A
partially admitted batch uses one host copy of the per-request counts before
graph selection. Full and zero budgets already determine the lengths.
On decode-only steps the runner tries to reduce the largest rank-local token
count while keeping request counts within one of each other. It retains
round-robin assignment if the peak would stay the same or increase.

For example, four requests with query lengths `[6, 1, 6, 1]` would give two
ranks 12 and 2 tokens in round-robin order. Assigning requests A and D to one
rank and B and C to the other gives each rank 7 tokens. The largest local
token count determines the graph size. Graph padding uses unused request
slots, preserving each real query boundary. Sampling sees the original
global request order.

With PCP and DCP together, each PCP rank verifies the entire compacted decode
prefix. Long prefills still use the usual PCP partitioning in both modes.
The attention backend and speculative method must support variable query
lengths. Pipeline parallelism with AV and dynamic draft lengths remain
outside the validated scope.

The four-card regression is
`tests/e2e/pull_request/four_card/context_parallel/test_accuracy_v2.py::test_sfa_pcp_adaptive_verification`.
It compares outputs with AV disabled and enabled, exercises zero and partial
draft budgets, and checks request ownership and repeated generation with prefix
caching. The forced budgets are used only for correctness testing.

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
- Adaptive verification requires an attention backend that supports variable
  query lengths. DCP without PCP remains unsupported for adaptive verification.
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

#### Combining PCP and DCP { #combining-pcp-and-dcp }

When both PCP and DCP are enabled (`prefill_context_parallel_size>1` and `decode_context_parallel_size>1`), their supported sizes depend on the attention backend. The standalone DCP constraints above do not apply to this topology. Here, `PCP_SIZE` is `prefill_context_parallel_size`, `DCP_SIZE` is `decode_context_parallel_size`, and `TP_SIZE` is `tensor_parallel_size`:

- **MLA and SFA**: Support `DCP_SIZE = PCP_SIZE` and `DCP_SIZE = PCP_SIZE * TP_SIZE`.
- **GQA**: Decode Context Parallelism (DCP) is not supported for GQA models.

DCP reuses the ranks introduced by PCP and TP, so stacking DCP does not add ranks beyond the PCP world size. For example, `TP2 + PCP2 + DCP4` is a supported MLA/SFA topology.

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
