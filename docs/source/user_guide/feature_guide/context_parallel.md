# Context Parallel Guide

## Overview

Context Parallel (CP) serves long-context requests by splitting work or KV-cache storage along the sequence dimension:

- Prefill Context Parallel (PCP) splits the prefill tokens of a long prefill request across additional ranks. Each rank computes a different part of the sequence, reducing time to first token (TTFT).
- Decode Context Parallel (DCP) shards the KV cache across ranks in a DCP group, which may reuse ranks from the PCP group, the Tensor Parallel (TP) group, or both, depending on the parallel configuration. It reduces duplicated KV-cache storage and can increase decode throughput.

For a general introduction to these two strategies, see the upstream [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/) guide.

!!! warning "GQA DCP Support Removed"

    Decode Context Parallelism (DCP) for GQA models has been removed. GQA draft models maintain native TP sharding under target DCP. DCP for MLA and SFA models remains fully supported. See [RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305).

## Supported Scenarios

### Prefill Context Parallel { #prefill-context-parallel }

PCP support is experimental. The following table shows the basic backend support and whether each feature can be combined with PCP:

| Attention Backend | Basic PCP | Prefix Caching + PCP | Chunked Prefill + PCP | MLAPO + PCP | Graph Mode + PCP | Speculative Decoding + PCP | P/D Disaggregation + PCP | KV Cache Pool + PCP | Sequence Parallelism (SP) + PCP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| GQA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (Eagle3) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| SFA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP and DSpark) | ✅ Full compatibility (`MooncakeConnectorV1`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| DSA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (MTP and DSpark) | ✅ Full compatibility (`MooncakeHybridConnector`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| DSA V4.1 | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (FULL not supported) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeHybridConnector`, `MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| KDA + SFA/KPool (GLM-5.3-Flash) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector` non-layerwise, or layerwise MemCache on 950DT as described in the [DCP table](#decode-context-parallel)) | ✅ Full compatibility |
| KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | Unverified | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |
| GDN + QSA + PLE (Qwen3.8-Flash-Next) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | — Not applicable | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (`AscendStoreConnector`, non-layerwise) | ✅ Full compatibility |

- ✅ **Full compatibility**: The basic path or feature combination is supported.
- 🟠 **Partial compatibility**: The basic path or feature combination is supported with the stated limitations.
- **Not applicable**: The feature does not apply to the attention backend.
- **Unverified**: No system validation is recorded for the feature combination.

KDA PCP requires its head count to be divisible by `TP × PCP`. Qwen3.8-Flash-Next PCP requires `DCP=1`, with GDN key/value head counts divisible by `TP × PCP`.

### Decode Context Parallel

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
| 950DT | KDA + SFA/KPool (GLM-5.3-Flash) | ✅ Chunked Prefill | 🟠 Local HBM prefix caching requires aligned KDA checkpoints. See the layerwise MemCache evidence below for external reuse. | 🟠 Eager Prefill with `FULL_DECODE_ONLY` on the DCP1 Decode node | 🟠 `MooncakeConnectorV2` push with layerwise `AscendStoreConnector` (MemCache, three shared buffers) | 🟠 MTP; ReplaySSM requires DCP1 | 🟠 Prefill PP2/TP1/PCP4/DCP4, Decode PP1/TP1/DP8/PCP1/DCP1 |
| 950PR&950DT Products | KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | Unverified |
| 950PR&950DT Products | KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility |

- ✅ **Full compatibility**: Combining the feature with DCP is supported.
- 🟠 **Partial compatibility**: Combining the feature with DCP is supported with the stated limitations.

The 950DT GLM-5.3-Flash cold/repeat DRAM result at [`defe56c00`](https://github.com/vllm-project/vllm-ascend/commit/defe56c00f6619cac2165c1a815ede6d79c58dad) used the earlier **replicated** KPool indexer.
With the **sharded** indexer at [`62a8c74ed`](https://github.com/vllm-project/vllm-ascend/commit/62a8c74edf52f4a2515f250a4194598db4b0dee6), local HBM prefix caching was disabled on both nodes. Each of 16 measured requests restored 8,704 tokens from the warmed DRAM prefix on Prefill and received all eight Mooncake producer ACKs.
An identical-prompt comparison of generated tokens between a cold recomputation and an external hit is still unverified for the sharded layout.

## Usage { #usage }

### Prefill Context Parallel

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

When PCP size is greater than 1, PCP stores embedding and LM Head weights as TP×PCP resident shards by default for every supported attention backend. Set `enable_pcp_embedding_lmhead_weight_sharding` to `false` to disable this behavior.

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
- PCP and DCP can be stacked for MLA and SFA. GQA does not support DCP. See
  [Combining PCP and DCP](#combining-pcp-and-dcp) for the supported sizes.
- Adaptive verification is not supported with PCP speculative decoding.
- Dynamic draft lengths are outside the currently validated scope.

### Decode Context Parallel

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

GLM-5.3-Flash stores completed indexer pools on the same DCP rank as their
attention KV. Decode exchanges only rank-local top-k pool candidates, then
expands the selected pools to global token indices and appends the raw tail
indices. Prefill temporarily gathers the active compressed pages for local
query rows. The FP32 compressor tail retains its per-request layout.
Use the same KPool layout on both P/D endpoints. AscendStore uses a new
cache namespace for the DCP-sharded GLM layout.

#### KV-cache Transfer

These settings apply to standalone DCP and PCP+DCP with KV pooling or P/D disaggregation.

- **Automatic.** Omit `--cp-kv-cache-interleave-size` and the legacy `--dcp-kv-cache-interleave-size`. vLLM Ascend uses the final KV cache block size.

    ```shell
    vllm serve deepseek-ai/DeepSeek-V2-Lite \
        --tensor-parallel-size 2 \
        --decode-context-parallel-size 2 \
        --kv-transfer-config '{...}'
    ```

- **Manual.** Set `--cp-kv-cache-interleave-size` to the final KV cache block size. For Kimi K3.1 with FP8 KV cache and Mooncake pull, a smaller value also works if it divides the KV cache block size and is a positive multiple of the kernel block size.

- Mooncake block-key layerwise KV pooling supports standalone DCP when the producer and consumer use the same DCP size. PCP and DCP cannot be enabled together for layerwise pooling, and cache groups whose block size is not scaled by DCP (sliding-window, recurrent/align-state, circular-buffer, ...) are not supported with DCP. The smallest cache-group block size must divide every other group block size, and `--prefix-match-unit` must be unset with DCP. GQA/MQA models do not support DCP. Hybrid DCP support is experimental. See [Mooncake Layerwise KV Cache Pooling](mooncake_layerwise_adaptation_and_optimization.md#decode-context-parallelism-dcp).

For implementation details, see the [Context Parallel design document](../../developer_guide/Design_Documents/context_parallel.md).
