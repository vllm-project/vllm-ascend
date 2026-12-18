# Context Parallel Guide

## Feature Introduction

Context Parallel (CP) serves long-context requests by splitting prefill computation or KV-cache storage along the sequence dimension:

- **Prefill Context Parallel (PCP)** splits prefill tokens across extra ranks so each rank computes a partition of the sequence, reducing time to first token (TTFT).
- **Decode Context Parallel (DCP)** shards KV-cache storage across ranks in a DCP group (reusing TP ranks, PCP ranks, or both), reducing duplicated KV-cache memory and per-rank KV transfer volume.

For general background, see the upstream [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/) guide. For architecture and implementation details, see the [Context Parallel design document](../../developer_guide/Design_Documents/context_parallel.md).

!!! warning "GQA DCP Support Removed"

    Decode Context Parallel (DCP) for GQA/MQA target models has been removed. GQA draft models maintain native TP sharding under target DCP. See [RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305).

### Usage Scenarios

| Scenario | Mode | When to Use |
| --- | --- | --- |
| Long-prompt prefill latency (TTFT) | Standalone PCP (`PCP > 1`, `DCP = 1`) | Splits prefill computation across extra PCP ranks (`world_size = PCP × TP × PP × DP`). See [PCP compatibility](#prefill-context-parallel). |
| KV-cache memory pressure during decode | Standalone DCP (`PCP = 1`, `DCP > 1`) | Reuses TP ranks without adding devices to shard KV-cache storage along the sequence dimension. See [DCP compatibility](#decode-context-parallel). |
| Long-prompt TTFT + KV-cache capacity or pooled KV transfer on Prefill | Stacked PCP + DCP (`PCP > 1`, `DCP > 1`) | Combines PCP prefill splitting with DCP KV-cache sharding (`DCP = PCP` or `DCP = PCP × TP`). On prefill nodes with KV pooling or P/D disaggregation, sharding KV across DCP ranks also reduces per-rank KV storage and pool transfer volume (including Generic DCP on Prefill). See [DCP compatibility](#decode-context-parallel). |

#### Prefill Context Parallel { #prefill-context-parallel }

| Attention Backend | Basic PCP | Prefix Caching + PCP | Chunked Prefill + PCP | Graph Mode + PCP | Speculative Decoding + PCP | P/D Disaggregation + PCP | KV Cache Pool + PCP | Sequence Parallelism (SP) + PCP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GQA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | 🟠 Partial compatibility (Eagle3) | ✅ Full compatibility (`MooncakeConnectorV2` preferred, `MooncakeConnectorV1`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| MLA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2` preferred, `MooncakeConnectorV1`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| SFA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | 🟠 Partial compatibility (MTP, DSpark) | ✅ Full compatibility (`MooncakeConnectorV2` preferred, `MooncakeConnectorV1`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| DSA | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | 🟠 Partial compatibility (MTP, DSpark) | ✅ Full compatibility (`MooncakeConnectorV2` preferred, `MooncakeHybridConnector`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| DSA V4.1 | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2` preferred, `MooncakeHybridConnector`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| KDA + SFA/KPool (GLM-5.3-Flash) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| KDA + MLA (Kimi-K3) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark, DFlash2) | ✅ Full compatibility (`MooncakeConnectorV2`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |
| GDN + QSA + PLE (Qwen3.8-Flash-Next) | ✅ Full compatibility | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (MTP) | ✅ Full compatibility (`MooncakeConnectorV2`) | ✅ Full compatibility (`AscendStoreConnector`) | ✅ Full compatibility |

#### Decode Context Parallel { #decode-context-parallel }

| Attention Backend | Basic DCP | PCP + DCP | Prefix Caching + DCP | Chunked Prefill + DCP | Graph Mode + DCP | Speculative Decoding + DCP | P/D Disaggregation + DCP | KV Cache Pool + DCP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GQA | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported | ❌ Not supported |
| MLA | ✅ Full compatibility | ✅ Full compatibility (`DCP = PCP` or `PCP × TP`) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | ✅ Full compatibility | ✅ Full compatibility (`MooncakeConnectorV2` preferred) | ✅ Full compatibility (`AscendStoreConnector`) |
| SFA | ✅ Full compatibility | ✅ Full compatibility (`DCP = PCP` or `PCP × TP`) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`PIECEWISE` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`) | ✅ Full compatibility | ✅ Full compatibility (`MooncakeConnectorV2` preferred) | ✅ Full compatibility (`AscendStoreConnector`) |
| DSA V4.1 | 🟠 Partial compatibility (Generic DCP<sup>1</sup>, 950PR&950DT Products only) | ✅ Full compatibility (`DCP = PCP` or `PCP × TP`) | 🟠 Partial compatibility | ✅ Full compatibility | ❌ Not supported | 🟠 Partial compatibility (fixed-length DSpark) | 🟠 Partial compatibility (P-side, `MooncakeConnectorV2`) | 🟠 Partial compatibility (layerwise Memcache) |
| KDA + SFA/KPool (GLM-5.3-Flash) | 🟠 Partial compatibility (950PR&950DT Products only) | ❌ Not supported | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | ❌ Not supported | ❌ Not supported | ❌ Not supported |
| KDA + MLA (Kimi-K3) | ✅ Full compatibility | Unverified | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (Memcache) |
| KDA + SFA (Kimi-K3.1-Pro) | ✅ Full compatibility | ✅ Full compatibility (`DCP = PCP` or `PCP × TP`) | ✅ Full compatibility | ✅ Full compatibility | 🟠 Partial compatibility (`FULL_DECODE_ONLY`) | 🟠 Partial compatibility (DSpark, DFlash2) | ✅ Full compatibility (`MooncakeConnectorV2`) | 🟠 Partial compatibility (Memcache) |
| GDN + QSA + PLE (Qwen3.8-Flash-Next) | 🟠 Partial compatibility (Generic DCP<sup>1</sup>) | ✅ Full compatibility (`DCP = PCP`) | ✅ Full compatibility | ✅ Full compatibility | ❌ Not supported | 🟠 Partial compatibility (MTP) | 🟠 Partial compatibility (P-side, `MooncakeConnectorV2`) | 🟠 Partial compatibility (layerwise Memcache) |

- <sup>1</sup> **Generic DCP** is a prefill-only (`kv_producer`) DCP path for backends without native decode DCP. It requires `PCP > 1`, `MooncakeConnectorV2` P-to-D transfer, and layerwise KV pooling on Prefill while Decode keeps `DCP = 1`.
- Legend: ✅ Full compatibility · 🟠 Partial compatibility (with noted restrictions) · ❌ Not supported · Unverified (no system validation recorded).

### Constraints and Limitations

#### Models, Hardware, and Parallel Topology

- **Hardware**: Atlas A2/A3 and 950PR&950DT Products (see the [DCP compatibility table](#decode-context-parallel) above for 950-only backends and [Supported Models](../support_matrix/supported_models.md) for per-model hardware support).
- **Unsupported models**: Encoder-decoder models are not supported with PCP; GQA/MQA target models do not support DCP (`decode_context_parallel_size=1`, [RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305)).
- **Standalone DCP (`PCP=1`)**: Requires `TP >= DCP` and `TP % DCP == 0` (sparse SFA-based backends additionally require `DCP == TP`).
- **Stacked PCP + DCP (`PCP > 1`, `DCP > 1`)**: Supported sizes are `DCP = PCP` or `DCP = PCP × TP` depending on the backend (see the `PCP + DCP` column in the [DCP compatibility table](#decode-context-parallel) above).
- **Head divisibility under PCP**: KDA head counts and GDN key/value head counts must be divisible by `TP × PCP`.
- **DSA V4.1 DCP**: Currently requires `PP = 1` on 950PR&950DT Products.
- **KDA + SFA/KPool DCP**: Currently supported on 950PR&950DT Products only; FP8 KPool indexer DCP requires CANN `9.3.0.P253` or another operator build containing the [CANN PoolKeyIndexer score fix](https://github.com/hicann/ops-transformer/commit/b3cf9aabb02021287ce9e2cb7e4b5aeb0e82082d) (earlier 9.3.0 build `V100R001C13B060` can pair candidate IDs with incorrect scores during cross-rank Top-K merge). ReplaySSM requires `DCP = 1`.
- **QSA DCP**: Requires `backend="memcache"` for layerwise KV pooling and an interleave size divisible by the QSA compression ratio.

#### Execution Mode and Feature Compatibility

- **Graph mode**: Context Parallel (PCP and DCP) does not support `cudagraph_mode="FULL"`; see the compatibility tables above for supported modes.
- **Speculative decoding**: Configure PCP on the target model only. MTP and Eagle3 drafts follow the target model's PCP topology (sharding draft prefill across PCP ranks), whereas DSpark and DFlash/DFlash2 drafts run replicated with logical `PCP = 1`. Under target DCP, GQA drafts keep native TP sharding (`DCP = 1`). Adaptive verification and dynamic draft lengths are not supported with PCP. See [Speculative Decoding](speculative_decoding.md).
- **Mutual exclusions**: LoRA is not supported with PCP. DCP cannot be combined with [KVPP](kvpp.md). PCP O-projection weight sharding is incompatible with fine-grained TP on the same modules.

#### P/D Disaggregation and KV Pooling

- Enable PCP (and Generic DCP) only on the prefill (`kv_producer`) engine; keep `prefill_context_parallel_size=1` (and `decode_context_parallel_size=1` for Generic DCP) on the decode (`kv_consumer`) engine.
- Prefer `MooncakeConnectorV2` for P/D disaggregation with PCP and DCP (required for PP + PCP on [supported models](pipeline_parallel.md), hybrid backends, and Generic DCP; `MooncakeConnectorV1` and `MooncakeHybridConnector` do not support PP with PCP, and `MooncakeHybridConnector` does not support DCP).
- KV cache pooling with PCP uses `AscendStoreConnector` (both non-layerwise and layerwise; recurrent groups require `mamba_cache_mode="align"` for Mooncake layerwise pooling, and combining PCP + KVPP with Mooncake layerwise pooling requires `load_async=false` — see [KVPP](kvpp.md)).

## Feature Usage { #usage }

### Usage Example

#### Scenario 1: Standalone PCP (DCP=1) { #pcp-usage }

Set `--prefill-context-parallel-size` to the number of PCP ranks:

```bash
vllm serve <supported-model> \
    --tensor-parallel-size <tp-size> \
    --prefill-context-parallel-size <pcp-size>
```

- PCP multiplies the worker world size (`world_size = PCP × TP × PP × DP`).
- With `PCP > 1` and `DCP = 1`, decode requests are sharded round-robin across PCP ranks; when `DCP > 1`, decode requests are replicated across PCP ranks.
- Under PCP, embedding/LM Head weight sharding (`TP × PCP`) and O-projection weight sharding (for supported backends) are enabled by default. Disable them via `--additional-config` if needed (see [Configuration Parameters](#configuration-parameters)).

#### Scenario 2: Standalone DCP (PCP=1) { #dcp-usage }

Standalone DCP reuses TP ranks without adding extra devices:

```bash
vllm serve <supported-model> \
    --tensor-parallel-size <N> \
    --prefill-context-parallel-size 1 \
    --decode-context-parallel-size <D> \
    --block-size <B> \
    --cp-kv-cache-interleave-size <B>
```

Choose a DCP size supported by your attention backend (see [Models, Hardware, and Parallel Topology](#models-hardware-and-parallel-topology)).

#### Scenario 3: Combining PCP and DCP { #combining-pcp-and-dcp }

When both PCP and DCP are enabled (`PCP > 1`, `DCP > 1`), DCP reuses ranks from PCP and TP without adding devices beyond the PCP world size. Supported sizes are `DCP = PCP` and (where supported) `DCP = PCP × TP` (for example, `TP2 + PCP2 + DCP4`):

```bash
vllm serve <supported-model> \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --decode-context-parallel-size 4 \
    --block-size <B> \
    --cp-kv-cache-interleave-size <B>
```

#### Scenario 4: DCP / PCP+DCP with KV-cache Transfer { #kv-cache-transfer }

This applies to standalone DCP, stacked PCP+DCP, and prefill-side Generic DCP when P/D disaggregation or KV pooling is enabled.

1. **KV-cache interleave size**:
   - **Recommended (automatic)**: Omit `--cp-kv-cache-interleave-size` (and do not pass legacy `--dcp-kv-cache-interleave-size`). vLLM Ascend resolves it automatically to the final KV cache block size.
   - **Manual**: Set `--cp-kv-cache-interleave-size` to the final KV cache block size. For Mooncake V2/Pull transfers that use kernel blocks (such as Kimi-K3.1-Pro with FP8 KV cache), a divisor of `block_size` that is a positive multiple of the kernel block size is also accepted.

   ```bash
   vllm serve <supported-model> \
       --tensor-parallel-size 2 \
       --prefill-context-parallel-size 2 \
       --decode-context-parallel-size 4 \
       --kv-transfer-config '{...}'
   ```

2. **P/D disaggregation and KV pooling notes**:
   - **P/D disaggregation**: Prefer `MooncakeConnectorV2` for standalone DCP and stacked PCP+DCP. Generic DCP runs on a pure prefill `kv_producer` with `PCP > 1`, `MooncakeConnectorV2`, and layerwise KV pooling while Decode stays `DCP = 1`. For Prefill DCP + Decode HiSparse, see [Prefill DCP with HiSparse on Decode](hisparse.md#prefill-dcp-with-hisparse-on-decode).
   - **KV cache pooling (`AscendStoreConnector`)**: Under DCP, Memcache supports both non-layerwise and layerwise pooling across supported backends; Mooncake block-key layerwise pooling supports standalone DCP and stacked PCP+DCP for `use_mla=True` models (including SFA) when all cache groups are DCP-sharded (excluding sliding-window and recurrent/align-state groups). Sharing instances must use identical TP, PP, PCP, DCP, and interleave settings, and omit `--prefix-match-unit`. See [Mooncake Layerwise KV Cache Pooling](mooncake_layerwise_adaptation_and_optimization.md#decode-context-parallelism-dcp) and [Mooncake Layerwise Hybrid Attention](mooncake_hybrid_attention.md#prefill-context-parallelism-pcp) for details.

### Verifying the Feature

1. Check the startup logs to confirm PCP and/or DCP took effect:

   ```bash
   # Confirm resolved PCP / DCP sizes
   grep -oE "(prefill|decode)_context_parallel_size['\":= ]+[0-9]+" <serve-log> | tr -d "'" | sort -u

   # Confirm worker rank assignment and KV cache capacity
   grep -m 1 "assigned as DP rank" <serve-log>
   grep -m 1 "KV cache size:" <serve-log>
   ```

   Expected output (for example, `TP=2, PCP=4, DCP=1` with `DP=2`):

   ```text
   decode_context_parallel_size=1
   prefill_context_parallel_size: 4
   ... rank 0 in world size 16 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ...
   ... NPU KV cache size: 879,223 tokens, Maximum concurrency for 131,072 tokens per request: 6.71x
   ```

   Verify that the reported sizes match your launch arguments, `world size` scales by `PCP`, and `NPU KV cache size` increases relative to a `DCP=1` baseline under the same TP and memory budget. When KV transfer uses automatic interleave resolution, `grep -m 1 "cp_kv_cache_interleave_size" <serve-log>` also shows the adjusted block size.

2. Send a test request to verify end-to-end generation:

   ```bash
   curl http://<ip>:<port>/v1/completions \
       -H "Content-Type: application/json" \
       -d '{
           "model": "<served-model-name>",
           "prompt": "Explain how context parallelism helps serve long-context prompts.",
           "max_tokens": 64,
           "temperature": 0
       }'
   ```

   Expected result: HTTP 200 with a non-empty `choices` field.

## Configuration Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--prefill-context-parallel-size` (`prefill_context_parallel_size`) | int | `1` | No | `>= 1` | Number of PCP ranks. Values `> 1` multiply the worker world size (`PCP × TP × PP × DP`). Must be `1` on the decode (`kv_consumer`) node in P/D disaggregation. |
| `--decode-context-parallel-size` (`decode_context_parallel_size`) | int | `1` | No | `>= 1` | Number of DCP ranks sharding KV cache along the sequence dimension. Must be `1` for GQA/MQA targets; see [Standalone DCP](#dcp-usage) and [Combining PCP and DCP](#combining-pcp-and-dcp) for valid sizes. |
| `--cp-kv-cache-interleave-size` (`cp_kv_cache_interleave_size`) | int | `1` | No | Positive divisor of `block_size` | Consecutive KV tokens assigned to one DCP rank before rotating. With DCP and KV transfer enabled, omit this flag (and legacy `--dcp-kv-cache-interleave-size`) to auto-resolve to the final KV cache block size. |
| `additional_config.enable_pcp_embedding_lmhead_weight_sharding` | bool | `true` | No | `true` / `false` | Shards embedding and LM Head weights across `TP × PCP` when `PCP > 1`. Set to `false` if incompatible with batch-sharded sampling or other weight-sharding options. See [Additional Configuration](../configuration/additional_config.md). |
| `additional_config.enable_pcp_o_proj_weight_sharding` | bool | `true` | No | `true` / `false` | Shards O-projection weights across PCP ranks on supported backends when `PCP > 1`. Auto-disabled with a warning if unsupported; incompatible with fine-grained TP on the same modules. |

## Tuning Suggestions

| Scenario | Key Parameters | Recommendation | Notes |
| --- | --- | --- | --- |
| Long-prompt TTFT bottleneck | `--prefill-context-parallel-size` | Increase `PCP` on Prefill to split prefill tokens across additional ranks. | Respect head-divisibility limits (`TP × PCP`) on hybrid models and keep `PCP = 1` on the decode node in P/D disaggregation. |
| KV-cache memory pressure (decode or pooled prefill) | `--decode-context-parallel-size`, `--cp-kv-cache-interleave-size` | Enable DCP on supported backends (see the [DCP compatibility table](#decode-context-parallel)) and set `--cp-kv-cache-interleave-size` to `--block-size` when running without KV transfer. | Sparse SFA standalone DCP requires `DCP == TP` and overrides interleave to `block_size`. |
| Choosing `DCP = PCP` vs `DCP = PCP × TP` when stacking | `--decode-context-parallel-size` | Start with `DCP = PCP` to shard KV across PCP ranks without cross-TP query/output exchange; use `DCP = PCP × TP` when maximum KV capacity is needed. | Higher DCP increases collective exchange during decode attention; check the [DCP compatibility table](#decode-context-parallel) for backends limited to `DCP = PCP`. |

## FAQs

**For general installation, environment, and deployment issues, please refer to the [Public FAQ](../../faqs.md). The following only includes troubleshooting issues specific to Context Parallel.**

### Issue 1: Startup fails with `"Decode Context Parallelism (DCP) is not supported for GQA/MQA models with this attention backend."`

**Problem Description**: Starting a GQA/MQA target model with `--decode-context-parallel-size > 1` fails with this `ValueError`.

**Cause Analysis**: Target-model DCP support for GQA/MQA models has been removed ([RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305)).

**Solution Steps**:

1. Set `--decode-context-parallel-size 1` (or omit it) for GQA/MQA target models.
2. To accelerate long prompts on GQA models, use `--prefill-context-parallel-size > 1` with `DCP = 1`.

### Issue 2: Startup fails with a DCP KV-cache interleave size error when KV transfer is enabled

**Problem Description**: Enabling DCP with P/D disaggregation or KV pooling raises `ValueError: DCP with P/D disaggregation or KV pooling requires the interleave size to match the KV cache block size` (or `Mooncake DCP requires the interleave size to divide the KV cache block size and be a positive multiple of the kernel block size`).

**Cause Analysis**: `--cp-kv-cache-interleave-size` or the legacy `--dcp-kv-cache-interleave-size` does not match the resolved KV cache block size (or prevents automatic resolution).

**Solution Steps**:

1. Remove legacy `--dcp-kv-cache-interleave-size` if set.
2. Omit `--cp-kv-cache-interleave-size` to let vLLM Ascend resolve it automatically, or set it explicitly to `--block-size` (or a valid kernel-block multiple where supported).

### Issue 3: Startup logs an `"O-projection weight sharding is unavailable"` warning under PCP

**Problem Description**: The server starts with PCP enabled, logs a warning that O-projection weight sharding is unavailable, and falls back to unsharded O-projection weights.

**Cause Analysis**: The active quantization/weight method or PCP partition does not support O-projection sharding, or fine-grained TP is enabled for the same modules.

**Solution Steps**:

1. Check the reason printed in the warning (`(...); using unsharded O-projection weights`).
2. If unsharded weights fit in HBM, set `"enable_pcp_o_proj_weight_sharding": false` in `--additional-config` to silence the fallback warning; otherwise disable conflicting fine-grained TP on those modules.
