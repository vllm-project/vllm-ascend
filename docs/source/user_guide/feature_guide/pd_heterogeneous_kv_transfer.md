# Model-Aware PD Heterogeneous KV Transfer

MooncakeConnectorV2 can transfer a Prefill (P) KV cache to a Decode (D)
worker that uses a different physical KV representation. Each worker advertises
its model-aware `layout_kind` during the metadata handshake. The consumer
selects either the existing homogeneous direct-DMA path or a registered
heterogeneous converter from the source/target layout pair.

The heterogeneous path is opt-in. The default keeps conversion disabled and
uses direct DMA only when both peers advertise a matching layout and pass the
physical-layout checks. Select this connector on both services. With the switch
disabled, only physically compatible same-layout peers can transfer directly.
Different layouts are rejected because their buffers cannot safely use direct
DMA.

## Enable Heterogeneous Transfer

Set `enable_heterogeneous_kv_transfer` to `true` in
`kv_connector_extra_config` on both P and D. Keep the existing `prefill` and
`decode` parallelism values aligned with the actual deployments.

P producer configuration:

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "enable_heterogeneous_kv_transfer": true,
    "prefill": {"dp_size": 2, "tp_size": 4},
    "decode": {"dp_size": 4, "tp_size": 1}
  }
}
```

D consumer configuration:

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "enable_heterogeneous_kv_transfer": true,
    "prefill": {"dp_size": 2, "tp_size": 4},
    "decode": {"dp_size": 4, "tp_size": 1}
  }
}
```

Add the normal deployment-specific `kv_port`, engine ID, network settings, and
model arguments to each service. These snippets show the connector fields
relevant to route selection.

### Staging Pool Sizing

The consumer allocates one staging pool per worker before the first transfer.
Both keys are optional and default to the values that were previously
hard-coded, so omitting the section keeps the existing behaviour:

| Key | Default | Range | Meaning |
| --- | --- | --- | --- |
| `staging_buffer_count` | `8` | `1`–`32` | Number of staging buffers, each with its own NPU stream. `1` falls back to the serialized path that converts one block per batch. |
| `staging_batch_blocks` | `64` | `1`–`512` | Blocks converted per batch. Ignored when `staging_buffer_count` is `1`. |

```json
"kv_connector_extra_config": {
  "enable_heterogeneous_kv_transfer": true,
  "heterogeneous": {
    "staging_buffer_count": 4,
    "staging_batch_blocks": 32
  }
}
```

Constraints:

- Only the consumer allocates staging. A producer accepts the section and
  ignores it, so P and D can share one template.
- Both values must be JSON integers. Unknown keys, wrong types, and
  out-of-range values fail during startup instead of being clamped.
- The section is ignored with a warning when
  `enable_heterogeneous_kv_transfer` is not enabled.
- Memory per worker is
  `staging_buffer_count × max(group block sizes) × staging_batch_blocks × 1154`
  bytes, where 1154 covers one BF16 canonical row plus the INT8 indexer key and
  its FP16 scale, plus a 2 MiB alignment scratch. The startup log prints the
  effective values and the resulting size.
- More buffers overlap writeback better but increase memory and AIV contention.
  Larger batches reduce the number of READs and events but lengthen each
  conversion burst, which can disturb decode latency.

## Route Selection

The consumer resolves the route using the P `layout_kind`, its local D
`layout_kind`, and the switch advertised by both services.

| P layout | D layout | Both services enabled | Route |
| --- | --- | --- | --- |
| Same model, schema, and physical encoding | Same layout | Either setting | Homogeneous direct DMA, after physical-layout validation |
| `deepseek_v4_flash.dsa.int8_bf16.v1` | `deepseek_v4_flash.dsa.fp8_packed.v1` | Yes | Registered DeepSeek V4-Flash DSA converter |
| Different layouts | Different layouts | At least one side disabled | Rejected before DMA |
| Pair with no registered converter | Any different layout | Yes | Rejected before DMA |

The switch does not force conversion. Matching layouts continue to use the
homogeneous path even when the switch is enabled.

## Layout Identity and Handshake

The connector generates `layout_kind` after registering the local KV cache.
Its format is:

```text
<model_family>.<cache_schema>.<physical_encoding>.v<layout_version>
```

Examples include:

```text
deepseek_v4_flash.dsa.int8_bf16.v1
deepseek_v4_flash.dsa.fp8_packed.v1
glm5_next.kda.fp8_e4m3fn.v1
```

The model family and cache schema prevent equal dtypes from routing unrelated
models through the same converter. DeepSeek V4-Flash, V4-Pro, and V4.1 receive
distinct model-family identities. The current converter is registered only for
V4-Flash. The physical encoding summarizes cache component dtypes. Detailed
metadata still supplies tensor names, regions, offsets, shapes, strides,
dtypes, cache groups, component indices, physical block lengths, and group
block sizes for compatibility checks and conversion.

The D consumer sends its target layout and switch state with the metadata
request. The P producer independently resolves the source/target pair and
returns its route decision with the source metadata. The D consumer computes the
route again and requires the producer's response to agree. Heterogeneous
conversion also requires versioned per-group metadata from both sides. A
disagreement, missing metadata, disabled switch, or unsupported pair stops the
request before any KV DMA is submitted.

The former `MooncakePDHeterogeneousConnector` name remains a compatibility alias for `MooncakeConnectorV2`. New deployments should use the V2 name.

This connector requires both services to negotiate their layout metadata before
the transfer. Use the existing `MooncakeHybridConnector` for deployments that
need its legacy handshake. Legacy DSA layout labels are scoped to the DeepSeek
V4 profile during migration and are never used to route another model by dtype
alone.

## Isolated Transfer Paths

The route decision has three outcomes:

- `homogeneous` calls only the existing direct-DMA implementation. The
  connector validates physical block lengths, strides, group block sizes, and
  available per-group component metadata first.
- `heterogeneous` calls only the converter registered for the exact source and
  target `layout_kind` pair. DeepSeek V4-Flash currently uses the existing
  INT8/BF16 source conversion into the A5 FP8 packed cache.
- `unsupported` fails the transfer before either data path runs.

Conversion errors propagate through the existing request failure handling and
never retry the request through direct DMA. The consumer marks affected blocks
invalid after all pulls finish and sends the normal producer completion signal.

GLM5.3 and other model families receive model/schema-aware layout identities,
but no heterogeneous converter is registered for them yet. Same-layout peers
can use direct DMA when their physical metadata validates. Different layouts
are rejected until a model-specific source/target converter is implemented and
registered.

## Accuracy Validation

Conversion accuracy is checked in two layers before the service-level
evaluation.

Converter numerics are covered by
`tests/ut/distributed/kv_transfer/kv_p2p/test_heterogeneous_indexer_precision.py`. The test extracts
the indexer dequantization expression from the converter source and compares it
against an FP64 reference over every INT8 value across the FP16 scale range. The
scale must be multiplied in FP32 and rounded once, at the final BF16 write-back;
rounding the scale to BF16 before the multiplication already shifts the product.

The end-to-end check runs an A2 Prefill (W8A8) to A5 Decode (FP8, MTP enabled)
deployment of `DeepSeek-V4-Flash-w8a8-mtp` and evaluates it with `ais_bench` in
generation mode through the OpenAI-compatible chat endpoint:

```bash
ais_bench --models vllm_api_general_chat --datasets gpqa_gen_0_shot_str
ais_bench --models vllm_api_general_chat --datasets aime2026_gen_0_shot_str
```

| Dataset | Version | Metric | Mode | Score |
| --- | --- | --- | --- | --- |
| GPQA_diamond | 07ea2e | accuracy | gen | 88.38 |
| aime2026 | a9b1e7 | accuracy | gen | 96.67 |

The two sides do not hold identical weights: Prefill runs W8A8 while the A5
Decode path uses FP8 weights. An A5 single-node deployment is therefore a
business-level reference, not a bitwise golden. Compare at dataset-accuracy
level, and audit the evaluator's answer extraction before attributing a gap to
the transfer path.
