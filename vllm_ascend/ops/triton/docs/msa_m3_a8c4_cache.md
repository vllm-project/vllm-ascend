# MiniMax-M3 A8C4 dual-format cache (experimental)

## Function and interface

This model-specific path targets MiniMax-M3/M3.1 sparse attention on Ascend 950.
Enable it with `--kv-cache-dtype fp8` and
`--additional-config '{"sparse_attention_quant_config":{"enable_a8c4":true}}'`.
The typed additional configuration defaults to `false`: ordinary FP8 and BF16
cache behavior is preserved. An FP8 dtype alone cannot select a different page
layout, so this experimental layout needs a separate explicit opt-in.

To decode selected target-model layers from FP8 instead of FP4, set zero-based
global layer IDs (also when using pipeline parallelism):

```bash
--kv-cache-dtype fp8 \
--additional-config '{"sparse_attention_quant_config":{"enable_a8c4":true,"fp8_decode_layer_ids":[0,1,58,59]}}'
```

These example IDs illustrate the setting; they are not validated sensitive layers.

An empty list keeps all sparse layers on A8C4. IDs must be unique integers in
`[0, num_hidden_layers)`, and a nonempty list requires `enable_a8c4=true`.
Restart the service after changing the list. The setting only selects the
decode read format: prefill, dual-format allocation and both cache writes stay
unchanged. It does not save cache memory or change weight quantization, the
indexer or the DSpark draft's cache. FP4 and FP8 decode use separate persistent
GBSA schedules even when their layer geometry matches. PD peers still exchange
the same complete dual-format pages; the decode side selects which region to read.

`a8c4_cache_views` aliases matching FP8 K/V planes of shape
`[blocks, 128, kv_heads, 256]`. Logical head size remains 128. Each plane stores
an FP8 region, packed FP4 E2M1 region and BF16 per-token/group-16 scales, followed
by padding. Per token/head, K+V payload is 416 bytes and reservation is 512 bytes.
This intentionally retains FP8 for prefill; it does **not** reduce the cache
reservation relative to the native FP8 layout.

`dual_cache_scatter` accepts BF16 K/V `[tokens, kv_heads, 128]` and int64 slots.
Negative slots are padding. Nonnegative slots must fit the allocated block range,
and active slots must be unique. It mutates only the selected FP8/FP4/scale rows.
Input values must be finite. Group scale is `amax / 6`, rounded to BF16, with
scale 1 for all-zero groups. Quantization uses nearest-even E2M1 rounding; two
adjacent logical values occupy the low and high nibble of each uint8 byte.

The normal fused `minimax_qknorm_rope_cache` producer calls the same inlined FP4
store, and emits FP8 Q for pure decode. Thus the fused path adds no separate
packing/scaling launch. The unfused model path uses `dual_cache_scatter`.
Mixed prefill/decode batches retain BF16 Q and convert the decode slice to FP8.

## GBSA and compatibility

Decode passes FP8 Q, packed uint8 K/V, separate BF16 scales, quantization mode 8
and BF16 output to CANN GBSA. CANN's PyTorch bridge must explicitly wrap packed
uint8 storage as `ACL_FLOAT4_E2M1`, doubling the final logical dimension and
converting element strides/offsets to nibble units. Ordinary uint8 tensor dispatch
is insufficient. Requires the A8C4 GBSA/metadata operator from
[CANN ops-transformer PR 16153](https://gitcode.com/cann/ops-transformer/pull/16153)
at commit `25e53d6c502f7a8c20e258ad4448e35a33a15d4e`, including its mode-8
PyTorch bridge. No private filesystem paths are used.

Prefill reads the FP8 region. The dense prefill fallback materializes contiguous
FP8 pages, so prefill memory/time overhead remains to be measured. Union prefill
is disabled with this option. Pipeline parallelism and multi-node execution do
not change the rank-local page layout. Context parallelism remains unsupported.

For PD, use `MooncakeConnectorV1` and set the option identically on P and D.
Prefill and Decode TP sizes must match: splitting a dual-format physical page
for a different TP layout would split its FP8, FP4 and scale regions incorrectly.
The connector transfers each complete physical K/V page, including FP4 data and
BF16 scales, using its existing layer-name mapping across PP partitions. For
example, a TP4/PP2 producer can send to a TP4/PP1 consumer whose DP group spans
two hosts. A layout identifier in the handshake rejects mismatched peer options
before any data copy. Native peers that omit the identifier remain compatible
with native caches; all A8C4 peers must include this change.

P and D must also use the same cache block size and index-cache configuration.
Both retain the full dual-format reservation; PD does not reduce its memory
overhead. Other connectors and asymmetric TP require their own physical-page
transfer/reformat contract.

## Validation

CPU tests check allocation accounting, alias boundaries, nonzero storage offsets,
multiple KV heads, malformed layouts, default behavior and configuration guards.
Connector tests cover PP2-to-PP1 layer mapping, noncontiguous block remapping,
padded page strides, complete FP8/FP4/scale copies and peer-layout rejection:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/triton/msa/test_msa_m3_a8c4_cache.py \
  tests/ut/test_sparse_attention_quant_config.py \
  tests/ut/distributed/kv_transfer/kv_p2p/test_mooncake_connector.py
```

NPU producer tests use an independent CPU nearest-even reference, including zero
groups, invalid slots, block boundaries, untouched padding and pure-decode token
counts 1/8/224. Packed integers and scales from standalone scatter require exact
equality. Fused normalization permits 2% packing-boundary mismatches and 2% scale
relative error, with FP8 Q absolute tolerance 0.25. These producer checks do not
establish model-level FP4 accuracy.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_a8c4_cache.py
```

Prior r114 single-node validation used TP4/DP2, DSpark K7, input 131072/output
1920, C56/N109. All 109 requests completed; a 4.0009386-second stable window
contained 4442 mode-8 GBSA and 4442 fused producer calls on every rank, with zero
standalone FP4 packing/scattering or Q-shaped Cast/Clip calls. This is dispatch
evidence, not a baseline speedup measurement. The rebased PR and opt-in guards
still require fresh NPU/graph replay, model accuracy, prefill cost and performance
regression validation before merge. BF16 versus FP4 model accuracy and full
cross-host PD acceptance are unverified.

A fresh r139 deployment overlay containing this change and PR #22283 passed
367 targeted CPU tests (14 existing storage-registration cases conditionally
skipped) and 123 NPU operator cases: nine A8C4 cases and 114 MXFP4/index-cache
cases. Two independent NPU processes also transferred 16 complete physical pages
with Mooncake Ascend Direct. All FP8/FP4/BF16-scale bytes matched, and untouched
pages and registration padding were preserved. That local transfer check covers
the physical payload. A TP4/PP2 producer with DSpark K7, W4A4 weights and the
Mooncake connector also completed startup and a generation request in the same
overlay. These checks do not establish cross-host model accuracy or PD
performance. Main-based full-suite and graph-replay coverage remain for CI.

## JIT specialization

Head counts, head dimension, block strides, cache dtype and the A8C4/query-FP8
flags specialize the existing fused producer. Tensor data and slot contents are
runtime inputs; changing token count/stride/alignment may select another variant.
The fallback scatter specializes head counts and strides. No new warmup registry
or mutable module state is introduced. Startup-versus-serving compilation counts
on a model evaluation workload remain to be collected; a kernel launch count is
not a compilation count.

## Draft isolation and multi-head packing

The A8C4 option applies to the target model. DSpark draft construction keeps
its own native cache format, including BF16 drafts, without changing the target
configuration. Both typed configuration validation and config reconstruction
mask this target-only option inside the existing draft context.

FP4 packing processes one KV head per tile to avoid incorrect packed bytes
from the Ascend compiler lowering of multi-head reductions. The public wrapper
and page layout are unchanged. KV head count remains a compile-time parameter;
the head loop introduces no device-to-host synchronization or new runtime state.
Regression coverage includes one- and four-head scatter and fused production
paths, cache padding, and draft-scope restoration after exceptions.
