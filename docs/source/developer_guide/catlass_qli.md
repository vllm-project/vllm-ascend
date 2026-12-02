# CATLASS MXFP8 lightning indexer

The optional CATLASS QLI backend accelerates sparse index selection on Ascend
950 (architecture 3510). It supports prefill, chunked prefill, decode and mixed
batches. Install the pinned compiler and enable the typed configuration:

```bash
pip install ascend-catlass==2.3.0
vllm serve MODEL --attention-config.indexer-kv-dtype fp8 \
  --additional-config '{"ascend_fusion_config":{"fusion_ops_catlass_qli":true}}'
```

The dependency is also available through `vllm-ascend[catlass]`. CATLASS 2.2.1
lacks the BF16 FMA interface used by the new kernel. The option defaults to
`false`; eligible configurations with the wrong dependency fail at startup.
QSFA can be enabled independently with `fusion_ops_catlass_qsfa` in the same
`ascend_fusion_config` object. Existing QSFA-only installations using
`ascend-catlass-dsl==2.2.1` remain supported.

## Quantization and eligibility

QLI requires TP1, DCP1, 32 query heads, head dimension 128, 128-token pages and
top-k 2048. PCP uses the existing KV exchange and local query metadata. HiSparse,
INT8, MXFP4, other geometries and other devices retain their existing path.

Enabling this option changes eligible QLI query and key quantization from
per-token FP8 with FP32 scales to MXFP8 E4M3 with one E8M0 scale per 32 values
(`quant_mode=3`). A key still occupies 128 data bytes plus four scale bytes.
This is a different numerical format: do not reuse populated caches or transfer
them between workers with different QLI settings. Restart all participating
workers with matching settings. The SFA cache format is unaffected.

The optimized QK/head accumulation uses the supplied BF16 handoff and FMA path.
Indices near the top-k threshold can differ from the native implementation.
Tests check causal bounds, uniqueness, valid counts and selected-score accuracy
against an independent FP32 reference. Model-level accuracy should be assessed
for the intended deployment before changing the default.

Unsupported dispatch inputs retain native QLI with the same MXFP8 format.
The native fallback never interprets E8M0 bytes as FP32 per-token scales.
Page-strided key/scale views are supported directly, including shared hybrid
pages; the integration does not copy the whole KV pool.

## Runtime and verification

Each node logs `Executing CATLASS MXFP8 lightning indexer.` after its first
successful call (vLLM logs this on the local leader). Device traces contain
`qli_v2_metadata_plan` and `qli_v2_single_main`. Configuration alone is not
execution evidence.

Eligible layers sharing the same metadata object, geometry and stream reuse
one read-only plan within a model forward. The first consuming layer refreshes
the plan on every visit, including repeated warmup and FULL graph capture under
the same context. A captured planner reads live lengths on every replay.
Different metadata groups, streams, capacities and physical query/batch buckets
remain separate. Standalone calls and piecewise captures generate their own
plans. This avoids sharing a producer across independently replayable graphs.

Layer outputs and writable workspaces remain invocation-local. Plan results
are never cached across forward contexts or inferred from tensor addresses
alone. Compiled artifacts are cached separately (at most 128 variants per cache).
Cold compilation is serialized across processes sharing the compiler cache.
Actual device cube-core counts determine the grid, avoiding a global barrier
that waits for unavailable cores.

Workspace includes a two-byte score matrix of shape `[query_rows, aligned_K]`,
where `aligned_K` is the page-table capacity rounded to 256. For 2048 local
query rows and a 135k capacity this is approximately 553 MB, plus top-k and
metadata buffers. This allocation uses capacity, not a device-to-host read of
the current request length. Query-row and capacity changes can compile new
variants, so warm the intended workload before measuring steady-state latency.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/attention/test_catlass_qli.py
pytest -q tests/e2e/pull_request/one_card/test_catlass_qli.py
```

The kernel port and original-source hashes are under
`vllm_ascend/ops/catlass/qli/`. See its README for the source revision and port
changes.

## PCP query compilation buckets

PCP prefill rounds the physical query extent up to a power of two, with a minimum of 64 rows. Query and MXFP8 scale bytes are preserved; padded rows and weights are zero-filled. Live device query boundaries and key lengths remain unchanged, so padding adds no valid queries. The returned indices retain the original physical query extent. Decode and non-PCP dispatch keep their existing shapes.

The buckets bound query-extent specializations across changing chunk tails; batch and KV-layout variants still need compilation on first use. Padding increases scratch capacity to the bucket size, and this cost must be included in end-to-end measurements. It does not enable prefix/KV reuse.

### Stable PCP batch layouts

PCP also rounds the physical sequence count up to a power of two, with a minimum of eight. Additional sequences have repeated final device query boundaries, zero key lengths and zero block-table rows. No valid queries or keys are added. The batch extent and derived planner workspaces are therefore stable within a bucket. The original KV pool and its page strides are retained. Non-PCP dispatch is unchanged.

Cache reuse requires a complete signature, including query/batch buckets and KV geometry. A new bucket or different KV layout still needs its first compilation. Serving warmup must cover its supported shape domain on every worker before declaring a compilation-free measurement interval. Compiler API miss logs distinguish in-process reuse from a possible disk cache load; artifact timestamps alone are insufficient.
