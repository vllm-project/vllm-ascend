# Strided cache page copy

## Description

- **Function**: gather selected logical pages into compact scratch storage and
  scatter a completed snapshot into distinct, privately writable cache pages.
  Padding between pages or inner axes is neither copied nor overwritten.
- **Formula**: `scratch[i, ...] = cache[indices[i], ...]` for gather, and
  `cache[indices[i], ...] = scratch[i, ...]` for scatter.
- **Algorithm flow**: validate metadata, tile selected logical pages, and copy
  integer bit patterns at addresses derived from the actual cache strides.
  Separate gather and scatter launches preserve sources during permutations.
- **Supported modes**: eager execution. Historical device validation used an
  Ascend A3 experimental deployment; A2, 950PR/950DT, graph capture and replay
  remain unvalidated. Device vector-core count is queried, not hardcoded.

## Parameters

| Parameter | Direction | Meaning | Dtype | Layout |
| --- | --- | --- | --- | --- |
| `cache` | Input/output | Logical pages; scatter mutates selected destinations | BF16, FP32 | Rank 3 or 4; positive ordered strides |
| `indices` | Input | Selected page IDs | INT32, INT64 | Rank 1; positive stride |
| `scratch` | Input/output | Gather output or completed scatter snapshot | Same as cache | Contiguous `[len(indices), *cache.shape[1:]]` |

Public wrappers are `can_copy_strided_pages`, `gather_strided_pages` and
`scatter_strided_pages`. Callers never launch `_copy_pages_kernel` directly.

## Constraints

- Pages and inner axes must not overlap. Positive strides may contain holes.
  Transposed, overlapping or unsupported metadata is declined before writes.
- All page IDs must be in range. Repeated source IDs are supported; scatter
  destination IDs must be distinct and privately owned. These are caller
  contracts, not GPU-to-CPU uniqueness/range checks in the hot path.
- Scratch cannot share storage with the cache or indices. Empty selections
  perform no launch and no write.
- BF16 and FP32 are transferred through integer pointers, preserving signed
  zero and nonfinite payloads exactly. No floating-point arithmetic is applied.
- Complete all related gathers before any scatter. The caller must preserve
  current-stream ordering and bound selected-page scratch memory.
- No warmup or graph integration is installed by this extraction. A consumer
  must validate and warm its required variants before graph capture.

## Origin and differences

This is a new Ascend selected-page copy primitive, extracted without changing
the kernel from the measured GDN APC experiment. General `index_select` and
`index_copy_` remain the caller's fallback. The kernel copies only selected
logical elements and does not materialize the entire strided cache.

The existing HY4 paged-field helper operates on its byte-row/page-table
contract; it does not provide this BF16/FP32 rank-3/rank-4 gather-and-scatter
snapshot interface.

`vllm_ascend.ops.gdn_tree_apc` provides opt-in GDN state-linearization helpers.
The convolution timeline and accepted-path selection retain the reference
semantics; only selected-page movement changes. The single-request wrapper
also copies its outer convolution page directly, including tail batches.

The GDN caller supplies matching `[requests, nodes]` page/path tables, or
matching nonempty vectors to `linearize_gdn_tree_request`. The convolution
width is at least two and the canonical timeline has at least
`width - 2 + nodes` rows. As in the reference, unused path entries are clamped
to valid node coordinates. Temporal destination pages must be distinct across
the whole batch. The single-request wrapper qualifies convolution and temporal
copies independently; the batch helper uses the reference transaction if
either cache is unsupported. Callers bound batch scratch allocation.

```python
from vllm_ascend.ops.gdn_tree_apc import linearize_gdn_tree_request

linearize_gdn_tree_request(
    conv, temporal, pages, path, width, dim_first, use_strided_page_copy=True
)
```

**Integration dependency:** the measured caller belongs to the unmerged
[Qwen4 tree adapter, PR #29384](https://github.com/vllm-project/vllm-ascend/pull/29384).
This extraction does not install a new model hook, enable a configuration key,
or change existing main-branch inference dispatch. Caller integration and an
end-to-end rerun of the extracted revision are prerequisites for deployment.

## Test cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/test_gdn_tree_apc.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_strided_page_copy.py
```

CPU tests compare complete backing storage against the Torch reference across
permutations, repeated sources, convolution layouts and reused state. Explicit
CPU copy oracles test the opt-in caller branch; they are not NPU evidence.

The NPU test covers padded recurrent and convolution pages, selected-page
permutations, repeated sources, nonfinite bits and untouched padding. It also
includes production-shaped layouts. Tests added by this extraction must be run
on the candidate revision before merge; historical results below do not claim
that the new test file has already run on an NPU.

Historical operator evidence for the identical kernel SHA-256
`3e2a4c775ba9f9f0c99209dd871f7eb1057d2e3fa956ef68f34cfb0fea515450`:
18 synthetic cases and three APC caller cases passed with 76 real launches and
bitwise backing-store comparisons. That record explicitly left the complete
live-stride matrix pending. Later service checks confirmed eligible dispatch
and real kernel launches, not a replacement for missing numerical coverage.

## Experimental serving evidence

These are completed **prototype integration** runs, not a performance claim
for native linear DFlash or for this extraction running alone on main.

| Condition | Value |
| --- | --- |
| Target / draft | Qwen4-35B-A3B W4A8 / BF16 DFlash2, HC-mix, candidate pool 64 |
| Speculation | K7 fixed chain inside the experimental tree-verification framework |
| Deployment | PD disaggregation, four A3 dies in total; two dies per physical card |
| Prefill | PP2, TP1, DP1, EP enabled; ordinary MTP1 |
| Decode | PP1, TP1, DP2, EP enabled; two dies / one physical card |
| Mode | Eager, prefix caching enabled, HiSparse disabled |
| Workload | Input 16,384 tokens; output 1,024; eight requests; concurrency eight |
| Actual templated input | 16,407 tokens |
| Client | Existing `aisbench_test.py`; unchanged script and frozen prompts |

| Metric | Before | After |
| --- | ---: | ---: |
| Completed requests / output tokens | 8 / 8,192 | 8 / 8,192 |
| Mean TPOT | 290.8 ms | 75.2 ms |
| P90 TPOT | 409.7 ms | 102.7 ms |
| Output throughput | 19.2174 token/s | 72.7638 token/s |
| Whole-case duration | 426.280 s | 112.583 s |
| Mean submitted length, including bonus | 4.36151 | 4.00000 |

Observed throughput increased 3.79 times and mean TPOT decreased 74.1%.
Throughput is total completed output divided by whole-case elapsed time,
normalized to the one decode card; it is not a selected decode-only window.
The complete PD deployment uses two physical cards.

### How the measurements were taken

1. Prepare the same target/draft weights, PD topology, eager mode and frozen
   prefix-cache dataset. Keep other experimental routing and state handling
   unchanged. The two prototype source snapshots are identified in the private
   measurement archives, whose checksums are recorded below.
2. Baseline uses the general indexing path. The optimized integration enables
   `use_strided_page_copy=True` for GDN APC batch and single-request/tail copies.
   Unsupported metadata retains the reference path. Canonical identity-prefix
   skipping and fused PLE are disabled in both measurements.
3. Prime the frozen prefix with four untimed 32-token requests. Check both
   decode ranks' actual copy/routing flags. Stop copy observers and freeze
   diagnostic counters before timing; prime tokens are not benchmark results.
4. Route the following request workload through the PD proxy, replacing its
   port placeholder. The full command intentionally uses N8/C8, not C64:

   ```bash
   python3 aisbench_test.py \
     --input_len 16384 --output_len 1024 \
     --data_num 8 --concurrency 8 --request_rate 0 \
     --dataset_type prefix_cache --repeat_rate 1.0 \
     --host_port <PD_PROXY_PORT> --npu_num 1 \
     --summarizer_mode non_stable
   ```

5. Wait for all eight responses and verify 8,192 generated tokens and zero
   failed requests. Use AISBench's complete-case TPOT and throughput. Record
   native draft/accepted-token counters separately; their submitted-length
   statistic includes the target bonus and is not an accuracy score.

Both measurements used client SHA-256
`c1cc11bed19a75a4d77ef8189e814fff236c584a96ca38798411fe98ee7de0c2`.
The original client is an external experiment dependency, not a script newly
provided by this PR; use the archived client revision for exact reproduction.

Frozen question/prefix dataset SHA-256 values are
`32810c53124f526fc12dfa98bd791663e660af6e7e1992188425679988e40566` and
`3abcf35fdaf1c435fd225fd4c840f1b0b3115faab126c0200813d5418081fae5`.
The earlier/later measurement archive SHA-256 values are
`e57dd99fb83df0115dfb52495fb61c36b29b96ac60f131da318beb3fcf5ca4fc` and
`dabdde6e39f946c5732b514af666e34b5a1e7e15967f6ac5456a91d262999e86`.
These identify retained raw evidence, not publicly downloadable artifacts.

### Limits of the evidence

- One completed run per state, on separate service generations; no alternating
  multi-run A/B, variance analysis or formal regression pass is claimed.
- The accepted length changed, and output-token equality / model task accuracy
  was not established by these performance runs.
- Exact historical CANN, Torch/NPU versions and device SKU were not captured in
  the retrieved measurement bundle; do not infer them from today's environment.
- N256/C64, 128K-input before/after, graph replay and other hardware have no
  equivalent complete comparison here. No gain from adding tree branches is
  claimed.
