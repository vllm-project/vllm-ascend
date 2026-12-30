# Sampling-mask packing (`SamplingMaskTensors.from_logits`)

## Description

- **Function**: identifies finite logits for committed tokens, emits bounded
  compact token IDs and exact packed masks into request-major output rows, and
  counts the kept vocabulary entries.
- **Python entry point**: `sampling_mask_from_logits_npu` in
  `vllm_ascend/ops/triton/sample/sampling_mask.py`.
- **Triton kernel**: `_pack_sampling_mask_kernel_ascend`.
- **Integration**: `vllm_ascend/triton_kernel_overrides.py` registers the
  wrapper as `SamplingMaskTensors.from_logits` via the kernel dispatcher.

For request `r`, output slot `s` and vocabulary index `i`, the keep condition is:

```text
output_row = r * rows_per_request + s
source_row = cu_num_logits[r] + s
is_active = s < num_sampled_tokens[r]
keep[output_row, i] = is_active and isfinite(logits[source_row, i])
```

The output bit layout is:

```text
packed_mask[output_row, i // 8] bit (i % 8) = keep[output_row, i]
counts[output_row] = sum_i keep[output_row, i]
```

The compact output width is bounded to the upstream limit:

```text
compact_width = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
token_ids[output_row, :min(counts[output_row], compact_width)]
    = finite token IDs of output_row in ascending order
```

An inactive slot has a zero mask and count. Its logits load is masked and
filled with negative infinity, so slots without a source row are not read.
Vocabulary tails that are not divisible by eight do not contribute bits or counts.

## Data flow

The kernel processes one reserved output row per Triton program and scans its vocabulary in
4096-element blocks:

```text
logits tile [4096]
    -> finite and active mask [4096]
    -> compact ID path: where(keep, -token_id, finite sentinel) -> contiguous key writes
    -> reshape [512, 8]
    -> transpose [8, 512]
    -> multiply by bit weights [8, 1]
    -> reduce axis 0
    -> packed bytes [512]
    -> int32 sum -> row count
```

The transpose makes the eight bits for 512 output bytes the reduction axis.
The bit weights are compile-time constants, so the packing lowers to vector
transpose, multiply, and reduction operations instead of a tensor-wide loop of
variable shifts.

For compact IDs, the wrapper bounds its temporary float32 `token_id_keys`
buffer to `_MAX_KEY_BUFFER_BYTES = 64 MiB`. It processes the reserved output
rows in chunks of `rows_per_chunk = max(1, 64 MiB // (vocab_size * 4))` and
reuses one `[min(num_output_rows, rows_per_chunk), vocab_size]` buffer. Each
chunk passes its global `row_start` to the kernel: request/slot mapping, packed
mask bytes and counts use the global output row, while the keys use the local
chunk row. `torch.topk(token_id_keys[:chunk_rows], compact_width, dim=1,
largest=True, sorted=True)` then copies its indices into the matching slice of
the preallocated int32 `token_ids`; the last chunk may be smaller. Chunk
boundaries may fall inside a request's reserved slots. All chunk sizes depend
only on static shapes, so the same loop is captured by NPUGraph.

The kernel writes `-token_id` for finite entries and float32's lowest finite
value (`-3.4028234663852886e38`) otherwise to every vocabulary lane of the row.
Because smaller token IDs produce larger keys, TopK returns the first
`compact_width` finite token IDs as ascending indices.
Finite keys are unique; sentinel ties only affect padding beyond
`counts[output_row]`, which upstream `tolists()` does not read, or inactive
rows whose counts are zero. The finite sentinel is deliberate: CANN's fused
TopKV2 can raise ACL 507035 on `-inf` cells at some non-aligned widths. Every
valid key is a small negative integer, so the sentinel preserves the ranking
while keeping every TopKV2 input finite. Real vocabularies are far below
float32's exact-integer limit (`2**24`), so `-token_id` keys are exact. This
avoids the per-block `tl.cumsum` and dynamic-index scatter, which are slow in
Triton-Ascend. Inactive slots and empty batches keep the same masked/zero-count
behavior.

The 4096-element block size also limits temporary storage. The original
8192-element implementation can exceed Ascend UB capacity for a large
non-contiguous vocabulary input.

## Parameters and outputs

`num_output_rows = num_reqs * rows_per_request`. Source logits may have a
different row count, with each request starting at its cumulative offset.

| Name | Input/Output/Attribute | Shape | Data type | Description |
| --- | --- | --- | --- | --- |
| `logits` | Input | `[num_logits, vocab_size]` | floating point | Processed logits. NaN, `+inf`, and `-inf` entries are excluded. |
| `cu_num_logits` | Input | `[num_reqs + 1]` or longer | integer | Cumulative source-row offsets; chunk offsets may start above zero. |
| `num_sampled_tokens` | Input | `[num_reqs]` | integer | Committed-token count per request; slots below this count are active. |
| `max_num_kept` | Attribute | scalar | Python int | Requested compact width; clamped to `vocab_size` and `MAX_COMPACT_SUPPORT`. |
| `rows_per_request` | Attribute/Output metadata | scalar | Python int | Reserved slots per request; defaults to 1 and is retained for decoding. |
| `token_ids` | Output | `[num_output_rows, compact_width]` | int32 | Ascending compact finite token IDs; rows wider than `compact_width` keep their first `compact_width` IDs here and decode from `packed_mask`. |
| `packed_mask` | Output | `[num_output_rows, ceil(vocab_size / 8)]` | uint8 | Little-bit-order packed finite-logit mask. |
| `counts` | Output | `[num_output_rows]` | int32 | Number of set bits in each row. |
| `vocab_size` | Output metadata | scalar | Python int | Original vocabulary size used when unpacking the mask. |

The wrapper follows the upstream request-major calling convention:

```text
SamplingMaskTensors.from_logits(
    logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows_per_request=1)
```

It returns the five-field
`SamplingMaskTensors(token_ids, packed_mask, counts, vocab_size, rows_per_request)`
with `token_ids` shaped `[num_output_rows, compact_width]`. Upstream `tolists()`
reads compact IDs directly when `counts[row] <= compact_width`; rows wider than
the compact buffer are decoded exactly from `packed_mask`.

Compact token-ID generation uses the TopK ordering described above. This path
was validated on Ascend 910B4-1 (A2) with the repository-pinned
Triton-Ascend 3.6.0+dev20261215 / torch_npu 2.13.0.post1+dev20261216 stack:
upstream sampling-mask tests, the nightly regression (including graph replay,
ragged request-major offsets, and non-contiguous inputs), and an additional
target-shape NPUGraph replay all pass.

## Stride handling

The Triton kernel accepts explicit row and column strides, but strided loads
along the vocabulary dimension can cause excessive UB allocation in the
Triton-Ascend compiler. The wrapper therefore creates a contiguous local copy
only when:

```text
logits.stride(1) != 1
```

Rebinding the local Python variable does not mutate or replace the caller's
tensor. The caller keeps the same storage, shape, and strides. Contiguous
inputs are passed through without a copy.

## Constraints

- The caller supplies rank-2 `logits`, rank-1 sampled counts with one entry per
  request, and rank-1 cumulative offsets with at least `num_reqs + 1` entries.
- The caller ensures positive integer `rows_per_request`, valid logits spans,
  and committed counts bounded by both the reserved slots and the span length.
  The wrapper follows upstream without extra type, rank or offset-length checks.
- The operator is inference-only and has no backward path.
- The vocabulary size may be non-aligned to both 4096 elements and eight bits;
  masked tail lanes are supported.
- The finite-logit count is accumulated as int32. The boolean keep mask is
  explicitly converted before reduction because boolean reduction does not
  provide the required integer count on affected Triton-Ascend versions.
- The wrapper-level contiguous copy is separate from the Triton kernel launch;
  kernel-only profiling does not include that copy cost.
- The upstream request-major API and five-field return structure are required;
  legacy three-/four-field interface adapters are not provided.
- Empty batches skip the kernel launch. Device-side offsets/counts can change
  during graph replay while the captured layouts and `rows_per_request` stay fixed.
- The TopK path returns `token_ids` of `num_output_rows * compact_width` int32
  elements and keeps temporary float32 `token_id_keys` within the 64 MiB
  budget. `torch.topk` also allocates internal temporaries: measured peak
  incremental device allocation during one wrapper call is about 3.1x the
  largest chunk's key buffer, plus the final outputs. Upstream verification
  chunking bounds *actual logits rows* and can leave a mixed prefill/decode
  batch with MTP as one call despite many reserved inactive slots; the wrapper
  chunks by reserved output rows, so the cap does not depend on that upstream
  split. `64 MiB` is the default because it cuts peak incremental allocation on
  Ascend 910B4-1 from 746.08 to 204.90 MiB at 256 rows / vocabulary 248320, and
  from 5968.64 to 272.03 MiB at 2048 reserved rows / vocabulary 248320
  (896 actual logits rows). A 128 MiB budget still leaves 399.59 and 468.50 MiB
  on those workloads; at 2048 reserved rows both budgets had nearly identical
  wrapper device time (40.09 vs 40.21 ms, original 33.89 ms), while at 1080
  rows 64 MiB was only 0.34 ms slower than 128 MiB (21.65 vs 21.31 ms). The
  64 MiB budget therefore
  gives the lowest peak memory for essentially the same large-shape latency;
  small batches that fit in one chunk keep the original single-TopK path.
- Empty batches allocate no key buffer. Device-side counts are never read on
  the host to choose chunks; offsets, counts and `rows_per_request` can change
  during graph replay while the captured chunk layout stays fixed.
- Upstream `tolists()` reads compact `token_ids` only when
  `counts[row] <= compact_width`; wider rows decode exactly from `packed_mask`.

## Origin and differences

- **Origin**: adapts vLLM Model Runner V2
  `SamplingMaskTensors.from_logits` and its sampling-mask packing kernel for
  Ascend NPU.
- **Correctness adaptation**: casts the keep mask to int32 before summation so
  `counts` contains the number of finite logits.
- **Memory adaptation**: uses 4096-element tiles and makes only a strided
  vocabulary dimension contiguous before launch to avoid UB overflow.
- **Performance adaptation**: replaces per-element variable shifts and a
  scalar-heavy `[512, 8]` axis-1 reduction with an `[8, 512]` vector reduction
  using compile-time bit weights. Compact IDs use bounded, chunk-reused
  full-vocabulary `-token_id` keys with a finite sentinel for invalid lanes,
  and one `torch.topk` per chunk instead of Triton-Ascend's slow per-block
  `tl.cumsum` and dynamic-index scatter.
- The packed bit order, finite-support counts and final decoded token IDs are
  unchanged. Request-major row mapping additionally supports multiple committed
  tokens. Compact token IDs are restored with the bounded width, while wide rows
  retain the exact bitmask fallback.

## Test cases

The NPU regression test covers empty, single-token, compact-width boundary,
zero-width non-empty batches, over-2048, full-vocabulary, randomly sparse, and
inactive rows with a vocabulary size not divisible by eight. It also mirrors
vLLM v0.29.0's processed top-k and top-p support test, retains the large
stride-2 UB-overflow regression, adds NaN and positive infinity exclusions,
checks the bounded compact shape and stored compact ID prefixes for both
compact and overflow rows, and verifies exact counts, packed masks, and full
decoded token IDs. It also checks that the caller's non-contiguous `logits`
view is unchanged and verifies its compact ID prefix. A 32-row `vocab_size=16385`
regression with mixed active and inactive rows guards the finite invalid-key
sentinel against CANN TopKV2's `-inf` fault. A mixed request-major batch with
inactive slots forces a reduced key-buffer budget to several chunks and checks
that every TopK call stays within the chunk row bound and that row mapping,
counts, packed masks and decoded IDs remain correct across chunk boundaries
and the smaller final chunk; multi-chunk NPUGraph replay is also covered by
the validation runs.
Request-major cases also cover ragged offsets, inactive slots, empty batches,
concatenation/slicing and graph replay with updated device metadata.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sampling_mask.py
```
