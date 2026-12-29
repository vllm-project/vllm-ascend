# NOVA-KV encoding, page access and query preparation

## Description

These Ascend TileLang operators prepare paged K/V history for Qwen
grouped-query attention (GQA) on Ascend 950PR and 950DT. The same local
parameters serve prefill and [compressed decode](nova_kv_decode.md).
Each rank processes its own KV heads and their associated query groups.

### Projection and quantization

For row vectors with key mean `μ`, the worker computes
`K' = (K − μ) T_K`, `V' = V T_V` and `Q' = Q (T_K⁻¹)ᵀ`.
It also computes `Q μᵀ` for the attention score correction and restores
the result with `O = O' T_Vᵀ`.

- For small K/V projections, each Vector core computes 64 output columns
  of a single token and head. The joint grid covers K heads followed by
  V heads. Each uses its own matrix and only K uses the mean.
- For grouped query and output projections, one `T.Kernel` block shares a
  32-column weight tile in the unified buffer (UB) across 1, 2, 3 or 6
  rows. The [scheduler](../nova_kv/schedule.py) chooses the largest divisor
  of the local group size that leaves enough independent blocks for all
  Vector cores, falling back to one row.
- With at least 128 token rows and head size 256, the batched path stages
  FP32 rows by head and zero-fills the tail to a multiple of 64. Each Cube
  block computes a 64 × 64 output tile in two 128-channel updates. The
  wrapper returns only the live rows. The Ascend Cube NT layout uses
  pretransposed K and V matrices, adding 512 KiB per local KV head in
  each D256 layer. Batch-invariant mode keeps the Vector reduction tree
  for all row counts.

For each projected K or V head `x`, the encoder computes
`s = max(sqrt(sum(x²) / D), 1e-8)` in FP32. It divides a private copy of
the projected head by `s`. Each four-dimensional group `v` selects the
lowest index that minimizes `||v||² + ||c||² − 2 v cᵀ` over its 256
centers `c`.

One Vector block normalizes one head. A second grid assigns a block to
each group and token tile. `T.SimtVF` loads a 4 KiB FP32 lookup table
into UB and masks the last tile. `T.SimdVF` evaluates four stripes of 64
centers and reduces distances and indices locally. Only the selected byte
per group and the per-head RMS leave the encoder.

### Page access and causal bounds

[Page writers](../nova_kv/cache_io.py) scatter indices and BF16 scales
using the allocator's physical page strides. A nonnegative slot `s`
identifies page `s // N` and offset `s % N`. Negative slots leave all
cache channels untouched. The D256 packet contains 64 K and 64 V indices
and two BF16 scales, totaling 132 bytes per token per local KV head
before page padding.

The general path uses `encode_vector` and `write_vector` once per side.
For uniform single-token batches of 1 to 64 rows, local GQA3 or GQA6
and compatible BF16 tensors, [prepare_decode](../nova_kv/decode_prepare.py)
can run a joint projection and search. It uses pretransposed FP16 centers.
A SIMT block per token and head writes both packets, and the first head
also sets the causal bounds. The query projection uses the same parameter
tensors as the general path.

For fixed-width verification, `compute_decode_bounds` assigns a SIMT lane
to each query. Query `i` within a request of width `W` reads the interval
`[0, max(0, seq_len − W + 1 + i))`. Slots outside `[0, slot_capacity)`
produce empty intervals, matching the paged writer. Each request retains
one row in the block table.

### Chunked prefill

The caller processes at most 8,192 historical tokens at a time. For
128-aligned starts and page sizes, each `read_history` block loads 128
indices per group and 16 FP16 codebooks (32 KiB) into UB. SIMT lanes
multiply the selected centers by the scales in FP32 and write live BF16
rows in token, head, channel order. Unaligned ranges use a direct gather.
Short queries can use compressed decode for the prefix.

Native fused infer attention computes the current causal contribution.
For two partial results with log-normalizers `a` and `b`, `merge_history`
uses FP32 weights proportional to `exp(a − m)` and `exp(b − m)`, where
`m = max(a, b)`. Two empty results yield zero output and negative-infinite
log-normalizer. The caller applies the key mean correction once to the
historical log-normalizer before the final merge. Supplying a contiguous
BF16 output lets the final kernel omit the log-normalizer store.

## Parameters

`R` denotes token rows, `B` requests, `H` local KV heads, `G` query
heads per local KV head, `D = 256`, `P` physical pages and `N` tokens
per page. Decode and verification use `R = B × W`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `key`, `value` | Input | Current activations | BF16 | [R, H, D] |
| `query` | Input | Grouped query rows | BF16 or FP32 | [R, H, G, D] |
| `mean` | Input | Key centering vector | FP32 | [H, D] |
| `matrix` | Input | Per-head transform or inverse | FP32 | [H, D, D] |
| `centers` | Input | One side's codebooks | FP16 | [H, 64, 256, 4] |
| `packed` | Optional input | K then V centers for joint encoding | FP16 | [2 × H, 64, 4, 256] |
| `codes`, `rms` | Output | One side's indices and unrounded scales | UINT8, FP32 | [R, H, 64], [R, H] |
| `views[0]`, `views[1]` | Input/Output | Paged K and V indices | UINT8 | [P, H, 64, N] |
| `views[2]` | Input/Output | Paged K and V scales | BF16 | [P, H, 2, N] |
| `slots` | Input | Physical write slots | INT32 or INT64 | [R] |
| `table` | Input | One request's physical page IDs for history reads | INT32 or INT64 | [blocks] |
| `seq_lens` | Input | Lengths including current queries | INT32 or INT64 | [B] |
| `width` | Attribute | Queries per request | int | Scalar |
| `starts`, `ends` | Output | Half-open causal intervals | INT32 | [R] |
| Projected queries, correction | Output | Query in key basis and query dot mean | FP32 | [R, H, G, D], [R, H, G] |
| `a`, `b` | Input | Partial attention outputs | BF16 or FP32 | [R, H, G, D] |
| `la`, `lb` | Input | Partial log-normalizers | FP32 | [R, H, G] |
| Merged output, optional log-normalizer | Output | Intermediate or final result | FP32 or BF16, FP32 | [R, H, G, D], [R, H, G] |

## Constraints

- Use one worker device, contiguous parameters and dense layouts within
  each page. K and V share the same page stride. The scale stride uses
  BF16 elements. Page sizes must be positive multiples of 128 for attention.
  Live slots must be distinct and map to allocated pages.
- Bounds require contiguous one-dimensional metadata, positive width
  and lengths that fit INT32. History reads require a valid half-open
  range covered by the supplied page table.
- Before memory profiling, `reserve_codec` sizes the joint projection,
  indices and scales using meta tensors. Ordered layers in a workspace
  slot reuse these buffers. Consume the joint results before the next
  call. Larger eager batches can allocate temporary tensors.
- After KV binding, `register_codec` traces decode and verification
  buckets using the worker's local geometry and actual page strides.
  The [worker JIT](../nova_kv/_jit.py) resolves TileLang factories lazily.
  Warmup keys include tensor specifications and options such as group
  sharing, page layout and verification width. Slot and page IDs can vary
  on replay. Native attention owns the graph boundary. Prefill and mixed
  batches run eagerly.

## Origin and Differences

The [NOVA-KV deployment format](../../../../docs/source/user_guide/feature_guide/nova_kv.md)
uses a four-field `gqa_dual` manifest. The worker loads the key mean,
key transform, key inverse and value transform directly in FP32 and both
sets of centers in FP16. Tensor-parallel ranks select or replicate KV heads
from the global tensors. The packed layouts are local execution views and
leave the deployment files unchanged.

## Test Cases

The graph replay test changes slot destinations and checks skipped slots.
Nightly tests cover projections, vector indices, page padding, partial
reads, joint writes and verification bounds. CPU tests check metadata
and shape validation.

```bash
pytest -sv tests/e2e/pull_request/one_card/test_nova_kv.py
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_nova_kv.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/tilelang/test_nova_kv.py
```

## Example

```python
import torch

from vllm_ascend.ops.tilelang.nova_kv.decode_bounds import compute_decode_bounds

seq_lens = torch.tensor([10, 20], dtype=torch.int32, device="npu")
slots = torch.tensor([9, -1], dtype=torch.int64, device="npu")
starts = torch.empty_like(seq_lens)
ends = torch.empty_like(seq_lens)
compute_decode_bounds(seq_lens, slots, starts, ends, slot_capacity=128)
# The visible intervals are [0, 10) and [0, 0).
```
