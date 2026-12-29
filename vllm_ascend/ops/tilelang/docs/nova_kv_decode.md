# NOVA-KV compressed decode

## Description

`NovaKVDecode` computes GQA over paged NOVA-KV history on Ascend 950
(950PR and 950DT). The [encoding and projection operators](nova_kv.md)
project each query into the key basis and restore the result to the
original value basis. For the visible keys and values, the operator
returns `softmax(scores) @ V` and
`logsumexp(scores)`, where `scores = (Q @ K.T + mean) * scale`.

Single-token decode and short prefill use one interval per request.
The caller computes attention over the current prefill chunk separately.
For MTP verification, query row `r` reads the page table for request
`r // width` and its own causal interval. The table stays at request size.

## Parameters

`B` is the request count, `R = B × width` the query row count,
`H` the local KV head count, `G` the number
of grouped query rows per head, `P` the physical page count and `N` the
tokens per kernel page.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Projected queries in request order | FP32 | [R, H, G, 256] |
| `mean` | Input | Query dot key mean, before scaling | FP32 | [R, H, G] |
| `views[0]`, `views[1]` | Input | K and V indices | UINT8 | [P, H, 64, N] |
| `views[2]` | Input | K and V RMS | BF16 | [P, H, 2, N] |
| `books` | Input | K then V centers | FP16 | [2 × H, 64, 256, 4] |
| `planes` | Optional input | Byte planes of the same FP16 centers for pipelined GQA3/GQA6 | FP16 storage | [2, H, 64, 4, 2, 128] |
| `table` | Input | Page IDs in [0, P) for visible positions | INT32 | [B, blocks] |
| `starts`, `ends` | Input | Half-open visible interval per query row | INT32 | [R] |
| `width` | Attribute | Query rows per request, defaults to 1 | int | Scalar |
| `scale` | Attribute | Positive attention scale | float | Scalar |
| Output | Output | Attention in the value basis | FP32 | [R, H, G, 256] |
| Log-sum-exp | Output | Softmax normalization | FP32 | [R, H, G] |

## Constraints

- Use a positive verification width, at most `max_batch` query rows,
  1 to 6 query heads per KV head and at most 16 grouped rows. Both
  `max_batch` and the context limit must fit in a positive INT32.
  Each query row must have
  `0 <= start <= end <= max_tokens`. Empty intervals produce zero output
  and negative infinity for the log-sum-exp.
- Use contiguous planes inside each page. Each page contains a positive
  multiple of 128 tokens. K and V have the same physical stride, including
  padding. The block table must cover the configured context. The wrapper
  compacts padded table rows in reserved storage. Other inputs are dense.
- All tensors belong to one worker device. Reserved buffers are shared
  between ordered layers in a workspace slot. Consume or copy the results
  before the next invocation in that slot. The native attention entry owns
  the compiled graph boundary. This wrapper does not expose an independent
  torch.compile operator.

### Workspace and warmup

The [decode wrapper](../nova_kv/decode.py) loads the
[generic kernels](../nova_kv/kernels/decode_standard.py) or the
[pipelined kernels](../nova_kv/kernels/decode_pipelined.py) on the worker when
it first resolves a compile key. Warmup and execution share the same
JIT instance for each key.

Create the wrapper before memory profiling. It reserves FP16 queries, FP32
bias, partials, log-sum-exp and outputs, and an INT32 table buffer through
the worker workspace manager. Batches larger than 32 query rows run in
ordered slices of up to 32. The output and log-sum-exp cover the full batch.
The slices reuse all other storage. For a slice of `S` rows the partial
buffers need `S × H × ceil(max_tokens / split_tokens) × 16 × 257 × 4` bytes.
The wrapper reserves the largest requirement across reachable slice sizes.

For context limits of at least 65,536, four or more query rows use a base
split width of 4,096 tokens. Batch-invariant mode uses that width at every
batch size for these long contexts. Other cases start at 1,024 tokens.
The wrapper increases the width in multiples of the base to keep the merge
within 256 splits. All slices use the width selected for the full batch.

Register decode and fixed-width verification buckets after KV binding. The registry
compiles three stages for the generic path without allocating tensors. Preparation specializes
on S × H and G. The attention stage specializes on S, H, page shape and
strides, compact table width, verification width, slice offset within the
first request (`slice_start % width`), split count and width, and scale.
The offset is zero for widths that divide 32. Merge uses
S × H, G and split count. Slice sizes fix the launch grid and scratch
geometry. Sequence lengths, page IDs and token bounds vary on each replay.
Short prefill is eager and can materialize extra G variants on first use.

For one-token GQA3/GQA6 decode without batch invariance or speculation, the
worker packs the existing centers once per layer before profiling. The
lookup splits the two bytes of each FP16 component into separate planes.
The byte planes and the encoder's transposed centers each require 256 KiB
per local KV head per layer. Both allocations are independent of sequence
length. Neither changes the on-disk tensors or cache pages.

### Scheduling across tensor-parallel ranks

The [scheduler](../nova_kv/schedule.py) computes a per-head worker limit
from the available Cube cores and local KV head count. Each worker needs
one Cube and two Vector cores. When both counts are available, each
head can use up to `floor(min(cubes, floor(vectors / 2)) / H)` workers.
The scheduler leaves any remainder idle. If a launch has more tasks per
head (`S × splits`) than this positive limit, workers can reuse both
codebooks across multiple tasks for the same KV head. The last slice
may use fewer rows and switch to the single-tile kernel.

For example, a model with 24 query heads and four KV heads has the
following local geometry for tensor parallel sizes that evenly split
the query heads.

| TP size | Local query heads | H | G | Global KV heads at rank r |
| --- | --- | --- | --- | --- |
| 1 | 24 | 4 | 6 | 0 to 3 |
| 2 | 12 | 2 | 6 | 2r and 2r+1 |
| 4 | 6 | 1 | 6 | r |
| 8 | 3 | 1 | 3 | floor(r/2) |

The [paired kernel](../nova_kv/kernels/decode_paired.py) shares a lookup across two adjacent
128-token tiles. If every K and V scale in both tiles is a positive BF16
value in the interval [2⁻¹⁴, 65280], reconstruction uses FP16 multiplication.
Otherwise the pair uses FP32 reconstruction, including when padding contains
nonfinite scales. The last tile of an odd-length interval is computed once.
Softmax and the FP32 merge still process the original logical tile order.

The attention compile key records the active query group size and the
number of resident workers per head. Zero resident workers selects the
single-tile pipeline when the core count is unknown, resources cannot
cover all heads or the launch fits in one wave. Other group sizes,
verification and batch-invariant execution use the generic kernels.

With `pipelined=True`, warmup registers attention and merge only. Attention
loads FP32 queries directly. The merge uses the head count, split width
and the live start and end positions to read only valid partials. Mixed
batches of at most 32 rows can reuse the next registered batch size with
the same split width. Temporary query, mean, table and bound tensors have
zero padding and the wrapper returns only live rows. If no compatible
size exists, the wrapper compiles the requested size on demand.

## Origin and Differences

All variants compute split attention directly over the two index planes.
The pipelined variants overlap value reconstruction with Cube score
calculation. Each Vector core owns one eight-row half of the query tile
and reconstructs 128 channels of K/V. For GQA6 the cores read queries
`[0:3]` and `[3:6]`. The merge reads rows 0, 1, 2, 8, 9 and 10. For GQA3
the cores read `[0:2]` and `[1:3]` so each can issue a dense two-row copy.
The merge reads rows 0, 1 and 9, skipping the duplicate middle query.
Each rank supplies only its own queries. No padded query tensor is needed
for the extra row.

In the generic kernel,
`T.MixedKernel` distributes (query row, KV head, split) tasks across 32
blocks. Each task writes one FP32 partial output and log-sum-exp. Empty
splits skip queries and codebooks. Only tiles intersecting the visible
interval read page IDs, K, V and scales.

Each paired Vector core handles half of the 64 four-dimensional groups.
Two 64 KiB FP16 codebook halves stay in each core's UB. `T.SimdVF` gathers
centers, multiplies by the saved RMS in FP32, rounds to FP16 and reuses
one NZ tile for K and V. Cube computes QK and PV in two 128-channel stripes.
`T.dual_copy` passes FP32 L0C results directly to the paired Vector cores,
each responsible for eight of the sixteen query rows. `T.SimtVF` masks
partial 128-token tiles. `T.SimdVF` computes online softmax and accumulates
the output. A final SIMT kernel merges FP32 partials in logical split order.

## Test Cases

The PR test compares against independently reconstructed dense attention
during graph replay, including a 33-request batch and verification with
two draft tokens (width 3) across a slice boundary. The nightly test uses
uniform attention with page-specific values and distinct query corrections
to check GQA3/GQA6 row mapping, one, two and four local KV heads, addressing
past token 262,144, empty intervals, production split boundaries and short
prefill. The CPU tests check rank-local worker counts, scratch reuse across
three slices, launch descriptors and invalid input rejection.

```bash
pytest -q tests/ut/model_executor/warmup/test_nova_kv_decode.py
pytest -q tests/e2e/pull_request/one_card/test_nova_kv_decode.py
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_nova_kv_decode.py
```

## Example

```python
from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode

decoder = NovaKVDecode(max_tokens, max_requests * width, heads, groups, device, scale)
with registry.activate():
    decoder.register_warmup(views, [n * width for n in graph_request_counts], width=width)
# The worker runs registry.warmup() before capturing any graph.
out, lse = decoder(query, mean, views, books.decode_books, table, starts, ends, width=width)
```
