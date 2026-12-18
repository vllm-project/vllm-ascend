# NOVA-KV compressed decode

## Description

`NovaKVDecode` computes GQA over paged NOVA-KV history on Ascend 950.
The caller projects each query into the key basis and restores the result
to the original value basis. All rows for one request see a common token
interval. This covers single-token decode and the history portion of short
prefill chunks. The caller computes attention over the current prefill
chunk separately. For MTP verification, the caller expands each request
into one row per token with a shared page table and a distinct causal end.

## Parameters

`B` is the request count, `H` the local KV head count, `G` the number
of grouped query rows per head, `P` the physical page count and `N` the
tokens per kernel page.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Projected queries | FP32 | [B, H, G, 256] |
| `mean` | Input | Query dot key mean, before scaling | FP32 | [B, H, G] |
| `views[0]`, `views[1]` | Input | K and V indices | UINT8 | [P, H, 64, N] |
| `views[2]` | Input | K and V RMS and one reserved lane | BF16 | [P, H, 3, N] |
| `books` | Input | K then V centers | FP16 | [2 × H, 64, 256, 4] |
| `table` | Input | Page IDs in [0, P) for visible positions | INT32 | [B, blocks] |
| `starts`, `ends` | Input | Half-open visible interval | INT32 | [B] |
| `scale` | Attribute | Positive attention scale | float | Scalar |
| Output | Output | Attention in the value basis | FP32 | [B, H, G, 256] |
| Log-sum-exp | Output | Softmax normalization | FP32 | [B, H, G] |

## Constraints

- Use up to the configured request capacity, 1 to 6 query heads per KV
  head and at most 16 grouped rows. Both the request capacity and context
  limit must fit in a positive INT32. Each request must have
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
[TileLang kernel factories](../nova_kv/kernels.py) on the worker when
it first resolves a compile key. Warmup and execution share the same
JIT instance for each key.

Create the wrapper before memory profiling. It reserves FP16 queries, FP32
bias, partials, log-sum-exp and outputs, and an INT32 table buffer through
the worker workspace manager. Batches larger than 32 requests run in
ordered slices of up to 32. The output and log-sum-exp cover the full batch.
The slices reuse all other storage. For a slice of `S` requests the partial
buffers need `S × H × ceil(max_tokens / split_tokens) × 16 × 257 × 4` bytes.
The wrapper reserves the largest requirement across reachable slice sizes.

For context limits of at least 65,536, batches of four or more use a base
split width of 4,096 tokens. Batch-invariant mode uses that width at every
batch size for these long contexts. Other cases start at 1,024 tokens.
The wrapper increases the width in multiples of the base to keep the merge
within 256 splits. All slices use the width selected for the full batch.

Register decode and fixed-width verification buckets after KV binding. The registry
compiles three stages without allocating tensors. Preparation specializes
on S × H and G. The attention stage specializes on S, H, page shape and
strides, compact table width, split count and width, and scale. Merge uses
S × H, G and split count. Slice sizes fix the launch grid and scratch
geometry. Sequence lengths, page IDs and token bounds vary on each replay.
Short prefill is eager and can materialize extra G variants on first use.

## Origin and Differences

This Ascend implementation reconstructs independent four-dimensional K
and V vectors in on-chip memory. Vector cores gather FP16 centers, multiply
by the saved RMS in FP32, round to FP16 and stage the result in NZ order.
Cube computes QK and PV in two 128-channel stripes. Online softmax operates
on 128-token tiles and masks the partial first and last tiles. The final
kernel merges FP32 partials in logical split order using log-sum-exp.
The wrapper never allocates a dense copy of the full KV history.

## Test Cases

The PR test compares against independently reconstructed dense attention
during graph replay, including a 33-request batch. The nightly test uses
uniform attention with a different value for every page to check addressing
past token 262,144, empty intervals, production split boundaries and short
prefill. The CPU tests check scratch reuse across three slices, launch
descriptors and invalid input rejection.

```bash
pytest -q tests/ut/model_executor/warmup/test_nova_kv_decode.py
pytest -q tests/e2e/pull_request/one_card/test_nova_kv_decode.py
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_nova_kv_decode.py
```

## Example

```python
from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode

decoder = NovaKVDecode(max_tokens, max_batch, heads, groups, device, scale)
with registry.activate():
    decoder.register_warmup(views, graph_sizes)
# The worker runs registry.warmup() before capturing any graph.
out, lse = decoder(query, mean, views, books.decode_books, table, starts, ends)
```
