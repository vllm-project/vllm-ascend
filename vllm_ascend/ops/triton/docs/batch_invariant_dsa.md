# Batch-invariant Lightning Indexer and sparse attention

## Description

With `VLLM_BATCH_INVARIANT=1` and Triton available, the Ascend batch-invariance initializer registers two adapters for supported BF16 calls on Atlas A2 and A3 only. Set the switch before worker initialization. The adapters do not change graph mode, communication policy or synchronization.

Ascend A5 (950PR/950DT) retains the native operators. Configuration validation raises `NotImplementedError` only when batch invariance is enabled for a Lightning Indexer DSA model on A5. This check runs before worker initialization, even without Triton. Native DSA with batch invariance disabled and batch invariance for non-DSA models are unaffected.

1. For packed prefill, map each query to its request and causal KV length. For one query per request, use the request lengths directly.
2. The Indexer computes `score[j] = sum_h(weight[h] * relu(dot(query[h], key[j])))` on visible pages. It selects the top 2,048 positions per query, padding unused slots with -1. At most 256 rows of FP32 scores are materialized at a time.
3. Sparse attention evaluates `softmax(scale * (Q K^T + Q_rope K_rope^T)) V` over selected positions. It uses four fixed partitions and merges them in a fixed order. The KV tile is 32 on both A2 and A3.

For 1, 2, 4, 8 and 16 attention heads, the tiled path shares the same
KV gather and QK/softmax/PV pipeline across prefill and decode. Packed queries
use their request IDs to select block-table rows; singleton decode uses the
row directly. The query tile covers at most 24 rows. Changing its size does
not change the four KV partitions or their merge order.

The high and low probability products round independently in FP32. The
direct path subtracts a negated low product so the compiler cannot fold the
high result into the low dot. This preserves the rounding points when a
decode row runs alone or next to a prefill request.

## Parameters

| Parameter | Direction | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| Indexer query, key, weights | Input | H is a power of two | BF16 | [T, H, 128], [P, B, 1, 128], [T, H] |
| Attention query, query_rope | Input | H is 1–64 or 128; the caller pads 96 to 128 | BF16 | [T, H, 512], [T, H, 64] |
| Attention key, value, key_rope | Input | Shared K and V, plus the rotary component | BF16 | [P, B, 1, 512], [P, B, 1, 64] |
| Block table, cumulative query ends, KV lengths | Input | One row per request; table can be padded | INT32; Attention also accepts INT64 | [R, pages], [R], [R] |
| Indexer indices and values | Output | Top-k positions and an empty values tensor | INT32 indices | [T, 1, 2048] |
| Sparse indices | Input | Selected KV positions, padded with -1; K is 2048 for the BI Indexer | INT32 or INT64 | [T, 1, K] |
| Scale, return_softmax_lse | Attribute | Attention scale and optional statistics switch | Float, bool | Scalars |
| Attention output | Output | Weighted sum of values | BF16 | [T, H, 512] |
| Maximum and exponential sum | Output | Per-query statistics if requested, otherwise empty tensors | FP32 | [1, T, H] |

## Constraints

T is the packed query count, P the page count and B the page size. Use TND queries, PA_BSND caches and sparse mode 3. Sparse attention requires a positive finite scale, sparse block size 1 and attention mode 2. All tensors must reside on the same NPU. Graph capture owns its scratch allocations; eager reuse is limited to the same stream. See the [BI scheduling limitations](../../../../docs/source/user_guide/feature_guide/batch_invariance.md#scheduling-limitations).

R is the request count. With a 128K context capacity the FP32 score buffer
for 256 rows occupies 128 MiB. This excludes top-k workspace, indices and
other activations. The chunk size limits query rows, not the KV capacity.

### Compilation and graph replay

The plugin uses the existing BI initialization, not a separate warmup registry.
Triton specializes the page and tensor strides, head counts, dimensions, row
capacity, sparse width, tile sizes, scale and split count. Stage selection,
KV layout, query ownership, compensation, PV pipelining and optional statistics
can also select distinct kernels. The Indexer additionally specializes its
score shards, row plan and top-k store tile. Sequence lengths and page IDs
are tensor contents, not compilation keys. Varying shapes may still introduce
new specializations. Warm the intended shapes before capturing a graph.

## Origin and Differences

These Triton kernels implement the BF16 subset of the Ascend native operator contracts. They read paged KV directly. Unsupported calls, including quantized caches, requests for Indexer values and attention without RoPE, retain native execution. The operator tests do not establish end-to-end invariance.

## Test Cases

The single-card suite compares the native and Triton outputs and exercises
page addressing, causal masking, padding, fallback and top-k selection.
The mixed-batch regression holds the selected indices fixed and compares the
BF16 output and both FP32 statistics byte for byte against singleton decode.
It uses 1, 2, 4, 8 and 16 attention heads, a 2,048-token prefill and 31 decode rows.
This is a within-backend requirement, not bitwise equality with the native operator.

Run the hardware policy, model validation and registration tests on the host.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/device/test_hardware_profile.py tests/ut/platform/test_platform.py tests/ut/test_dsa_native_host_contract.py -k 'dsa or Contract'
```

Run the operator tests on one A2 or A3 NPU.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_batch_invariant_dsa.py
```

The four-card DeepSeek-V3.2 regression uses four layers with BF16 dummy weights. It checks token IDs and per-step selected-token FP32 logprobs for 32 single requests against one batch of 32.

```bash
pytest -sv tests/e2e/pull_request/four_card/rlhf/consistency/batch_invariant/test_deepseek_v32.py
```
