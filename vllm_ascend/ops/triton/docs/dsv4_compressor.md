# DeepSeek V4 projected compressor

## Description

- **Function:** Compress adapter-aware FP32 KV and gate projections for the
  DeepSeek V4 main attention and indexer. The production caller is
  `models/deepseek_v4/compressor.py`; it selects this path when either projection
  has a LoRA wrapper. Models without compressor adapters retain the fused CANN
  compressor.
- **Formula:** For each completed compression group, apply a softmax over
  `score + APE` along its token axis, then sum the weighted KV values. C4 joins
  the previous group's first projection head and the current group's second
  head. C128 uses the current group. Apply FP32 RMSNorm and interleaved RoPE,
  then cast the result to the activation dtype.
- **Algorithm flow:** Build fixed-length device owner maps
  (`output_request`, `output_begins`, `token_request`) via chunked prefix sum
  and binary search (or reuse caller-supplied `ProjectedCompressorOwners`
  cached per forward step across layers of the same compression ratio). Then
  pool current projections and cached leading history into FP32 scratch using
  O(1) owner lookups, normalize/rotate valid rows (zeroing padded rows
  directly), and write updated state. The launch sequence preserves history
  reads before writes. Each state row writes KV and scores together in one
  contiguous store. The pooling head tile is 32 features, bounding the C128
  intermediate size.
- **Supported LoRA deployment:** Atlas A2 and Atlas A3, in eager and ACLGraph modes.
  Actual device evidence is recorded in the accompanying PR.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv`, `scores` | Input | Adapter-aware projections `[tokens, coefficient * head_dim]` | FP32 | Contiguous ND |
| `state_cache` | Input/Output | Paged state `[pages, block_size, 2 * coefficient * head_dim]` | FP32 | ND; outer page stride may include padding |
| `ape` | Input | Positional score bias `[ratio, coefficient * head_dim]` | FP32 | Contiguous ND |
| `norm_weight` | Input | RMSNorm weight `[head_dim]` | FP32 | Contiguous ND |
| `rope_sin`, `rope_cos` | Input | Selected compressed-position RoPE `[output_rows, 64]` | FP32/BF16/FP16 | Contiguous ND |
| `state_block_table` | Input | Request-to-state-page mapping `[requests, logical_pages]` | INT32 | Contiguous rows |
| `cu_seqlens` | Input | Request query offsets `[requests + 1]` | INT32 | Contiguous ND |
| `start_pos` | Input | Request start positions `[requests]` | INT32 | Contiguous ND |
| `compress_ratio` | Attribute | Compression ratio, 4 or 128 | Integer | N/A |
| `norm_eps` | Attribute | Positive normalization epsilon | Float | N/A |
| `output_dtype` | Attribute | Output activation dtype | BF16/FP16 | N/A |
| `owners` | Input (optional) | Precomputed `ProjectedCompressorOwners` from `build_projected_compressor_owners` | INT32 tensors | Contiguous ND |
| Return value | Output | Compressed request-major rows, followed by zero padding | BF16/FP16 | Contiguous ND |

## Constraints

All tensors reside on the same NPU. `head_dim` is 128 or 512; production
combinations are C4/128, C4/512, and C128/512. C4 has coefficient 2; C128 has
coefficient 1. RoPE covers the final 64 features. The number of allocated output
rows comes from the RoPE metadata, as in the fused compressor. Metadata must
cover every completed group and every referenced logical page.

Query offsets are monotonic and bounded by the projection rows. A zero-length
query or negative start denotes padding. In production, pooling never reads
history from page zero (vLLM's null block): `AscendCompressorStateCache`
registers `AscendSlidingWindowMLASpec` with `sliding_window = coff * compress_ratio`
(8 for C4, 128 for C128), and `SlidingWindowManager` only swaps blocks for the
null block strictly below `processed - sliding_window + 1 - extra_retained_tokens`
where `processed <= start_pos`. The earliest historical row read by pooling is
at or above `start_pos - 7` (C4) or `start_pos - 127` (C128), so every
historical row lives on an allocated page. Reading physical page zero when
present in `state_block_table` only mirrors the native fused compressor for
parity and is not a supported production state. A zero entry suppresses writes
for incoming rows. Existing history scores already include APE. State writes
store `[kv, scores + APE]` in FP32 and modify only current query rows with
nonzero page IDs. Other pages and page padding are unchanged. Owner mapping and
pooling never transfer device metadata to the CPU.

JIT specialization depends on head size, ratio, state block size, RoPE width,
and pointer dtypes, and does not specialize on request count. Token count,
output count, request count, strides, and epsilon use runtime scalars with value
specialization disabled. Changing adapter IDs, request counts, or query metadata
contents does not trigger recompilation. This operator does not register
explicit JIT warmup. Before capturing each graph descriptor, the model runner's
normal capture warmup runs the same forward path with dummy LoRAs and graph mode
disabled, exercising the selected compressor wrapper before capture.

## Origin and Differences

- **Origin:** New Ascend implementation of the C4/C128 pooling equations used
  by the existing fused `compressor` operator.
- **Differences:** Accepts precomputed FP32 projections so the model's LoRA
  wrappers can apply each token's adapter before the nonlinear softmax. Uses
  Ascend paged state and supplied compressed RoPE tables. Unlike the V4.1 C2
  ring compressor, it supports C4 overlap and C128 paged history.

## Test Cases

The independent CPU reference explicitly gathers each compression group,
applies PyTorch softmax, RMSNorm and RoPE, and updates a separate state copy.
Cases cover all three production shapes, BF16/FP16 outputs, chunk boundaries,
leading history, padded requests, skipped state writes, padded page strides, empty
inputs, zero-output state updates, high request counts spanning multiple owner
prefix-sum chunks (>256 requests), C4 prefill with 384 tokens to cover multiple
programs per core, precomputed owner-map reuse, and ACLGraph replay after
changing projection values and active request counts. State updates and
untouched page padding are compared exactly. BF16 output uses `rtol=atol=2^-6`;
FP16 output uses `rtol=atol=2^-9`. C4/C128 parity cases compare with the native
compressor using distinct KV and gate values on page zero. They check both an
explicit mapping to page zero and a nonzero mapping that must ignore it.

The compressor integration test uses actual LoRA wrappers and NPU Punica,
mixes two nonzero adapters with a base request, and checks both projections of
the main and indexer paths. It also replays changed adapter mappings under
ACLGraph. FP32 projected state uses `rtol=2^-10, atol=2^-16`.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_deepseek_v4_compressor_from_projected.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_deepseek_v4_compressor_lora.py
```
