# MiniMax-M3 QK norm, RoPE and KV cache insertion

## Description

- **Function**: `minimax_qknorm_rope_cache` applies four Gemma RMSNorms, partial NeoX RoPE, and three cache writes in one Triton kernel. Only Q and index Q are returned. K, V, and index K are written directly into their paged caches. When `index_scale` is provided, index K is quantized to INT8 in-register and the per-token FP32 dequantization scale is written to the ledger in the same launch.
- **Location**: `vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py` — `_minimax_qknorm_rope_cache_kernel`, wrapper `minimax_qknorm_rope_cache`.
- **Algorithm flow**:
  1. The grid uses `min(num_tokens, vector_core_count)` programs. Each program handles tokens cyclically and vectorizes Q/K and index Q/K along contiguous head rows. The four normalization weights and Gemma scales are prepared before the token loop and reused across its iterations.
  2. Cos/sin is loaded from the RoPE cache by `positions`. No external gather, slice-contiguous, or cache-scatter kernel is launched.
  3. INT8 mode (`index_scale` given): the post-RoPE FP32 index K is rounded through BF16 and back — matching the separate A8C8 path, which quantizes the post-Rope BF16 tensor — then the per-token abs-max scale is computed (`max|x| * (1/127)`, zero-amplitude tokens get 1.0), values are rounded to nearest-even (hand-written because Triton's float-to-int cast truncates), clipped to `[-127, 127]`, and the int8 row plus its scale are stored in the same launch.
  4. The model calls this through the opaque op `minimax_m3_fused_sparse_forward`, then runs the indexer and sparse attention. The original cache-insertion path is not called again.
- **Supported modes**: BF16 NPU input, main and index head dimension 128, at most 262144 tokens including graph padding. Packed `[Q | K | V | index Q | index K]` projections and separate QKV/index projections are both supported. The index cache may additionally be INT8 with a separate FP32 scale ledger (A8C8 layout of the opt-in `MsaIndexScore` path); the kernel signature is unchanged — `INDEX_INT8` is a `tl.constexpr` and the launch always passes a tensor, using `index_cache` itself as a dummy pointer when no ledger is given. Other shapes keep the existing prepare path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type |
| --- | --- | --- | --- |
| `packed` | Input | Main QKV projection, or packed QKV plus index when `index_packed` is omitted | bfloat16 |
| `index_packed` | Input | Separate index Q/K projection. Used by W8A8 QKV with BF16 index weights | bfloat16 |
| `cos_sin_cache` | Input | NeoX RoPE table, indexed by `positions` | floating |
| `positions` | Input | Token positions, rank 1 | integer |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Gemma RMSNorm weights. All four epsilons must match | floating |
| `key_cache`, `value_cache` | Output | Main cache `[num_blocks, block_size, heads, head_dim]` | bfloat16 or float8_e4m3fn |
| `index_cache` | Output | Index cache `[num_blocks, block_size, head_dim]` | bfloat16, float8_e4m3fn, or int8 (with `index_scale`) |
| `index_scale` | Output | Per-token FP32 dequantization ledger, contiguous with `num_blocks * block_size` elements. Required if and only if `index_cache` is int8. Untouched slots keep their pre-existing value (production initializes the ledger to 1.0 so never-written pages dequantize finitely) | float32 |
| `slot_mapping`, `index_slot_mapping` | Input | Independent main and index slots. Negative slots are not written | integer |
| query, index query | Output | Materialized queries only | bfloat16; FP8 index caches carry an FP8 index query, INT8 caches keep the query in BF16 (it is quantized per token at score entry) |

## Constraints

- `NUM_SLOTS` and `NUM_TOKENS` are runtime scalars with `do_not_specialize`, so varying the actual token count or loop bound does not create a specialization for each value.
- `num_blocks` is the runtime cache capacity. It is not hardcoded and is not a kernel compile parameter. Main and index block sizes may differ.
- Cache writes use the actual tensor strides, including block padding.
- Slots outside `num_actual_tokens`, and negative slots, do not update a cache. The caller must keep valid slots in range and must not write the same destination twice in one call.
- Normalization accumulates in FP32 and rounds back to BF16 before RoPE. Main K is rounded to the model dtype before the cache store. FP8 E4M3 caches are clamped to ±448 before the store.
- INT8 mode quantizes the post-RoPE index K after an FP32→BF16→FP32 round trip, so its input to quantization is bit-identical to the BF16 cache path. Rounding is round-to-nearest-even with ties resolved toward the even neighbor (`floor(x) + adj`), clipped to `[-127, 127]`; a zero-amplitude token yields a scale of exactly 1.0. The `(int8 value, scale)` pair is self-consistent, which is the contract the scoring op requires.
- `INDEX_INT8` is a `tl.constexpr`, so BF16-only launches compile to the exact pre-INT8 product (verified bit-identical outputs). The kernel argument list always receives a tensor for the ledger slot (`index_cache` as a dummy when unused), so the optional `index_scale` does not flip the kernel signature between `None` and tensor and creates no extra specialization beyond the `INDEX_INT8` two-state constexpr and the int8 pointer dtype.
- A forward without attention metadata only zeroes the attention output and does not touch the cache.
- No new environment variable. MoE, FlashComm, and speculative-decoding policy are unchanged.

## Origin and Differences

- **Origin**: Ascend PR #15772 and vLLM `fusedMiniMaxQNormRopeKVInsertKernel`. This implementation is independent of #15772 and targets current Ascend main.
- **Differences**: The operator lives in `ops/triton/msa` with the other MiniMax-M3 Triton kernels. Separate index projections are accepted without a concat or copy. Projection GEMMs stay on the original model path.

## Test Cases

```bash
pytest -q tests/ut/models/minimax_m3
pytest -q tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_int8.py
```

Unit tests cover the fusion guard, fallback, dummy and fake forwards, separate index projections, and cache-insertion order. NPU tests cover 1 to 8192 tokens, several head layouts, partial and full RoPE, shuffled and negative slots, untouched cache regions, non-contiguous inputs, empty inputs, and graph replay after `positions` or slots change. A3 large-prefill validation additionally samples output/cache correctness and latency at 32768, 65536, 131072, and 262144 tokens. Dynamic-cache cases use 3, 64, 5392, and 8192 blocks. Two FP8 cases are skipped when A5 is not available.

The INT8 test compares the A8C8 layout against a two-step reference: a BF16-mode call of the same kernel provides the post-RoPE index rows (the quantization input the separate A8C8 path also uses), and a CPU `amax * (1/127)` + round-to-nearest-even chain provides the expected `(scale, int8)` pair. Scales and untouched-slot behavior (int8 stays 0, ledger stays at its 1.0 initialization) are compared exactly; int8 keys are compared exactly except for a near-tie tolerance — a `|Δq| ≤ 1` difference is accepted only when the fp64 quotient is within `2^-16` of a `.5` boundary, because the on-device FP32 division is not IEEE-correctly-rounded and can flip the rounding direction of an exact tie (observed once in 64,896 elements; the pair stays self-consistent with the scale it was produced from, which is the scoring-op contract).

## Compilation and performance regression tests

The request-size test uses a fresh real JIT function in a single process. After
one warmup it independently varies launch token count, `NUM_SLOTS` (including
0, 1, and aligned/unaligned values), and cache capacity. It asserts that the
JIT dispatch cache still contains one variant and that the compilation entry
point was called only once. Cache writes also verify the changing runtime bound.
This checks actual specialization reuse rather than compilation time or disk
cache file counts.

The layout test warms nine layouts: dense, padded main/index projection rows,
strided positions, padded RoPE rows, independently padded K/V/index cache
blocks, and packed projection input. Each new layout creates one variant;
revisiting every layout with different request sizes creates none. Layout strides
remain compile-time parameters intentionally. Kernel reuse does not imply that
ACLGraph capture buckets or captured scalar arguments change automatically.

```bash
pytest -sv tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py \
  -k 'compiled_variant or layout_variants'
pytest -sv tests/e2e/nightly/single_node/ops/test_minimax_qknorm_rope_cache_performance.py \
  -o junit_family=legacy --junitxml=/tmp/minimax-qk-performance.xml
```

The nightly test compares runtime `NUM_SLOTS` with a generated constexpr
reference that uses exactly the same kernel body. It checks bit-exact outputs
and cache writes, then alternates timing order across five samples. Measurements
use 20 captured calls and 10 replays with NPU Events, excluding compilation.
The 8/16-head cases cover 1, 4, 8, 16, 32, 64, 128, 192, 256 and 512 tokens with
5392 cache blocks. JSON records and JUnit properties include both timings and
the percentage change; no hardware-independent microsecond threshold is imposed.
Performance coverage lives in e2e rather than a separate `benchmarks/` script.
