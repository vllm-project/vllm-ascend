# Fused MLA NoPE Decode Preprocessing

## Description

- **Function**: Normalize the Q and KV slices of a GLM-5.3-Flash NoPE projection. Return BF16 Q to the indexer, optionally quantize Q for the projection and write the packed FP8 KV cache.
- **Formula**: For each slice, `y = gamma * x / sqrt(mean(x²) + eps)`. Pack the 512 normalized KV values as four groups of 128 FP8 codes with four FP32 scales. For MXFP8 Q, use maximum-exponent scaling.
- **Algorithm flow**: [The Vector kernel](../mla_preprocess/fused_rmsnorm_kv_cache.py) launches `T.Kernel(ceildiv(rows, rows_per_task))`. Each task loads both weights and processes one or three rows with `T.SimdVF`, truncating the last group. Cube, `T.SimtVF` and L0C transfers are N/A.
- **Supported products**: 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `qkv` | Input | Q followed by KV, one contiguous projection per token | BF16 | [T, 2048] |
| `gamma_q`, `gamma_kv` | Input | Contiguous RMSNorm weights | BF16 | [1536], [512] |
| `q_eps`, `kv_eps` | Attribute | Separate RMSNorm epsilons | Float | Scalars |
| `slots` | Input | Contiguous physical slot IDs, one per writable row | INT32 or INT64 | [S] |
| `cache` | Input/Output | Caller-owned paged storage, valid until page reuse | FP8 E4M3FN with embedded FP32 scales | [P, B, 1, 528] |
| `packed_head_dim` | Attribute | Width of one packed slot in bytes | Integer | 528 |
| `quantize_q` | Attribute | Model-selected projection mode. False returns no projection tuple | Boolean | Scalar |
| Q | Output | New tensor retained by the caller for indexing | BF16 | [T, 1536] |
| Projection | Output | Optional new codes and paired scales, retained through projection. Absent when quantization is disabled | FP8 E4M3FN, E8M0 bytes | [T, 1536], [T, 24, 2] |

## Constraints

The decode-only consumer must use a full decode graph without PCP or DCP
sharding. The target and merged draft reuse the same kernels on each NPU.
The wrapper accepts inputs through `prepare`, which checks the actual
views and returns a deferred call for a compatible batch. SFA waits for
the KV connector before invoking it. Missing, negative or out-of-range
slots leave the cache unchanged.

[Layer and batch checks](../mla_preprocess/nope_decode_eligibility.py) require zero RoPE width, positive row, slot and page counts, matching devices and contiguous storage. QKV and cache start at 32-byte aligned offsets. The caller may provide fewer slots than rows. Optional input arguments are N/A.

The UB footprint is bounded by one 1536/512 row and its weights and reduction buffers. Grouping reuses weights serially. There is no persistent workspace. For MXFP8 decode, the 192-row crossover amortizes weight loads over three rows per task while retaining 64 tasks for a full Vector wave. Smaller batches and BF16-only Q use one row per task. Direct `torch.compile` tracing is N/A. SFA dispatches in the full decode graph path.

After weight loading, GLM checks whether the Q projection accepts MXFP8
inputs with maximum-exponent scaling. It passes that decision to SFA,
which wraps the returned codes and scales for the projection. Layers with
the same NPU, Q and KV epsilons and `quantize_q` share a
[wrapper](../mla_preprocess/nope_decode_preprocess.py).

SFA registers `(slot_dtype, rows_per_task)` in the model loader's JIT warmup
window. An MXFP8 wrapper has four variants and a BF16 wrapper has two.
Row, slot and cache counts are dynamic. The upstream `@kernel_launcher`
uses the same `@tilelang.jit` factory for warmup and execution with target
`ascend`, backend `tvm_ffi` and default passes. If warmup is disabled, the
layout is incompatible or the key is missing, SFA selects the native path
before normalizing Q or writing KV.

## Origin and Differences

- **Origin**: The native SFA Q RMSNorm, KV normalization and packed cache write in [AscendSFAImpl](../../../attention/sfa_v1.py).
- **Differences**: One deferred launch produces both branches. The model determines MXFP8 eligibility and SFA preserves the connector wait before the write.

## Test Cases

[CPU tests](../../../../tests/ut/ops/tilelang/test_nope_decode_norm.py)
check warmup, executor reuse, capture misses and both slot index types.
The [Ascend 950 test](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_nope_decode_norm.py)
replays a decode graph with new inputs and slots. It compares Q, MXFP8
projection inputs and packed KV bytes with native SFA.

[Forward dispatch](../../../../tests/ut/attention/test_sfa_nope_forward.py) checks the fused write against one native normalization, KV computation and cache store on a decline. Compare BF16 Q and every code, scale and untouched cache byte exactly.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_nope_decode_norm.py
```

## Example

For 192 MXFP8 decode rows with INT64 slots, 64 tasks return Q and packed projection inputs. A slot of `-1` leaves its cache row intact. The [replay test](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_nope_decode_norm.py) checks changed inputs and slots. With the same layout and a missing executable during capture, [SFA](../../../../tests/ut/attention/test_sfa_nope_forward.py) selects the native path before any write.
