# Fused MLA NoPE Decode Preprocessing

## Description

For Multi-head Latent Attention (MLA) decode without positional encoding
(NoPE), SFA checks [layer eligibility](../mla_preprocess/nope_decode_eligibility.py)
before binding the [preprocessing wrapper](../mla_preprocess/nope_decode_preprocess.py).
The wrapper checks the actual tensor views before launch.
The [fused kernel](../mla_preprocess/fused_rmsnorm_kv_cache.py) applies
RMSNorm to Q and KV, writes packed FP8 KV slots and optionally produces
MXFP8 Q for the projection. On Ascend 950, each Vector task processes
one row. For MXFP8 batches of at least 192 rows, a task processes three
rows to reuse the RMSNorm weights.
The last task processes only live rows. Each valid slot receives one
packed FP8 row. No Cube workspace is required.

## Parameters

| Tensor | Direction | Layout and dtype |
| --- | --- | --- |
| QKV | Input | Contiguous BF16 rows of 1536 Q and 512 KV values |
| Gamma and epsilon | Input | BF16 vectors of length 1536 and 512 with separate RMSNorm epsilons |
| Slots | Input | Contiguous INT32 or INT64 vector, possibly shorter than the graph bucket |
| KV cache | In/out | Caller-owned FP8 E4M3FN pages with 528 bytes per slot, including four FP32 scales |
| Q | Output | BF16 rows consumed by the indexer |
| Quantized Q | Optional output | MXFP8 codes and paired E8M0 scales |

## Constraints

The decode-only consumer must use a full decode graph without PCP or DCP
sharding. The target and merged draft reuse the same kernels on each NPU.
The wrapper accepts inputs through `prepare`, which checks the actual
views and returns a deferred call for a compatible batch. SFA waits for
the KV connector before invoking it. Missing, negative or out-of-range
slots leave the cache unchanged.

## Origin and Differences

The native path normalizes Q separately and writes KV through the existing
SFA cache operation. The fused path prepares the projection input only for
a compatible MXFP8 projection. The same BF16 Q feeds the indexer, and
SFA invokes the native normalization and cache writer only on fallback.

After weight loading, GLM checks whether the Q projection accepts MXFP8
inputs with maximum-exponent scaling. It passes that decision to SFA,
which wraps the returned codes and scales for the projection. Layers with
the same NPU, output format and RMSNorm epsilons share a wrapper. SFA registers
the slot dtypes and row groupings in the model loader's existing JIT
warmup window. Warmup and launch use the same executor cache. With JIT
warmup disabled, the worker skips registration. The wrapper can compile
on demand outside ACL Graph capture. If the layout is incompatible or a
capture key is missing, SFA selects the native path before normalizing Q
or writing KV.

## Test Cases

[CPU tests](../../../../tests/ut/ops/tilelang/test_nope_decode_norm.py)
check warmup, executor reuse, capture misses and both slot index types.
The [Ascend 950 test](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_nope_decode_norm.py)
replays a decode graph with new inputs and slots. It compares Q, MXFP8
projection inputs and packed KV bytes with native SFA.

## Example

A decode graph with 60 requests and six rows per request supplies 360 rows.
A compatible MXFP8 projection uses 120 three-row tasks. An eager batch
stays on native SFA. The caller tests in
[test_sfa_nope_forward.py](../../../../tests/ut/attention/test_sfa_nope_forward.py)
cover projection selection and eager fallback.
