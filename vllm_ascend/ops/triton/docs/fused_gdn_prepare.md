# Fused GDN projection preparation

The [shared FLA operator](../fla/fused_gdn_prepare.py) and the
[Qwen4Exp packed operator](../qwen4_exp/fused_gdn_prepare.py) implement the
same projection preparation with different launchers.

## Description

- **Function**: Materialize dense QKV, B and A, and zero the complete GDN
  output buffer in one launch. Z remains a view of the input.
- **Formula**: `QKV = QKVZ[:, :Q]`, `Z = QKVZ[:, Q:].reshape(T, H, D)`,
  `B = BA[:, :H]`, `A = BA[:, H:]`, `core = zeros(T, H, D)`.
- **Algorithm flow**: The shared `fused_gdn_prepare_kernel` uses compile-time tiles
  of one, two, four or sixteen token rows. It copies QKV and B/A and initializes core
  with masks for row and column tails. Only column block zero copies B/A;
  their tile width follows the head count instead of the QKV width.
  Qwen4Exp uses one kernel with tasks of eight tokens by 1024 features.
  The launcher caps the number of programs at the available vector cores and
  distributes contiguous task ranges evenly. Only feature block zero copies B/A.
- **Supported modes**: NPU inference with eager execution and graph padding.
  The shared FLA path has ACLGraph replay coverage. Hardware validation for the
  narrow/full-row tiles was performed on Ascend 910_9382 (A3), and the
  projection and norm-scatter tests also passed on Ascend 910B3 (A2). The wide
  16x1024 tile was validated on Ascend 950DT (A5); A2/A3 lack
  `HardwareCapability.GDN_PREPARE_WIDE_TILE` and retain the 1x1024 fallback
  until wide-tile validation is available.

Production caller: `AscendGatedDeltaNetAttention.forward` in
`vllm_ascend/attention/gdn.py`, for packed, non-interleaved projections.
For the shared path, the caller uses its existing split-and-zero path for a single token: each
QKV/B/A slice is already contiguous, so materializing fresh copies would add
work without removing a downstream copy. Multi-token packed projections use
the fused path when supported. The public operator still returns fresh dense
outputs for every supported token count, including one token.
Separate projections, interleaved layouts and unsupported metadata retain their
existing preparation. Qwen4Exp explicitly opts into the packed launcher.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| mixed_qkvz | Input | Packed QKV followed by Z, shape `[T,Q+H*D]` | FP16/BF16/FP32 | Unit column stride; padded row stride allowed |
| mixed_ba | Input | Packed B followed by A, shape `[T,2*H]` | FP16/BF16/FP32 | Unit column stride; padded row stride allowed |
| qkv_width | Attribute | Local QKV width Q | Positive integer | Scalar |
| num_v_heads | Attribute | Local V heads H (shared FLA accepts at most 1024) | Positive integer | Scalar |
| head_v_dim | Attribute | V head dimension D | Positive integer | Scalar |
| core_attn_out | Input/output (optional, Qwen4Exp only) | Caller-owned core buffer, shape `[T,H,D]` | QKVZ dtype | Contiguous; on the input device |
| mixed_qkv | Output | Dense QKV `[T,Q]` | QKVZ dtype | Contiguous |
| z | Output | Z suffix `[T,H,D]`, aliases QKVZ | QKVZ dtype | View |
| b, a | Output | Dense B and A, each `[T,H]` | BA dtype | Contiguous |
| core | Output | All-zero GDN output `[T,H,D]` | QKVZ dtype | Contiguous |

## Constraints

Inputs must have matching token counts and devices. BA must match the local
projection shard. The model caller additionally requires QKVZ to have the hidden-state
dtype. QKVZ and BA inputs are read-only. QKV/B/A are fresh allocations. The core
buffer is allocated unless the Qwen4Exp caller supplies it. Every output
row is initialized, including graph padding. Empty batches launch no kernel.

For shared FLA, let `W = max(Q,H*D)`. Only `qwen3_5_text` dense layers opt in to
wide tiles. Runtime dispatch and the warmup descriptor carry the same
`allow_wide_tile` flag (default `False`). Apply the following rows in order:

| Condition | Rows per program | Columns per program |
| --- | --- | --- |
| FP32 QKVZ | 1 | 1024 |
| W > 8192 and `allow_wide_tile=False` | 1 | 1024 |
| W > 16384 | 1 | 1024 |
| FP16/BF16, T >= 8192 and W <= 2048 | 4 | Next power of two of W |
| FP16/BF16, W <= 8192, and either T < 16 or (W <= 1024 and T < 1024) | 1 | Next power of two of W |
| Remaining FP16/BF16 with W <= 8192 | 2 | Next power of two of W |
| FP16/BF16, 8192 < W <= 16384, profile supports `GDN_PREPARE_WIDE_TILE`, T < 16 | 1 | 1024 |
| FP16/BF16, 8192 < W <= 16384, profile supports `GDN_PREPARE_WIDE_TILE`, T >= 16 | 16 | 1024 |
| FP16/BF16, 8192 < W <= 16384, profile lacks `GDN_PREPARE_WIDE_TILE` (A2/A3) | 1 | 1024 |

Using the maximum of QKV and core widths ensures the complete core allocation
is initialized even when it is wider than QKV. The generic 1024-column fallback
also covers FP32 inputs, widths above 16384, and wide projections on profiles
that do not enable the wide tile. The 16x1024 wide tile uses a 16K-element
QKV tile and up to another 16K elements for core initialization (64 KiB total
in BF16), compared with 48 KiB for the narrow 2x8192 full-row tile and 4 KiB
for the old wide fallback. It is enabled by
`HardwareCapability.GDN_PREPARE_WIDE_TILE` on the A5 profile (validated on
Ascend 950DT, 248 KiB usable UB), lifting the Qwen3.8 packed GDN QKV-width
10240 path from ~0.4 TB/s to ~2 TB/s; A2/A3 wide-tile validation is pending.
All row tiles use the same two-dimensional indexing and row/column masks,
including `BLOCK_ROWS=1`.

Shared FLA encloses allocations and writes in a functional custom op to avoid AOT
cloning fresh mutation arguments. Its fake implementation preserves shape,
dtype, device and dense output strides. Z is constructed outside the custom op
so its alias relationship remains visible. Global row bases and column-block
products are promoted to int64 before large multiplications.

Shared FLA callers check `supports_gdn_prepare` before dispatch. Tile widths and
input strides are compile-time constants. Token count is a runtime argument in
both kernels; shared FLA can still select a different tile family at a dispatch
threshold. For Qwen4Exp, task count is also a runtime argument. Its compile-only
warmup uses one token representative per registered shape and dtype combination.

## Origin and Differences

Extracted from the combined A3 optimization work in #22489, originally based on
the preparation kernel in #21820. Combines the generic-only #23250 and
prefill-only #23248 into one implementation and one model integration.
The Qwen4Exp launcher balances fixed-size tasks across vector cores and can
initialize a caller-owned core buffer.
There is no Q/K normalization, gate activation, convolution or state update.

Representative Qwen3.5/Qwen3.6 shapes at TP size P are QKVZ `[T,12288/P]`,
QKV `[T,8192/P]`, BA `[T,64/P]`, and core `[T,32/P,128]`. Qwen3.8 dense
QKVZ is `[T,16384/P]` (QKV `[T,10240/P]`, 48 local V heads at TP=1).

## Test Cases

Use PyTorch slicing, contiguous copies, and zero initialization as the reference
(`rtol=0`, `atol=0`). The Qwen4Exp NPU test covers QKV widths 5120 and 10240,
24 and 48 local V heads, head dimension 128, FP16/BF16, padded inputs, empty
batches, tail tiles, and special floating-point values.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py::test_fused_gdn_prepare
```

Shared FLA dispatch and Prepare warmup are covered by the CPU tests:

```bash
pytest -q tests/ut/ops/test_fused_gdn_prepare.py
pytest -q tests/ut/model_executor/warmup/test_gdn_prepare.py
```
