# Fused GDN projection preparation

The [shared FLA operator](../fla/fused_gdn_prepare.py) and the
[Qwen4Exp packed operator](../qwen4_exp/fused_gdn_prepare.py) implement the
same projection preparation with different launchers.

## Description

- **Function**: Materialize dense QKV, B and A, and zero the complete GDN
  output buffer in one launch. For pure PCP (PCP > 1, TP = 1), Qwen4Exp
  can supply `restore_idx` to gather QKV, B and A into logical token order
  during the split. Z remains a zero-copy view in gathered rank-major order
  for downstream gated RMSNorm indexing.
- **Formula**: Without `restore_idx`, `QKV = QKVZ[:, :Q]`,
  `Z = QKVZ[:, Q:].reshape(T, H, D)`, `B = BA[:, :H]`, `A = BA[:, H:]`,
  `core = zeros(T, H, D)`. With `restore_idx`, `QKV[t] = QKVZ[restore_idx[t], :Q]`,
  `B[t] = BA[restore_idx[t], :H]`, `A[t] = BA[restore_idx[t], H:]`, while `Z`
  still aliases `QKVZ[:, Q:].reshape(T, H, D)`.
- **Algorithm flow**: The shared `fused_gdn_prepare_kernel` uses compile-time tiles
  of one, two or four token rows. It copies QKV and B/A and initializes core
  with masks for row and column tails. Only column block zero copies B/A;
  their tile width follows the head count instead of the QKV width.
  Qwen4Exp uses one kernel with tasks of eight tokens by 1024 features.
  The launcher caps the number of programs at the available vector cores and
  distributes contiguous task ranges evenly. Only feature block zero copies B/A.
- **Supported modes**: NPU inference with eager execution and graph padding.
  The shared FLA path has ACLGraph replay coverage. Hardware validation was
  performed on Ascend 910_9382 (A3). The projection and norm-scatter tests also
  passed on Ascend 910B3 (A2) and Ascend 950DT (A5). The A5 tests include
  both output orders for a long PCP2 prefill with 16 local V heads.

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
| restore_idx | Input (optional, Qwen4Exp PCP only) | Logical-to-gathered row map, shape `[T]` | INT64 | Contiguous; on the input device |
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

For shared FLA, let `W = max(Q,H*D)`. Tile selection depends on tensor metadata, without
a host-side prefill/decode flag. Apply the following rows in order:

| Condition | Rows per program | Columns per program |
| --- | --- | --- |
| FP32 QKVZ or W > 8192 | 1 | 1024 |
| FP16/BF16, T >= 8192 and W <= 2048 | 4 | Next power of two of W |
| FP16/BF16, and either T < 16 or (W <= 1024 and T < 1024) | 1 | Next power of two of W |
| Remaining FP16/BF16 with W <= 8192 | 2 | Next power of two of W |

Using the maximum of QKV and core widths ensures the complete core allocation
is initialized even when it is wider than QKV. The generic 1024-column fallback
also covers widths above the full-row tile limit.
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
Pure PCP also warms the `restore_idx` specialization.

The downstream gated RMSNorm kernel limits the row tile to fit the unified
buffer for both gate layouts. It divides a 4096-element budget by the
head tile width and padded head dimension, with a minimum of one row. For
Qwen4-35B-A3B with PCP2 and TP1, a tile holds at most two rows of 16 × 128
features. This applies to both logical and rank-major output order.

For packed TP1 with PCP enabled, the metadata builder registers gated RMSNorm
alongside Prepare in the existing JIT warmup registry. Both output layouts use
an int64 restore index and the packed Z stride. Only scatter also takes int64
indices and a Boolean mask. Warmup uses the layer's activation, weight dtype
and epsilon. It compiles without allocating model inputs or running the kernel.

Row count and strides are runtime arguments. At 512 output rows, the row tile
and dense scatter flag can change. Warmup considers 1 and 512 rows up to the
logical or padded scatter bound and keeps one representative per distinct tile
in each layout. For 16 heads of width 128 this gives four variants. For 32
heads of the same width the tile stays at one row and only two variants are
needed. The existing `kernel_config.enable_jit_warmup` setting controls this
step. Disabling it leaves compilation to the first use of each variant.

With at least 512 scatter rows, nonempty X, and contiguous heads within
each X and Z row, the kernel can load contiguous feature vectors. A
rank-ordered gate with power-of-two head count and dimension uses the
full row when at least two rows fit. For 12 or 24 heads of width 128,
one launch schedules three independent groups of complete heads per row
tile. The respective tiles are `8 × 4 × 128` and `4 × 8 × 128`. Each
task normalizes each head in FP32 over its own 128 features.

Grouped loads use the source row for X and logical Z, and the destination
row for rank-ordered Z. Logical Z must cover X to use grouped loads.
All paths preserve the packed token stride and zero invalid output rows.
Other shapes and layouts retain the masked per-head path. The tile budget
limits feature elements. Actual unified buffer usage depends on compilation.

## Origin and Differences

Extracted from the combined A3 optimization work in #22489, originally based on
the preparation kernel in #21820. Combines the generic-only #23250 and
prefill-only #23248 into one implementation and one model integration.
The Qwen4Exp launcher balances fixed-size tasks across vector cores and can
initialize a caller-owned core buffer.
There is no Q/K normalization, gate activation, convolution or state update.

Representative Qwen3.5/Qwen3.6 shapes at TP size P are QKVZ `[T,12288/P]`,
QKV `[T,8192/P]`, BA `[T,64/P]`, and core `[T,32/P,128]`.

## Test Cases

Use PyTorch slicing, contiguous copies, and zero initialization as the reference
(`rtol=0`, `atol=0`). The Qwen4Exp NPU test covers QKV widths 5120 and 10240,
24 and 48 local V heads, head dimension 128, FP16/BF16, padded inputs, empty
batches, tail tiles, and special floating-point values. The long PCP2 test
checks both output orders for 513 tokens with 16 local V heads. Padded
scatter tests cover 12 and 24 heads with both gate layouts, invalid indices,
strided views and a final tile containing only one valid row. The Norm warmup
test checks the Triton listener for compilation or cache loads during both
output layouts at 508, 511, 512, 513 and 516 rows.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_fused_gdn_prepare.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_fused_gdn_prepare.py
```

The CPU tests cover shared FLA dispatch, Prepare warmup and packed Norm warmup.

```bash
pytest -q tests/ut/ops/test_fused_gdn_prepare.py
pytest -q tests/ut/model_executor/warmup/test_gdn_prepare.py
```
