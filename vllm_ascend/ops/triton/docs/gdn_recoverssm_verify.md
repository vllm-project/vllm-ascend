# GDN RecoverSSM Verify

## Description

- **Function**: Verify a speculative Gated DeltaNet (GDN) window from a paged
  recurrent checkpoint. Return per-token outputs and emit compact FP32 replay
  records for [state commit](gdn_recoverssm_commit.md).
- **Formula**: Apply raw GDN gates, optional Q/K normalization, and the forward
  recurrence below.
- **Algorithm flow**: Verify the tokens of each speculative request using
  the general tiled recurrence, the Atlas A3 BF16 MIX kernel with fused
  sigmoid RMSNorm, or the A3 FP32 checkpoint projection. All paths leave
  the persistent checkpoint unchanged.
- **Supported modes**: Eager execution and NPU graph replay. The A3
  optimization below is optional. Ascend 950 keeps its existing dispatch.

### Recurrence

For one value head, let `S` be `[V, K]`. Its query/key head is
`value_head // (HV / HK)`. The gate is scalar per value head:

```text
x = a + dt_bias
softplus_x = log(1 + exp(softplus_beta * x)) / softplus_beta
             if softplus_beta * x <= softplus_threshold else x
g = -exp(A_log) * softplus_x
d = exp(g)
beta = sigmoid(b)

q_hat = q * rsqrt(sum(q * q) + 1e-6)  # if normalization enabled
k_hat = k * rsqrt(sum(k * k) + 1e-6)  # if normalization enabled
q_scaled = q_hat * scale
D = S * d
u = beta * (v - D @ k_hat)
S_next = D + u[:, None] * k_hat[None, :]
output = S_next @ q_scaled
```

Without normalization, `q_hat=q` and `k_hat=k`. Default scale is `K**-0.5`.
State arithmetic and normalized keys are FP32; normalized keys are not rounded
back to activation dtype before recording. Outputs are stored in the output
tensor's dtype.

### Kernel launch

The general recurrence grid is `(ceil(V / BV), HV, B)`. Verify uses `BK=next_power_of_2(K)` and normally
`BV=min(next_power_of_2(V), 64)`. The Ascend 950 branch can select a 128-wide value
tile when its occupancy checks retain at least 96 programs. Verify uses four
warps and disables FP fusion. Shapes, inner strides, head geometry and activation
options participate in specialization; variable metadata values remain on device.

### Atlas A3 verification

The shared [adapter](../../tilelang/gdn_recoverssm_adapter.py) selects
TileLang when the hardware profile, model, window and input layout allow it.
Otherwise it calls Triton. The A3 profile enables
`GDN_RECOVERSSM_SHORT_WINDOW`, including the optional `sigmoid_norm`
fusion. The A5 profile retains TileLang and the wide-tile Triton fallback.

Pure MTP3 decode (`Q=4`) on A3 can fuse sigmoid-gated RMSNorm in a single
mixed-core (`MIX`) launch when `K=V=128`, `HK in {8, 16}`, `HV/HK in {2, 3}`,
Q/K/V, checkpoint and output are BF16, Q/K/V share a packed row allocation,
default scale and softplus with Q/K normalization are active, checkpoint and
replay inner strides are dense, offsets and gate parameters have unit stride,
and Triton-Ascend mixed-core primitives (`scope`) are available. The attention
layer keeps separate normalization for mixed batches, scatter output, and
non-MIX layouts.

Within MIX, Verify rounds each raw output to BF16 before FP32 normalization,
applies the weight and sigmoid gate, and leaves replay records unchanged. The
replay vector fields occupy 256 floats (128 correction and 128 key) before
scalar decay. Passing an incompatible explicit `sigmoid_norm` tuple directly to
`gdn_recoverssm_verify` raises `ValueError` before any output or replay writes.

MIX packs non-unit gate head strides in `a` and `b` before launching. Let
`J = B * HK` and `C` be the available Cube count. Launch
`ceil(J / ceil(J / C))` programs. This is the smallest grid that keeps the same
maximum job count per program before skipping inactive rows. For example,
`B=1, HK=8` launches 8 programs, and 160 jobs on 24 Cubes need at most seven
jobs per program so 23 programs suffice. Each program reserves two slots. The
kernel reads the grid size at runtime instead of specializing on it.

Cube loads Q/K before the state tile and computes the Gram matrix before
the state projection. Each AIV releases its slot in the two FP32 buffers
after reading both matrices. Dense windows load K/V before waiting for
Cube. Shorter windows load K/V after releasing the slot, so those reads
do not delay the next projection.

A packed token spans `2 + GQA` bands (Q, K and the value heads). The
temporary projection stores `4 * (2 + GQA) - GQA` rows because it ends at
the last K. This omits no value from the recurrence. Cube signals ready
on event 6 and the vector side releases the slot on event 5. The two IDs
identify opposite directions and are independent of the slot count.

For GQA3 when T <= 3 × B, Cube uses 16 rows for one to three live tokens
and 32 rows for four. The last K is at row 11 or 16 (zero-based) for
three or four tokens. Both sizes share the same buffer strides and flags.

For GQA3, the AIVs alternate between reading heads [0, 1] and [1, 2].
The first partition writes only head 0. Empty rows and null pages consume
no buffer slots.

Dispatch uses captured row and token counts including padding. When T > 3 × B, both
GQA ratios batch eight Q/K reciprocals after scalar square roots, and GQA3
unrolls all four steps. For shorter GQA3 batches, each AIV precomputes the
first two Q/K pairs and computes later pairs as needed. Replay masks reads
and writes by live lengths and page IDs.

### Atlas A3 FP32 checkpoint projection

For unfused calls, the A3 profile also supports windows `1 <= Q <= 16`
with `HK=16`, `HV=32`, `K=V=128` and Q/K normalization enabled.
It requires BF16 Q/K/V, gates and output, INT32 request metadata, FP32
checkpoint tiles with inner strides `(128, 1)`, unit head strides for gate
inputs and parameters, and unit replay field stride. Q/K/V can be packed
views or separate tensors. Other layouts or longer windows use the tiled
recurrence. This path does not change Commit or the replay format.

Four kernels compute gates, pack normalized keys and scaled queries,
project the checkpoint and compute Gram matrices, then apply earlier
corrections in token order. For a packed vector `x`, each step updates
`S @ x` as `d * (S @ x) + u * (k_hat @ x)`. This saves repeated full
state updates. Reordering FP32 reductions can change generated tokens.

The packed row count `R = max(16, next_power_of_2(2 * Q))` leaves equal
space for keys and queries. The solver specializes on Q and unrolls
`Q * (Q - 1) / 2` pairs. The cap limits compilation cost. Scratch storage
uses `4 * (2*T*HV + B*HK*R*(K+R) + B*HV*R*V)` bytes per invocation,
excluding allocator padding and output. Scratch follows the active stream
and graph capture. Live row lengths and page IDs remain on device.

## Parameters

`B` is the number of speculative rows, `T` the flattened token count, `P` the
page count, `Q` the window capacity, `HK/HV` the local query-key/value head
counts, and `K/V` the key/value widths.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `A_log`, `dt_bias` | Input | Per-value-head log decay scale and gate bias, each `[HV]` | Floating point, converted to FP32 in the kernel | 1D with explicit head stride |
| `a`, `b` | Input | Raw gate and beta inputs, each with `T * HV` elements, reshaped to `[T, HV]` | Floating point, converted to FP32 in the kernel | Strided for MIX (packed when head stride != 1) and consumed directly by the general recurrence |
| `q`, `k` | Input | Query and key, each `[1, T, HK, K]` | BF16 in the NPU tests, converted to FP32 in the kernel | ND with inner strides `(K, 1)` |
| `v` | Input | Values `[1, T, HV, V]` | BF16 in the NPU tests, converted to FP32 in the kernel | ND with inner strides `(V, 1)` |
| `checkpoint_state` | Input | Persistent state `[P, HV, V, K]`, read during verification | FP32 or BF16 | Paged ND with explicit strides |
| `replay_cache` | Output | Caller-supplied buffer `[P, HV, Q, V + K + 1]`, written for valid pages and tokens | FP32 | Paged ND with explicit strides |
| `query_start_loc` | Input | Cumulative token offsets `[B + 1]` | INT32 or INT64 | Strided 1D |
| `state_indices` | Input | Source page IDs `[B]`. Nonpositive IDs select inactive rows | INT32 or INT64 | Strided 1D |
| `spec_query_len` | Attribute | Window capacity `Q` | Python int | Positive scalar |
| `scale` | Attribute | Query scale. Default `None` selects `K**-0.5` | Python float or `None` | Scalar / N/A |
| `softplus_beta` | Attribute | Positive softplus beta, default `1.0` | Python float | Scalar |
| `softplus_threshold` | Attribute | Threshold for the softplus linear branch, default `20.0` | Python float | Scalar |
| `use_qk_l2norm_in_kernel` | Attribute | Whether to normalize Q/K, default `True` | Python bool | Scalar |
| `sigmoid_norm` | Optional input | Gate, RMSNorm weight and epsilon for the A3 path. Defaults to `None` | Tensor, tensor, float | `[T, HV, V]`, `[V]`, scalar |
| `out` | Output | Returns the supplied output buffer. Default `None` allocates a contiguous tensor with `v`'s shape and dtype | Supplied buffer dtype or `v.dtype` | `[1, T, HV, V]` with inner strides `(V, 1)` |

For each page, head and token, the FP32 replay record is:

| Slice | Stored value |
| --- | --- |
| `[..., :V]` | Correction `u` |
| `[..., V:V + K]` | Effective key `k_hat`, repeated across associated value heads |
| `[..., V + K]` | Effective scalar decay `d = exp(g)`, not the log gate |

In the general recurrence only the first value tile writes key and decay.
Value tiles write disjoint correction slices. No full `[V, K]` state is stored per speculative token.
Replay payload per page is `4 * HV * Q * (V + K + 1)` bytes, excluding checkpoint,
convolution, outputs and metadata. This is a storage formula, not measured memory.

## Constraints

- MIX packs non-unit head strides in `a` and `b`; the general kernel uses the supplied strides directly.
- All tensors share a device. Non-unit strides on `A_log` or `dt_bias` use the general recurrence. FP32 projection accepts strided offsets and padding between replay positions, heads and pages.
- Query offsets start at zero, end at or below `T` for padded inputs, and are nondecreasing. Every request
  span is at most `Q`, the aggregate capacity is `T <= B * Q`, and positive
  page IDs must be in range.
- A nonempty query on a null page produces zero output and leaves replay
  unchanged. Empty verification returns its output buffer without launching.
- Finish verification before commit consumes records for the same checkpoint
  and window. Autograd is N/A.

## Origin and Differences

- **Origin**: The raw-gate interface and page layout follow
  [upstream vLLM GDN RecoverSSM](https://github.com/vllm-project/vllm/pull/61309).
- **Differences**: The Ascend operator accepts explicit page strides, fuses
  checkpoint projections, Q/K Gram matrix, recurrence and sigmoid-gated RMSNorm
  in a single mixed-core (`MIX`) launch on Atlas A3, and selects a larger value
  tile on Ascend 950 when the request/head grid is large enough.

## Test Cases

### Reference implementations

- [cpu_reference](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/gdn_recoverssm_test_utils.py#L119) evaluates the forward GDN recurrence on CPU in FP64. Tests compare
  the token output and the correction, effective key, and decay fields.
- The AscendC comparison runs `recurrent_gated_delta_rule` one token at a
  time on the same pre-normalized BF16 Q/K, with internal normalization
  disabled in the verify wrapper.

### Accuracy criteria

[check_accuracy](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/gdn_recoverssm_test_utils.py#L31) checks shape and finiteness, then computes error on
CPU in FP64. Tolerances use the actual output's storage dtype.

| Output dtype | rtol | atol | Fixed floor for the maximum absolute error limit |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | `0.1` |
| BF16 | `2^-6` | `2^-6` | `1.0` |
| FP32 | `2^-10` | `2^-16` | `0.01` |

Each arithmetic comparison requires at least 99% of elements to satisfy
`abs(actual - expected) <= atol + rtol * abs(expected)`, and the maximum
absolute error must be at most
`max(floor, 32 * torch.finfo(actual.dtype).eps)`. The shared checker also covers FP16 in its self-test.
Padding and cache regions expected to stay unchanged use exact checks.
The checker records per-comparison metrics as `accuracy/<label>` JUnit properties.

### Coverage

| Test function | Cases | Verification performed |
| --- | ---: | --- |
| [test_accuracy_gates](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L33) | 3 | Self-tests the 99% boundary and worst-element limit for FP16, BF16, and FP32. |
| [test_verify_preserves_head_padding](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L47) | 1 | Padded head strides, strided source indices, and exact checkpoint and replay padding checks. |
| [test_verify_ragged_tiles_and_small_norms](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L74) | 6 | Ragged K/V tiles, small and zero Q/K norms, custom gates, strided INT64 offsets and supplied output. |
| [test_verify_small_norms_against_ascendc](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L114) | 4 | Token outputs against the AscendC recurrence at four input magnitudes. |
| [test_verify_empty_and_null_rows](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L121) | 3 | Empty batch and page IDs 0 or -1, with zero or empty outputs and unchanged cache backing. |
| [test_verify_configured_window_dispatch](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L136) | 6 | Windows 1/2/4/5/9, FP32 and BF16 checkpoints, and tile/grid checks. |
| [test_verify_projected_window](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L167) | 20 | A3 FP32 projection for Q=1–16 and fallback for Q=17, BF16 checkpoint or strided gate heads. Compare outputs and replay with the FP64 recurrence. Check null and empty rows, checkpoint and padding preservation, and graph replay at Q=4/6/8/16 with changed lengths and page IDs. |
| [test_verify_strided_gqa](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L222) | 4 | GQA 1–4, custom softplus, optional normalization, strided A/B, strided log decay and bias, empty rows and null pages on the general recurrence. |
| [test_verify_sigmoid_norm](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py#L264) | 7 | Qwen4 and Qwen3.8 Flash Next A3 MTP3 MIX layouts at B1, dense B2, ragged B6, shrunk B10/B16 grids, sparse B16 with four live rows for GQA3, and B32 multi-wave ping-pong reuse. Compare against the FP64 recurrence rounded to BF16 before gated RMSNorm. Reject truncated gate width, non-MIX scalar options, and separate Q/K/V allocations with fused norm before any writes, while verifying unfused separate Q/K/V falls back to the general recurrence. Check untouched replay slots, checkpoint preservation, and NPUGraph replay with NaN-filled buffers, changing lengths and page IDs. |

The 54 cases include Qwen3.6-35B-A3B TP1 (`HK/HV=16/32`, `Q=1–17`),
TP4 (`HK/HV=4/8`, `Q=5`)
and Qwen3.8-27B TP2 (`HK/HV=8/24`, `Q=9`), all with `K=V=128`.

### Test command

Run from the repository root with the Ascend NPU test stack.

```bash
pytest -sv -o junit_family=xunit1 \
  tests/e2e/pull_request/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py \
  --junitxml=gdn_recoverssm_verify.xml
```

### Recorded NPU results

Atlas A3, CANN 9.3.0.P250, Triton 3.6.0. The original 34 tests passed. The fused RMSNorm cases matched the FP64 reference at 100% of elements within tolerance. Maximum absolute errors for fused output and replay were 0.014135 and 4.32e-7 or less, respectively. Across those 34 cases the maxima were at most 0.014949 (BF16) and 1.09e-6 (FP32).

Atlas A3, CANN 9.3.0.P036, Triton-Ascend 3.6.0+dev20261215. All 54
cases passed, including 20 new projection and fallback cases. For projected Q=1–16 the
maximum absolute errors against FP64 were below 1.22e-4 for BF16 output
and 4.54e-7 for FP32 replay fields.

## Example

With `query_start_loc=[0, 3]`, `state_indices=[1]` and `Q=5`,
verify reads checkpoint page 1 and returns three token outputs.
It writes records into `replay_cache[1, :, :3, :]` and leaves checkpoint page 1
unchanged. The records are available to commit after sampling.
