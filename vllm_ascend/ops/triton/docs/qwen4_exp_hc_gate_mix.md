# qwen4_exp_hc_gate_mix

Source: `vllm_ascend/ops/triton/qwen4_exp/hc.py` (public wrappers:
`hc_gate_mix`, `hc_gate_mix_quant`).

## Description

- **Function**: Applies the HyperConnection (HC) gate to each token row and
  reduces the configured HC streams into one output row. The operator is
  model-specific to Qwen4Exp.
    - `hc_gate_mix` returns the reduced BF16 tensor `[rows, group_dim]`.
    - `hc_gate_mix_quant` (`_hc_gate_mix_quant_kernel`) fuses that reduction with
      per-token symmetric INT8 dynamic quantization, returning a
      `PreparedLinearInput(quantized, scale, output_dtype)` for W8A8 GDN linear layers.
- **Formula**: For row `r`, output column `c`, and `H = hc_count`:

    ```text
    mixed_fp32[r, c] =
        sum(sigmoid(gate[r, s * group_dim + c]) *
            x[r, s * group_dim + c]) / H
        for s in [0, H)
    ```

    For `hc_gate_mix`, `mixed_fp32` is cast to `x.dtype` and stored.

    For `hc_gate_mix_quant`, `mixed_fp32` is rounded to `x.dtype` and cast back
    to `FP32` (`mixed`) to match the two-step materialization of the unfused path,
    then quantized per row:

    ```text
    amax[r] = max_c |mixed[r, c]|
    scale[r] = amax[r] / 127.0
    safe_scale[r] = scale[r]  if amax[r] > 0.0  else 1.0
    quantized[r, c] = clamp(nearbyint(mixed[r, c] / safe_scale[r]), -127, 127).to(int8)
    ```

    Zero rows produce `scale[r] == 0.0` and `quantized[r, :] == 0`, and half-way
    ties use round-to-nearest-even (`tl.extra.cann.libdevice.nearbyint`),
    matching `torch_npu.npu_dynamic_quant`.

- **Algorithm flow**:
    1. For `hc_gate_mix`, the Python wrapper validates the shape, divisibility,
       and inner-stride contract and allocates `[rows, group_dim]` output storage.
    2. For rows at or above the family-specific threshold on an enabled
       hardware profile, `hc_gate_mix` launches
       `_hc_gate_mix_row_block_kernel` with grid
       `(cdiv(rows, 8), cdiv(group_dim, 512))`.
    3. Each row-block program owns an `8 x 512` tile. It initializes one FP32
       accumulator and walks the HC streams with `tl.static_range`, preserving
       the original load, sigmoid, multiply, and accumulate order.
    4. Each program computes one hoisted 2-D mask and reuses it for all stream
       loads and the final store.
    5. If any input or output element offset can exceed `INT32_MAX`, row
       indices are widened to int64 before multiplying by the row stride.
       Normal prefill sizes retain the int32 path.
    6. Smaller batches, unsupported hardware profiles, and empty inputs in
       `hc_gate_mix` use the existing one-row kernel or skip the launch
       respectively.
    7. For `hc_gate_mix_quant`, `_hc_gate_mix_quant` has no hardware profile
       gate or one-row fallback: it validates 2-D matching shapes, unit inner
       stride (`stride(1) == 1`), `dim % hc_count == 0`, and
       `group_dim <= 2048`, allocates `quantized: int8 [rows, group_dim]` and
       `scale: float32 [rows]`, and for `rows > 0` launches
       `_hc_gate_mix_quant_kernel` with grid `(rows,)` and
       `BLOCK_SIZE = next_power_of_2(group_dim)`. Each program accumulates the
       HC streams in FP32, rounds through `x.dtype` back to FP32, computes
       `amax` and `scale = amax / 127.0` (using `safe_scale = 1.0` when
       `amax == 0`), divides via `tl.div_rn`, rounds with
       `tl.extra.cann.libdevice.nearbyint`, clamps to `[-127, 127]`, and stores
       `quantized` and `scale`. Empty inputs (`rows == 0`) skip the kernel
       launch.
- **Supported modes**:
    - For `hc_gate_mix`: the row-block path is enabled for Atlas A2, Atlas A3,
      and A5 profiles. Validation covered `Ascend910B4`, `Ascend910_9382`, and
      `Ascend950PR_9579`. A5 gating is family-level, but `Ascend950DT` was not
      separately profiled. NPU eager execution and NPUGraph capture/replay are
      supported, and the wrapper keeps its existing PyTorch fallback for
      non-NPU tensors.
    - For `hc_gate_mix_quant`: not gated by hardware profile (available when
      Triton is enabled). Operator accuracy was validated on `Ascend910B2C`
      (Atlas A2) in eager mode; Atlas A3, `Ascend950PR`/`Ascend950DT`, and
      NPUGraph capture/replay are not separately validated in the quant nightly
      suite. A PyTorch CPU fallback is provided for non-NPU tensors.

## Parameters

> [!NOTE]
> The public Python interface has three required arguments. Tensor strides and
> kernel tile parameters are internal attributes prepared by the wrapper.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Hidden states with shape `[rows, hc_count * group_dim]`; tested shapes are `[rows, 10240]` (`hc_gate_mix`) and `[rows, 8192]` (`hc_gate_mix_quant`) | BF16 is declared and tested; `hc_gate_mix` preserves input dtype and `hc_gate_mix_quant` records `output_dtype == x.dtype` | ND, unit inner stride, arbitrary row stride |
| `gate` | Input | Gate values with the same shape as `x`; its row stride is supplied independently | Same as `x` | ND, unit inner stride, padded row stride |
| `hc_count` | Attribute | Number of HC streams; compile-time constant `H` in the kernel. The validated model value is `4` | Integer | Scalar |
| Return value (`hc_gate_mix`) | Output | Newly allocated tensor with shape `[rows, group_dim]`; the validated model shape is `[rows, 2560]` | Same as `x` | Contiguous 2-D ND |
| Return value (`hc_gate_mix_quant`) | Output | `PreparedLinearInput(quantized, scale, output_dtype)` where `quantized` has shape `[rows, group_dim]` (`torch.int8`), `scale` has shape `[rows]` (`torch.float32`), and `output_dtype == x.dtype` | `int8` / `float32` / `dtype` | Contiguous 2-D / 1-D ND |
| `rows` | Internal runtime attribute | Number of flattened token rows. It controls the launch grid and tail masks and is marked `do_not_specialize` (`hc_gate_mix` row-block kernel; N/A for `_hc_gate_mix_quant_kernel`, which uses `grid=(rows,)`) | Integer | Scalar |
| `stride_x_row`, `stride_gate_row`, `stride_output_row`, `stride_quant_row` | Internal runtime attributes | Element strides between adjacent input and output rows (`stride_quant_row` is used by `_hc_gate_mix_quant_kernel`) | Integer | Scalar |
| `GROUP_DIM` | Internal compile-time attribute | Number of columns per HC stream; validated model value `2560` (`hc_gate_mix`) and operator-tested value `2048` plus tail `513` (`hc_gate_mix_quant`) | Integer | Scalar |
| `HC_COUNT` | Internal compile-time attribute | Number of HC streams processed by the static loop | Integer | Scalar |
| `ROWS_PER_BLOCK` | Internal compile-time attribute | Rows owned by one program in `_hc_gate_mix_row_block_kernel`; fixed to `8` (N/A for `_hc_gate_mix_quant_kernel`) | Integer | Scalar |
| `BLOCK_SIZE` | Internal compile-time attribute | Columns owned by one program tile: fixed to `512` for `_hc_gate_mix_row_block_kernel`; `next_power_of_2(group_dim)` for `_hc_gate_mix_quant_kernel` | Integer | Scalar |
| `WIDE_OFFSETS` | Internal compile-time attribute | Widen row indices to int64 when any maximum element offset exceeds `INT32_MAX` (`_hc_gate_mix_row_block_kernel`; `_hc_gate_mix_quant_kernel` always uses `int64` row index) | Boolean | Scalar |

## Constraints

- `x` and `gate` must be matching 2-D tensors on the same NPU (same-device
  placement is a caller precondition; the wrappers raise `ValueError` for shape,
  divisibility, or inner-stride mismatches).
- The hidden dimension must be divisible by `hc_count`, and both inputs must
  have unit inner stride (`stride(1) == 1`). The row stride may include padding;
  the row-strided tail case is covered on real NPU.
- The public wrapper is out-of-place. It returns newly allocated storage and
  does not mutate `x` or `gate`.
- The validated input dtype is BF16, matching the Qwen4Exp model path. The
  operator-tested shapes are `hc_count=4`, `group_dim=2560` (`hc_gate_mix`) and
  `hc_count=4`, `group_dim=2048` plus tail `group_dim=513` (`hc_gate_mix_quant`).
- `_hc_gate_mix_quant` enforces `group_dim <= 2048` (`_HC_GATE_MIX_QUANT_MAX_GROUP_DIM`)
  so the single-row Triton block (`BLOCK_SIZE = next_power_of_2(group_dim)`)
  stays within Ascend UB capacity, and validates `stride(1) == 1` on both inputs.
- The row-block path applies only to `hc_gate_mix`: it requires
  `QWEN4EXP_HC_GATE_MIX_ROW_BLOCK` and a row count at or above the hardware
  profile threshold (2048 rows on A2/A3 and 1024 rows on A5 based on measured
  host-side crossover; other rows and profiles retain the one-row kernel).
  `hc_gate_mix_quant` always uses `_hc_gate_mix_quant_kernel` for `rows > 0`.
- For `hc_gate_mix` on a contiguous width-10,240 row, the first row whose
  element offset can exceed `INT32_MAX` is 209,715. The host selects
  `WIDE_OFFSETS=True` for that range. The int64 branch is compiled and checked
  against the legacy kernel on A2, A3, and A5. Boundary runs on all three
  devices allocated 209,716 rows, selected the wide-offset path, and matched
  PyTorch 64-bit indexing with zero maximum absolute error.
  `_hc_gate_mix_quant_kernel` always widens its row index to `int64`.
- No device tensor value is read on the host. The host uses only shape, dtype,
  and stride metadata.
- For `hc_gate_mix`, NPUGraph capture and replay keep tensor addresses, shape,
  strides, and launch arguments fixed; refreshing input values before replay is
  covered by `test_qwen4_exp_hc.py`. `hc_gate_mix_quant` registers a `PrivateUse1`
  custom op with `fake_impl` (`_hc_gate_mix_quant_fake`), though NPUGraph replay
  is not separately tested in `test_qwen4_exp_hc_gate_mix_quant.py` or
  `test_qwen4_exp_hc_core.py`.
- JIT keys:
    - `_hc_gate_mix_row_block_kernel`: `rows`, `GROUP_DIM`, `HC_COUNT`,
      `ROWS_PER_BLOCK`, `BLOCK_SIZE`, and `WIDE_OFFSETS`. `rows` is marked
      `do_not_specialize` and the nightly compile-reuse test records compile
      events to verify that row count changes reuse one variant; a forced
      wide-offset case covers that separate constexpr branch.
    - `_hc_gate_mix_quant_kernel`: `GROUP_DIM`, `HC_COUNT`, and `BLOCK_SIZE`
      (no `rows` scalar parameter because `grid=(rows,)`). Compile-event reuse is
      not separately asserted in the quant nightly test.
- No dedicated warmup registration is added. Normal startup or graph capture
  prepares the bounded launch variants used by serving.

## Serving Compile Behavior (`hc_gate_mix` Row-Block Kernel)

A real TP2 A3 serving probe used a fresh Triton cache and recorded every
`_hc_gate_mix_row_block_kernel` compilation in both worker processes (not run
separately for `_hc_gate_mix_quant_kernel`):

| Phase | Input rows | Compilations |
| --- | ---: | ---: |
| Startup | capture/warmup | 2 |
| Serving | 1024 | 0 |
| Serving | 2049 | 0 |
| Serving | 4096 | 0 |
| Serving | 8191 | 0 |
| Serving | 8192 | 0 |

The two startup compilations are the row-block variant for each TP worker.
Changing only the row count reuses that variant. A 1024-row request remains on
the legacy kernel and therefore does not compile the row-block kernel.

## Origin and Differences

- **Origin**: The math and public interface mirror the upstream Qwen4Exp
  HyperConnection glue operator. The existing one-row Triton implementation
  was already in this module; this change adds the Ascend row-block
  specialization.
- **Differences**:
    - NPU adaptation for performance: processes eight rows per Triton program
      for large prefill batches, reducing the program count by up to 8x and
      amortizing scheduling overhead without changing FP32 accumulation order.
    - Tile tuning: at 1024 rows, the shared `8 x 512` tile measured `80.00 us`
      on A2, within 1.45% of the best measured `4 x 512` variant (`78.86 us`),
      and `14.63 us` on A5, within 0.41% of the best measured `32 x 128`
      variant (`14.57 us`). A shared tile avoids per-device tuning. `512`
      divides the production `group_dim=2560` exactly, while one hoisted mask
      supports both exact and tail widths without additional JIT variants. The
      `8 x 512` FP32 accumulator occupies 16 KiB before stream loads.
    - Modified for specific vLLM-Ascend logic: hardware capability gating
      enables the row-block path on A2, A3, and A5, while preserving the
      one-row kernel elsewhere.
    - Added an int64 address branch for tensors whose maximum row-major offset
      exceeds int32 range.
    - Added `hc_gate_mix_quant` (`_hc_gate_mix_quant_kernel`,
      `qwen4_exp_ascend_hc_gate_mix_quant`, and CPU fallback) to fuse HC
      gate-mix reduction with per-token symmetric INT8 dynamic quantization
      (aligned to `torch_npu.npu_dynamic_quant` zero-row `scale == 0.0` and
      `nearbyint` round-to-nearest-even) for W8A8 GDN input projections.
    - CUDA PDL hooks from the upstream implementation are intentionally omitted
      because triton-ascend launches on an NPU stream.
- **Replacement plan**: This is a permanent performance specialization of the
  existing operator. A temporary replacement or removal plan is N/A.
- **Production integration**: `vllm_ascend/models/qwen4_exp/model.py` replaces
  `upstream_hc.hc_gate_mix` with this operator before the upstream Qwen4Exp
  model classes are imported. The custom ops are registered as
  `qwen4_exp_ascend_hc_gate_mix` and `qwen4_exp_ascend_hc_gate_mix_quant`.
  In `process_weights_after_loading` (after `prepare_model_textgr_weights`),
  when PCP and HC sequence parallelism are disabled and a GDN layer has
  `_textgr_enabled == False`, `group_dim <= 2048`, and W8A8 INT8 dynamic
  `AscendMergedColumnParallelLinear` / `AscendColumnParallelLinear` projections
  (`in_proj_qkvz`/`in_proj_ba` or `in_proj_qkv`/`in_proj_ba`/`in_proj_z`),
  `AscendTextGatedResidual._mix_quant_from_xn` (`vllm_ascend/models/qwen4_exp/hc_fused.py`)
  calls `hc_gate_mix_quant` and `AscendGatedDeltaNetAttention`
  (`vllm_ascend/attention/gdn.py`) consumes the returned `PreparedLinearInput`.

## Test Cases

For `hc_gate_mix`, the reference implementation is `_reference_gate_mix` in
`test_qwen4_exp_hc.py`: it evaluates the same grouping, sigmoid, multiply, and
mean operations in PyTorch FP32 before casting to BF16, and the legacy Triton
kernel is a separate bitwise-parity oracle. For `hc_gate_mix_quant`, the oracle
is the unfused NPU path `hc_gate_mix` followed by `torch_npu.npu_dynamic_quant`.

The single-operator NPU suite for `hc_gate_mix` is located under the nightly
single-card Triton directory:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc.py
```

Production binding and shared-wrapper coverage for `hc_gate_mix` (and the other
non-quant HC ops; `qwen4_exp_ascend_hc_gate_mix_quant` is not included in this
core suite) is provided by the supplemental suite:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_core.py
```

It checks registration and full-graph capture for grouped Gemma RMSNorm, SiLU,
gate mix, combine, and fused combine-plus-normalize. It also covers production
Qwen4Exp widths, shared and per-branch weights, optional injection logits,
contiguous and row-strided inputs, and representative row counts. The dedicated
`test_qwen4_exp_hc.py` operator suite remains the accuracy acceptance suite for
`hc_gate_mix` and applies the repository BF16 rule: `rtol=atol=2^-6`, at least
99% of elements within the mixed tolerance, and maximum absolute error no
greater than `1`.

The `test_qwen4_exp_hc.py` suite uses `hc_count=4` and BF16 inputs. It covers:

- rows `2047`, `2048`, and `2049`, including the dispatch boundary;
- `group_dim=513` with rows `1024` and `1025`, including row tails, column
  tails, and combined row-and-column masks;
- contiguous inputs and row-strided inputs, where each input row retains unit
  inner stride but has a padded row stride;
- a non-contiguous, row-strided tail input;
- bitwise output parity between the row-block and legacy kernels with
  `rtol=0, atol=0`;
- the unified BF16 reference tolerance (`rtol=2^-6`, `atol=2^-6`), requiring
  at least 99 percent of elements to pass and maximum absolute error no greater
  than `1`;
- NPUGraph replay after refreshing both input buffers;
- a forced `WIDE_OFFSETS=True` launch checked bitwise against the legacy
  kernel;
- compile reuse across exact-row and row-tail batch counts (`rows` covers
  divisible-by-16 and non-16 row counts, all reusing the same compiled variant).

The dedicated `hc_gate_mix_quant` nightly NPU suite is:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_gate_mix_quant.py
```

It covers `hc_count=4` with `group_dim=2048` (`rows` in `0, 1, 2, 4, 33`) and
non-power-of-2 tail `group_dim=513` (`rows=4`), for contiguous and row-strided
inputs. For `rows=0`, it checks output metadata only. For `rows > 0`, it
compares `quantized` (INT8) and per-row FP32 `scale` separately against the
unfused `hc_gate_mix` + `torch_npu.npu_dynamic_quant` path:

- zero row (row 0): exact `scale == 0.0` and `quantized == 0`;
- rounding boundaries (row 1, where col 0 sets `scale == 1.0` via `127.0` and
  cols 1..8 hit `±0.5, ±1.5, ±2.5, ±3.5`): exact parity with `npu_dynamic_quant`
  round-to-nearest-even (`[127, 0, 0, 2, -2, 2, -2, 4, -4]`);
- per-row FP32 `scale`: `rtol=1e-5, atol=1e-6`;
- `quantized` INT8: maximum difference `<= 1`, with any 1-ULP difference
  occurring only in the half-integer tie neighborhood where reference
  `q_float = unfused_mixed.float() / ref_safe_scale` satisfies
  `|q_float - round(q_float)| >= 0.49`.

CPU dispatch, fallback, validation, and hardware-capability tests remain in the
unit-test suite:

```bash
pytest -q \
  tests/ut/ops/test_qwen4_exp_hc.py \
  tests/ut/ops/test_qwen4_exp_hc_gate_mix_quant.py \
  tests/ut/device/test_hardware_profile.py
```

These tests cover the per-family dispatch thresholds, capability-present and
capability-absent dispatch, A2/A3/A5 capability assignment, `WIDE_OFFSETS`,
and `hc_gate_mix_quant` CPU fallback (zero row and rounding boundaries), fake
metadata, and `stride(1) == 1` / `group_dim <= 2048` validation.

## Example

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.qwen4_exp.hc import hc_gate_mix

rows = 2048
hc_count = 4
group_dim = 2560
x = torch.randn((rows, hc_count * group_dim), device="npu", dtype=torch.bfloat16)
gate = torch.randn_like(x)

output = hc_gate_mix(x, gate, hc_count)
assert output.shape == (rows, group_dim)
assert output.dtype == x.dtype

# Fused gate-mix + per-token symmetric INT8 dynamic quantization (GDN path)
from vllm_ascend.ops.triton.qwen4_exp.hc import hc_gate_mix_quant

gdn_dim = 2048
x_gdn = torch.randn((rows, hc_count * gdn_dim), device="npu", dtype=torch.bfloat16)
gate_gdn = torch.randn_like(x_gdn)
prepared = hc_gate_mix_quant(x_gdn, gate_gdn, hc_count)
assert prepared.quantized.shape == (rows, gdn_dim)
assert prepared.quantized.dtype == torch.int8
assert prepared.scale.shape == (rows,)
assert prepared.scale.dtype == torch.float32
assert prepared.output_dtype == x_gdn.dtype
```
