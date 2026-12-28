# Shared expert gate and add

## Description

- **Function**: Fuse shared-expert gating and addition to an already-reduced routed output. The production caller is `AscendSharedExperts._apply_output_gate`, for MoE layers with a token-local shared-expert gate, including Qwen4Exp.
- **Formula**: `output[m,h] = cast_dtype(cast_dtype(shared[m,h] * cast_dtype(sigmoid(gate[m,0]))) + routed[m+o,h])`. Routed rows past the live row count in an explicit shard contribute zero.
- **Algorithm flow**:
    1. The wrapper validates metadata, allocates the output and directly launches Triton.
    2. One two-dimensional Triton kernel loads shared/routed tiles and one gate per row, masking feature and shard tails.
    3. Arithmetic uses FP32, with casts to the input dtype after sigmoid and multiplication. FP contraction is disabled.
    4. Empty outputs return without a device launch.
- **Supported modes**: No device-specific kernel branch. The preceding revision was tested on Atlas A3. Current-revision device evidence belongs in the PR; A2 and 950PR/950DT need independent validation. A3 results are not A5 validation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `shared` | Input | Complete shared-expert values, `[M,H]` | FP16/BF16/FP32 | ND; independent row and feature strides |
| `gate` | Input | One logit per shared row, `[M]` or `[M,1]` | Same as shared | ND; independent row stride |
| `routed` | Input | Already-reduced routed values, `[R,H]` | Same as shared | ND; independent row and feature strides |
| `routed_row_offset` | Optional attribute | Default `None` requires `R=M`; a nonnegative integer selects a shard | Optional integer | Scalar |
| Return value | Output | Fresh contiguous `[M,H]`; inputs are not mutated | Same as shared | ND |

## Constraints

- Inputs have the same dtype and device. Numerical execution uses NPU; direct Triton tracing is validated separately from CPU launch-metadata checks.
- Omitting the offset requires identical shared/routed shapes. Explicit `0` selects a shard starting at zero and permits trailing padding. This distinction preserves strict ordinary-input validation.
- Shard callers validate TP token ownership, live rows and padding, then trim gathered padding. Masked rows retain the gated shared value and are not valid output tokens.
- TP-partial expert values are unsupported even if their shapes match. Required routed reduction precedes this operation. The caller waits on the routed-ready event after shared gate projection; the outer runtime must not reduce the combined result twice.
- Model guards exclude nonunit routed scaling, routed transforms, hidden padding and superkernel execution; these require different computation/communication contracts. Replicated-weight shard integration remains A5-only; this cleanup does not broaden that rollout.
- The 310P runner explicitly keeps its native gate and ordinary tail addition. Its specialized finish hook returns only gated shared values and cannot satisfy this fusion's combined-output contract. A CPU runner regression covers that separation; this is not 310P device validation.
- Inference-only, out-of-place. One wrapper directly launches Triton for ordinary and shard calls; no separate custom-op registration or fake implementation is needed. Inputs are not mutated.
- Tiling is internal. Gates stay vector-valued even for one row: prior scalar lowering lost BF16 intermediate rounding despite explicit casts and disabled contraction.
- One fixed 8-row, at-most-512-feature tile removes token-count thresholds. It caps the tile at 4096 elements and was selected using contiguous Qwen output layouts; strided layouts remain supported. Calibration of padded stress layouts alone had favored a different geometry and was not representative of the model. One-row overhead and other-device performance must be reported rather than hidden by another scalar fallback.

### Compilation and warmup

`WIDTH`, row strides, `BLOCK_M` and `BLOCK_N` are constexpr addressing/geometry keys. Pointer dtype/alignment, compiler/backend and options may add variants. Row indices are widened before stride multiplication. `enable_fp_fusion=False` preserves intermediate rounding.

`rows`, `routed_rows` and `routed_row_offset` are runtime integers marked `do_not_specialize`. Their values alone do not intentionally specialize the kernel; tile changes still do. One source kernel is not one binary for all layouts.

Python `None` versus an integer selects the metadata contract. Frontend graph guards and graph-cache keys are separate from Triton specialization and are not disabled by `do_not_specialize`.

No separate warmup registration is added. Model warmup, graph capture and serving use the same public wrapper. Report cold compilation, disk-cache restoration and steady execution separately; a cache-size unit test is not serving-wide compilation evidence. Persistent workspace is N/A. Each invocation allocates one output; graph output retention is managed by the framework allocator.

## Origin and Differences

- **Origin**: Developed in vLLM Ascend, not an upstream Triton override; override-table registration is N/A.
- **Differences**:
    - Replaces materialized Sigmoid, Mul and Add with one kernel.
    - Supports ordinary matrices and replicated-weight token shards through one interface.
    - Preserves low-precision rounding, row strides, padding and communication order.
    - Removes scalar/multirow/shard kernel duplication and device-specific wrapper selection.

## Test Cases

The independent reference is `torch.sigmoid(gate) * shared + routed`, with explicit shard slicing. Qwen4Exp uses hidden width 2560. Coverage includes Decode/MTP and Prefill rows, TP2/TP4 tails, independent row strides, empty outputs and feature tails. Other widths exercise interface boundaries rather than claimed model shapes.

General accuracy follows the contribution quality bar: at least 99% of elements meet the dtype-specific mixed tolerance, with its maximum absolute error limit. Historical BF16 rounding regressions require exact agreement, including changed-input graph replay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_add.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_shared_gate_add_compile.py tests/ut/ops/test_fused_moe.py -k "shared_gate_add or local_shared_expert_dp"
```

CPU tests cover registration, FakeTensor/fullgraph and shard metadata; they do not prove NPU numerical correctness. Device tests cover numerical output and observed compilation reuse.

Performance comparisons distinguish native three-op, old fused and current implementations under identical shape/dtype/layout and graph settings. Old-fused versus unified timings are not the total native-to-fused gain. Profiling proves path selection, not end-to-end throughput improvement or model accuracy parity.
