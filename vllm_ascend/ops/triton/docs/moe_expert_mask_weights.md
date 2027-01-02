# moe_expert_mask_weights

## Description

- **Function**: Fuses the MoE local-expert mask and routing-weight
  multiplication used by `TokenDispatcherWithAllGather.token_dispatch`:
  `topk_weights * (expert_map[topk_ids] != -1)`. This is a shared MoE operator,
  not a model-specific kernel.
- **Formula**: `output[t, k] = topk_weights[t, k] * (expert_map[topk_ids[t, k]] != -1)`.
  A kept weight is returned unchanged. A masked weight is multiplied by zero,
  preserving PyTorch's NaN and Infinity propagation instead of overwriting the
  output with zero.
- **Algorithm flow**:
    1. The public wrapper validates matching 2-D `topk_weights`/`topk_ids`
       shapes and a 1-D `expert_map`, makes inputs contiguous, and allocates a
       fresh output.
    2. One 1-D Triton kernel processes a fixed 1024-element tile per program.
       It loads the weight and expert ID, bounds-checks the ID, gathers
       `expert_map[id]`, and multiplies masked weights by zero.
    3. Negative and out-of-range expert IDs are masked out without reading
       outside `expert_map`. Empty outputs skip the kernel launch.
- **Supported modes**: No device-specific kernel branch. The operator targets
  Atlas A2, Atlas A3, and 950PR&950DT Products. Local CPU unit tests exercise
  the kernel body with a fake Triton runtime; NPU accuracy and performance
  validation are left to the nightly single-card test and CI.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `topk_weights` | Input | Routing weights with shape `[tokens, topk]` | FP16 / BF16 / FP32 | ND; arbitrary strides, copied to contiguous inside the wrapper |
| `topk_ids` | Input | Expert indices with the same shape as `topk_weights` | INT32 (integer) | ND; arbitrary strides, copied to contiguous inside the wrapper |
| `expert_map` | Input | Mapping from global expert index to local index, with `-1` meaning not owned by this rank | INT32 (integer) | 1-D; arbitrary stride, copied to contiguous inside the wrapper |
| Return value | Output | Fresh contiguous tensor with the shape, dtype, and device of `topk_weights`; inputs are not mutated | Same as `topk_weights` | ND |
| `BLOCK_SIZE` | Internal compile-time attribute | Flattened elements processed by one program; fixed at `1024` | Integer | Scalar |

## Constraints

- `topk_weights` and `topk_ids` must be 2-D with identical shapes;
  `expert_map` must be 1-D. Other ranks raise `ValueError`.
- `topk_ids` and `expert_map` must be integer tensors on the same NPU device as
  `topk_weights`. Valid production IDs are in `[0, expert_map.numel())`;
  negative or out-of-range IDs are treated as masked entries.
- Inputs may be non-contiguous; the wrapper makes contiguous copies when needed.
  The output is always contiguous and newly allocated, so inputs are never
  mutated.
- The operator is inference-only and out-of-place. There is no host read or
  device synchronization in the wrapper.
- `n_elements` and `num_experts` are marked `do_not_specialize`; the main Triton
  specialization keys are pointer dtypes/alignment and `BLOCK_SIZE`. Changing
  token count or expert-map length changes the grid or runtime scalar rather
  than creating a new kernel variant for those values.
- `ascend_moe_expert_mask_weights` is registered as a custom op with a
  FakeTensor implementation for `torch.compile` and graph capture. The public
  Python wrapper uses `eager_bypass_custom_op`, so eager calls avoid the
  dispatcher round trip while compiled graphs retain the custom-op boundary.
- JIT warmup registers the FP16, BF16, and FP32 weight variants through
  `MoeExpertMaskWeightsKernel` in `TokenDispatcherWithAllGather.__init__`.
  Runtime calls reuse the same wrapper instance. Registration is a no-op
  outside an active `JitWarmupRegistry` window, such as standalone CPU tests.

## Origin and Differences

- **Origin**: Developed from scratch in vLLM Ascend to replace the PyTorch
  sequence `mask = expert_map[topk_ids] != -1; topk_weights = topk_weights * mask`
  in `TokenDispatcherWithAllGather` when the caller inputs have the supported
  shape. It is not an upstream vLLM kernel override.
- **Differences**:
    - Fuses the gather, comparison, cast, and multiplication into one Triton
      kernel instead of materializing the boolean mask and intermediate
      tensors.
    - Preserves masked NaN/Inf propagation and returns a fresh contiguous
      output.
    - The dispatcher keeps the original PyTorch expression as a fallback when
      the shapes or ranks do not match the fused operator contract.

## Test Cases

CPU unit tests cover matching reference values (including NaN/Inf and zero
weights), non-contiguous inputs, out-of-range IDs, empty inputs, invalid
shapes, and warmup registration/compile keys. They run the kernel function body
with a fake Triton runtime:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/ops/triton/qwen4_exp/test_moe_expert_mask.py \
  tests/ut/model_executor/warmup/test_moe_expert_mask_warmup.py \
  tests/ut/ops/test_token_dispatcher.py
```

The single-card NPU test covers representative Qwen4Exp-style `topk=8` routing
shapes and dtypes, graph replay, `torch.compile`, and invalid-ID masking.
NPU execution is expected through nightly/CI hardware:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_expert_mask_weights.py
```
