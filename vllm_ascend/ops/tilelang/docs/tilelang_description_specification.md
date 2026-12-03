> [!NOTE]
> **Filling Instructions**
>
> - Place new TileLang operator implementations under `vllm_ascend/ops/tilelang/`,
>   using functional subdirectories where appropriate.
> - Place operator documents under `vllm_ascend/ops/tilelang/docs/`.
> - Follow the [operator layout and inventory](../README.md#adding-or-moving-an-operator)
>   when adding or moving a module.
> - Name the document after the operator. If a same-named document already
>   exists, add a suffix to distinguish it.
> - Fill in strictly following the template. For items that do not apply, use "N/A"; do not leave them blank or missing.

# Operator name

## Description

- **Function**:
- **Formula**:
- **Algorithm flow**: Include `T.Kernel` block distribution, Cube vs Vector (`T.SimtVF` / `T.SimdVF`) split, and whether mixed Cube/Vector results pass directly from L0C to paired AIV UB via `T.dual_copy` or stage through global memory/workspace.
- **Supported products**: 950PR&950DT Products

## Parameters

> [!NOTE]
> Mark optional arguments and state what happens when they are omitted. For output buffers, specify who owns the storage and how long it remains valid.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |

## Constraints

- Shape, dtype, stride, alignment, and value-range constraints of each input and output parameter
- On-chip buffer/UB limits, persistent workspace requirements, graph-mode (`ACL Graph`), and `torch.compile` support
- Eligibility conditions checked at initialization, cache binding, batch preparation, and launch
- Performance thresholds that select among valid implementations and the workloads justifying them
- Warmup registration timing and wrapper-sharing scope across devices and layouts
- Implementation selection, JIT object lifetime, and specializations shared by each object
- Compile-key fields, dynamic arguments, reachable variants, and the source of compiled executables
- Fallback ownership for valid but unsupported inputs, state preservation on a declined call, and behavior when warmup is disabled or a cache miss occurs inside or outside capture

## Origin and Differences

- **Origin**: which upstream operator or reference implementation it is derived from, or developed from scratch
- **Differences**:
    - NPU adaptation for performance on 950PR&950DT Products;
    - Modified for specific `vllm-ascend` logic or different input parameters

## Test Cases

> [!NOTE]
> **Test Case Instructions**
>
> - Place new single-operator accuracy tests under `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py`, outside the shared `singlecard_ops/` suite.
> - Guard each test module with `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")` and import `tilelang` inside the test or a fixture.
> - For inference scenarios, use the actual shapes and parameter combinations adopted by target models rather than arbitrarily constructed ones.
> - Specify the reference implementation and apply the [reference accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria). Check copied data, indices and untouched state exactly.
> - For an optional implementation, show one kernel hit and one fallback. Link a test assertion or trace that distinguishes the two paths and checks that the fallback runs only once when selected.
> - For stateful updates, check the next call using the state written by the first call. Resetting the state between calls only tests independent executions.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py
```

## Example

Show one representative input from a production caller, the selected implementation and the expected output or state update. Link the operator test that checks this case. If the operator can decline a call, give an input that takes the fallback and explain which condition changed.

For the default launcher, see [TileLang JIT warmup on Ascend](../../../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md) and the [CopyKernel and MatmulKernel integration tests](../../../../tests/e2e/pull_request/ops/tilelang/test_tilelang_integration.py).
