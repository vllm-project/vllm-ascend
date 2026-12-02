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
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |

## Constraints

- Shape, dtype, stride, alignment, and value-range constraints of each input and output parameter
- On-chip buffer/UB limits, persistent workspace requirements, graph-mode (`ACL Graph`) and `torch.compile` support
- Compile-key domain, specialization boundaries, and JIT warmup scope/configuration

## Origin and Differences

- **Origin**: which upstream operator or reference implementation it is derived from, or developed from scratch
- **Differences**:
    - NPU adaptation for performance on 950PR&950DT Products;
    - Modified for specific `vllm-ascend` logic or different input parameters

## Test Cases

> [!NOTE]
> **Test Case Instructions**
>
> - Single-operator accuracy test cases should be placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_<operator>.py`.
> - Guard each test module with `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")` and avoid top-level `tilelang` imports, because nightly jobs on non-950 hardware (such as `singlecard-ops-a3`) also collect `singlecard_ops/`.
> - For inference scenarios, use the actual shapes and parameter combinations adopted by target models rather than arbitrarily constructed ones.
> - Specify the reference implementation and apply the unified precision tolerance criteria from `docs/source/developer_guide/contribution/contributing_tilelang_operators.md`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_<operator>.py
```

## Example

Until the first production TileLang operator lands under `vllm_ascend/ops/tilelang/`, refer to the committed infrastructure smoke test as the working reference:

- **Integration reference**: `tests/e2e/pull_request/one_card/test_tilelang_integration.py` (`CopyKernel` and `MatmulKernel`)
- **Warmup design guide**: `docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md`

The reference test exercises `AscendTileLangJitKernel` warmup registration, cache reuse, persistent workspaces, non-default streams, ACL Graph capture/replay, and `torch.compile` FakeTensor integration. Replace this section with a worked production operator doc under `vllm_ascend/ops/tilelang/docs/<operator>.md` and its single-card accuracy test under `tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_<operator>.py` once the first production operator merges.
