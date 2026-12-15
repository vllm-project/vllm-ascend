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
> Mark optional parameters and give their defaults.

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
> - For nightly coverage, place new accuracy tests under `tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_<operator>.py`. Both A3 and A5 collect this suite.
> - Guard each module with `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")`. Import `tilelang` and any modules that require it inside the test or a fixture.
> - Give the exact test command for your operator. The single-card jobs do not collect the sibling `ops/tilelang/` directory. Run tests there explicitly, as in the Kimi example below.
> - For inference scenarios, use the actual shapes and parameter combinations adopted by target models rather than arbitrarily constructed ones.
> - Specify the reference implementation and apply the [reference accuracy criteria](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#reference-accuracy-criteria).

## Example

See [KDA RecoverSSM Verify](kda_recoverssm.md) for a production operator document and
[its single-card accuracy test](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py)
for reference comparisons and ACL Graph replay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
```

For JIT integration, see [TileLang JIT warmup on Ascend](../../../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md)
and the [CopyKernel and MatmulKernel smoke tests](../../../../tests/e2e/pull_request/one_card/test_tilelang_a5.py).
