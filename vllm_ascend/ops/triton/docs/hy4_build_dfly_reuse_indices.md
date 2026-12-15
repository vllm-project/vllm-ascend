# build_dfly_reuse_indices

## Description

- **Function**: Reuse upstream DFly Top-K history filtering, local windows and causal draft indices.
- **Formula**: Keep recalled positions below anchor-window, append the local window, then the visible draft prefix; inactive requests are -1.
- **Algorithm flow**: The upstream public wrapper launches its original [request, query, layer] grid. The official Ascend override table substitutes an otherwise identical kernel with `tl.load(active_ptr + req_idx).to(tl.int1)`.
- **Supported modes**: The compatibility correction targets Triton-Ascend; hardware qualification below is A5 only.

## Parameters

The public entry point remains `vllm.models.hy_v4.common.dfly_inputs.build_dfly_reuse_indices`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `out` | Output | Layer, padded request/query, candidate indices | int64 | ND, contiguous last axis |
| `snapshots` | Input | Contiguous target Top-K snapshot slab | int64 | ND |
| `layer_snapshot_slots` | Input | Draft layer to snapshot-slab slot | int32 | ND |
| `active, source_rows, anchors` | Input | Request activity, source row and query anchor | bool, int64, int64 | ND |
| `target_topk, local_window, query_width, padded_batch` | Attribute | Upstream geometry | int | N/A |

## Constraints

Inputs are read-only; the active output prefix is overwritten. The caller allocates persistent storage before graph capture. Finalized target block tables are copied separately by the Ascend metadata builder.

## Origin and Differences

Copied from paired upstream vLLM `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`. Only the active-load i1 cast differs. On the tested Triton-Ascend release the unmodified upstream kernel fails compilation because its load mask becomes `tensor<1024xi8>`. This is a compatibility override, not a fused block-table optimization. Remove it once the compiler accepts the original kernel. No upstream source is patched.

## Test Cases

The A5 nightly case calls the upstream public wrapper after normal platform registration and compares all indices to an independent CPU reference: two layer slots, Top-K 1024, local window 128, causal width 6, 31 requests padded to 32 and inactive requests. Snapshot bytes must remain unchanged.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_build_reuse_indices.py
```

Operator tests do not establish full-model accuracy or performance.
