# build_dfly_reuse_indices

## Description

- **Function**: Reuse upstream DFly Top-K history filtering, local windows and causal draft indices.
- **Formula**: Keep recalled positions below anchor-window, append the local window, then the visible draft prefix; inactive requests are -1.
- **Algorithm flow**: The upstream public wrapper launches its original [request, query, layer] grid. The official Ascend override table substitutes an otherwise identical kernel with `tl.load(active_ptr + req_idx).to(tl.int1)`.
- **Supported modes**: The compatibility correction targets Triton-Ascend; hardware qualification below is A5 only.

## Parameters

The public entry point remains `vllm.models.hy_v4.common.dfly_inputs.build_dfly_reuse_indices`:

```python
build_dfly_reuse_indices(
    out, snapshots, layer_snapshot_slots, active, source_rows, anchors,
    target_topk, local_window, query_width, padded_batch,
)
```

All parameters are required. The Ascend [kernel](../hy_v4_flash/build_dfly_reuse_indices.py) is registered by [the override table](../../../triton_kernel_overrides.py); callers retain the upstream wrapper. The production caller is upstream `HY4FlashDFlyTargetReuseState`, used by the [Ascend speculator](../../../worker/v2/spec_decode/dfly/speculator.py).

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `out` | Output | [L,capacity_rows,W] destination; active prefix has padded_batch*query_width rows | int64 | ND, contiguous last axis |
| `snapshots` | Input | [snapshot_slots,source_rows,target_topk] target Top-K slab | int64 | ND |
| `layer_snapshot_slots` | Input | [L] mapping of draft layer to snapshot-slab slot | int32 | ND |
| `active, source_rows, anchors` | Input | [padded_batch] request activity, source row and token anchor | bool, int64, int64 | ND |
| `target_topk, local_window, query_width, padded_batch` | Attribute | Upstream geometry | int | N/A |

## Constraints

- `out` and `snapshots` require last-axis stride one; their layer/row strides are passed explicitly. All tensor inputs and output are on the selected NPU, with the dtypes in the table.
- Output capacity must be at least `padded_batch * query_width` rows per draft layer. `W` covers the recalled Top-K, local window and the query block; the qualified test uses W=1024+128+6. Source row IDs and layer slot IDs must address valid snapshot storage for active requests.
- The kernel preserves snapshot order, masks recalled history at/after `anchor-local_window`, appends the local window and the query's causal draft prefix, and writes -1 for inactive requests. Outputs beyond the active prefix are not written.
- Logical positions and history IDs must fit signed INT32 even when the output destination is INT64: the kernel converts each selected value to INT32 before its store.
- Inputs are read-only; `out` is mutated in place. Persistent output/input storage is allocated before graph capture. Finalized target block tables are copied separately; this operator does not mutate or transfer the KV cache.

### JIT specialization and warmup

`TARGET_TOPK`, `LOCAL_WINDOW`, `QUERY_WIDTH`, `OUT_WIDTH` and `BLOCK_SIZE=1024` are constexpr. Pointer dtypes/alignment and ordinary runtime stride specialization also contribute to variants. Padded request count changes the grid, not a constexpr argument. The replacement does not add a new public launch/compile route: the original upstream wrapper supplies identical grid/options during dummy execution, capture and runtime. The sole compiler correction is the i1 cast of the active load. N/A for new compile-count or latency measurements in this documentation change.

## Origin and Differences

Copied from paired upstream vLLM `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`. Only the active-load i1 cast differs. On the tested Triton-Ascend release the unmodified upstream kernel fails compilation because its load mask becomes `tensor<1024xi8>`. This is a compatibility override, not a fused block-table optimization. Remove it once the compiler accepts the original kernel. No upstream source is patched.

## Test Cases

The A5 nightly case calls the upstream public wrapper after normal platform registration and compares all indices to an independent CPU reference: two layer slots, Top-K 1024, local window 128, causal width 6, 31 requests padded to 32 and inactive requests. Snapshot bytes must remain unchanged.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_build_reuse_indices.py
```

Operator tests do not establish full-model accuracy or performance.
