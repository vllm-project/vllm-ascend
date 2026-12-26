# DeepSeek V4.1 Compressor

## Interface and integration

DeepSeek V4.1 projects hidden states with `c2_project` before pooling pairs.
`compressor_from_projected` reads leading residuals before writing the ring
because the same slot can hold a residual and a new tail row. With gathered
predecessors, the caller uses `write_pcp_ring_rows` after all local reads.
Callers must serialize operations that mutate the same state pages.

`compressor_from_projected` accepts FP32 projected values/scores and packed
request metadata, with optional gathered predecessor rows. It returns
token-aligned BF16 rows; invalid page zero and unused token rows remain zero.

## Runtime extents and specialization

Request count, group/write slots per request, total slots and allocated cache
page count are runtime scalars in pooling and state update. These scheduling
extents vary with batching and cache allocation without changing tensor layout.
`do_not_specialize` prevents scalar-value/alignment specialization from creating
additional variants for those extents. Runtime masks still bound all accesses.
Cache page arithmetic remains INT64 before multiplication for large allocations.

Head width, ring size, projection strides and gathered predecessor handling
remain compile-time parameters. Changing these parameters, tensor dtypes
or target devices can still compile variants.

## Validation

The nightly suite checks projected widths 128/512, ring and
gathered predecessors, odd starts, changing graph inputs, empty ranks, invalid
pages and large page indices. Run on an Ascend device:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compressor_triton.py
```

Reference comparisons check both output and mutated state. Recompilation
measurements must hold constexpr parameters/dtypes constant, vary only runtime
extents and separate cold compilation from warmed latency. Record the Triton
version and JIT artifacts with those measurements; private compiler hooks are
not part of the operator's runtime contract. Whole-model GPQA accuracy and
serving latency require separate model runs and are not implied by operator
reference checks.
