# Global expert pooling for resident speculative verification

## Functionality and algorithm

`CenterExpertPool` applies expert pooling to compatible resident MoE routers
during speculative target verification. Each router supplies its logical expert
count, Top-K and scoring function. Expert weights stay on the device.

Protected positions vote for their native Top-K and suffix positions vote for
their Top-E eligible experts. The pool combines TP votes within each DP
replica before reselecting the suffix Top-K. Protected and unrestricted
positions keep their native IDs and weights. A suffix with too few eligible
experts also keeps its native route. Triton supports single-group sigmoid and
sqrtsoftplus scoring. Grouped sigmoid routers use a reference path.

The public `route_experts` wrapper accepts an optional keyword-only
`reduce_votes` callable. It receives local votes after their clear/build and
returns same-device, same-shape INT32 global votes before final selection.
Without it, the existing single-device behavior is unchanged. Scratch buffers
are mutated; logits, role and bias tensors are read-only. Calls share one
worker's sequential execution stream; concurrent independent streams must use
separate pool instances.

The `top_k`, `scoring_func`, and `renormalize` keyword defaults serve the
existing expert-offload caller. Resident callers pass these settings and
the native IDs and weights from the router. Outputs match the native dtypes.
The reduction is omitted when the replica has one TP rank.

## Configuration and batch layout

```bash
--additional-config '{"expert_offload_config":{"weight_offload_enabled":false,"protected_positions":1,"suffix_experts":1}}'
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `weight_offload_enabled` | bool | `false` | Keep weight offload disabled for resident expert pooling. |
| `protected_positions` | int or null | `null` | Protected prefix length including the anchor. |
| `suffix_experts` | int or null | `null` | Candidates each restricted row contributes. Supported layers require this value to be at most their Top-K. |

Set both routing fields to opt in on a MoE target with speculative decoding.
Omitting both keeps native routing. A suffix contribution of zero is valid.

Role assignment follows actual target verification boundaries and admitted
drafts. Prefill, padding and ordinary decode do not contribute. For routers
with DeepSeek vision bias, image sentinel rows keep native routing and do
not vote for the text pool. The pool aligns
roles to the selected backend's row layout, including MC2 padding and uneven
unsharded AllToAll slices. Communication or placement that cannot preserve
the row and logical expert mappings uses native routing.

ModelState refreshes a stable role buffer before forward or graph replay.
The graph manager records pooling even with neutral capture roles so that real
verification rows can use the same graph. Dummy forwards clear old roles.

Scratch memory is bounded by capacity. For each logical expert width `N`, the
worker reserves an FP32 `ceil(max_num_tokens / TP) × N` score buffer, an INT32
vote vector and an FP32 zero-bias vector of length `N`. The worker shares a
single globally padded INT32 role buffer across its layers.

## JIT specialization and validation

The existing two Triton kernels are reused. Expert count, strides, E, Top-K and
routing scale participate in specialization; tensor contents, role values and
peer vote values do not. The reduction adds an HCCL operation between kernels.
This change adds no warmup registry or private compiler cache. Cold startup,
Graph capture and serving-time compilation counts for the integrated TP8 path
remain to be measured on hardware.

CPU metadata, configuration and wrapper ordering coverage:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/worker/v2/test_center_expert_pool.py
```

Single-NPU kernel and Graph checks against an independent global-pool reference:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_center_expert_pool.py
```

The latter supplies reference peer votes; it does not validate real HCCL.
Before merge, run eight-rank eager and Graph verification, role refresh across
mixed/short requests, the native and draft fallbacks, and paired model accuracy
and performance on the final revision. Historical experimental P1E1 evaluations
used a different frozen implementation, including a specialized C32 Ascend C
path. Their accuracy or speedup is not validation of this integrated revision.
