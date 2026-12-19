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
sqrtsoftplus scoring. Grouped sigmoid routers use a reference path. Without
Triton, sigmoid uses that same path and sqrtsoftplus keeps native routing.

The public `route_experts` wrapper accepts an optional keyword-only
`reduce_votes` callable. It receives local votes after their clear/build and
must return a contiguous INT32 vector of the same shape on the same device.
The wrapper checks this contract before final selection.
Without it, the existing single-device behavior is unchanged. Scratch buffers
are mutated; logits, role and bias tensors are read-only. Calls share one
worker's sequential execution stream; concurrent independent streams must use
separate pool instances.

The `top_k`, `scoring_func`, and `renormalize` keyword defaults serve the
existing expert-offload caller. Resident callers pass these settings and
the native IDs and weights from the router. Outputs match the native dtypes.
Only TP ranks with distinct token shards need a vote reduction. With EP off,
DP=1 and no sequence or context parallelism, each TP rank has the full batch.

## Configuration and batch layout

Use Model Runner V2 with speculative decoding on a MoE target. Set both
fields in `expert_pool_config` to enable pooling. Omit this key or set it to
`null` to keep native routing. Pooling can change model outputs and accuracy.
For offloaded weights, use [the offload configuration](deepseek_expert_pool.md)
instead. The two modes are mutually exclusive.

```bash
--additional-config '{"expert_pool_config":{"protected_positions":1,"suffix_experts":1}}'
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `protected_positions` | int | Required | Protected prefix length including the anchor, at least one. |
| `suffix_experts` | int | Required | Candidates each restricted row contributes. Zero is valid. Layers with a smaller Top-K use native routing. |

Role assignment follows actual target verification boundaries and admitted
drafts. Prefill, padding and ordinary decode do not contribute. Routers can
specify a half-open token ID range that must keep native routing and never
vote, such as DeepSeek image sentinels. The pool aligns
roles to the selected backend's row layout, including MC2 padding and uneven
unsharded AllToAll slices. Communication or placement that cannot preserve
the row and logical expert mappings uses native routing. DeepGEMM MegaMoE
keeps native routing with or without Mega Gate.

ModelState refreshes a stable role buffer before forward or graph replay.
The graph manager records pooling even with neutral capture roles so that real
verification rows can use the same graph. Dummy forwards clear old roles.

For each Triton expert width `N`, the worker reserves an FP32
`ceil(max_num_tokens / token_shards) × N` score buffer, an INT32
vote vector and an FP32 zero-bias vector of length `N`. The worker shares a
single globally padded INT32 role buffer across its layers. The shard count
is the TP size with EP enabled and one with EP disabled.

## JIT specialization and validation

The existing two Triton kernels are reused. Expert count, strides, E, Top-K and
routing scale participate in specialization; tensor contents, role values and
peer vote values do not. The reduction adds an HCCL operation between kernels.
This change adds no warmup registry or private compiler cache. Cold startup,
Graph capture and serving-time compilation counts for the integrated TP8 path
remain to be measured on hardware.

Run the CPU checks for configuration, verification roles and vote reduction.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/config/test_ascend_config.py \
  tests/ut/worker/v2/test_center_expert_pool.py \
  tests/ut/ops/test_deepseek_expert_pool.py
```

Single-NPU kernel and Graph checks against an independent global-pool reference:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_center_expert_pool.py
```

Multi-NPU eager and Graph checks with HCCL and replicated TP inputs:

```bash
torchrun --nproc-per-node=2 -m pytest --noconftest -q \
  tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_center_expert_pool_tp.py
```

Before merge, run eight-rank eager and Graph verification, role refresh across
mixed/short requests, the native and draft fallbacks, and paired model accuracy
and performance on the final revision. Historical experimental P1E1 evaluations
used a different frozen implementation, including a specialized C32 Ascend C
path. Their accuracy or speedup is not validation of this integrated revision.
