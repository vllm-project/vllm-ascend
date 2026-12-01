# Global expert pooling for resident DSpark verification

## Functionality and algorithm

`CenterExpertPool` extends the existing DeepSeek expert-pool operator to TP8
resident-expert inference. It targets compatible non-hash DeepSeek-V4.1
sqrt-softplus, Top-6 routers with ModelRunner V2, EP and MC2
dispatch-FFN-combine. Expert weights stay on the device. Single-device expert
offload continues to use its existing configuration and routing path.

Each request's protected positions include the anchor and contribute their
native Top-6. Every later verification position contributes its Top-E. The
384-entry INT32 vote vector is summed across all eight TP ranks **between**
score construction and final selection. Suffix positions choose six experts
from this global pool; protected positions rank all experts. Selection uses
biased scores; weights normalize the unbiased sqrt-softplus scores. Equal
scores prefer lower expert IDs. The number of token/expert pairs is unchanged.

The public `route_experts` wrapper accepts an optional keyword-only
`reduce_votes` callable. It receives local votes after their clear/build and
returns same-device, same-shape INT32 global votes before final selection.
Without it, the existing single-device behavior is unchanged. Scratch buffers
are mutated; logits, role and bias tensors are read-only. Calls share one
worker's sequential execution stream; concurrent independent streams must use
separate pool instances.

## Configuration

```bash
--additional-config '{"enable_fused_mc2":1,"expert_pool_config":{"enabled":true,"protected_positions":1,"suffix_experts":1}}'
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Opt in to lossy global expert pooling. |
| `protected_positions` | int | `1` | P, including the anchor; from 1 through the verification width. |
| `suffix_experts` | int | `1` | E, from 0 through 6; applied uniformly to all eligible target layers. |

P1E1 has no per-layer E0 exceptions. Unknown fields, including
`zero_suffix_layers`, are rejected. This configuration changes model outputs;
measure task accuracy for the intended workload.

Admission requires TP8/EP, DP1/PP1, no PCP/DCP, fixed-width DSpark, eager or
`FULL_DECODE_ONLY`, and the dispatch-FFN-combine path. Adaptive verification,
MegaMoE, expert offload, EPLB, DBO, mixed expert placement and LoRA are rejected.
Hash, vision, grouped and custom routers retain native routing. Draft-model
execution also retains native routing.

## Request and Graph handling

Roles come from actual request boundaries and scheduled draft counts. Prefill,
ordinary decode and padding do not contribute to this pool. Mixed requests
preserve native weights and IDs for unrestricted rows. Every submission stages
fresh host metadata into a graph-stable device allocation; even a native-only
step clears old roles.

Uniform capture batches record the native row merge as well: later cached
prefill or short verification may replay the same graph with unrestricted real
rows. Final routing remains inside the common router capture/post-processing
entry. The pool does not add a second router instrumentation callback.

Scratch memory is bounded by capacity: one FP32
`ceil(max_num_tokens / TP) × 384` score buffer, one 384-entry INT32 vote buffer,
one 384-entry FP32 zero bias, and a globally padded INT32 role buffer. It does
not retain one score allocation per observed eager batch size.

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
