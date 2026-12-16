# ACL Graph Lifecycle in Sleep Mode

## Problem

Sleep Mode returns NPU memory to a colocated training job without exiting the
inference process. With ACL Graph enabled, the graph managers own captured
graphs and their device memory. The target decoder is not the only owner:
speculative decoding keeps prefill/decode/query managers on the speculator,
multimodal models keep an encoder manager, and breakable piecewise graphs are
held in a class-level registry.

The earlier sleep cleanup only dropped the runner's target `CudaGraphManager`
(plus `ACLGraphWrapper` entries), and wake always called `capture_model()`.
That leaves three gaps:

- encoder and breakable graph owners are not released;
- repeated `sleep()` / `wakeup()` calls have no state guard, so a wake without
  a preceding sleep can trip `assert desc not in self.graphs`;
- a failed recapture leaves partially captured graphs behind and cannot retry.

HCCL was also restored twice during a staged level-2 wakeup (`weights`, then
`kv_cache`).

## Ownership and release boundary

| Resource | Owner | Rebuildable | Action on sleep |
|---|---|---|---|
| `manager.graphs` / captured graph memory | target / speculator / encoder manager | yes | `release_graphs()` or encoder `clear()` |
| `ACLGraphWrapper.concrete_aclgraph_entries` | piecewise wrapper registry | yes | clear entries, reset `first_run_finished` |
| breakable piecewise graph registry | `BreakableCUDAGraphWrapper` / manager | yes | `release_graphs()` / `clear_all_graphs()` |
| `_capture_descs` / capture-size metadata | `CudaGraphManager` | **no** | keep |
| update stream / input-output buffers | model runner / manager | **no** | keep |
| HCCL groups / lifecycle anchor | `HcclSleepWakeupManager` | yes | handled by the HCCL policy |

The ordering is:

1. clear piecewise wrapper entries (`reset_graph`);
2. release every target/speculator/encoder graph manager;
3. clear the breakable registry if it is still present.

All graph owners are dropped before wake-time recapture. No host-side
`GraphParams` workspace dictionary is used in the current main path; the
capture descriptors stay in the manager and drive the same capture sizes on
wake.

## Multiple capture sizes

`CudaGraphManager` keeps `_capture_descs` (the capture blueprint) and
`needs_capture()` derives the work from it. `release_graphs()` clears only the
captured graph objects and `_graphs_captured`, not `_capture_descs`. Wake runs
`capture_model()` with the same descriptors, so every original capture size is
recaptured.

## Sleep / wake state

`AclGraphSleepWakeupManager` tracks `_needs_recapture`:

- `sleep()` is a no-op when already released; otherwise it calls `reset_graph`
  and `reset_graph_manager`, then sets the flag;
- `wakeup()` is a no-op when the flag is unset, which prevents an accidental
  `capture_model()` when `wake_up()` is called without a preceding `sleep()`;
- staged level-2 wakeup (`tags=["weights"]`) does not recapture; `kv_cache` or
  `None` performs the recapture;
- if recapture fails, partial graphs are dropped again and the flag stays set,
  so a later wakeup can retry instead of hitting
  `assert desc not in self.graphs`.

`SleepWakeupManager` tracks `_asleep` and `_hccl_restored` at the HCCL + ACL
graph level so duplicate `sleep()` is ignored, a wake without sleep does not
touch HCCL, and HCCL is restored once per sleep cycle (including staged wake).
A `kv_cache`-only wake still restores HCCL.

## Graph mode coverage

| Mode | Owner | Released by |
|---|---|---|
| `FULL` | `ModelAclGraphManager` / `ACLGraphWrapper` | manager `release_graphs()` / wrapper entries |
| `FULL_DECODE_ONLY` | same | same |
| `PIECEWISE` (compiled) | `ACLGraphWrapper` | wrapper entries |
| `PIECEWISE` (breakable) | `BreakableCUDAGraphWrapper` / manager | `release_graphs()` + registry clear |
| MM encoder budget graphs | `EncoderAclGraphManager` | `clear()` |
| Speculative decoding | speculator managers | `release_graphs()` |

## Tests

Unit tests cover:

- target/speculator/encoder/breakable manager release;
- wrapper entry clearing;
- duplicate `sleep()` and `wakeup()` without sleep;
- recapture failure rollback and retry;
- staged and `kv_cache`-only HCCL restore.

NPU validation covers identical outputs before/after sleep, first and subsequent
replay after wake, no address errors, no memory growth over repeated loops, and
sleep-time memory / wake latency / first-request latency measurements.

## Relationship to other work

- #20481 proposes an in-place ACL graph lifecycle. It shares this file but
  assumes that clearing a workspace handle releases HBM while the graph is
  retained; that assumption does not hold for the NPU graph pool.
- #20427 proposes a CaMem pool that backs model memory up and restores it at the
  same virtual address on A5. This design keeps the "always re-capture"
  correctness boundary and does not implement that pool.
- HCCL suspend/resume policy is intentionally out of scope here and stays with
  the HCCL cleanup path.
