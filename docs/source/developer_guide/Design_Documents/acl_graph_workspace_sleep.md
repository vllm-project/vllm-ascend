# ACL Graph Lifecycle in Sleep Mode

## Problem

Sleep Mode returns NPU memory to a colocated training job without exiting the
inference process. With ACL Graph enabled, graph managers own captured graphs
and their device memory. The target decoder is not the only owner: speculative
decoding keeps prefill/decode/query managers on the speculator, multimodal
models keep an encoder manager, and breakable piecewise graphs are held in a
class-level registry.

The earlier sleep cleanup only dropped the target `CudaGraphManager` (plus
`ACLGraphWrapper` entries), and wake always called `capture_model()`. That left
three gaps:

- encoder managers and encoder-only captures (`use_aclgraph=False`,
  `cudagraph_mm_encoder=True`) are not released;
- repeated `sleep()` / `wakeup()` calls have no state guard, so a wake without
  a preceding sleep can trip `assert desc not in self.graphs`;
- a failed recapture leaves partially captured graphs behind and cannot retry.

HCCL was also restored twice during a staged level-2 wakeup (`weights`, then
`kv_cache`), and either wake order is allowed by the executor.

## Ownership and release boundary

| Resource | Owner | Rebuildable | Action on sleep |
|---|---|---|---|
| `manager.graphs` / captured graph memory | target / speculator / encoder manager | yes | `release_graphs()` or `clear()` |
| `ACLGraphWrapper.concrete_aclgraph_entries` | piecewise wrapper registry | yes | clear entries, reset `first_run_finished` |
| breakable piecewise registry | `CudaGraphManager.release_graphs()` | yes | cleared by upstream `release_graphs()` |
| `_capture_descs` / capture-size metadata | `CudaGraphManager` | **no** | keep |
| update stream / input-output buffers | model runner / manager | **no** | keep |
| HCCL groups / lifecycle anchor | `HcclSleepWakeupManager` | yes | restored once per sleep cycle |

The `SleepWakeupManager` only invokes ACL graph cleanup when `use_aclgraph` is
enabled **or** `model_runner.needs_cudagraph_capture()` is true, so an
encoder-only capture plan is covered even when `use_aclgraph=False`.
`AclGraphSleepWakeupManager.reset_graph_manager()` accepts only known manager
contracts (`release_graphs()` or `clear()`), deduplicates managers by `id()`,
and logs managers that do not match instead of clearing an arbitrary `graphs`
attribute. The extra global breakable clear was removed because a manager's
`release_graphs()` already clears that registry.

## Multiple capture sizes

`CudaGraphManager` keeps `_capture_descs` (the capture blueprint) and
`needs_capture()` derives the work from it. `release_graphs()` clears only the
captured graph objects and `_graphs_captured`, not `_capture_descs`. Wake runs
`capture_model()` with the same descriptors, so every original capture size is
recaptured. CPU mock checks confirm that capture sizes 1, 2, 4 and 8 survive
the release and are rebuilt by `capture_model()`.

## Sleep / wake state

`AclGraphSleepWakeupManager` tracks `_needs_recapture` and the resident pools:

- `sleep()` marks the cycle active before fallible cleanup, sets
  `_needs_recapture=True`, clears wrapper entries and all graph managers, and
  records `_cleanup_done`. A partial cleanup can be retried by `sleep()` and
  still drives wake recovery.
- `wakeup(tags)` accepts either order. It records weights/kv_cache readiness
  and calls `capture_model()` only after **both** pools are resident. A
  `kv_cache`-only wake therefore does not recapture while weights are still
  unmapped; the later weights wake retries capture.
- If recapture fails, partial graphs are dropped again and the flag stays set,
  so a later wakeup can retry instead of hitting
  `assert desc not in self.graphs`.

`SleepWakeupManager` tracks `_asleep`, `_hccl_needs_restore` and the two pool
readiness flags:

- `_asleep` is set before any fallible cleanup, so a failure in `acl_graph.sleep`
  or `hccl.sleep` still leaves wake recovery reachable.
- `_hccl_needs_restore` is set before `hccl.sleep()` and cleared after
  `hccl.wakeup()`, so HCCL is restored once per sleep cycle and is torn down
  again if a weights-only wake is followed by another `sleep()`.
- The lifecycle anchor is released only when both pools are resident and graph
  recapture (if any) has completed.

`worker.py` keeps `_extra_cleanup_pending` until both weights and KV-cache
pools are restored; it records weights/kv readiness separately so a KV-first
wake does not clear the pending recovery state. A KV-only `discard` with
resident weights bypasses this cleanup path and continues to work.

## Graph mode coverage

| Mode | Owner | Released by |
|---|---|---|
| `FULL` | `ModelAclGraphManager` / `ACLGraphWrapper` | manager `release_graphs()` / wrapper entries |
| `FULL_DECODE_ONLY` | same | same |
| `PIECEWISE` (compiled) | `ACLGraphWrapper` | wrapper entries |
| `PIECEWISE` (breakable) | `CudaGraphManager` breakable runner | `release_graphs()` |
| MM encoder budget graphs | `EncoderAclGraphManager` | `clear()` |
| Encoder-only capture plan | `encoder_runner.cudagraph_manager` | `clear()`; outer guard via `needs_cudagraph_capture()` |
| Speculative decoding | speculator managers | `release_graphs()` |

## Validation status (2026-12-22)

> Current-main NPU validation is still pending because the available NPU test
> host is not online. The numbers below are historical A2 data from the earlier
> v0.30.0 lifecycle path; they are not presented as current-main measurements.
> This PR therefore uses `Refs #20155` and keeps the remaining NPU validation
> tracked in #20155.

| Check | main `42e548d8bd` | PR `7273fc8fe75b` |
|---|---|---|
| Target/spec cleanup | `release_graphs()` | `release_graphs()` |
| Encoder / encoder-only | not released | `clear()` + `needs_cudagraph_capture()` outer guard |
| Breakable registry | cleared inside `release_graphs()` | same; no duplicate global clear |
| Capture-size metadata | `_capture_descs` kept | kept; CPU mock sizes 1/2/4/8 survive |
| Weights-first staged wake | capture on kv wake; HCCL restored once | both pools required; capture on second wake |
| KV-first staged wake | captures before weights are mapped | waits for weights; then captures |
| Weights-only wake then `sleep()` | HCCL not torn down again | HCCL torn down again; graphs stay released |
| Partial sleep failure | wake early-exit risk | `_asleep` set early; recovery reachable |
| NPU A2 memory / latency | historical v0.30.0: 33.76 GiB freed; sleep 1.41–2.00 s, wake 2.18–2.84 s, first 0.116–0.123 s | **pending current-main NPU run** |
| Output consistency | historical v0.30.0: 3/3 loops same | **pending current-main NPU run** |

Unit tests added in this PR cover both wake orders, weights-only wake followed
by another sleep, encoder-only cleanup through `SleepWakeupManager`, partial
sleep failure, recapture rollback, and contract-based manager discovery.

## Relationship to other work

- #20481 proposes an in-place ACL graph lifecycle. It shares this file but
  assumes that clearing a workspace handle releases HBM while the graph is
  retained; that assumption does not hold for the NPU graph pool.
- #20427 proposes a CaMem pool that backs model memory up and restores it at the
  same virtual address on A5. This design keeps the "always re-capture"
  correctness boundary and does not implement that pool.
- HCCL suspend/resume policy is intentionally out of scope here and stays with
  the HCCL cleanup path.
