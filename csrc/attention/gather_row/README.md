# gather_row decode HostTask

This directory contains the decode in-graph HostTask implementation for HiSparse.
It is enabled by `hisparse_cpu_gather.decode` and is off by default.

## What it does

During a FULL decode ACL graph capture, each staged follower `_swap_rows` records:

1. D2H copies that mirror the step's in-place decode plan (`source`, `destination`,
   `counts`) into a pinned per-payload buffer;
2. one ACL HOST task (`aclrtLaunchHostFunc`) on the copy stream;
3. a device value wait on a per-payload flag after the host task.

On every replay the C++ callback:

- reads the mirrored plan;
- walks and packs each HMA address-contiguous segment on the CPU;
- submits async H2D copies to the hot cache on a dedicated DMA stream;
- signals the per-payload device flag.

The captured value wait releases the layer-ready event before attention reads the
hot cache. No Python runs during replay and no AI Core kernel performs the gather.

The plan uses compact counts (`hisparse_gather_compact`): for each row, columns
below `clamp(counts[row], 0, top_k)` copy `host_cache[source]` to
`hot_cache[destination]`. Host and hot layouts may use a padded HMA hot stride; a
segment never crosses a padded block gap. The row-walk semantics mirror
`vllm_ascend/ops/triton/hisparse.py::gather_rows_kernel`.

## Files

- `decode_host_task.cpp` / `decode_host_task.h`: ACL HostTask library and C ABI
  (`libgather_row_decode_host_task.so`, ABI 1).
- `gather_row_decode_work.h`: CPU-only plan walk, HMA segment builder and row
  packer used by the callback and CPU tests.
- `gather_row_impl.h`: shared layout/address helpers.
- `decode_work_api.cpp`: test-only C wrapper compiled by the CPU unit tests; it is
  not installed with the wheel.
- `vllm_ascend/hisparse/decode_host_task.py`: ctypes bridge, statistics reader and
  reporter.
- `vllm_ascend/hisparse/cache_ops.py`: `hisparse_gather_compact` dispatch and
  Triton fallback.
- `vllm_ascend/hisparse/backend.py`: scope gate, prefetch guard and HostTask
  preparation.

## Requirements and fallbacks

- FULL decode ACL graph capture only. Eager decode, FULL warmup, PIECEWISE capture,
  compiling and pre-check failures keep the Triton `gather_rows_kernel`.
- The host cache must be CPU-readable. A shared MemFabric host-pool follower is a
  metadata-only view and therefore keeps Triton (`host_not_cpu_readable`).
- `decode_scope="all"` stages every decode swap; `"followers"` keeps index-group
  leaders on Triton; `"multi_follower"` also keeps single-follower groups on
  Triton. Followers must be recorded by the leader's
  `_resolve_and_stage_group` prefetch loop; otherwise the capture falls back with
  `decode_prefetch_off`.
- Geometry, library, payload-budget and device-mismatch checks fall back to
  Triton for that layer or ops instance. Capture-query/launch failures abort the
  capture. Replay errors exit the worker with `_Exit(1)`; a captured watchdog
  detects a lost device signal (default 5 s).
- Destroy decode graphs before releasing or rebinding the host pool, plan or hot
  tensors. `quiesce()` drains per-device DMA streams; `unpin_tensor` refuses to
  close a mapping while callbacks are in flight or the drain fails.

## Build

The CMake target `gather_row_decode_host_task` is built when the installed CANN
headers provide the ACL host-task and capture APIs. It links `ascendcl` and
`Threads::Threads` only. If those APIs are unavailable the library is skipped and
Python keeps the Triton kernel.

## Tests and benchmark

```shell
# CPU-only work-builder and dispatch tests (need a C++ compiler)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/hisparse/test_gather_row_decode_work.py \
  tests/ut/hisparse/test_decode_host_task_wiring.py \
  tests/ut/hisparse/test_decode_host_task_python.py

# npu op-level gate (requires libgather_row_decode_host_task.so)
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_gather_row_decode_host_task.py

# callback microbenchmark (requires an NPU and the built library)
python benchmarks/benchmark_decode_host_task.py --device 4 --label opt
```

## Limits

Only the FULL decode graph is covered. The feature is opt-in and remains a
performance experiment: measure the target model, context, batch and scope before
enabling it. Prefill keeps the existing Triton gather path; this directory only
implements the decode HostTask.
