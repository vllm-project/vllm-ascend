# Native CPU MoE dispatch

With CPU MoE enabled, the shared NZ backend uses the native input poll,
submission and completion threads during hybrid eager execution and captured graph replay.

The input stream copies hidden states, routes and the resident mapping before
publishing a monotonically increasing sequence to coherent pinned host memory.
A C++ thread acquire-loads that sequence, runs the same host admission policy,
masks the CPU routes and invokes a pre-registered CPUInfer task through a
versioned C interface. Task arguments, tensors, events, planners and backends
are retained by the Python registration owner until graphs retire and native
threads join. No Python callable or GIL acquisition occurs in this path.

A separate C++ thread drains CPUInfer and publishes the result-ready value.
Torch NPU 2.10 ExternalEvent uses a device allocation and value wait/write;
its `npu_event` must **not** be passed to `aclrtRecordEvent`. Native completion
uses `aclrtValueWrite(address, 1, 0, stream)`, matching Torch NPU's SyncLaunchStream
implementation. The recorded graph consumes and clears that value.

CPU results and expert weights use independent readiness values and streams.
When admission produces no loads, the mapping is unchanged, so C++ publishes
weight readiness directly without a redundant mapping copy. Non-empty expert
loads are consumed by a separate C++ DMA thread; it never returns through
pybind or reacquires GIL between jobs. It never gates native CPU submission
or CPU completion. Eager uses one reusable channel per layer. On the compute
stream it stages only the active rows, copies their count to pinned memory,
and publishes the sequence last. The planner and CPUInfer task read the same
count. Fixed graph sites retain their captured row count and input stream.
The eager value waits use the same native bridge as prefetch
(`python setup_npu_wait.py build_ext --inplace` in this directory).

## Native prefetch and demand-first DMA

Prefetch notifications use the same C++ monitor as CPU compute, with distinct
registered channels and sequence buffers. Graph replay does not call an ACL
Python host callback to start either path. Predicted next-layer routes read
that layer's existing C++ LRC history; only actual demand routes update LRC.
CPU computation, CPU completion and DMA submission remain separate workers.

After publishing current-layer input, the NPU may predict and stage next-layer
prefetch while demand DMA is in flight. The C++ monitor admits this generation's
demand before its dependent prefetch and queues both on the same FIFO DMA
worker/stream. Prefetch preparation need not wait for demand DMA completion;
its actual copies cannot overtake the current demand. Zero-load demand still
advances the dependency and publishes ready through its separate stream. A load
builds and submits one expert's weights/scales before preparing the next expert,
rather than constructing every expert before the first copy can start. Publish
mapping and readiness only after every required weight and scale operation.
The next layer waits for its prefetched weights and mapping before using them.
The prefetch cap is `expert_prefetch_num`; use `1` for the measured configuration.

Prefetch readiness owns a 32-byte device flag. Reset, signal and wait consistently
use ACL value operations; the bridge drains Torch's host launch queue before
issuing raw ACL operations. Every real graph capture gets distinct site owners,
including captures that occur outside the Python capture-context flag. This
avoids mixing native zero-copy notifications with Torch external-event record
bookkeeping across eager prewarm and multiple captured shapes.

## Route-weighted load balancing

Before graph capture, CPU MoE benchmarks one expert with one token, the same
expert with two tokens, and the physical H2D fields for one expert. Benchmarks
use scratch input and destination buffers and run once per expert geometry
per worker. H2D is measured with Torch copy-stream events. The median
measurements feed the demand planner and are logged at startup.

```text
CPU(k) = remaining distinct experts * measured_first_route
       + remaining extra routes * max(0, measured_two_routes - measured_first_route)
NPU(k) = k * measured_one_expert_h2d + balance_npu_fixed_us
choose k to minimize max(CPU(k), NPU(k))
```

Missing experts are ranked by route multiplicity, and the planner evaluates
each candidate transfer count. The fixed NPU estimate applies once per layer,
including the no-transfer baseline. The default is zero for backward compatibility; the
measured setup explicitly uses 200 us. LRC chooses eligible eviction victims,
while route frequency chooses which missing experts are worth moving to NPU.
The Python test reference and native planner share the same integer-scaled cost comparison and
prefer fewer transfers when costs tie.

## Build and configuration

The matching kt-kernel must export `native_dispatch_api()` and
`native_cpu_handle()`. `kt_dispatch_api.h` defines the versioned C interface;
the functions must be compiled into kt-kernel itself so no private class
layout or hidden C++ symbol is guessed across extensions. Keep the existing
mathematical kernel objects unchanged when adding this interface.

Install this extension from source:

```sh
python -m pip install -e ./csrc/lrc_policy --no-build-isolation --no-deps
# Required for eager CPU MoE and for native prefetch:
(cd csrc/lrc_policy && python setup_npu_wait.py build_ext --inplace)
```

The value-wait bridge links Torch NPU and CANN; the CPU-only LRC build
remains independent of those libraries. Build it in the same Python/Torch NPU
environment as the service. Third-party kt-kernel sources and binaries are not
vendor-copied here: its versioned API exports above remain a prerequisite.

This implementation requires Linux, coherent pinned host input memory, the
value-based Torch NPU external-event API and the matching kt-kernel build.
The shared NZ graph path on AArch64 uses an aligned ACL-registered host
result buffer for direct AIV reads. It was validated on Ascend 950DT with
CANN 9.2.1.
With a cache policy enabled, use C++ LRC. Admission state is shared between
eager execution and all captured shapes, and protected by a state mutex.

Choose CPUs from the actual NPU/NUMA topology. `KT_MOE_POLL_CPU` controls the
native input/planning thread; `KT_MOE_COMPLETION_CPU` controls the native
completion thread. `cpu_moe.native_dispatch_dma_cpu` controls weight DMA;
startup affinity selects its DMA core by default. All must be outside the computation
workers' physical cores, including SMT siblings. The verified 153 setup uses
compute 32–61, poll 62, completion 63 and DMA 31 (SMT sibling 95, outside
compute/communication physical cores). The DMA thread explicitly binds its
configured core even if it lies outside the inherited NUMA-1 process affinity;
the OS still enforces cgroup/cpuset constraints.

## Validation

`test_native_submission.py` compares repeated native plans against the
reference with and without seeded LRC,
and checks in-place route conservation for 32/64-bit IDs and mappings.

`native_dispatch_fixture.cpp` and `native_dispatch_npu_check.py` provide a small
real NPU graph check. The test deliberately holds Python's GIL while waiting
for a native task, checks five exactly-once generations, and verifies that
both independent external values release the captured graph. Run this only
with the intended NPU explicitly selected; then validate actual model outputs
and benchmark with profiling disabled.

## Native DMA ownership and profiling

Python loads/pins weights, prepares their final physical layout, creates the
streams and events, registers pointer/byte tables, and retains all owners.
The native worker copies each expert's fields, then log2phy, then publishes
ready on the same DMA stream using `aclrtMemcpyAsync`/`aclrtValueWrite`. It
neither converts tensors nor calls Python. The C++ submit return means queued,
not device completion; both hybrid modes wait for readiness. Prefill outside
the hybrid backend keeps its existing path. Unsupported prepared layouts fail registration
explicitly rather than silently changing the graph execution path.

Registered plans reject loader writes, buffer replacement and reformatting.
Shutdown first retires graph consumers, stops/joins the monitor, drains the
completion and DMA queues, and synchronizes the DMA stream before releasing
buffer owners. The manager closes native DMA before clearing prepared views.

Profile-only timestamps go into a bounded C++ array (4096 jobs, with an explicit
dropped count). There is no Python logger or shared trace mutex in the DMA hot
path. Stop-profile converts records and writes `cpu_native_dma_submit_PID.jsonl`
with monotonic/wall-clock anchors. These are native submission records, not the
old Python `cpu_dma_submit` schema; consumers must use the new event name and
must not interpret submit timestamps as device start/end times.

`native_dma_cpu_check.py` uses an isolated fake ACL DSO to check ordering,
GIL independence, invalid registrations, resident-only notification and close
queue draining. `native_dma_npu_check.py` verifies actual DMA, strided scale,
log2phy and external-ready joins across eight graph replays for demand,
prefetch, resident-only, all-CPU and multi-expert pipeline cases. Its CPU expert task is a test fixture,
not a numerical MoE kernel or an end-to-end throughput measurement.
