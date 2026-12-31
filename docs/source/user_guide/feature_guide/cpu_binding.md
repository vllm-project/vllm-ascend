# CPU Binding

**Starting from vLLM Ascend v0.18.0rc1, CPU binding is enabled by default on
ARM-based Ascend servers.** On x86_64 Linux hosts, `enable_cpu_binding` also
isolates the worker hot-loop thread from CANN runtime housekeeping threads
within the worker's existing CPU affinity mask when at least 4 physical cores
are available.

**You usually do not need to configure it manually.** Set `enable_cpu_binding`
only when you want to disable it or make the default explicit.

## Benefits of CPU Binding

CPU Binding improves **host-side scheduling** for multi-socket ARM servers with
Ascend NPUs. It is designed to solve three common host-side inference performance issues:

- **Lower cross-NUMA traffic.** Worker processes stay closer to the CPU and
  memory resources selected for their active NPU, reducing remote NUMA access.
- **Lower context-switch overhead from thread preemption.** Key runtime threads
  run on stable CPU ranges, reducing scheduler movement and CPU contention on
  busy hosts.
- **Better latency stability and multi-worker isolation.** Independent workers
  avoid sharing the same CPU/NUMA resources, which helps reduce tail-latency
  jitter and makes throughput more predictable during multi-NPU serving.

This feature is a host-side performance optimization. **It does not change model
execution logic or numerical outputs.** When memory migration support is
unavailable, CPU binding still works, but memory locality may be worse and
latency or throughput may degrade.

## Usage

### Online Serving

Default behavior:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct
```

Disable CPU binding:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --additional-config '{"enable_cpu_binding": false}'
```

### Offline Inference

Default behavior:

```python
from vllm import LLM

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct")
```

Disable CPU binding:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct",
    additional_config={"enable_cpu_binding": False},
)
```

## Requirements

Official vllm-ascend images have already included `util-linux` and `procps` /
`procps-ng` in v0.18.0rc1 and earlier releases. **Starting from v0.18.0rc1, the
official images also include `numactl`.**

If you are not using the official image, install the host tools manually:

```bash
# Ubuntu/Debian
sudo apt-get install -y util-linux numactl procps

# RHEL/CentOS/Alma/Rocky
sudo yum install -y util-linux numactl procps-ng

# openEuler
sudo dnf install -y util-linux numactl procps-ng
```

**Without `numactl` / `migratepages`, vLLM Ascend skips only memory migration.**
The worker process and runtime threads are still pinned, but pages already
placed on remote NUMA nodes are not migrated, which **can reduce locality and
degrade latency or throughput.**

For optimal locality, use a cpuset that is evenly distributed across NUMA
nodes. Unbalanced cpusets may reduce the locality benefit of CPU binding.

On x86_64 Linux hosts, thread isolation operates strictly within the process's
existing CPU affinity mask (`os.sched_getaffinity(0)`), preserving cgroup
cpusets, `taskset` slices, and host NUMA bindings. When at least 4 distinct
physical cores are available in that mask (discovered via Linux sysfs
`thread_siblings_list`), the main worker thread is pinned to one primary
logical CPU per physical core (excluding SMT siblings) on the first `N - 2`
physical cores, while CANN/ACL housekeeping threads (such as `RT_RECYCLE*`,
`acl*`, `release_thread`, `Plog*`, `drv_*`, `Atrace*`, `MONITOR*`, `REPORT*`,
`adx_*`, `RT_SNAPSHOT`, and `TraceClient`) are pinned to the last 2 physical
cores and their SMT siblings. A bounded startup re-sweep isolates lazily
spawned CANN threads and then exits cleanly. When fewer than 4 physical cores
are available, affinity is left untouched.

On 950PR&950DT Products, CPU binding uses NPU-to-CPU affinity from `npu-smi info -t topo`
to select the worker's affinity NUMA node. Each worker main process is pinned to
one CPU cluster from that NUMA node. The cluster size is derived from `lscpu`
`Thread(s) per core`: 8 CPUs when it is 1, and 16 CPUs when it is 2. 950PR&950DT Products
also pins host `uvb_poll_window_thread` threads to NUMA0 CPUs except CPU0,
constrained by the current cpuset. In Docker deployments, add `--pid=host` when
creating the container so vLLM Ascend can discover and bind these host threads.
950PR&950DT Products still can migrate memory pages when `migratepages` is available, but
it does not separately pin ACL/release threads and does not apply IRQ binding.

For IRQ binding, the process also needs permission to read `/proc/interrupts`
and write `/proc/irq/*/smp_affinity`. If `irqbalance` is running and the process
can use `systemctl`, vLLM Ascend stops it before applying IRQ affinity. In
containers where `systemctl` is unavailable, stop `irqbalance` on the host when
IRQ affinity matters.

950PR&950DT Products does not apply IRQ binding. When running on 950PR&950DT Products, the log contains
`[irq] IRQ binding skipped on Ascend 950.` and no `/proc/irq/*/smp_affinity` files are
written by this feature.

950PR&950DT Products allocation logs use `worker=[...]` instead of `acl=[...]` or
`release=[...]`, because ACL/release threads are not separately pinned on this
device type. When UVB polling threads are found and bound, the log also reports
their thread IDs and CPU pool:

```output
Ascend 950 NPU0: worker=[...]
[cpu_bind_ascend_950] uvb_poll_window_thread tids=[...] cpus=[...]
```

On the host, stop `irqbalance` before starting vLLM when you need stable IRQ
affinity:

```bash
sudo systemctl stop irqbalance
```

After the vLLM service exits, restart it if the host should return to the
default IRQ balancing policy:

```bash
sudo systemctl start irqbalance
```

## Troubleshooting

| Message | Meaning | Action |
| --- | --- | --- |
| `CPU binding skipped: unsupported CPU architecture (...)` | CPU binding supports ARM and x86_64 Linux hosts only. | No action needed on unsupported CPU architectures. |
| `[x86_thread_isolation] Skipped... fewer than 4 physical cores...` | The x86_64 worker's CPU affinity mask contains fewer than 4 distinct physical cores. | No action needed; affinity is left untouched. Expand the worker cpuset to at least 4 physical cores to enable thread isolation. |
| `Can not get running npu info.` | No running NPU was found, or `ASCEND_RT_VISIBLE_DEVICES` filtered all NPUs. | Check visible NPU IDs and `npu-smi info`. |
| `Insufficient CPUs for binding...` | Fewer CPUs are available than the role split requires. Devices with IRQ binding need at least 5 CPUs per logical NPU. 950PR&950DT Products needs one full cluster per worker. | Expand the cpuset or reduce visible NPUs. |
| `NPU topo affinity not found...` | Topology affinity is unavailable. | On 950PR&950DT Products, worker CPU binding is skipped. On other topo-affinity devices, vLLM Ascend falls back to `global_slice`. Check `npu-smi info -t topo` when topology affinity is expected. |
| `uvb_poll_window_thread not found... --pid=host` | 950PR&950DT Products could not see host UVB polling threads. | Recreate the Docker container with `--pid=host`, then restart vLLM. |
| `failed to bind uvb_poll_window_thread... --pid=host` | 950PR&950DT Products found a UVB polling thread but failed to bind it. | Check permissions and recreate the Docker container with `--pid=host` if running in Docker. |
| `The 'migratepages' command is not available...` | Memory migration is skipped, while CPU thread binding still proceeds. | Install `numactl` if NUMA locality or performance is affected. |
| `[irq] IRQ binding skipped on Ascend 950.` | 950PR&950DT Products does not use the IRQ binding step. | No action needed. Worker main binding and memory migration still proceed. |
| `Bind cpus failed in rank...` | A binding step failed and CPU binding was skipped for that rank. | Check `taskset`, `lscpu`, `npu-smi`, cpuset size, and `/proc/irq` permissions. |
