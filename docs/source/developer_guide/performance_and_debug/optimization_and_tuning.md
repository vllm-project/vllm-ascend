# Optimization and Tuning

This guide aims to help users improve vLLM Ascend performance at the system level. It includes OS configuration, library optimization, deployment guide, and so on. Any feedback is welcome.

## Preparation

### 1. Run the container

The container needs [Ascend Docker Runtime](../../getting_started/installation.md#installation-ascend-docker-runtime) on the host; it selects the NPUs with `ASCEND_VISIBLE_DEVICES`.

```bash
# Update ASCEND_VISIBLE_DEVICES according to the NPU you want (/dev/davinci[0-7])
export ASCEND_VISIBLE_DEVICES=0
# Update the cann base image
export IMAGE=m.daocloud.io/quay.io/ascend/cann:{{ cann_image_tag }}
docker run --rm \
--name performance-test \
--shm-size=1g \
-e ASCEND_VISIBLE_DEVICES \
-v /root/.cache:/root/.cache \
-it $IMAGE bash
```

### 2. Configure your environment

```bash
# Configure the mirror
echo "deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy main restricted universe multiverse" > /etc/apt/sources.list && \
echo "deb-src https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-updates main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb-src https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-updates main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-backports main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb-src https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-backports main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-security main restricted universe multiverse" >> /etc/apt/sources.list && \
echo "deb-src https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/ jammy-security main restricted universe multiverse" >> /etc/apt/sources.list

# Install os packages
apt update && apt install wget gcc g++ libnuma-dev git vim -y
```

### 3. Install vLLM and vLLM Ascend

```bash
# Install necessary dependencies
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install modelscope pandas datasets gevent sacrebleu rouge_score pybind11 pytest

# Configure this var to speed up model download
export VLLM_USE_MODELSCOPE=True
```

Please follow the [Installation Guide](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) to make sure vLLM and vLLM Ascend are installed correctly.

!!! note

    Make sure your vLLM and vLLM Ascend are installed after your Python configuration is completed, because these packages will build binary files using Python in current environment. If you install vLLM and vLLM Ascend before completing [Configure your environment](#2-configure-your-environment), the binary files will not use the optimized Python.

## Optimizations

### 1. Memory Allocator Optimization

#### 1.1. TCMalloc

**TCMalloc (Thread Caching Malloc)** is a universal memory allocator that improves overall performance while ensuring low latency by introducing a multi-level cache structure, reducing lock contention and optimizing large object processing flow. Find more [details](https://www.hiascend.com/document/detail/zh/Pytorch/700/ptmoddevg/trainingmigrguide/performance_tuning_0068.html).

```bash
# Install tcmalloc
sudo apt update
sudo apt install libgoogle-perftools4 libgoogle-perftools-dev

# Get the location of libtcmalloc.so*
find /usr -name libtcmalloc.so*

# Make the priority of tcmalloc higher
# The <path> is the location of libtcmalloc.so we get from the upper command
# Example: "$LD_PRELOAD:/usr/lib/aarch64-linux-gnu/libtcmalloc.so"
export LD_PRELOAD="$LD_PRELOAD:<path>"

# Verify your configuration
# The path of libtcmalloc.so will be contained in the result if your configuration is valid
ldd `which python`
```

### 2. TorchNPU Optimization

Some performance tuning features in `torch_npu` are controlled by environment variables. Some features and their related environment variables are shown below.

Memory optimization:

```bash
# Upper limit of memory block splitting allowed (MB): Setting this parameter can prevent large memory blocks from being split.
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:250"
```

or

```bash
# When operators on the communication stream have dependencies, they all need to be ended before being released for reuse. The logic of multi-stream reuse is to release the memory on the communication stream in advance so that the computing stream can be reused.
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
```

Scheduling optimization:

```bash
# Optimize operator delivery queue. This will affect the memory peak value, and may degrade if the memory is tight.
# Note: TASK_QUEUE_ENABLE=2 cannot be used together with NPU graph capture (ACLGraph). Enabling graph capture
# with this value makes model startup fail during capture_model with:
#   RuntimeError: Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture, please export TASK_QUEUE_ENABLE=1/0.
# Use TASK_QUEUE_ENABLE=1 (or 0) when NPU graph capture is enabled.
export TASK_QUEUE_ENABLE=2

# This will greatly improve the CPU bottleneck model and ensure the same performance for the NPU bottleneck model.
export CPU_AFFINITY_CONF=1
```

### 3. CANN Optimization

#### 3.1. HCCL Optimization

There are some performance tuning features in HCCL, which are controlled by environment variables.

You can configure HCCL to use "AIV" mode to optimize performance by setting the environment variable shown below. In "AIV" mode, the communication is scheduled by AI Vector Core directly with RoCE, instead of being scheduled by AI CPU.

```bash
export HCCL_OP_EXPANSION_MODE="AIV"
```

Plus, there are more features for performance optimization in specific scenarios, which are shown below.

- `HCCL_INTRA_ROCE_ENABLE`: Use RDMA link instead of SDMA link between two 8Ps as the mesh interconnect link. Find more [details](https://www.hiascend.com/document/detail/zh/Pytorch/600/ptmoddevg/trainingmigrguide/performance_tuning_0044.html).
- `HCCL_RDMA_TC`: Use this var to configure traffic class of RDMA NIC. Find more [details](https://www.hiascend.com/document/detail/zh/Pytorch/600/ptmoddevg/trainingmigrguide/performance_tuning_0045.html).
- `HCCL_RDMA_SL`: Use this var to configure service level of RDMA NIC. Find more [details](https://www.hiascend.com/document/detail/zh/Pytorch/600/ptmoddevg/trainingmigrguide/performance_tuning_0046.html).
- `HCCL_BUFFSIZE`: Use this var to control the cache size for sharing data between two NPUs. Find more [details](https://www.hiascend.com/document/detail/zh/Pytorch/600/ptmoddevg/trainingmigrguide/performance_tuning_0047.html).

### 4. Kernel Optimization

This section describes operating system-level optimizations applied on the host machine (bare metal or Kubernetes node) to improve performance stability, latency, and throughput for inference workloads.

!!! note

    These settings must be applied on the host OS and with root privileges. Not inside containers.

#### 4.1 Set CPU Frequency Governor to performance

```bash
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

Purpose

- Forces all CPU cores to run under the `performance` governor
- Disables dynamic frequency scaling (e.g., `ondemand`, `powersave`)

Benefits

- Keeps CPU cores at maximum frequency
- Reduces latency jitter
- Improves predictability for inference workloads

#### 4.2 Disable Swap Usage

```shell
sysctl -w vm.swappiness=0
```

Purpose

- Minimizes the kernel’s tendency to swap memory pages to disk

Benefits

- Prevents severe latency spikes caused by swapping
- Improves stability for large in-memory models

Notes

- For inference workloads, swap can introduce second-level latency
- Recommended values are `0` or `1`

#### 4.3 Disable Automatic NUMA Balancing

```shell
sysctl -w kernel.numa_balancing=0
```

Purpose

- Disables the kernel’s automatic NUMA page migration mechanism

Benefits

- Prevents background memory page migrations
- Reduces unpredictable memory access latency
- Improves performance stability on NUMA systems

Recommended For

- Multi-socket servers
- Ascend / NPU deployments with explicit NUMA binding
- Systems with manually managed CPU and memory affinity

#### 4.4 Increase Scheduler Migration Cost

```shell
sysctl -w kernel.sched_migration_cost_ns=50000
```

Purpose

- Increases the cost for the scheduler to migrate tasks between CPU cores

Benefits

- Reduces frequent thread migration
- Improves CPU cache locality
- Lowers latency jitter for inference workloads
  
Parameter Details

- Unit: nanoseconds (ns)
- Typical recommended range: 50000–100000
- Higher values encourage threads to stay on the same CPU core

### 5. Block Size

`--block-size` sets the number of tokens in each KV cache block. On the generic Ascend path, the default block size is `128` tokens. If you pass another value such as `32` or `64` while prefix caching or chunked prefill is enabled, vLLM Ascend resolves it to `128` and logs a notice, so both settings effectively use the same block size. Model-specific paths can use other sizes; for example, DeepSeek V4 accepts `32`, `64`, and `128` and falls back to `32` for other values.

Before comparing configurations, confirm the effective value from the `block_size` label of `vllm:cache_config_info` in the `/metrics` endpoint.

Smaller block sizes allocate KV cache at a finer granularity, which can reduce unused cache capacity for short requests and allow finer-grained prefix cache reuse, but they create more blocks and increase block-table and scheduling metadata overhead. Larger block sizes reduce that metadata overhead and can be preferable for long sequences, but allocate KV cache more coarsely, which can waste capacity when many requests are short. Choose the block size according to the request-length distribution and available KV cache capacity.

#### Measured sensitivity (8-card Ascend, block_size 32 vs 64)

On one 8-card Ascend deployment (TP8 + EP, W8A8 MoE; frozen hash-verified prompt set; continuous dispatch; strict 60 s windows; 5 windows per arm; warm-up discarded):

| Workload | block_size=32 | block_size=64 | Change |
| --- | --- | --- | --- |
| Short requests, c=32 (tok/s) | 167.77 / 164.70 | 134.20 / 135.75 | -19 % |
| 64 K prefill TTFT p50 | - | - | -0.5 % |
| 200 K prefill TTFT p50 | - | - | +1.5 % |

Caveats: the block_size=32 baseline was collected the previous day, so this is an observed difference (attribution pending), not a clean same-day A/B; absolute numbers are machine-specific, and only the direction (a cost on short requests, no measurable long-context benefit) is intended to transfer.

**Recommended for.** Workloads with many short, high-concurrency requests. Measure both settings under the same protocol before changing the default. The takeaway is not a global default recommendation: verify the effective value, then compare.
