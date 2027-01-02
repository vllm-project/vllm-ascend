# KV Cache CPU Offload Guide

This document introduces KV Cache CPU Offload for vLLM on Ascend NPU, covering the configuration parameters of the OffloadingConnector and the NPU-to-CPU transfer workflow. It is intended for users who need longer contexts or more concurrent requests when NPU memory is limited.

## Overview

KV Cache CPU Offload enables offloading inactive KV cache blocks from NPU memory to CPU memory, allowing vLLM to handle longer contexts or more concurrent requests when NPU memory is limited. When a prefix cache miss occurs on the NPU but the data exists in CPU memory, the KV cache is asynchronously loaded back to the NPU, reducing recomputation latency.

This feature is built on vLLM's `OffloadingConnector` framework. The upstream `CPUOffloadingSpec` and `TieringOffloadingSpec` names are registered with Ascend NPU implementations that use dedicated NPU streams for efficient asynchronous data transfers between NPU and CPU.

## Key Concepts

- **CPU Block Pool**: A pre-allocated pool of CPU memory blocks. The CPU-only spec uses pinned tensors when available; the multi-tier spec uses a shared mmap region so the scheduler and secondary tiers can access the same bytes.
- **Asynchronous Transfer**: NPU-to-CPU (D2H) and CPU-to-NPU (H2D) transfers are performed on separate NPU streams, overlapping with computation to minimize latency impact.
- **LRU Eviction**: The CPU-side block pool uses an LRU (Least Recently Used) eviction policy to manage limited CPU memory efficiently.
- **Multi-tier Offload**: `TieringOffloadingSpec` reuses vLLM's tiering manager and supports a CPU primary tier with optional secondary tiers such as filesystem storage.

## Usage

### Python API

```python
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

kv_transfer_config = KVTransferConfig(
    kv_connector="OffloadingConnector",
    kv_role="kv_both",
    kv_connector_extra_config={
        "cpu_bytes_to_use": 8 * (1 << 30),
        "blocks_per_chunk": 8,
        "spec_name": "CPUOffloadingSpec",
    },
)

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    gpu_memory_utilization=0.5,
    kv_transfer_config=kv_transfer_config,
)

sampling_params = SamplingParams(max_tokens=100, temperature=0.0)
outputs = llm.generate(["Hello, my name is"], sampling_params)
for output in outputs:
    print(f"Prompt: {output.prompt!r}")
    print(f"Generated: {output.outputs[0].text!r}")
```

### Online Serving

```bash
vllm serve Qwen/Qwen3-0.6B \
    --gpu-memory-utilization 0.5 \
    --kv-transfer-config '{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": 8589934592,
            "blocks_per_chunk": 8,
            "spec_name": "CPUOffloadingSpec"
        }
    }'
```

### Multi-tier Offload

```python
kv_transfer_config = KVTransferConfig(
    kv_connector="OffloadingConnector",
    kv_role="kv_both",
    kv_connector_extra_config={
        "cpu_bytes_to_use": 8 * (1 << 30),
        "blocks_per_chunk": 8,
        "spec_name": "TieringOffloadingSpec",
        "pin_shared_mmap": True,
        "secondary_tiers": [
            {
                "type": "fs",
                "root_dir": "/tmp/vllm_kv_offload",
            }
        ],
    },
)
```

## Configuration Parameters

- `kv_connector`: Must be set to `"OffloadingConnector"`.
- `kv_role`: Set to `"kv_both"` to enable both storing and loading of KV cache.
- `cpu_bytes_to_use`: Total bytes reserved for the CPU tier across all workers. This is required by the vLLM offloading specs.
- `blocks_per_chunk`: Number of NPU KV-cache blocks in one offloaded chunk. It must be greater than zero. Alternatively, `block_size` can specify the chunk size in tokens when all KV-cache groups use the same block size; the two options are mutually exclusive.
- `spec_name`: Use the upstream names `"CPUOffloadingSpec"` for CPU-only offload or `"TieringOffloadingSpec"` for multi-tier offload. vLLM Ascend transparently maps them to the NPU implementations.
- `pin_shared_mmap`: Boolean, defaults to `false`. Applies to `TieringOffloadingSpec`; set to `true` to register its shared CPU mapping as pinned host memory.
- `secondary_tiers`: Optional list of vLLM tiering backends used by `TieringOffloadingSpec`. Each entry is a dict; common keys:
    - `type`: Backend type. Use `"fs"` for filesystem storage.
    - `root_dir`: Directory the tier writes block files into.
    - `n_read_threads` / `n_write_threads`: Thread-pool sizes for the tier's I/O. For high-bandwidth backends (e.g. 3FS over RDMA) increasing these helps saturate parallel bandwidth.

### Pinning the shared CPU tier

`pin_shared_mmap` defaults to `false` for `TieringOffloadingSpec`. To enable
registration on supported Ascend runtimes, set `pin_shared_mmap` to `true` in
`kv_connector_extra_config`. This registers the existing shared CPU mapping as
page-locked host memory for direct batched NPU transfers:

```json
{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": 8589934592,
        "blocks_per_chunk": 8,
        "pin_shared_mmap": true,
        "secondary_tiers": [
            {"type": "fs", "root_dir": "/tmp/vllm_kv_offload"}
        ]
    }
}
```

Registration scope follows the cache layout automatically: replicated MLA
workers register the whole shared region; other layouts register each worker's
page-aligned slots when the upstream vLLM range API is available, otherwise the
whole region is registered.

If the Ascend extension lacks the required host-registration/batched-copy APIs,
or registration fails, the worker rolls back completed registrations and falls
back to pageable mmap with a warning. Startup logs report the registered bytes
and range count when registration succeeds.

Larger shared CPU regions require more pages to be populated (pre-faulted),
so increasing `cpu_bytes_to_use` increases startup population time. On
supported vLLM versions, segmented mappings and disjoint MLA population shards
reduce this cost. Population is required even when `pin_shared_mmap` is
`false`; benchmark startup time separately from KV-transfer bandwidth.

`CPUOffloadingSpec` uses PyTorch's pinned tensor allocator and does not use this
option.

### Tuning the filesystem (SSD / 3FS) secondary tier

The `fs` tier reuses vLLM's batched filesystem implementation. It probes `O_DIRECT` at startup and automatically falls back to buffered I/O when the filesystem rejects direct I/O. To get the best disk/3FS offload throughput:

- Increase `blocks_per_chunk` to transfer larger chunks and reduce metadata overhead, while accounting for the resulting coarser cache-hit granularity.
- Raise `n_read_threads` / `n_write_threads` to match the backend's parallelism (3FS over RDMA benefits from higher concurrency than local SSD).
- Keep the CPU primary tier (`cpu_bytes_to_use`) large enough that the slower disk tier is only reached for genuinely cold data — a secondary tier only improves performance when the working set exceeds CPU capacity.
- The KV cache eviction strategy for the filesystem (SSD / 3FS) secondary tier is still under development and will be supported in future versions.

## How It Works

1. **Normal inference**: KV cache blocks are computed and stored on the NPU as usual.
2. **Eviction to CPU**: When NPU memory is full and new blocks are needed, inactive KV cache blocks are asynchronously copied to CPU memory via a dedicated D2H NPU stream.
3. **Prefix cache hit (CPU)**: When a request shares a prefix with previously computed data, and the prefix cache is not found on NPU but exists in CPU memory, the KV cache blocks are asynchronously loaded back from CPU to NPU via a dedicated H2D NPU stream.
4. **LRU management**: The CPU block pool uses LRU eviction to discard the least recently used blocks when CPU memory is full.

## Optional: KV Cache Events

You can enable KV cache event publishing for monitoring or debugging purposes:

```python
from vllm.config import KVEventsConfig

kv_events_config = KVEventsConfig(
    enable_kv_cache_events=True,
    publisher="zmq",
    endpoint="tcp://*:5555",
    topic="kv_events",
)

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    gpu_memory_utilization=0.5,
    kv_transfer_config=kv_transfer_config,
    kv_events_config=kv_events_config,
)
```

## Notes

- This feature requires vLLM v1 engine.
- Adjust `cpu_bytes_to_use` based on available CPU memory. Reserving too much may cause out-of-memory errors on the host.
- `CPUOffloadingSpec` uses pinned (page-locked) tensors when available. `TieringOffloadingSpec` uses a shared mmap primary tier and attempts host registration when `pin_shared_mmap` is enabled. Benchmark offload bandwidth on the target host and CANN version.
- The `gpu_memory_utilization` parameter controls how much NPU memory is reserved for KV cache. Lower values leave less NPU memory for KV cache, making offloading more active.
- For production workloads, benchmark with realistic request patterns to find the optimal `cpu_bytes_to_use` and `blocks_per_chunk` settings.

## Experimental direct storage on Ascend 950

Select `FSOffloadingSpec` with `fs_backend="nds"` to transfer KV pages between
registered NPU memory and files on a supported local NVMe mount. This path
uses the upstream file index, lookup, event ordering, I/O thread pool and
atomic file publication. It has no CPU cache tier and does not allocate
host buffers for KV payloads. The default CPU offload configuration is unchanged.

### Requirements and preflight

- Use a vLLM build with `FSWorkerFactory`, `DirectIOFSWorker` and
  `KVCacheAccess.REGISTERS`, and a matching vLLM Ascend build for Ascend 950.
- Install the matching kernel P2P driver, NPU memory provider and **openEuler
  NDS v2 Python extension** from the storage stack. The interface targeted
  here is the [openEuler NDS patch series](https://mailweb.openeuler.org/archives/list/kernel%40openeuler.org/thread/PDE6J3LMVH7LDFNB362QBKCQFJGRYGUQ/).
  Its availability depends on the kernel and driver distribution. CANN alone
  does not establish support for this path. The worker needs access to
  `/dev/p2p_device` and a writable mount supporting direct I/O and atomic rename.
- Disable sleep mode. Sleep can remap the HBM pages registered with NDS.
- Use one NDS owner per process. The worker requires 4096-byte alignment
  for row addresses, strides and unpadded transfer sizes. It reports an
  initialization error if registration or the startup byte check fails.
  It does not retry through host staging.
- Use a dedicated trusted directory shared by the relevant local ranks.
  Each rank checks its `.nds-layout.json` file at startup. Existing rank directories
  with a missing, invalid or incompatible layout require a fresh `root_dir`.
  The check covers the file format version and ordered KV references and byte
  lengths. It cannot detect semantic changes that preserve those fields.
  Use a fresh directory when changing model weights, KV format, physical
  layout or storage backend. Index eviction leaves files on disk. Monitor
  free space and clean old directories while the participating engines are stopped.

Run the checks in the worker environment from the repository root. The test
uses a temporary subdirectory on the specified mount and deletes it on exit.

```bash
python -c 'import nds; print(nds.__file__, nds.NDS_API_VERSION)'
python tools/nds/check.py --root /mnt/nvme --device 0 --chunks 64 --threads 8
```

The first command should identify the openEuler module and report API version 2.
The second checks full and partial loads of unequal K/V pages, including
untouched destination bytes, and reports wall-clock throughput per job.
Check system DMA and storage counters during a sustained run to verify the
physical data path. A successful byte check alone does not measure host traffic.

### Enable direct storage

```bash
vllm serve Qwen/Qwen3-8B \
    --enable-prefix-caching \
    --kv-transfer-config '{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "FSOffloadingSpec",
            "fs_backend": "nds",
            "root_dir": "/mnt/nvme/ascend-kv",
            "blocks_per_chunk": 4,
            "nds_max_io_threads": 8
        }
    }'
```

`nds_max_io_threads` defaults to 8 and accepts positive integers. Each I/O
thread reuses one context and waits for one scatter/gather request at a time.
A complete chunk can cover multiple disjoint HBM ranges in a single request.
Partial loads split at file gaps to preserve skipped pages. Increase the
thread count only after measuring queueing, throughput and decode latency.

For an end-to-end check, compare greedy token IDs with an offload-disabled
baseline. Populate the directory with a prompt longer than a chunk, wait for
stores to finish, restart with the same configuration and repeat the prompt.
Verify storage hits and reads on the second run before comparing TTFT and
inter-token latency. Include eviction, preemption and repeated block reuse
in the workload before deploying a new model or driver combination.
