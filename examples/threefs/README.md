# AscendStore with 3FS vnext

This experimental backend uses the **3FS vnext KVCache SDK** (target revision
`690c46a`). It calls the storage chunk API through a C++ bridge. It needs no
Memcache daemon, Mooncake store, FUSE mount or extra local SSD cache.

## Prerequisites

* A running 3FS KVCache cluster and a dedicated table. See the
  [single-host demo](https://github.com/deepseek-ai/3FS/tree/690c46a99e692b3ed167db959214253db160feb0/deploy/demo/kvcache)
  in the matching SDK revision. Use a data directory on an existing filesystem
  supporting direct I/O and io_uring. The demo shares one disk across seven targets.
* A compatible runtime image with vLLM-Ascend, vLLM, pyACL and the Ascend driver.
* The SDK headers and libhf3fs_kvcache built for the same architecture, C++
  ABI and runtime. The launcher must reach mgmtd and the storage targets.
  Only preload jemalloc if required by your build.
* For Qwen3-8B in BF16, TP1 and block size 128, each object occupies 18 MiB.
  Test settings use `max_batch_bytes = '32MB'` and
  `direct_write_ec_threshold = '32MB'` in the KVCache configuration.
  Disable `server.hot_chunk_cache.enable` on the storage service when testing disk
  access. Apply these settings before running the cluster. Use a fresh test table
  with no eviction during the smoke test.

## Build and run

Run from the repository root with the modified AscendStore package on PYTHONPATH.
The [C++ bridge](../../csrc/threefs/bridge.cpp) has a standalone CMake target.
Build it once with a C++20 compiler against the SDK used by the workers.
The default vLLM-Ascend build does not require the SDK or ship this library.
Set SDK, MODEL and THREEFS_LAUNCHER to absolute paths in the worker environment.

```bash
set -euo pipefail
: "${SDK:?}" "${MODEL:?}" "${THREEFS_LAUNCHER:?}"
export THREEFS_LAUNCHER PYTHONHASHSEED=0
cmake -S csrc/threefs -B build/threefs -DTHREEFS_SDK_ROOT="$SDK" -DCMAKE_BUILD_TYPE=Release
cmake --build build/threefs --target threefs
export THREEFS_LIBRARY="$PWD/build/threefs/libthreefs.so"
export THREEFS_TABLE=bench_demo
export THREEFS_NAMESPACE="qwen3-8b-bf16-tp1-b128-$(date +%s)"
export LD_LIBRARY_PATH="$SDK/lib:${LD_LIBRARY_PATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
run=$(mktemp -d)
for mode in baseline cold warm; do
    python3 examples/threefs/smoke.py "$mode" --model "$MODEL" --reference "$run/reference.json" \
      2>&1 | tee -a "$run/trace.log"
done
python3 examples/threefs/verify.py "$run/trace.log"
```

Keep the storage service running throughout. The first process generates
reference tokens without a connector. The second writes four blocks. The
third must find the same four keys, load 512 out of 513 prompt tokens and
generate identical output. The verifier checks independent process IDs,
block counts, lengths and SHA-256 digests of the host payloads. Enable INFO
logging. The test is a functional check and includes startup overhead.

## Configuration and boundaries

See [smoke.py](smoke.py) for the connector configuration. Give each model
revision, adapter, KV dtype, block size and parallel layout a unique
`threefs_namespace`. Keep the namespace and prefix hash seed stable across
all intended readers and writers. Use a new namespace after updating weights.
The backend rejects a global reset to avoid deleting other clients' data.
Turn off `threefs_trace` outside validation to avoid payload hashing and
logging key prefixes and digests.

The worker batches metadata checks. Each whole-block PoolKey is encoded as
an independent tree with root equal to key and depth zero. It does not
encode prefix parent relationships. The worker serializes transfers using
one reusable RDMA-registered host buffer, packs device segments via synchronous
ACL copies before write and scatters them after a length-checked read.
The scheduler has no storage connection. The host buffer belongs to one
worker and holds no persistent cache index.

## Experimental layerwise mode

Use a dedicated, disposable 3FS table and a fresh namespace per engine.
In the same Python process as the worker, construct a connector with the
following extra configuration. Use the SDK library built above. Only load
a trusted bridge via an absolute path.

```python
extra_config = dict(
    backend="threefs_lw",
    use_layerwise=True,
    threefs_library=bridge_path,
    threefs_config=launcher_path,
    threefs_table=table_name,
    threefs_namespace=unique_engine_namespace,
    threefs_read_concurrency=4,
)
```

Start with a single TP1/PP1 engine, one full-attention KV group, eager
execution and a single sequence. Disable eviction and scheduler address
lookup. Seed an aligned prefix and reset local prefix caching with
`reset_connector=False` in the same engine before requesting a longer
prompt. Do not use the separate-process whole-block smoke test for this mode.

The writer packs each layer into objects up to 16 MiB. An individual
segment must fit in one object. The worker publishes a block to an
in-process index once all offsets cover its full size without gaps or
overlap. The reader requires the same segment boundaries and groups reads
by object. A wave uses one registered host slot per object and completes
all reads before synchronous H2D. The concurrency limit is an integer
from 1 (default) to 16, with up to 16 MiB of staging per reader.

This draft requires a colocated scheduler and worker sharing the same
Python process. A separate scheduler sees misses. Closing the worker
drops the index. Objects can outlive revoked writes and worker shutdown.
Use the storage service's retention controls to reclaim the test table.
Restart recovery, cross-process layerwise reuse, distributed parallelism,
graph capture and direct device RDMA are outside this example. A one-disk
demo provides no disk redundancy. Keep credentials out of the source tree.
