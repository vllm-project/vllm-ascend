# Sleep Mode Guide

## Overview

Sleep Mode is an API designed to offload model weights and discard KV cache from NPU memory. This functionality is essential for reinforcement learning (RL) post-training workloads, particularly in online algorithms such as PPO, GRPO, or DPO. During training, the policy model typically performs autoregressive generation using inference engines like vLLM, followed by forward and backward passes for optimization.

Since the generation and training phases may employ different model parallelism strategies, it becomes crucial to free KV cache and even offload model parameters stored within vLLM during training. This ensures efficient memory utilization and avoids resource contention on the NPU.

## Getting started

With `enable_sleep_mode=True`, the way we manage memory (malloc, free) in vLLM is under a specific memory pool. Memory allocated during model loading, model-runner construction, and KV cache initialization is tagged as follows:

| Tag | Contents | Sleep | Wake |
| --- | --- | --- | --- |
| `weights` | Model parameters | Level 1 backs up all weights; level 2 discards parameter-only allocations and backs up mixed/non-parameter ones | Restored from CPU, or reloaded after level 2 |
| `runtime` | Persistent model-runner construction state | Backed up at both levels | Restored in place |
| `kv_cache` | KV cache blocks | Discarded | Remapped empty; contents are undefined |
| `workspace` | Per-step scratch | Discarded | Remapped empty and reallocated lazily |

ACL graph memory is not allocated through a CaMem tag; it is managed by the optional extra cleanup path described below.

The engine (v0/v1) supports two sleep levels to manage memory during idle periods:

- Level 1 Sleep
    - Action: Offloads model weights and runtime state; discards KV cache and workspace scratch.
    - Memory: Weights and runtime state are moved to CPU memory; KV cache and workspace contents are forgotten.
    - Use Case: Suitable when reusing the same model later.
    - Note: Ensure sufficient CPU memory is available to hold the weights and runtime backups.

- Level 2 Sleep
    - Action: Discards parameter-only weights allocations, backs up mixed/non-parameter weights and runtime state, and discards KV cache/workspace.
    - Memory: Parameters rewritten by the following weight update are forgotten; other weights and runtime state are backed up.
    - Use Case: Ideal when switching to a different model or updating the current one.

Since this feature uses the low-level API [AscendCL](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha002/API/appdevgapi/appdevgapi_07_0000.html), in order to use sleep mode, you should follow the [installation guide](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) and build from source. If you are using < v0.12.0rc1, remember to set `export COMPILE_CUSTOM_KERNELS=1`.

## Optional extra cleanup

By default, sleep mode only releases memory managed by the sleep-mode allocator. For RL workloads that need to return more NPU memory to the trainer, vLLM Ascend also provides an optional extra cleanup path:

```python
llm = LLM(
    "Qwen/Qwen2.5-0.5B-Instruct",
    enable_sleep_mode=True,
    additional_config={
        "rl_config": {
            "enabled": True,
            "sleep_mode_extra_cleanup": True,
        }
    },
)
```

For online serving, pass the same option through `--additional-config`:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
    --enable-sleep-mode \
    --additional-config '{"rl_config": {"enabled": true, "sleep_mode_extra_cleanup": true}}'
```

When `rl_config.sleep_mode_extra_cleanup` is enabled, `sleep()` additionally:

- clears ACL graph attention workspaces and invalidates captured ACL graph caches when ACL graph is enabled;
- resets the model runner graph manager so ACL graphs can be captured again after wakeup;
- waits for pending pipeline-parallel send work, synchronizes the NPU, and destroys HCCL process groups.

During `wake_up()`, vLLM Ascend restores the HCCL process groups, refreshes MoE dispatcher HCCL metadata, restores sleep-mode allocator memory, and recaptures ACL graphs when needed.

!!! note

    Extra cleanup trades lower sleep-time NPU memory usage for longer wakeup latency. In particular, if ACL graph is enabled, `wake_up()` must call `capture_model()` again after the model state has been restored. Keep `rl_config.sleep_mode_extra_cleanup` disabled when lower wakeup latency is more important than releasing HCCL and ACL graph workspace memory. The former top-level `enable_sleep_mode_extra_cleanup` option has been removed.

For level 2 sleep, wakeup can be split into two phases:

```python
llm.wake_up(tags=["weights"])
# Reload or update model weights here.
llm.wake_up(tags=["kv_cache"])
```

With extra cleanup enabled, ACL graphs are recaptured only when `tags` is `None` or contains `"kv_cache"`. This avoids recapturing graphs before externally reloaded weights and KV-cache state are ready.

Sleep-mode CPU backups are retained after wake-up and reused by later sleep
cycles; they are released when the allocation is discarded or freed. In
colocated RL deployments this increases host memory usage during active
inference.

## Release NPU worker contexts during sleep

Use the experimental `NPUCheckpointExecutor` when a colocated trainer needs
the HBM held by worker contexts. The API server and EngineCore stay up.
Level 1 and Level 2 stop all workers that hold NPU contexts. A full wake
initializes fresh NPU contexts, rebuilds communication groups, warms up
the model and recaptures enabled graphs.
Allow for this extra latency. This mode requires no driver checkpoint API.
Omit the executor option to keep the default sleep behavior.

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve /path/to/model --host 127.0.0.1 \
    --tensor-parallel-size 4 --enable-sleep-mode \
    --distributed-executor-backend vllm_ascend.device_allocator.checkpoint_executor.NPUCheckpointExecutor \
    --additional-config '{"rl_config":{"enabled":true,"sleep_mode_extra_cleanup":true}}'
```

Keep the development endpoints on a trusted, isolated host. For two local
replicas on eight NPUs, add `--data-parallel-size 2 --api-server-count 1`
and use the built-in load balancer. For MoE models with DP, also add
`--enable-expert-parallel`. Send one request per transition for all replicas.

```bash
curl -f -X POST 'http://127.0.0.1:8000/sleep?level=1'
curl -f -X POST 'http://127.0.0.1:8000/wake_up'
```

- Level 1 preserves live, post-processed weights, including in-place updates.
  Provision host RAM and `/dev/shm` for the physical weight storage of **all**
  ranks plus the normal vLLM queues. Each replica reserves a private
  `vllm-sleep-*` directory before copying. On wake, workers construct the
  model with the dummy loader and verify the storage layout before restoring
  weights. Replacing tensor objects or changing their layout is unsupported.
  Backups are removed after restoration or orderly shutdown. If the server
  may stop while asleep, allow time for cleanup with `--shutdown-timeout 60`
  or a longer timeout. A zero timeout can kill EngineCore immediately and
  leave the full snapshot in `/dev/shm`.
- On A3 and A5, Level 1 starts CPU imports and ModelSlim weight name mapping
  during the snapshot copy for TP. With DP, preparation starts after the
  copy to avoid competing with weight transfers for host bandwidth.
  Level 2 starts CPU preparation after the old workers exit when the load
  format is `auto` or `safetensors`. Workers read model files only on wake.
  This requires the default Ascend worker, `spawn`, no NUMA binding and
  `trust_remote_code=False`.
  Budget extra host RAM for one waiting process per rank. These processes
  wait for wake before initializing the NPU. An immediate wake also waits
  for any remaining CPU preparation. For packed ModelSlim W4A8 experts,
  workers allocate the final NZ layout directly and restore it from the snapshot.
- Level 2 skips the backup. The default Level 2 path expects the caller to
  refresh discarded parameters. With this executor, waking `weights` **loads
  the original checkpoint automatically**. Keep the checkpoint accessible.
  Live edits are lost and preserving selected parameters is unsupported.
- Both levels discard KV contents and recreate worker-local state, including
  random number generators. Level 0 only pauses scheduling. A KV-only discard
  after a Level 0 pause keeps the workers and allows a KV-only wake.
- If a checkpoint collective, worker restart or warm-up fails, restart the
  engine. The executor stops the affected group and notifies EngineCore.
  Missing DCMI telemetry alone does not prevent recovery.

For a staged wake after Level 1 or Level 2, restore `weights` first. The
fresh workers need a loaded model to profile memory and build the KV cache.
A KV-first request is rejected. Scheduling stays paused until both tags are
awake. A repeated sleep while fully asleep leaves the original backup intact.
Finish a partial wake before sleeping again. Only request tags still asleep,
or omit tags to restore everything remaining.

```bash
curl -f -X POST 'http://127.0.0.1:8000/sleep?level=2'
curl -f -X POST 'http://127.0.0.1:8000/wake_up?tags=weights'
# Apply any in-place weight updates here.
curl -f -X POST 'http://127.0.0.1:8000/wake_up?tags=kv_cache'
```

Use single-node text generation with the `camem` backend, TP and optional
local multiprocessing DP. Pipeline and context parallelism, external or
hybrid load balancing, elastic EP, expert load balancing, fault tolerance,
speculative decoding, LoRA, external transfer engines and extensible KV
cache are unsupported.

If Gloo warns that it cannot resolve the hostname, rebuilding process
groups can delay each wake. Check hostname resolution or set
`GLOO_SOCKET_IFNAME` to a reachable interface before starting the server.
Use `lo` only when all ranks share the same network namespace.

Start on idle devices. On A3, after unmapping the model and KV cache,
each exiting worker briefly requests and frees 512 MiB of normal HBM pages
to encourage device-side reclamation. This step is skipped if it would
leave less than 1 GiB of free normal pages. It is best effort and does
not affect native sleep.

When DCMI is available, each engine sums positive changes from the fixed
pre-worker baseline per card. The target is 5 MiB per monitored chip on
A3 (10 MiB for both chips of a card) and 10 MiB per logical device on A5
with DCMI v2. The engine checks for two consecutive readings within target.
An empty process list alone is insufficient because driver teardown can
still cause large HBM spikes.

If all monitored chips are within 16 MiB of baseline and vary by at most
2 MiB over five samples spaced 500 ms apart, the engine can end the wait
early when DCMI also confirms there are no device processes. It logs a
warning if the target was missed. Otherwise it keeps the 30-second timeout
for ongoing reclamation. Missing telemetry or timeout also produces a
warning and leaves workers asleep. Driver allocations and other processes
can affect device totals. Verify worker exit and compare against idle HBM
with `npu-smi info` before relying on a fixed memory budget.

## Prepare model weights

Use the `Qwen2.5-0.5B-Instruct` model weights. With `VLLM_USE_MODELSCOPE=True`, the model will be downloaded automatically from ModelScope.

```{list-table}
:header-rows: 1

* - Model
  - ModelScope Link
* - Qwen2.5-0.5B-Instruct
  - [Qwen/Qwen2.5-0.5B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct)
```

## Usage

The following is a simple example of how to use sleep mode.

- Offline inference:

    ```python
    import os

    import torch
    from vllm import LLM, SamplingParams
    from vllm.utils.mem_constants import GiB_bytes

    os.environ["VLLM_USE_MODELSCOPE"] = "True"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    if __name__ == "__main__":
        prompt = "How are you?"

        free, total = torch.npu.mem_get_info()
        print(f"Free memory before sleep: {free / 1024 ** 3:.2f} GiB")
        # record npu memory use baseline in case other process is running
        used_bytes_baseline = total - free
        llm = LLM(
            "Qwen/Qwen2.5-0.5B-Instruct",
            enable_sleep_mode=True,
            additional_config={"weight_nz_mode": 0},
        )
        sampling_params = SamplingParams(temperature=0, max_tokens=10)
        output = llm.generate(prompt, sampling_params)

        llm.sleep(level=1)

        free_npu_bytes_after_sleep, total = torch.npu.mem_get_info()
        print(f"Free memory after sleep: {free_npu_bytes_after_sleep / 1024 ** 3:.2f} GiB")
        used_bytes = total - free_npu_bytes_after_sleep - used_bytes_baseline
        # now the memory usage should be less than the model weights
        # (0.5B model, 1GiB weights)
        assert used_bytes < 1 * GiB_bytes

        llm.wake_up()
        output2 = llm.generate(prompt, sampling_params)
        # cmp output
        assert output[0].outputs[0].text == output2[0].outputs[0].text
    ```

- Online serving:

    !!! note

        Considering there may be a risk of malicious access, please make sure you are under a dev-mode, and explicitly specify the dev environment `VLLM_SERVER_DEV_MODE` to expose these endpoints (sleep/wake up).

    ```bash
    export VLLM_SERVER_DEV_MODE="1"
    export VLLM_WORKER_MULTIPROC_METHOD="spawn"
    export VLLM_USE_MODELSCOPE="True"

    vllm serve Qwen/Qwen2.5-0.5B-Instruct \
        --enable-sleep-mode \
        --additional-config='{"weight_nz_mode": 0}'

    # after serving is up, post to these endpoints.
    # /sleep reads level from the query string (JSON body is ignored).

    # --- Level 1: offload weights, discard KV cache ---
    curl -X POST "http://127.0.0.1:8000/sleep?level=1"
    curl -X GET http://127.0.0.1:8000/is_sleeping

    # wake all tags (weights + kv_cache)
    curl -X POST http://127.0.0.1:8000/wake_up
    curl -X GET http://127.0.0.1:8000/is_sleeping

    # serving is available again after Level-1 wake_up
    curl http://127.0.0.1:8000/v1/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "prompt": "The future of AI is",
            "max_tokens": 7,
            "temperature": 0
        }'

    # --- Level 2: discard parameter-only weights and KV cache ---
    # tags must be in ["weights", "kv_cache"]. After waking weights,
    # reload the checkpoint on every worker before waking kv_cache.
    curl -X POST "http://127.0.0.1:8000/sleep?level=2"
    curl -X POST "http://127.0.0.1:8000/wake_up?tags=weights"
    curl -X POST http://127.0.0.1:8000/collective_rpc \
        -H "Content-Type: application/json" \
        -d '{
            "method": "reload_weights",
            "kwargs": {"weights_path": "Qwen/Qwen2.5-0.5B-Instruct"}
        }'
    curl -X POST "http://127.0.0.1:8000/wake_up?tags=kv_cache"
    ```
