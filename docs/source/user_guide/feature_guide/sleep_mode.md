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

With `rl_config.sleep_mode_extra_cleanup` enabled and graph offload disabled, `sleep()` also:

- clears ACL graph attention workspaces and invalidates captured ACL graph caches when ACL graph is enabled;
- resets the model runner graph manager so ACL graphs can be captured again after wakeup;
- waits for pending pipeline-parallel send work, synchronizes the NPU, and destroys HCCL process groups.

During `wake_up()`, vLLM Ascend restores the HCCL process groups, refreshes MoE dispatcher HCCL metadata, restores sleep-mode allocator memory, and recaptures ACL graphs when needed.

!!! note

    Extra cleanup trades lower sleep-time NPU memory usage for longer wakeup latency. By default, if ACL graph is enabled, `wake_up()` must call `capture_model()` again after the model state has been restored. The experimental graph restoration option below keeps existing graphs across sleep and wake. The former top-level `enable_sleep_mode_extra_cleanup` option has been removed.

For level 2 sleep, wakeup can be split into two phases:

```python
llm.wake_up(tags=["weights"])
# Reload or update model weights here.
llm.wake_up(tags=["kv_cache"])
```

With extra cleanup enabled and graph offload disabled, ACL graphs are recaptured only when `tags` is `None` or contains `"kv_cache"`. This avoids recapturing graphs before externally reloaded weights and KV-cache state are ready.

Sleep-mode CPU backups are retained after wake-up and reused by later sleep
cycles; they are released when the allocation is discarded or freed. In
colocated RL deployments this increases host memory usage during active
inference.

## Experimental A5 MRV2 graph restoration

Set `enable_sleep_mode=True` and `sleep_mode_offload_cudagraph=True` with the
CaMem backend to keep captured ACL graphs across sleep and wake. The equivalent
server flags are `--enable-sleep-mode --sleep-mode-offload-cudagraph`.

The target model shares one CaMem pool across its captured decoder graphs.
The resolved graph mode determines which batches use that pool.

| Graph mode | Uniform decode | Prefill and mixed batches |
| --- | --- | --- |
| `FULL_DECODE_ONLY` | Full graph | Eager |
| `FULL` | Full graph | Full graph |
| `PIECEWISE` | Graph segments | Graph segments |
| `FULL_AND_PIECEWISE` | Full graph | Graph segments |

Both compiled and breakable graph segments use the same pool. Temporary
graphs used to estimate memory stay outside CaMem. With graphs disabled,
pipeline parallel size greater than 1, or speculative decoding enabled,
Ascend warns once and skips graph offload. In these cases,
`rl_config.sleep_mode_extra_cleanup` retains its usual behavior.

```python
llm = LLM(
    "Qwen/Qwen2.5-0.5B-Instruct",
    dtype="bfloat16",
    enable_sleep_mode=True,
    sleep_mode_offload_cudagraph=True,
    compilation_config={
        "mode": 3,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    },
    additional_config={
        "rl_config": {
            "enabled": True,
            "sleep_mode_extra_cleanup": True,
        },
    },
)
```

When graph offload is active, sleep keeps the graph objects, their virtual addresses and
their HCCL communicators alive. The capture pool lives until worker shutdown.
For eligible configurations, enabling `sleep_mode_offload_cudagraph` takes
precedence over `rl_config.sleep_mode_extra_cleanup`. The worker warns once
and skips extra cleanup even if the capture size lists are empty.

- **At capture**, the opt-in allocates graph pages in the CaMem graph pool.
  Capture errors propagate to the caller.
- **During sleep**, CaMem releases the NPU mappings of the graph pool.
  At both sleep levels, it backs up live graph allocations on the host and
  discards inactive scratch allocations without copying them.
- **On wake**, CaMem restores allocations at their original virtual addresses.
  For a staged level-2 wake, restore weights, reload them in place, then wake
  KV. The next matching batch replays the original graphs. Restore exceptions propagate
  through the worker RPC.

The sleep/wake regression covers A5 MRV2 with BF16 Qwen2.5-0.5B-Instruct,
the Ascend `attention_v1` backend, the four graph modes above, capture sizes
`[1, 2, 4, 8]`, and `TP=1`. Cross-device HCCL collective replay at `TP>1`
still needs device coverage.

## Prepare Model Weights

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
