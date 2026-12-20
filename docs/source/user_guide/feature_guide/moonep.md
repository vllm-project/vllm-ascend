# MoonEP for expert parallelism

## Feature introduction

MoonEP balances routed expert work across Ascend 950 (A5) devices during
mixture-of-experts (MoE) inference. It can help when many tokens select
experts on the same rank and other ranks have spare compute capacity.
The benefit depends on how much work moves to those ranks and how long
it takes to fetch the expert weights.

### How it works

Each expert has a fixed owner, called its *home* rank. After the model
loads, each rank publishes its local expert weights in shared memory
(SHMEM) and reserves temporary *slots* for experts owned by other ranks.

1. **Planning** assigns routed tokens to home experts or to slots on other
   ranks for the current step.
2. **Dispatch** sends the activations to the assigned ranks. By default,
   **Prefetch** runs on a separate stream and fetches the remote weights
   into the selected slots while Dispatch transfers activations.
3. Each rank computes the expert outputs. **Combine** returns the results
   to the source rank and applies the original top-k routing weights.

### Requirements and limitations

- Use an Ascend 950 build of vLLM Ascend with the MoonEP operators and
  bundled SHMEM runtime. Enable eager execution and use at least two
  expert-parallel (EP) ranks.
- Use linear, contiguous expert placement. The number of routed experts
  must be divisible by the EP size. Disable mixed placement and
  [expert parallelism load balancing (EPLB)](expert_parallelism_load_balancer.md).
- Use unsplit per-layer expert weights without expert bias or MoE LoRA.
  MoonEP applies routing weights when combining expert outputs. Models
  that require `apply_router_weight_on_input=True` are unsupported.
  Supported paths include BF16 and W4A8MXFP. The latter uses MXFP8
  dispatch with E4M3 activations and one E8M0 scale per 32 values.
- MoonEP requires static weights, even when the persistent expert cache
  is disabled. Restart the service to load new weights. Runtime weight
  reloads and weight transfers for target and draft models are unsupported.
- The top-k value must be at most 16 and the hidden size must be a
  multiple of 16. The product of token capacity, top-k and hidden size
  must be less than `2^31`.

## Enable MoonEP

The `moonep_config.enable_moonep` boolean in
[additional configuration](../configuration/additional_config.md)
defaults to `false`. Set it to `true` to select MoonEP for routed experts.
Keep the same MoonEP settings on all EP ranks.

### Start a server

This single-node example runs a BF16 model on eight devices with data
parallelism of 8, tensor parallelism of 1 and expert parallelism of 8.
Replace the model path with your local checkpoint.

```bash
MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507

vllm serve "$MODEL_PATH" \
    --served-model-name moonep-demo \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --data-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --enforce-eager \
    --additional-config '{"moonep_config": {"enable_moonep": true}}'
```

### Verify the configuration

Check each rank's startup log for `stage=shmem-init-done`. The
`[moonep-backend r...]` entries show the effective transport for each
operation. With the settings above, expect
`planning=mte dispatch=mte combine=mte prefetch=mte`.

Send a request from another terminal on the same host.

```bash
curl -sS http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"moonep-demo","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

Check that the response contains `choices`. Look for
`[moonep-dispatch-auto]` in the worker logs to confirm the dispatch
format. The entry can appear during warmup, as the worker logs it only
once per quantization type and hidden size.

## Configuration

Set MoonEP options under `moonep_config` in `--additional-config`.
The example below uses UDMA with source deduplication. Omitted fields
use their defaults. Restart the service to change these settings.

```json
{
  "moonep_config": {
    "enable_moonep": true,
    "transport_type": "udma",
    "enable_source_deduplication": true
  }
}
```

### Communication and prefetch

| Field | Default | Values and effect |
| --- | --- | --- |
| `enable_moonep` | `false` | Enable MoonEP on Ascend 950. |
| `transport_type` | `"mte"` | Select `mte` or `udma` for Dispatch, Combine and Prefetch. Planning always uses MTE. |
| `enable_source_deduplication` | `false` | Send a token's activation once per destination rank. The receiver expands the rows for expert computation. |
| `prefetch_overlap` | `"dispatch"` | Use `none` for serial prefetch, `dispatch` to overlap with Dispatch, or `dispatch\|home_gemm1` to extend overlap through the first Home GEMM. The last mode requires `cached_expert_count=0`. |
| `cached_expert_count` | `0` | Nonnegative number of remote experts cached per layer and EP rank across steps. Zero disables caching. |
| `shmem_bootstrap_type` | `"ipport"` | Use the data-parallel master address and a port (`ipport`) or exchange a unique ID (`uid`). |
| `shmem_bootstrap_port` | `28765` | TCP port from 1 to 65535 for `ipport`. Use a free port on the DP master. For multiple nodes, set `--data-parallel-address` to an address reachable from all nodes. |

### Planning and buffer sizing

All ranks choose a common capacity tier for each step. For each expert
configuration, smaller tiers reuse the largest tier's SHMEM allocation.
The real token count determines how many rows the experts process.

| Field | Default | Values and effect |
| --- | --- | --- |
| `planning_num_cores` | `null` | Use automatic selection per capacity tier, or set an integer from 8 to 56 for all tiers. |
| `planning_load_stats_barrier_mode` | `"auto"` | Select `auto`, `pull` or `push` for synchronization before gathering expert loads. |
| `pool_token_capacity_tiers` | `null` | Set a JSON array of positive integers, such as `[128, 512, 2048]`. The runtime sorts and deduplicates it, includes the maximum capacity and drops larger values. An empty array selects automatic sizing. |
| `pool_max_tier_count` | `32` | Positive target count for automatic sizing. The runtime keeps base tiers and the maximum capacity. |
| `pool_memory_budget_mib` | `2048` | Estimated MiB budget per expert configuration for automatic tier spacing. Nonpositive values disable this budget. Total device memory can exceed the estimate. |

## Tuning

- Compare with native EP by setting `moonep_config.enable_moonep` to `false` and keeping
  the model, parallelism, eager mode, input data and concurrency unchanged.
- Test source deduplication when several experts selected by the same token
  run on one remote rank. It reduces repeated transfers but adds planning
  and synchronization work.
- For UDMA with prefetch overlap, the runtime needs a dedicated prefetch
  queue pair. Small MXFP8 scale transfers can still use MTE.
- Each rank reserves one temporary slot per local routed expert. To save
  memory, keep the optional persistent expert cache disabled.
