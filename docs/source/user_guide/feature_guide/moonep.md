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

The `enable_moonep` boolean in
[additional configuration](../configuration/additional_config.md)
defaults to `false`. Set it to `true` to select MoonEP for routed experts.
Keep the same MoonEP settings on all EP ranks.

### Start a server

This single-node example runs a BF16 model on eight devices with data
parallelism of 8, tensor parallelism of 1 and expert parallelism of 8.
Replace the model path with your local checkpoint.

```bash
MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
export MOONEP_TRANSPORT_TYPE=mte
export MOONEP_PLANNING_SOURCE_DEDUPLICATION_ENABLED=0

vllm serve "$MODEL_PATH" \
    --served-model-name moonep-demo \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --data-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --enforce-eager \
    --additional-config '{"enable_moonep": true}'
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

The following environment variables are optional. Set them before
starting the server.

### Communication and prefetch

| Variable | Default | Values and effect |
| --- | --- | --- |
| `MOONEP_TRANSPORT_TYPE` | `mte` | Select `mte` or `udma` for Dispatch, Combine and Prefetch. Planning always uses MTE. |
| `MOONEP_PLANNING_SOURCE_DEDUPLICATION_ENABLED` | `0` | Set to `1` to send a token's activation once when multiple routes share a destination rank. The receiver expands the rows before expert computation. |
| `MOONEP_PREFETCH_SIDE_STREAM_OVERLAP` | `dispatch` | Use `none` for serial prefetch or `dispatch` to overlap with Dispatch. See below to extend the overlap. |
| `MOONEP_CACHED_REDUNDANT_EXPERT_COUNT` | `0` | Nonnegative integer. A positive value caches remote experts across steps. Keep this at `0` for overlap with the first home matrix multiplication. |
| `MOONEP_SHMEM_BOOTSTRAP_TYPE` | `ipport` | Use the data-parallel master address and a port (`ipport`) or exchange a unique ID (`uid`). |
| `MOONEP_SHMEM_BOOTSTRAP_PORT` | `28765` | Choose a free TCP port on the data-parallel master for `ipport`. For multiple nodes, set `--data-parallel-address` to an address reachable from all nodes. |

To overlap prefetch with both Dispatch and the first grouped matrix
multiplication for home experts, set
`MOONEP_PREFETCH_SIDE_STREAM_OVERLAP='dispatch|home_gemm1'`. Quote the
value in the shell and keep `MOONEP_CACHED_REDUNDANT_EXPERT_COUNT=0`.

Planning chooses its synchronization algorithm automatically. To override
the barrier before gathering expert loads, set `MOONEP_PLANNING_LOAD_STATS_BARRIER_MODE`
to `pull` or `push` on every EP rank before startup. The default is `auto`.

### Buffer sizing

Ranks select a common token capacity for each step. For each expert
configuration, smaller capacity tiers reuse the largest tier's SHMEM
allocation. Actual token counts determine how many rows the experts process.

| Variable | Default | Values and effect |
| --- | --- | --- |
| `MOONEP_POOL_TOKEN_CAPACITY_TIERS` | Automatic | Comma-separated positive token counts. The runtime includes the maximum capacity and ignores larger values. |
| `MOONEP_POOL_MAX_TIER_COUNT` | `32` | Integer target for the number of automatically selected tiers. |
| `MOONEP_POOL_MEMORY_BUDGET_MB` | `2048` | Estimated budget in MiB for automatic tier spacing per expert configuration. Total device memory can exceed this estimate. |

## Tuning

- Compare with native EP by setting `enable_moonep` to `false` and keeping
  the model, parallelism, eager mode, input data and concurrency unchanged.
- Test source deduplication when several experts selected by the same token
  run on one remote rank. It reduces repeated transfers but adds planning
  and synchronization work.
- For UDMA with prefetch overlap, the runtime needs a dedicated prefetch
  queue pair. Small MXFP8 scale transfers can still use MTE.
- Each rank reserves one temporary slot per local routed expert. To save
  memory, keep the optional persistent expert cache disabled.
