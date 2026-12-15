# Expert Parallelism Load Balancer (EPLB)

## Feature Introduction

Expert balancing for MoE (Mixture of Experts) models in LLM (Large Language Model) serving is essential for optimal performance.
Dynamically rearranging experts during inference can negatively impact TTFT (Time To First Token) and TPOT (Time Per Output Token), as it requires global synchronization pauses that stall all in-flight requests.
Our solution aims to minimize the impact of these pauses. EPLB feature provides the following benefits:

- Reduced Latency: Dynamically balances expert loads to minimize TTFT and TPOT by distributing workloads evenly across experts.
- Adaptive Scaling: Automatically adjusts to workload fluctuations while maintaining stable performance.

### Usage Scenarios

EPLB is not recommended in the following scenarios because the load-balancing benefit may not offset its runtime overhead:

- P node workloads with input sequences shorter than `1024` tokens.
- D node workloads where the number of experts per die is `> 8` (`> 16` on 950DT Products), or where the per-die load is below `128` tokens.

!!!WARNING

    Meeting the above conditions may lead to performance degradation.
    When there are around 8 experts per die, the EPLB benefit may be comparable to its overhead. Benchmark the actual workload and enable EPLB only after confirming a performance gain.

vLLM Ascend uses the upstream vLLM EPLB controller, configuration, load window,
asynchronous worker, and rearrangement lifecycle. Ascend adds the STAIR policy
(the default policy on Ascend), the HIXL and Gloo movement adapters, and the
`load_collection_phase` extension.

### Constraints and Limitations

#### Models

EPLB applies only to MoE models that support expert parallelism and whose MoE
quantization method exposes a complete expert-weight movement layout. Support
also depends on the selected model runner and hardware generation.

The model-level validation uses Qwen3-30B-A3B W8A8 with asynchronous EPLB. Validate accuracy and performance with the target model, topology, and
traffic before production deployment.

!!!IMPORTANT

    A2 does not support redundant experts. On A2, `num_redundant_experts` must be set to `0`. Examples in this page that use a non-zero `num_redundant_experts` apply only to hardware that supports redundant experts, such as A3 or 950PR&950DT Products.

#### Weight Formats

The following table summarizes the code paths supported by EPLB. W8A8 is covered by an in-repository model-level regression test that runs on Ascend NPUs (`tests/e2e/pull_request/four_card/test_qwen3_mrv2_eplb.py`). Other enabled formats have not undergone the same level of validation and must be validated with the target model and hardware configuration before production deployment.

| Weight format | EPLB | Notes |
| --- | --- | --- |
| BF16 / FP16 | Enabled | Uses the unquantized expert weights and biases. |
| W8A8 / W8A8 Dynamic | Enabled | Uses persistent per-expert weight and scale tensors. |
| W4A8 | Enabled | Uses persistent per-expert weight, scale, and scale-bias tensors. |
| W4A4 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W8A8 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W4A8 MXFP | Enabled | 950PR&950DT Products; moves per-expert MXFP4 weight lists in NZ layout (scales stay ND). |
| FP8 (block-wise) | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
| W4A16 | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
| W4A16 MXFP | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |

"Rejected" means startup fails before serving: the quantization method does not
declare EPLB support (`supports_eplb = False`). This rejection is independent
of hardware generation.

## Feature Usage

### Asynchronous EPLB

Enable expert parallelism and upstream EPLB. Ascend selects the STAIR policy
by default and automatically uses the HIXL communicator when it is available
on every EPLB rank, falling back to Gloo otherwise. Movement is asynchronous
only.

The STAIR defaults do not require tuning; see
[Tuning Suggestions](#tuning-suggestions) for the advanced STAIR parameters.
A minimal production configuration only needs the redundant-expert budget:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.num_redundant_experts 16
```

For short benchmark or accuracy-validation runs where you want quicker load
feedback instead of production stability, shrink the load window and the
rearrangement interval together (for example to `200`). These values
increase rearrangement frequency; do not use them as production defaults:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.window_size 200 \
  --eplb-config.step_interval 200 \
  --eplb-config.num_redundant_experts 16
```

vLLM Ascend uses the upstream `EPLBConfig` fields:

| Parameter | Required | Value range | Default | Description |
| --- | --- | --- | --- | --- |
| `window_size` | No | positive integer | `1000` | Number of recent steps used for expert-load recording. |
| `step_interval` | No | positive integer | `3000` | Interval between expert rearrangements. If it exceeds `window_size`, only the last `window_size` steps of metrics are used. |
| `num_redundant_experts` | No | non-negative integer | `0` | Number of redundant physical experts. Must be `0` on A2. `(num_experts + num_redundant_experts)` must be divisible by the expert-parallel size. |
| `use_async` | No | `true` / `false` | `true` | Ascend always runs EPLB asynchronously. `false` is normalized to `true` with a warning. |
| `policy` | No | `stair`, `default` | `stair` on Ascend | Select `stair` for the Ascend policy or `default` for upstream-policy comparison experiments. |
| `log_balancedness` | No | `true` / `false` | `false` | Log expert balancedness metrics. Incurs extra communication; recommended to leave disabled and only enable it temporarily when debugging. Do not set it in production configuration. |
| `log_balancedness_interval` | No | positive integer | `1` | Interval between balancedness log entries. Only relevant when `log_balancedness` is explicitly enabled for debugging. |
| `communicator` | No | `hixl`, `torch_gloo`, unset | Auto (`None`) on Ascend | Leave unset to use HIXL when available and Gloo otherwise; set `hixl` or `torch_gloo` to select a backend explicitly. |

Every field is optional: the engine starts with the defaults. Why the examples
above deviate from them, and when to do the same:

- `num_redundant_experts`: the default `0` means no redundancy, so EPLB can
  only shuffle whole experts between ranks. For production, budget a small
  hot-expert reserve that keeps `(num_experts + num_redundant_experts)`
  divisible by the expert-parallel size — for example `16` for
  Qwen3-30B-A3B with EP 16, which gives every rank one spare expert slot.
- `window_size` / `step_interval`: keep the `1000` / `3000` defaults in
  production. The `200` / `200` values in the validation example exist only
  to shorten the feedback loop of short benchmark or accuracy runs; they
  increase rearrangement frequency and trade stability for faster response.

These fields may also be passed together as JSON through `--eplb-config`.
Keep upstream fields in `--eplb-config`; Ascend EPLB fields under
`additional_config.eplb_config` are `load_collection_phase`, `mode`,
`expert_placement_path`, and `stair_config`.

Ascend extends the upstream `policy` field without adding a second selector.
For example, use `--eplb-config.policy default` to run the upstream policy;
omit it or set it to `stair` to run STAIR.

### Static Deployment Import

`eplb_config.mode="static"` loads expert weights directly into the physical
slots specified by a `version: 1` placement snapshot JSON during checkpoint
loading, then keeps fixed expert-replica routing without EPLB communicators,
staging buffers, or weight migration. Runtime load recording is skipped by
default and only runs on scheduled logging steps when `log_balancedness=true`
is enabled in `--eplb-config`. `--enable-eplb` is still required because it
controls the router and expert slot allocation.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":16}' \
  --additional-config '{"eplb_config":{"mode":"static","expert_placement_path":"/data/eplb/placement.json"}}'
```

Constraints:

- `expert_placement_path` is required and must point to a `.json` placement
  snapshot with `version: 1`, `ep_size`, `target` (`num_logical_experts`,
  `num_redundant_experts`, `physical_to_logical_map`), and optional `draft`.
- Global rank 0 reads the file, broadcasts it across PP and EP groups, and
  every rank validates `ep_size`, logical/redundant expert counts, and whole-model
  MoE layer counts (slicing layers per PP stage when `pipeline_parallel_size > 1`)
  before loading checkpoint weights.
- A registered MoE draft that enables EPLB is loaded from the `draft` entry of
  the same snapshot.
- `load_collection_phase` may remain set and is ignored in `static` mode.

#### EPLB Communicator Selection

Automatic selection requires the official `hixl` Python package, distributed
with CANN HIXL, on every EPLB rank. The ranks reach a group-wide consensus at
startup; if any rank cannot import the package, the whole group falls back to
`torch_gloo` CPU staging and the decision is logged.

STAIR leaves both per-rank and cross-node migration limits unrestricted by
default (`-1`) so that HIXL can use the available bandwidth. When the
communicator falls back to Gloo automatically, Ascend clamps only the limits
you have not set explicitly to `1` to avoid excessive CPU-staged transfers,
and logs the clamp; explicitly configured values are kept (for example
`cross_node_transfer_limit: 0` still forbids cross-node migrations) with a
warning. Explicitly setting `torch_gloo` or `hixl` also keeps your configured
limits untouched.

HIXL requires the CANN HIXL runtime and working device connectivity on every
EPLB rank. HIXL initialization or runtime failures fail fast instead of
falling back mid-flight, because ranks may disagree on transfer progress.

#### EPLB Load Collection Phase

`load_collection_phase` is an EPLB field under
`additional_config.eplb_config`. It controls which batch phases contribute to
the load window when the STAIR policy is active; it has no effect with
`--eplb-config.policy default`, and it does not disable routing or MoE
computation for non-matching batches.

| Value | Behavior | Typical use |
| --- | --- | --- |
| `all` | Collect load from every batch. This is the default. | General and mixed workloads. |
| `prefill` | Collect only from batches containing at least one prefill request. | Optimize prefill balance and TTFT. |
| `decode` | Collect only from batches containing decode requests and no prefill request. | Optimize decode balance and TPOT. |

Additional rules:

- A value other than `all` requires `--enable-eplb`.
- Phase-filtered collection is not supported with data parallelism
  (`data_parallel_size > 1`) yet. Such deployments force the value back to
  `all` with a startup warning.
- Classification is performed once per batch. A batch containing any prefill
  request is classified entirely as prefill; otherwise it is decode. On
  disaggregated decode nodes, requests that recompute a prompt tail segment
  are not counted as prefill, so such batches are classified as decode.
- A batch that does not match `load_collection_phase` contributes zero load
  but still advances the shared EPLB window. This keeps load-window slots,
  scheduling, and communication aligned across data-parallel ranks.
- If no rank has recorded fresh load since the last rearrangement (for
  example, `prefill` is selected but traffic is pure decode), the next
  rearrangement is skipped instead of running on an empty window.

For example, to collect only prefill load:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-expert-parallel \
  --enable-eplb \
  --additional-config '{"eplb_config":{"load_collection_phase":"prefill"}}'
```

#### Placement Export

Set `eplb_config.expert_placement_path` (for example,
`--additional-config '{"eplb_config":{"expert_placement_path":"/tmp/expert_placement.json"}}'`)
to atomically export the best committed expert placement on global rank 0's
host. Before the first rearrangement, EPLB records the initial placement's
observed per-step peak-to-mean rank-load ratio without writing to disk; before
each subsequent rearrangement, global rank 0 updates the file only when the
active committed placement achieves a strictly lower observed peak-to-mean
ratio (requiring at least two rearrangement intervals in calibration runs).
Pipeline parallelism and speculative MoE drafts with EPLB enabled are supported; the constraints in the section below still apply.

#### EPLB Constraints

vLLM Ascend supports asynchronous EPLB only and normalizes `use_async=false` to
asynchronous movement. It rejects:

- elastic expert parallelism,
- communicators other than Gloo and HIXL,
- weight offload and prefetch: enabling EPLB with `cpu_offload_gb > 0` or
  `offload_group_size > 0` raises a configuration error.

Validate the target model, topology, graph mode, and traffic independently
before production use.

### Configuring Fused MC2 with EPLB

Fused MC2 combines token dispatch, expert computation, and result aggregation in a single operator call. EPLB controls how experts are distributed across devices. You can use both features together. **Enabling EPLB with `--enable-eplb` does not automatically enable CANN MegaMoE.**

To use both features on a model that supports expert parallelism, pass `--enable-expert-parallel` and `--enable-eplb` to `vllm serve`. Set `enable_fused_mc2` to `2` or `3` at the top level of `--additional-config`. If you already use MegaMoE, keep your existing setting. Dynamic EPLB moves experts at runtime. Static EPLB loads a fixed placement from a snapshot. Both use the same Fused MC2 settings.

| `enable_fused_mc2` | Behavior |
| --- | --- |
| `0` (default) | Use standard MoE communication. You can omit this field when using EPLB alone. |
| `1` | Use `dispatch_ffn_combine` to fuse token dispatch, expert computation, and result aggregation. This mode does not request CANN MegaMoE. |
| `2` | Request CANN MegaMoE for routed experts. If the model has shared experts, they run separately. |
| `3` | Request CANN MegaMoE for both routed and shared experts. Shared expert weights, activation, and parallelism must also support fusion. |

#### Supported settings by hardware and weight format

Check the hardware and **routed expert weight format** before setting `enable_fused_mc2` in `--additional-config`. Choose `2` to run routed experts with MegaMoE. To include shared experts, check the column for `3`. Keep the default `0` to use EPLB without fusion.

<table>
  <thead>
    <tr>
      <th scope="col">Hardware</th>
      <th scope="col">Routed expert weights</th>
      <th scope="col" align="center">Fused MC2 <code>1</code></th>
      <th scope="col" align="center">CANN MegaMoE <code>2</code></th>
      <th scope="col" align="center">CANN MegaMoE with shared experts <code>3</code></th>
    </tr>
  </thead>
  <tbody style="background-color: rgba(128, 128, 128, 0.12)">
    <tr>
      <th scope="rowgroup" rowspan="3" style="vertical-align: middle">Atlas A2</th>
      <td>Dynamic W8A8 or per-channel W4A8</td><td align="center">❌</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
    <tr><td>BF16</td><td align="center">❌</td><td align="center">✅</td><td align="center">❌</td></tr>
    <tr><td>FP16</td><td align="center">❌</td><td align="center">❌</td><td align="center">❌</td></tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="3" style="vertical-align: middle">Atlas A3</th>
      <td>Dynamic W8A8 or per-channel W4A8</td><td align="center">✅</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
    <tr><td>BF16</td><td align="center">✅</td><td align="center">✅</td><td align="center">❌</td></tr>
    <tr><td>FP16</td><td align="center">✅</td><td align="center">❌</td><td align="center">❌</td></tr>
  </tbody>
  <tbody style="background-color: rgba(128, 128, 128, 0.12)">
    <tr>
      <th scope="rowgroup" rowspan="2" style="vertical-align: middle">950PR<br>950DT</th>
      <td>Directly loaded MXFP (W8A8, W4A8, or W4A4)</td><td align="center">❌</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
    <tr><td>BF16, FP16, or integer W8A8/W4A8</td><td align="center">❌</td><td align="center">❌</td><td align="center">❌</td></tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="row">Atlas 310P</th>
      <td colspan="4">Model Runner V2 does not support expert parallelism on Atlas 310P. EPLB is unavailable, so none of these modes apply.</td>
    </tr>
  </tbody>
</table>

✅ means supported and ❌ means unsupported. The model, expert parallel (EP) group size, and operator version must also meet the requirements. Modes `2` and `3` require a compatible `cann_ops_transformer` package.

**Additional requirements for mode `3`**

- **Atlas A2 and A3** require W8A8 shared experts. On A2, check that the operator package supports shared expert fusion on A2. With per-channel W4A8 routed experts, the operator must support combining them with W8A8 shared experts.
- **950PR and 950DT** require an operator that supports the combination of MXFP formats used by the routed and shared experts. See the next table for the W4A4 MXFP issue with dynamic EPLB on older builds.

**How do integer and MXFP weights differ?** MXFP is a block-scaled floating-point format. Integer W4A8 and MXFP W4A8 use different weight formats. In this version of vLLM Ascend on 950PR and 950DT, use `0` for integer W4A8. You can use `2` for MXFP W4A8. Changing the setting does not convert the weights. For ModelSlim checkpoints, check the `mlp.experts` entries in `quant_model_description.json` to identify the format.

**Configure redundant experts separately.** EPLB controls `num_redundant_experts` independently of `enable_fused_mc2`.

- **Atlas A2** requires `num_redundant_experts` to be `0` under the EPLB constraints in this guide. This applies with or without MegaMoE.
- **Atlas A3** supports MegaMoE with redundant experts. In a standard MoE deployment, both the routed expert count and the total including redundant experts must be divisible by the EP group size. For example, 128 routed experts and 16 redundant experts satisfy both conditions with an EP group size of 16.

#### When enabling EPLB prevents startup with CANN MegaMoE

The table covers deployments that **run MegaMoE successfully with EPLB off and fail to start when EPLB is enabled**.

Assume `enable_fused_mc2=2` or `3` is set explicitly and MegaMoE works with EPLB off. In the two cases below, enabling EPLB while keeping the rest of the configuration unchanged **causes a startup error and the service exits without falling back**. The framework does not switch from `3` to `2`, to standard Fused MC2 (`1`), or to standard MoE communication (`0`).

Both cases involve weight handling specific to 950PR and 950DT. Atlas A2 and A3 also support MegaMoE. The configurations listed above for A2 and A3 have no known equivalent issue. Atlas 310P does not support this combination.

| Affected configuration | EPLB mode | What happens when you enable EPLB | Workaround |
| --- | --- | --- | --- |
| 950PR or 950DT, block-wise FP8 checkpoint converted to MXFP8 at load time (`fp8_mode="mxfp8"`) | Dynamic and static | MegaMoE can run after conversion with EPLB off. Enabling EPLB triggers a check on the block-wise FP8 loader before conversion. Startup fails with `EPLB is not supported`. | Setting `enable_fused_mc2` to `0` alone does not resolve the error. To use both features, load a supported W8A8 MXFP checkpoint directly. To keep the block-wise FP8 checkpoint, disable EPLB. |
| 950PR or 950DT, W4A4 MXFP on builds without [#25594](https://github.com/vllm-project/vllm-ascend/pull/25594) | Dynamic only | Dynamic EPLB tries to register batched weights that MegaMoE has already released, so startup fails. Static EPLB skips this step. | Upgrade to a build with the fix. Until then, use a matching static EPLB snapshot to keep MegaMoE. To keep dynamic EPLB, set `enable_fused_mc2=0` manually and restart with standard MoE communication. |

Native block-wise FP8 (`fp8_mode="native"`) cannot use CANN MegaMoE even with EPLB off, so the first row does not apply.

#### Configuration example

Dynamic and static EPLB use the same Fused MC2 setting. To run routed experts with MegaMoE, add the following option to a `vllm serve` command that already enables EPLB.

```bash
--additional-config '{"enable_fused_mc2":2}'
```

If the command already includes `--additional-config`, add or update `enable_fused_mc2` at the top level of the existing JSON object. Preserve other fields such as `eplb_config`. If the model and operator support shared expert fusion, you can change `2` to `3`.

#### General configuration checks

If MegaMoE is unavailable even with EPLB off, check the following requirements.

- **Model and operator compatibility.** MegaMoE requires an EP group size from 2 to 64 that divides the routed expert count evenly. Per-layer SwiGLU limits can disable fusion. SiTU requires an operator interface that accepts the corresponding activation parameters.
- **Shared experts in mode `3`.** Extra output gates, biases, incompatible activations, or sharded shared expert weights can prevent fusion. If TP is greater than 1 and the shared expert weights are sharded, set `enable_shared_expert_dp=true` when appropriate for the model. Routed experts may still use MegaMoE when shared experts run separately. Latent MoE models cannot use `3`.
- **Communication and other features.** The setting `mc2_comm_alg="hierarchy"` is incompatible with nonzero fusion modes. Enabling fusion disables `multistream_overlap_shared_expert`. If routed experts use LoRA, disable both EPLB and fusion.
- **Standard Fused MC2** (mode `1`) uses a different operator from MegaMoE. On Atlas A3, it requires an EP group size from 2 to 32. It does not support the SwiGLU-OAI activation used by MiniMax M3. Running mode `1` does not verify that MegaMoE works.
- **Fault-tolerant scale-down** (`scale_down`) has additional hardware and communication requirements. The 950 series does not support scale-down. On supported platforms, enable EPLB and set the redundant expert count above zero. All batches must use a supported communication path, and warmup must initialize the MegaMoE buffer.

See [Additional Configuration](../configuration/additional_config.md) for other settings.

## Performance Ceiling Analysis (enable_force_eplb)

`enable_force_eplb` replaces real MoE routing with deterministic synthetic
expert IDs. Its default target of `1.0` retains round-robin routing for an
ideal-balance baseline. Set `force_eplb_peak_to_mean` above `1.0` to send a
larger share of routed assignments to EP rank 0 and spread the rest across the
other ranks.

```bash
vllm serve MODEL --enable-expert-parallel --tensor-parallel-size 8 \
  --additional-config '{"enable_force_eplb": true, "force_eplb_peak_to_mean": 1.5}'
```

For each MoE layer and step, sum received token-to-expert assignments per EP
rank and divide the largest rank count by the mean across all EP ranks,
including ranks with zero assignments. With EP 8 and 640 total assignments, a
target of `1.5` means aiming for 120 assignments on the hot rank versus a
mean of 80. Count assignments that reach the kernel after any padding masks.
Integer quotas and small or uneven batches can make the observed ratio differ
from the target.

The number of logical experts must be divisible by the EP size. A target
above `1.0` requires fixed linear expert placement with EPLB and mixed
placement disabled. Each token must select distinct experts, so the largest
target is `EP_SIZE * min(TOP_K, EXPERTS_PER_RANK) / TOP_K`. With fused MC2
and an explicit `mega_moe_max_tokens`, size the receive capacity for the hot
rank.

Sweep the target with the same model, EP topology, prompts, concurrency, and
graph mode. Compare throughput, TTFT, and TPOT against the `1.0` baseline.

!!!WARNING

    Synthetic routes invalidate model outputs for accuracy evaluation.
    Use this mode only for performance testing.

## Tuning Suggestions

The default STAIR policy already covers general workloads; change the
advanced parameters below only after measuring a specific need. They live
under `additional_config.eplb_config.stair_config`. Numeric fields must not
be booleans, and each field is range checked at startup.

| Parameter | Default | Range | Description |
| --- | --- | --- | --- |
| `load_window_bins` | `64` | 2–256 | Maximum chronological bins used to compress the upstream EPLB load window. |
| `load_risk_quantile` | `0.75` | (0.5, 1.0) exclusive | One-sided standard-normal quantile converted to a z-score for mean-plus-deviation expert and rank risk. |
| `relative_balance_threshold` | `0.95` | (0, 1] | Rebalance when current balance divided by the last committed balance is at or below this value. |
| `absolute_balance_threshold` | `0.90` | (0, 1] | Rebalance when current balance is at or below this value. |
| `rank_transfer_limit` | `-1` | -1 or positive | Maximum outgoing and incoming expert transfers for each rank in one layer plan. `-1` removes the limit. |
| `cross_node_transfer_limit` | `-1` | -1 or non-negative | Maximum outgoing and incoming cross-node expert transfers for each node in one layer plan. `-1` removes the limit; `0` disables cross-node transfers. |
| `replica_search_num_stages` | `4` | 1–8 | Number of risk-ordered expert groups handled by the FlashTree-style replica search. |
| `replica_search_radius` | `8` | 0–32 | Maximum distance from the greedy extra-replica budget explored at each search stage. |
| `replica_search_beam_size` | `64` | 1–128 | Maximum unique replica-count candidates kept after each search stage. |
| `placement_search_backtrack_limit` | `32` | 0–64 | Maximum feasible-branch reversals while constrained LPT places one candidate. `0` disables them. |

Example:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-expert-parallel \
  --enable-eplb \
  --additional-config '{"eplb_config":{"stair_config":{"rank_transfer_limit":2,"cross_node_transfer_limit":0}}}'
```

Balance is the reciprocal of the mean max-to-average rank-load ratio; STAIR
rebalances a layer only when the hysteresis gates above fire, so lowering
`step_interval` alone does not force continuous movement.

## Critical Considerations

1. Parameter Tuning:
    - Tune `window_size` and `step_interval` against the target workload.
    - `num_redundant_experts` must make `(num_experts +
      num_redundant_experts)` divisible by the expert-parallel size.

2. Hardware Requirements:
    - Ensure that all NPUs have identical memory capacity and compute capabilities.
    - Network bandwidth must support expert redistribution traffic (≥ 10 Gbit/s recommended).
    - shm needs to be mounted for container.

3. Monitoring & Validation:
    - Temporarily enable `--eplb-config.log_balancedness true` to log
      `EPLB step: ... balancedness=...` per window sample, and check
      `Ascend async EPLB cycle committed` lines for the per-cycle movement
      summary (`mean ... -> ...`, changed layers, transfer counts).
    - Use vLLM monitor to detect imbalances during runtime.
    - Always verify expert map JSON structure before loading (validate with jq or similar tools).
