# Expert Parallelism Load Balancer (EPLB)

This document introduces the Expert Parallelism Load Balancer (EPLB) feature for MoE models in LLM serving, covering when and when not to enable EPLB, how many redundant experts to configure, the EPLB parameters and constraints, and the performance ceiling analysis, and is intended for users deploying MoE models with expert parallelism on Ascend NPUs.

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
(the default policy on Ascend), the opt-in DeepInfer policy, the HIXL and Gloo movement adapters, and the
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

#### When enabling EPLB prevents startup

In the following two cases on 950PR and 950DT, CANN MegaMoE works with EPLB off. With the same model, weights, and parallel configuration, enabling EPLB **causes a startup error and the service exits without falling back to another mode**.

| Affected configuration | EPLB mode | Why startup fails | Workaround |
| --- | --- | --- | --- |
| Block-wise FP8 checkpoint converted to MXFP8 at load time (`fp8_mode="mxfp8"`) | Dynamic and static | The framework checks the block-wise FP8 loader before conversion and raises `EPLB is not supported`. | To use both features, load an EPLB-compatible W8A8 MXFP checkpoint directly. To keep the original checkpoint, disable EPLB. Setting `enable_fused_mc2=0` alone does not resolve the error. |
| W4A4 MXFP on builds without [#25573](https://github.com/vllm-project/vllm-ascend/pull/25573) | Dynamic only | Dynamic EPLB tries to register batched weights for expert migration after CANN MegaMoE has released them. Static EPLB skips this step. | Upgrade to a build with the fix. Until then, use a matching static snapshot to keep CANN MegaMoE or manually set `enable_fused_mc2=0` to keep dynamic EPLB. |

The first row applies only to block-wise FP8 converted at load time. Native block-wise FP8 (`fp8_mode="native"`) cannot use CANN MegaMoE even with EPLB off.

#### CANN MegaMoE settings you can keep

The table lists common configurations you can use with EPLB. For W4A4 MXFP with dynamic EPLB, first check that your build includes the fix in the table above.

<table>
  <thead>
    <tr>
      <th scope="col">Hardware</th>
      <th scope="col">Routed expert weights</th>
      <th scope="col" align="center">CANN MegaMoE <code>2</code></th>
      <th scope="col" align="center">CANN MegaMoE with shared experts <code>3</code></th>
    </tr>
  </thead>
  <tbody style="background-color: rgba(128, 128, 128, 0.12)">
    <tr>
      <th scope="rowgroup" rowspan="2" style="vertical-align: middle">Atlas A2</th>
      <td>Dynamic W8A8 or per-channel W4A8</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
    <tr><td>BF16</td><td align="center">✅</td><td align="center">❌</td></tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="2" style="vertical-align: middle">Atlas A3</th>
      <td>Dynamic W8A8 or per-channel W4A8</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
    <tr><td>BF16</td><td align="center">✅</td><td align="center">❌</td></tr>
  </tbody>
  <tbody style="background-color: rgba(128, 128, 128, 0.12)">
    <tr>
      <th scope="row" style="vertical-align: middle">950PR<br>950DT</th>
      <td>Directly loaded MXFP (W8A8, W4A8, or W4A4)</td><td align="center">✅</td><td align="center">Conditional</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="row">Atlas 310P</th>
      <td colspan="3">Model Runner V2 does not support expert parallelism on Atlas 310P, so EPLB is unavailable.</td>
    </tr>
  </tbody>
</table>

✅ means you can keep the setting. ❌ means that the weight format does not support this mode. Conditional support requires an operator that supports the combination of routed and shared expert weights. A2 and A3 require W8A8 shared experts. On A2, the operator package must support shared expert fusion on that platform.

MXFP is a block-scaled floating-point format that differs from integer formats of the same bit width.

**Configure redundant experts separately in EPLB.** On Atlas A2, set `num_redundant_experts` to `0`. Atlas A3 supports redundant experts. In a standard MoE deployment, both the routed expert count and the total including redundant experts must be divisible by the expert parallel group size.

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

vllm-ascend uses the upstream `EPLBConfig` fields:

| Parameter | Required | Value range | Default | Description |
| --- | --- | --- | --- | --- |
| `window_size` | No | positive integer | `1000` | Number of recent steps used for expert-load recording. |
| `step_interval` | No | positive integer | `3000` | Interval between expert rearrangements. If it exceeds `window_size`, only the last `window_size` steps of metrics are used. |
| `num_redundant_experts` | No | non-negative integer | `0` | Number of redundant physical experts. Must be `0` on A2. `(num_experts + num_redundant_experts)` must be divisible by the expert-parallel size. |
| `use_async` | No | `true` / `false` | `true` | Ascend always runs EPLB asynchronously. `false` is normalized to `true` with a warning. |
| `policy` | No | `stair`, `default`, `deepinfer` | `stair` on Ascend | Select STAIR, the upstream policy, or the opt-in DeepInfer temporal-peak policy. |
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

### DeepInfer Temporal-Peak Policy

`--eplb-config.policy deepinfer` adapts the replica allocation and placement
objectives from [DeepInfer](https://github.com/deepseek-ai/DeepInfer), pinned
to source revision `cdd32f0ce5827ccdb817745d961d27c5353ec61e`.
For every recorded step, it estimates the busiest EP rank's routed-expert
load, then seeks to reduce the sum of these peaks across the window. This
retains information lost when alternating expert hot spots cancel in a
window average. There is no guarantee that a lower predicted cost improves
latency on unseen traffic.

The planner allocates the configured replica budget, places those copies,
and keeps the current layer mapping unless the predicted cost strictly
improves. Matching slots within a rank are preserved to avoid local copies.
Logical top-k expert IDs and routing weights remain unchanged; existing
Ascend replica routing, asynchronous weight movement and map commits perform
the deployment. This is **not** `enable_force_eplb`, which changes routing
for diagnostic experiments. Disable forced balancing when evaluating it.

Example additions to an existing A3 EP32 deployment, assuming the model's
logical expert count is divisible by 32:

```bash
--enable-eplb \
--eplb-config '{"policy":"deepinfer","use_async":true,"window_size":64,"step_interval":200,"num_redundant_experts":32}' \
--additional-config '{"enable_force_eplb":false,"eplb_config":{"load_collection_phase":"prefill"}}'
```

Merge the additional-config fields into the existing configuration. For a
dedicated D service use `load_collection_phase="decode"`. For EP64, use a
replica budget compatible with EP64; for example, 64 spare experts give one
extra physical slot per rank if the logical expert count is divisible by
64. Extra weights and EPLB buffers consume HBM, so check memory headroom.

This implementation requires the current release's Ascend MRV2 async EPLB
runtime and a matched vLLM version. It is not a standalone planner patch for
older nightly images that lack that runtime. It adds Python/NumPy code only;
there is no DeepInfer, TileLang or ACLSHMEM installation requirement and no
new compiled operator.

Operational limits:

- Planning runs on CPU in the existing async worker. It keeps individual
  step samples rather than STAIR's compressed search bins. Larger windows
  increase the existing snapshot reduction/copy payload and CPU work. The
  `64` / `200` example is a validation starting point, not a measured optimum.
- Placement is global and topology agnostic, matching the imported objective.
  `stair_config` binning, hysteresis and transfer budgets do not apply. Weight
  movement can outweigh compute savings, particularly with Gloo CPU staging.
- The objective assumes even routing across each expert's replicas. It
  cannot balance attention/indexer work, request lengths or DP scheduling.

Before deployment, compare EPLB disabled, STAIR and DeepInfer on the same
real-router workload with forced balancing disabled in all three runs. Keep
the replica budget equal for the two EPLB policies. Check generated-answer
accuracy, committed EPLB cycles, per-rank expert load, MoE time, movement
overhead, TTFT, TPOT, throughput and peak HBM. Warm up past a completed
rearrangement before collecting steady-state profiles. The four-card
`test_qwen3_mrv2_eplb.py` regression covers both policies' correctness and
async commits; DeepSeek-V4.1, PCP, MegaMoE and speculative decoding still
require validation together on the intended hardware and topology.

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

Automatic selection requires the same HIXL binding class on every EPLB rank:
each rank resolves either the official `hixl` Python package distributed with
CANN HIXL or vllm_ascend's ctypes binding, which drives the local toolkit
libraries directly (`libcann_hixl.so`, for CANN distributions that ship the
library without the package). The ranks reach a group-wide consensus at
startup; if any rank has no usable HIXL binding, or the binding classes
differ between ranks, the whole group falls back to `torch_gloo` CPU staging
and the decision is logged.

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

vllm-ascend supports asynchronous EPLB only and normalizes `use_async=false` to
asynchronous movement. It rejects:

- elastic expert parallelism.
- communicators other than Gloo and HIXL.
- weight offload and prefetch: enabling EPLB with `cpu_offload_gb > 0` or
  `offload_group_size > 0` raises a configuration error.

Validate the target model, topology, graph mode, and traffic independently
before production use.

### Configuring Fused MC2 with EPLB

**Adding `--enable-eplb` alone does not enable CANN MegaMoE.** If your service already uses CANN MegaMoE, you can usually keep the existing `enable_fused_mc2` setting when you enable EPLB. Mode `2` runs routed experts with CANN MegaMoE and computes shared experts separately. Mode `3` requests fusion of shared experts into the same operation.

#### Configuration example

Dynamic and static EPLB use the same Fused MC2 setting. To run routed experts with CANN MegaMoE, add the following option to a `vllm serve` command that already includes `--enable-expert-parallel` and `--enable-eplb`.

```bash
--additional-config '{"enable_fused_mc2":2}'
```

If the command already includes `--additional-config`, add or update `enable_fused_mc2` at the top level of the existing JSON object and preserve the other fields. For general settings, see [Additional Configuration](../configuration/additional_config.md).

## Performance Ceiling Analysis (enable_force_eplb)

`enable_force_eplb` is an analysis-only switch that forces a deterministic
round-robin expert routing instead of the real MoE router output. It gives every
expert-parallel rank a synthetic, perfectly balanced token distribution, so you can
measure the performance upper bound (ceiling) of the expert-parallel / EPLB path
under ideal load balance.

!!!WARNING

    `enable_force_eplb` replaces the real routing result, so model results and
    **accuracy are invalid**. It is **not for production** and must not be used for
    correctness or accuracy validation.

- Enable it through `additional_config`: `--additional-config '{"enable_force_eplb": true}'`.
- It requires expert parallelism and a MoE model; `num_logical_experts` must be divisible by the expert-parallel size.
- See [`enable_force_eplb`](../configuration/additional_config.md) for the full parameter reference.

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
