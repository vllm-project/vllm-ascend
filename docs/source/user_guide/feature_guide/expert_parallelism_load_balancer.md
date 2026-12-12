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

The following table summarizes the code paths supported by MRv2 EPLB. W8A8 is covered by an in-repository model-level regression test that runs on Ascend NPUs (`tests/e2e/pull_request/four_card/test_qwen3_mrv2_eplb.py`). Other enabled formats have not undergone the same level of validation and must be validated with the target model and hardware configuration before production deployment.

| Weight format | MRv2 EPLB | Notes |
| --- | --- | --- |
| BF16 / FP16 | Enabled | Uses the unquantized expert weights and biases. |
| W8A8 / W8A8 Dynamic | Enabled | Uses persistent per-expert weight and scale tensors. |
| W4A8 | Enabled | Uses persistent per-expert weight, scale, and scale-bias tensors. |
| W4A4 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W8A8 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W4A8 MXFP | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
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

MRv2 uses the upstream `EPLBConfig` fields:

| Parameter | Required | Value range | Default | Description |
| --- | --- | --- | --- | --- |
| `window_size` | No | positive integer | `1000` | Number of recent steps used for expert-load recording. |
| `step_interval` | No | positive integer | `3000` | Interval between expert rearrangements. If it exceeds `window_size`, only the last `window_size` steps of metrics are used. |
| `num_redundant_experts` | No | non-negative integer | `0` | Number of redundant physical experts. Must be `0` on A2. `(num_experts + num_redundant_experts)` must be divisible by the expert-parallel size. |
| `use_async` | No | `true` / `false` | `true` | Ascend MRv2 always runs asynchronously. `false` is normalized to `true` with a warning. |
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

#### MRv2 Communicator Selection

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

#### MRv2 Load Collection Phase

`load_collection_phase` is an MRv2 EPLB field under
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
Pipeline parallelism and speculative MoE drafts with EPLB enabled are supported.

#### MRv2 Constraints

MRv2 supports asynchronous EPLB only and normalizes `use_async=false` to
asynchronous movement. It rejects:

- elastic expert parallelism,
- communicators other than Gloo and HIXL,
- weight offload and prefetch: enabling EPLB with `cpu_offload_gb > 0` or
  `offload_group_size > 0` raises a configuration error.

Validate the target model, topology, graph mode, and traffic independently
before production use.

### Configuring Fused MC2 with EPLB

Fused MC2 combines MoE token dispatch, expert computation, and result
combination into a single operator call. With EPLB enabled, set the integer
`enable_fused_mc2` at the top level of `--additional-config` in `vllm serve`.
Dynamic EPLB (online rearrangement) and static EPLB (loading from a snapshot)
use the same parameter. The legacy `VLLM_ASCEND_ENABLE_FUSED_MC2` environment
variable is no longer supported.

- **`0` (default)** — Use regular MoE communication. You can omit this field
  when you only need EPLB.
- **`1`** — Use `dispatch_ffn_combine` to fuse dispatch, expert computation,
  and combination.
- **`2`** — Use MegaMoE to compute the routed experts. If the model has shared
  experts, the shared experts are computed separately.
- **`3`** — Request that MegaMoE compute both routed and shared experts. Check
  the shared-expert conditions below before selecting it.

**Choosing a value by hardware and routed-expert weight**

Routed experts are the experts the model selects for each token, while shared
experts process every token. Look up the actual format of the **routed
experts** in the table. With ModelSlim weights, find the weight entries for
`mlp.experts` (routed experts) and `mlp.shared_experts` (if shared experts
exist) in `quant_model_description.json`. EP is the expert-parallel group
size. Except for W4A4 MXFP, the value is the same for dynamic and static EPLB
within a table row.

| Hardware | Routed-expert weight | How to set it |
| --- | --- | --- |
| Atlas A2 | BF16, W8A8 Dynamic, per-channel W4A8 | Use BF16 inputs and select `2` so MegaMoE computes the routed experts. The number of redundant experts must be `0` on A2. |
| Atlas A2 | FP16 | Select `0` with the default operator package and use regular communication. The number of redundant experts must be `0` on A2. |
| Atlas A3 | BF16, W8A8 Dynamic, per-channel W4A8 | With standard SwiGLU and EP 2–32, select `1` to fuse dispatch, computation, and combination. To compute the routed experts with MegaMoE, use BF16 inputs and select `2`. Before selecting `1` with integer weights, check the local expert count below. |
| Atlas A3 | FP16 | With standard SwiGLU and EP 2–32, select `1` to fuse dispatch, computation, and combination. |
| 950PR/950DT (A5) | W8A8 MXFP, W4A8 MXFP | Select `2` for both dynamic and static EPLB, so MegaMoE computes the routed experts. The framework prepares the W8A8 MXFP weight layout, so no manual conversion is needed. |
| 950PR/950DT (A5) | W4A4 MXFP | **Select `0` for online rearrangement.** **Select `2` when importing a matching static snapshot** so MegaMoE computes the routed experts. Both configurations are shown in the examples below. |

**Using MegaMoE**: install a `cann_ops_transformer` that matches CANN and
provides MegaMoE. The checked operators support EP 2, 4, 8, 16, 32, 48, or 64
on A2/A3. 950PR/950DT uses EP 2–64; select `0` above 64. For models that
already support EPLB, if the routed experts on 950PR/950DT are unquantized
BF16/FP16 or integer W8A8/W4A8, select `0`. If a LoRA adapter targets MoE
routed-expert layers, the current implementation rejects initialization when
EPLB is enabled, so none of the four values applies.

**Consider `3` only when you want to fuse shared experts**. Every participating
process needs the complete shared-expert weights. If TP (tensor-parallel group
size) is greater than 1 and the shared weights are already sharded, add
`"enable_shared_expert_dp":true` to the same JSON. If the shared experts have
their own output gating, carry a bias, or their activation function and
parameters differ from those of the routed experts, the shared experts are
still computed separately.

- On **Atlas A3**, with W8A8 Dynamic or per-channel W4A8 routed experts and
  W8A8 shared experts, first confirm that the matching operator actually
  computes the shared experts. W4A8 routed experts also require the operator to
  accept a mix of INT4 routed weights and INT8 shared weights. Shared-expert
  fusion (`3`) requires CANN 9.3.0 or later: builds earlier than 9.3.0 do not
  accept shared-expert inputs, the framework skips the separate shared-expert
  computation, and the operator then computes only the routed experts, so the
  shared-expert output is lost and the results are incorrect
  (`CANN MegaMoe op does not accept shared-expert knobs` in the runtime log
  indicates this case); select `2` in this situation, or upgrade CANN before
  selecting `3`.
- On **950PR/950DT**, shared experts may be W4A4 MXFP, W8A8 MXFP, or W4A8 MXFP.
  When the two expert types use different formats, first confirm that the
  operator supports this combination of weights and activation precision.
  Select `2` when you cannot confirm it. W4A4 MXFP routed experts still require
  a static snapshot.

**Configuring inside an existing EPLB command**

For example, the following command runs BF16 Qwen3-30B-A3B on Atlas A3, enables
asynchronous EPLB, and uses `1` to fuse dispatch, expert computation, and
combination.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.num_redundant_experts 16 \
  --additional-config '{"enable_fused_mc2":1}'
```

If you already have an `--additional-config`, add `enable_fused_mc2` to the top
level of the existing JSON. Asynchronous EPLB can keep the existing movement
communicator (HIXL/Gloo) and policy (STAIR or upstream `default`).

**Same W4A4 MXFP weights, one line changed per EPLB mode**. For example,
`GLM-5.2-w4a4c8-mxfp4` on 950PR/950DT uses W4A4 MXFP routed experts and W8A8
MXFP shared experts. The following two lines cover the two startup modes, and
both keep `--enable-expert-parallel` and `--enable-eplb`.

- **Online rearrangement**. Add the line below to the asynchronous EPLB command
  to use regular communication. MegaMoE weights currently trigger a
  tensor-dimension error when registering online movement.

```bash
--additional-config '{"enable_fused_mc2":0}'
```

- **Static deployment**. Keep the redundant-expert count, EP size, and matching
  snapshot path from the "Static Deployment Import" example, and replace the
  last line with the following line. MegaMoE computes the routed experts, and
  the shared experts are computed separately.

```bash
--additional-config '{"eplb_config":{"mode":"static","expert_placement_path":"/data/eplb/placement.json"},"enable_fused_mc2":2}'
```

**Cases that change the selected value**

- **Integer weights on A3 with only one physical expert per EP process**.
  Before selecting `1`, compute (number of routed experts per layer + number
  of redundant replicas) ÷ EP. If the result is 1, select `0`. For example,
  `Qwen3-30B-A3B-W8A8` has static `W8A8` attention and `W8A8_DYNAMIC` routed
  experts. With EP 16 and 16 redundant experts, each process has
  `(128 + 16) / 16 = 9` physical experts, so `1` is acceptable. If ModelSlim
  also labels the routed experts as static `W8A8`, the model reports an error
  during loading.
- **Per-layer SwiGLU limits or non-standard activations**. Check the activation
  function and per-layer limits in the text config of `config.json`. If any
  entry in `expert_swiglu_limit_list` of the target or draft model is non-zero,
  select `0`. For example, the last seven layers of Ling-3.0-flash have a limit
  of `4`, and a fused request that passes the pre-check is automatically
  reduced to `0`. MiniMax M3 uses SwiGLU-OAI; explicitly selecting `1`, or
  falling back to that operator because the package is missing, reports a
  configuration error. Unquantized models that rely on the bias of the
  routed-expert linear layer should also select `0`.
- **SiTU activation with routed-expert projection**. For example, the 950DT
  W4A8 MXFP prefill configuration of Kimi K3.1 Pro uses `hidden_act="situ"`.
  To select `2`, the MegaMoE interface must accept both `activation` and
  `activation_params`. A missing parameter makes initialization fail; select
  `0` to keep using EPLB. This model also projects routed inputs to a separate
  dimension (`routed_expert_hidden_size=3584`), so selecting `3` fails at
  startup.
- **Missing operator package or mismatched parallel size**. On A3, requesting
  `2`/`3` without the package usually falls back to the operator for `1` when
  EP is 2–32. Explicitly selecting `1` on A3 with EP greater than 32 uses
  regular communication. The default A2 package lacks the operator for `1`, so
  requesting `2` within the same EP range without the MegaMoE package may fail,
  and A2 rejects `3` at startup. On 950PR/950DT, most models use regular
  communication when the package is missing. When MegaMoE is requested but the
  model size check does not pass, the framework lowers the fusion configuration
  to `0`.
- **Fault scale-down (`scale_down`) required**. Use dynamic EPLB, select `0`,
  set the number of redundant experts greater than zero, and make sure every
  schedulable batch uses regular MC2. On recovery, if fusion is still enabled,
  the scale-down request is rejected.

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
