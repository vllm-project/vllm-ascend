# Expert Parallelism Load Balancer (EPLB)

This document introduces the Expert Parallelism Load Balancer (EPLB) feature for MoE models in LLM serving, covering when and when not to enable EPLB, how many redundant experts to configure, the EPLB parameters and constraints, and the performance ceiling analysis, and is intended for users deploying MoE models with expert parallelism on Ascend NPUs.

## Feature Introduction

Expert balancing for MoE (Mixture of Experts) models in LLM (Large Language Model) serving is essential for optimal performance.
Dynamically rearranging experts during inference can negatively impact TTFT (Time To First Token) and TPOT (Time Per Output Token), as it requires global synchronization pauses that stall all in-flight requests.
Our solution aims to minimize the impact of these pauses. EPLB feature provides the following benefits:

- Reduced Latency: Dynamically balances expert loads to minimize TTFT and TPOT by distributing workloads evenly across experts.
- Adaptive Scaling: Automatically adjusts to workload fluctuations while maintaining stable performance.

### Usage Scenarios

Use the guidelines below to decide **whether to enable EPLB** for your deployment and **how many redundant experts (`num_redundant_experts`)** to configure.

#### When to Enable EPLB

Enable EPLB when expert routing is skewed across EP ranks and per-die MoE load is high enough that reducing straggler rank latency yields a net end-to-end speedup (the hottest rank is compute-bound or communication-bound rather than weight-load bound):

- **High-load Prefill (P) nodes**: large uncached prefill batches whose effective per-die token load `B_loc` clearly exceeds `B_loc,crit` (see the threshold formula below). As a quick rule of thumb for typical 256-expert Top-8 deployments:
    - Narrow EP (~32 experts per die, e.g., `EP = 8`): `>= 1024` uncached input tokens per die per step.
    - Wide EP (~8 experts per die, e.g., `EP = 32`): `>= 100–430` uncached input tokens per die per step (depending on hardware, quantization format, and routing skew `rho_0`).
- **High-load wide-EP Decode (D) nodes**: few experts per die (`<= 8`, or `<= 16` on 950DT Products) with high per-die token load (`>= 128` effective tokens per die per step, factoring in speculative decoding verification length) and `B_loc` clearly above `B_loc,crit`.
- **Cross-node EP over lower-bandwidth fabrics (such as RoCE)**: all-to-all Incast congestion on the hottest rank can become the bottleneck before the compute roof is reached, so EPLB can deliver a net gain even below the compute-only `B_loc,crit` estimate below.

#### When Not to Enable EPLB

Leave EPLB disabled in the following scenarios, where balancing tokens cannot reduce step latency or the extra weight footprint of redundant experts hurts overall throughput:

- **Low-load, memory-bound workloads (`B_loc < B_loc,crit`)**: step latency is bounded by HBM weight loading rather than compute, so redistributing tokens does not speed up the hottest rank (and configuring `num_redundant_experts > 0` adds extra HBM weight reads on every step, even in `mode="static"`). As a quick rule of thumb for typical 256-expert Top-8 deployments:
    - **P nodes**: `< 1024` uncached input tokens per die under narrow EP (~32 experts per die, e.g., `EP = 8`), or `< 100–430` tokens per die under wide EP (~8 experts per die, e.g., `EP = 32`).
    - **D nodes**: `> 8` experts per die (`> 16` on 950DT Products), or `< 128` effective tokens per die per step.
- **HBM-constrained long-context workloads**: reserving redundant expert slots consumes extra HBM across all MoE layers; if that reduces KV-cache capacity enough to cap concurrency (`B_loc`), keep `num_redundant_experts = 0` or leave EPLB disabled.
- **Nearly balanced workloads (`rho_0` close to `1.0`)**: when rank-level routing skew is negligible, there is little straggler latency left to recover.

#### Estimating the Break-Even Threshold (B_loc,crit)

Define `B_loc` as the **effective tokens entering MoE per die per step**:

- **Prefill (P node)**: uncached input tokens per die per step (excluding Prefix Cache hits; per chunk when chunked prefill is enabled).
- **Decode (D node)**: per-die request concurrency multiplied by speculative verification length (for example, `concurrency * 2` with MTP-1; equals concurrency without speculative decoding).

On high-bandwidth scale-up interconnects (compute-wall dominated), EPLB breaks even approximately when `B_loc` exceeds:

```text
B_loc,crit = (E / EP + r) * M_ridge / (rho_0 * k)
```

Treat `B_loc,crit` as an approximate break-even boundary rather than a sharp cutoff, because `M_ridge` is a reference estimate, real hardware transitions smoothly between memory-bound and compute-bound regimes, and dynamic EPLB adds minor load-recording and migration overhead:

- **Clearly above `B_loc,crit` (`B_loc > B_loc,crit`)**: enable EPLB.
- **Near `B_loc,crit` (borderline zone)**: start with `num_redundant_experts = 0` or benchmark your actual workload to confirm a net end-to-end gain before enabling redundant experts.
- **Clearly below `B_loc,crit` (`B_loc < B_loc,crit`)**: leave EPLB disabled (especially `num_redundant_experts > 0`).

- `E`: total routed experts per MoE layer; `k`: active routed experts per token (`top_k`).
- `EP`: expert parallel size (`E_loc = E / EP` is the base number of experts per die); `r`: redundant expert slots added per die (`num_redundant_experts / EP`, non-negative integer).
- `rho_0`: pre-EPLB **rank-level** peak-to-mean token load ratio (`max_rank_tokens / mean_rank_tokens >= 1`). Measure it on your target workload with `--enable-eplb` (keeping `num_redundant_experts=0`) in either of two ways:
    - Enable `--eplb-config.log_balancedness true`, and average `rho_0 = 1 / balancedness` across steady-traffic steps **before the first rearrangement** (roughly the first `step_interval / 4` steps by default, or with `step_interval` temporarily raised; each log line already aggregates all MoE layers).
    - Set `additional_config.eplb_config.expert_placement_path` and read the `initial EPLB baseline peak_to_mean_ratio` logged before the first rearrangement (see the Placement Export section below).
- `M_ridge`: single-expert compute-to-bandwidth ridge point (`tokens / expert`), approximated by `P_eff * b_w / (2 * B_eff)`, where `P_eff` is the effective per-die MoE compute throughput for that format (`FLOP/s`), `B_eff` is the effective per-die HBM bandwidth (`bytes/s`), `b_w` is the average bytes per weight parameter (including block-scale overhead for MXFP), and `2` comes from `1 MAC = 2 FLOPs`. Approximate reference values under typical effective MoE GEMM and HBM utilization:

| Hardware (per die) | `W4A8` (INT) | `W8A8` (INT) | `W4A4 MXFP` | `W4A8 MXFP` | `W8A8 MXFP` | `BF16` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atlas A3** | ~134 | ~268 | — | — | — | ~258 |
| **950DT Products** | ~70 | ~139 | ~148 | ~74 | ~143 | ~136 |
| **950PR Products** | ~170 | ~339 | ~384 | ~180 | ~349 | ~325 |

#### Choosing the Number of Redundant Experts (num_redundant_experts)

`(E + num_redundant_experts)` must be divisible by `EP`. In a standard MoE deployment where `E` is divisible by `EP`, set `num_redundant_experts = r * EP` to add `r` redundant physical expert slots to every die (adding `r / E_loc` extra routed-MoE weight memory and per-step HBM weight-read traffic per die). Choose `r` according to your hardware, workload headroom, and routing skew:

- **`num_redundant_experts = 0` (`r = 0`, zero-redundancy placement)**:
    - **Required on Atlas A2** (redundant experts are not supported).
    - Recommended on Atlas A3 / 950DT / 950PR when `B_loc` is close to `B_loc,crit` or when HBM/KV-cache headroom is tight.
    - Permutes whole experts across ranks with zero extra weight memory and zero extra HBM weight-read traffic; helps when multiple hot experts collide on the same rank, though it cannot split a single hot expert across ranks.
- **`num_redundant_experts = EP` (`r = 1`, 1 redundant slot per die — recommended starting point)**:
    - Default production recommendation on hardware that supports redundant experts (for example, `16` for `EP = 16`, `32` for `EP = 32`).
    - Replicates the hottest experts across ranks so single-expert hotspots can be split, capturing most of the achievable load-balance speedup while keeping extra routed-MoE weight memory and HBM weight-read cost small (`1 / E_loc`).
- **`num_redundant_experts = 2 * EP` (`r = 2`, 2 redundant slots per die — severe skew with ample headroom only)**:
    - Increase `r` beyond `1` only when all three conditions hold:
        1. Post-EPLB load with `r = 1` still shows noticeable imbalance (for example, `balancedness` stays well below `0.90` under `--eplb-config.log_balancedness true`).
        2. The workload stays compute-bound with the extra slots: both `B_loc > B_loc,crit` and `r <= (B_loc * k) / M_ridge - E / EP` (if `(B_loc * k) / M_ridge - E / EP < 2`, stay at `r = 1` or `r = 0` so balanced ranks do not become weight-load bound again).
        3. HBM has enough spare capacity that adding `r / E_loc` more routed-MoE weights per die across all MoE layers does not shrink KV-cache capacity enough to cap concurrency.
- **Avoid `r > 2` in typical deployments**: load-balance gains diminish rapidly beyond 1–2 redundant slots per die, while HBM capacity usage and per-step weight-read overhead grow linearly with `r` (only consider higher `r` if profiling confirms severe skew on a high-load workload with ample spare HBM).

!!!WARNING

    `rho_0` varies widely across models, routing schemes, and traffic distributions.
    When `B_loc` is close to `B_loc,crit` (for example around 8 experts per die), benchmark your actual workload—or sweep synthetic skew via `enable_force_eplb` in the Performance Ceiling Analysis section below—and enable EPLB only after confirming an end-to-end gain.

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
| Block-wise FP8 (`fp8_mode: "mxfp8"`) | Conditional | On Ascend 950, EPLB moves the converted MXFP8 expert weights in NZ format and the scales in ND format. Each expert reduction dimension must contain an even number of complete MX groups. |
| W8A8 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W4A8 MXFP | Enabled | 950PR&950DT Products; moves per-expert MXFP4 weight lists in NZ layout (scales stay ND). |
| Block-wise FP8 (`fp8_mode: "native"`) | Rejected | Native block-wise FP8 is incompatible with EPLB and CANN MegaMoE. Use `fp8_mode: "mxfp8"` for EPLB. |
| W4A16 | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
| W4A16 MXFP | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |

"Rejected" means startup fails before serving: the quantization method does not
declare EPLB support (`supports_eplb = False`). This rejection is independent
of hardware generation.

#### When enabling EPLB prevents startup

On 950PR and 950DT, check the following weight constraints before enabling EPLB.

| Affected configuration | EPLB mode | Why startup fails | Workaround |
| --- | --- | --- | --- |
| Block-wise FP8 converted to MXFP8 with incomplete or unpaired MX groups | Dynamic and static | EPLB requires paired scales and cannot fall back to BF16. | Choose a parallel layout where each rank's `w13` and `w2` reduction dimensions are multiples of twice the MX group size (64 elements for groups of 32). |
| W4A4 MXFP on builds without [#25594](https://github.com/vllm-project/vllm-ascend/pull/25594) | Dynamic only | Dynamic EPLB tries to register batched weights for expert migration after CANN MegaMoE has released them. Static EPLB skips this step. | Upgrade to a build with the fix. Until then, use a matching static snapshot to keep CANN MegaMoE or manually set `enable_fused_mc2=0` to keep dynamic EPLB. |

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
      <td>Directly loaded MXFP (W8A8, W4A8, or W4A4) or block-wise FP8 converted to MXFP8 with paired scales</td><td align="center">✅</td><td align="center">Conditional</td>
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
- `window_size` / `step_interval`: the upstream defaults (`1000` / `3000`) are
  suited only for PD-colocated deployments. For PD-disaggregated deployments,
  tune both parameters according to
  [Load Window and Rearrangement Interval](#load-window-and-rearrangement-interval).
  The `200` / `200` values in the validation example exist only to shorten the
  feedback loop of short benchmark or accuracy runs; they increase
  rearrangement frequency and trade stability for faster response.

These fields may also be passed together as JSON through `--eplb-config`.
Keep upstream fields in `--eplb-config`; Ascend EPLB fields under
`additional_config.eplb_config` are `load_collection_phase`, `mode`,
`expert_placement_path`, and `stair_config`.

Ascend extends the upstream `policy` field without adding a second selector.
For example, use `--eplb-config.policy default` to run the upstream policy;
omit it or set it to `stair` to run STAIR.

### Online cross-layer placement

For Model Runner V2, add these options to an expert-parallel deployment with
checkpoint weights and compatible W4A8 or W8A8 operator lists.

```bash
--enforce-eager --enable-expert-parallel --enable-eplb \
--eplb-config '{"policy":"stair","communicator":"torch_gloo"}' \
--additional-config '{"eplb_config":{"mode":"cross_layer"}}'
```

For full decode graph replay, replace `--enforce-eager` with
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
Before graph capture, each rank binds each layer to a fixed shared slot.
With a restored joint plan, active replicas use distinct addresses on each
rank. Other layers use their layer index modulo the live slot count. Only one layer may activate each slot on that
rank. The planner accounts for this restriction when choosing the budget and
the donor. Weight transfers update the captured tensors in place. In addition
to the receive buffer, graph mode reserves a rollback buffer per rank.
Eager and graph deployments keep separate calibration results.

Do not specify a replica count or a placement file. This mode requires a single
pipeline stage, fixed EP membership, and no speculative decoding or mixed
placement. It leaves the default dynamic and static modes unchanged.

On a cold start, each rank reserves one live replica slot across all MoE layers
plus a staging buffer before KV profiling. Graph mode also reserves a
rollback buffer. Each layer can use at most one
extra slot on a given rank. Unused suffixes reference existing weights and
receive no tokens. Primary partitions stay equal.

To calibrate, send representative requests after startup. The first two
nonempty global load windows provide the samples. By default, the planner scores placements
from each window on the other, discards sizes that regress against one slot
in either direction, and takes the smallest size within 1% of the best
worst-case sum of layer peaks. This estimate assumes equal traffic across
copies. It does not predict latency. The search considers one replica per
distinct layer, bounded by the rounded-up layer count per EP rank.

Rank zero writes a configuration fingerprint and slot count under
`$VLLM_CACHE_ROOT/vllm_ascend/cross_layer/`. Keep the cache across restarts
and separate cache roots for services with different traffic. The next
matching startup broadcasts the count before KV profiling. Missing or invalid
entries use one slot. If any rank runs out of memory allocating optional
slots, all ranks revert to one. A running service keeps its pool size fixed
and updates the assignment. Short runs with fewer than two nonempty windows
do not update the cache.

Each update uses STAIR's global load samples. The planner estimates the
reduction in peak rank load assuming equal traffic across copies. It charges
for retiring a replica and can replace a cold expert in the same layer.
A move needs a net improvement above 1% of the target layer's peak.
On the first useful update, ranks can fill empty slots in parallel. Each
rank can send or receive once and each layer can gain at most one copy in
that update. The group commits or rolls back the entire batch. By default, later
intervals move at most one replica and keep primary experts in place.

To allow online exchanges of primary experts, replace the additional
configuration in the example with the following option.

```bash
--additional-config '{"eplb_config":{"mode":"cross_layer","allow_primary_migration":true}}'
```

Enabling primary migration also enables joint calibration. On the first run,
rank zero uses STAIR time bins to test zero through EP-size extra copies per
layer. It scores each candidate on the opposite window. Across all layers,
it chooses the fewest copies within 1% of the minimum estimated peak-load
sum, then spreads them across ranks. The planner reserves room for receivers
before placing primaries. The calibration step takes additional CPU time
and saves the complete assignment under a separate cache key.

On the next matching startup, the checkpoint loader places the primaries.
The controller installs the calibrated replicas before capture. If any rank
cannot grow the pool, all ranks keep their loaded primaries and fall back
to a single live slot per rank. A restored plan remains the startup layout
until its cache entry is removed. Use a fresh cache root when changing the
workload. Online changes affect only the running service.

During serving, the planner compares replica moves with
same-layer exchanges of primary experts. It ranks candidates by predicted
peak reduction per transferred expert. An exchange costs two transfers.
Ties favor a replica. Independent moves can share an interval when they
use disjoint ranks and layers, including layers that give up a replica.
Each rank still needs only one receive buffer.

A smaller load window can favor a layout that hurts a recent large prefill.
The planner keeps the large window as a reference and rejects changes
that raise any affected layer's predicted peak by more than 1% against that
reference. A comparable window (at least 99% of the reference volume) or
enough cumulative routed tokens refreshes it. This uses the collected loads
and requires no phase labels.

Gloo transfers run on a background worker while inference continues with
the previous mapping. Each rank polls for readiness between forwards,
including dummy steps. The foreground still plans, votes and publishes.
A rejected publication restores the previous weights and routes on every
rank. A broken process group requires a restart. Eager execution with
primary migration reserves an additional expert-sized rollback buffer
per rank. Graph execution reuses the existing rollback buffer.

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

### Load Window and Rearrangement Interval

The upstream defaults (`window_size = 1000`, `step_interval = 3000`) apply only
to **PD-colocated** deployments. In **PD-disaggregated** deployments, prefill
and decode nodes have very different step latencies and batch characteristics,
so tune `window_size` and `step_interval` separately using the following
guidelines:

- **Set `window_size` to an integer multiple of STAIR's `load_window_bins`
  (default `64`)**: STAIR compresses the `window_size` chronological samples
  into `load_window_bins` time bins via integer division when computing
  per-expert means, variances, and pairwise covariances. Choosing a multiple of
  `load_window_bins` gives every bin the exact same number of steps (equal
  sample weight), avoiding uneven bin weights and boundary-rounding bias in
  STAIR's risk estimation.
- **Keep `step_interval > window_size + 2 * num_moe_layers`**: asynchronous
  EPLB commits at most one rearranged MoE layer per forward step, and
  committing a new placement invalidates load samples recorded under the
  previous mapping. Reserving more than `2 * num_moe_layers` steps above
  `window_size` covers per-layer weight transfer, per-step layer commits, and
  scheduling jitter across all MoE layers, ensuring the previous rearrangement
  cycle completes and a full, clean `window_size` of post-rearrangement samples
  is collected before the next rearrangement triggers.
- **Prefill (P) nodes in PD-disaggregated deployments**: set `window_size` to
  `128–320` (`2×–5×` the default `64` bins) and `step_interval` to `256–640`
  (still keeping `step_interval > window_size + 2 * num_moe_layers` for deeper
  models). Each prefill step takes much longer than a decode step and processes
  large uncached token batches across mostly fresh requests (low step-to-step
  autocorrelation), so expert-load statistics converge in fewer steps; keeping
  the `1000` / `3000` colocated defaults stretches each cycle over many minutes
  and slows adaptation to traffic shifts.
- **Decode (D) nodes in PD-disaggregated deployments**: set `window_size` to
  `512–1024` (`8×–16×` the default `64` bins) and `step_interval` to
  `1024–2048`. Decode steps are much shorter and strongly autocorrelated across
  consecutive steps (serving the same active requests), so a longer window is
  needed to smooth transient request fluctuations while still keeping
  rearrangements responsive enough to track traffic drift without overlapping
  cycles.

### Advanced STAIR Parameters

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

With a positive `rank_transfer_limit`, STAIR exchanges experts between
ranks and reassigns spare replicas. Ranks on the same node share the
per-layer `cross_node_transfer_limit` across all exchange passes, with
separate budgets for sends and receives. A limit of `0` still allows
local exchanges.

STAIR scores each affected rank's absolute load as `mean + z * std`.
It weights each time bin by its sample count and uses the sample standard
deviation. The setting `load_risk_quantile` determines `z` for both
incremental exchanges and global placement. An exchange must reduce
the highest risk among the affected ranks, including other ranks that
hold an expert whose replica count changes.

When `rank_transfer_limit` is smaller than the number of expert slots per
rank, STAIR uses only these incremental changes.
The global search settings (`replica_search_*` and
`placement_search_backtrack_limit`) do not affect this path.

When a positive rank limit covers all slots, STAIR also tries at least
one global placement. It stops once the predicted balance of an accepted
incremental or global plan exceeds `absolute_balance_threshold`. Otherwise
it can try up to `replica_search_beam_size` candidates. The default
`rank_transfer_limit` of `-1` keeps the full global search without early stopping.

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
    - Tune `window_size` and `step_interval` against the deployment mode and
      target workload (see
      [Load Window and Rearrangement Interval](#load-window-and-rearrangement-interval)).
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
