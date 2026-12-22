# Fine-Grained Tensor Parallelism (Fine-grained TP)

## Per-layer TP groups in vLLM

With a vLLM build that supports the per-layer TP groups below, pass the group sizes directly to `vllm serve`. Each size counts **all ranks in that layer's group**. The Ascend plugin also accepts the original `finegrained_tp_config` fields. If you set both forms for a layer, they must resolve to the same size.

| vLLM option | Ascend field | Group size when the Ascend field is set to a factor `N > 1` |
| --- | --- | --- |
| `-tp.embed_tokens` | `embedding_tensor_parallel_size` | TP × PCP × N |
| `-tp.lm_head` | `lmhead_tensor_parallel_size` | TP × PCP × N |
| `-tp.o_proj` | `oproj_tensor_parallel_size` | N |
| `-tp.mlp` | `mlp_tensor_parallel_size` | N |
| `-tp.shared_expert` | `shared_expert_tensor_parallel_size` | N |
| `-tp.qkv_iproj` | `qkv_iproj_tensor_parallel_size` | N |
| `-tp.g_proj` | `gproj_tensor_parallel_size` | N |

For example, add the following arguments to shard both vocabulary weights over eight devices in a PCP-capable MoE model.

```shell
-tp 2 -pcp 2 -dp 2 -tp.embed_tokens 8 -tp.lm_head 8
```

Using `4` for both layers in this example keeps each group within one DP replica. A vocabulary group can use ordinary TP or TP × PCP times a divisor of DP. Tied embeddings and LM heads need equal sizes. When either vocabulary option is explicit, the other defaults to ordinary TP unless configured separately. With neither option set, Ascend preserves its PCP sharding default.

For Qwen3-30B-A3B, the following arguments shard the output projection over four DP ranks and share the two vocabulary weights across the same four ranks.

```shell
-tp 1 -dp 4 -tp.o_proj 4 -tp.embed_tokens 4 -tp.lm_head 4
```

Groups spanning DP require an MoE model. The five projection and expert options require TP = PCP = DCP = PP = 1 and group sizes dividing DP. Choose layers present in the model. `mlp` selects dense blocks and `shared_expert` selects unfused shared experts. Per-layer sharding is incompatible with LoRA and batch-sharded sampling. Cross-DP LM heads do not support prompt logprobs.

GLM-5.3-Flash supports independent KDA input and gate groups. Each size must divide the number of KDA heads. For example, the following configuration shards Q, K, V and beta across four DP ranks and the output of `g_b_proj` across two. The low-rank `f_a` and `g_a` columns remain replicated. Either option can be used alone.

```shell
-tp 1 -dp 4 -tp.qkv_iproj 4 -tp.g_proj 2
```

Ascend binds the NPU weights to vLLM's projection groups. In eager execution each GLM projection restores the local token rows before the next group computes its capacity. Standard output projections, dense MLPs and serial shared experts use vLLM's collectives. The split shared-expert path also uses vLLM's gather and reduce-scatter around NPU quantization, gating or stream synchronization.

Kimi-K3.1 KDA requires mixed-precision QKV and full-rank output gates. It can share a gather between QKV and G. CANN kernels that consume packed QKV or gate shards and the grouped DeepSeek-V4 output projection keep their device-specific layouts.

Eager execution uses the token counts from DP synchronization to pad the input exchanges for the current step. The LM head uses the number of rows to score after PCP restores the requests, including speculative verification rows. Draft sampling uses the synchronized request count. Idle ranks join the same collectives, and graph replay uses the current capture bucket. Small exchanges combine vocabulary shards in one collective after the lookup or projection. Large tensors can use a two-stage exchange to reduce temporary storage and traffic. The groups support eager prefill and graph decode without requiring a separate PD decode deployment.

On a separate PD decode node (`kv_role=kv_consumer`), O projection, dense MLP, shared expert, G projection and Kimi KDA QKV sharding require `PreemptOffloadConnector`. If KV offload fails on preemption, the scheduler aborts the request to prevent recomputation with a different weight layout on the prefill node. This requirement also applies in eager mode.

Load the original checkpoint when the layer groups span PCP or DP. The `sharded_state` and `runai_streamer_sharded` formats identify only PP and TP ranks.

## Earlier vLLM releases

The remaining sections describe the plugin-managed implementation used by vLLM v0.35.0 and the earlier pinned main revision `d85892a64f`. The fixed capacities, graph-only restrictions, and measurements below apply to that implementation.

Fine-Grained Tensor Parallelism (Fine-grained TP) extends standard tensor parallelism with **independent tensor-parallel sizes for different model components** — embedding, LM head, attention output projection (o_proj), MLP blocks, and QKV input projection (QKV IProj) — configured via the `finegrained_tp_config` parameter. Instead of a single global `tensor_parallel_size`, each component is sharded along the data-parallel (DP) axis with its own size, reducing per-device weight memory. The feature supports MoE models only.

In the measured DeepSeek-R1-W8A8 deployment below, the four knobs together saved **9.72 GB per card** with a net TPOT improvement (see [Experimental Results](#experimental-results)). In decode-heavy workloads, where GEMMs are memory-bound, the smaller per-device weights also reduce the weight-read volume per step for the sharded GEMM modules (LM head, o_proj, and MLP).

### Working Principle

All knobs shard weights over a process group built along the DP axis, and every rank of that group joins the exchange on every engine step.

- **embedding / LM head (fixed-capacity exchanges)**: the exchange always runs at a fixed, deployment-wide capacity regardless of the real per-step token count, and the padding tail is trimmed afterwards. For embedding, the op pads token IDs to `max(potential_max_tokens, max_num_batched_tokens)` before an `all_gather`, looks up its vocabulary shard, and `reduce_scatter`s the embeddings back to the original owners — prefill-sized steps included. For the LM head, the runner pads the sampled hidden-state rows to `max_num_reqs * decode_query_len` before `all_gather → vocab-sharded GEMM → all_to_all`, and idle DP ranks join through a dummy `compute_logits` at the same capacity. Because the collective shapes never depend on the step, these knobs work in eager and graph mode, in both prefill and decode.
- **o_proj / MLP (per-step exchanges that require decode-shaped steps)**: the exchange is sized by the actual step. MLP runs plain `all_gather` (gate_up) / `reduce_scatter` (down) whose shapes follow the real token count, so every rank in the group must forward the same number of tokens on every step. o_proj pads to a static capacity — `potential_max_tokens`, the deployment-wide step bound (the largest cudagraph capture size, and at least the largest decode-shaped step) — and fails explicitly beyond it. These knobs are supported only in graph-dispatched P/D decode deployments, where steps stay decode-shaped and aligned across the DP group — see the [preconditions](#preconditions-for-o_proj-mlp-tp) and the runtime guard against eagerly dispatched steps.
- **QKV IProj (per-step exchanges with padding)** shards the GLM-5.3-Flash KDA Q/K/V and beta projection weights by head. Each rank pads its hidden states to a shared capacity from the DP token counts before `all_gather`, including idle ranks. After projection, `all_to_all` restores the full set of heads on each request's DP owner and overlaps with the local forget and gate up-projections. Each owner runs the recurrent core and keeps its convolution and recurrent state. Configure output projection TP independently with `oproj_tensor_parallel_size`.

### Usage Scenarios

Fine-grained TP is designed for the **decode instance** of PD separation, where models are typically deployed in all-DP mode. Embedding, LM head, o_proj and MLP TP can be enabled together on a PD decode node, as measured in [Experimental Results](#experimental-results).

| Scenario | Components that can be enabled | Applicable Conditions |
|----------|-------------------------------|------------------------|
| MoE serving with embedding / LM head TP — a standalone instance (optionally stacked with standard TP) or a PD decode node | embedding / LM head | MoE model, sizes evenly divide `data_parallel_size` |
| P/D-disaggregated decode (D) node | o_proj / MLP / embedding / LM head | The o_proj / MLP knobs require the full [preconditions for o_proj / MLP TP](#preconditions-for-o_proj-mlp-tp) |
| GLM-5.3-Flash P/D-disaggregated decode node | QKV IProj | See [preconditions for QKV IProj TP](#preconditions-for-qkv-iproj-tp) |

#### Component & Execution Mode Support

| TP config     | Eager | Graph | Prefill | Decode |
| ------------- | ----- | ----- | ------- | ------ |
| **embedding** | ✅     | ✅     | ✅       | ✅      |
| **o_proj**    | ❌     | ✅     | ❌       | ✅      |
| **MLP**       | ❌     | ✅     | ❌       | ✅      |
| **LM head**   | ✅     | ✅     | ✅       | ✅      |
| **QKV IProj** | ✅     | ✅     | ❌       | ✅      |
| **G Proj**    | ❌     | ✅     | ❌       | ✅      |
| **shared expert** | ❌ | ✅     | ❌       | ✅      |

!!! note

    - QKV IProj eager support applies to GLM; Kimi requires graph decode as described in [projection preconditions](#preconditions-for-qkv-iproj-tp).
    - o_proj / MLP TP cannot be combined with standard TP and require `tensor_parallel_size == 1`; embedding / LM head TP can — see [Standard Tensor Parallelism Requirement](#standard-tensor-parallelism-requirement).
    - LM head TP can be combined with speculative decoding (EAGLE, DFlash, DFlash2, and DSpark draft models); see [LM Head TP and Speculative Decoding](#lm-head-tp-and-speculative-decoding).

### Constraints and Limitations

| Category | Description |
|----------|-------------|
| Model | MoE models only — see [Models](#models) for how to check a checkpoint |
| Deployment Scenario | Embedding and LM head TP support standalone MoE serving or PD decode nodes. o_proj, MLP and QKV IProj TP require a PD decode node. |
| Standard TP | o_proj, MLP and QKV IProj TP require `tensor_parallel_size == 1`. Embedding and LM head TP can be combined with standard TP. See [Standard Tensor Parallelism Requirement](#standard-tensor-parallelism-requirement). |
| Feature Mutual Exclusion | Pipeline parallelism (`pipeline_parallel_size > 1`) cannot be combined with fine-grained TP. o_proj, MLP and QKV IProj TP require `prefill_context_parallel_size == 1`. PCP embedding and LM head weight sharding (`enable_pcp_embedding_lmhead_weight_sharding`, on by default when PCP > 1) cannot be combined with embedding or LM head TP. |
| Weight NZ layout | On 950DT products, for multimodal models with vision input, `mlp_tensor_parallel_size > 1` cannot be combined with `weight_nz_mode=2`. Found on GLM-5.3-Flash; see [Preconditions for o_proj / MLP TP](#preconditions-for-o_proj-mlp-tp). |
| Hardware | No config-enforced hardware restriction; the performance data in this guide was measured on Atlas A2 (see [Experimental Results](#experimental-results)) |

#### Models

Fine-grained TP currently supports **MoE models only**. The constraint is enforced at configuration load: a non-MoE model fails at startup with `The finegrained tp sizes can be enabled only for MOE models.`

To check whether a checkpoint qualifies, look at its `config.json`: the model counts as a MoE model when the config exposes routed experts through any of the fields `n_routed_experts` (DeepSeek-style), `num_local_experts` (Mixtral-style), `num_experts`, `moe_num_experts`, or MoE blocks under `block_configs`. Checkpoints such as DeepSeek-V3/R1, the Qwen3 MoE series, GLM MoE variants, Kimi-K2, and MiniMax-M3 qualify; dense checkpoints such as Llama or the dense Qwen series do not.

The restriction comes from the sharding axis: fine-grained TP shards weights across the data-parallel (DP) dimension, and only MoE deployments keep a cross-rank DP group — for a dense model, every DP rank runs as an independent DP=1 engine, leaving no group to shard across.

Within a qualifying MoE model, `mlp_tensor_parallel_size` shards the dense MLP layers — for example, the first three dense layers of DeepSeek-R1; the routed experts of the MoE layers are sharded by expert parallelism instead, and shared experts stay replicated.

#### Preconditions for o_proj / MLP TP

`oproj_tensor_parallel_size > 1` and `mlp_tensor_parallel_size > 1` are validated at startup and require all of the following (invalid configurations fail at config load with an explicit error):

- a MoE model with `tensor_parallel_size == 1` (and a `data_parallel_size` that the TP size evenly divides).
- a P/D-disaggregated deployment, on the decode (D) node only (`kv_role = kv_consumer`).
- the recompute scheduler: `scheduler_config.recompute_scheduler_enable = true` in `--additional-config` (it keeps decode-node steps decode-shaped).
- `PreemptOffloadConnector` in the KV connector chain — combine the P/D transfer connector (e.g. `MooncakeConnectorV1`) and `PreemptOffloadConnector` via `MultiConnector` (a preempted request must not return to the prefill node: the recomputed KV loses precision); see the [Preempt Offload Guide](preempt_offload_connector.md).
- a graph mode: do not start the instance with `--enforce-eager`.
- `prefill_context_parallel_size == 1`.

If the largest cudagraph capture size does not cover the largest decode-shaped step (`min(max_num_batched_tokens, max_num_seqs * (1 + num_speculative_tokens))`), both `oproj_tensor_parallel_size` and `mlp_tensor_parallel_size` are **disabled automatically at startup with a warning**, and the deployment still starts without them; raise `max_cudagraph_capture_size` to re-enable. At runtime, a step dispatched outside the captured graphs fails loudly with an explicit error instead of silently hanging the cross-DP collectives.

**On 950DT products, for multimodal models with vision input, MLP TP cannot be combined with `weight_nz_mode=2`.** When the model takes image input, do not set `mlp_tensor_parallel_size > 1` together with `weight_nz_mode=2` in `--additional-config`. This has been found on GLM-5.3-Flash: with `weight_nz_mode=2`, the Gate/Up and Down projections in the vision encoder are wrapped as 2D NZ operators, and the all-gather of MLP TP changes their row count, so the `view` after the projection can no longer restore the original shape. The two features are mutually exclusive here: keep `mlp_tensor_parallel_size=1` or use `weight_nz_mode=1`.

#### Preconditions for QKV IProj TP

Set `qkv_iproj_tensor_parallel_size` above `1` when the deployment meets these conditions.

- GLM-5.3-Flash or [Kimi K3.1 Pro (Experimental)](../../tutorials/models/Kimi-K3.1-Pro.md) on a P/D-disaggregated decode node (`kv_role = kv_consumer`).
- `tensor_parallel_size == 1`, `prefill_context_parallel_size == 1` and `pipeline_parallel_size == 1`.
- A QKV IProj TP size that evenly divides both `data_parallel_size` and the KDA head count.

GLM QKV TP pads to a DP-agreed capacity and supports eager execution.
Kimi's mixed QKV/BF16-gate pipeline targets full-graph decode,
`decode_context_parallel_size == 1`, full-rank output gates, capture capacity
covering every decode step including speculative slots, the recompute scheduler,
and `PreemptOffloadConnector` in the connector chain. Kimi validates its checkpoint
and head layout in the model constructor; these conditions do not restrict GLM QKV TP.

`gproj_tensor_parallel_size` independently shards Kimi's full-rank KDA and DSA
output-gate projections. It uses the same Kimi graph-decode conditions, and its
size must divide the corresponding KDA and DSA head counts. Both projection
sizes default to `1`. A value of `0` also disables a split.

#### LM Head TP and Speculative Decoding

LM head TP works with EAGLE, DFlash, DFlash2, and DSpark draft models. DFlash2 aligns hidden-state rows across the LM-head group before scoring vocabulary shards, then exchanges only TopK candidates back to each request's DP rank. This also handles idle ranks and unequal request counts. For QuaRot targets, DFlash2 and Qwen3/K3 DSpark retain configured fine-grained LM-head sharding when rebuilding unrotated weights. Draft-owned LM heads are preserved, and unrotated targets keep the existing LM-head sharing behavior. The draft embedding is unchanged.

A few combinations are not aligned with the group-row padding yet and fail fast at construction with an explicit error stating the reason:

- LiLiCorr draft models.
- `use_local_argmax_reduction`.

Prompt logprobs is also not supported with LM head TP: a request asking for prompt logprobs fails with an explicit error at sampling time.

#### Configuration Limit

The Fine-grained TP size for any component must:

- Be **≤ the data-parallel (DP) size**, and  
- **Evenly divide the DP size** (i.e., `dp_size % tp_size == 0`) to ensure valid device assignment and communication grouping.

Violating these constraints fails at configuration load with `finegrained tp sizes must divide by data_parallel_size.`

#### Standard Tensor Parallelism Requirement

Fine-grained TP shards the configured layer **across the data-parallel (DP) dimension**, not the standard tensor-parallel (TP) dimension. Whether a knob can be combined with standard TP therefore differs per component:

| Component | Behavior with `tensor_parallel_size > 1` |
|-----------|------------------------------------------|
| `o_proj` / `mlp` | **Cannot be combined — rejected at config load.** For `o_proj`, the DSA attention output is reshaped with `n_local_groups = n_groups // tp_size` (standard TP), while the wo_a/wo_b weights are sharded by the OTP group (DP dimension); the two axes no longer align (for MLP, the combination is simply untested). Both knobs require `tensor_parallel_size == 1`. |
| QKV IProj | Requires `tensor_parallel_size == 1`. See [preconditions for QKV IProj TP](#preconditions-for-qkv-iproj-tp). |
| `embedding` / LM head | **Can be combined — the sharding composes.** The vocabulary is sharded over the combined `finegrained_size × tensor_parallel_size` grid (TP-outer / fine-grained-inner), so every rank holds a distinct `vocab / (finegrained_size × tp_size)` slice. The exchange runs on the fine-grained group first; one TP collective afterwards (all-gather for the LM head, all-reduce for the embedding) completes the full vocabulary result. Scenario 1 shows a stacked example. |

## Feature Usage

### Usage Example

#### Scenario 1 — embedding + LM head TP, stacked with standard TP (standalone MoE serving)

```bash
vllm serve vllm-ascend/DeepSeek-R1-W8A8 \
    --quantization ascend \
    --data-parallel-size 4 \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --additional-config '{
        "finegrained_tp_config": {
            "lmhead_tensor_parallel_size": 4,
            "embedding_tensor_parallel_size": 4
        }
    }'
```

embedding / LM head TP are the two knobs that can be combined with standard `tensor_parallel_size` (o_proj / MLP / QKV IProj TP cannot — see [Standard Tensor Parallelism Requirement](#standard-tensor-parallelism-requirement)). Both now compose their vocabulary sharding with the standard TP grid — each rank holds `vocab / (finegrained_size × tp_size)` (`vocab / 16` in this example) instead of replicating `vocab / 4`, cutting per-card weight memory and per-step weight reads by the TP factor. The dense weights split across TP ranks as usual, giving a standalone instance more KV headroom per card. For decode-throughput production deployments, the recommended topology is still the P/D-disaggregated decode node shown in Scenario 2.

#### Scenario 2 — o_proj, MLP, embedding and LM head TP on a P/D-disaggregated decode node

```bash
vllm serve vllm-ascend/DeepSeek-R1-W8A8 \
    --quantization ascend \
    --data-parallel-size 16 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --additional-config '{
        "scheduler_config": {
            "recompute_scheduler_enable": true
        },
        "finegrained_tp_config": {
            "oproj_tensor_parallel_size": 8,
            "mlp_tensor_parallel_size": 8,
            "lmhead_tensor_parallel_size": 8,
            "embedding_tensor_parallel_size": 8
        }
    }' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV1",
                    "kv_role": "kv_consumer",
                    "kv_port": "28000",
                    "kv_connector_extra_config": {
                        "prefill": {"dp_size": 1, "tp_size": 1},
                        "decode": {"dp_size": 16, "tp_size": 1}
                    }
                },
                {
                    "kv_connector": "PreemptOffloadConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "cpu_bytes_to_use_per_rank": 17179869184
                    }
                }
            ]
        }
    }'
```

!!!note
    Scenario 2 must run in graph mode (do not pass `--enforce-eager`), and its prefill node keeps a plain producer configuration (e.g. `MooncakeConnectorV1` with `kv_role = kv_producer`). See the [Preempt Offload Guide](preempt_offload_connector.md) for the `PreemptOffloadConnector` parameters and the P/D disaggregation tutorials for the end-to-end deployment.

#### Scenario 3 — QKV IProj TP on a GLM-5.3-Flash decode node

On a GLM-5.3-Flash decode node with DP8, EP8, TP1, PCP1 and PP1, include the following settings in `--additional-config`.

```bash
--additional-config '{
    "finegrained_tp_config": {
        "qkv_iproj_tensor_parallel_size": 8,
        "oproj_tensor_parallel_size": 1
    }
}'
```

### Verifying the Feature

After the instance starts, check which knobs passed startup validation:

1. Check the startup log for the enabled-knob summary:

   ```bash
   grep "finegrained_tp_config enabled" <serve-log>
   ```

   Expected output (Scenario 1):

   ```output
   finegrained_tp_config enabled: lmhead_tensor_parallel_size=4, embedding_tensor_parallel_size=4
   ```

   Expected output (Scenario 2):

   ```output
   finegrained_tp_config enabled: oproj_tensor_parallel_size=8, mlp_tensor_parallel_size=8, lmhead_tensor_parallel_size=8, embedding_tensor_parallel_size=8
   ```

   Scenario 3 logs this entry.

   ```output
   finegrained_tp_config enabled: qkv_iproj_tensor_parallel_size=8
   ```

   Only the knobs that passed the startup checks are listed; the format is `knob=size` (for the interplay with `tensor_parallel_size`, see [Standard Tensor Parallelism Requirement](#standard-tensor-parallelism-requirement)).

2. If `oproj_tensor_parallel_size` / `mlp_tensor_parallel_size` are missing from that line, check for the capture-bound auto-disable warning:

   ```bash
   grep "Disabling oproj_tensor_parallel_size" <serve-log>
   ```

   It fires when the largest cudagraph capture size does not cover the largest decode-shaped step; raise `max_cudagraph_capture_size` to re-enable both knobs.

3. Send an inference request to confirm the service serves normally with the knobs on (any standard client works):

   ```bash
   curl http://<ip>:<port>/v1/completions \
       -H "Content-Type: application/json" \
       -d '{"model": "vllm-ascend/DeepSeek-R1-W8A8", "prompt": "The future of AI is", "max_tokens": 32, "temperature": 0}'
   ```

   Expected result: HTTP 200 with a `choices` field in the response.

## Configuration Parameters

All knobs live under `finegrained_tp_config` inside `--additional-config`. The default `1` disables a knob.

| Parameter | Type | Default | Required | Value Range | Description |
|-----------|------|---------|----------|-------------|-------------|
| `oproj_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` | TP size of the attention output projection (`o_proj`, or the two-stage `wo_a`/`wo_b` in DSA-style models). Values > 1 require the [o_proj / MLP preconditions](#preconditions-for-o_proj-mlp-tp). |
| `mlp_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` | TP size of the MLP (feed-forward) blocks. Values > 1 require the [o_proj / MLP preconditions](#preconditions-for-o_proj-mlp-tp). |
| `lmhead_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` | TP size of the LM head. |
| `embedding_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` | TP size of the token embedding table. |
| `shared_expert_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` | Independent shared-expert TP; see [shared-expert requirements](#shared-expert-fine-grained-tp). |
| `qkv_iproj_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` and the KDA head count | TP size of the QKV input projection. Values > 1 require the [QKV IProj preconditions](#preconditions-for-qkv-iproj-tp). |
| `gproj_tensor_parallel_size` | int | 1 | No | a divisor of `data_parallel_size` and the applicable head counts | TP size of Kimi full-rank output-gate projections; see [projection preconditions](#preconditions-for-qkv-iproj-tp). |

## Shared-expert fine-grained TP

`shared_expert_tensor_parallel_size` independently shards the shared expert's
gate/up output channels and matching down input channels along the DP axis.
It does not enable dense MLP TP, change global TP, or change routed-expert EP
placement. The default is `1`; `0` is also treated as disabled. Equal component
sizes reuse a communicator, including when dense MLP TP is enabled separately.

For example, on a DP32TP1 decode node, set:

```json
{
  "finegrained_tp_config": {
    "shared_expert_tensor_parallel_size": 8
  },
  "enable_shared_expert_dp": false,
  "multistream_overlap_shared_expert": true,
  "scheduler_config": {
    "recompute_scheduler_enable": true
  }
}
```

The activation flow for each group of eight DP owners is:

```text
local [T,H] -> AllGather [8T,H]
  -> local gate/up weight shards -> activation -> local down weight shard
  -> ReduceScatter(sum) -> original owner's complete [T,H] output
```

The runner owns both collectives, outside the shared MLP's linear wrappers.
This also covers the A3 INT8-activation fused path, which directly invokes
quantized matmuls, and 950DT Products MXFP paths, which retain their scheme-specific
activation quantization and processed weight layouts. The shared-expert
contribution stays on the separate branch when routed MegaMoe is used; its
fused shared ABI does not implement these DP-axis collectives.

With `multistream_overlap_shared_expert=true`, models providing routed input
and output transforms, such as Kimi-K3's latent Down/Up projections, reuse the
existing overlap windows: shared-input AllGather runs alongside latent Down,
and shared-output ReduceScatter runs alongside latent Up. Input readiness is
joined before routed EP collectives, and shared ReduceScatter waits for routed
finalization before starting. Models without either transform use the regular
input preparation/output join for the missing side; latent transforms are not
a prerequisite. Profiling is needed to measure actual overlap and benefit.

Requirements:

- A MoE model using Ascend's shared runner and standard `gate_up_proj` /
  `down_proj` linears, with the shared-expert prefix recognized by the linear
  dispatcher. Incompatible shared modules fail explicitly during construction.
- A3 or 950DT Products, global `TP=PCP=DCP=PP=1`, and a size evenly dividing DP.
  The shared intermediate dimension must also divide evenly by the size.
- P/D decode deployment with graph mode and capture capacity covering every
  decode step, including speculative-token slots. Idle ranks still participate
  with the graph's padded token capacity. Eager runtime dispatch is rejected.
- Recompute scheduler and `PreemptOffloadConnector` in the connector chain,
  configured as in the [Preempt Offload Guide](preempt_offload_connector.md).
- `enable_shared_expert_dp=false`; replicated shared weights and this sharding
  mode are mutually exclusive. LoRA is not supported by this mode.

Switching the new size back to `1` preserves the previous shared DP, global
TP/SP and multistream paths. The existing dense-MLP size does not implicitly
enable shared-expert sharding. No checkpoint conversion is required.

## Experimental Results

To evaluate the effectiveness of fine-grained TP in large-scale serving, we deploy P/D-disaggregated decode instances of **DeepSeek-R1-W8A8** on 32 Atlas A2 inference cards (64 GB per card), with DP32+EP32 and a fine-grained TP size of 8. The performance data is as follows:

| Module           | Memory Savings | TPOT Impact (batch=24)    |
| ---------------- | -------------- | ------------------------- |
| o_proj TP = 8    | 5.8 GB         | **+1.5 ms** (degradation) |
| LM head TP = 8   | 1.51 GB        | **−1.2 ms** (improvement) |
| MLP TP = 8 | 0.9 GB         | **−1.0 ms** (improvement) |
| Embedding TP = 8 | 1.51 GB        | **−1.0 ms** (improvement) |
| **Total**        | **9.72 GB**    | —                         |

- Memory savings per card are the primary gain; TPOT sees a small net improvement.

## FAQs

### Startup fails with "The finegrained tp sizes can be enabled only for MoE models."

**Problem Description**: With any `finegrained_tp_config` size set, the instance fails at configuration load with this error.

**Cause Analysis**: The checkpoint is not a MoE model — fine-grained TP shards weights across the DP dimension, which only exists as a cross-rank group for MoE deployments.

**Solution Steps**: Check the checkpoint’s `config.json` for the expert fields listed in [Models](#models). If none are present, the model is dense and fine-grained TP cannot be enabled; use standard `tensor_parallel_size` instead.

### o_proj / MLP TP are missing from the "finegrained_tp_config enabled" log line

**Problem Description**: The service starts normally, but the startup summary only lists embedding / LM head (or is empty) although `oproj_tensor_parallel_size` / `mlp_tensor_parallel_size` were configured.

**Cause Analysis**: The largest cudagraph capture size does not cover the largest decode-shaped step, so both knobs were auto-disabled with a warning.

**Solution Steps**: Raise `max_cudagraph_capture_size` (or lower `max_num_batched_tokens` / `max_num_seqs`) so the capture bound covers `min(max_num_batched_tokens, max_num_seqs * (1 + num_speculative_tokens))`, then restart.

### Startup fails on an o_proj / MLP precondition error

**Problem Description**: With `oproj_tensor_parallel_size > 1` or `mlp_tensor_parallel_size > 1`, configuration load raises an error about one of the preconditions (graph mode, the PD scenario, the recompute scheduler, `PreemptOffloadConnector`, `tensor_parallel_size`, or PCP).

**Cause Analysis**: One or more of the [preconditions for o_proj / MLP TP](#preconditions-for-o_proj-mlp-tp) are not met.

**Solution Steps**: Follow the preconditions checklist; the most commonly missed items are `scheduler_config.recompute_scheduler_enable = true` and the `PreemptOffloadConnector` entry in the `MultiConnector` chain (see Scenario 2 above).
