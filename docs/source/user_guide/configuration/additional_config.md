# Additional Configuration

Additional configuration is a mechanism provided by vLLM to allow plugins to control internal behavior by themselves. vLLM Ascend uses this mechanism to make the project more flexible.

## Migration Guide

Starting from [PR #9064](https://github.com/vllm-project/vllm-ascend/pull/9064), vLLM Ascend is migrating supported environment variables to `--additional-config`.

### Important Notice

- **Current Support**: The migration is complete. The legacy environment variables have been removed from the runtime and no longer take effect; only `--additional-config` is supported
- **Recommendation**: Migrate existing environment variable configurations to the corresponding `--additional-config` keys

## How to use

With either online mode or offline mode, users can use additional configuration. Take Qwen3 as an example:

**Online mode**:

```bash
vllm serve Qwen/Qwen3-8B --additional-config='{"config_key":"config_value"}'
```

**Offline mode**:

```python
from vllm import LLM

LLM(model="Qwen/Qwen3-8B", additional_config={"config_key":"config_value"})
```

### Configuration options

The following table lists additional configuration options available in vLLM Ascend:

| Name                                | Type | Default | Description                                                                                               |
|-------------------------------------|------|---------|-----------------------------------------------------------------------------------------------------------|
| `xlite_graph_config`                | dict | `{}`    | Configuration options for Xlite graph mode                                                                |
| `dflash_aux_config` | dict | `{"enabled": false}` | Explicit Qwen4 PD auxiliary-tail capture/import using a same-host shared directory; independent of P's MTP outputs. See below. |
| `finegrained_tp_config`             | dict | `{}`    | Configuration options for fine-grained tensor parallelism. See [Fine-Grained Tensor Parallelism](../feature_guide/Fine_grained_TP.md). |
| `ascend_compilation_config`         | dict | `{}`    | Configuration options for Ascend compilation                                                              |
| `ascend_warmup_config`              | dict | `{}`    | Configuration options for startup warmup that overlaps weight loading                                     |
| `sparse_kv_offload_config` | dict | `{}` (offload disabled) | Sparse Decode KV offload. Enable only on D; 950DT&950PR products are not supported. See [Mooncake V2 with SFA KV Offload](../feature_guide/mooncake_sfa_v2.md#sparse-kv-offload-settings) for the Mooncake configuration and parameter defaults. |
| `eplb_config`                       | dict | `{}`    | Ascend extensions for upstream EPLB. See [Expert Parallelism Load Balancer](../feature_guide/expert_parallelism_load_balancer.md). |
| `scheduler_config`                  | dict | `{}`    | Configuration options for Ascend scheduler extensions, including recompute scheduling, Decoder Append-Prefill, DyntraLB, and ShortRequestFirst. |
| `refresh`                           | bool | `False` | Whether to refresh global Ascend configuration content. This is usually used by RLHF or UT/E2E test case. |
| `runtime_config_path`               | str  | `None`  | Path to Runtime Guard JSON config. Default: `<cwd>/runtime/config/runtime_config.json`. See [Runtime Guard](../feature_guide/runtime_guard.md). |
| `runtime_config_hot_reload`         | bool | `False` | Enable hot-reload of `runtime_config.json` (startup-only; not a JSON field). |
| `runtime_config`                    | dict | `None`  | Startup overlay merged into runtime config defaults (detectors, dump quota, report flags). |
| `runtime_report_dir`                | str  | `None`  | Override report root directory. Default: `<cwd>/runtime/report`. |
| `runtime_dump_dir`                 | str  | `None`  | Seed KV dump root (`dump.dump_dir`). Default derived from report root. |
| `dump_config`                       | dict | `None`  | Inline msProbe dump configuration. vLLM Ascend will materialize it to a temporary JSON file and pass that file to the debugger. |
| `dump_config_path`                  | str  | `None`  | Configuration file path for msProbe dump (compatible legacy option).                                      |
| `enable_shared_expert_dp`           | bool | `False` | Replicate shared-expert weights across TP ranks and run the shared expert with data parallelism. This option is independent of upstream MoE sequence parallelism; either feature or both can be enabled. It improves performance but consumes more memory. |
| `enable_force_eplb`                 | bool | `False` | Use synthetic MoE routing for performance analysis. The default target gives round-robin routing. Model outputs are invalid for accuracy evaluation. |
| `force_eplb_peak_to_mean`           | float | `1.0` | Target ratio of maximum to mean routed assignments per EP rank. Values greater than 1 require `enable_force_eplb` and fixed linear expert placement. See [Synthetic EP Load](../feature_guide/expert_parallelism_load_balancer.md#performance-ceiling-analysis-enable_force_eplb) for limits and measurement. |
| `multistream_overlap_shared_expert` | bool | `False` | Whether to enable multi-stream shared expert. This option only takes effect on MoE models with shared experts. |
| `enable_cpu_binding`                | bool | `True`  | Enables Ascend-native CPU binding on ARM servers. Set to `False` to disable. See [CPU Binding](../feature_guide/cpu_binding.md). |
| `pa_shape_list`                     | list | `[]`    | The custom shape list of page attention ops.                                                              |
| `enable_kv_nz`                      | bool | `False` | **Deprecated (no-op)**; planned for removal in 27Q1 (2027 Q1). Internal MLA KV-cache NZ layout support has been removed, so setting this option emits a startup deprecation warning and has no effect. Remove `enable_kv_nz` from `additional_config`. |
| `kv_pool_range_debug`               | bool | `False` | Emit JSON audit logs for KV pool whole-key operations, per-layer ranges, and commits. Use instead of the legacy `VLLM_ASCEND_KVPOOL_RANGE_DEBUG` environment variable; keep disabled during normal operation to avoid per-layer logging overhead. |
| `mc2_comm_alg`                      | str  | `""`    | Set dispatch/combine op's `comm_alg` param, only supports `""/"fullmesh"/"hierarchy"/"fullmesh_v2"`. `"hierarchy"` is supported by A2/A3/A5, and `"fullmesh_v2"` is only supported by A3 now. For `"hierarchy"`, keep fused MC2 disabled (the default). |
| `enable_prefill_mc2`                | bool | `False` | Whether to reserve mc2_token_capacity for prefill batches. When enabled, `max_num_batched_tokens` is used to calculate the mc2_token_capacity instead of the decode-only capacity. In this scenario, the recommended maximum value of `max_num_batched_tokens` is `tp_size * 512`. This is a temporary switch; once MC2 operators are complete for all scenarios, this switch will be removed and MC2 will be enabled by default. |
| `mega_moe_max_tokens`               | int  | `65536` | Reference per-rank token capacity after dispatch in the fused MC2/MegaMoe path. It is passed as `dispatch_ffn_combine`'s `max_output_size` and CANN MegaMoe buffer's `max_recv_token_num`. If a rank's actual MoE load exceeds this value, precision degradation may occur. The absolute safe upper bound is `num_max_tokens_per_rank * int(self.token_dispatcher.ep_world_size) * min(num_topk, expert_per_rank)`, but using it directly can consume very large device memory. Tune this value based on actual expert load distribution. |
| `msmonitor_use_daemon`              | bool | `False` | Whether to use daemon mode for msMonitor. The legacy `MSMONITOR_USE_DAEMON` environment variable is no longer supported. |
| `torch_npu_profiler_with_stack`     | bool | `False` | Enables operator-level call stacks by default when `torch_profiler_with_stack` is true in `--profiler-config`. For one session, set `profiler_kwargs.with_stack` in the `/start_profile` request. Call stack collection adds overhead. |
| `enable_mlapo`                      | bool | `True`  | Whether to enable fused preprocessing on eligible dense MLA layers. Sparse Flash Attention (SFA) selects its preprocessing path independently. The legacy `VLLM_ASCEND_ENABLE_MLAPO` environment variable is no longer supported. |
| `mlapo_keep_prefill_weights`        | bool | `False` | When True, keep MLAPO prefill weights on NPU instead of freeing them on kv_consumer (decode-only D) nodes. D nodes have normal local-prefill paths (recompute / fallback / preempt) that crash when the weights are freed (issue #11882). Enable this to trade NPU memory for stability. |
| `weight_nz_mode`                    | int  | `1`     | Weight NZ mode. `0` disables NZ, `1` enables NZ only for quantized weights, and `2` also enables NZ for BF16/FP16 weights when supported. The legacy `VLLM_ASCEND_ENABLE_NZ` environment variable is no longer supported. |
| `fp8_mode`                          | str  | `"mxfp8"` | How a block-wise FP8 checkpoint (`quant_method: "fp8"`) is executed. `"mxfp8"` re-quantizes the weights to MXFP8, one E8M0 scale per 32 elements. `"native"` keeps the checkpoint's float8 weights and their 128x128 block scales for the block-wise FP8 matmul. `"mxfp8"` remains the default because it is currently the faster of the two; both this option and the MXFP8 implementation will be deprecated and removed once the native path is optimized. See [Native FP8 checkpoints](../feature_guide/quantization.md#3-native-fp8-checkpoints-no-quantization-step-needed). |
| `enable_fused_mc2`                  | int  | `0`     | Fused MC2 configuration. `0` disables the fused path, `1` selects dispatch-FFN-combine, and `2` selects CANN MegaMoe when the model and parallel configuration support it. On A2 (INT quant paths) in PD-mixed serving (no KV connector configured) MegaMoe is gated by the token count rather than the batch kind: a batch with at most `max_num_seqs * (1 + num_speculative_tokens)` tokens takes the fused operator (decode steps, mixed batches and short prefills alike), and larger batches run the plain dispatch-FFN-combine operator when the EP size is at most 32 or the non-fused MC2/ALLGATHER path otherwise, with both weight layouts retained at load time. Captured ACL graphs apply the same bound at their captured size. Deployments with a KV connector (PD disaggregation or transfer features) and A3/A5 keep the fused operator for every batch. Supported fused modes (`1`, `2`, and `3`) fall back to `0` when the target model or MTP draft uses per-layer SwiGLU limits. On 950DT&950PR products, SiTU models require a CANN MegaMoe wrapper exposing `activation` and `activation_params`; both SiTU parameters are bound from the MoE configuration during initialization. While CANN MegaMoe is active (`2` or `3` with the operator available and selected by the runtime routing, which requires expert parallelism within 2 to 64 ranks), it keeps the device AI CPU (KFC) communication resources for its own reduce-scatter, so the sequence-parallel GEMM+ReduceScatter fused kernel (both the layer operator and the graph fusion pass) is disabled wherever MegaMoe runs on A2, A3 and A5, and those projections use plain matrix multiplication plus ReduceScatter (aligned decode batches keep the sharded direct write). Model-specific fused MM+ReduceScatter paths that bypass the generic implementation (for example the Kimi K3 O-projection path) are not covered by this guard. Plain dispatch-FFN-combine (`1`) does not hold those resources and keeps the fusion. The legacy `VLLM_ASCEND_ENABLE_FUSED_MC2` environment variable is no longer supported. |
| `enable_transpose_kv_cache_by_block`| bool | `True`  | Whether to enable transpose KV cache by block. The legacy `VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK` environment variable is no longer supported. |
| `enable_flashcomm1`                 | bool | `False` | Whether to enable SP MoE. See [Sequence Parallelism](../feature_guide/sequence_parallelism.md). |
| `enable_pcp_o_proj_weight_sharding` | bool | `True` | Whether PCP shards O-projection weights across the PCP group. This option controls SFA-PCP `o_proj` and DSA-PCP two-stage O-projection (`wo_a`/`wo_b`). If the weight method or PCP partition does not support sharding, the option is disabled with a warning. Set it to `false` at server startup to disable sharding. Other attention backends do not use this option. |
| `enable_pcp_embedding_lmhead_weight_sharding` | bool | `True` | Whether PCP shards embedding and LM Head weights across PCP ranks inside each TP shard. This option is enabled by default, takes effect when PCP size is greater than 1, and is incompatible with batch-sharded sampling (`enable_batch_sharded_sampling`) and fine-grained TP for these modules. |
| `rejection_sampler_config`          | dict | `{}`    | Configures entropy verification for speculative decoding. |
| `multistream_dsv4_dsa_overlap`      | bool | `True`  | Whether to enable DSA multi-stream overlap for DeepSeek V4. For PCP batches with global prefill, this option controls overlap of local Q projection with global cache preparation on nonempty query shards. Set it to `false` to run these operations serially.  |
| `engram_config` | dict | `None` | Engram storage options with an optional `embedded_pool` or `standalone_pool`. Without either pool, preserve the existing local storage path. See <a href="#engram_config">engram_config</a>. |
| `rl_config`                        | dict | `{}`    | One-click RL mode configuration. See <a href="#rl_config">rl_config</a> for all fields, the two deployment modes, usage examples, and the migration guide. |
| `combine_quant_mode`                | int  | `0`     | Controls communication quantization for the MC2 combine operation. The default (`0`) lets the runtime select the mode. Set `2`, `3`, or `4` to override the `comm_quant_mode` argument to `torch_npu.npu_moe_distribute_combine_v2`. |
| `expert_offload_config` | dict | `{}` | Single-device MoE expert offload and optional lossy DSpark expert-pool routing. See <a href="#expert_offload_config">expert_offload_config</a>. |
| `npu_op_timeout_seconds`            | int  | `60`    | NPU operator execution timeout in seconds. Must be at least `1`. Derives `HCCL_EXEC_TIMEOUT=T` and `HCCL_EVENT_TIMEOUT=T+1`; only applies with `--enable-fault-tolerance`. See the [HCCL_EVENT_TIMEOUT reference](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/api/environment_variable/collective_communication/HCCL_EVENT_TIMEOUT.md). |
| `ascend_log_path`                   | str  | `"~/ascend/log/vllm_ascend"` | Deprecated: use `ascend_log_config` with `config_enabled: true` instead; this option will be removed in a future release. Directory for vLLM Ascend service log files when `ascend_log_config.config_enabled` is `false` (the default). Files are named `vllm_ascend_{YYYYmmdd_HHMMSS}_{pid}.log`. Keep this path on local disk. See [Unified output directory](unified_output_directory.md#unified-output-directory) for the full logging layout and examples. |
| `ascend_log_config`                 | dict | `{}`    | Ascend service file-log writer selection and settings. `config_enabled` selects the legacy writer or the configurable writer; the optional `file` object controls `enable`, `path`, `level`, `max_bytes`, and `backup_count`. See <a href="#ascend_log_config">ascend_log_config</a>. |

The details of each configuration option are as follows:

<span id="ascend_log_config"></span>**ascend_log_config**

!!! warning "Deprecated `ascend_log_path`"
    `ascend_log_path` is deprecated and will be removed in a future release. Use `ascend_log_config` with `config_enabled: true` instead.

Controls the vLLM Ascend service log file writer. The default
`config_enabled: false` keeps the legacy writer: files are written to
`ascend_log_path` as `vllm_ascend_{YYYYmmdd_HHMMSS}_{pid}.log`, the sink
is always enabled, the file inherits the console level, and the file
rotates at 20 MiB into `_002`, `_003`, and later segments. When
`config_enabled` is `false`, the `file` object is ignored and
`ascend_log_path` remains effective.

Set `config_enabled: true` to configure file logging through the `file`
object:
`--additional-config '{"ascend_log_config":{"config_enabled":true,"file":{...}}}'`.
The configurable writer also names files
`vllm_ascend_{YYYYmmdd_HHMMSS}_{pid}.log` and rotates them with standard
`.1`, `.2`, and later backups. When `config_enabled` is `true`,
`ascend_log_path` no longer applies. Keep the log path on local disk, and
disable the sink before any file is created with
`{"config_enabled":true,"file":{"enable":false}}`.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `config_enabled` | bool | `false` | Selects the file-log writer. `false` writes to `ascend_log_path` and ignores `file`; `true` uses every field under `file` and makes `ascend_log_path` ineffective. |
| `file.enable` | bool | `true` | Enable the configurable file sink. Only applies when `config_enabled` is `true`. |
| `file.path` | str | `"~/ascend/log/vllm_ascend"` | Directory for log files when `config_enabled` is `true`. An empty value falls back to the default. |
| `file.level` | str | `""` | File-only log level, for example `"INFO"` or `"DEBUG"`. An empty value inherits `VLLM_LOGGING_LEVEL`. The file level is independent of the console handler level. Only applies when `config_enabled` is `true`. |
| `file.max_bytes` | int | `20971520` (20 MiB) | Size threshold that rotates the current file. Must be non-negative; `0` falls back to the default. Only applies when `config_enabled` is `true`. |
| `file.backup_count` | int | `10` | Number of rotated backups to keep. Must be non-negative; `0` falls back to the default. Only applies when `config_enabled` is `true`. |

For a complete example and interaction with other output paths, see
[Unified output directory](unified_output_directory.md#unified-output-directory).

<span id="expert_offload_config"></span>**expert_offload_config**

Single-device expert offload stores routed expert weights in CPU memory
and caches selected experts on the NPU. It requires compatible quantized
expert layers and Ascend 950 hardware. Tensor, data, pipeline, expert,
and context parallelism are not supported by this offload path.

See the [MoE Expert Offload Guide](../feature_guide/moe_expert_offload.md)
for a complete launch command, verification steps, and memory tuning.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `false` | Enable expert-weight offload. |
| `num_device_experts` | int or null | `null` | Required when enabled. Resident expert slots per layer; must satisfy `top_k <= num_device_experts < num_experts`. |
| `protected_positions` | int or null | `null` | Leading protected verification positions, including the anchor. Range: `1` through `num_speculative_tokens + 1`. Set together with `suffix_experts` to enable expert-pool routing. |
| `suffix_experts` | int or null | `null` | Candidates contributed by each restricted verification row, from `0` through the supported router's TopK. Each row still selects TopK experts from the shared pool. |

To keep native routing, set only `enabled` and `num_device_experts`.
The following example reserves 84 slots per layer.

```bash
--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84}}'
```

The optional DSpark expert pool is a **lossy optimization**: restricting expert
choices can change generated text and model accuracy. Both routing fields must be
set to enable it; omitting both, or setting both to `null`, keeps native routing.
Setting only one field, setting them with offload disabled, or enabling the pool
without DSpark raises an error.
The pool supports compatible `sqrtsoftplus` routers with the model-specific
TopK, checkpoint-native DSpark, eager drafting, and fixed verification.

```bash
--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84,"protected_positions":2,"suffix_experts":2}}'
```

For P2E2, the anchor and first draft position each contribute TopK experts, while
each later position contributes two candidates. Every verification row selects
TopK experts. In a batch without prefill, real one-token decode requests with no
scheduled drafts also contribute their TopK experts and use the pool computation.
Padding rows never contribute. Any batch containing prefill uses native routing
for the whole batch, since offload already loads all experts for prefill.
Mixed or short verification retains the eager fallback; supported uniform
verification batches can replay a full decode graph. Draft-model execution,
profiling, and incompatible routers use native routing.

For the algorithm, input constraints, and tests, see the
[expert-pool operator document](https://github.com/vllm-project/vllm-ascend/blob/159767fb7d15bdc21002737c459fe35d1fb4535c/vllm_ascend/ops/triton/docs/deepseek_expert_pool.md).

<span id="engram_config"></span>**engram_config: local storage and shared pools**

Configure Engram in one `--additional-config` object. Generic storage options
reuse vLLM's `EngramConfig` defaults and validation. For example,
`{"engram_config":{"cpu_offload":true}}` retains Host UVA, while
`cpu_offload=false` selects HBM. Neither form creates a shared pool.

Choose at most one pool, with `cpu_offload=true`:

- `embedded_pool`: serving workers contribute table shards directly. Its fields
  are `store_url`, `world_size`, `contribute`, and optional `timeout_seconds`.
  Their semantics are documented below. A2/A3/A5 select their own data paths.
- `standalone_pool`: connect to independently launched owners. Supply
  `endpoints: ["OWNER_HOST:29500"]`, or multiple endpoints in shard-index order.
  The installed device selects the existing owner backend. On A2/A5, consumers still require
  the existing node-local DP/PCP sharing topology. Advanced owner-client options
  (`capacity`, `library_path`, `listen_port`, `local_comm_res`) remain
  available. Optional `timeout_seconds` controls the owner control-socket
  connection and RPC timeout. When omitted, existing A2/A5 (120 seconds) and
  A3 (30 seconds) defaults are preserved. It is not a pool readiness deadline.

```bash
# Local Host UVA, without a shared pool:
--additional-config '{"engram_config":{"cpu_offload":true}}'

# MemFabric embedded pool consumer (contributors set contribute=true):
--additional-config '{"engram_config":{"cpu_offload":true,"embedded_pool":{"store_url":"tcp://D_HOST:18500","world_size":16,"contribute":false}}}'

# Independent owner consumer; start the owner using its existing launch command:
--additional-config '{"engram_config":{"cpu_offload":true,"standalone_pool":{"endpoints":["OWNER_HOST:29500"]}}}'
```

Generic options inherit the upstream Engram configuration; explicitly supplied
fields in this object take precedence. Inputs are normalized before upstream
Engram validation. Only one shared pool may be configured per instance; model
and backend requirements continue to use their existing validation. Other
additional configuration keys are preserved.

**embedded_pool: MemFabric worker pools**

Set `cpu_offload=true` and configure `embedded_pool` inside
`additional_config.engram_config`. Serving workers contribute table shards directly.
No separate owner process is required. The hardware selects A2 AI CPU RDMA,
A5 AI CPU URMA, or A3 mapped lookup with fused dequantization. The existing
[independent-owner configuration](../feature_guide/shared_engram.md) remains
available through `standalone_pool`; do not mix standalone-pool fields with
worker-pool fields. With neither pool selected, DeepSeek V4.1 native MXFP8
tables on A5 (TP=1, PCP=1, DP>1 without sleep mode) automatically use DeepEP
shared host storage with NPU-sharded scales when the installed `deep_ep` wheel
implements `EngramBuffer(use_cpu_rdma_storage=True)`; all other local
CPU-offload configurations continue to use HostRegister UVA.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `store_url` | str | Required | `tcp://host:port` on a participating host. All workers must reach this single native ConfigStore port (in `[1, 65535]`). |
| `world_size` | int | Required | Exact total number of model workers across all engines in this pool, including consumers. This is not an engine count or maximum capacity. |
| `contribute` | bool | Required | `true`: this engine's workers allocate and load equal table shards. `false`: zero-capacity readers. At least one worker must contribute. |
| `timeout_seconds` | int | `1800` | Native MemFabric membership and loading synchronization timeout, in seconds. |

MemFabric automatically assigns pool ranks and discovers contributors through
its native ConfigStore. One worker on the store host starts the store; it may
be a consumer.

Workers use distinct physical NPUs within a pool. On A2, every participating
host/PID namespace needs at least two NPU workers for the local DRAM peer-endpoint
path. Host worker counts may differ. These settings do not replace NPU/RDMA
network configuration.

For **2P1D with P1=4, P2=4, D=8 workers**, D contributes the complete table:

```bash
# Both P instances (same settings, regardless of which host runs them):
--additional-config '{"engram_config":{"cpu_offload":true,"embedded_pool":{"store_url":"tcp://D_HOST:18500","world_size":16,"contribute":false,"timeout_seconds":2400}}}'

# D instance:
--additional-config '{"engram_config":{"cpu_offload":true,"embedded_pool":{"store_url":"tcp://D_HOST:18500","world_size":16,"contribute":true,"timeout_seconds":2400}}}'
```

Use a reachable address of D in place of `D_HOST`. Merge these keys into any
other additional configuration. To let P and D jointly contribute, set
`contribute=true` on all engines. To keep independent replicas, give each pool
a distinct store URL, set its own total worker count, and enable contribution
within it. Engram pool configuration does not configure P/D KV transfer.

Use the same checkpoint and table layout for all members.
Real weights require lazy indexed safetensors loading (`auto`/`safetensors`
with strategy `lazy` or unset); sleep mode and PP > 1 are unsupported.

Start participating engines concurrently: membership and table readiness wait
for all `world_size` workers. For staggered P/D startup, set
`engram_config.embedded_pool.timeout_seconds=2400` on each engine. This is passed to the native
Offload group for membership and table-load synchronization. The default is
1800 seconds.

For existing native callers that do not use `Offload.join`,
`MF_GROUP_JOIN_MAX_TIMEOUT` still controls group waits with a **120-second**
fallback. These are per-operation waits, not an end-to-end startup deadline.
Backend connection and vLLM engine-ready timeouts remain independent.

Membership is fixed for the pool lifetime. Contributors and the coordinator
must remain alive while consumers use the pool. Independent rejoining and
elastic P/D scaling are unsupported; a failed member requires coordinated
pool reinitialization. Use a new store URL when overlapping deployments.

<span id="runtime_guard"></span>**runtime_guard**

Runtime Guard provides online anomaly detection, structured incident reports, and optional native KV cache dump. See the [Runtime Guard](../feature_guide/runtime_guard.md) for usage and the [runtime_config reference](./runtime_config.md) for JSON fields.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `runtime_config_path` | str | `None` | Path to `runtime_config.json`. When omitted, vLLM Ascend uses `<cwd>/runtime/config/runtime_config.json` (created with defaults on first start). |
| `runtime_config_hot_reload` | bool | `False` | Enable hot-reload (startup-only; not a JSON field). `false` = static config after startup. |
| `runtime_config` | dict | `None` | Startup overlay: `defaults ← runtime_config`. Bootstrap overwrites the JSON file with this effective config. Hot-reload re-reads the JSON file only. |
| `runtime_report_dir` | str | `None` | Report and KV dump root. Default `<cwd>/runtime/report`. |
| `runtime_dump_dir` | str | `None` | Seed `dump.dump_dir` at startup; JSON hot-reload of `dump.dump_dir` wins afterwards. |

Example (online):

```bash
vllm serve Qwen/Qwen3-8B --additional-config '{
  "runtime_config_path": "/data/runtime/config/runtime_config.json",
  "runtime_config_hot_reload": true,
  "runtime_config": {
    "detector": {
      "token_repeat": { "enabled": true, "on_trigger": ["report", "dump_kv"] }
    },
    "dump": { "auto_max_times": 3 }
  }
}'
```

Design / ops (analysis branch): `docs/source/developer_guide/Design_Documents/runtime_guard_{design,ops}.md`.

**xlite_graph_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Whether to enable Xlite graph mode. See [Using XliteGraph](../feature_guide/graph_mode.md#using-xlitegraph) for the supported models, the decode-only vs. full-mode distinction, and examples. |
| `full_mode` | bool | `False` | Token budget sizing for the Xlite runtime. Batches are routed by token count: those within the budget run on the xlite runtime, larger ones fall back to the runnable under ACLGraph. By default (`False`), the budget is sized for decode steps (`max_num_seqs × (1 + num_speculative_tokens)`), so prefill and large mixed batches typically fall back. When `True`, the budget is `max_num_batched_tokens`, so Xlite handles prefill and decode alike, ACLGraph capture is not used, and `--enforce-eager` is recommended (unless speculative decoding is configured, etc.). Since v0.28.0, routing is by token count instead of the batch attention state. |

**finegrained_tp_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `oproj_tensor_parallel_size`     | int  | `1` | The custom tensor parallel size of `o_proj`.     |
| `mlp_tensor_parallel_size`       | int  | `1` | The custom tensor parallel size of `mlp`.       |
| `lmhead_tensor_parallel_size`    | int  | `1` | The custom tensor parallel size of `lm_head`.    |
| `embedding_tensor_parallel_size` | int  | `1` | The custom tensor parallel size of `embedding`. |
| `shared_expert_tensor_parallel_size` | int | `1` | Independent shared-expert TP along DP. Requires graph-dispatched PD decode with global TP=PCP=DCP=PP=1. See [shared-expert TP](../feature_guide/Fine_grained_TP.md#shared-expert-fine-grained-tp). |
| `qkv_iproj_tensor_parallel_size`  | int  | `1` | The custom tensor parallel size of QKV input projections. See [QKV IProj preconditions](../feature_guide/Fine_grained_TP.md#preconditions-for-qkv-iproj-tp). |
| `gproj_tensor_parallel_size` | int | `1` | Independent Kimi full-rank output-gate projection TP. Requires the Kimi graph-decode conditions in [QKV IProj preconditions](../feature_guide/Fine_grained_TP.md#preconditions-for-qkv-iproj-tp). |

**ascend_compilation_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_npugraph_ex`               | bool | `True` | Whether to enable npugraph_ex backend.                                                 |
| `enable_static_kernel` | bool | `False` | Whether to enable static kernel. Suitable for scenarios where shape changes are minimal and some time is available for static kernel compilation. Works under both full-graph and piecewise cudagraph modes. |
| `enable_super_kernel` | bool | Inherits `enable_static_kernel` | Whether to enable Super Kernel optimization. When omitted, it follows `enable_static_kernel`; set it explicitly to override that behavior. Super Kernel requires static kernel. |
| `fuse_norm_quant`  | bool | `True` | Whether to enable fuse_norm_quant pass. |
| `fuse_qknorm_rope` | bool | `True` | Whether to enable fuse_qknorm_rope pass. If Triton is not in the environment, set it to False. |
| `fuse_muls_add` | bool | `True` | Whether to enable fuse_muls_add pass.|

**ascend_warmup_config**

Both warmups run on a background thread during weight loading. The worker waits for them at the end of model loading, before memory profiling and KV cache allocation.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_early_kernel_warmup` | bool | `False` | Compile the rejection sampler, penalty, and RMS norm Triton warmup kernels while weights load, so the regular kernel warmup hits the Triton cache. |
| `enable_early_nz_warmup` | bool | `False` | Pay the one-time lazy initialization of the first NZ format cast while weights load. Independent of the quantization scheme. |

**eplb_config**

Accepts `load_collection_phase`, `mode`, `expert_placement_path`, and `stair_config`.
Configure upstream EPLB through `--enable-eplb` and `--eplb-config`. Ascend uses the STAIR policy by
default and moves expert weights asynchronously over HIXL when it is available
on every EPLB rank, falling back to Gloo CPU staging otherwise. Select
`default` or `stair` only through the upstream `--eplb-config.policy` option.
See the
[EPLB tuning suggestions table](../feature_guide/expert_parallelism_load_balancer.md#tuning-suggestions)
for the advanced STAIR fields and their defaults.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `load_collection_phase` | str | `"all"` | Select `"all"`, `"prefill"`, or `"decode"` load submission. Only effective with the STAIR policy; a value other than `"all"` requires `--enable-eplb`. Not supported with `data_parallel_size > 1` yet: such deployments force the value back to `"all"` with a startup warning. Any batch containing a prefill request is classified entirely as prefill. |
| `mode` | str | `"dynamic"` | Select `"dynamic"` or `"static"`. `"dynamic"` runs runtime load collection and asynchronous expert rearrangement; `"static"` loads expert weights directly according to a `version: 1` placement snapshot from `expert_placement_path` without expert rearrangement, skipping runtime load recording unless `log_balancedness=true` (requires `--enable-eplb` and `expert_placement_path`). |
| `expert_placement_path` | str | `None` | JSON file path on global rank 0's host for expert placement snapshots. When `mode="dynamic"`, committed placements are atomically exported whenever a rearranged layout achieves a new lowest observed whole-model peak-to-mean rank-load ratio before the next rearrangement (requires one EP group per PP stage covering all worker ranks). When `mode="static"`, required input snapshot path. Requires `--enable-eplb` and elastic EP disabled. |
| `stair_config` | dict | `{}` | Advanced STAIR policy tuning. See the [EPLB tuning suggestions table](../feature_guide/expert_parallelism_load_balancer.md#tuning-suggestions) for all fields, defaults, and ranges. |

<span id="scheduler_config"></span>**scheduler_config**

The legacy top-level keys `recompute_scheduler_enable` and `short_request_first_config` remain supported during the migration period, but are deprecated. If both formats provide the same field, the value in `scheduler_config` takes precedence.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `recompute_scheduler_enable` | bool | `False` | Whether to enable the recompute scheduler. **Only valid on PD-disaggregated D nodes** (`kv_role` is `kv_consumer`). **Do not enable on P nodes or in PD-mixed mode** (no `kv_transfer_config`, `kv_role` is `kv_producer`, or `kv_role` is `kv_both`); startup will fail with a clear error. |
| `decoder_append_prefill_enable` | bool | `False` | Whether to enable local prefix-cache admission for Decoder Append-Prefill on PD-disaggregated D nodes (`kv_role` is `kv_consumer`). Requires `--enable-prefix-caching` on the Decoder and `--enable-decoder-append-prefill` on the proxy. See [Decoder Append-Prefill](../feature_guide/decoder_append_prefill.md) for details. |
| `short_request_first_config` | dict | `{}` | Configuration options for ShortRequestFirst prefill scheduling on FCFS synchronous or asynchronous, PD-prefill (P), or PD-mixed nodes. |
| `batch_job_sched_config` | dict | `{}` | Configuration options for the batch-job-aware scheduler. See [Batch-Job-Aware Scheduler](../feature_guide/batch_job_aware_scheduler.md) for details. |
| `dyntra_lb_config` | dict | `{}` | Configuration options for DyntraLB load balancing on PD-disaggregated decode nodes. |

**scheduler_config.dyntra_lb_config**

DyntraLB balances decode requests across data-parallel ranks. It is supported only on
PD-disaggregated decode nodes (`kv_role="kv_consumer"`) with `data_parallel_size > 1`.
`dyntra_lb_config.enabled` and `recompute_scheduler_enable` are independent sibling
settings; enabling both selects the combined DyntraLB recompute scheduler.
For deployment requirements, tuning, and diagnostics, see the
[DyntraLB guide](../feature_guide/dyntra_lb.md).

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Enable DyntraLB and select a DyntraLB-aware scheduler. |
| `mode` | str | `"dynamic"` | Use `"static"` or `"dynamic"` activation. |
| `start_step` | int | `250` | First completed engine-step snapshot allowed to generate a plan. |
| `end_step` | int | `-1` | Exclusive final snapshot step; `-1` means no upper bound. |
| `bubble_threshold` | float | `5.0` | Minimum maximum-to-average rank-load difference required to modify scheduling. Values greater than or equal to `1` are KV-cache blocks; values below `1` are normalized ratios. |
| `long_req_block_threshold` | int | `700` | In dynamic mode, a newly added request above this block count activates balancing. The default threshold corresponds to approximately 89,600 tokens when `block_size=128`. |
| `dynamic_max_step` | int | `256` | Stop dynamic balancing after this many active steps without another newly added long request. |
| `enable_diagnostics` | bool | `False` | Enable verbose logs for feature validation and debugging only. It is disabled by default and should remain disabled in production. |

**rejection_sampler_config**

Set `enable_entropy_verify=true` with `speculative_config.rejection_sample_method="standard"` (the default) or `"block"`. In block mode, [Entropy Verify](../feature_guide/speculative_decoding.md#entropy-verify) relaxes the acceptance threshold for each draft prefix.

> **Note**: Entropy verify improves speculative decoding performance (higher acceptance rate, lower latency) at the cost of reduced sampling precision. A larger `posterior_alpha` makes the adjustment more aggressive — it further lowers the acceptance threshold for high-entropy tokens, improving throughput but degrading output quality. Users should tune these parameters based on their specific model weights and application scenario to find the right trade-off between performance and precision.

Setting the legacy `enable_block_verify` flag to `true` fails at startup. To use block verification, set `speculative_config.rejection_sample_method="block"`.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_entropy_verify` | bool  | `False` | Whether to enable entropy verify mode. Entropy verify adjusts the acceptance threshold based on the entropy of the target distribution — higher entropy (uncertain) tokens get a lower threshold (easier to accept), while lower entropy (confident) tokens get a stricter threshold. |
| `posterior_threshold`   | float | `0.95`  | Upper bound for the entropy-adjusted acceptance threshold. Must be in (0, 1]. The effective threshold is `min(exp(-entropy * posterior_alpha), posterior_threshold)`. |
| `posterior_alpha`       | float | `0.4`   | Scaling factor for entropy in the threshold computation. Must be >= 0. Higher values make the threshold more sensitive to entropy — high-entropy tokens become much easier to accept, improving performance but reducing precision. |

**scheduler_config.short_request_first_config**

ShortRequestFirst is a waiting-queue policy for FCFS synchronous or asynchronous scheduling on prefill and PD-mixed paths. It does not support custom `scheduler_cls` overrides, diffusion scheduling, batch-job-aware scheduling, or PD-disaggregated D-node scheduling. See [ShortRequestFirst Prefill Scheduling](../feature_guide/short_request_first.md) for usage, behavior, and tuning guidance.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled`                | bool  | `False` | Whether to enable ShortRequestFirst scheduling. |
| `threshold`              | int   | `256`   | Prompt-length threshold (tokens). Requests with `num_prompt_tokens <= threshold` are treated as short prefills and prioritized over long prefills. |
| `short_queue_policy`     | str   | `"fcfs"` | Set `enabled` to `true` and this field to `"sjf"` to admit short prefills by increasing token count at enqueue time. Keep `--scheduling-policy fcfs`. The default `"fcfs"` uses arrival order. Recovery and long requests keep their existing order. |
| `long_max_wait_ms`       | float | `0.0`   | Maximum time a long prefill may wait behind short prefills before it can be promoted ahead of them. `0` disables long-request promotion and keeps strict short-request priority. |

With `short_queue_policy="sjf"`, ShortRequestFirst disables an active `cache_aware_admission_window` and logs a warning. This prevents cache-aware reordering from resetting the `long_max_wait_ms` timer. The default `"fcfs"` leaves the window unchanged. Both policies preserve the prefix caching setting.

**scheduler_config.batch_job_sched_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Enable the batch-job-aware scheduler. |
| `max_jobs` | int | `20` | Maximum number of tracked jobs. `0` means unlimited. |
| `reserve_margin_blocks` | int | `2` | Extra block margin added to the KV cache reserve as safety buffer. |
| `reserve_max_blocks` | int | `8` | Maximum number of blocks that can be reserved. |
| `low_available_tokens_threshold` | int | `4096` | Threshold for prioritising long vs short decode jobs. When available tokens > threshold, long decode jobs are prioritised; when ≤ threshold, short decode jobs are prioritised. |
| `short_decode_token_threshold` | int | `32` | Threshold for classifying a job as "short decode". |

<span id="rl_config"></span>**rl_config**

`rl_config` is a one-click RL mode switch. When `enabled` is `true`, it refreshes the global Ascend configuration on every initialization, forces `AscendConfig.weight_nz_mode=0`, sets `VLLM_SERVER_DEV_MODE=1`, and removes the `expandable_segments` entry from `PYTORCH_NPU_ALLOC_CONF` with an informational log. These fixed RL behaviors are not configurable as `rl_config` sub-fields. When `enabled` is `false`, all other sub-fields are ignored.

When RL mode is enabled, its fixed NZ setting takes precedence over the top-level `weight_nz_mode` configuration. `VLLM_BATCH_INVARIANT=1` remains enabled when `rl_config.enable_batch_invariant` is false.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Master switch for RL mode. When `true`, all RL best-practice defaults below are applied. |
| `sleep_mode_extra_cleanup` | bool | `False` | Same-device mode. Enables HCCL process-group release + ACL graph workspace cleanup during sleep, returning more NPU memory to the trainer at the cost of increased wakeup latency. This option is available only under `rl_config`; the former top-level `enable_sleep_mode_extra_cleanup` key has been removed. |
| `enable_training_consistency` | bool | `False` | Both modes. Enables the FA3 attention backend used for training-inference consistency. Requires the `flash_attn_npu_v3` package and does not implicitly enable batch invariance. |
| `enable_batch_invariant` | bool | `False` | Both modes. Provides an additional way to enable batch-invariant deterministic computation: when `true`, sets `VLLM_BATCH_INVARIANT=1` before workers are started. Worker-side batch-invariant initialization then sets `HCCL_DETERMINISTIC=strict` and `LCCL_DETERMINISTIC=1`. When `false`, an existing `VLLM_BATCH_INVARIANT` environment setting is preserved. Requires building vllm-ascend from source with `COMPILE_CUSTOM_KERNELS=1`; RL mode already forces `weight_nz_mode=0`. |

**Deployment modes**

- **Same-device mode** (sleep/wake + IPC weight transfer): the inference engine and trainer share the same NPU card. Use `enable_sleep_mode=True` and optionally `sleep_mode_extra_cleanup=True` for extra memory.
- **Cross-device mode** (pause/resume + HCCL weight transfer): the inference engine and trainer use different NPU cards. Use `--weight-transfer-config '{"backend": "nccl"}'`.

**Example (online, same-device):**

```bash
vllm serve DeepSeek-V4 \
    --enable-sleep-mode \
    --enable-return-routed-experts \
    --weight-transfer-config '{"backend": "ipc"}' \
    --additional-config '{"rl_config": {"enabled": true, "enable_training_consistency": true, "enable_batch_invariant": true, "sleep_mode_extra_cleanup": true}}'
```

**Example (online, cross-device):**

```bash
vllm serve DeepSeek-V4 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --additional-config '{"rl_config": {"enabled": true}}'
```

**Example (offline):**

```python
from vllm import LLM

llm = LLM(
    model="DeepSeek-V4",
    enable_sleep_mode=True,  # same-device mode only
    additional_config={
        "rl_config": {
            "enabled": True,
            "enable_training_consistency": True,
            "enable_batch_invariant": True,
        },
    },
)
```

**Migration guide**

| Before | After |
| ------ | ----- |
| `export VLLM_ASCEND_ENABLE_NZ=0` | `"rl_config": {"enabled": true}` |
| `export VLLM_SERVER_DEV_MODE=1` | `"rl_config": {"enabled": true}` |
| `export VLLM_BATCH_INVARIANT=1` | `"rl_config": {"enabled": true, "enable_batch_invariant": true}` |
| `--attention-backend FLASH_ATTN` for FA3 consistency mode | `"rl_config": {"enabled": true, "enable_training_consistency": true}` |
| top-level `"weight_nz_mode": 0` for RL | `"rl_config": {"enabled": true}` |
| top-level `"enable_sleep_mode_extra_cleanup": true` | `"rl_config": {"enabled": true, "sleep_mode_extra_cleanup": true}` |

### Example

An example of additional configuration is as follows:

```python
{
    "finegrained_tp_config": {
        "oproj_tensor_parallel_size": 8,
        "mlp_tensor_parallel_size": 8,
        "lmhead_tensor_parallel_size": 8,
        "embedding_tensor_parallel_size": 8,
    },
    "multistream_overlap_shared_expert": True,
    "rejection_sampler_config": {
        "enable_entropy_verify": True,
        "posterior_threshold": 0.95,
        "posterior_alpha": 0.4,
    },
    "refresh": False
}
```

### KV pipeline parallelism (KVPP)

Set `enable_kvpp: true` in `--additional-config` to distribute persistent KV-cache layers across TP and PCP ranks within the same DP replica and PP stage. The group size is TP × PCP: TP4 + PCP2 uses eight ranks, and TP1 + PCP2 also enables KVPP. DP replicas and PP stages use separate groups.

KVPP supports non-hybrid MLA/SFA models with eager execution or `PIECEWISE` graphs. Full graph modes and DCP are not supported. For `PIECEWISE`, set `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`; for eager execution, use `--enforce-eager` instead.

KVPP can be combined with `MooncakeConnectorV2` for P/D disaggregation and `AscendStoreConnector` for KV pooling under the connector-specific restrictions in the [KVPP guide](../feature_guide/kvpp.md#kv-transfer-configuration). Enable KVPP only on the prefill node for P/D disaggregation. `MultiConnector` can combine these connectors; each child must satisfy its own type and role requirements.

PCP gathers prefill KV before cache writes. KVPP layer broadcasts restore prior-forward cache contents before attention; the broadcast decision uses the global scheduled batch rather than PCP-local segment offsets.

### Quantized all-reduce

Quantized communication is lossy and may reduce model accuracy; it is not a lossless speedup. The feature is disabled by default. If accuracy degradation is unacceptable, explicitly set `quantized_all_reduce_config.enable=false` or omit `quantized_all_reduce_config` from `--additional-config` on every worker.

Configure `quantized_all_reduce_config` to enable quantized communication for large BF16 inputs. A2 supports INT8; 950DT Products support INT8 and MXFP8. A3 is unsupported.

#### Recommended parameter values

| Parameter | Valid values and default | Recommendation |
| --- | --- | --- |
| `enable` | `true` or `false`; default `false` | Set `true` to enable quantized all-reduce. |
| `quant_dtype` | `"int8"` or `"mxfp8"`; defaults to `"int8"` on A2 and `"mxfp8"` on 950DT Products | Use INT8 on A2 and MXFP8 on 950DT Products. Users of 950DT Products can explicitly select `"int8"`. |
| `min_numel` | Positive integer; default `16777216` | Start with `16777216` (32 MiB BF16) for both INT8 and MXFP8. If enabling quantized communication degrades performance, raise it to `41943040` (80 MiB) or `83886080` (160 MiB) and compare again. |

The threshold counts elements in each rank's original full BF16 tensor. Quantized communication requires `numel >= min_numel`. Use the same configuration on every worker.

#### Supported configurations

- INT8: TP=2 to 8; BF16 inputs with at least two dimensions and a last dimension of at least 64.
- MXFP8: TP=2/4/8; BF16 inputs with at least two dimensions, a last dimension divisible by 64, and a flattened row count divisible by the communication group size.
- TP=1 bypasses communication. Inputs outside the supported tensor conditions use ordinary all-reduce.
- MXFP8 requires matching `torch_npu`/CANN versions providing `torch_npu.npu_dynamic_mx_quant` and `torch_npu.npu_anti_mx_quant`.

#### INT8 example

```json
{
    "quantized_all_reduce_config": {
        "enable": true,
        "quant_dtype": "int8",
        "min_numel": 16777216
    }
}
```

#### MXFP8 example (950DT Products)

Omitting `quant_dtype` selects MXFP8 on 950DT Products:

```json
{
    "quantized_all_reduce_config": {
        "enable": true,
        "min_numel": 16777216
    }
}
```

## GDN internal prefill checkpoints

Enable with `--additional-config '{"gdn_internal_prefill_checkpoints": true}'`.
It is disabled by default. On supported A2/A3 paths, checkpoint prefill uses the
fused FLA kernel when available and falls back to Triton otherwise. Other
adaptor families keep the existing prefill fallback.

The option requires prefix caching in align mode, BF16 GDN layers with K=V=128,
PCP=1 and no ubatching. For an eager non-pooled `MooncakeConnectorV2`
producer, it also requires `kv_role=kv_producer`, `prefill` and `decode`
topologies, the default scheduler, sparse retention and PCP=DCP=1. The producer
publishes one terminal GDN or PLE state page per group for the decoder, while MTP
scratch pages remain local. Decode behavior is unchanged.

Legacy transfer and speculative scheduling modes that cannot preserve the
checkpoint boundary keep the existing prefill fallback.

Validate correctness, quality and performance on the deployment hardware before deploying in production.

## Experimental MegaTree decoding

For a BF16 Qwen3.5 hybrid target and a DFlash2 draft on Model Runner V2,
add the following options to the target server command. Replace the draft path
with the DFlash2 checkpoint that includes the transition codebooks.

```bash
--speculative-config '{"method":"dflash","model":"/path/to/dflash2","num_speculative_tokens":15}' \
--additional-config '{"tree_spec_config":{"budget":32}}' \
--no-enable-prefix-caching
```

DFlash2 uses 15 prediction positions. The example selects up to 32 non-root
nodes across those positions, so the target verifies up to 33 tokens per
request including the root. The draft forward still uses 16 tokens.

Set `tree_spec_config.budget` to an integer from 1 to 128. A larger tree
requires more target KV and recurrent state storage. Use
`"tree_spec_config": {}` to match the node count to the draft depth (15).
Omit the entire `tree_spec_config` key to disable MegaTree.

| Tree option | Type and default | Behavior |
| --- | --- | --- |
| `qsa_chain_segments` | `"off"`, `"validate"`, or `"enabled"`; default `"off"` | Experimental eager DFlash QSA chain transactions on explicitly supported target states. |
| `qsa_canonical_no_journal` | `"off"`, `"validate"`, or `"enabled"`; default `"off"` | Experimental native-linear QSA cache policy only when every actual local request is a canonical chain. |

The chain candidate reuses the existing sparse indexer, compression and GBSA
for ancestor-chain segments. It copies the small runtime parent matrix to the
host once per target forward and shares the resulting plan across QSA layers.
It requires unique physical cache writes within each segment; unsupported
layouts or mixed ordinary/tree batches retain the general-tree reference.
The default leaves the existing execution path unchanged.

Use `"qsa_chain_segments":"validate"` only in a bounded correctness window.
It runs the general-tree reference and candidate on the same layer inputs,
compares every node's cache snapshot bitwise, and compares attention/gate
outputs with `atol=0.01, rtol=0.01`. Validation records and the first mismatch
are emitted as `QSA_CHAIN_VALIDATION` log records; a mismatch fails the request.
Unsupported batches are recorded as fallbacks, not successful validation.
This mode performs extra computation, snapshots and synchronization and must
not be used for performance measurements. `"enabled"` selects the candidate
without the double computation; it still contains conservative safety guards
and requires independent device correctness and performance evidence.

The separate canonical candidate keeps the same sparse indexer/compression/GBSA
and explicit tree-metadata connector behavior, but leaves rejected future rows
physically present, as ordinary linear speculation does. Accepted lengths,
causal visibility and the native sufficiently sized raw ring prevent those
rows from becoming visible before they are overwritten. It does not bypass
GDN/PLE transactions, change the tree, or change sampling. Mixed or branched
batches retain the configured chain/general transaction.

Canonical `validate` uses a separate contract: per-query outputs are compared
first, then accepted main rows, legally completed compressed groups, and all
raw/RoPE rows needed by the next open compression group are compared bitwise
at commit. It deliberately does not require invisible future rows to match a
physically rolled-back cache. `QSA_CANONICAL_VALIDATION` status
`outputs_passed_pending_commit` is not a complete pass; only `passed` at the
`accepted_visible_state` phase completes that validation step. This does not
relax the per-node snapshot checks of `qsa_chain_segments="validate"`.

For experimental target-tree GDN preprocessing, set
`tree_spec_config.gdn_fused_preprocessing` (boolean, default `false`) to `true`.
It retains Q/K normalization, sigmoid beta and decay-gate intermediates in FP32
inside the tree recurrence. It requires BF16 QKV, FP32 recurrent state/constants,
128-wide heads and explicit target-state fused-GDN capability. Both MTP and
DFlash2 use the same target-only option; ordinary native fusion is unchanged.
`tree_spec_config.gdn_norm_epsilon` is a positive finite float (default `1e-6`)
passed explicitly to the candidate normalization. This value is an experimental
assumption; the native fused Python ABI does not expose its epsilon. Numerical
agreement on a bounded operator matrix does not establish exact native parity or
whole-model correctness. Leave the option disabled to retain prior tree behavior.

Use FA3 with custom mask support and a single pipeline stage without context
parallelism. Use greedy decoding or temperature sampling with top_p=1, min_p=0
and top_k disabled. Logit processors and output logprobs are unsupported.

### Qwen4 MTP terminal trees

Experimental BF16 Qwen4 targets can reuse their own MTP weights to propose a
terminal-fork tree on Model Runner V2. No separate DFlash checkpoint is required.
The MTP depth is the number of sequential draft steps; the tree budget is the
number of non-root candidates verified by the target. They are independent.

For one MTP step and two terminal candidates, add:

```bash
--enforce-eager \
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"enforce_eager":true,"use_local_argmax_reduction":false,"draft_sample_method":"greedy"}' \
--additional-config '{"tree_spec_config":{"budget":2}}'
```

The target verifies the root and two distinct children in this example. The
retained greedy child and additional terminal candidates share the same MTP
forward. Accepted GDN, PLE and QSA state follows the selected ancestry rather
than the flattened candidate order. Omitting `tree_spec_config` retains
ordinary chain MTP.

| Setting | Type and default | Constraint |
| --- | --- | --- |
| `tree_spec_config.budget` | Integer or `null`; default `null` uses the MTP depth | From 1 to 128 and at least the MTP depth |
| `tree_spec_config.gdn_fused_preprocessing` | Boolean; default `false` | Experimental FP32 GDN preprocessing described above |
| `tree_spec_config.gdn_norm_epsilon` | Float; default `1e-6` | Positive and finite; relevant when GDN preprocessing is enabled |
| `tree_spec_config.ple_fused_convolution` | Boolean; default `false` | Experimental fused PLE path described below |
| `tree_spec_config.qsa_strided_row_copy` | Strict boolean; default `false` | Experimental strided gather/scatter for target-owned QSA tree journals; requires explicit target state support and eager execution |

The target must explicitly support MTP tree state, BF16 and eager execution.
The draft must use fixed-depth greedy proposals and full vocabulary logits.
Target PP, PCP and DCP must be one; graph capture and early-exit or adaptive
draft depths are rejected. Prefix caching requires the target's explicit tree
APC capability. Asymmetric Mooncake PD additionally needs matching raw-ring
capacities and the
[canonical convolution-history contract](../feature_guide/qwen4_canonical_conv_history.md).
Keep the producer's ordinary MTP configuration independent of the decoder tree.

This feature remains experimental. Short fixed-output smoke tests do not
establish complete-answer quality, and acceptance statistics alone do not
establish a throughput or TPOT improvement. Validate quality and the complete
workload on the intended hardware before deployment.

## Qwen4 raw indexer rings in asymmetric PD

Qwen4's raw QSA indexer is a request-local circular cache. Its native capacity
is a power of two large enough for the compression group plus all target
verification rows. A target-only prefill producer and a speculative decode
consumer can therefore require different capacities even with the same
`--block-size`. Whole-page PD transfer requires both peers to use the same
physical capacity and layout; removing the connector's size guard is unsafe.

On verified native QSA versions, set an explicit typed capacity contract on
**both** peers without enabling speculation on the producer:

```json
{
  "qsa_raw_cache_config": {
    "capacities_by_ratio": {"4": 16, "128": 256}
  }
}
```

The mapping keys are compression ratios. Values are strict positive integer
powers of two and must be at least the native capacity required by the current
verification budget. Boolean, floating-point, and string capacity values are
rejected. The example covers compression ratios 4 and 128 with verification
budgets up to 7; a larger tree budget may require larger values.

For a conservative common floor, use
`"qsa_raw_cache_config": {"minimum_capacity": 256}`. The actual capacity is
`max(native_required, minimum_capacity)` for ratios without an explicit entry.
A floor does not shrink larger native requirements; operators must still choose
a sufficient common contract on both peers. Explicit entries below the floor
or below the native requirement fail validation. Missing configuration preserves
the native behavior.

The setting changes real ring allocation, block alignment, metadata and modulo
slot mapping together. It does not change draft depth, enable a proposer on P,
or reinterpret a smaller remote page as a larger local page. The existing PD
size guard remains active for all transfers. Native QSA block-alignment support
is required; older QSA implementations reject an explicit override.

Changing capacity changes cache layout. Restart both peers with the matching
contract and rebuild caches; do not reuse cached pages or persisted APC objects
created with a different ring capacity. The reservation increases raw-ring memory
and can affect attention block-size alignment; measure these effects separately
from speculative decoding benefits.


## DFlash PD auxiliary tails

`dflash_aux_config` is an explicit opt-in for independent target auxiliary
features, including a producer whose speculator remains MTP. Existing MTP aux
outputs cannot describe a separately trained DFlash feature schema. The default
does not capture, write or import these objects.

Both roles must use the same `source` (`hc_mean` or `hc_mix`), resolved positive
`layer_ids`, `hidden_size`, `window` (1–2048), `namespace`, and absolute
`shared_directory` visible inside both containers. `timeout_s` is the positive
finite native object-store read/write deadline (default 60). For example:

```json
{"dflash_aux_config":{"enabled":true,"source":"hc_mix","layer_ids":[20,24,28,32,36],"hidden_size":2048,"window":2048,"namespace":"qwen4-dflash","shared_directory":"/shared/dflash-aux","timeout_s":60}}
```

Indices are already resolved model capture indices, not unchecked checkpoint
layer numbers. Select the source required by the draft checkpoint; `hc_mix` and
`hc_mean` are different features. This path currently requires Mooncake pull,
an eager producer capture implementation and the matching consumer importer.
It is a development integration until end-to-end hardware validation is complete.

P bounds local APC reuse at a legal checkpoint before the required tail so the
tail is recomputed; upstream also disables external KV reads for this bounded
request. This retains reuse of the earlier prefix. P's returned descriptor is
only a locator bound to its request incarnation. D validates the manifest and
every native BF16 object before projection, then waits for the device event
before using the private draft bank. Serialization callbacks are not ACKs.
Only aux-enabled Qwen4 DFlash draft groups use native
`rebuilt_by_replay=True` to disable local draft-prefix sharing and retain at
least one extra token so the complete `[E-window,E)` history has writable
private slots. Target APC and ordinary MTP policies are preserved. Partial-tail
copy-on-write alone does not make the entire imported history exclusive.

The shared directory holds immutable request-incarnation objects; deployment
owners must retain objects until all readers finish and clean up expired data.


## Experimental fused target-tree PLE convolution

`tree_spec_config.ple_fused_convolution` is a strict boolean, default `false`.
For supported eager BF16 MTP or DFlash2 target trees, opting in replaces only the PLE tree output
calculation with the separate single-launch candidate. Existing history gathering
and APC/accepted-path commit remain unchanged. With an outer residual, the
operator includes both residual additions; callers do not add them a second time.
Without an outer residual it returns activated convolution, preserving prior
transaction semantics. Other rows continue through the existing dispatcher.

The candidate supports positive BNC, BF16 inputs/history/weights, integer parents,
kernel sizes2..4 and dilation1..3. Unsupported static kernel/dilation settings
are rejected at tree initialization, and the operator rejects unsupported runtime
shape/dtype/device combinations. No silent Torch fallback is used when enabled.
This caller option is preparation for validation: the kernel's complete planned
validation and whole-model lifecycle/performance checks must finish before use.
Default-off requests keep the existing Torch tree path.


The target model state must explicitly advertise the corresponding
`supports_fused_tree_ple` or `supports_fused_tree_gdn` capability. These options
are independent of whether the proposer is MTP or DFlash2; general DFlash tree,
APC and eager-execution requirements still apply. Qwen4 provides the capability,
but standalone MTP-operator evidence does not establish DFlash model accuracy or
PD auxiliary-tail coverage. Missing auxiliary objects, incomplete spans, private
slot violations and incomplete device events remain errors.


`tree_spec_config.qsa_strided_row_copy=true` selects the existing strided row-copy
wrappers for QSA main KV, raw key, raw RoPE-position and compressed-indexer
journals, for both general DFlash2 trees and terminal MTP trees. It is independent
of `gdn_batched_apc_linearization` and does not require MTP. The current supporting
target state is Ascend Qwen4Exp. Unsupported device, dtype, layout or overlapping
storage declines dispatch and retains the original journal copy; kernel launch
errors propagate. In particular, integer RoPE-position caches use the reference
path because the kernel supports BF16/FP32 cache bits only. Tree transactions
remain eager-only. This option changes no acceptance or target verification
semantics. Default `false` preserves reference copies; enable it only for
controlled device correctness and performance comparisons, since fewer copy
calls alone do not prove a speedup.
