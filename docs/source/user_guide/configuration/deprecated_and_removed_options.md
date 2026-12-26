# Deprecated and removed options

This page lists the vLLM Ascend startup options, `additional_config` fields, and environment variables that were deprecated or removed, the release where the behavior changed, and what to use instead. Check it when a version upgrade makes `vllm serve` reject an option that your startup script still passes, or when a setting silently stops taking effect.

Changes to the vLLM core engine arguments are not tracked here. When an upgrade rejects an upstream option, read the [vLLM release notes](https://github.com/vllm-project/vllm/releases) for the version you are moving to.

| Option | Changed in | Behavior at startup | Use instead |
| --- | --- | --- | --- |
| `DYNAMIC_EPLB` and `EXPERT_MAP_RECORD` | v0.32.0 | Deprecated: warns and ignores the variable. Removed without effect in v0.34.0. | `--enable-eplb` and `--eplb-config` |
| Legacy `additional_config.eplb_config` fields: `dynamic_eplb`, `expert_map_path`, `expert_map_record_path`, `num_redundant_experts` | v0.34.0 | Warns and ignores the fields without enabling EPLB. | `--eplb-config` with the supported fields. See [Expert Parallelism Load Balancer](../feature_guide/expert_parallelism_load_balancer.md). |
| `VLLM_USE_V2_MODEL_RUNNER` | v0.34.0 | `VLLM_USE_V2_MODEL_RUNNER=0` fails at startup instead of falling back to Model Runner V1. | Remove the variable. Model Runner V2 is the only runner. |
| `rejection_sampler_config.enable_block_verify` | v0.34.0 | Fails at startup. | `enable_entropy_verify` |
| `additional_config.draft_window_size` | v0.34.0 | Rejected as an unknown key. | Remove it. |
| `disable_padded_drafter_batch` | v0.34.0 | Rejected: vLLM 0.34.0 no longer accepts it. | Remove it. Drafter batches are always padded. |
| Dynamic chunk size CPP: the legacy top-level `profiling_chunk_config` and `scheduler_config.profiling_chunk_config` | v0.34.0 | Rejected. | Remove both keys. |
| `decode_context_parallel_size` greater than 1 for GQA/MQA target models | v0.34.0 | Fails at startup. | Set `decode_context_parallel_size=1`. |
| `scheduler_config.enable_balance_scheduling` and the legacy top-level `enable_balance_scheduling` | v0.33.0 | Deprecated: emits a startup warning. | Keep it `false` (the default) and remove the legacy key. See [Additional Configuration](additional_config.md). |
| Ascend model-level `torch.compile` path | v0.35.0 | Deprecated: emits a startup deprecation warning. Removal is planned for the next release. | Set `VLLM_USE_BREAKABLE_CUDAGRAPH=1` to try Breakable ACLGraph. |
