# Environment Variables

vLLM Ascend uses the following environment variables to configure the system:

`TASK_QUEUE_ENABLE` is an existing TorchNPU bootstrap setting (`0` or `1`).
The optional FlashInfer Qwen fused MoE bridge currently requires `0`, set before
Python starts. Ascend reads this setting without changing it; `auto` falls back
when it is not `0`. Enable the feature through additional config, not this variable.

For `ASCEND_RT_VISIBLE_DEVICES` and its interaction with `--device-ids`, see
[NPU Device Selection](device_selection.md). The visibility variable is a runtime
setting and remains supported alongside explicit device selection.

Additionally, Ascend uses vLLM's ordinary AOT compilation cache. The upstream
`VLLM_USE_MEGA_AOT_ARTIFACT` option is disabled on Ascend, including when set
to `1`, because Ascend compilation backends do not support its Inductor
artifact format. This prevents startup failures when reusing compilation
caches on newer PyTorch releases. Ordinary AOT caching and ACL Graph modes
remain available; no configuration change is required. Existing Mega AOT
cache entries are bypassed, so the first startup after upgrading may recompile.

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}
