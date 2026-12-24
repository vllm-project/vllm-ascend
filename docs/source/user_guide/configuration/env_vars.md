# Environment Variables

vLLM Ascend uses the following environment variables to configure the system:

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

**Note:** Some environment variables have been migrated to `--additional-config` options and removed from the runtime. Use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

### Ascend 950 cannbot DSL kernels

The offline builder and serving ranks share `VLLM_ASCEND_CBD_CACHE_DIR`. Use a trusted
directory because workers load executable code from it. The default is
`/mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/cache/cbd_dso` when the project
directory exists, otherwise `~/.cache/vllm_ascend/cbd_dso`. Run
`tests/dsv41/a5_smokes/build_verify_stage2_cbd.py` with cannbot DSL 0.8.2 before serving.
By default the wrappers use CBD only during graph capture. Eager calls and
missing kernels use stock operators. Set `VLLM_ASCEND_CBD_EAGER=1` for eager
debugging or lazy warmup. With eager dispatch enabled, setting `VLLM_ASCEND_CBD_ALLOW_LAZY_COMPILE=1`
allows serialized compilation and accuracy checks outside capture during warmup.

Set `VLLM_ASCEND_CBD_CLIPPED_SWIGLU=0` or `VLLM_ASCEND_CBD_RMSNORM_MXQUANT=0`
to disable that family on subsequent dispatches. Both default to 1. After swapping
code or artifacts call `vllm_ascend.ops.cannbot_dsl.clear_cbd_cache()` on every rank
and recapture graphs to apply changes. Leave previously loaded libraries in place.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}
