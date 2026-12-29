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

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}

## Experimental Ascend DeepEP MegaMoE

Set `VLLM_ASCEND_MEGAMOE_BACKEND=deepep` on all four prefill ranks to use
the optional Ascend DeepEP provider with `enable_fused_mc2=2`. The default
is `cann`. The experimental path targets single-node A5 EP4 with W4A8
MXFP weights, SwiGLU and a separate shared expert. Do not enable dynamic
expert reassignment or shared-expert fusion. Leave the variable unset on
the decode instance.

Use a separate Python environment with an ABI-compatible Ascend DeepEP
build exposing `deep_ep_experimental.megamoe` (tested with build
`10aab46`). Check that the installed module exposes `SymmBuffer`,
`mega_moe` and `transform_weights_for_mega_moe`. A package exporting only
`deep_ep` is insufficient. Check SHMEM library resolution on every worker
before deployment. The plugin does not install or patch native libraries.

For the EP4 build, set `DEEPEP_MEGAMOE_EP4_ROUTE=1`. Use
`DEEPEP_MEGAMOE_EP4_MXFP8_DEDUP_COMBINE=0` for BF16 combine or `1` for
MXFP8 combine. Validate accuracy on your workload before enabling MXFP8.
Set `VLLM_ASCEND_DEEPEP_WINDOW=8192` for an 8192-token symmetric buffer
per rank. The default (0) uses the scheduler capacity. A smaller nonzero
window is rejected. Restart workers after changing these process settings.
