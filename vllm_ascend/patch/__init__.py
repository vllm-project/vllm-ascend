#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ----------------------------------------------------------------------------------
# This module manage the patch for vllm. There are two folders in this module:
# - platform: contains the patches applied before worker starts. It's called by
#             `vllm_ascend.utils.adapt_patch(is_global_patch=True)` in
#             `vllm_ascend.platform.NPUPlatform.pre_register_and_update()` function.
# - worker: contains the patches applied when worker starts. It's called by
#           `vllm_ascend.utils.adapt_patch(is_global_patch=False)` in
#           each worker's `__init__` function.
#
# Once a new patch is added in vllm-ascend, please add the patch description into this file as well.
# ----------------------------------------------------------------------------------

# What's Patched and how it works:
# --------------------------------
# * platform/patch_dp_supervisor.py:
#   Target: vllm.entrypoints.launchers.dp_supervisor._build_device_ids.
#   Why: Multi-port external load balancing assigns too few devices to each
#        local DP rank when prefill context parallelism is enabled.
#   How: Size each child's device slice using TP * PP * PCP.
#   Related PR: https://github.com/vllm-project/vllm/pull/69664
#   Future plan: Remove once both the release and verified-main pins include the fix.
# --------------------------------
# * platform/patch_kv_cache_admission.py:
#   Target: SlidingWindowManager and ChunkedLocalAttentionManager admission.
#   Why: Logical KV tables include skipped NULL prefix entries and shared blocks
#        that cannot provide recyclable physical capacity for async prefill.
#   How: Shift first-time admission past skipped prefixes and offset existing
#        reservations only by exclusively held, non-NULL blocks. Delegate all
#        other allocation accounting to the original upstream method.
#   Related PR: No upstream physical-block admission patch is available yet.
#   Future plan: Contribute this accounting to vLLM and remove the patch when
#        both supported vLLM versions cover first-time and shared-block admission.
# --------------------------------
# * worker/patch_kda_recoverssm.py:
#   Target: Kimi KDA's KDARecoverSSMCommitContext module binding.
#   Why: The upstream metadata builder imports its CUDA context directly.
#   How: Replace only the context class on GLM workers with RecoverSSM enabled.
#   Related PR: No upstream context-factory extension point exists yet.
#   Future plan: Remove when upstream allows the backend to select the context.
# --------------------------------
# * platform/patch_replayssm_config.py:
#   Target: VllmConfig.validate_mamba_cached_kernel and its Pydantic validator.
#   Why: The paired upstream validator selects KDA RecoverSSM only for Kimi,
#        while Ascend also implements it for GLM-Next.
#   How: Validate GLM's supported execution/cache/PD contract and derive
#        use_kda_recoverssm from the existing use_replayssm flag. Other models
#        and disabled configurations retain the upstream validator.
#   Related PR: No upstream GLM ReplaySSM configuration extension exists yet.
#   Future plan: Remove this patch when upstream supports GLM KDA selection.
# --------------------------------
# * Platform Patch:
# ==========#
# Entries are listed in alphabetical order by file name.
#
# ** 1. File: platform/patch_balance_schedule.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.sched.scheduler.Scheduler`
#   2. `vllm.v1.engine.core.DPEngineCoreProc` (class provided only; the swap
#      is performed by patch_engine_core.py when balance scheduling is enabled)
#    Why:
#       vLLM v1 scheduling currently enables chunkedprefill by default, which processes prefill and decode
#       requests simultaneously in a single scheduling session. This can impact the overall system throughput
#       and performance in some scenarios.
#    How：
#       Set --additional-config '{"enable_balance_scheduling": true}' or
#       set environmental variable VLLM_ASCEND_BALANCE_SCHEDULING=1 (deprecated).
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/29721
#    Future Plan:
#       Remove this patch when vLLM merge the PR.
#
# ** 2. File: platform/patch_distributed.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `torch.distributed.all_reduce`, `torch.distributed.broadcast`
#    Why:
#       tensor alignment for 310p
#    How：
#       rewrite all_reduce and broadcast in torch.distributed
#    Related PR (if no, explain why):
#       No, not ready yet.
#    Future Plan:
#       Find a better way to support tensor alignment for 310p without this patch.
#
# ** 4. File: platform/patch_dyntra_lb_core.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.engine.core.DPEngineCoreProc` (class provided only; the swap
#      is performed by patch_engine_core.py when dyntra-lb is enabled)
#    Why:
#       PD-disaggregated decoder serving can develop uneven attention KV-cache
#       workloads across data-parallel ranks. Upstream vLLM does not currently
#       expose an extension point for selecting an Ascend-specific DP engine
#       core that coordinates dynamic cross-rank scheduling decisions.
#    How:
#       When DyntraLB is enabled, the DP engine-core process is replaced with
#       the DyntraLB implementation at engine startup (via patch_engine_core.py).
#       The implementation exchanges lightweight scheduling metadata across DP
#       ranks and applies the resulting admission, pause, and resume decisions
#       through the DyntraLB scheduler while preserving the original path when
#       the feature is off.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm-ascend/pull/12292
#    Future Plan:
#       Remove this patch after upstream vLLM provides stable scheduler and DP
#       engine-core plugin interfaces, or equivalent dynamic intra-decoder DP
#       load balancing that vllm-ascend can use without monkey-patching.
#
# ** 5a. File: platform/patch_engine_core.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.engine.core.EngineCoreProc.run_engine_core`
#   2. `vllm.v1.engine.core.DPEngineCoreProc` (deferred, selected inside the
#      wrapper)
#   3. `vllm.v1.engine.core.EngineCore.post_step` (pp-mtp patch, invocation
#      moved here from patch_pp_mtp.py)
#    Why:
#       Previously patch_balance_schedule, patch_dyntra_lb_core and
#       patch_profiling_chunk each wrapped `EngineCoreProc.run_engine_core`
#       independently, forming an implicit wrapper chain whose correctness
#       depended on import order. The profiling patch was additionally only
#       imported when profiling chunk sizing was enabled at config-build time,
#       so its child-process re-application silently failed when the spawn
#       target was captured before the import, when the feature was enabled
#       late, or on the Ray engine-core path.
#    How：
#       Install the single `run_engine_core` wrapper: initialize the ascend
#       config, re-apply the profiling patches when profiling chunk sizing is
#       enabled, select `DyntraLBDPEngineCoreProc` (dyntra-lb enabled) or
#       `BalanceDPEngineCoreProc` (balance enabled) at runtime via an explicit
#       if/elif, then delegate to the pristine upstream entry point stashed at
#       import. In `spawn` children, unpickling this wrapper imports this
#       module, deterministically re-applying all engine-core-level patches
#       before any `EngineCore` is instantiated.
#    Related PR (if no, explain why):
#       No, vllm-ascend internal refactor of its own platform patches.
#    Future Plan:
#       Remove this patch once upstream exposes stable extension points for
#       engine-core-level customization, or when the feature modules no longer
#       need an entry-point hook.
#
# ** 6. File: platform/patch_engram_config.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.engram.EngramConfig.verify_model_config`
#    Why:
#       Upstream Engram model validation requires CUDA before the platform hook.
#    How:
#       Keep upstream model/layer checks and lift only the CUDA requirement.
#       Use the native EngramConfig and resolver. Ascend's normal platform hook
#       supplies missing defaults and checks its model, topology and loader limits.
#       Skip this patch when vLLM does not provide EngramConfig.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/59171
#       Tracks https://github.com/vllm-project/vllm/issues/59169.
#       Removes CUDA-alike restrictions from model validation and defaults.
#    Future Plan:
#       Once the pinned vLLM includes that change, remove this patch and
#       platform-side default creation. Keep Ascend's
#       model, topology and loader restrictions in the normal platform hook.
#
# ** 7. File: platform/patch_eplb.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.parallel.current_platform`
#   2. `vllm.distributed.eplb.eplb_state._move_to_workspace`
#    Why:
#       Upstream EPLB owns the Model Runner V2 control plane, but its platform
#       capability check excludes NPU. Its async workspace move also has no
#       downstream callback after a per-layer map commit.
#    How:
#       Expose EPLB capability only inside vllm.config.parallel and refresh the
#       Ascend lookup after an async layer commit. Router behavior and load
#       scope are owned by downstream instances rather than patched upstream
#       classes; upstream torch.distributed communication runs over HCCL.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/49700
#    Related RFC:
#       https://github.com/vllm-project/vllm/issues/49702
#    Future Plan:
#       Remove this patch once the upstream `EplbPlatformBackend` interface is
#       available in the supported vLLM version. Retain only the NPU backend,
#       operator, communicator, load normalization, and weight views.
#
# ** 8. File: platform/patch_fused_moe.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.fused_moe.FusedMoEFactory`
#    Why:
#       vllm's MoE factory function (formerly FusedMoE, now FusedMoEFactory on main).
#       deepseek_v2 and other models do
#       `from vllm.model_executor.layers.fused_moe import FusedMoEFactory`
#       and call it directly, so on Ascend we must redirect it to AscendMoERunner
#       before any model is imported.
#    How：
#       Patch the FusedMoEFactory binding in both the package `__init__` and the layer
#       module so model imports pick up the Ascend runner. `worker/patch_fused_moe.py`
#       reuses this platform patch to avoid double-wrapping the factory during
#       worker initialization.
#    Related PR (if no, explain why):
#       No, vllm-ascend-specific MoE runner integration.
#    Future Plan:
#       Remove this patch once upstream exposes a backend dispatch / plugin hook
#       for selecting the MoE runner implementation.
#
#   2. `vllm.model_executor.layers.fused_moe.FusedMoEFactory`
#    Why:
#       DeepSeek-V4 vision routing supplies `bias_vl` and
#       `image_sentinel_lo` through the upstream MoE factory. The Ascend
#       replacement factory must preserve those arguments so image tokens use
#       the checkpoint's vision-specific expert-routing bias.
#    How:
#       Accept the two DeepSeek-V4 vision arguments in `_ascend_FusedMoE` and
#       pass them to the Ascend router while leaving every other model's
#       defaults unchanged.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/54566
#    Future Plan:
#       Remove this DeepSeek-V4-specific argument bridge once upstream exposes
#       a backend-neutral router configuration object or MoE factory extension
#       hook that carries vision routing metadata into the Ascend runner.
#
# ** File: platform/patch_minimax_m3_reasoning.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.reasoning.minimax_m3_reasoning_parser.MiniMaxM3ReasoningParser`
#    Why:
#       Prompt instructions and earlier assistant turns can contain </mm:think>.
#       Treating these as the current turn's reasoning end leaks reasoning into
#       streamed content and starts structured-output constraints too early.
#    How:
#       Scope both reasoning-end checks to tokens after the last ]~b] message
#       boundary. Keep output-only IDs and non-streaming extraction unchanged.
#       Skip the backport when the upstream helper already exists.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/63492
#    Future Plan:
#       Remove when all supported vLLM versions include the upstream fix.
#
# ** File: platform/patch_glm53_reasoning.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.parser.glm47_moe.Glm47MoeParser.__init__`
#    Why:
#       GLM-5.3 always generates reasoning. This compatibility fallback
#       normalizes thinking=False and enable_thinking=False to prevent
#       reasoning from leaking into content; v0.32.0 also handles this
#       upstream through PR #56994.
#    How:
#       Detect the GLM-5.3 template using the upstream signature and normalize
#       both switches on a copy of the parser kwargs before initialization.
#       The shared GLM parser then enables reasoning for the glm45/glm47
#       reasoning adapters and the glm47 tool adapter. Older GLM templates
#       retain their thinking switch. Skip patching versions with the upstream
#       helper, and do not wrap the constructor more than once.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/56994
#       Original fix by Shijin Zhang (Dovis01), commit d95d1dcfb975.
#    Future Plan:
#       Remove this patch and its platform import once all supported vLLM
#       release tags and verified main pins include the upstream fix.
#
# ** 9. File: platform/patch_kv_cache_coordinator.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.kv_cache_coordinator.HybridKVCacheCoordinator.find_longest_cache_hit_per_group`
#    Why:
#       In PD disaggregation with hybrid Mamba models, the D side receives
#       FullAttention KV blocks from the P side but has no local prefix-cache
#       hit for Mamba groups. Upstream's min-reduction across all KV groups
#       collapses the FullAttention hit length to 0, preventing partial
#       FullAttention-only prefix cache reuse on the D side.
#    How:
#       Override the per-group lookup so the FullAttention hit length is
#       reported directly; `num_new_local_computed_tokens` then carries the
#       FA hit length. This value is passed to the connector's
#       get_num_new_matched_tokens which computes:
#       external = total - local_computed.
#       Using the FA hit skips re-transferring FA blocks
#       already cached on D-side. The override also injects the producer drop
#       exemption of entry 2 into the per-group lookup.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/42524
#       https://github.com/vllm-project/vllm/pull/44243
#    Future Plan:
#       vLLM #44243 has landed in the supported upstream version, so this
#       override is kept only for the drop exemption of entry 2; remove it
#       together with entry 2 once upstream exposes the PD role.
#   2. `get_kv_cache_config_from_groups` (in `vllm.v1.core.kv_cache_utils` on
#      v0.32.0; moved to `vllm.v1.core.kv_cache_planning` on main by vLLM
#      #61183),
#      `HybridKVCacheCoordinator.find_longest_cache_hit` and
#      `...find_longest_cache_hit_per_group`
#    Why:
#       On a pure PD prefill producer (`kv_transfer_config.is_kv_producer`
#       and not `is_kv_consumer`), every content-hash match is a verified
#       prompt block, so the EAGLE last-block drop is never needed. With
#       hybrid Mamba align pages (1536 tokens) the drop erases the whole
#       shared prefix of typical ~2K prompts, pinning producer prefix hits
#       to 0 (the MTP prefix-cache "kill band").
#    How:
#       Attach the live `kv_transfer_config` onto KVCacheConfig while it is
#       built (the coordinator factory never receives VllmConfig; the
#       attribute survives the scheduler-side deepcopy and is dropped by
#       worker pickle IPC), read the PD role back in the coordinator, and
#       skip the EAGLE drop in both lookup entry points on a pure producer.
#       The EAGLE-group fallback marks FullAttention groups only.
#    Related PR (if no, explain why):
#       No upstream PR; producer-side drop exemption for hybrid PD.
#    Future Plan:
#       Remove once upstream exposes the PD role to the coordinator or
#       removes the EAGLE last-block drop for verified prompt blocks.
#
# ** 10. File: platform/patch_kv_cache_utils.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.kv_cache_utils.resolve_kv_cache_block_sizes`
#      `vllm.v1.engine.core.resolve_kv_cache_block_sizes`
#    Why:
#       vLLM PR #40860 added a restriction that hybrid KV cache groups with
#       multiple block sizes do not support decode context parallelism.
#       This restriction is correct for CUDA but not for Ascend, which
#       implements context parallelism for MLA and SWA-MLA layers separately.
#    How：
#       Monkey-patch resolve_kv_cache_block_sizes to handle the multiple-groups
#       + DCP case by returning lcm(block_sizes) * dcp as scheduler_block_size
#       instead of raising ValueError.
#    Related PR (if no, explain why):
#       vLLM PR #40860 ([Feat] DeepSeek V4 Rebased).
#    Future Plan:
#       Remove this patch once upstream vLLM supports hybrid KV cache + CP for
#       non-CUDA backends, or exposes a platform hook for this behavior.
#   2. `vllm.v1.core.kv_cache_planning.DefaultKVCacheConfigBuilder._get_pool_bytes_per_block`
#    Why:
#       The builder-based vLLM planner probes one block and requires every
#       device tensor to share one backing size. Ascend's DSV4.1, DSV4, GLM5,
#       and TurboQuant layouts can use several differently sized allocations.
#    How:
#       Return the aggregate per-block pool size from existing Ascend layout
#       accounting for those cache types; leave other layouts on the upstream
#       placement probe.
#    Related PR (if no, explain why):
#       No upstream PR currently handles Ascend's multi-allocation layouts.
#    Future Plan:
#       Move this override into an Ascend KVCacheConfigBuilder, or remove it
#       once upstream provides a platform hook for multi-allocation accounting.
#
# ** 11. File: platform/patch_mamba_block_aligned_split.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.sched.scheduler.Scheduler._mamba_block_aligned_split`
#    Why:
#       On a PD decode consumer, a request with one prompt token remaining can
#       be padded to a `1 + K` speculative verifier window before Mamba
#       alignment runs. Splitting that window at the next block boundary makes
#       its physical width smaller than the advertised speculative placeholder
#       count.
#    How:
#       Return the complete requested width on KV consumers. Delegate producers
#       and non-PD deployments to the original upstream method unchanged.
#    Related issue:
#       https://github.com/vllm-project/vllm/issues/54392
#    Future Plan:
#       Remove this compatibility patch once upstream preserves speculative
#       window atomicity for PD-admitted requests.
#   2. `vllm.v1.core.sched.scheduler.Scheduler._mamba_block_aligned_split`
#    Why:
#       Scheduler-side companion of fix 8.2: upstream backs the last cacheable
#       mamba-align page off by one block while the EAGLE block drop is
#       active, so the producer never ends a prefill chunk at the final full
#       page boundary. Mamba "align" state materializes only across a chunk
#       boundary (copy-on-write in MambaManager.allocate_new_blocks), so the
#       final full state page stays unhashed and hybrid hits reconcile one
#       page short (1600-token prompts -> 0 hit, 3200-token -> 1536).
#    How:
#       Delegate to the original method, but on a pure PD producer suppress
#       the drop bit for the duration of that call and restore it afterwards.
#       The gate is `_skips_eagle_block_drop(self.vllm_config.kv_transfer_config)`
#       and is evaluated at call time, so consumers, kv_both and standalone
#       instances pass through unchanged.
#    Related PR (if no, explain why):
#       No upstream PR; producer-side scheduler companion of fix 8.2.
#    Future Plan:
#       Remove together with fix 8.2 once upstream splits mamba-align pages
#       without the EAGLE backoff on PD producers.
#
# ** 10a. File: platform/patch_mamba_config.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config`
#    Why:
#       block size is set to 16 in vLLM which is not supported by Ascend.
#    How：
#       Set block size to 128 on npu.
#    Related PR (if no, explain why):
#       we'll fix this in vLLM soon.
#    Future Plan:
#       Remove this patch when vLLM merges the PR.
#
# ** 12. File: platform/patch_mamba_config_310.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config`
#    Why:
#       310P requires attention page size to be >= mamba page size and aligned to
#       the kernel block alignment (128). The upstream verify_and_update_config
#       default (block size 16) is not supported on 310P.
#    How：
#       On 310P, override verify_and_update_config to align mamba_block_size and
#       attention block size to the 128-token kernel alignment, ensuring the
#       attention page size is >= mamba page size. This is the 310P counterpart
#       of patch_mamba_config.py (selected by the active hardware profile).
#    Related PR (if no, explain why):
#       No, 310P-specific kernel alignment requirement.
#    Future Plan:
#       Remove this patch once upstream supports 310P-aligned mamba block sizing.
#
# ** 13. File: platform/patch_mamba_manager.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.single_type_kv_cache_manager.MambaManager`
#    Why:
#       1. Upstream hybrid prefix cache lookup does not support DCP.
#       2. Upstream MambaManager#get_num_blocks_to_allocate give the
#          wrong number of blocks when an external cache hit occurred
#    How:
#       1. Replace MambaManager with AscendMambaManager for prefix cache hit lookup
#          on hybrid Mamba paths (logical mamba block_size when caching is enabled).
#       2. Override the get_num_blocks_to_allocate method to fix the number of blocks
#          when hitting the external cache and loading synchronously
#    Related PR (if no, explain why):
#       1. https://github.com/vllm-project/vllm/pull/40996
#       2. https://github.com/vllm-project/vllm/pull/46892
#    Future Plan:
#       1. Remove this patch once the supported upstream revision includes
#          hybrid prefix cache lookup for DCP.
#       2. Remove this patch once upstream accept 46892 pr or fixed the bug by other pr.
#
#   2. `vllm.v1.core.single_type_kv_cache_manager.MambaManager._cache_partial_tail_block`
#    Why:
#       vLLM v0.32.0 re-registers an unchanged cached tail and marks it as a
#       newly produced state, serializing sibling warm-prefix requests.
#    How:
#       Skip only an already-keyed, non-null tail at the same token boundary
#       without a reserved checkpoint. Delegate all other paths to upstream,
#       retaining same-step new-state deferral and copy-on-write bookkeeping.
#    Related PR (if no, explain why):
#       The verified vLLM main 24420b7a341af37a9bc3186e6fc6062512e0aa58
#       already includes the guard; the supported v0.32.0 tag does not.
#    Future Plan:
#       Remove this override when all supported vLLM versions include the
#       unchanged-tail guard; keep the regression test for release compatibility.
#
# ** 14. File: platform/patch_minimax_m2_config.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.model.ModelConfig._verify_quantization`
#    Why:
#       MiniMax-M2 fp8 checkpoints on NPU may fail upstream quantization validation.
#       vllm-ascend needs to disable fp8 quantization and load bf16 dequantized
#       weights in worker-side patches instead.
#    How：
#       Monkey-patch `_verify_quantization` and intercept platform quantization
#       verification to force `cfg.quantization=None` for MiniMax-M2 fp8 on NPU.
#    Related PR (if no, explain why):
#       No, upstream behavior differs across versions and needs discussion.
#    Future Plan:
#       Remove this patch once upstream supports MiniMax-M2 fp8 on NPU or provides
#       a backend-safe validation / override mechanism.
#
#   2. `vllm.config.model.ModelConfig._verify_cuda_graph`
#    Why:
#       For MiniMax-M2 on NPU with ACL graph capture enabled, HCCL op expansion
#       mode affects graph shape coverage. Users may forget to set it.
#    How：
#       If user doesn't set it, set `HCCL_OP_EXPANSION_MODE=AIV` for this model
#       and log a warning when a different value is detected.
#    Related PR (if no, explain why):
#       No, this is an environment-specific tuning knob.
#    Future Plan:
#       Remove this patch if upstream provides an official NPU graph-capture
#       guidance / auto-configuration path for HCCL.
#
#   3. `vllm.config.speculative.SpeculativeConfig._verify_args`
#    Why:
#       Upstream vLLM's eagle3/extract_hidden_states restricts target model types
#       via a whitelist. MiniMax-M2 should be allowed once the worker-side model
#       can emit auxiliary hidden states.
#    How：
#       Monkey-patch `_verify_args` to bypass only the whitelist ValueError for
#       MiniMax model_type when method is eagle3/extract_hidden_states.
#       SpeculativeConfig is a Pydantic dataclass (`@config`); init validation calls
#       `__pydantic_decorators__.model_validators["_verify_args"].func`, so that
#       `Decorator.func` must be replaced (not only `SpeculativeConfig._verify_args`),
#       then `rebuild_dataclass(SpeculativeConfig, force=True)`.
#       If `VllmConfig` was imported earlier, also `rebuild_dataclass(VllmConfig, ...)`
#       so nested `speculative_config` validation does not use a stale schema.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/37512
#    Future Plan:
#       Remove this patch once upstream whitelist includes MiniMax.
#
#   4. `vllm.model_executor.models.registry` (spec decode aliases)
#    Why:
#       Some Eagle3 draft checkpoints may declare a MiniMax-specific architecture
#       string while reusing the shared Eagle3 implementation.
#    How：
#       Register `Eagle3MiniMaxM2ForCausalLM` as an alias pointing to the
#       existing Eagle3 implementation in the speculative decoding registry.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/37512
#    Future Plan:
#       Drop the alias once upstream registry includes it or the checkpoint
#       standardizes architecture strings.
#
# ** 15. File: platform/patch_mla_prefill_backend.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.attention.backends.mla.common.get_mla_prefill_backend`
#    Why:
#       PR vllm-project/vllm#32623 introduced a new MLAPrefillBackend abstraction.
#       When MLAAttention.__init__ calls get_mla_prefill_backend(), the upstream
#       selector sees that Ascend NPU returns None for get_device_capability() and
#       falls back to FlashAttnPrefillBackend, which asserts flash_attn_varlen_func
#       is available — crashing on Ascend.
#    How：
#       Register a no-op AscendMLAPrefillBackend and patch get_mla_prefill_backend
#       so that MLAAttention.__init__ completes without error. Ascend's
#       AscendSFAImpl/AscendMLAImpl handles the full forward pass (including
#       prefill) via impl.forward(), so prefill_backend.run_prefill_* is never
#       called.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/32623
#    Future Plan:
#       Remove this patch once upstream `get_mla_prefill_backend` provides a
#       platform/device hook so Ascend can be selected (or skipped) without
#       monkey-patching.
#
# ** 16. File: platform/patch_multiproc_executor.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.executor.multiproc_executor.MultiprocExecutor`
#    Why:
#       vLLM create child process with daemon=True, which doesn't work with EPLB case, since EPLB will create
#       a new process which is not allowed by daemon=True.
#    How：
#       Set daemon=False in MultiprocExecutor.
#    Related PR (if no, explain why):
#       Find a way to support daemon=False in vLLM
#    Future Plan:
#       Remove this patch when vLLM fix the issue.
#
# ** 17. File: platform/patch_pp_mtp.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.outputs.ModelRunnerOutput`
#    Why:
#       PP + MTP mixed deployment needs the model runner to return the draft
#       tokens produced for the same scheduler output. Upstream output objects
#       do not carry `spec_token_ids` on all supported vLLM revisions.
#    How：
#       Add a backward-compatible `spec_token_ids` field to `ModelRunnerOutput`
#       and `EMPTY_MODEL_RUNNER_OUTPUT` when the field is missing.
#    Related PR (if no, explain why):
#       Backport of local vLLM PP+MTP branch changes.
#    Future Plan:
#       Remove this patch once the supported vLLM version carries PP-safe
#       speculative token metadata in `ModelRunnerOutput`.
#
#   2. `vllm.v1.engine.core.EngineCore.post_step`
#      (the patch function lives here; it is applied from
#      `patch_engine_core._apply_patch`, together with the other
#      engine-core-level patches)
#    Why:
#       With PP batch queue, synchronous scheduling can schedule the next batch
#       before the previous model output is consumed. Calling `post_step` in that
#       window updates `request.spec_token_ids` from live request state that may
#       already belong to the newer schedule step.
#    How：
#       In PP + MTP + batch queue + sync scheduling, skip `post_step` after model
#       execution and let scheduler output processing perform the spec token
#       writeback from the corresponding `ModelRunnerOutput`.
#    Related PR (if no, explain why):
#       Backport of local vLLM PP+MTP branch changes.
#    Future Plan:
#       Remove this patch when upstream makes spec token writeback output-owned
#       for PP batch queue.
#
#   3. `vllm.v1.core.sched.scheduler.Scheduler._update_after_schedule`
#      `vllm.v1.core.sched.scheduler.Scheduler.update_from_output`
#    Why:
#       PP async scheduling must not schedule the same decode request again
#       before the previous output has written sampled/spec tokens back. Without
#       this request-level in-flight fence, the next step may use stale sampled
#       tokens and produce incorrect target-model output. Intermediate prefill
#       chunks do not depend on sampled/spec writeback and should remain
#       schedulable to keep the PP pipeline filled.
#    How：
#       After scheduling, set a temporary decode fence for final prefill/decode
#       chunks in PP IPC mode. Release the fence in `update_from_output` after
#       the matching output is processed. For PP + MTP, also filter zero-token
#       placeholder requests before delegating to upstream scheduler accounting,
#       then write `request.spec_token_ids` from `model_runner_output.spec_token_ids`.
#    Related PR (if no, explain why):
#       Backport of local vLLM PP+MTP branch changes.
#    Future Plan:
#       Remove this patch once upstream supports request-level PP async fences
#       and output-owned spec token writeback.
#
#   4. `vllm.v1.core.sched.scheduler.Scheduler._make_cached_request_data`
#    Why:
#       Upstream PP async scheduling relies on direct PP-rank GPU broadcast for
#       sampled-token handoff and omits `new_token_ids` from cached request data.
#       vLLM Ascend routes PP sampled-token handoff through scheduler IPC, so
#       non-last PP ranks need the previous sampled token in both sync and async
#       scheduling. This also avoids copying draft tokens as confirmed tokens in
#       PP + MTP mixed deployment.
#    How：
#       Temporarily build cached request data with sync-PP semantics in PP IPC
#       mode, then fill the last confirmed output token for requests whose
#       clamped upstream slice is empty.
#    Related PR (if no, explain why):
#       Backport of local vLLM PP+MTP branch changes.
#    Future Plan:
#       Remove this patch once upstream provides a scheduler-owned PP sampled
#       token handoff path that works for both sync and async scheduling.
#
#   5. `vllm.config.model.ModelConfig.verify_with_parallel_config`
#    Why:
#       Local Eagle/MTP drafters are loaded on the last PP stage rather than
#       partitioned across all PP ranks. Upstream `ModelConfig.verify_with_parallel_config`
#       validates against `pipeline_parallel_size`, which fails for these drafters
#       since they run locally with effective PP=1.
#    How：
#       Monkey-patch `verify_with_parallel_config` to detect Eagle/MTP drafter
#       models (by `model_type` and `architectures`) when `runner="draft"` and
#       `pipeline_parallel_size > 1`. For such configs, call the original verify
#       with a patched `pipeline_parallel_size=1` copy, preserving normal target-model
#       validation for non-drafter models.
#    Related PR (if no, explain why):
#       Backport of local vLLM PP+MTP branch changes.
#    Future Plan:
#       Remove this patch once upstream vLLM's `ModelConfig.verify_with_parallel_config`
#       supports local drafter models with PP > 1, or moves the PP validation to a
#       separate hook that can be overridden per-model-type.
#
# ** 18. File: platform/patch_profiling_chunk.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.engine.core.EngineCore.__init__`
#   2. `Scheduler.update_from_output` (scheduler class, wrapped when profiling chunk is enabled)
#    Why:
#       Profiling-based dynamic chunk sizing needs to run a one-shot profiling pass
#       after `model_executor` is ready, and to feed per-step execution latency back
#       into `ProfilingChunkManager` so the history-aware chunk predictor can refine
#       online. In multiprocessing `spawn` mode the child process starts a fresh
#       interpreter, so monkey-patches applied in the parent are lost unless the
#       subprocess entry point re-applies them before any `EngineCore` is created.
#    How：
#       Replace `EngineCore.__init__` to call `scheduler.run_profiling_chunk_init`
#       when present, then wrap `scheduler.update_from_output` once per process to
#       read `model_output.execution_time_ms` and `scheduler_output` token/chunk
#       metadata and call `ProfilingChunkManager.record_batch_execution_time` (and
#       bootstrap target latency for the first chunk when needed). In `spawn`
#       children, the module-level `_apply_profiling_patches()` re-runs the
#       idempotent patch helper when this module is imported; `patch_engine_core.py`
#       imports this module and additionally invokes the helper when profiling
#       chunk sizing is enabled.
#    Related PR (if no, explain why):
#       No, vllm-ascend-specific profiling / scheduling integration.
#    Future Plan:
#       Remove or narrow this patch if upstream exposes stable hooks for backend
#       profiling startup and per-step timing callbacks without monkey-patching
#       `EngineCore` and the multiprocess entry point.
#
# ** 19. File: platform/patch_qwen4_exp_pp.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.config.Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`
#    Why:
#       Upstream configuration validation rejects Qwen4-Exp models that combine
#       PLE layers with pipeline parallelism, although the Ascend implementation
#       assigns PLE state and cache ownership per PP stage and supports this
#       configuration. The validation therefore prevents a supported PP service
#       from starting.
#    How:
#       For PP configurations with PLE enabled, temporarily hide `ple_layer_ids`
#       while running the upstream validator, then restore the original layer
#       IDs in a `finally` block. DBO or micro-batched configurations still use
#       upstream validation unchanged because that combination is unsupported.
#    Related PR (if no, explain why):
#       No upstream PR currently covers the Ascend-specific stage-local PLE
#       implementation.
#    Future Plan:
#       Remove this patch when upstream Qwen4-Exp configuration validation
#       supports PLE with pipeline-parallel, stage-local ownership.
#
# ** 20. File: platform/patch_speculative_config.py**
# Native MiniMax Flash draft extension:
#   Targets: SpeculativeConfig.__post_init__ and draft HF configuration loading.
#   Why: native DSpark exports use a standalone architecture and carry their
#        own dspark/config.json, while upstream normalizes unknown drafts to
#        DSparkDraftModel.
#   How: preserve DSparkMiniMaxDraftModel before Pydantic validation and
#        normalize the checkpoint's dspark/config.json without changing the
#        target or checkpoint. The adapter, its checkpoint contract and weight
#        loading live in models/minimax_m3/minimax_m3_dspark.py; it inherits
#        DSpark drafting and changes only Flash norms, MLP and loading.
#   Related PR:
#        https://github.com/vllm-project/vllm/pull/64111
#   Future Plan: remove the architecture guard and config/weight normalization
#        once upstream loads native MiniMax Flash drafts. Retain only required
#        Ascend quantized projection handling behind the upstream extension points.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.speculative.SpeculativeConfig.hf_config_override`
#    Why:
#       Several MTP draft models (DeepSeek-V3/V4, Pangu, MiMo, GLM4-MoE, ERNIE,
#       Nemotron-H, Qwen3-Next, Qwen3.5, Exaone, LongCat-Flash, Step3.5/3.7) are
#       loaded as the target model's MTP layer rather than a standalone model.
#       Upstream `SpeculativeConfig.hf_config_override` does not remap these
#       target model_types/architectures to their MTP variants, so spec decoding
#       cannot locate the drafter.
#    How：
#       Replace `SpeculativeConfig.hf_config_override` to detect the supported
#       target model_type/architecture, derive `n_predict` from
#       `num_nextn_predict_layers` (or `mtp_num_hidden_layers`), and rewrite
#       `model_type`/`architectures` to the corresponding MTP model. Also remaps
#       MistralLarge3 to its Eagle variant.
#    Related PR (if no, explain why):
#       No, vllm-ascend-specific MTP model type remapping.
#    Future Plan:
#       Remove this patch once upstream vLLM supports loading these MTP draft
#       models without a custom `hf_config_override`, or exposes a plugin hook
#       for MTP model_type/architecture remapping.
#
#   2. `vllm.config.speculative.SpeculativeConfig.__post_init__`
#    Why:
#       DeepSeek-V4 Vision uses the target checkpoint for its DSpark drafter.
#       Multimodal model-architecture conversion can overwrite the draft's
#       `DSparkDraftModel` architecture with the full conditional-generation
#       architecture, which constructs a second target model and produces
#       duplicate attention-layer registrations.
#    How:
#       After upstream speculative-config initialization, restore the draft's
#       `DSparkDraftModel` architecture in both Hugging Face and normalized
#       model configs, then refresh the cached registry inspection result.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/54566
#    Future Plan:
#       Remove this normalization once upstream performs multimodal conversion
#       before DSpark draft selection, or otherwise guarantees that rebuilding
#       `model_arch_config` preserves the selected draft architecture.
#
#   3. `vllm.config.model.ModelConfig.verify_with_parallel_config`
#    Why:
#       The pinned vLLM revision propagates `enable_expert_parallel` to the
#       draft parallel config (upstream #55914) but no longer disables it for
#       dense drafts (upstream #56930 is not on this revision). Non-MoE draft
#       models (e.g. Kimi K3 DSpark, VWN eagle3) then fail the
#       `_verify_with_expert_parallelism` check in
#       `ModelConfig.verify_with_parallel_config` and cannot start.
#    How:
#       Monkey-patch `verify_with_parallel_config` to skip the expert-parallel
#       check when `runner_type == "draft"` and the model is not MoE. The target
#       model EP check and MoE draft models are unaffected.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/55914
#       https://github.com/vllm-project/vllm/pull/56930
#    Future Plan:
#       Remove this patch once the pinned vLLM revision disables expert
#       parallelism for non-MoE draft models (upstream #56930) or exposes a
#       backend-safe draft parallel config selection.
#
# ** 21. File: platform/patch_structured_output.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.sampling_params.SamplingParams._validate_structured_outputs`
#      `vllm.v1.structured_output.StructuredOutputManager.grammar_init`
#    Why:
#       V1 structured outputs use one engine-level backend, while `backend=auto`
#       resolves the backend per request. After one request initializes
#       `xgrammar`, a later request that resolves to `guidance` can still reach
#       the initialized `xgrammar` backend and crash during grammar compilation.
#    How:
#       Record the first resolved backend on the structured-output config and
#       reject later requests that resolve to a different backend. Also guard
#       `grammar_init` so requests that bypass API-side validation fail before
#       backend grammar compilation.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/issues/43920
#       https://github.com/vllm-project/vllm/pull/44401
#    Future Plan:
#       Remove this patch once upstream vLLM either enforces backend consistency
#       before grammar compilation or safely handles mixed-backend grammar
#       failures without killing the engine.
#
#   2. `vllm.v1.structured_output.backend_outlines.OutlinesGrammar.accept_tokens`
#    Why:
#       After the outlines FSM finishes (e.g. the JSON is complete), the
#       scheduler emits one more mask that allows EOS/stop tokens so the
#       request can terminate normally. Those tokens are not part of the FSM
#       alphabet built from the JSON regex, so `guide.accepts_tokens()` rejects
#       them and the scheduler terminates the request with FINISHED_ERROR,
#       logging "Unexpected: grammar rejected tokens". The xgrammar backend
#       already short-circuits in this case (`if self._is_terminated:
#       return True`); outlines is missing the same guard.
#    How:
#       Wrap `OutlinesGrammar.accept_tokens` with a terminal short-circuit
#       that returns True once `guide.is_finished()` is set, mirroring the
#       xgrammar behavior. Applies to both model runner v1 and v2 since the
#       fix targets the scheduler-side grammar class.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/49227 (fixed the analogous
#       stop-token handling for xgrammar only; outlines was left out)
#    Future Plan:
#       Remove this patch once upstream vLLM adds the terminal short-circuit
#       to the outlines backend.
#
#   3. `xgrammar.GrammarCompiler.compile_json_schema`
#    Why:
#       vLLM #58067 (included in v0.32.0 and verified main) passes
#       `separators=(",", ":")` when `disable_any_whitespace` is set. The
#       xgrammar releases shipped with Ascend (0.2.7/0.2.8) mishandle it: the
#       stricter grammar makes small models loop on `","` until `max_tokens`
#       and emit truncated, invalid JSON (e.g. the xgrammar guided-decoding e2e
#       test).
#    How:
#       Wrap `GrammarCompiler.compile_json_schema` in both supported lanes to
#       force `separators=None`, restoring the legacy grammar.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/58067
#    Future Plan:
#       Remove once xgrammar >= 0.2.9 (which fixes separators handling) is
#       pinned.
#
# ** 22. File: platform/patch_swa_bounded_replay.py (V1 resume)**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.sched.output.CachedRequestData` (new field `replay_start`)
#   2. `vllm.v1.core.sched.scheduler.Scheduler._make_cached_request_data`
#    Why:
#       Sliding-window bounded replay (vLLM #56227) rebuilds the sliding-window KV
#       of a prefix hit by recomputing the hit's last window, and tells the
#       worker where that run begins through `NewRequestData.replay_start`.
#       Upstream's V2 model runner folds resumed requests into that same
#       new-request list, so one field covers them. The V1 runner resumes a
#       preempted request through `CachedRequestData` instead, and a resumed
#       request is exactly the one that can be rewound a second time --
#       preemption clears the computed count, so readmission runs the prefix
#       lookup again and re-sets the replay start. Without the field on that
#       payload, the worker would not know to stop writing the replayed
#       positions and would overwrite blocks still shared with every other
#       request that hit the same prefix.
#    How:
#       Declare `replay_start` on the payload -- msgpack encodes only declared
#       fields, so an attribute set after construction never crosses the process
#       boundary -- and fill it from the resumed requests inside the single
#       method upstream builds that payload in. The field list is redeclared at
#       import time because msgspec caches it per type. Inert on a pin that
#       predates the feature, which is probed rather than version-compared.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/56227
#    Future Plan:
#       Remove this patch once upstream carries the replay start on the V1
#       resume path as well, i.e. once `CachedRequestData` declares the field.
#
# ** 23. File: platform/patch_torch_accelerator.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `torch.accelerator.memory_stats`, `torch.accelerator.memory_reserved`,
#      `torch.accelerator.reset_peak_memory_stats`, `torch.accelerator.get_memory_info`,
#      `torch.accelerator.empty_cache`
#    Why:
#       Upstream vLLM (commit 747b068) replaced `current_platform.memory_stats()`
#       with `torch.accelerator.memory_stats()`, but `torch.accelerator` does not
#       route to the NPU backend, so memory APIs fail on Ascend. `empty_cache`
#       also needs an NPU-compatible no-op-friendly implementation.
#    How：
#       Monkey-patch `torch.accelerator` memory APIs to delegate to the
#       corresponding `torch.npu` implementations, and patch `empty_cache` to a
#       compatible wrapper.
#    Related PR (if no, explain why):
#       No, maps upstream torch.accelerator memory APIs to the NPU backend.
#    Future Plan:
#       Remove this patch once `torch.accelerator` correctly routes to the NPU
#       backend for these memory APIs.
#
# ** 24. File: platform/patch_tool_choice_none_content.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.entrypoints.openai.chat_completion.protocol.ChatCompletionResponse`
#      `vllm.entrypoints.openai.chat_completion.protocol.ChatCompletionStreamResponse`
#    Why:
#       vLLM v0.23.0 can serialize empty `tool_calls: []` fields for content-only
#       OpenAI chat responses / streaming deltas, while OpenAI-compatible SDKs
#       expect those empty fields to be omitted so clients see `tool_calls=None`.
#    How：
#       Wrap `model_dump` / `model_dump_json` for chat response payloads and drop
#       empty `tool_calls` lists from `message` / `delta` objects.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/44105
#    Future Plan:
#       Remove this patch once the supported vLLM version contains PR #44105.
#
# ** 25. File: platform/patch_use_v2_model_runner.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.vllm.VllmConfig.use_v2_model_runner`
#    Why:
#       Ascend uses the NPU v2 runner by default. Features that are not
#       V2-ready (draft_window_size, suffix
#       speculative decoding, ngram speculative decoding, draft_model
#       speculative decoding, dflash2 graph, and p-eagle)
#       default to v1.
#       Upstream GPU-specific architecture, feature, and Triton gates must not
#       silently switch an
#       Ascend request back to v1. VLLM_USE_V2_MODEL_RUNNER=0 remains the
#       explicit v1 escape hatch.
#    How:
#       Call apply_v2_model_runner_config_patch() to install the Ascend
#       default-v2 use_v2_model_runner property (with the V2 feature
#       blacklist) and neutralize upstream V2 validation. Spec+PP is
#       native upstream, so this patch no longer rewrites that unsupported
#       list. Keep the Ascend-supported V1 feature allowlist
#       (dspark / dflash2).
#       worker/patch_use_v2_model_runner.py reuses this platform
#       patch so EngineCore and worker processes share the same behavior.
#    Related PR (if no, explain why):
#       1. https://github.com/vllm-project/vllm-ascend/pull/11389
#       2. https://github.com/vllm-project/vllm-ascend/pull/11692
#    Future Plan:
#       Remove this patch once upstream exposes a platform-specific default
#       runner-selection hook.
#
#   2. `vllm.config.parallel.ParallelConfig._validate_parallel_config`
#    Why:
#       vLLM 0.28.0 rejected PCP+DP before Ascend MRV2 could validate it.
#    How:
#       Removed with the v0.31.0 boundary: the release-only validator override
#       is no longer applied.
#    Related PR: https://github.com/vllm-project/vllm/pull/54523
#    Future Plan:
#       Re-add only if a supported pin rejects PCP+DP.
#
#   3. `vllm.config.vllm.VllmConfig._get_v1_model_runner_unsupported_features`
#    Why:
#       Both supported vLLM lanes reject V1 PP with async scheduling for a GPU runner
#       limitation. Ascend has separate PP communication and scheduler patches.
#    How:
#       Add this feature to the existing Ascend V1 allowlist, preserving
#       unrelated upstream restrictions.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/issues/45014 describes the GPU issue.
#    Future Plan:
#       Remove with the V1 runner compatibility patch when Ascend uses V2 only.
#
# * Worker Patch:
# ========#
# Entries are listed in alphabetical order by file name.
#
# ** 0. File: worker/patch_kv_cache_dtype.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE["fp8"]`
#    Why:
#       vLLM ``releases/v0.27.1`` does not ship the pluggable kv-cache-dtype
#       mechanism that the ``kvquant_27`` branch added
#       (``register_kv_cache_dtype`` injects ``fp8 -> torch.float8_e4m3fn``
#       in place). On such vLLM builds the upstream
#       ``STR_DTYPE_TO_TORCH_DTYPE["fp8"]`` is ``torch.uint8`` (raw fp8 bytes
#       for NVIDIA cutlass), but Ascend MLA/DSA kernels need native
#       ``torch.float8_e4m3fn``. Without the flip, the call sites in
#       ``vllm_ascend/models/deepseek_v4/{model,indexer}.py`` that do
#       ``kv_cache_dtype_str_to_dtype("fp8", ...)`` resolve to ``uint8`` and
#       the Ascend kernels fail (e.g. GLM-5.1 with ``--kv-cache-dtype fp8``
#       and ``--attention_config.indexer_kv_dtype fp8``).
#       ``vllm_ascend/core/kv_cache_dtype_handlers.py`` is import-guarded so
#       it no longer raises ``ImportError`` on vLLM without
#       ``register_kv_cache_dtype``; this worker patch then performs the
#       dtype flip the handler would have done, in every spawned Worker
#       process (the dtype is resolved per-worker, before model loading).
#    How：
#       At worker patch time, if ``register_kv_cache_dtype`` cannot be
#       imported from ``vllm.config.cache``, mutate
#       ``vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE["fp8"]`` to
#       ``torch.float8_e4m3fn`` in place. No-op on vLLM builds that already
#       provide the pluggable mechanism (kvquant_27 / future main), where the
#       eager handler import already flipped the dtype.
#    Related PR (if no, explain why):
#       vLLM commit ``dd7e350c9 pluggable kv quant dtype`` (on kvquant_27).
#    Future Plan:
#       Remove this patch once the pluggable kv-cache-dtype mechanism lands on
#       the vLLM release vllm-ascend targets, so the handler path alone
#       handles the dtype flip.
#
# ** 1. File: worker/patch_v1/patch_cudagraph.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.cudagraph_dispatcher.CudagraphDispatcher._create_padded_batch_descriptor`
#      (MRv1-only: `CudagraphDispatcher` is instantiated exclusively by
#      `vllm.v1.worker.gpu_model_runner` and `vllm.v1.spec_decode.*`.)
#    Why:
#       vllm's FULL mode will cause error, we use a patch to avoid it.
#       After that, FULL can be enable now.
#    How：
#       Dynamically replace the `_create_padded_batch_descriptor` function at runtime,
#       and change the condition of if.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/34880
#    Future Plan:
#       Remove this patch when vLLM merges the PR.
#
# ** 2. File: worker/patch_deepseek_v2.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.deepseek_v2.DeepseekV2MLAAttention.__init__`
#    Why:
#       GLM-5.2 checkpoints omit `Indexer` weights on shared-indexer layers,
#       while GLM-5.1 IndexCache overrides only skip top-k computation and keep
#       per-layer `Indexer` weights. Treating both layouts alike breaks GLM-5.1
#       weight loading.
#    How:
#       Skip `Indexer` construction only when the layer both skips top-k and is
#       explicitly marked `shared` in `indexer_types`. MTP layers always retain
#       a complete `Indexer`. The runtime `skip_topk` handed to the MLA wrapper
#       is additionally masked with `not is_mtp_layer` (same as upstream
#       deepseek_v2.py): MTP layers must never start in skip mode, because they
#       compute their own indices at draft step 0 and toggle at runtime via
#       `set_skip_topk` (index_share_for_mtp_iteration).
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/45895
#    Future Plan:
#       Remove this patch when vLLM Ascend depends on a vLLM version that includes
#       PR #45895.
#
# ** 3. File: worker/patch_distributed.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.distributed.parallel_state.GroupCoordinator`
#      `vllm.distributed.parallel_state.destroy_distributed_environment`
#      `vllm.distributed.destroy_distributed_environment`
#    Why:
#       Ascend can reuse equivalent HCCL process groups across coordinators
#       instead of creating a fresh device group for every coordinator, and it
#       must release those reused groups on teardown.
#    How：
#       Replace `GroupCoordinator` with an Ascend subclass backed by a
#       process-local `HcclPgRegistry` (see `worker/_hccl_pg_registry.py`) that
#       deduplicates groups by ranks / backend / pg_options / reuse-domain, and
#       wrap `destroy_distributed_environment` so the registry is cleared after
#       teardown.
#    Related PR (if no, explain why):
#       No, HCCL process-group reuse is Ascend-specific.
#    Future Plan:
#       Remove this patch once upstream exposes process-group reuse and teardown
#       hooks.
#
# ** 4. File: worker/patch_eagle3_init.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.llama_eagle3.Eagle3LlamaForCausalLM`,
#      `vllm.model_executor.models.deepseek_v2.Eagle3DeepseekV2ForCausalLM` /
#      `Eagle3DeepseekV3ForCausalLM`
#    Why:
#       Upstream Eagle3 draft models compute `target_layer_num` via
#       `model_config.get_num_layers(parallel_config)` which, under PP, returns the
#       per-PP-stage count. This value feeds into the draft model's
#       `start_layer_id` (used to build parameter name prefixes like
#       `model.layers.<start_layer_id + i>`). With PP>1 the prefixes collide with
#       the checkpoint (e.g. a 61-layer target + 2-way PP builds prefixes 31..34
#       while the checkpoint expects 61..64), breaking weight loading. Additionally,
#       `config.target_layer_count` (used to index `layer_types` for draft
#       attention) ends up wrong.
#    How：
#       Patch the affected Eagle3 draft models to use
#       `get_total_num_hidden_layers()` instead, which matches the checkpoint's
#       global layer indices and keeps `target_layer_count` correct.
#    Related PR (if no, explain why):
#       No, vllm-ascend-specific Eagle3 + PP weight-loading fix.
#    Future Plan:
#       Remove this patch once upstream Eagle3 draft models compute
#       `target_layer_num` from the total (not per-stage) hidden layer count.
#
# ** 5. File: worker/patch_v1/patch_eagle3_pp_aux.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. Eagle3 target inner models (`DeepseekV2Model`, EagleModelMixin-based models)
#      `forward`, `make_empty_intermediate_tensors`
#    Why:
#       In Eagle3 speculative decoding with Pipeline Parallelism (PP), auxiliary
#       hidden states are collected from specific target model layers (e.g.,
#       layers 2, N/2, N-3). When these layers span multiple PP stages, the last
#       PP rank (where the drafter runs) only sees a subset of aux states, causing
#       `combine_hidden_states` to fail with a k-axis shape mismatch.
#    How：
#       Wrap the inner model's `forward` and `make_empty_intermediate_tensors` to
#       transparently pass aux hidden states through IntermediateTensors across PP
#       stages. Each PP stage carries forward all aux states from previous stages,
#       and the last PP rank merges them into a single list for the drafter.
#    Related PR (if no, explain why):
#       No, vllm-ascend-specific Eagle3 + PP aux-state propagation.
#    Future Plan:
#       Remove this patch once upstream Eagle3 supports collecting aux hidden
#       states that span PP stages without cross-stage propagation.
#
# ** 6. File: worker/patch_fused_moe.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.fused_moe.FusedMoEFactory`
#    Why:
#       The worker process re-imports the MoE factory after the platform
#       patch has already redirected it to AscendMoERunner. Re-applying the
#       monkey-patch directly would wrap an already-patched factory.
#    How：
#       Reuse the platform patch (`platform/patch_fused_moe.py`) so the monkey
#       patch lives in a single module and is applied idempotently during worker
#       initialization.
#    Related PR (if no, explain why):
#       No, see platform/patch_fused_moe.py.
#    Future Plan:
#       Remove this module together with platform/patch_fused_moe.py once upstream
#       exposes a backend dispatch / plugin hook for selecting the MoE runner.
#
# ** 7. File: worker/patch_idex_310.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   MRv1-only item `2` lives in `worker/patch_v1/patch_idex_310.py`; the
#   model/backend level items `1`, `3`, `4` below stay in `worker/`.
#   1. `vllm.model_executor.layers.fla.ops.index.prepare_chunk_indices`
#      `vllm.model_executor.layers.fla.ops.index.prepare_chunk_offsets`
#    Why:
#       310P uses Ascend-friendly chunk index helpers for Qwen GDN prefill.
#    How:
#       Replace upstream FLA chunk index helper functions with 310P implementations.
#
#   2. `vllm_ascend.worker.v1.spec_decode.llm_base_proposer.AscendSpecDecodeBaseProposer.set_inputs_first_pass`
#      (MRv1-only, file: `worker/patch_v1/patch_idex_310.py`)
#    Why:
#       310P needs to protect the tail slot during MTP input_ids shift to avoid
#       GatherV2 corruption from persistent drafter input buffers.
#    How:
#       Reuse the 310P proposer implementation for the first-pass input shift.
#
#   3. `vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention`
#    Why:
#       Qwen GDN needs 310P-specific state helpers, forward core, state dtype,
#       and attention backend/builder wiring.
#    How:
#       Patch Qwen GDN methods to use Ascend GDN implementations and the 310P
#       GDN attention backend. RC devices also route upstream GDNAttentionBackend
#       to the 310P metadata builder.
#
#   4. `vllm.model_executor.models.qwen3_vl.Qwen3_VisionTransformer.rot_pos_emb`
#      (RC only)
#    Why:
#       310P images do not install Triton, so upstream ``HAS_TRITON=False``
#       already selects ``pos_embed_interpolate_native``; no pos-embed rewrite.
#       RC still needs blocking H2D in `rot_pos_emb` to avoid indexing races.
#    How:
#       On RC only, bind `rot_pos_emb_310` from
#       `vllm_ascend/_310p/ops/qwen3vl_310.py`.
#    Related PR (if no, explain why):
#       No, 310P custom operator and backend behavior are vllm-ascend specific.
#    Future Plan:
#       Remove this patch when upstream exposes stable hooks for 310P GDN
#       chunk metadata, spec-decode input layout, backend selection, and
#       vision rot_pos_emb that does not race on 310P RC.
#
# ** 8. File: worker/patch_kimi_k25.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.kimi_k25_vit.Learnable2DInterpPosEmbDivided_fixed.forward`
#    Why:
#       The forward method uses interpolate with ops not supported on NPU.
#    How：
#       Replace with a new forward that uses CPU for interpolate when shape mismatch,
#       and use get_rope_shape to handle the rope shape interpolation.
#    Future Plan:
#       Remove this patch when vLLM aligns with the latest main.
#
# ** 9. File: worker/patch_mamba_utils.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   Shared: `mamba_utils._TEMPORAL_TILES = 1` (read by the V2 Mamba-Hybrid
#   state kernels). The MRv1-only state-copy overrides (`batch_memcpy*`,
#   `collect_mamba_copy_meta`, `do_mamba_copy_block`, `postprocess_mamba_*`,
#   `MambaCopyBuffers.create`, `preprocess_mamba`, layerwise helpers) live in
#   `worker/patch_v1/patch_mamba_utils.py`.
#   1. `vllm.v1.worker.mamba_utils.batch_memcpy_kernel = batch_memcpy_kernel`
#    Why:
#       Oringnal batch_memcpy_kernel implemented in vLLM might encounter bugs when running on
#       Ascend hardwares.
#    How：
#       patch to fix related bugs.
#    Future Plan:
#       Remove this patch when:
#       (1) oringnal batch_memcpy_kernel can run on Ascend hardware.
#       or
#       (2) design a dispatch mechanism for batch_memcpy_kernel.
#   2. `vllm.v1.worker.mamba_utils.batch_memcpy = batch_memcpy`
#    Why:
#       vLLM use BLOCK_SIZE 1024 for batch_memcpy_kernel. This results in suboptimal performance
#       on Ascend hardwares.
#    How：
#       patch to change BLOCK_SIZE to 8192.
#    Future Plan:
#       Remove this patch when:
#       design a dispatch mechanism for batch_memcpy_kernel.
#   3. `mamba_utils.preprocess_mamba = preprocess_mamba`
#    Why:
#       1. preprocess_mamba has a assert logic, cause kv transfer call fails
#       2. preprocess_mamba copy the state of previous step to the last block before kv transfer load
#    How:
#       1. patch to remove assert
#       2. patch to collect per-layer copy metadata in preprocess_mamba. With
#          layerwise KV transfer, copy each layer's state only after that
#          layer finishes loading; otherwise keep the original batched copy.
#    Future Plan:
#       Remove this patch when:
#       vLLM itself supports kv transfer for mamba
#
# ** 10. File: worker/patch_minimax_m2.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.minimax_m2.MiniMaxM2Attention.forward`
#    Why:
#       MiniMax-M2 attention benefits from the NPU fused split-qkv + RMSNorm + rope
#       kernel path.
#    How：
#       Replace `forward` to call `torch.ops.vllm.split_qkv_tp_rmsnorm_rope` before
#       the upstream attention and output projection steps.
#    Related PR (if no, explain why):
#       No, backend-specific fused kernel path.
#    Future Plan:
#       Remove this patch when upstream exposes a backend dispatch path for this
#       fused attention preparation.
#
#
# ** 11. File: worker/patch_mm_input_norm.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.fusion.mm_input_norm.FusedMMInputNorm`
#    Why:
#       v0.32.0 persists processor-derived normalization buffers, so legacy
#       sharded checkpoints fail with missing visual.input_norm.weight/bias.
#       Dummy loading can also overwrite these constants.
#    How:
#       Wrap construction once and register weight/bias as nonpersistent
#       buffers, preserving device normalization and strict weight validation.
#       Applying this on upstream main with the fix retains the same behavior.
#    Related PR:
#       https://github.com/vllm-project/vllm/pull/62767
#    Future Plan:
#       Remove when all supported vLLM baselines contain commit
#       90c4a1a73eecea0428ee4303ad96c9fdeaac3f80 (or an equivalent backport).
#
# ** 12. File: worker/patch_ascend_ops.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update`,
#      `vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn`
#    Why:
#       The upstream CUDA causal_conv1d kernels use `tl.extra.cuda.gdc_wait`,
#       which Ascend Triton does not provide.
#    How：
#       Rebind the two upstream symbols to the AscendC implementations in
#       `vllm_ascend.ops.causal_conv1d`, dropping the CUDA-only block-table and
#       spec-decode kwargs those kernels do not accept. The NPU Triton update
#       kernel is layered on top in `worker/patch_triton.py`, so this module must
#       be imported first (see `worker/__init__.py`).
#    Future Plan:
#       Remove this patch once upstream exposes a backend-dispatch hook for the
#       causal_conv1d kernels.
#
#   2. `vllm.models.common.ops.fused_q_kv_rmsnorm`
#    Why:
#       The NVIDIA fused Q/K RMSNorm Triton kernel also references
#       `tl.extra.cuda.gdc_wait`, absent on Ascend.
#    How：
#       Rebind the symbol (and every module that captured it via a from-import,
#       e.g. the GLM-5.3-Flash vision tower) to a `torch_npu.npu_rms_norm`
#       implementation with the same math.
#    Future Plan:
#       Remove this patch once Ascend Triton can compile the upstream kernel or
#       upstream dispatches the op per backend.
#
#   3. `vllm.model_executor.layers.mhc.MHCPreOp.forward_oot/forward_native`,
#      `vllm.model_executor.layers.mhc.MHCFusedPostPreOp.forward_oot/forward_native`
#    Why:
#       The torch mHC pre path ignores `norm_weight`/`norm_eps`, so the layer
#       input RMSNorm fused by the tilelang CUDA kernel would be dropped.
#    How：
#       Reapply the RMSNorm on top of `mhc_pre_torch`/`mhc_post_torch`.
#    Future Plan:
#       Remove this patch once the torch mHC kernels honour norm_weight/norm_eps.
#
# ** 14. File: worker/patch_qwen3_5.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_core`
#    Why:
#       The class Qwen3_5GatedDeltaNet reuse the `_forward_core` method of Qwen3NextGatedDeltaNet,
#       but the ascendC ops of Qwen3NextGatedDeltaNet do not support ssm_state with float32 format.
#    How：
#       patch Qwen3_5GatedDeltaNet._forward_core to use triton ops like `fused_recurrent_gated_delta_rule`.
#    Future Plan:
#       Remove this patch when all ops in _forward_core support both Qwen3_5 and Qwen3Next.
#
# ** 15. File: worker/patch_qwen3_dflash.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.qwen3_dflash.DFlashQwen3Model.precompute_and_store_context_kv`
#    Why:
#       The function directly calls the ops.rms_norm and ops.rotary_imbedding operators,
#       but NPU does not have a corresponding implementation.
#    How：
#       Replace ops.* with the internal implementation of vllm-ascend.
#    Future Plan:
#       Remove this patch when vllm-ascend supports pattern matching for ops.*.
#
# ** 16. File: worker/patch_spec_decode_310.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   MRv2-only (310P): CPU spec-decode helpers + draft MTP routing. Every target
#   lives under `vllm.v1.worker.gpu.spec_decode.*` / `vllm_ascend.worker.v2.*`.
#   1. `vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.prepare_prefill_inputs`
#   2. `vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.prepare_decode_inputs`
#   3. `vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.update_draft_inputs`
#      (on vLLM >= the #60335 rename these resolve to
#      `vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.*`)
#    Why:
#       The upstream AR speculator builds draft inputs with GPU/tensor ops that
#       310P cannot run; 310P moves that work to CPU helpers.
#    How：
#       Rebind the three module-level functions onto
#       `vllm_ascend._310p.worker.v2.spec_utils.*_cpu`.
#    Related PR (if no, explain why):
#       No, 310P-only hardware constraint.
#    Future Plan:
#       Remove when the upstream AR speculator builds these inputs on CPU or
#       behind a device-agnostic path.
#
#   4. `vllm_ascend.worker.v2.aclgraph_utils.ModelWithContext.embed_input_ids`
#    Why:
#       The draft `ModelWithContext` wrapper does not forward `embed_input_ids`,
#       which Qwen MTP needs.
#    How：
#       Add an `embed_input_ids` method that delegates to
#       `self.original_model.embed_input_ids` when not already present.
#    Future Plan:
#       Remove when upstream forwards `embed_input_ids` from ModelWithContext.
#
#   5. `vllm_ascend.worker.v2.spec_decode.init_speculator`
#      (+ the by-name rebind in `vllm_ascend.worker.v2.model_runner`)
#    Why:
#       310P needs its own MTP speculator (`AscendMTPSpeculator310`).
#    How：
#       Replace `init_speculator` with a 310P router that returns
#       `AscendMTPSpeculator310` for plain MTP and delegates to the original
#       otherwise; rebind the model_runner by-name reference as well.
#    Future Plan:
#       Remove once the MTP speculator is selected through a device dispatch.
#
# ** 18. File: worker/patch_bind_kv_cache.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   The `bind_kv_cache` / `bind_kv_cache_to_layers` implementations are shared:
#   `worker/patch_attn_utils.py` rebinds them onto
#   `vllm.v1.worker.gpu.attn_utils` and onto `vllm.v1.worker.utils`. The
#   `vllm.v1.worker.utils` binding is consumed by the V1 Model Runner and by the
#   310P V2 Model Runner (`vllm_ascend/_310p/worker/v2/model_runner.py` imports
#   `bind_kv_cache` from it by name), so it is installed from
#   `worker/patch_attn_utils.py`, not from the MRv1-only `patch_v1` package.
#   1. `vllm.v1.worker.utils.bind_kv_cache`
#    Why:
#       'bind_kv_cache' func will raise an exception when current_platform is npu.
#    How：
#       Replace with a new bind_kv_cache.
#       Skip the raise.
#    Related PR (if no, explain why):
#       It need discuss.
#    Future Plan:
#       Remove this patch after discussing with vllm community and adapting bind_kv_cache to npu.
#
# ** 17. File: worker/patch_qwen3vl.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.qwen3_vl.Qwen3VLForConditionalGeneration._get_deepstack_input_embeds`
#   2. `vllm.model_executor.models.qwen3_vl_moe.Qwen3MoeLLMForCausalLM.start_layer`,
#      `vllm.model_executor.models.qwen3_vl_moe.Qwen3MoeLLMForCausalLM.end_layer`
#    Why:
#       Qwen3-VL-MoE checks the language-model pipeline boundary on non-first
#       PP ranks, but Qwen3MoeLLMForCausalLM keeps start_layer/end_layer only
#       on the inner model object.
#    How:
#       Expose start_layer/end_layer properties on Qwen3MoeLLMForCausalLM and
#       forward them to the inner model.
#    Future Plan:
#       Remove this patch when upstream vLLM exposes these PP layer boundaries
#       on the Qwen3-VL-MoE language-model wrapper.
#   3. `vllm.model_executor.models.qwen3.Qwen3Attention.forward` and
#      `vllm.model_executor.models.qwen3_moe.Qwen3MoeAttention.forward`
#    Why:
#       support triton_split_qkv_rmsnorm_mrope fused kernel for Qwen3Attention and Qwen3MoeAttention.
#    How：
#       override forward method with the triton_split_qkv_rmsnorm_mrope fused kernel,
#       when using mrope.
#    Future Plan:
#       Remove this patch when vllm-ascend supports pattern matching for this fused kernel.
#
# ** 19. File: worker/patch_routed_experts_capture.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.fused_moe.routed_experts_capturer.RoutedExpertsCapturer.capture`
#    Why:
#       The upstream implementation doesn't support vllm-ascend specific MoE communication types
#       (ALLTOALL and MC2). In the SP + modular-kernel path, the original code cannot correctly
#       handle tensor splitting and all-gather operations on NPU, especially when tokens are
#       unevenly distributed across TP ranks or padded to max_tokens in MC2 mode.
#    How：
#       Override the capture method to add support for vllm-ascend's MoECommType:
#         - Check `_EXTRA_CTX.moe_comm_type` to determine if ALLTOALL or MC2 mode is active
#         - Calculate correct gather_topk_ids_shape based on communication type:
#           * ALLTOALL: uses actual token_num_per_dp for shape calculation
#           * MC2: uses padded max_tokens * tp_size for shape calculation
#         - Properly handle tensor_split and all_gather operations for NPU distributed communication
#    Future Plan:
#       Remove this patch when upstream vLLM supports MoE communication type abstraction that
#       can be extended by hardware plugins like vllm-ascend.
#
# ** 20. File: worker/patch_step3p5.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.step3p5.Step3p5Attention.forward`
#    Why:
#       Add split_qkv_rmsnorm_rope support for step3.5/3.7. This model can't use
#       fusion pass to enable this op because of 2 reasons: 1) Step uses
#       Gemmanorm instead of normal norm, so existing fusion pass can't be
#       matched. 2) Step has 2 kinds of attention layer (full attention and
#       sliding window attention), each has different number of q_head. Right
#       now, torch.compile will use same pattern to match different attention
#       layer so there will be shape mismatch in split op.
#    How:
#       Monkey-patch Step3p5Attention.forward to enable split_qkv_rmsnorm_rope.
#    Future Plan:
#       Remove this patch once torch.compile fully supports matching pattern from
#       op's params.
#   2. `vllm.model_executor.models.step3p5.FusedMoEBlock.__init__`
#      `vllm.model_executor.models.step3p5.Step3p5DecoderLayer.__init__`
#      `vllm.model_executor.models.step3p5.Step3p5DecoderLayer.forward`
#      `vllm.model_executor.models.step3p5.Step3p5Model.forward`
#    Why:
#       Add SP support for step3.5/3.7. Upstream step3.5/3.7 doesn't support SP.
#    How:
#       Monkey-patch Step3p5 to enable SP.
#    Future Plan:
#       Remove this patch once upstream SP completes refactor.
#
# ** 21. File: worker/patch_triton.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.mamba.ops`, `vllm.model_executor.layers.fla.ops`,
#      `vllm.v1.worker.gpu.sample.gumbel.gumbel_sample`
#    Why:
#       triton ops in vLLM perform not good on NPU. And there is no dispatch mechanism for triton ops.
#    How：
#       override triton ops in vLLM with ascend implementation
#    Related PR (if no, explain why):
#       Let vLLM support triton ops dispatch.
#    Future Plan:
#       Remove this patch when vLLM support the dispatch function.
#
#   2. `triton.next_power_of_2`
#    Why:
#       The Triton version bundled with torch_npu on Ascend NPU
#       does not include `next_power_of_2`, which is called by
#       upstream vLLM and vLLM-Ascend code in 94+ places.
#       Additionally, when Triton is not available (HAS_TRITON=False),
#       vLLM uses TritonPlaceholder which also lacks this function.
#    How：
#       Import `triton` from vllm.triton_utils (which handles both
#       real Triton and TritonPlaceholder) and inject `next_power_of_2`
#       onto the module, reusing `vllm.utils.math_utils.next_power_of_2`.
#    Related PR (if no, explain why):
#       No, torch_npu Triton compatibility issue.
#    Future Plan:
#       Remove this patch when torch_npu's Triton includes
#       next_power_of_2 or when vLLM no longer calls triton.next_power_of_2.
#
#   3. `vllm.third_party.flash_linear_attention.ops.kda`
#    Why:
#       GLM-5.3-Flash and Kimi KDA layers import `fused_recurrent_kda` /
#       `chunk_kda_with_fused_gate` from upstream FLA. Those kernels are CUDA
#       Triton; Ascend already has NPU Triton equivalents under
#       `vllm_ascend.ops.triton.kda`.
#    How：
#       Rebind the FLA kda entry points to the NPU implementations before the
#       model is constructed. The NPU wrappers expand GLM's bounded (safe)
#       gate and beta sigmoid in Python because the NPU recurrent kernel does
#       not fuse `COMPUTE_GATE` / `SIGMOID_BETA`.
#    Related PR (if no, explain why):
#       Native FP8 serving of zai-org/GLM-5.3-Flash on Ascend 950.
#    Future Plan:
#       Remove this patch when vLLM Triton ops dispatch to the Ascend backend.
#
#   4. `vllm.v1.worker.gpu.sample.logprob`, `vllm.v1.worker.gpu.sample.penalties.apply_penalties`,
#      `vllm.v1.worker.gpu.sample.gumbel.gumbel_sample`
#    Why:
#       triton ops in vLLM perform not good on NPU. And there is no dispatch mechanism for triton ops.
#       apply_penalties also fails on large input shape because of the triton kernel limitation.
#    How：
#       override triton ops in vLLM with ascend implementation
#       re-write apply_penalties kernel with minimum change to support large input shape.
#    Test:
#       UT added at vllm-ascend\tests\e2e\nightly\single_node\ops\singlecard_ops\triton\test_penality.py
#    Related PR (if no, explain why):
#       Let vLLM support triton ops dispatch.
#    Future Plan:
#       Remove this patch when vLLM support the dispatch function.
#
#   5. `vllm.v1.worker.gpu.metrics.logits.libdevice`
#    Why:
#       The upstream `get_num_nans` Triton kernel imports its libdevice
#       functions from the default CUDA-oriented module. On Ascend, this makes
#       Triton resolve CUDA libdevice symbols instead of the CANN equivalents,
#       causing the kernel compilation to fail.
#    How:
#       Rebind `metrics.logits.libdevice` to
#       `triton.language.extra.cann.libdevice`. Existing references to
#       `get_num_nans` in the sampler and rejection sampler then use the CANN
#       libdevice when the kernel is compiled.
#    Related PR (if no, explain why):
#       No. This is a Triton-Ascend backend compatibility patch for the
#       upstream module-level libdevice import.
#    Future Plan:
#       Remove this patch once vLLM selects the Triton libdevice through a
#       backend-dispatch mechanism.
#
#   6. `vllm.v1.worker.gpu.sample.thinking_budget._load_effective_token`,
#      `vllm.v1.worker.gpu.sample.thinking_budget._update_committed_marker_cache_kernel`
#    Why:
#       The upstream thinking-budget kernels expose two independent
#       Triton-Ascend compiler limitations. A helper with pointer arguments and
#       branch-local returns fails TTIR-to-Linalg materialization when called
#       from a dynamic `tl.range`. The marker-cache kernel also uses chained
#       runtime boolean expressions that older Triton-Ascend versions cannot
#       compile.
#    How:
#       Replace the helper with complementary masked loads followed by
#       `tl.where`, and replace chained three-term conditions in the
#       marker-cache kernel with nested two-term conditions. The scan and
#       thinking-budget semantics remain unchanged.
#    Related PR (if no, explain why):
#       No. These are Triton-Ascend compiler compatibility workarounds.
#    Future Plan:
#       Remove the `_load_effective_token` patch after the new Q4
#       Triton-Ascend release is available. Remove the marker-cache kernel
#       patch when Triton-Ascend 3.6.0 is the minimum supported version.
#
#   7. `vllm.v1.worker.gpu.sample.trace_replay.apply_trace_tokens`
#    Why:
#       Ascend rejects an empty Triton launch grid because it produces
#       `coreDim=0`.
#    How:
#       Replace the outer caller with an equivalent implementation that returns
#       before launching the unchanged upstream kernel when the batch is empty.
#    Future Plan:
#       Remove this patch when upstream guards empty launch grids.
#
#   8. `vllm.v1.worker.gpu.sample.output.SamplingMaskTensors.from_logits`
#    Why:
#       Triton-Ascend can allocate excessive UB space for the sampling-mask
#       kernel when the logits vocabulary dimension has a stride greater than
#       one, causing compilation to fail with UB overflow. Reducing the boolean
#       keep mask directly also returns one per tile instead of the finite-logit
#       count on Triton-Ascend. The upstream row-wise bit packing additionally
#       lowers to scalar-heavy variable shifts and width-8 reductions.
#       Speculative decoding also requires a separate mask for each committed
#       token in the upstream request-major output layout.
#    How:
#       Make logits contiguous only when the vocabulary dimension is strided,
#       cast the keep mask to int32 before reducing it, and use a 4096-element
#       tile to keep the corrected reduction within the NPU UB limit. Accept
#       `cu_num_logits` and `rows_per_request` for the upstream request-major
#       API, reading logits row `cu_num_logits[req_idx] + slot_idx` and writing
#       output row `req_idx * rows_per_request + slot_idx`. Mask inactive-slot
#       loads so their masks and counts are zero. Read offsets and sampled counts
#       on device for graph replay, and skip the kernel launch for empty batches.
#       Return the five-field `SamplingMaskTensors`, including `rows_per_request`,
#       with zero-width `token_ids` so upstream `tolists()` uses the exact bitmask
#       fallback. Pack bits by transposing `[512, 8]` to `[8, 512]`, multiplying
#       by compile-time bit weights, and reducing the contiguous 8-row axis so
#       the backend emits vector transpose, multiply, and reduction instructions.
#    Test:
#       Regression coverage is in
#       `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sampling_mask.py`.
#    Related PR (if no, explain why):
#       No. This is a Triton-Ascend compiler compatibility workaround.
#    Future Plan:
#       Remove this patch when Triton-Ascend can compile and efficiently lower
#       the upstream kernel, or after an equivalent fix lands upstream.
# ** 22. File: worker/patch_attn_utils.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.attn_utils.get_kv_cache_spec`
#    Why:
#       The current v2 worker still goes through the shared upstream v1 helper
#       to build KV cache specs. For Ascend MLA layers that helper returns the
#       generic `MLAAttentionSpec`, but NPU-side cache allocation and reshape
#       logic expects `AscendMLAAttentionSpec`.
#    How：
#       Monkey-patch `get_kv_cache_spec` so regular attention layers keep the
#       upstream behavior while MLA layers are rewritten to
#       `AscendMLAAttentionSpec`, including the FA-quant head-size adjustment.
#    Related PR (if no, explain why):
#       No. This is a plugin-side compatibility patch for the current upstream
#       helper path.
#    Future Plan:
#       Remove this patch once upstream adds a backend hook for KV cache spec
#       construction or v2 worker no longer depends on the shared v1 helper.
#
#   2. `DeepseekV32IndexerCache.get_attn_backend`
#    Why:
#       SFA indexer cache layers require the Ascend cache-only backend;
#       the upstream indexer backend is GPU-specific.
#    How：
#       Route SFA indexer cache layers to the existing
#       `AscendSFAIndexerBackend`.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm-ascend/pull/13069
#    Future Plan:
#       Remove this patch once upstream adds a backend hook for KV cache spec
#       construction or v2 worker no longer depends on the shared v1 helper.
#
#   3. `vllm.v1.worker.gpu.attn_utils.prepare_kernel_block_sizes`
#    Why:
#       vLLM #57169 stops splitting a cache group whose KV tensors are
#       block-outermost packed (`block_stride > layer_stride`). Ascend layerwise
#       reuse aliases layers inside one physical slot (`layer_stride == 0`), so
#       the group silently keeps the manager block size while NoPE SFA
#       addresses 256-token blocks although its backend, metadata builder and
#       block table all expect 128-token kernel blocks, so KV is read wrong.
#    How：
#       Re-run the selection with an alias-aware packing check
#       (`0 < layer_stride < block_stride`) so alias layouts still split.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/57169
#    Future Plan:
#       Remove this patch once upstream stops treating alias layouts as packed.
#
#   4. `vllm.v1.worker.gpu.attn_utils._allocate_kv_cache`,
#      `vllm.v1.worker.gpu.attn_utils._reshape_kv_cache`,
#      `vllm.v1.worker.gpu.attn_utils.allocate_kv_cache`,
#      `vllm.v1.worker.gpu.attn_utils.bind_kv_cache`,
#      `vllm.v1.worker.gpu.attn_utils.bind_kv_cache_to_layers`,
#      plus the by-name rebinds in
#      `vllm.v1.worker.gpu.model_runner.init_kv_cache.__globals__`
#      (`allocate_kv_cache`, `bind_kv_cache`)
#    Why:
#       Ascend allocates per-layer (k, v) KV caches and needs its own
#       allocate/reshape/bind path; the upstream symbols are GPU-specific.
#       Upstream has two live variants across versions: vLLM #51718 made
#       `allocate_kv_cache` the live symbol, and vLLM main (#53781) routes
#       `init_kv_cache` through `bind_kv_cache_to_layers`, so rebinding both
#       keeps every supported version covered.
#    How：
#       Rebind the upstream allocate/reshape/bind symbols (and the copies already
#       captured by name inside `init_kv_cache.__globals__`) to the
#       `vllm_ascend.worker.v2.attn_utils` /
#       `vllm_ascend.patch.worker.patch_bind_kv_cache` implementations.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/51718
#       https://github.com/vllm-project/vllm/pull/53781
#    Future Plan:
#       Remove once upstream exposes a backend hook for KV cache
#       allocation/binding.
#
# ** 23. File: worker/patch_block_table.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.block_table.BlockTables`
#    Why:
##      vllm-ascend need to initialize slot mapping as torch.int32 dtype,
#       but vllm default is torch.int64 dtype.
#    How：
#       replace BlockTables with AscendBlockTables which initialize slot mapping
#       as torch.int32 dtype.
#    Future Plan:
#       remove this patch when vLLM-ascend's BlockTables can initialize
#       slot mapping as torch.int64 dtype.
#
# ** 24. File: worker/patch_dflash_speculator.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashCudaGraphManager`
#    Why:
#       The v2 DFlash spec-decode path uses upstream `DFlashCudaGraphManager`
#       (CUDA graph) for spec decoding, which is not usable on Ascend.
#    How：
#       Replace `DFlashCudaGraphManager` with the Ascend `DFlashAclGraphManager`
#       (ACL graph) on the upstream speculator module.
#    Related PR (if no, explain why):
#       No, vllm-ascend v2 spec-decode ACL graph integration.
#    Future Plan:
#       Remove this patch once upstream exposes a backend-dispatchable spec-decode
#       graph manager abstraction.
#
# ** 25. File: worker/patch_eagle_speculator.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.SpeculatorCudaGraphManager`
#       (named `vllm.v1.worker.gpu.spec_decode.autoregressive.speculator` before
#       upstream vLLM #60335; both supported lanes use the new path).
#    Why:
#       The shared v2 autoregressive speculative-decoding path (Eagle/MTP) uses
#       an upstream CUDA graph manager, which is not usable on Ascend.
#    How：
#       Replace the shared upstream manager with `AutoRegressiveAclGraphManager`
#       (ACL graph).
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm-ascend/pull/14310
#    Future Plan:
#       Remove this patch once upstream exposes a backend-dispatchable spec-decode
#       graph manager abstraction.
#
# ** 26. File: worker/patch_input_batch.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.input_batch.InputBatch`
#    Why:
#       vllm use InputBatch to make dummy tensors. in `model_runner.py` and `cudagraph_utils.py`
#       which make it difficult to inherit from vllm methods.
#    How：
#       replace InputBatch with AscendInputBatch.
#    Future Plan:
#       remove this patch when vLLM-ascend's make_dummy behavior aligns with vLLM.
#
# ** 27. File: worker/patch_model_state.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.model_states.default.init_model_state`
#    Why:
##      vllm's prepare_attn in ModelState is different from vllm,
#       we need to override init_model_state.
#    How：
#       Define AscendModelState and initialize it in init_model_state.
#    Future Plan:
#       remove this when vllm-ascend's attention metadata is align with vllm.
#
#   2. `vllm.v1.worker.gpu.model_states.interface.ModelState.gather_mm_embeddings`
#    Why:
#       An idle PCP rank can retain a zero-token request inside an image span.
#    How:
#       Return empty media embeddings and a mask for an idle PCP rank so it
#       can continue to the shared padded token embedding exchange.
#    Related PR:
#       https://github.com/vllm-project/vllm/pull/64435
#    Future Plan:
#       Remove the wrapper once the paired vLLM includes the upstream guard.
#
# ** 28. File: worker/patch_use_v2_model_runner.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.vllm.VllmConfig.use_v2_model_runner`
#    Why:
#       EngineCore subprocesses only load global/platform patches, while workers
#       also import this compatibility module. The actual monkey-patch is defined
#       in `platform/patch_use_v2_model_runner.py` (default-v2 selection plus
#       remaining V2/V1 feature patches).
#    How：
#       Reuse the platform patch so EngineCore and worker processes share the
#       same `use_v2_model_runner` behavior.
#    Related PR (if no, explain why):
#       See platform/patch_use_v2_model_runner.py.
#    Future Plan:
#       Remove this module together with the platform patch once vllm-ascend
#       fully supports the v2 model runner.
#
# ** 29. File: worker/patch_uva.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.buffer_utils.UvaBuffer`
#    Why:
#       ASCEND NPUs do not support UVA in general. The default UVA buffer must be
#       replaced with a wrapper that keeps CPU and NPU views of the same buffer.
#    How：
#       Bind `UvaBuffer` to `UvaBufferWrapper`, which allocates a pinned CPU
#       tensor and either maps it for real NPU UVA (when
#       `pinned_mem_register:True` and a compatible triton-ascend is installed)
#       or falls back to an independent NPU tensor with explicit dirty-row
#       copying. It exposes `.cpu` / `.np` / `.uva()` to mimic the upstream
#       `UvaBuffer` interface.
#    Future Plan:
#       Remove this patch when NPU supports UVA natively.
#
# ** 30. File: worker/patch_dspark.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.spec_decode.dspark.utils.load_dspark_model`,
#      `vllm.v1.worker.gpu.spec_decode.dspark.speculator.load_dspark_model`
#    Why:
#       Same-checkpoint DSpark drafts (e.g. DeepSeek-V4 MTP, weights under
#       `mtp.*`) reuse the target weights and declare no quantization of their
#       own, but upstream `load_dspark_model` derives the draft quant config via
#       `get_draft_quant_config`, which returns None for them. That builds an
#       unquantized draft, and a W4A8/W8A8 target checkpoint cannot be loaded
#       into it (the draft linear layers lack the `weight_offset`/
#       `weight_scale`/`scale_bias` params the checkpoint ships), failing with
#       a KeyError.
#    How：
#       For same-checkpoint drafts (`draft_model_config.model ==
#       model_config.model`), temporarily redirect `get_draft_quant_config` to
#       the target quant config during `load_dspark_model`, then restore it.
#       Self-contained drafts (e.g. Qwen3 DSpark speculators) keep their own
#       quant config.
#       Mark draft reconstruction for platform validation (PR #20570).
#       Disabled drafts may inherit the target collection phase; additional_config
#       and the existing Ascend config initialization behavior remain unchanged.
#    Related PR:
#       https://github.com/vllm-project/vllm-ascend/pull/20570
#    Future Plan:
#       Remove this patch once upstream `load_dspark_model` inherits the target
#       quant config for same-checkpoint drafts.
#       Remove the draft scope when upstream exposes draft construction context
#       to the platform validation hook.
#
# ** 31. File: worker/patch_adaptive_verification.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.spec_decode.adaptive_verification._assign_draft_token_budget_compiled`
#    Why:
#       The upstream adaptive-verification draft-budget allocator is wrapped by
#       `torch.compile`, whose compiled path is not supported on Ascend. In
#       addition, the current A5 `index_fill_` implementation converts its
#       device index tensor to a host vector, introducing synchronization
#       proportional to the number of indices.
#    How:
#       Run the original upstream allocator eagerly, preserving its algorithm,
#       and use a scoped `TorchFunctionMode` to route only `index_fill_` through
#       `DeviceOperator`. The A5 adaptor temporarily implements it with the
#       equivalent `scatter_` operation; other hardware keeps the native path.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/47808
#    Future Plan:
#       Remove the scoped `index_fill_` interception once the native A5 operator
#       accepts device indices without synchronization. Remove this patch
#       entirely once the compiled allocator is also supported on Ascend.
#
# ** 32. File: worker/patch_model_runner.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.worker.gpu.model_runner.GPUModelRunner.initialize_kv_cache`
#    Why:
#       Upstream filters per-layer cache values by `cache.device`, but Ascend
#       allocates K/V tuples and Conv/SSM lists. Returning only the first tensor
#       avoids that error but drops V/SSM from the dictionary given to connectors.
#    How:
#       Adapt the upstream initializer to flatten only the runner's cache list
#       before device filtering. Preserve the original dictionary and container
#       types for model bindings and connector registration; remove the old
#       first-tensor wrapper in patch_attn_utils.py.
#    Related PR (if no, explain why):
#       No upstream PR linked; this adapts Ascend multi-tensor allocations.
#    Future Plan:
#       Remove this override when upstream supports multi-tensor allocations
#       during device filtering without truncating connector cache entries.
#       Until then, keep the copied initializer aligned with supported vLLM.
#
#   2. `vllm.v1.worker.gpu.model_runner.copy_kv_cache_blocks_inplace`
#    Why:
#       Runner cache flattening alone does not establish that upstream's
#       storage-copy paths support every Ascend segmented cache layout.
#    How:
#       Rebind the helper imported by the MRv2 runner to the existing Ascend
#       implementation, which copies individual tensor segments and deduplicates
#       views by data_ptr. Its existing layout restrictions still apply.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm-ascend/pull/17451
#    Future Plan:
#       Remove this rebind once the upstream helper is validated for supported
#       Ascend layouts, including segmented Conv/SSM storage, shared views and
#       multiple kernel blocks per scheduler block. If #17451 is integrated,
#       consolidate the duplicate runner rebind into one patch module.
#
#   3. `vllm.v1.worker.gpu.model_runner.dispatch_cg_and_sync_dp`
#    Why:
#       With sharded PCP decode, the dispatch token count is rank-local, but
#       the runner still passes the global request count, so no uniform decode
#       graph matches.
#    How:
#       When `is_pcp_decode_sharding_enabled()` holds, derive the request
#       count from the local tokens and the uniform query length.
#    Related PR (if no, explain why):
#       No upstream PR yet; vLLM #52162 still passes the global request count.
#    Future Plan:
#       Remove once upstream dispatches sharded PCP decode with local counts.
#
# ** 33. File: platform/patch_vision.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.vision.FusedInputNorm.forward`
#    Why:
#       Upstream vLLM uses PyTorch 2.13.0, which requires eps > 0 for training
#       but allows eps >= 0 for inference. vllm-ascend bundles PyTorch 2.10.0,
#       which does not distinguish scenarios and requires eps > 0 in all cases.
#       So when upstream FusedInputNorm passes eps=0.0 to F.batch_norm it works
#       fine upstream, but fails on vllm-ascend with "batch_norm eps must be
#       positive".
#    How：
#       Monkey-patch FusedInputNorm.forward to use eps=1e-5 instead of 0.0.
#       The patch is guarded with contextlib.suppress(ImportError) so it does
#       not crash on release wheels (v0.26.0) where FusedInputNorm does not exist.
#       Upstream PR #51734 (dc5101fb1b, Aug 10) rewrote FusedInputNorm.forward to
#       use a broadcast multiply-add (x * weight + bias) instead of F.batch_norm,
#       removing running_mean/running_var. That commit is included in the target
#       16cfe728; on those versions FusedInputNorm.forward is used as-is
#       (multiply-add).
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/50411
#       https://github.com/vllm-project/vllm/pull/51734
#    Future Plan:
#       Remove this patch once vllm-ascend's bundled PyTorch >= 2.13.0
#       (which, like upstream, allows eps >= 0 for inference).
#
# ** 34. File: platform/patch_indexer_kv_dtype.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.attention.AttentionConfig.indexer_kv_dtype`
#      `vllm.config.attention.IndexerKVDType`
#    Why:
#       DeepSeek V4 (and similar Ascend sparse-attention models) use an `int8`
#       indexer K cache. Upstream vLLM types `indexer_kv_dtype` as the Literal
#       `IndexerKVDType = Literal["bf16", "fp8", "mxfp4", "nvfp4"]`, which rejects
#       `"int8"` at CLI/config validation with a pydantic `literal_error` -- before
#       the value reaches `kv_cache_dtype_str_to_dtype`, which already supports
#       `int8` (maps to `torch.int8` upstream, see `worker/patch_kv_cache_dtype.py`).
#       So `vllm serve ... --attention_config.indexer_kv_dtype int8` fails to start
#       even though the Ascend indexer kernels (`vllm_ascend/models/deepseek_v4/`)
#       expect it.
#    How：
#       Widen the accepted `Literal` to include `"int8"` and rebuild the pydantic
#       dataclass schema in place -- without editing the upstream vllm tree. The
#       field's Literal is held in three places (the module-level `IndexerKVDType`
#       symbol, the class `__annotations__`, and the stdlib `__dataclass_fields__`
#       `.type`); all three are updated, then `pydantic.dataclasses.rebuild_dataclass`
#       is called with `force=True` to regenerate the validator + core schema. Runs
#       as a platform patch (in `pre_register_and_update`, after the `--attention-config`
#       argparse args are registered and before `parse_args`), so the per-call
#       `TypeAdapter(AttentionConfig)` used to validate the dotted-path argument
#       picks up the widened Literal. Idempotent: no-ops if `int8` is already present.
#    Related PR (if no, explain why):
#       No, Ascend-specific int8 indexer cache support not yet upstream.
#    Future Plan:
#       Remove this patch once upstream `IndexerKVDType` includes `"int8"` (or once
#       the indexer kv dtype is pluggable like the fp8 kv-cache-dtype mechanism).
#
# ** 35. File: platform/patch_parallel_config.py**
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.config.parallel.ParallelConfig._validate_parallel_config`
#    Why:
#       The v0.29.0 release rejected PCP > 1 combined with DP > 1 in its shared
#       validator, preventing Ascend's PCP+DP implementation from being reached.
#       Upstream #54523 scopes this restriction to CUDA/ROCm instead; the pinned
#       main already contains that fix.
#    How:
#       Removed with the v0.31.0 boundary: v0.31.0 equals the pinned main and
#       already contains #54523, so no release-only validator override applies.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/54523/files
#       Upstream commit: 7c2f1ff4958eaf0818405e9192c71608fe4a16b1.
#       Release source: 98dff2a81d747d1dba01a47f939f48c3526d4206.
#    Future Plan:
#       Re-add only if a supported pin predates #54523 or an equivalent
#       backend-scoped check, then verify PCP+DP construction and execution,
#       retained invalid-config rejection, and Ascend EPLB validation.
#
#   2. `vllm.config.parallel.ParallelConfig.use_sequence_parallel_moe`
#    Why:
#       Upstream requires DP > 1 for MoE sequence parallelism. Ascend
#       FlashComm also supports the TP/EP, DP=1 topology, where rank-local
#       token sharding is still required.
#    How:
#       Replace the property with the upstream predicate minus only the
#       `data_parallel_size > 1` condition. Backend, EP, and TP checks remain.
#    Related PR (if no, explain why):
#       No, this enables an Ascend FlashComm-specific topology.
#    Future Plan:
#       Remove this patch when upstream provides a backend capability hook for
#       enabling MoE sequence parallelism with DP=1.
#
# ** File: worker/patch_mrope_vit_setup.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.layers.rotary_embedding.mrope_vit_setup`
#    Why:
#       Reduce ViT mRoPE setup UB pressure on Ascend A5.
#    How:
#       Copy the upstream vit_mrope_setup wrapper and change BLOCK_N from 32
#       to 16, matching the launch grid divisor. Keep the upstream kernel
#       unchanged. Rebind both the standard MiniMax vision tower alias and the
#       Ascend shadow-module alias if already loaded; subsequent imports
#       use the patched wrapper.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/58526
#       https://github.com/vllm-project/vllm/pull/58673
#    Future Plan:
#       Remove once upstream supports a backend-specific setup block size
#       suitable for Ascend UB capacity.
#

# ** File: platform/patch_shm_notify.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.distributed.device_communicators.shm_broadcast.SpinCondition.__init__`
#   2. `vllm.distributed.device_communicators.shm_broadcast.SpinCondition.record_read`
#    Why:
#       Sustained SHM fast-path reads bypass notification polling. CONFLATE
#       limits payloads but internal activate_read commands can accumulate.
#    How:
#       Backport upstream initialization and poll/recv behavior, servicing the
#       notification socket every two seconds during successful reads.
#       SHM and cancellation logic are unchanged.
#    Related PR (if no, explain why):
#       Merged upstream: https://github.com/vllm-project/vllm/pull/63165
#    Future Plan:
#       Remove once the supported vLLM version includes upstream PR #63165.

# ** File: platform/patch_lopt_tokenization.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.renderers.hf_renderer.HFRenderer`
#    Why:
#       Long-text prompts serialize tokenization on a single thread, which
#       dominates end-to-end latency for large-context requests on Ascend.
#    How:
#       Enable lossless overlapping parallel tokenization (LoPT) behind
#       VLLM_ASCEND_LOPT_ENABLE: split the prompt into overlapping chunks,
#       tokenize them on a worker pool, and splice the results at
#       position-identical boundary tokens after verification.
#    Related PR (if no, explain why):
#       No; this is an Ascend-side optimization.
#    Future Plan:
#       Contribute LoPT upstream once the renderer API exposes a hook for
#       parallel tokenization.
#
# ** File: platform/patch_trace.py ** and ** worker/patch_trace.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm_ascend.patch.platform.patch_trace`
#      `vllm_ascend.patch.worker.patch_trace`
#    Why:
#       Disaggregated prefill/decode request timelines are hard to diagnose
#       without lightweight tracing; enabling full profilers is too invasive.
#    How:
#       Add optional timeline tracing for P/D requests, enabled via
#       VLLM_ASCEND_TRACE=1. Trace logs are written per request and can be
#       parsed with tools/trace/parse_logs.py into a timeline report.
#    Related PR (if no, explain why):
#       No; this is a diagnostics capability.
#    Future Plan:
#       Retire once vLLM exposes equivalent request-level tracing hooks.
# ** File: platform/patch_prefill_length_validation.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.engine.async_llm.AsyncLLM._add_request`
#    Why:
#       The P/D proxy reduces prefill generation to one token, hiding the
#       original generation budget from the producer's length validation.
#    How:
#       Validate prompt length plus the forwarded original budget before
#       submitting matching model requests on KV producer nodes.
#    Related PR (if no, explain why):
#       No; preserves the CANN P/D proxy contract from Ascend PR #21249.
#    Future Plan:
#       Remove once upstream P/D admission validates the original budget.
#
# ** File: platform/patch_kv_load_failure_reason.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `Scheduler.update_from_output` on the classes that own-define it
#      (upstream Scheduler and RecomputeScheduler; the async variants
#      inherit the wrap via MRO)
#    Why:
#       In P/D disaggregated deployments a D-side request whose remote KV
#       load fails is terminated with FINISHED_ERROR and the client
#       receives an empty response, so clients cannot tell why the
#       request died or that they should retry.
#    How:
#       Post-process each step's outputs: for every ERROR EngineCoreOutput
#       with no tokens and no stop_reason, ask the connector to attribute
#       the failure one-to-one (block-intersection proof plus
#       handle-deadline coloring: "kv_handle_expired; please retry" vs
#       "kv_load_failed; please retry"), then rewrite finish_reason to
#       STOP carrying the reason so it survives to the serving layer.
#       No-op for connectors without get_kv_load_failure_reason and for
#       steps without invalid blocks.
#    Related PR (if no, explain why):
#       No; pairs with the mooncake connector handle_deadline (H1-H7) work.
#    Future Plan:
#       Propose the per-request load-failure reason channel upstream;
#       retire this patch once the upstream scheduler emits reasons
#       itself.
#
#   2. `OpenAIServingChat.chat_completion_stream_generator` and
#      `OpenAIServingCompletion.completion_stream_generator` (streaming)
#    Why:
#       The upstream streaming generators drop chunks of requests that
#       have not produced a token yet ("chunked prefill" empty-chunk
#       filter), so the finish chunk of a zero-token KV-load failure is
#       swallowed and the client still receives a bare `data: [DONE]`;
#       OpenAI-compatible SDKs collapse the missing finish to an
#       empty/unknown turn with no retry hint.
#    How:
#       Wrap the generators: tee the engine result stream to record
#       marker stop_reasons ("kv_handle_expired/kv_load_failed; please
#       retry"), forward upstream SSE lines verbatim, and when
#       `data: [DONE]` is about to be emitted with a marker never
#       forwarded, emit an OpenAI-style error chunk `{"error":
#       {"message": ..., "type": "server_error", "param": null,
#       "code": "kv_handle_expired" | "kv_load_failed"}}` in front of it
#       so AI SDK clients surface the message verbatim. Self-disabling
#       once upstream forwards the marker itself; requests without
#       markers keep upstream behavior unchanged.
#    Related PR (if no, explain why):
#       No; guards the upstream empty-chunk filter drop until item 1
#       lands upstream end-to-end.
#    Future Plan:
#       Retire together with item 1 once upstream forwards the
#       per-request failure reason in the finish chunk itself.
#
#   3. `OpenAIServingChat.chat_completion_full_generator` and
#      `OpenAIServingCompletion.create_completion` (non-streaming)
#    Why:
#       After item 1 rewrites the output, the non-streaming generators
#       render a zero-token KV-load failure as an empty 200 response, so
#       non-streaming clients cannot tell the request failed.
#    How:
#       Wrap the generators: when a returned response choice carries one
#       of the markers above in `stop_reason`, return HTTP 503
#       `ServiceUnavailableError` (via `create_error_response`) with the
#       same English message and the request id; otherwise pass the
#       response through unchanged.
#    Related PR (if no, explain why):
#       No; complements items 1-2 for non-streaming clients.
#    Future Plan:
#       Retire together with items 1-2.
#
