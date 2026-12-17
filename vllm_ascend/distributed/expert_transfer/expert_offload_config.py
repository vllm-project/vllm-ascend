# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig, ExpertOffloadConfig


def validate_offload_options(options: ExpertOffloadConfig) -> None:
    if options.host_allocator == "linux_hugetlb_2m":
        if not options.host_numa_nodes or any(node < 0 or node >= 64 for node in options.host_numa_nodes):
            raise ValueError("linux_hugetlb_2m requires host_numa_nodes with node IDs in [0, 63]")
    elif options.host_numa_nodes is not None:
        raise ValueError("host_numa_nodes requires host_allocator=linux_hugetlb_2m")
    if options.transfer_backend == "memfabric" and options.host_allocator != "memfabric":
        raise ValueError("memfabric transfers require host_allocator=memfabric")
    if options.host_allocator == "memfabric":
        size = options.memfabric_pool_size_gb
        if size is None or not (size * 512).is_integer():
            raise ValueError("memfabric_pool_size_gb must be specified and aligned to 2 MiB")
    elif options.memfabric_pool_size_gb is not None:
        raise ValueError("memfabric_pool_size_gb requires host_allocator=memfabric")
    if options.residency_policy == "dynamic":
        if (
            options.host_allocator != "torch"
            or options.num_layer_buffers != 2
            or not options.prefetch_enabled
            or options.verify_split
        ):
            raise ValueError("dynamic offload requires torch pinned memory and two prefetched layer buffers")
    elif options.protected_positions is not None or options.suffix_experts is not None:
        raise ValueError("DSpark expert-pool routing requires dynamic residency")
    if options.wrap_prefetch and (not options.prefetch_enabled or options.num_layer_buffers != 2):
        raise ValueError("wrap_prefetch requires two prefetched layer buffers")


def validate_expert_offload_layer(expert_offload_config: ExpertOffloadConfig, num_experts: int, top_k: int) -> None:
    if not expert_offload_config.enabled:
        return
    num_device_experts = expert_offload_config.num_device_experts
    if expert_offload_config.residency_policy == "static":
        if num_device_experts is None or not 0 < num_device_experts < num_experts:
            raise ValueError("static offload requires 0 < num_device_experts < local_num_experts")
        return
    if num_device_experts is None or not top_k <= num_device_experts < num_experts:
        raise ValueError(
            "expert offload requires top_k <= num_device_experts < num_experts; "
            f"got top_k={top_k}, slots={num_device_experts}, experts={num_experts}"
        )


def validate_expert_offload_config(
    expert_offload_config: ExpertOffloadConfig, vllm_config: VllmConfig, ascend_config: AscendConfig
) -> None:
    protected_positions = expert_offload_config.protected_positions
    suffix_experts = expert_offload_config.suffix_experts
    if (protected_positions is None) != (suffix_experts is None):
        raise ValueError(
            "expert_offload_config.protected_positions and expert_offload_config.suffix_experts must be set together"
        )
    pool_enabled = protected_positions is not None
    if pool_enabled and not expert_offload_config.enabled:
        raise ValueError("DSpark expert-pool routing requires enabled expert offload")
    if not expert_offload_config.enabled:
        return
    if expert_offload_config.residency_policy == "static":
        # Fixed placement keeps native EP/PCP dispatch and K31 checkpoint loading.
        # Validate the final normalized MC2 mode after AscendConfig derives it.
        offload = vllm_config.offload_config
        if offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size:
            raise ValueError("expert offload cannot be combined with generic CPU weight offload")
        if vllm_config.model_config.enable_sleep_mode or ascend_config.rl_config.enabled:
            raise ValueError("static expert addresses require fixed weights without sleep or reload")
        if ascend_config.mix_placement or ascend_config.enable_force_eplb:
            raise ValueError("static expert offload requires fixed EP placement")
        return
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        raise ValueError("expert offload currently requires Ascend 950 (A5) hardware")
    if not vllm_config.model_config.enforce_eager:
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        compilation_config = vllm_config.compilation_config
        if compilation_config.mode != CompilationMode.NONE or compilation_config.cudagraph_mode not in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ):
            raise ValueError(
                "expert offload graph requires compilation mode=NONE and cudagraph_mode=FULL_DECODE_ONLY "
                "(or NONE for eager); compiled/piecewise and mixed graphs are unsupported"
            )
    if vllm_config.model_config.enable_sleep_mode:
        raise ValueError(
            "expert offload has no sleep/wake protocol for resident slots and graph buffers; disable sleep mode"
        )
    parallel_config = vllm_config.parallel_config
    for name in (
        "tensor_parallel_size",
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel_config, name) != 1:
            raise ValueError(f"expert offload uses worker-local expert ownership and requires {name}=1")
    conflicts = {
        "enable_expert_parallel": "expert slots do not implement distributed expert ownership",
        "enable_eplb": "external expert remapping is not coordinated with the residency map",
        "enable_dbo": "overlapping forwards cannot share the serialized expert pool",
    }
    for name, reason in conflicts.items():
        if getattr(parallel_config, name, False):
            raise ValueError(f"expert offload does not support {name}: {reason}; disable {name}")
    for name, reason in {
        "lora_config": "LoRA composition with prepared expert weights is not implemented",
        "kv_transfer_config": "split-worker loading and offload lifecycle coordination is not implemented",
    }.items():
        if getattr(vllm_config, name, None) is not None:
            raise ValueError(f"expert offload does not support {name}: {reason}; remove {name}")
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None:
        # Speculative decoding is optional. This guard only limits the supported
        # composition; ordinary expert offload uses per-layer capability checks.
        draft_model_config = getattr(speculative_config, "draft_model_config", None)
        draft_hf_config = getattr(draft_model_config, "hf_config", None)
        speculative_method = getattr(speculative_config, "method", None)
        is_dspark = (
            speculative_method == "dspark"
            and getattr(draft_hf_config, "model_type", None) == "deepseek_v4"
            and getattr(draft_hf_config, "architectures", None) == ["DSparkDraftModel"]
        )
        # vLLM normalizes the documented deepseek_mtp alias to mtp and
        # selects GLM's own MTP head from the checkpoint configuration.
        is_glm_mtp = (
            speculative_method in ("mtp", "deepseek_mtp")
            and getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm5_next_text"
            and getattr(draft_hf_config, "model_type", None) == "glm5_next_mtp"
            and getattr(draft_hf_config, "architectures", None) == ["Glm5NextMTPModel"]
        )
        if (
            draft_model_config is None
            or draft_model_config.model != vllm_config.model_config.model
            or not speculative_config.enforce_eager
            or speculative_config.enable_adaptive_verification
            or not (is_dspark or is_glm_mtp)
        ):
            raise ValueError(
                "expert offload speculative_config supports only checkpoint-native DeepSeek V4 DSpark "
                "or GLM-5.3-Flash MTP, with eager drafting and fixed verification"
            )
    weight_offload_config = vllm_config.offload_config
    if weight_offload_config.uva.cpu_offload_gb or weight_offload_config.prefetch.offload_group_size:
        raise ValueError("expert offload cannot be combined with generic CPU weight offload")
    if str(vllm_config.load_config.load_format) not in ("auto", "safetensors", "pt"):
        raise ValueError(
            "expert offload requires per-expert checkpoint loading and completeness tracking; "
            "use auto, safetensors, or pt checkpoint loading"
        )
    for name in ("mix_placement", "enable_force_eplb", "enable_fused_mc2", "multistream_overlap_shared_expert"):
        if getattr(ascend_config, name):
            raise ValueError(f"expert offload has no slot/pool integration for {name}; disable {name}")
    if ascend_config.rl_config.enabled:
        raise ValueError("expert offload cannot rebuild prepared host bytes and graphs during RL weight reloading")

    if not pool_enabled:
        return

    from vllm_ascend.ops.triton.deepseek_expert_pool import TOP_K

    draft_tokens = (
        speculative_config.num_speculative_tokens
        if speculative_config is not None and speculative_config.method == "dspark"
        else None
    )
    if draft_tokens is None or draft_tokens <= 0:
        raise ValueError("DSpark expert-pool routing requires DSpark with a positive number of speculative tokens")
    verify_width = draft_tokens + 1
    if protected_positions is None or not 1 <= protected_positions <= verify_width:
        raise ValueError(f"expert_offload_config.protected_positions must be in [1, {verify_width}]")
    if suffix_experts is None or not 0 <= suffix_experts <= TOP_K:
        raise ValueError(f"expert_offload_config.suffix_experts must be in [0, {TOP_K}]")


def validate_static_execution(vllm_config, *, fused_mc2: int, megamoe_supported: bool) -> None:
    if vllm_config.parallel_config.enable_eplb:
        raise ValueError("static expert offload requires fixed expert placement, disable EPLB")
    if getattr(vllm_config.parallel_config, "enable_dbo", False):
        raise ValueError("overlapping forwards cannot share static expert buffers")
    # The factory normalizes CANN MegaMoE (2) and dispatch_ffn_combine (1)
    # to the same integer. Check the original request before accepting K31.
    if fused_mc2 and not (
        vllm_config.load_config.load_format == "k31_full_stream"
        and (vllm_config.additional_config or {}).get("enable_fused_mc2") == 2
        and fused_mc2 == 1
        and megamoe_supported
    ):
        raise ValueError("static expert offload requires unfused MC2 or K31 CANN MegaMoE (enable_fused_mc2=2)")
    if vllm_config.lora_config is not None:
        raise ValueError("MoE LoRA is incompatible with static expert offload")
    if not getattr(getattr(vllm_config, "model_config", None), "enforce_eager", True):
        raise ValueError("static expert offload requires --enforce-eager")
    mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    if mode is not None and mode.name != "NONE":
        raise ValueError("static expert offload requires eager execution (--enforce-eager)")
