"""Feature-validation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import vllm.envs as envs_vllm

from vllm_ascend.attention.context_parallel.generic_dcp import (
    get_producer_dcp_validator,
    validate_producer_dcp_config,
)
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import (
    enable_sfa_dcp,
    enable_sp,
    is_moe_model,
    model_supports_dcp,
    vllm_version_is,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig, KVPPConfig


def _validate_direct_reload_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    if (
        getattr(envs_vllm, "VLLM_RELOAD_MODE", None) == "direct"
        and ascend_config.enable_fused_mc2
        and vllm_config.model_config is not None
        and vllm_config.model_config.is_moe
    ):
        raise ValueError(
            "Direct weight reload does not support fused MC2 or MegaMoE. "
            "Set enable_fused_mc2=0 or use VLLM_RELOAD_MODE=layerwise."
        )


def _validate_kv_load_failure_policy(vllm_config: VllmConfig, ascend_config=None) -> None:
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return
    policy = getattr(kv_transfer_config, "kv_load_failure_policy", "fail")
    if policy == "recompute":
        if getattr(vllm_config.model_config, "is_hybrid", False):
            raise AssertionError("Hybrid models do not support recompute mode kv load failure policy now.")
    elif policy == "repair":
        # The repair policy needs the upstream scheduler to admit repair-only
        # steps and to consume their verdicts. The Ascend scheduler forks
        # replace Scheduler.schedule() with a pinned copy of an older body
        # and (for the recompute family) update_from_output() as well, so a
        # repair plan can never be dispatched or settled there: accepting the
        # policy would strand the request above its rollback floor with the
        # span's blocks held. Refuse at init instead; 'fail' and 'recompute'
        # keep working on those paths.
        mode = None
        if ascend_config is not None:
            from vllm_ascend.platform import _swa_bounded_replay_unsupported_mode

            mode = _swa_bounded_replay_unsupported_mode(ascend_config)
        if mode is not None:
            raise ValueError(
                f"kv_load_failure_policy='repair' is not supported with {mode}: "
                "that scheduling mode replaces Scheduler.schedule() with a "
                "fork that never admits repair-only steps or consumes their "
                "verdicts. Disable the scheduling mode or switch the policy "
                "to 'fail' or 'recompute'."
            )
        cache_config = getattr(vllm_config, "cache_config", None)
        layout = getattr(cache_config, "kv_cache_layout", None) if cache_config is not None else None
        if not isinstance(layout, str):
            layout = getattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", None)
        if isinstance(layout, str):
            normalized = layout.upper()
            if normalized in ("HND", "LBHNC"):
                raise ValueError(
                    "kv_load_failure_policy='repair' does not support the head-major "
                    "KV cache layout (HND/LBHNC) in this release: the head-major "
                    "attention read (#22649) and its FULL-graph compatibility guard "
                    "(#23065) are not integrated. Use the token-major LBNHC/NHD layout "
                    "or switch the policy to 'fail' or 'recompute'."
                )
            if normalized not in ("LBNHC", "NHD"):
                raise ValueError(
                    "kv_load_failure_policy='repair' supports only the token-major "
                    f"LBNHC/NHD KV cache layout in this release; requested layout "
                    f"'{layout}' has no qualified repair view convention. Switch the "
                    "policy to 'fail' or 'recompute' or use LBNHC/NHD."
                )
        compilation_config = getattr(vllm_config, "compilation_config", None)
        cg_mode = getattr(compilation_config, "cudagraph_mode", None)
        mode_name = getattr(cg_mode, "name", None)
        if not isinstance(mode_name, str) and isinstance(cg_mode, str):
            mode_name = cg_mode
        if isinstance(mode_name, str) and mode_name not in ("NONE", "FULL"):
            raise ValueError(
                f"kv_load_failure_policy='repair' is not qualified with cudagraph_mode="
                f"{mode_name}: only NONE (eager) and FULL are validated in this "
                "release (PIECEWISE, FULL_DECODE_ONLY and FULL_AND_PIECEWISE remain "
                "outside the release claim). Use a qualified graph mode or switch "
                "the policy to 'fail' or 'recompute'."
            )


def _validate_mooncake_connector_v1_role(vllm_config: VllmConfig) -> None:
    """MooncakeConnectorV1 does not support kv_role='kv_both'.

    Its worker branches on exact role strings, so kv_both silently starts only
    the receive thread and prefill-to-decode KV transfer never happens.
    Fail fast instead of degrading silently.
    """
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return

    # MultiConnector children carry their own kv_role; the top-level role is
    # not passed down, so inspect children as well (mirrors
    # AscendKVPPConfig.validate).
    if kv_transfer_config.kv_connector == "MultiConnector":
        extra_config = kv_transfer_config.kv_connector_extra_config or {}
        connectors = extra_config.get("connectors", [])
    else:
        connectors = [{"kv_connector": kv_transfer_config.kv_connector, "kv_role": kv_transfer_config.kv_role}]
    for connector in connectors:
        if connector.get("kv_connector") == "MooncakeConnectorV1" and connector.get("kv_role") == "kv_both":
            raise ValueError(
                "MooncakeConnectorV1 does not support kv_role='kv_both': "
                "only the receive thread would be started and "
                "prefill-to-decode KV transfer would silently never happen. "
                "Use kv_role='kv_producer' on prefill engines and "
                "kv_role='kv_consumer' on decode engines."
            )


def _validate_sequence_parallelism(vllm_config: VllmConfig) -> None:
    if enable_sp(vllm_config) and is_moe_model(vllm_config) and not vllm_config.parallel_config.enable_expert_parallel:
        raise AssertionError("Sequence parallelism requires enable_expert_parallel=True for MoE models.")


def _validate_hisparse_graph_mode(vllm_config: VllmConfig) -> None:
    """Check the decode graph mode after Ascend updates the compilation settings."""
    from vllm_ascend.hisparse.utils import URMA_PREFETCH_KEY, is_hisparse_enabled, is_urma_prefetch_enabled

    if not is_hisparse_enabled(vllm_config) or not is_urma_prefetch_enabled(vllm_config):
        return
    graph = vllm_config.compilation_config.cudagraph_mode
    if vllm_config.model_config.enforce_eager or graph is None or not graph.has_full_cudagraphs():
        raise ValueError(
            f"{URMA_PREFETCH_KEY}=true requires FULL graph capture for decode with enforce_eager=False. "
            "Use FULL_DECODE_ONLY or FULL_AND_PIECEWISE."
        )


def _validate_full_graph_ep_lora(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Check the AllGather layout required by full-graph EP LoRA."""
    parallel = vllm_config.parallel_config
    if (
        vllm_config.lora_config is None
        or not parallel.enable_expert_parallel
        or not vllm_config.model_config.is_moe
        or vllm_config.model_config.enforce_eager
        or not vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        return

    # The EP group spans TP, DP and PCP and is created later by the worker.
    ep_size = parallel.tensor_parallel_size * parallel.data_parallel_size * parallel.prefill_context_parallel_size
    if ep_size == 1:
        return
    if parallel.use_sequence_parallel_moe:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires MoE sequence parallelism off. "
            "Unset additional_config.enable_flashcomm1 and VLLM_ASCEND_ENABLE_FLASHCOMM1 to disable FlashComm1."
        )
    if parallel.prefill_context_parallel_size != 1:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires prefill context parallelism size 1. "
            "Set --prefill-context-parallel-size 1."
        )
    if parallel.expert_placement_strategy != "linear" or ascend_config.mix_placement:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires linear expert placement. "
            "Set --expert-placement-strategy linear and disable additional_config.mix_placement."
        )


def _validate_parallel_config(vllm_config: VllmConfig, kvpp_config: KVPPConfig) -> None:
    parallel_config = vllm_config.parallel_config

    if kvpp_config.size > 1:
        kvpp_config.validate(vllm_config)

    # A separate draft model shares the target model's CacheConfig and must use
    # its resolved cache layout. Model-free proposers may alias the target as
    # draft_model_config, so exclude that case.
    spec_cfg = vllm_config.speculative_config
    if (
        spec_cfg is not None
        and vllm_config.model_config is spec_cfg.draft_model_config
        and vllm_config.model_config is not spec_cfg.target_model_config
    ):
        return

    # ParallelConfig validates the PCP groups. Without PCP it accepts any
    # divisor of TP, but SFA needs the full TP group when DCP is enabled.
    if (
        parallel_config.prefill_context_parallel_size == 1
        and enable_sfa_dcp(vllm_config)
        and parallel_config.decode_context_parallel_size != parallel_config.tensor_parallel_size
    ):
        raise AssertionError(
            "DCP for SFA without PCP requires "
            f"dcp_size({parallel_config.decode_context_parallel_size}) "
            f"to equal tp_size({parallel_config.tensor_parallel_size})."
        )


def _validate_target_dcp_config(vllm_config: VllmConfig) -> None:
    """Validate DCP support for the target model."""
    if vllm_config.parallel_config.decode_context_parallel_size <= 1:
        return

    model_config = vllm_config.model_config
    if (validator := get_producer_dcp_validator(model_config)) is not None:
        validate_producer_dcp_config(vllm_config, validator)
    elif not model_supports_dcp(model_config):
        raise ValueError(
            "Decode Context Parallelism (DCP) is not supported for GQA/MQA models with this attention backend."
        )


def _validate_speculative_watermarking(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or vllm_config.watermark_config is None or spec.prefill_context_kv_only:
        return
    # Only probabilistic drafts pass watermark tensors to the NPU rejection sampler.
    if spec.draft_sample_method == "probabilistic":
        raise ValueError(
            "Watermarking with probabilistic speculative decoding is not supported on NPU. "
            "Remove --watermark-config or disable speculative decoding."
        )


def _validate_draft_early_exit_config(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or vllm_version_is("0.36.0"):
        return

    if spec.draft_early_exit:
        raise ValueError("draft_early_exit requires CUDA graph WHILE nodes and is not supported on Ascend.")


def _validate_adaptive_verification_config(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or not spec.enable_adaptive_verification:
        return

    parallel = vllm_config.parallel_config
    pcp_size = parallel.prefill_context_parallel_size
    dcp_size = parallel.decode_context_parallel_size
    # Adaptive verification can change query boundaries on device after
    # the host has computed the lengths used for context parallelism.
    if pcp_size > 1 or dcp_size > 1:
        raise ValueError(
            "Adaptive verification on Ascend does not support "
            f"context parallelism (PCP={pcp_size}, DCP={dcp_size}). "
            "Set --prefill-context-parallel-size 1 and --decode-context-parallel-size 1, "
            "or set enable_adaptive_verification=false in --speculative-config."
        )


def _validate_draft_decode_context_parallel_config(vllm_config: VllmConfig) -> None:
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return

    parallel_config = vllm_config.parallel_config
    decode_context_parallel_size = parallel_config.decode_context_parallel_size
    if decode_context_parallel_size <= 1:
        return

    if speculative_config.num_speculative_tokens_per_batch_size:
        raise ValueError(
            "Dynamic speculative decoding and decode context "
            "parallelism is not supported by vLLM Ascend. Please set "
            "--decode-context-parallel-size to 1 or remove "
            "num_speculative_tokens_per_batch_size from "
            "--speculative-config."
        )


def _validate_eplb_config(vllm_config: VllmConfig) -> None:
    """Validate the upstream EPLB switches that do not depend on ``additional_config``.

    The settings under ``additional_config.eplb_config`` are validated and derived
    in ``AscendConfig.derive_and_validate``. The upstream fixes that depend on the
    EPLB mode run in ``_fix_upstream_eplb_config``, once the ``AscendConfig`` exists.
    """
    if not vllm_config.parallel_config.enable_eplb:
        return
    offload = vllm_config.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        raise ValueError(
            "EPLB is incompatible with weight offload/prefetch on Ascend. "
            "Set cpu_offload_gb=0 and offload_group_size=0, or disable EPLB."
        )
    if vllm_config.parallel_config.enable_elastic_ep:
        raise ValueError("EPLB is not supported with elastic EP on Ascend.")


def _validate_hisparse_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    from vllm_ascend.hisparse.config import validate_hisparse_auto_host_mem_config, validate_urma_prefetch_config
    from vllm_ascend.hisparse.utils import is_hisparse_enabled

    if not is_hisparse_enabled(vllm_config):
        return
    validate_urma_prefetch_config(vllm_config)
    if ascend_config.sparse_kv_offload_config.enabled:
        raise ValueError("Sparse KV offload cannot be combined with HiSparse")
    validate_hisparse_auto_host_mem_config(vllm_config)
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    pool_size = getattr(text_config, "index_kpool", None)
    if not isinstance(pool_size, int) or pool_size <= 1:
        return
    expected_indexer_dtype = {
        (DeviceAdaptorFamily.FP8_OPTIMIZED, "fp8"): "fp8",
        (DeviceAdaptorFamily.STANDARD, "int8"): "int8",
    }
    family = get_current_hardware_profile().device_adaptor_family
    cache_dtype = vllm_config.cache_config.cache_dtype
    indexer_dtype = vllm_config.attention_config.indexer_kv_dtype
    expected_dtype = expected_indexer_dtype.get((family, cache_dtype))
    if (
        expected_dtype is None
        or indexer_dtype != expected_dtype
        or pool_size != 4
        or getattr(text_config, "qk_rope_head_dim", None) != 0
        or getattr(getattr(vllm_config, "scheduler_config", None), "disable_hybrid_kv_cache_manager", False)
    ):
        raise ValueError("Pooled HiSparse requires A3 INT8 or 950DT FP8 NoPE, KPool 4, and hybrid KV management.")
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is not None and transfer.has_connector("AscendStoreConnector"):
        raise ValueError("Pooled HiSparse does not support AscendStore.")


def _validate_finegrained_tp_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    # Checked here, not in AscendConfig: MultiConnector children re-validate the config
    # with per-child copies that cannot see sibling connectors.
    kv_transfer_config = vllm_config.kv_transfer_config
    offload_missing = kv_transfer_config is None or not kv_transfer_config.has_connector("PreemptOffloadConnector")
    # Only a real split (size > 1) needs the offload guarantee, mirroring the runner gate.
    ftpc = ascend_config.finegrained_tp_config
    if offload_missing and ftpc.requires_graph(vllm_config):
        raise AssertionError(
            "Fine-grained projection / MLP TP require PreemptOffloadConnector "
            "(via MultiConnector): a preempted request must not return to the prefill node, "
            "whose recomputed KV loses precision."
        )


def validate_features(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Validation hook: run feature checks, read-only by default.

    Caution:
        Do not add configuration mutations unless strictly necessary, with a fully
        documented justification explaining their necessity and effects.
        DeepSeek V4.1 producer-DCP validation records ``cache_config.kv_cache_layout``
        through upstream vLLM when the layout is unset.
    """
    _validate_target_dcp_config(vllm_config)
    _validate_speculative_watermarking(vllm_config)
    _validate_draft_early_exit_config(vllm_config)
    _validate_adaptive_verification_config(vllm_config)
    _validate_draft_decode_context_parallel_config(vllm_config)
    _validate_parallel_config(vllm_config, ascend_config.kvpp_config)
    _validate_eplb_config(vllm_config)
    _validate_direct_reload_config(vllm_config, ascend_config)
    _validate_kv_load_failure_policy(vllm_config, ascend_config)
    _validate_mooncake_connector_v1_role(vllm_config)
    _validate_hisparse_config(vllm_config, ascend_config)
    _validate_finegrained_tp_config(vllm_config, ascend_config)

    from vllm_ascend.quantization.methods.kv_cache.turboquant.config import validate_turboquant

    validate_turboquant(vllm_config)
    if vllm_config.cache_config.cache_dtype == "fp8" or vllm_config.attention_config.indexer_kv_dtype == "fp8":
        assert get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
