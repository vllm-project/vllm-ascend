# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_ascend.ascend_config import is_draft_config_context, validate_additional_config_bool
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig


DSV41_ENCODER_ONLY_BOUNDARY_LAYER = 20


def uses_dsv41_encoder_only_handoff(vllm_config: VllmConfig) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    enabled = additional_config.get("dsv41_encoder_only_prefill", False)
    if isinstance(enabled, bool):
        return enabled
    return validate_additional_config_bool(enabled, "additional_config.dsv41_encoder_only_prefill")


def is_dsv41_encoder_only_prefill(vllm_config: VllmConfig) -> bool:
    if not uses_dsv41_encoder_only_handoff(vllm_config):
        return False
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_producer"


def validate_dsv41_encoder_only_topology(config: Any) -> None:
    """Validate the model configuration for the fixed encoder-only boundary."""
    kv_sources = getattr(config, "kv_source_layer_ids", ()) or ()
    index_sources = getattr(config, "index_source_layer_ids", ()) or ()
    if (
        getattr(config, "num_hidden_layers", None) != 40
        or max(kv_sources, default=-1) != DSV41_ENCODER_ONLY_BOUNDARY_LAYER
        or not set(kv_sources).issubset(index_sources)
        or DSV41_ENCODER_ONLY_BOUNDARY_LAYER in (getattr(config, "engram_layer_ids", ()) or ())
    ):
        raise ValueError(
            "Encoder-only prefill requires the V4.1 Flash Main-KV/Indexer-K boundary "
            f"at L{DSV41_ENCODER_ONLY_BOUNDARY_LAYER}."
        )


def _configure_dsv41_encoder_only_handoff(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    if not uses_dsv41_encoder_only_handoff(vllm_config) or is_draft_config_context():
        return

    transfer = vllm_config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("V4.1 encoder-only handoff requires MooncakeConnectorV2 with a dedicated P or D role.")
    extra_config = transfer.kv_connector_extra_config or {}
    if extra_config.get("transfer_backend") == "memfabric":
        raise ValueError("V4.1 encoder-only handoff requires the Direct transport backend.")
    scheduler = vllm_config.scheduler_config
    if not vllm_config.cache_config.swa_bounded_replay or scheduler.disable_hybrid_kv_cache_manager:
        raise ValueError("V4.1 encoder-only handoff requires SWA bounded replay and the hybrid KV cache manager.")

    model = vllm_config.model_config
    if model.architecture != "DeepseekV41ForCausalLM" or vllm_config.is_mm_encoder_only:
        raise ValueError("Encoder-only prefill requires the DeepSeek V4.1 Flash text generation model.")
    text_config = model.hf_text_config
    validate_dsv41_encoder_only_topology(text_config)
    if getattr(text_config, "sliding_window", None) != 128:
        raise ValueError("V4.1 encoder-only handoff requires a 128-token SWA window.")
    if get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE):
        raise ValueError("V4.1 encoder-only handoff requires the unpacked Main-KV and Indexer-K cache layout.")

    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1 or parallel.use_ubatching:
        raise ValueError("V4.1 encoder-only handoff requires PP=PCP=1 and microbatching disabled.")
    if transfer.kv_role == "kv_consumer":
        spec = vllm_config.speculative_config
        if spec is not None:
            draft_config = getattr(spec.draft_model_config, "hf_config", None)
            draft_window = getattr(draft_config, "sliding_window", None)
            if not spec.use_dspark() or draft_window is None or draft_window > text_config.sliding_window:
                raise ValueError("V4.1 encoder-only handoff supports DSpark on D within the 128-token SWA window.")
        return

    if (
        parallel.decode_context_parallel_size != 1
        or ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 1
        or not model.enforce_eager
    ):
        raise ValueError("V4.1 encoder-only P requires DCP=1, eager execution, and no fine-grained LM-head TP.")
    spec = vllm_config.speculative_config
    if spec is not None and (not spec.use_dspark() or not spec.prefill_context_kv_only):
        raise ValueError("V4.1 encoder-only P requires prefill_context_kv_only for its DSpark configuration.")
    scheduler_cls = "vllm_ascend.core.dsv41_cache_only_scheduler.DeepseekV41CacheOnlyScheduler"
    if scheduler.scheduler_cls not in (None, scheduler_cls):
        raise ValueError("V4.1 encoder-only P requires the Ascend cache-only Scheduler.")
    scheduler.scheduler_cls = scheduler_cls
