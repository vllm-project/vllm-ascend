# SPDX-License-Identifier: Apache-2.0
"""Scenario gating and model dispatch for producer-only DCP deployments."""

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig


class ProducerDCPValidator(Protocol):
    def validate_topology(self, parallel: "ParallelConfig") -> None: ...

    def validate_kv_interleave(self, model_config: "ModelConfig", interleave: int) -> None: ...


def get_producer_dcp_validator(model_config: Any) -> ProducerDCPValidator | None:
    """Return the validator for models that only support DCP on pooled PCP producers."""
    architecture = getattr(model_config, "architecture", None)
    if architecture == "DeepseekV41ForCausalLM":
        from vllm_ascend.models.deepseek_v41 import cache_config

        return cache_config

    if architecture in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
        from vllm_ascend.models.glm5next import cache_config as glm5next_cache_config

        return glm5next_cache_config

    from vllm_ascend.models.qwen4_exp import qsa_dcp

    if qsa_dcp.supports_dcp(model_config):
        return qsa_dcp
    return None


def is_pooled_pcp_producer(config: "VllmConfig") -> bool:
    """Check the shared deployment requirements for producer DCP and Engram."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    transfer = getattr(config, "kv_transfer_config", None)
    return (
        transfer is not None
        and transfer.is_kv_producer
        and not transfer.is_kv_consumer
        and config.parallel_config.prefill_context_parallel_size > 1
        and transfer.has_connector("MooncakeConnectorV2")
        and get_layerwise_ascend_store_config(transfer) is not None
    )


def validate_producer_dcp_config(
    vllm_config: "VllmConfig",
    validator: ProducerDCPValidator,
) -> None:
    """Enforce the shared pooled-PCP-producer scenario before model-specific topology checks."""
    if not is_pooled_pcp_producer(vllm_config):
        arch = getattr(vllm_config.model_config, "architecture", None) or "this model"
        raise ValueError(
            f"DCP for {arch} is only supported on a pure KV producer with PCP > 1, "
            "MooncakeConnectorV2 P-to-D transfer, and layerwise KV pooling."
        )
    validator.validate_topology(vllm_config.parallel_config)
    validate_layout = getattr(validator, "validate_producer_dcp_cache_layout", None)
    if validate_layout is not None:
        validate_layout(vllm_config)
