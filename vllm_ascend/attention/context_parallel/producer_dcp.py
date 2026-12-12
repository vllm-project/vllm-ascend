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
    from vllm_ascend.models.qwen4_exp import qsa_dcp

    if qsa_dcp.supports_dcp(model_config):
        return qsa_dcp
    return None


def validate_producer_dcp_config(
    vllm_config: "VllmConfig",
    validator: ProducerDCPValidator,
) -> None:
    """Enforce the shared pooled-PCP-producer scenario before model-specific topology checks."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        vllm_config.parallel_config.prefill_context_parallel_size <= 1
        or transfer is None
        or not transfer.is_kv_producer
        or transfer.is_kv_consumer
        or not transfer.has_connector("MooncakeConnectorV2")
        or get_layerwise_ascend_store_config(transfer) is None
    ):
        arch = getattr(vllm_config.model_config, "architecture", None) or "this model"
        raise ValueError(
            f"DCP for {arch} is only supported on a pure KV producer with PCP > 1, "
            "MooncakeConnectorV2 P-to-D transfer, and layerwise KV pooling."
        )
    validator.validate_topology(vllm_config.parallel_config)
