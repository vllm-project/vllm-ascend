# SPDX-License-Identifier: Apache-2.0
"""Scenario gating and model dispatch for producer-only DCP deployments."""

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig

# Layerwise P-to-D transfer and layerwise KV pooling are separate capabilities.
_PD_CONNECTORS = (
    "MooncakeConnectorV1",
    "MooncakeD2RHConnectorV1",
    "MooncakeConnectorV2",
    "MooncakeSFACompatibleConnector",
    "MooncakePullConnector",
    "MooncakePushConnector",
    "MooncakeHybridConnector",
    "MooncakeLayerwiseConnector",
    "SfaRemoteD2HConnector",
)


class ProducerDCPValidator(Protocol):
    def validate_topology(self, parallel: "ParallelConfig") -> None: ...

    def resolve_kv_interleave(self, vllm_config: "VllmConfig", block_size: int) -> int: ...


def get_producer_dcp_validator(model_config: Any) -> ProducerDCPValidator | None:
    """Return the validator for models that only support DCP on pooled PCP producers."""
    from vllm_ascend.models.qwen4_exp import qsa_dcp

    if qsa_dcp.supports_dcp(model_config):
        return qsa_dcp
    return None


def is_pooled_pcp_producer(vllm_config: "VllmConfig") -> bool:
    """Whether this instance is a pure PD producer with PCP and layerwise KV pooling."""
    if vllm_config.parallel_config.prefill_context_parallel_size <= 1:
        return False
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is None or not transfer.is_kv_producer or transfer.is_kv_consumer:
        return False
    if not any(transfer.has_connector(name) for name in _PD_CONNECTORS):
        return False

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    return get_layerwise_ascend_store_config(transfer) is not None


def validate_producer_dcp_config(
    vllm_config: "VllmConfig",
    validator: ProducerDCPValidator,
) -> None:
    """Enforce the shared pooled-PCP-producer scenario before model-specific topology checks."""
    if not is_pooled_pcp_producer(vllm_config):
        arch = getattr(vllm_config.model_config, "architecture", None) or "this model"
        raise ValueError(
            f"DCP for {arch} is only supported on a pure KV producer with PCP > 1, "
            "P-to-D KV transfer, and layerwise KV pooling."
        )
    validator.validate_topology(vllm_config.parallel_config)
