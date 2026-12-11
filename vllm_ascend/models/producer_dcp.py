# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model cache adapters for P-side DCP with PD, layerwise pooling, and PCP."""

from collections.abc import Callable

from vllm.config import ModelConfig, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

_PRODUCER_DCP_LAYOUT_VALIDATORS = {
    "DeepseekV41ForCausalLM": "vllm_ascend.models.deepseek_v41.cache_config.validate_producer_dcp_cache_layout",
}

# P-to-D connectors, separate from the AscendStore pooling connector.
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


def _producer_layout_path(config: VllmConfig, model_config: ModelConfig | None = None) -> str | None:
    if model_config is None:
        model_config = getattr(config, "model_config", None)
    path = _PRODUCER_DCP_LAYOUT_VALIDATORS.get(getattr(model_config, "architecture", None) or "")
    if path is None or config.parallel_config.decode_context_parallel_size <= 1:
        return None
    transfer = getattr(config, "kv_transfer_config", None)
    if (
        transfer is None
        or not transfer.is_kv_producer
        or transfer.is_kv_consumer
        or config.parallel_config.prefill_context_parallel_size <= 1
        or not any(transfer.has_connector(name) for name in _PD_CONNECTORS)
    ):
        return None

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    return path if get_layerwise_ascend_store_config(transfer) is not None else None


def uses_producer_dcp(config: VllmConfig, model_config: ModelConfig | None = None) -> bool:
    """Use the producer read path only for registered, producer-only models."""
    return _producer_layout_path(config, model_config) is not None


def get_producer_dcp_layout_validator(config: VllmConfig) -> Callable[[VllmConfig], None] | None:
    path = _producer_layout_path(config)
    return resolve_obj_by_qualname(path) if path is not None else None
