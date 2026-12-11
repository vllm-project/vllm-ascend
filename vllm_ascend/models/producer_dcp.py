# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model cache adapters that support DCP on prefill-only producers."""

from collections.abc import Callable

from vllm.config import ModelConfig, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

_PRODUCER_DCP_LAYOUT_VALIDATORS = {
    "DeepseekV41ForCausalLM": "vllm_ascend.models.deepseek_v41.cache_config.validate_producer_dcp_cache_layout",
}


def _producer_layout_path(config: VllmConfig, model_config: ModelConfig | None = None) -> str | None:
    if model_config is None:
        model_config = getattr(config, "model_config", None)
    path = _PRODUCER_DCP_LAYOUT_VALIDATORS.get(getattr(model_config, "architecture", None) or "")
    if path is None or config.parallel_config.decode_context_parallel_size <= 1:
        return None
    transfer = getattr(config, "kv_transfer_config", None)
    return path if transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer else None


def uses_producer_dcp(config: VllmConfig, model_config: ModelConfig | None = None) -> bool:
    """Use the producer read path only for registered, producer-only models."""
    return _producer_layout_path(config, model_config) is not None


def get_producer_dcp_layout_validator(config: VllmConfig) -> Callable[[VllmConfig], None] | None:
    path = _producer_layout_path(config)
    return resolve_obj_by_qualname(path) if path is not None else None
