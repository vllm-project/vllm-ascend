# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model cache adapters that support DCP on prefill-only producers."""

from collections.abc import Callable

from vllm.config import ModelConfig, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

_PRODUCER_DCP_LAYOUT_VALIDATORS = {
    "DeepseekV41ForCausalLM": "vllm_ascend.models.deepseek_v41.cache_config.validate_producer_dcp_cache_layout",
}


def get_producer_dcp_layout_validator(model_config: ModelConfig) -> Callable[[VllmConfig], None] | None:
    architecture = getattr(model_config, "architecture", None) or ""
    path = _PRODUCER_DCP_LAYOUT_VALIDATORS.get(architecture)
    return resolve_obj_by_qualname(path) if path is not None else None
