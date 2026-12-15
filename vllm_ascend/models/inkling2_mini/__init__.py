# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Runtime integration for the upstream Inkling 2 Mini adapter."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def is_inkling2_mini(vllm_config: VllmConfig) -> bool:
    return vllm_config.model_config.hf_config.model_type == "inkling2_loop"


def configure_inkling2_mini(vllm_config: VllmConfig) -> None:
    """Configure Mini without overriding the user's target graph mode.

    Target replay requires VLLM_USE_BREAKABLE_CUDAGRAPH=1 and
    --compilation-config '{"cudagraph_mode":"PIECEWISE"}' at startup.
    """
    if not is_inkling2_mini(vllm_config):
        return

    from vllm_ascend.device.device_config import is_950

    if not is_950():
        raise ValueError("Inkling 2 Mini requires Ascend A5.")

    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON:
        raise ValueError("Inkling 2 Mini requires Triton for KV cache writes.")

    if vllm_config.compilation_config.cudagraph_mm_encoder:
        raise ValueError("Inkling 2 Mini on Ascend does not support cudagraph_mm_encoder.")
    if vllm_config.lora_config is not None:
        raise ValueError("Inkling 2 Mini on Ascend does not support LoRA.")
    if vllm_config.aux_output_config.enable_return_routed_experts:
        raise ValueError("Inkling 2 Mini on Ascend does not support enable_return_routed_experts.")

    spec = vllm_config.speculative_config
    if spec is None:
        return
    if spec.method != "dspark":
        raise ValueError("Inkling 2 Mini on Ascend supports DSpark for speculative decoding.")
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        raise ValueError("Inkling 2 Mini DSpark on Ascend currently supports only tensor parallel size 1.")
    spec.enforce_eager = True


def get_model_kv_cache_allocator(vllm_config: VllmConfig):
    """Resolve the model's allocation and view layout override."""
    if is_inkling2_mini(vllm_config):
        from vllm.v1.worker.utils import allocate_kv_cache

        return allocate_kv_cache
    return None


def get_model_graph_replay_context(vllm_config: VllmConfig):
    """Return the per-replay context factory selected for this model."""
    if is_inkling2_mini(vllm_config):
        from .eager import host_metadata_scope

        return host_metadata_scope
    return nullcontext


def get_model_load_context(vllm_config: VllmConfig):
    """Select any model-specific setup needed around construction."""
    if is_inkling2_mini(vllm_config):
        from vllm_ascend.patch.worker.patch_inkling2_mini import model_load_scope

        return model_load_scope(with_dspark=vllm_config.speculative_config is not None)
    return nullcontext()
