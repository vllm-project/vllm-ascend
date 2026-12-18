# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_ascend.models.minimax_m3.minimax_m3 import (
        MiniMaxM3Attention,
        MiniMaxM3MoE,
        MiniMaxM3SparseAttention,
        MiniMaxM3SparseForCausalLM,
        _get_rope_parameters,
        _sparse_attention_layer_ids,
    )
    from vllm_ascend.models.minimax_m3.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

__all__ = [
    "MiniMaxM3Attention",
    "MiniMaxM3MoE",
    "MiniMaxM3SparseAttention",
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
    "_get_rope_parameters",
    "_sparse_attention_layer_ids",
]


def __getattr__(name: str):
    # The transfer scheduler imports fp8_wire_cache without loading the model or NPU kernels.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".minimax_m3_vl" if name == "MiniMaxM3SparseForConditionalGeneration" else ".minimax_m3"
    return getattr(import_module(module, __name__), name)
