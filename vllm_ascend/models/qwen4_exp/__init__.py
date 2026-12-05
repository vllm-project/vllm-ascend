# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend Qwen4 exports."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PretrainedConfig

__all__ = [
    "AscendQwen4ExpForCausalLM",
    "AscendQwen4ExpForConditionalGeneration",
    "AscendQwen4ExpMTP",
    "AscendQwen4ExpModel",
    "AscendQwen4ExpMultiTokenPredictor",
]


def pcp_dcp_interleave_multiple(text_config: "PretrainedConfig") -> int | None:
    """QSA shards on the PCP axis in whole indexer compression groups."""
    layer_types = getattr(text_config, "layer_types", None) or ()
    if getattr(text_config, "indexer_n_heads", None) is not None and (
        "indexed_attention" in layer_types or "qwen_sparse_attention" in layer_types
    ):
        return text_config.indexer_compress_ratio
    return None


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".mtp" if name in ("AscendQwen4ExpMTP", "AscendQwen4ExpMultiTokenPredictor") else ".model"
    return getattr(import_module(module, __name__), name)
