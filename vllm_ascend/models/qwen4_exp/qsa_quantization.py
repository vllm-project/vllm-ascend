# SPDX-License-Identifier: Apache-2.0
"""Qwen QSA checkpoint names, cache formats and CANN schedule selection."""

import torch

from vllm_ascend.ops.gbsa import GBSAQuantMode

INDEXER_HEAD_DIM = 128
INDEXER_MXFP4_PACKET_BYTES = INDEXER_HEAD_DIM // 2 + INDEXER_HEAD_DIM // 32
_INDEXER_METADATA_FIELDS = {
    0: "qsa_lightning_v2_metadata",
    1: "qsa_quant_lightning_v2_metadata",
    5: "qsa_mxfp4_lightning_v2_metadata",
}
_TEXT_PREFIXES = ("model.language_model.", "language_model.model.", "model.", "language_model.", "")


def modelslim_layer_prefixes(prefix: str) -> tuple[str, ...]:
    """Resolve HF and vLLM aliases without mixing MTP and target layers."""
    scope, separator, suffix = prefix.partition("layers.")
    if separator and scope in _TEXT_PREFIXES:
        return (prefix, *(f"{base}layers.{suffix}" for base in _TEXT_PREFIXES if base != scope))
    if scope == "model.mtp.":
        return prefix, prefix.removeprefix("model.")
    return (prefix, f"model.{prefix}")


def modelslim_layer_recipe(recipe: dict, prefix: str, suffix: str):
    for candidate in modelslim_layer_prefixes(prefix):
        key = f"{candidate}.{suffix}"
        if key in recipe:
            return recipe[key]
    return None


def indexer_quant_mode(dtype: torch.dtype | None, packet_width: int) -> int:
    if dtype != torch.uint8:
        return 0
    if packet_width == INDEXER_MXFP4_PACKET_BYTES:
        return 5
    if packet_width == INDEXER_HEAD_DIM + 4:
        return 1
    raise ValueError(f"Unexpected QSA indexer cache packet width {packet_width}")


def indexer_metadata_field(quant_mode: int) -> str:
    return _INDEXER_METADATA_FIELDS[quant_mode]


def gbsa_metadata_mode(cache_dtype: str | None) -> tuple[str, GBSAQuantMode]:
    if cache_dtype == "mxfp4":
        return "qsa_mxfp4_gbsa_metadata", GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
    if cache_dtype == "mxfp8":
        return "qsa_mxfp8_gbsa_metadata", GBSAQuantMode.MXFP8
    return "qsa_gbsa_metadata", GBSAQuantMode.NO_QUANT
