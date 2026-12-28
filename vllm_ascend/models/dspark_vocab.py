# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary ownership for DeepSeek V4 and V4.1 DSpark checkpoints."""

import json
from copy import copy
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.config import VllmConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_draft_load_config


def _inspect_vocab(files: list[str], index: Path | None, num_layers: int) -> tuple[bool, bool]:
    """Check selected shard keys, including for quantized models without strict weight tracking."""
    embed = "mtp.0.embed.weight"
    head = f"mtp.{num_layers - 1}.head.weight"
    keys = {embed, head}
    declared: set[str] = set()
    if index is not None and index.is_file():
        with index.open(encoding="utf-8") as stream:
            weights = json.load(stream).get("weight_map")
        if not isinstance(weights, dict):
            raise ValueError(f"Missing or invalid weight_map in {index}")
        declared = keys.intersection(weights)
        # Check likely matches first, but never open files outside the loader's selection.
        preferred = {index.parent / weights[key] for key in declared}
        files = sorted(files, key=lambda path: Path(path) not in preferred)

    found: set[str] = set()
    for path in files:
        if index is None:
            found.update(keys.intersection(torch.load(path, map_location="meta", weights_only=True)))
        else:
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                found.update(keys.intersection(checkpoint.keys()))
        if found == keys:
            break
    if missing := declared - found:
        raise ValueError(f"DSpark vocabulary missing from selected shards: {sorted(missing)}")
    return embed in found, head in found


def get_dspark_vocab_info(vllm_config: VllmConfig, num_layers: int) -> tuple[bool, bool]:
    """Resolve the draft checkpoint before allocating its vocabulary modules."""
    assert vllm_config.speculative_config is not None
    draft = vllm_config.speculative_config.draft_model_config
    load = get_draft_load_config(vllm_config)
    if load.load_format == "rfork":
        # Match RFork's default-loader fallback without mutating the shared config.
        load = copy(load)
        load.load_format = "auto"
        load.model_loader_extra_config = {}

    if load.load_format in {
        "auto",
        "hf",
        "safetensors",
        "fastsafetensors",
        "instanttensor",
        "mistral",
        "pt",
        "npcache",
    }:
        root, files, safe, index_name = DefaultModelLoader(load)._prepare_weights(
            draft.model, None, draft.revision, True, None
        )
        if not safe:
            return _inspect_vocab(files, None, num_layers)
        index = Path(root) / index_name
    else:
        # Custom loaders may only expose local metadata. Do not trigger a download.
        folder = Path(draft.model)
        files = [str(path) for path in folder.glob("*.safetensors")]
        index = folder / "model.safetensors.index.json"
    if index.name == "model.safetensors.index.json" and not index.is_file():
        index = index.with_name("quant_model_weights.safetensors.index.json")
    return _inspect_vocab(files, index, num_layers)
