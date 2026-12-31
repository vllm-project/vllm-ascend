# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared QuaRot weight-alignment helpers for draft models.

This module must stay importable independently of any DSpark/DFlash
model module; do not import model classes here.
"""

import json
import logging
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from vllm_ascend.utils import get_rotation_matrix, get_rotation_path, lmhead_tp_enable

logger = logging.getLogger(__name__)

TARGET_EMBED_WEIGHT_NAMES = (
    "language_model.model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)
TARGET_LM_HEAD_WEIGHT_NAMES = (
    "language_model.lm_head.weight",
    "lm_head.weight",
)


def _find_safetensors_weight(
    model_path: Path,
    weight_names: tuple[str, ...],
) -> tuple[Path, str]:
    """Locate one target tensor without loading unrelated checkpoint shards."""
    for index_path in sorted(model_path.glob("*.safetensors.index.json")):
        with index_path.open(encoding="utf-8") as index_file:
            weight_map = json.load(index_file).get("weight_map", {})
        for weight_name in weight_names:
            if shard_name := weight_map.get(weight_name):
                return model_path / shard_name, weight_name

    for shard_path in sorted(model_path.glob("*.safetensors")):
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            shard_keys = set(shard.keys())
        for weight_name in weight_names:
            if weight_name in shard_keys:
                return shard_path, weight_name

    raise KeyError(f"None of {weight_names!r} was found in the target checkpoint at {model_path}.")


def _rotate_weight(weight: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Apply the prepared FP32 rotation matrix to a projection block or vocabulary shard."""
    return torch.matmul(weight.to(rotation), rotation)


@torch.inference_mode()
def load_target_vocab_shard(
    layer: nn.Module,
    target_model_path: Path | str,
    weight_names: tuple[str, ...],
    rotation: torch.Tensor | None,
    *,
    standalone: bool = False,
) -> None:
    """Load this rank's vocabulary rows, undoing the target rotation if needed."""
    if standalone:
        if weight_names != TARGET_LM_HEAD_WEIGHT_NAMES or rotation is not None:
            raise ValueError("A standalone draft head must be used in the unrotated basis")
        shard_path, weight_name = Path(target_model_path), "lm_head.weight"
    else:
        shard_path, weight_name = _find_safetensors_weight(Path(target_model_path), weight_names)
    weight = layer.weight
    indices = getattr(layer, "shard_indices", None)
    rows = (
        slice(0, weight.shape[0])
        if indices is None
        else slice(indices.org_vocab_start_index, indices.org_vocab_end_index)
    )
    with safe_open(shard_path, framework="pt", device="cpu") as shard:
        source = shard.get_slice(weight_name)
        if standalone:
            expected_shape = [layer.org_vocab_size, weight.shape[1]]
            if source.get_shape() != expected_shape or source.get_dtype() != "BF16":
                raise ValueError(f"Expected BF16 {weight_name} with shape {expected_shape}")
        target_weight = source[rows]
        if standalone and not torch.isfinite(target_weight).all():
            raise ValueError("Non-finite draft LM head")

    if rotation is not None:
        target_weight = _rotate_weight(target_weight, rotation.to(device=weight.device, dtype=torch.float32).T)
    loaded_rows = target_weight.shape[0]
    weight[:loaded_rows].copy_(target_weight.to(weight))
    weight[loaded_rows:].zero_()
    logger.info("[spec_decode/quarot] Loaded %s from %s (%s).", weight_name, shard_path.name, tuple(weight.shape))


def create_and_load_vocab_layer(layer_cls, names, model_config, weight, rotation, *, prefix="", source_path=None):
    target = model_config.hf_text_config
    with torch.device(weight.device):
        layer = layer_cls(target.vocab_size, target.hidden_size, params_dtype=weight.dtype, prefix=prefix)
    if source_path is None:
        load_target_vocab_shard(layer, model_config.model, names, rotation)
    else:
        load_target_vocab_shard(layer, source_path, names, rotation, standalone=True)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def process_weight(linear_weight: torch.Tensor, rotation_weight: torch.Tensor) -> torch.Tensor:
    """Rotate one auxiliary hidden-state block at a time to bound FP32 temporary memory."""
    hidden_size = rotation_weight.shape[0]
    assert linear_weight.shape[1] % hidden_size == 0, f"Expected FC input width divisible by {hidden_size}"
    rotation = rotation_weight.to(device=linear_weight.device, dtype=torch.float32)
    result = torch.empty_like(linear_weight)
    for start in range(0, linear_weight.shape[1], hidden_size):
        block = slice(start, start + hidden_size)
        result[:, block].copy_(_rotate_weight(linear_weight[:, block], rotation))
    return result


@torch.no_grad()
def align_draft_weights(model, fc, vllm_config, *, draft_lm_head: str | None = None):
    """Align draft inputs with the rotated target without modifying shared weights."""
    rotation_path = get_rotation_path(vllm_config)
    model_config = vllm_config.model_config
    if rotation_path is None:
        # TODO: Move PP embedding loading out of the QuaRot alignment function.
        # Under PP, the draft can share the last stage's LM head but may lack the first stage's embedding.
        if get_pp_group().world_size > 1 and not getattr(model, "has_own_embed_tokens", False):
            model.model.embed_tokens = create_and_load_vocab_layer(
                VocabParallelEmbedding, TARGET_EMBED_WEIGHT_NAMES, model_config, fc.weight, rotation=None
            )
            model.has_own_embed_tokens = True
        return

    rotation = get_rotation_matrix(rotation_path).cpu()
    fc.weight.copy_(process_weight(fc.weight.cpu(), rotation))

    if not getattr(model, "has_own_embed_tokens", False):
        model.model.embed_tokens = create_and_load_vocab_layer(
            VocabParallelEmbedding, TARGET_EMBED_WEIGHT_NAMES, model_config, fc.weight, rotation
        )
        model.has_own_embed_tokens = True

    if not getattr(model, "has_own_lm_head", False):
        target = model_config.hf_text_config
        # ModelSlim can fold the final norm into the target head. Use
        # the original projection directly when the draft supplies one.
        model.lm_head = create_and_load_vocab_layer(
            ParallelLMHead,
            TARGET_EMBED_WEIGHT_NAMES
            if not draft_lm_head and getattr(target, "tie_word_embeddings", False)
            else TARGET_LM_HEAD_WEIGHT_NAMES,
            model_config,
            fc.weight,
            None if draft_lm_head else rotation,
            source_path=draft_lm_head,
            prefix="lm_head" if lmhead_tp_enable() else "",
        )
        model.has_own_lm_head = True
