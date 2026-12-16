# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Shared speculator cleanup for last-PP-stage target input embeddings."""

from typing import TYPE_CHECKING

from torch import nn
from vllm.distributed.parallel_state import get_pp_group, in_single_pp_stage
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.models.utils import PPMissingLayer, _model_to_pp_missing_layer_names
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _pp_size(vllm_config: object) -> int:
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return getattr(parallel_config, "pipeline_parallel_size", 1)


def _shares_embedding(candidate: object, embedding: object) -> bool:
    if candidate is None:
        return False
    candidate = candidate.base_layer if isinstance(candidate, BaseLayerWithLoRA) else candidate
    embedding = embedding.base_layer if isinstance(embedding, BaseLayerWithLoRA) else embedding
    weight = getattr(embedding, "weight", None)
    return candidate is embedding or (weight is not None and getattr(candidate, "weight", None) is weight)


def _draft_shares_embedding(draft_model: object, embedding: object) -> bool:
    if isinstance(draft_model, nn.Module):
        base_emb = embedding.base_layer if isinstance(embedding, BaseLayerWithLoRA) else embedding
        weight = getattr(base_emb, "weight", None)
        if any(_shares_embedding(mod, embedding) for mod in draft_model.modules()):
            return True
        return weight is not None and any(param is weight for param in draft_model.parameters())
    draft_inner = getattr(draft_model, "model", draft_model)
    return _shares_embedding(getattr(draft_inner, "embed_tokens", None), embedding) or _shares_embedding(
        getattr(draft_inner, "embedding", None), embedding
    )


def _registered_param_names(root: object) -> set[str]:
    if not isinstance(root, nn.Module):
        return set()
    return {name for name, _ in root.named_parameters(remove_duplicate=False)}


class TargetEmbedCleanupMixin:
    """Release an unused target input embedding on the physical last PP stage.

    Under PP > 1, the target model may load ``embed_tokens`` on the last stage
    solely so a hidden-state drafter can alias it. If the draft ends up owning
    its own embedding (for example, after QuaRot rotation or loading an
    MTP-specific embedding) and the target itself does not need ``embed_tokens``
    (e.g., untied ``lm_head``), drop the unused target copy in
    ``free_unused_weights(target_model)``.

    Because ``ModelRunner.load_model()`` invokes ``free_unused_weights()``
    inside ``draft_context()`` / ``single_pp_stage()``, capture the physical
    target PP group during ``__init__()`` before entering single-stage PP.
    """

    model: nn.Module
    vllm_config: "VllmConfig"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._target_pp_group = (
            get_pp_group() if _pp_size(getattr(self, "vllm_config", None)) > 1 and not in_single_pp_stage() else None
        )

    def _release_unused_target_embed(self, target_model: nn.Module) -> None:
        if _pp_size(getattr(self, "vllm_config", None)) <= 1:
            return
        pp = getattr(self, "_target_pp_group", None)
        if pp is None:
            if in_single_pp_stage():
                return
            pp = get_pp_group()
        if pp.world_size <= 1 or not pp.is_last_rank or pp.is_first_rank:
            return

        language_model = (
            target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        )
        target_inner = getattr(language_model, "model", language_model)
        embed_attr: str | None = None
        embedding = None
        for attr in ("embed_tokens", "embedding"):
            candidate = getattr(target_inner, attr, None)
            if candidate is not None and not isinstance(candidate, PPMissingLayer):
                embed_attr = attr
                embedding = candidate
                break
        if embed_attr is None or embedding is None:
            return

        lm_head = get_target_lm_head(target_model, language_model)
        text_config = self.vllm_config.model_config.hf_text_config
        if getattr(text_config, "tie_word_embeddings", False) or _shares_embedding(lm_head, embedding):
            return

        draft_model = getattr(self, "model", None)
        if draft_model is None or _draft_shares_embedding(draft_model, embedding):
            return

        holders: list[object] = []
        for holder in (target_model, language_model, target_inner):
            if not any(existing is holder for existing in holders):
                holders.append(holder)
        params_before = [(holder, _registered_param_names(holder)) for holder in holders]

        setattr(target_inner, embed_attr, PPMissingLayer())
        for holder, before_names in params_before:
            _model_to_pp_missing_layer_names.pop(id(holder), None)
            removed_names = before_names - _registered_param_names(holder)
            if not removed_names or not hasattr(holder, "__dict__"):
                continue
            for attr in ("_required_params", "_ckpt_param_names"):
                existing = holder.__dict__.get(attr)
                if isinstance(existing, (set, frozenset)):
                    setattr(holder, attr, type(existing)(existing - removed_names))

    def free_unused_weights(self, target_model: nn.Module) -> None:
        super().free_unused_weights(target_model)  # type: ignore[misc]
        self._release_unused_target_embed(target_model)
