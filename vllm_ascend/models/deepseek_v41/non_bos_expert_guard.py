#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Opt-in non-BOS expert routing guard for DeepSeek-V4.1-Flash-1214."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from vllm.distributed import get_pp_group
from vllm.logger import logger

# TODO(DeepSeek-V4.1): Remove this checkpoint-specific guard once
# DeepSeek-V4.1-Flash-1214 is retired in favor of a checkpoint without
# BOS-spine routing bias spikes (tracks vllm-project/vllm-ascend#27046 and
# vllm-project/vllm#77408).
# Single authoritative 19-layer / 22-expert table for DeepSeek-V4.1-Flash-1214
# (deliberately excludes L36 E370). Each entry maps layer_idx ->
# ((expert_id, expected_bf16_gate_bias), ...) used both for masking and for
# checkpoint fingerprinting without relying on directory names.
DSV41_1214_NON_BOS_GUARD_SPEC: dict[int, tuple[tuple[int, float], ...]] = {
    15: ((355, 11.25),),
    16: ((3, 12.625),),
    18: ((147, 12.3125),),
    20: ((180, 14.1875),),
    21: ((320, 15.5),),
    22: ((121, 15.0625),),
    23: ((268, 15.625),),
    24: ((339, 14.9375),),
    25: ((244, 15.875),),
    26: ((170, 15.1875),),
    27: ((223, 16.0),),
    28: ((7, 15.75),),
    29: ((18, 15.6875), (243, 15.75)),
    30: ((50, 15.6875),),
    31: ((370, 15.5),),
    33: ((332, 15.875),),
    34: ((344, 15.9375),),
    35: ((282, 12.5625), (316, 12.5625), (364, 12.5625)),
    37: ((290, 37.75),),
}

DSV41_NON_BOS_GUARD_MASK_VALUE: float = -10000.0
_BIAS_FINGERPRINT_ATOL: float = 0.25
_TARGET_NUM_LAYERS: int = 40
_TARGET_NUM_ROUTED_EXPERTS: int = 384


def is_dsv41_non_bos_guard_architecture(config: Any) -> bool:
    return (
        config is not None
        and getattr(config, "num_hidden_layers", None) == _TARGET_NUM_LAYERS
        and getattr(config, "n_routed_experts", None) == _TARGET_NUM_ROUTED_EXPERTS
        and getattr(config, "scoring_func", None) == "sqrtsoftplus"
    )


def _get_layer_router(layer: Any) -> Any | None:
    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None) if mlp is not None else None
    return getattr(experts, "router", None) if experts is not None else None


def is_dsv41_non_bos_guard_layer(config: Any, layer: Any) -> bool:
    """Return whether ``layer`` is one of the 19 guarded target MoE layers."""
    if not is_dsv41_non_bos_guard_architecture(config):
        return False
    if getattr(layer, "layer_idx", None) not in DSV41_1214_NON_BOS_GUARD_SPEC:
        return False
    mlp = getattr(layer, "mlp", None)
    return (
        mlp is not None
        and not getattr(mlp, "is_draft_layer", False)
        and getattr(mlp, "n_routed_experts", None) == _TARGET_NUM_ROUTED_EXPERTS
    )


def _matches_1214_bias_fingerprint(guarded_layers: list[tuple[int, Any]]) -> bool:
    for layer_idx, router in guarded_layers:
        bias = router.e_score_correction_bias
        if bias is None or bias.numel() != _TARGET_NUM_ROUTED_EXPERTS:
            return False
        entries = DSV41_1214_NON_BOS_GUARD_SPEC[layer_idx]
        actual_vals = bias.detach().float()[[eid for eid, _ in entries]].cpu().tolist()
        if any(abs(actual - expected) > _BIAS_FINGERPRINT_ATOL for actual, (_, expected) in zip(actual_vals, entries)):
            return False
    return True


def _sync_pp_fingerprint_decision(local_match: bool) -> bool:
    """Agree unanimously across pipeline-parallel stages so PP never splits."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return local_match
    pp_group = get_pp_group()
    if pp_group.world_size <= 1:
        return local_match
    decision = torch.tensor(int(local_match), dtype=torch.int32)
    torch.distributed.all_reduce(decision, op=torch.distributed.ReduceOp.MIN, group=pp_group.cpu_group)
    return bool(decision.item())


def configure_dsv41_non_bos_expert_guard(
    config: Any,
    layers: Sequence[Any],
    *,
    enabled: bool,
) -> int:
    """Install or clear pre-cached non-BOS masked biases on local guarded layers.

    Always clears any previously installed guard tensors first so weight reload
    onto a different checkpoint cannot retain stale masks.
    """
    for layer in layers:
        router = _get_layer_router(layer)
        if router is not None and hasattr(router, "clear_non_bos_expert_guard"):
            router.clear_non_bos_expert_guard()
    if not enabled:
        return 0
    if not is_dsv41_non_bos_guard_architecture(config):
        logger.warning_once(
            "DeepSeek-V4.1 non-BOS expert guard requested, but model config is not "
            "40 layers x 384 routed experts with sqrtsoftplus scoring; leaving guard off."
        )
        return 0

    guarded_layers: list[tuple[int, Any]] = []
    for layer in layers:
        if not is_dsv41_non_bos_guard_layer(config, layer):
            continue
        router = _get_layer_router(layer)
        if router is None:
            continue
        if not hasattr(router, "configure_non_bos_expert_guard"):
            raise RuntimeError(
                f"Layer {layer.layer_idx} router {type(router).__name__} does not support "
                "DeepSeek-V4.1 non-BOS expert guard."
            )
        guarded_layers.append((layer.layer_idx, router))

    # PP stages owning only layers outside L15-L37 vote True (neutral).
    local_match = True if not guarded_layers else _matches_1214_bias_fingerprint(guarded_layers)
    if not _sync_pp_fingerprint_decision(local_match):
        logger.warning_once(
            "DeepSeek-V4.1 non-BOS expert guard requested, but gate.bias fingerprint "
            "did not match DeepSeek-V4.1-Flash-1214 across all stages; leaving guard off."
        )
        return 0
    if not guarded_layers:
        return 0

    bos_id = getattr(config, "bos_token_id", None)
    bos_token_id = 0 if bos_id is None else int(bos_id)
    total_experts = 0
    for layer_idx, router in guarded_layers:
        expert_ids = tuple(eid for eid, _ in DSV41_1214_NON_BOS_GUARD_SPEC[layer_idx])
        router.configure_non_bos_expert_guard(
            expert_ids,
            mask_value=DSV41_NON_BOS_GUARD_MASK_VALUE,
            bos_token_id=bos_token_id,
        )
        total_experts += len(expert_ids)

    logger.info_once(
        "Enabled DeepSeek-V4.1-Flash-1214 non-BOS expert guard "
        "(local_layers=%d, masked_experts=%d, bos_token_id=%d, mask_value=%.1f).",
        len(guarded_layers),
        total_experts,
        bos_token_id,
        DSV41_NON_BOS_GUARD_MASK_VALUE,
    )
    return len(guarded_layers)
