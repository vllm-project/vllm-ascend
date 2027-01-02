# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 MXFP4 MoE placement, in-place rotation packing, and local/fused execution helpers."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import Any

import torch
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce

from vllm_ascend.compilation.updatable_graph import get_capture_resource

from . import ops
from .shape import DRAFT_EXPERTS, MX_GROUP_SIZE, PROPOSALS, QUANT_MODE_W4A8, TP_SIZE

_FP4_VALUES_PER_BYTE = 2
_MAX_DRAFT_PROPOSALS = max(PROPOSALS)


@cache
def _eager_fp4_runner():
    # Only the 3-layer W4A4 draft model uses the standalone FP4 MoE runner;
    # target layers execute through ResidentVerify or resident_prefill.
    return ops.TP8FP4MoERunner(draft=True)


def _fp4_runner():
    if not torch.npu.is_current_stream_capturing():
        return _eager_fp4_runner(), None

    return get_capture_resource(_fp4_runner, lambda: (ops.TP8FP4MoERunner(draft=True), object()))


def run_tp8_fp4_moe(hidden, weights, window, *, packed=None):
    runner, capture = _fp4_runner()
    return ops.run_standalone_fp4_moe(runner, hidden, weights, window, capture=capture, packed_activation=packed)


@torch.library.custom_op("vllm_ascend::dsv41_tp8_fp4_local_moe", mutates_args=())
def tp8_fp4_local_moe(
    hidden: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor, weights: list[torch.Tensor]
) -> torch.Tensor:
    runner, capture = _fp4_runner()
    return runner.run_local(hidden, ids, probabilities, ops.FP4MoEWeights(*weights), capture=capture)


@tp8_fp4_local_moe.register_fake
def _tp8_fp4_local_moe_fake(hidden, ids, probabilities, weights):
    return torch.empty_like(hidden)


@torch.library.custom_op("vllm_ascend::dsv41_tp8_w4a8_draft", mutates_args=())
def tp8_w4a8_draft(
    hidden: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor, weights: list[torch.Tensor]
) -> torch.Tensor:
    """Use only the draft layout. Pad short warmup groups with zero-weight routes."""
    if len(hidden) == 0:
        return torch.empty_like(hidden)
    if len(hidden) in PROPOSALS:
        return ops.run_local_w4a8(hidden, ids, probabilities, weights)
    parts = []
    for begin in range(0, len(hidden), _MAX_DRAFT_PROPOSALS):
        size = min(_MAX_DRAFT_PROPOSALS, len(hidden) - begin)
        args = [
            torch.nn.functional.pad(t[begin : begin + size], (0, 0, 0, _MAX_DRAFT_PROPOSALS - size))
            for t in (hidden, ids, probabilities)
        ]
        parts.append(ops.run_local_w4a8(*args, weights)[:size])
    return torch.cat(parts)


@tp8_w4a8_draft.register_fake
def _tp8_w4a8_draft_fake(hidden, ids, probabilities, weights):
    return torch.empty_like(hidden)


class TP8MoEShard:
    """Thin vLLM weight-loader adapter over ``dsv41_kernels.moe.TP8MoEShard``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.width: int = inner.width

    @classmethod
    def for_rank(cls, mode: str, rank: int, layer_idx: int, *, quant_mode: str = QUANT_MODE_W4A8) -> TP8MoEShard:
        return cls(ops.KernelShard.for_rank(mode, rank, layer_idx, quant_mode=quant_mode))

    def bind_routed(
        self, layer: Any, num_experts: int, *, hashed: bool = False, draft: bool = False, resident: bool = False
    ) -> None:
        layer.tp8_w4a8_draft = draft and self._inner.quant_mode == QUANT_MODE_W4A8
        layer.resident_w4a8 = resident and self._inner.quant_mode == QUANT_MODE_W4A8
        if resident or (draft and not hashed):
            layer.custom_weight_packer = pack_routed_weights
        layer.tp8_packed_inplace = False
        cfg = layer.moe_config
        if cfg.tp_size != TP_SIZE or cfg.ep_size != 1 or cfg.num_local_experts != num_experts:
            raise ValueError("Pure TP8 MoE requires every routed expert on each TP rank")
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            getattr(layer, name).weight_loader = partial(
                self._load_routed,
                map_expert=layer._map_global_expert_id_to_local_expert_id,
                down=name.startswith("w2_"),
                scale=name.endswith("_scale"),
            )

    def _load_routed(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
        *,
        map_expert: Callable[[int], int],
        down: bool,
        scale: bool,
    ):
        local_id = map_expert(expert_id)
        if local_id != expert_id or not 0 <= local_id < param.shape[0]:
            raise ValueError(f"Unexpected TP8 expert mapping {expert_id} -> {local_id}")
        if shard_id not in (("w2",) if down else ("w1", "w3")):
            raise ValueError(f"Invalid projection {shard_id} for {weight_name}")
        # Down-projection packs intermediate along K: 2 FP4 values/byte for weights, 32 channels/elem for scales.
        if down:
            channels_per_element = MX_GROUP_SIZE if scale else _FP4_VALUES_PER_BYTE
        else:
            channels_per_element = 1
        self._inner.copy_slice(
            param.data[local_id],
            loaded_weight,
            bank=None if down else int(shard_id == "w3"),
            channels_per_element=channels_per_element,
            scale=scale,
        )
        return True if return_success else None

    def bind_shared(self, gate_up: Any, down: Any) -> None:
        for proj in (gate_up, down):
            proj.tp8_shard = self
            proj.weight_scale.data = torch.empty_like(proj.weight_scale.data, dtype=torch.float8_e8m0fnu)
            proj.weight.weight_loader = partial(self._load_shared, scale=False)
            proj.weight_scale.weight_loader = partial(self._load_shared, scale=True)

    def _load_shared(self, param, loaded_weight, shard_id=None, *, scale: bool) -> None:
        if shard_id not in (0, 1, None):
            raise ValueError(f"Invalid shared expert projection {shard_id}")
        self._inner.copy_slice(
            param.data,
            loaded_weight,
            bank=shard_id,
            channels_per_element=MX_GROUP_SIZE if scale else 1,
            scale=scale,
        )


def pack_routed_weights(layer: Any) -> None:
    if layer.tp8_packed_inplace is True:
        return
    # Every TP8 rank uses the same padded physical intermediate width (320 channels).
    width = ops.KernelShard.for_rank("padded", 0, 0).width
    if layer.moe_config.intermediate_size_per_partition != width:
        raise ValueError(f"TP8 MXFP4 requires {width} physical intermediate channels")

    raw = (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
    if getattr(layer, "tp8_w4a8_draft", False):
        packed = (*ops.pack_local_w4a8(*raw[:2], down=False), *ops.pack_local_w4a8(*raw[2:], down=True))
    elif getattr(layer, "resident_verify", False):
        tp = get_tp_group()
        packed = ops.pack_resident(raw, tp.rank_in_group, tp.cpu_group)
    else:
        # Only the W4A4 draft uses the local fused-layer layout.
        packed = ops.pack_routed_fp4_inplace(*raw)
    for param, data in zip(raw, packed, strict=True):
        param.data = data
    layer.tp8_packed_inplace = True


def get_tp8_window(tensor: torch.Tensor) -> Any | None:
    window = get_tp_group().device_communicator.ubmem_ctx
    return window if window is not None and window.can_all_reduce(tensor) is True else None


def _routed_planes(moe: Any):
    routed = moe.experts.routed_experts
    return (
        routed.w13_weight.detach(),
        routed.w13_weight_scale.detach(),
        routed.w2_weight.detach(),
        routed.w2_weight_scale.detach(),
    )


def forward_tp8_packed_moe(
    moe: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor | None
) -> torch.Tensor | None:
    """Execute arbitrary-T MoE directly on in-place packed TP8 FP4 weights (prefill / eager)."""
    routed = moe.experts.routed_experts
    if not routed.tp8_packed_inplace:
        return None
    if hidden_states.shape[0] == 0:
        return hidden_states

    logits = moe.experts._compute_router_logits(hidden_states, hidden_states)
    weights, ids = routed._select_experts(hidden_states, logits, enable_force_load_balance=False, input_ids=input_ids)
    planes = _routed_planes(moe)
    if routed.tp8_w4a8_draft:
        output = tp8_w4a8_draft(hidden_states.contiguous(), ids, weights, list(planes))
    elif routed.resident_w4a8:
        output = ops.resident_prefill_w4a8(hidden_states, ids, weights, planes, moe.tp_rank)
    elif routed.resident_verify:
        output = ops.resident_prefill(hidden_states, ids, weights, planes, moe.tp_rank)
    else:
        output = tp8_fp4_local_moe(hidden_states.contiguous(), ids, weights, list(planes))
    return tensor_model_parallel_all_reduce(output + moe.shared_experts(hidden_states))


def bind_moe_weights(moe: Any, hidden: torch.Tensor, image_mask: torch.Tensor | None):
    routed = moe.experts.routed_experts
    shared = moe.shared_experts
    # Paired-rank resident planes are consumed by ResidentVerify, not standalone TP8 MoE.
    if getattr(routed, "resident_verify", False) or routed.tp8_packed_inplace is not True or shared is None:
        return None
    w4a8 = getattr(routed, "tp8_w4a8_draft", False)
    if w4a8 and (hidden.shape[0] not in PROPOSALS or moe.n_routed_experts != DRAFT_EXPERTS):
        return None

    up, down, gate = shared.gate_up_proj, shared.down_proj, moe.gate
    return ops.bind_fp4_moe_weights(
        _routed_planes(moe),
        (up.weight, up.weight_scale),
        (down.weight, down.weight_scale),
        gate.weight,
        gate.e_score_correction_bias,
        gate.bias_vl,
        moe.routed_scaling_factor,
        moe.n_routed_experts,
        hidden,
        image_mask,
        cache_owner=moe,
        w4a8=w4a8,
    )
