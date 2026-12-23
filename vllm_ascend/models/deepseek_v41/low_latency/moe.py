# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 MXFP4 MoE placement, in-place rotation packing, and local/fused execution helpers."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import Any

import torch


@cache
def _eager_fp4_runner(draft: bool):
    from dsv41_kernels.moe import TP8FP4MoERunner

    return TP8FP4MoERunner(draft=draft)


def _fp4_runner(draft: bool):
    if not torch.npu.is_current_stream_capturing():
        return _eager_fp4_runner(draft), None
    from dsv41_kernels.moe import TP8FP4MoERunner

    from vllm_ascend.compilation.updatable_graph import get_capture_resource

    return get_capture_resource((_fp4_runner, draft), lambda: (TP8FP4MoERunner(draft=draft), object()))


def run_tp8_fp4_moe(hidden, weights, window, *, draft: bool, packed=None, mhc_inputs=None):
    from dsv41_kernels.moe import run_standalone_fp4_moe

    runner, capture = _fp4_runner(draft)
    return run_standalone_fp4_moe(runner, hidden, weights, window, capture=capture, packed_activation=packed, mhc_inputs=mhc_inputs)


@torch.library.custom_op("vllm_ascend::dsv41_tp8_fp4_local_moe", mutates_args=())
def tp8_fp4_local_moe(hidden: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor, weights: list[torch.Tensor], draft: bool) -> torch.Tensor:
    from dsv41_kernels.moe import FP4MoEWeights

    runner, capture = _fp4_runner(draft)
    return runner.run_local(hidden, ids, probabilities, FP4MoEWeights(*weights), capture=capture)


@tp8_fp4_local_moe.register_fake
def _tp8_fp4_local_moe_fake(hidden, ids, probabilities, weights, draft):
    return torch.empty_like(hidden)


class TP8MoEShard:
    """Thin vLLM weight-loader adapter over ``dsv41_kernels.moe.TP8MoEShard``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.start: int = inner.start
        self.length: int = inner.length
        self.width: int = inner.width

    @classmethod
    def for_rank(cls, mode: str, rank: int, layer_idx: int) -> TP8MoEShard:
        from dsv41_kernels.moe import TP8MoEShard as KernelShard

        return cls(KernelShard.for_rank(mode, rank, layer_idx))

    def bind_routed(self, layer: Any, num_experts: int) -> None:
        cfg = layer.moe_config
        if cfg.tp_size != 8 or cfg.ep_size != 1 or cfg.num_local_experts != num_experts:
            raise ValueError("Pure TP8 MoE requires every routed expert on each TP rank")
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            getattr(layer, name).weight_loader = partial(
                self._load_routed, map_expert=layer._map_global_expert_id_to_local_expert_id, down=name.startswith("w2_"), scale=name.endswith("_scale")
            )

    def _load_routed(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False, *, map_expert: Callable[[int], int], down: bool, scale: bool):
        local_id = map_expert(expert_id)
        if local_id != expert_id or not 0 <= local_id < param.shape[0]:
            raise ValueError(f"Unexpected TP8 expert mapping {expert_id} -> {local_id}")
        if shard_id not in (("w2",) if down else ("w1", "w3")):
            raise ValueError(f"Invalid projection {shard_id} for {weight_name}")
        self._inner.copy_slice(param.data[local_id], loaded_weight, bank=None if down else int(shard_id == "w3"), channels_per_element=(32 if scale else 2) if down else 1, scale=scale)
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
        self._inner.copy_slice(param.data, loaded_weight, bank=shard_id, channels_per_element=32 if scale else 1, scale=scale)


def resolve_tp8_shard(config: Any, parallel: Any, ascend: Any, quant: Any, tp_size: int, rank: int, layer_idx: int, draft: bool) -> TP8MoEShard | None:
    if (
        getattr(ascend, "decode_backend", "auto") != "latency_specialized"
        or (tp_size, parallel.data_parallel_size, parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) != (8, 1, 1, 1)
        or any((parallel.enable_expert_parallel, parallel.enable_eplb, parallel.eplb_config.num_redundant_experts, parallel.use_sequence_parallel_moe))
        or any((ascend.enable_force_eplb, ascend.mix_placement, ascend.enable_shared_expert_dp, ascend.finegrained_tp_config.shared_expert_tensor_parallel_size > 1))
        or (config.hidden_size, config.moe_intermediate_size, config.n_shared_experts) != (5120, 2304, 1)
        or getattr(config, "scoring_func", None) != "sqrtsoftplus"
        or getattr(config, "norm_topk_prob", False) is not True
        or (config.n_routed_experts, config.num_experts_per_tok) != ((128, 3) if draft else (384, 6))
        or quant is None
        or quant.get_name() != "deepseek_v4_fp8"
        or getattr(quant, "expert_dtype", None) != "fp4"
        or tuple(quant.weight_block_size or (32, 32)) != (32, 32)
    ):
        return None
    return TP8MoEShard.for_rank("padded", rank, layer_idx)


def pack_routed_weights(layer: Any) -> None:
    if getattr(layer, "tp8_packed_inplace", False) is True:
        return
    if getattr(layer, "physical_intermediate_size", None) != 320:
        raise ValueError("TP8 MXFP4 requires 320 physical intermediate channels")
    from dsv41_kernels.moe import pack_routed_fp4_inplace

    w13, s13, w2, s2 = pack_routed_fp4_inplace(layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
    layer.w13_weight.data, layer.w13_weight_scale.data, layer.w2_weight.data, layer.w2_weight_scale.data = w13, s13, w2, s2
    layer.tp8_packed_inplace = True


def get_tp8_window(tensor: torch.Tensor) -> Any | None:
    from vllm.distributed import get_tp_group

    window = getattr(get_tp_group().device_communicator, "ubmem_ctx", None)
    return window if window is not None and window.can_all_reduce(tensor) is True else None


def uses_tp8_packed_weights(moe: Any) -> bool:
    return getattr(moe.experts.routed_experts, "tp8_packed_inplace", False) is True


def _routed_planes(moe: Any):
    r = moe.experts.routed_experts
    return r.w13_weight.detach(), r.w13_weight_scale.detach(), r.w2_weight.detach(), r.w2_weight_scale.detach()


def forward_tp8_packed_moe(moe: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Execute arbitrary-T MoE directly on in-place packed TP8 FP4 weights (prefill / eager)."""
    if getattr(moe, "tp8_decode_shard", None) is None or not uses_tp8_packed_weights(moe):
        return None
    if hidden_states.shape[0] == 0:
        return hidden_states
    from vllm.distributed import tensor_model_parallel_all_reduce

    logits = moe.experts._compute_router_logits(hidden_states, hidden_states)
    weights, ids = moe.experts.routed_experts._select_experts(hidden_states, logits, enable_force_load_balance=False, input_ids=input_ids)
    routed = tp8_fp4_local_moe(hidden_states.contiguous(), ids, weights, list(_routed_planes(moe)), moe.is_draft_layer)
    return tensor_model_parallel_all_reduce(routed + moe.shared_experts(hidden_states))


def bind_moe_weights(moe: Any, hidden: torch.Tensor, image_mask: torch.Tensor | None):
    routed = getattr(moe.experts, "routed_experts", None)
    shared = moe.shared_experts
    if getattr(routed, "tp8_packed_inplace", False) is not True or shared is None:
        return None
    from dsv41_kernels.moe import bind_fp4_moe_weights

    up, down, gate = shared.gate_up_proj, shared.down_proj, moe.gate
    return bind_fp4_moe_weights(
        _routed_planes(moe), (up.weight, up.weight_scale), (down.weight, down.weight_scale),
        gate.weight, gate.e_score_correction_bias, gate.bias_vl, moe.routed_scaling_factor,
        moe.n_routed_experts, hidden, image_mask, cache_owner=moe,
    )
