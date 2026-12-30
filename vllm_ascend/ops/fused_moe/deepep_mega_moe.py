# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepEP MegaMoE peer backend for Ascend 950 (28/32/36-core)."""

from functools import partial
from typing import Any

import torch
import torch_npu
from vllm.distributed.parallel_state import get_node_count, in_the_same_node_as
from vllm.logger import logger

from vllm_ascend.ops.fused_moe.mega_moe_base import _BaseMegaMoEExperts
from vllm_ascend.third_party.deepgemm import load_deepgemm_for_flashmla


def _ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) != 2:
        return torch_npu.npu_format_cast(tensor, 2).contiguous()
    return tensor


def _nd_pair(pair, shared: bool, a4: bool):
    weight, scale = pair
    data = _ensure_nd(weight.detach().unsqueeze(0) if shared else weight.detach().contiguous().view(torch.uint8))
    n, rows, k = data.shape
    groups = k * (1 if shared else 2) // 32
    shape = (n, rows, groups) if a4 else (n, rows, groups // 2, 2)
    scales = _ensure_nd(scale.detach().contiguous().view(torch.uint8).reshape(shape))
    return data, scales.view(torch.float8_e8m0fnu)


def _resolve_ranks_per_node(group) -> int:
    if get_node_count() == 1:
        return group.world_size
    ranks_per_node = sum(in_the_same_node_as(group.cpu_group))
    return ranks_per_node if ranks_per_node > 0 and group.world_size % ranks_per_node == 0 else 0


class DeepEpMegaMoEExperts(_BaseMegaMoEExperts):
    def __init__(self, layer):
        super().__init__(layer)
        from deep_ep_experimental import megamoe as mm  # type: ignore[import-not-found]

        a4 = self.use_activation_4bit
        self.mega_gate = load_deepgemm_for_flashmla().bf16_mega_gate
        self.kernel = mm.fp4_fp4_mega_moe if a4 else mm.fp8_fp4_mega_moe

        # Target layers load before DSpark. Same-shape layers share one buffer;
        # draft layers reuse the target workspace via SymmBuffer(..., base=...).
        shape = self.num_experts, self.max_tokens, self.topk, self.hidden, self.intermediate
        key = (*shape, self.num_shared_experts, a4)
        buffers = getattr(self._group, "_deepep_mega_moe_buffers", None)
        if buffers is None:
            buffers = {}
            self._group._deepep_mega_moe_buffers = buffers
        new_buffer = key not in buffers
        base = next(iter(buffers.values()))[0] if new_buffer and buffers else None
        if new_buffer:
            buffers[key] = self._create_buffer(mm, shape, base=base)
        self.buffer, self._gate_ids_i64 = buffers[key]
        self.max_tokens = self.buffer.num_max_tokens_per_rank
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf.view(torch.uint8).view(torch.int16)
        self.topk_ids, self.topk_weights = self.buffer.topk_idx, self.buffer.topk_weights

        uses_ll = bool(getattr(self.buffer, "uses_ll", False))
        self._w13, self._w2, shared, l1, l2 = self._pack_weights(mm, layer, uses_ll=uses_ll)
        self.shared_l1_weights, self.shared_l2_weights = l1, l2
        layer.w13_weight.data, layer.w13_weight_scale.data = self._w13[:2]
        layer.w2_weight.data, layer.w2_weight_scale.data = self._w2[:2]
        self._bind_shared_experts(shared, l1, l2)
        if new_buffer:
            logger.info(
                "DeepEP MegaMoE: experts=%d topk=%d shared=%d H=%d I=%d cap=%d mma=%s ll=%s base=%s",
                self.num_experts,
                self.topk,
                self.num_shared_experts,
                self.hidden,
                self.intermediate,
                self.max_tokens,
                self.buffer.mma_type,
                uses_ll,
                base is not None,
            )

    def _pack_weights(self, mm, layer, *, uses_ll: bool):
        a4 = self.use_activation_4bit
        uses_urma = False
        if not a4 and not uses_ll:
            from deep_ep_experimental.megamoe.backend import select_call_backend  # type: ignore[import-not-found]

            uses_urma = select_call_backend(self.buffer, self.max_tokens) == "urma"

        def pack(first, second, *, shared: bool = False):
            # Materialize only the active layout to avoid retaining duplicate weight copies in HBM.
            options: dict[str, Any] = {}
            if uses_ll:
                layout = "ll" if shared else ("a4w4_ll" if a4 else "a8w4_ll")
            elif a4:
                layout = "a4w4_nd"
            elif shared:
                layout, options = "auto", {"keep_planar": False}
            elif uses_urma:
                layout, options = "legacy", {"keep_planar": False, "legacy_batch_size": 1}
            else:
                layout, options = "tiled", {"keep_planar": False}
            return mm.transform_weights_for_mega_moe(
                _nd_pair(first, shared, a4), _nd_pair(second, shared, a4), shared=shared, layout=layout, **options
            )

        w13, w2 = pack((layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale))
        shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack, shared=True))
        return w13, w2, shared, l1, l2

    @torch.no_grad()
    def _create_buffer(self, mm, shape, *, base=None):
        buffer = mm.SymmBuffer(
            self._group.device_group,
            *shape,
            num_shared_experts=self.num_shared_experts,
            mma_type="fp4xfp4" if self.use_activation_4bit else "fp8xfp4",
            ranks_per_node=_resolve_ranks_per_node(self._group),
            # Let DeepEP select its MMA- and capacity-aware default policy.
            route_weight_before_quant=None,
            variable_token_counts=True,
            base=base,
        )
        return buffer, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

    def _stage_masked_row(self) -> None:
        self.buffer.x[:1].zero_()
        self.buffer.x_sf[:1].view(torch.uint8).fill_(127)
        if self.use_activation_4bit:
            self.buffer.x_fp4[:1].zero_()
            self.buffer.x_fp4_sf[:1].view(torch.uint8).fill_(127)
        self.buffer.topk_idx[:1].fill_(-1)
        self.buffer.topk_weights[:1].zero_()

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        out = torch.empty((count or 1, self.hidden), dtype=torch.bfloat16, device=x.device)
        if count:
            self._stage_activations(x, count, prequantized_mx, gate)
            self._stage_routing(layer, x, count, topk_weights, topk_ids, gate, image_token_mask)
        else:
            self._stage_masked_row()
        if self.expert_tokens is not None:
            self.expert_tokens.zero_()
        self.kernel(
            out,
            self._w13,
            self._w2,
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
        )
        return FusedExpertsResult(routed_out=out[:count], expert_tokens=self.expert_tokens)
