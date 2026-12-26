# SPDX-License-Identifier: Apache-2.0
"""MoE quantization extension owned entirely by expert offload."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType

from .decode_groups import DecodeSplitPlan
from .expert_offload_utils import ExpertWeightView
from .prefill_borrow import BorrowedExpertView

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


class ExpertOffloadMoEMethod(AscendFusedMoEMethod):
    """Reuse native weight creation and execution with bounded expert storage."""

    # Prevent the loader from moving the complete CPU layer to the NPU.
    requires_device_loading: bool = False

    def __init__(self, native_method, moe_config, expert_offload_config: ExpertOffloadConfig) -> None:
        if not isinstance(native_method, AscendFusedMoEMethod):
            raise ValueError(
                "selected quantization method does not support expert offload; "
                "a supported Ascend quantized routed-expert scheme is required"
            )
        if native_method.quant_method.quant_type not in (QuantType.W4A8MXFP, QuantType.W8A8MXFP):
            raise ValueError(
                f"expert offload supports only W4A8-MXFP and W8A8-MXFP; got {native_method.quant_method.quant_type}"
            )
        super().__init__(native_method.quant_method, moe_config)
        self.expert_offload_config = expert_offload_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._expert_offload_binding.initialize_storage(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> FusedExpertsResult:
        original_comm = _EXTRA_CTX.moe_comm_method
        binding = layer._expert_offload_binding
        try:
            prepared = binding.prepare(
                layer, topk_ids, topk_weights, allow_split=shared_experts is None and shared_experts_input is None
            )
            if isinstance(prepared, DecodeSplitPlan):
                return self._apply_eager_split(binding, layer, x, topk_weights, topk_ids, prepared)
            execution_layer, physical_topk_ids, execution_weights, execution_comm = prepared
            _EXTRA_CTX.moe_comm_method = execution_comm
            apply = execution_layer.scheme.apply if isinstance(execution_layer, BorrowedExpertView) else super().apply
            return apply(
                layer=execution_layer,
                x=x,
                topk_weights=execution_weights,
                topk_ids=physical_topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        finally:
            _EXTRA_CTX.moe_comm_method = original_comm

    def _apply_resident_group(self, binding, layer, x, topk_weights, physical_ids, rows: slice) -> FusedExpertsResult:
        view = ExpertWeightView(layer, binding.resident)
        if layer.ascend_pertoken_scale is not None:
            view.ascend_pertoken_scale = layer.ascend_pertoken_scale[rows]
        if layer.ascend_mc2_mask is not None:
            view.ascend_mc2_mask = layer.ascend_mc2_mask[rows]
        return super().apply(view, x[rows], topk_weights[rows], physical_ids)

    def _apply_eager_split(
        self, binding, layer, x, topk_weights, topk_ids, plan: DecodeSplitPlan
    ) -> FusedExpertsResult:
        _EXTRA_CTX.moe_comm_method = binding.manager.get_comm(binding, layer.moe_config, binding.num_slots)
        results = []
        start = 0
        for end, transfer in zip(plan.ends, plan.transfers, strict=True):
            if start == 0 or transfer.loads:
                binding.load_resident(transfer.slots, transfer.loads)
            rows = slice(start, end)
            results.append(
                self._apply_resident_group(binding, layer, x, topk_weights, binding.mapping.remap(topk_ids[rows]), rows)
            )
            start = end
        return replace(
            results[-1],
            routed_out=torch.cat([result.routed_out for result in results], dim=0),
            before_dispatch_evt=results[0].before_dispatch_evt,
            shared_activation_overlap_start_evt=results[0].shared_activation_overlap_start_evt,
        )
