# SPDX-License-Identifier: Apache-2.0
"""MoE quantization extension owned entirely by expert offload."""

from __future__ import annotations

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod


class ExpertOffloadMoEMethod(AscendFusedMoEMethod):
    """Reuse native weight creation and execution with bounded expert storage."""

    # Prevent the loader from moving the complete CPU layer to the NPU.
    requires_device_loading: bool = False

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
    ) -> torch.Tensor:
        binding = layer._expert_offload_binding
        original_comm = _EXTRA_CTX.moe_comm_method
        try:
            execution_layer, physical_topk_ids, execution_weights, execution_comm = binding.prepare(
                layer, topk_ids, topk_weights
            )
            _EXTRA_CTX.moe_comm_method = execution_comm
            result = super().apply(
                layer=execution_layer,
                x=x,
                topk_weights=execution_weights,
                topk_ids=physical_topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        finally:
            _EXTRA_CTX.moe_comm_method = original_comm
        binding.manager.full_pool.finish_layer(binding)
        return result
