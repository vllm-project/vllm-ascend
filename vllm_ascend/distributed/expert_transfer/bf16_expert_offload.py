# SPDX-License-Identifier: Apache-2.0
"""BF16 support for the single-worker routed-expert offload lifecycle."""

from __future__ import annotations

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

from .expert_offload_manager import LayerOffloadBinding, NativeExpertAdapter


def validate_bf16_weights(layer) -> None:
    """Check native loader parameters before format conversion, independent of checkpoint axes."""
    cfg = layer.moe_config
    e, k = layer.local_num_experts, layer.top_k
    h, i = cfg.hidden_dim, cfg.intermediate_size_per_partition
    if any(type(v) is not int or v <= 0 for v in (e, k, h, i)) or k > e:
        raise ValueError(f"invalid expert dimensions for {layer.layer_name}")
    if e != cfg.num_experts or e != cfg.num_local_experts or k != cfg.experts_per_token:
        raise ValueError(f"BF16 expert counts disagree with MoE configuration for {layer.layer_name}")
    activation = getattr(layer.activation, "value", layer.activation)
    if (
        activation != "silu"
        or not cfg.is_act_and_mul
        or cfg.has_bias
        or cfg.is_sequence_parallel
        or getattr(layer, "swigluoai_uninterleave", False)
        or getattr(cfg, "has_hash_routing", False)
    ):
        raise ValueError("BF16 expert offload requires non-parallel, bias-free SwiGLU experts")
    for name, expected in (("w13_weight", (e, 2 * i, h)), ("w2_weight", (e, h, i))):
        param = getattr(layer, name, None)
        if (
            not isinstance(param, torch.nn.Parameter)
            or param.device.type != "cpu"
            or param.dtype != torch.bfloat16
            or tuple(param.shape) != expected
            or not param.is_contiguous()
        ):
            raise ValueError(f"{layer.layer_name}.{name} must be a contiguous CPU BF16 parameter of shape {expected}")


class BF16ExpertAdapter(NativeExpertAdapter):
    tensor_names = ("w13_weight", "w2_weight")
    output_names = tensor_names

    def host_chunk_size(self, num_experts: int, expert_bytes: int) -> int:
        # Account for power-of-two pinned allocation bins, including the
        # residual chunk. Prefer fewer chunks on ties to preserve coalescing.
        def reserved(size: int) -> int:
            return 1 << (size - 1).bit_length() if size else 0

        def cost(rows: int) -> int:
            count, tail = divmod(num_experts, rows)
            return count * reserved(rows * expert_bytes) + reserved(tail * expert_bytes)

        return min(range(num_experts, 0, -1), key=cost)


class BF16OffloadMethod(AscendUnquantizedFusedMoEMethod):
    requires_device_loading: bool = False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        validate_bf16_weights(layer)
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
        original_comm = _EXTRA_CTX.moe_comm_method
        try:
            view, ids, weights, comm = layer._expert_offload_binding.prepare(layer, topk_ids, topk_weights)
            _EXTRA_CTX.moe_comm_method = comm
            return super().apply(
                layer=view,
                x=x,
                topk_weights=weights,
                topk_ids=ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        finally:
            _EXTRA_CTX.moe_comm_method = original_comm


def bind_bf16_experts(layer, config) -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.BF16_EXPERT_OFFLOAD):
        raise ValueError("this device does not support BF16 expert offload")
    validate_bf16_weights(layer)
    # Keep a separate native method for formatting temporary weights. Calling
    # the offload wrapper here would recursively initialize the same binding.
    native = AscendUnquantizedFusedMoEMethod(layer.moe_config)
    binding = LayerOffloadBinding(layer, native, config, adapter_cls=BF16ExpertAdapter)
    # Avoid retaining a rounded-up raw pinned block for every layer.
    sizes = [getattr(layer, name).nbytes for name in binding.adapter.tensor_names]
    if binding.device.type == "npu" and all(n & (n - 1) == 0 for n in sizes):
        for name in binding.adapter.tensor_names:
            param = getattr(layer, name)
            param.data = torch.empty_like(param, device="cpu", pin_memory=True)
    layer._replace_quant_method(BF16OffloadMethod(layer.moe_config))
    layer._expert_offload_binding = binding
