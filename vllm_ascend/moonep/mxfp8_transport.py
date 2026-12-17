# SPDX-License-Identifier: Apache-2.0
"""Byte-exact FP8 activations and group32 scales in a symmetric receive window.

The 16-bit carrier is a view of bytes, never a float conversion. Only the
dispatch context uses carrier width; planning, model H and BF16 combine keep
the original geometry. Importing this module does not allocate device memory.
"""

from __future__ import annotations

import torch

MX_GROUP_SIZE = 32
MAX_HIDDEN_SIZE = 16384


def wire_geometry(hidden: int) -> tuple[int, int, int]:
    if hidden <= 0 or hidden > MAX_HIDDEN_SIZE or hidden % 1024:
        raise ValueError("MXFP8 wire requires H in 1024..16384, divisible by1024")
    scale_bytes = hidden // MX_GROUP_SIZE
    wire_bytes = hidden + scale_bytes
    return scale_bytes, wire_bytes, wire_bytes // 2


def carrier_view(storage, rows: int, hidden: int):
    """View the byte capacity required for activation and scale rows as a BF16 carrier."""
    _, wire_bytes, carrier_width = wire_geometry(hidden)
    if storage.dtype != torch.bfloat16 or not storage.is_contiguous():
        raise ValueError("Carrier storage must be contiguous BF16")
    if storage.numel() * storage.element_size() < rows * wire_bytes:
        raise ValueError("Insufficient carrier storage")
    return storage.view(-1)[: rows * carrier_width].view(rows, carrier_width)


class Mxfp8Transport:
    """One in-flight dispatch per Buffer. Zero-copy views also expire at combine publish."""

    def __init__(self, buffer, wire_storage=None):
        from .launchers import fused_mxfp8_dispatch_available

        if not fused_mxfp8_dispatch_available():
            raise RuntimeError("MoonEP MXFP8 requires a matching native extension with fused Dispatch support")

        ctx = buffer._require_ctx()
        buffer._ensure_shmem_views()
        self.buffer = buffer
        self.hidden = int(ctx["H"])
        self.capacity = int(ctx["S"])
        self.rows = int(ctx["NvS"])
        _, _, carrier_width = wire_geometry(self.hidden)
        device = ctx["hidden_buf"].device
        self.send_workspace = None
        if ctx["use_udma"]:
            self.send_workspace = (
                carrier_view(wire_storage, self.capacity, self.hidden)
                if wire_storage is not None
                else torch.empty(self.capacity, carrier_width, dtype=torch.bfloat16, device=device)
            )
        received = carrier_view(ctx["hidden_buf_local"], self.rows, self.hidden)
        self.wire_ctx = dict(ctx, H=carrier_width, hidden_buf=received, hidden_buf_local=received)
        received_bytes = received.view(torch.uint8).view(-1)
        activation_bytes = self.rows * self.hidden
        self.activation = received_bytes[:activation_bytes].view(torch.float8_e4m3fn).view(self.rows, self.hidden)
        self.scale_bytes = received_bytes[activation_bytes:].view(self.rows, self.hidden // 64, 2)
        self.scales = None
        self.separate_outputs = None
        self.weights = None

    def dispatch(self, hidden, route_weights_sk, topk_experts_sk, *, num_tokens=None, quantize=None, zero_copy=False):
        import torch_npu

        from .launchers import launch_fused_mxfp8_dispatch
        from .planning import run_dispatch_planning

        ctx = self.buffer._require_ctx()

        valid_tokens = hidden.shape[0] if num_tokens is None else int(num_tokens)
        if (
            hidden.dtype != torch.bfloat16
            or hidden.ndim != 2
            or hidden.shape[1] != self.hidden
            or not hidden.is_contiguous()
        ):
            raise ValueError("MXFP8 source must be contiguous BF16 [T,H]")
        if not 1 <= valid_tokens <= min(self.capacity, hidden.shape[0]):
            raise ValueError("Invalid real token bound")
        if (
            topk_experts_sk.dtype != torch.int32
            or not topk_experts_sk.is_contiguous()
            or topk_experts_sk.device != hidden.device
            or tuple(topk_experts_sk.shape) != (self.capacity, int(ctx["K"]))
        ):
            raise ValueError("Invalid topk shape/dtype")

        ctx["num_valid_tokens"] = valid_tokens
        self.wire_ctx["num_valid_tokens"] = valid_tokens
        plan, cu_seqlens = self.buffer._reused_plan_outputs(ctx)
        run_dispatch_planning(ctx, topk_experts_sk.reshape(-1), cu_seqlens, plan)

        if quantize is None:
            quantized_hidden, activation_scales = torch_npu.npu_dynamic_mx_quant(
                hidden[:valid_tokens], dst_type=torch.float8_e4m3fn
            )
        else:
            quantized_hidden, activation_scales = quantize(hidden[:valid_tokens])
        if tuple(quantized_hidden.shape) != (valid_tokens, self.hidden):
            raise ValueError("Quantizer changed activation shape")
        scale_shape = (valid_tokens, self.hidden // 64, 2)
        if activation_scales.ndim == 2:
            activation_scales = activation_scales.reshape(scale_shape)
        if tuple(activation_scales.shape) != scale_shape:
            raise ValueError("Invalid group32 scale layout")
        if self.scales is None:
            if activation_scales.element_size() != 1:
                raise ValueError("MXFP8 requires one byte per scale")
            self.scales = self.scale_bytes.view(activation_scales.dtype)
        if self.scales.dtype != activation_scales.dtype:
            raise ValueError("Quantizer scale dtype changed")

        if zero_copy:
            output, output_scales = self.activation, self.scales
        else:
            if self.separate_outputs is None:
                self.separate_outputs = (torch.empty_like(self.activation), torch.empty_like(self.scales))
            output, output_scales = self.separate_outputs
        row_bound = cu_seqlens.reshape(-1)[-1:]
        launch_fused_mxfp8_dispatch(
            self.wire_ctx,
            quantized_hidden,
            activation_scales,
            output,
            output_scales,
            row_bound,
            self.send_workspace,
            route_weights_sk,
            plan,
        )

        if route_weights_sk is not None:
            if self.weights is None:
                self.weights = torch.empty(self.rows, dtype=torch.float32, device=hidden.device)
            self.weights.copy_(ctx["weights_buf_local"].view(torch.float32))

        # Return fresh views so dispose_tensor() can only repoint the caller's tensors.
        return (
            output[:],
            output_scales[:],
            self.weights[:] if route_weights_sk is not None else None,
            cu_seqlens,
            plan,
        )
