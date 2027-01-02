# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-stream HC gate mixing for the qualified BF16 small-row layout."""

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cann.extension import extract_slice

    CANN_EXT_AVAILABLE = True
except ImportError:
    extract_slice = None
    CANN_EXT_AVAILABLE = False
from vllm.utils.torch_utils import direct_register_custom_op


def eligible_small_hc(shape, dtype, stride, hc_count):
    return (
        len(shape) == 2
        and 1 <= shape[0] <= 4
        and shape[1] == 8192
        and dtype == torch.bfloat16
        and stride[1] == 1
        and stride[0] >= shape[1]
        and hc_count == 4
    )


@triton.jit
def _four_gate(x, gate, out, SX: tl.constexpr, SG: tl.constexpr, SO: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (2048 // BLOCK)
    col = (pid % (2048 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    offsets = tl.arange(0, 4)[:, None] * 2048 + col[None, :]
    gates = tl.load(gate + row * SG + offsets).to(tl.float32)
    values = tl.load(x + row * SX + offsets).to(tl.float32)
    weighted = tl.sigmoid(gates) * values
    accumulator = tl.zeros((1, BLOCK), tl.float32)
    # Keep the existing left-to-right FP32 stream accumulation order.
    for stream in tl.static_range(4):
        accumulator += extract_slice(weighted, (stream, 0), (1, BLOCK), (1, 1))
    tl.store(out + row * SO + col, tl.reshape(accumulator, (BLOCK,)) * 0.25)


def _mix(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not CANN_EXT_AVAILABLE:
        raise RuntimeError("HC small-row kernel requires the Ascend Triton extension")
    if (
        not eligible_small_hc(x.shape, x.dtype, x.stride(), 4)
        or x.shape != gate.shape
        or gate.dtype != x.dtype
        or x.device != gate.device
        or gate.stride(1) != 1
        or gate.stride(0) < gate.shape[1]
    ):
        raise ValueError("Expected matching BF16 HC4 small-row tensors")
    output = x.new_empty((x.shape[0], 2048))
    block = 256 if x.shape[0] <= 2 else 512
    _four_gate[(x.shape[0] * (2048 // block),)](
        x, gate, output, SX=x.stride(0), SG=gate.stride(0), SO=output.stride(0), BLOCK=block, enable_fp_fusion=False
    )
    return output


def _fake(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], 2048))


direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_four_gate_mix",
    op_func=_mix,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def four_gate_mix(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_ascend_hc_four_gate_mix(x, gate)
