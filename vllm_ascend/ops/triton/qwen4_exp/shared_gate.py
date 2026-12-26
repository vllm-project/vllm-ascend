# SPDX-License-Identifier: Apache-2.0
"""Row-local dot product for the unquantized scalar shared expert gate."""

from types import MethodType

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=("n",))
def _gate(x, weight, out, n, WIDTH: tl.constexpr, ROWS: tl.constexpr, BLOCK_K: tl.constexpr, FULL: tl.constexpr):
    cols = tl.arange(0, BLOCK_K)
    for tile in range(tl.program_id(0), tl.cdiv(n, ROWS), tl.num_programs(0)):
        rows = tile * ROWS + tl.arange(0, ROWS)
        hi = tl.full((ROWS, BLOCK_K), 0.0, tl.float32)
        lo = tl.full((ROWS, BLOCK_K), 0.0, tl.float32)
        for offset in range(0, WIDTH, BLOCK_K):
            k = offset + cols
            ptrs = x + rows[:, None] * WIDTH + k[None, :]
            if FULL:
                w = tl.load(weight + k)
                values = tl.load(ptrs)
            else:
                w = tl.load(weight + k, k < WIDTH, other=0)
                mask = (rows[:, None] < n) & (k[None, :] < WIDTH)
                values = tl.load(ptrs, mask, other=0)
            products = values.to(tl.float32) * w[None, :].to(tl.float32)
            # Split each product on the FP32 grid around 2**7. Sum the
            # rounding residual separately to retain small terms under cancellation.
            upper = (products + 128.0) - 128.0
            hi += upper
            lo += products - upper
        dots = tl.sum(hi, axis=1) + tl.sum(lo, axis=1)
        if FULL:
            tl.store(out + rows, dots)
        else:
            tl.store(out + rows, dots, mask=rows < n)


def shared_gate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    n = x.numel() // width
    out = x.new_empty((*x.shape[:-1], 1))
    if n:
        rows = 32 if n >= 1024 else (1 if n <= 32 else 2)
        block_k = min(256, triton.next_power_of_2(width))
        cores = min(triton.cdiv(n, rows), get_vectorcore_num())
        _gate[(cores,)](
            x.contiguous(), weight.contiguous(), out, n, width, rows, block_k, n % rows == 0 and width % block_k == 0
        )
    return out


def _forward(self, x, *args, **kwargs):
    if args or kwargs or x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != self.weight.shape[1]:
        return self._original_gate_forward(x, *args, **kwargs)
    result = shared_gate(x, self.weight)
    return (result, None) if self.return_bias else result


def install_shared_gate(gate):
    # Keep aliases, the original weight loader and the ReplicatedLinear ABI.
    weight = getattr(gate, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.shape[0] != 1
        or not weight.shape[1]
        or weight.dtype != torch.bfloat16
        or gate.bias is not None
        or hasattr(gate, "_original_gate_forward")
    ):
        return
    gate._original_gate_forward = gate.forward
    gate.forward = MethodType(_forward, gate)
