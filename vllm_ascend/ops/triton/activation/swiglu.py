# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiled Triton SwiGLU kernel for dense MLP activations.

``torch_npu.npu_swiglu`` (the CANN ``SwiGlu`` operator) assigns work per row
block and spends most of its small-batch device time in scalar address setup
and MTE2 waits (8.75 us at 16x9216, 11.35 us at 16x12288 on A3). This kernel
tiles both the token and the column dimension with a 2D grid: every program
loads one ``BLOCK_M x BLOCK_N`` tile of the gate half and the matching up half,
computes ``silu(gate) * up`` in FP32 and stores the BF16/FP16 result. The
smaller, uniformly vectorised tiles use all vector cores at decode batch sizes
while keeping prefill bandwidth-bound (3.19 us at 16x9216, 377 us at
8192x9216, both slightly ahead of CANN).

``num_tokens`` is runtime and marked ``do_not_specialize`` so decode and
prefill share one compiled variant per (dtype, hidden width).
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

BLOCK_M = 16
BLOCK_N = 256


@triton.jit(do_not_specialize=["num_tokens"])
def _swiglu_kernel(
    x_ptr,
    out_ptr,
    num_tokens,
    HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < num_tokens) & (cols[None, :] < HALF)
    in_offsets = rows[:, None] * (2 * HALF) + cols[None, :]
    gate = tl.load(x_ptr + in_offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + in_offsets + HALF, mask=mask, other=0.0).to(tl.float32)
    out = (gate * tl.sigmoid(gate)) * up
    out_offsets = rows[:, None] * HALF + cols[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


class SwiGluKernel(AscendTritonJitKernel["SwiGluKernel.CompileKey"]):
    kernel = _swiglu_kernel
    # The launch dict below names every kernel argument explicitly.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        half: int
        block_m: int
        block_n: int

    def dispatch(
        self,
        *,
        dtype: torch.dtype,
        half: int,
        block_m: int,
        block_n: int,
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype,
            half=half,
            block_m=block_m,
            block_n=block_n,
        )

    def get_warmup_keys(self, *, vllm_config: Any) -> list[CompileKey]:
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return []
        dtype = getattr(model_config, "dtype", None)
        if dtype not in (torch.bfloat16, torch.float16):
            return []
        hf_config = getattr(model_config, "hf_text_config", None)
        if hf_config is None:
            hf_config = getattr(model_config, "hf_config", None)
        halves = []
        for name in ("intermediate_size", "shared_expert_intermediate_size", "moe_intermediate_size"):
            value = getattr(hf_config, name, None)
            if isinstance(value, int) and value > 0:
                halves.append(value)
        if not halves:
            return []
        # Token count is dynamic and not specialized; one key per reachable
        # (dtype, hidden width) covers both decode and prefill launches.
        return self._trace_dispatch(self.dispatch)(
            dtype=dtype,
            half=tuple(sorted(set(halves))),
            block_m=BLOCK_M,
            block_n=BLOCK_N,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            x=TritonWarmupTensor(
                compile_key.dtype,
                aligned=True,
                shape=(compile_key.block_m, 2 * compile_key.half),
                strides=(2 * compile_key.half, 1),
            ),
            out=TritonWarmupTensor(
                compile_key.dtype,
                aligned=True,
                shape=(compile_key.block_m, compile_key.half),
                strides=(compile_key.half, 1),
            ),
            num_tokens=1,
            HALF=compile_key.half,
            BLOCK_M=compile_key.block_m,
            BLOCK_N=compile_key.block_n,
        )

    @kernel_launcher
    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        num_tokens: int,
        HALF: int,
        BLOCK_M: int,
        BLOCK_N: int,
    ) -> LaunchSpec:
        grid = (triton.cdiv(HALF, BLOCK_N), triton.cdiv(num_tokens, BLOCK_M))
        return grid, dict(
            x_ptr=x,
            out_ptr=out,
            num_tokens=num_tokens,
            HALF=HALF,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            multibuffer=True,
        )


_SWIGLU_KERNEL = SwiGluKernel()


def register_swiglu_warmup() -> None:
    """Register the dense SwiGLU kernel with the active JIT warmup window.

    Called when an ``AscendSiluAndMul`` layer is constructed; a no-op outside
    the runner's model-construction window.
    """
    _SWIGLU_KERNEL.register_warmup()


def swiglu_triton(x: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(x[..., :N]) * x[..., N:]`` with the tiled Triton kernel.

    Bit-exact with ``torch_npu.npu_swiglu`` for BF16 and FP16 inputs on A2/A3.
    """
    if x.ndim == 0:
        raise ValueError("swiglu_triton expects a tensor with at least one dimension")
    total_cols = x.shape[-1]
    if total_cols % 2 != 0:
        raise ValueError(f"swiglu_triton expects an even last dimension, got {total_cols}")
    half = total_cols // 2
    if not x.is_contiguous():
        x = x.contiguous()
    out_shape = x.shape[:-1] + (half,)
    if x.numel() == 0 or half == 0:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    x_2d = x.view(-1, total_cols)
    num_tokens = x_2d.shape[0]
    out = torch.empty((num_tokens, half), dtype=x.dtype, device=x.device)
    _SWIGLU_KERNEL(
        x=x_2d,
        out=out,
        num_tokens=num_tokens,
        HALF=half,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return out.view(out_shape)


def _swiglu_triton_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device)


# The Triton launch is opaque to Dynamo/AOT tracing; exposing it as a custom op
# keeps compiled models from tracing into the launch wrapper.
direct_register_custom_op(
    op_name="swiglu_triton",
    op_func=swiglu_triton,
    fake_impl=_swiglu_triton_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
