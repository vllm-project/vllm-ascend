# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Optional locally-compiled SITU activation for MoE routed experts.

Enabled by default via ``ascend_compilation_config.enable_situ_compile``; set it to false to opt out.
The mathematical formula is identical to ``moe_mlp._apply_situ``; the
implementation differs only in rounding behavior, replicating the A5 CANN
kernels (piecewise tanh, FMA via addcmul, reciprocal multiply, one precise
round-to-nearest multiply) so the compiled output stays bitwise-identical to
the eager path on A5. Requires the triton_experimental inductor backend and
A5 libdevice support; any compile failure falls back to the eager formula.
"""

from functools import lru_cache

import torch
from vllm.logger import logger
from vllm.model_executor.utils import maybe_disable_graph_partition

from vllm_ascend.ascend_config import get_ascend_config


@torch.library.custom_op("vllm_ascend::situ_precise_mul", mutates_args=())
def situ_precise_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply with an explicit round-to-nearest-even, blocking fusion rewrites."""
    return left * right


@situ_precise_mul.register_fake
def _situ_precise_mul_fake(left, right):
    return left.new_empty(left.shape)


def _register_precise_mul_lowering() -> None:
    """Register the op-scoped lowering lazily, keeping inductor imports off startup."""
    from torch._inductor import lowering as inductor_lowering

    @inductor_lowering.register_lowering(torch.ops.vllm_ascend.situ_precise_mul, broadcast=True)
    def _lower_situ_precise_mul(left, right):
        left_loader = left.make_loader()
        right_loader = right.make_loader()

        def inner_fn(index):
            from torch._inductor.virtualized import ops

            return ops.mul_rn(left_loader(index), right_loader(index))

        return inductor_lowering.Pointwise.create(
            device=left.get_device(), dtype=left.get_dtype(), inner_fn=inner_fn, ranges=left.get_size()
        )


def cann_tanh(x: torch.Tensor) -> torch.Tensor:
    """Replicate the A5 CANN tanh: piecewise polynomial/exponential DAG and sign bits."""
    s = x * x
    p = s * 0.0157396831
    p = p + (-0.0523039624)
    p = torch.addcmul(torch.full_like(p, 0.133152977), p, s)
    p = torch.addcmul(torch.full_like(p, -0.333327681), p, s)
    p = p * s
    p = torch.addcmul(x, p, x)
    magnitude = torch.abs(x)
    t = torch.exp(magnitude * 2.0)
    t = t + 1.0
    t = 1.0 / t
    t = -2.0 * t
    t = 1.0 + t
    t = torch.where(magnitude >= 9.010913848876953125, 1.0, t)
    y = torch.where(magnitude >= 0.60000002384185791016, t, p)
    magnitude_bits = y.view(torch.int32) & 0x7FFFFFFF
    sign_bits = x.view(torch.int32) & -2147483648
    return (magnitude_bits | sign_bits).view(torch.float32)


def fused_situ(hidden_states: torch.Tensor, *, beta: float, linear_beta: float | None) -> torch.Tensor:
    """SITU formula with CANN-aligned rounding; sigmoid reads the original gate."""
    gate, up = hidden_states.chunk(2, dim=-1)
    gate = gate.float()
    up = up.float()
    gate_input = gate
    gate = beta * cann_tanh(gate * (1.0 / beta))
    gate = torch.ops.vllm_ascend.situ_precise_mul(gate, torch.sigmoid(gate_input))
    if linear_beta is not None:
        up = linear_beta * cann_tanh(up * (1.0 / linear_beta))
    return (gate * up).to(hidden_states.dtype)


def situ_compile_enabled() -> bool:
    try:
        return get_ascend_config().ascend_compilation_config.enable_situ_compile
    except RuntimeError:
        # Ascend config not initialized yet (e.g. unit-test contexts): keep the
        # default eager path.
        return False


@lru_cache(maxsize=1)
def _get_compiled_situ():
    """Compile the SITU formula once per process.

    The cached callable only holds the torch.compile wrapper; compilation and
    autotuning happen on its first call. The cache is process-global and never
    invalidated because the compile options are fixed; worker processes each
    build their own. lru_cache provides the thread-safety for concurrent access.
    """
    _register_precise_mul_lowering()
    options = maybe_disable_graph_partition("inductor")
    options["npu_backend"] = "triton_experimental"
    return torch.compile(fused_situ, dynamic=True, backend="inductor", options=options)


# Set once the compiled path fails (e.g. non-A5 hardware without the libdevice
# SIMT support). Process-global, read-only afterwards; workers each retry once.
_compile_failed = False


def apply_situ_compiled(hidden_states: torch.Tensor, *, beta: float, linear_beta: float | None) -> torch.Tensor:
    """Run the compiled SITU formula, falling back to the eager formula on failure."""
    global _compile_failed
    if not _compile_failed:
        try:
            return _get_compiled_situ()(hidden_states, beta=beta, linear_beta=linear_beta)
        except Exception:
            logger.warning(
                "Compiled SITU activation failed (requires A5 and the triton_experimental backend); "
                "falling back to the eager implementation.",
                exc_info=True,
            )
            _compile_failed = True
    from vllm_ascend.ops.fused_moe.moe_mlp import _apply_situ

    return _apply_situ(hidden_states, beta=beta, linear_beta=linear_beta)
