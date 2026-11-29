# SPDX-License-Identifier: Apache-2.0

"""Call-local sharing of per-token INT8 activation quantization in QSA."""

import torch

from vllm_ascend.ops.linear import AscendQKVParallelLinear, AscendReplicatedLinear
from vllm_ascend.ops.linear_op import CustomReplicatedOp
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def can_reuse_qsa_dynamic_quant(main, side) -> bool:
    # These wrappers pass the activation through to the quantization
    # scheme without partitioning, gathering, or changing streams.
    if (
        type(main) is not AscendQKVParallelLinear
        or type(side) is not AscendReplicatedLinear
        or main.custom_op is not None
        or (side.custom_op is not None and type(side.custom_op) is not CustomReplicatedOp)
        or main.gather_output
        or not main.return_bias
        or not side.return_bias
        or main.bias is not None
        or side.bias is not None
    ):
        return False
    for layer in (main, side):
        adapter = layer.quant_method
        if type(adapter) is not AscendLinearMethod:
            return False
        scheme = adapter.quant_method
        if type(scheme) is not AscendW8A8DynamicLinearMethod or scheme.act_quant_type != torch.int8:
            return False
    return True


def can_share_qsa_quant_input(hidden_states: torch.Tensor) -> bool:
    return (
        hidden_states.ndim == 2
        and hidden_states.numel() > 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )


def prepare_qsa_dynamic_quant(main: AscendQKVParallelLinear, hidden_states: torch.Tensor) -> PreparedLinearInput:
    scheme = main.quant_method.quant_method
    prepared = scheme.prepare_input_for_overlap(main, hidden_states)
    assert prepared is not None
    return prepared


def qsa_dynamic_quant_prefix(prepared: PreparedLinearInput, rows: int) -> PreparedLinearInput:
    assert prepared.scale is not None
    return PreparedLinearInput(prepared.quantized[:rows], prepared.scale[:rows], prepared.output_dtype)
