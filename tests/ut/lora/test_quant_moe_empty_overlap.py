# SPDX-License-Identifier: Apache-2.0
"""Check empty-rank LoRA milestones and EP output dtype symmetry."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType

QM_MOD, MLP_MOD = "vllm_ascend.lora.quant_moe", "vllm_ascend.ops.fused_moe.moe_mlp"


@pytest.mark.parametrize(
    ("qt", "act_dt", "sc_dt", "exp_dt"),
    [
        (QuantType.W8A8, torch.float16, torch.bfloat16, torch.bfloat16),
        (QuantType.W8A8, torch.bfloat16, torch.float16, torch.float16),
        (QuantType.W4A8, torch.float16, torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("n_tok", [2, 0])
def test_mixed_dtype_ep_output_dtype_matches_across_all_quadrants(qt, act_dt, sc_dt, exp_dt, active, n_tok) -> None:
    """Active/inactive x empty/nonempty EP ranks must emit identical dtype before AlltoAllV."""
    cls = AscendW8A8DynamicFusedMoEMethod if qt == QuantType.W8A8 else AscendW4A8DynamicFusedMoEMethod
    qm: Any = cls.__new__(cls)
    qm.use_expert_weight_list = False
    if qt == QuantType.W4A8:
        qm.is_per_channel_weight = True
        ex = dict(w13_weight_scale=torch.ones(1, 8, dtype=sc_dt), w13_scale_bias=torch.zeros(1, 8))
        ex |= dict(w2_weight_scale=torch.ones(1, 1, 4, dtype=sc_dt), w2_scale_bias=torch.zeros(1, 4))
    else:
        ex = dict(w13_weight_scale_fp32=torch.ones(1, 8), w2_weight_scale=torch.ones(1, 4, dtype=sc_dt))
    w12 = dict(w13_weight=torch.ones(1, 4, 8, dtype=torch.int8), w2_weight=torch.ones(1, 4, 4, dtype=torch.int8))
    layer, z = SimpleNamespace(**w12, activation="silu", **ex), torch.zeros((n_tok,), dtype=torch.long)
    ctx = SimpleNamespace(
        punica_wrapper=SimpleNamespace(no_lora=not active, token_lora_indices=z),
        exchanged_lora_indices=z,
    )
    qp = MoEQuantParams(quant_type=qt, is_per_channel_weight=(qt == QuantType.W4A8))
    inp = MoEMlpComputeInput(
        hidden_states=torch.zeros((n_tok, 4), dtype=act_dt),
        group_list=torch.tensor([n_tok], dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=MoEWeights(w1=None, w2=None),
        quant=qp,
        fusion=False,
        activation="silu",
        layer=layer,
        lora_context=ctx,
    )
    gmm = lambda *, x, weight, output_dtype=None, **_: [
        torch.zeros((x[0].shape[0], weight[0].shape[-1]), dtype=output_dtype or x[0].dtype)
    ]
    dq = lambda h, *a, **k: (torch.zeros(h.shape, dtype=torch.int8), torch.ones(h.shape[0]))
    with (
        patch(f"{QM_MOD}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLTOALL)),
        patch(
            "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic._EXTRA_CTX",
            SimpleNamespace(moe_comm_type=MoECommType.ALLTOALL),
        ),
        patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.HAS_TRITON", False),
        patch("vllm_ascend.quantization.methods.w4a8.w4a8.enable_fusion_gmmswigluquant", return_value=False),
        patch(f"{QM_MOD}.get_current_vllm_config_or_none", return_value=None),
        patch(f"{MLP_MOD}.maybe_record_event", return_value="evt"),
        patch("torch_npu.npu_dynamic_quant", side_effect=dq, create=True),
        patch("torch_npu.npu_grouped_matmul", side_effect=gmm, create=True),
        patch("torch_npu.npu_swiglu", side_effect=lambda x: x[:, : x.shape[-1] // 2], create=True),
        patch(f"{QM_MOD}._recover_moe_lora_routing_all2all", return_value=(z, z)),
        patch(f"{QM_MOD}.moe_lora_apply_w13"),
        patch(f"{QM_MOD}.moe_lora_apply_w2"),
    ):
        out, evt = apply_moe_mlp(inp, qm)
    assert (evt, out.shape, out.dtype) == ("evt", (n_tok, 4), exp_dt)
