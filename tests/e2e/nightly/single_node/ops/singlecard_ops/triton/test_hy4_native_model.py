# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native model-owned adapter paths against independent CPU references."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="requires Ascend A5 Triton support",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


@pytest.mark.parametrize(
    "recipe,group_type,groups",
    [(recipe, group_type, groups) for recipe in ("w4a4", "w4a8") for group_type, groups in ((0, 4), (1, 256), (1, 257))]
    + [("mxfp8", 0, 4), ("mxfp8", 1, 256)],
)
@torch.inference_mode()
def test_model_owned_clamped_quantization(recipe, group_type, groups):
    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
        pytest.skip("requires the minimal target PR #25711")
    if "swiglu_mode" not in str(torch.ops.npu.npu_swiglu_mx_quant.default._schema):
        pytest.skip("requires the CANN clipped-SwiGLU interface")
    from vllm_ascend.models.hy_v4_flash import moe as model_moe
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

    cls = {"w4a4": model_moe._ClampedW4A4MoE, "w4a8": model_moe._ClampedW4A8MoE, "mxfp8": model_moe._ClampedMXFP8MoE}[
        recipe
    ]
    method = object.__new__(cls)
    method.group_size = 32
    method._swiglu_oai_weight_ready = False
    method._dynamic_mx_quant_scale_alg = 0
    method._fp4_weights = recipe != "mxfp8"
    method.clamp_scale_alg = 0
    torch.manual_seed(1024)
    hidden = (torch.randn(16, 256, dtype=torch.bfloat16) * 4).npu()
    # Isolate the moved activation adapter; the shared GMM still supplies the
    # same contiguous BF16 projection, including values outside the clip range.
    method.apply_gmm1 = lambda _: hidden.clone()
    counts = torch.zeros(groups, dtype=torch.int64, device="npu")
    counts[0] = hidden.shape[0]
    group_list = counts.cumsum(0) if group_type == 0 else counts
    inputs = MoEMlpComputeInput(hidden, group_list, group_type, None, None, None, None, True, swiglu_limit=7.0)
    quantized, scales = method.apply_gmm1_act_quant(inputs)
    if recipe == "w4a4":
        # FP4 stores two signed E2M1 numbers per byte, low nibble first.
        bits = quantized.view(torch.uint8).cpu()
        codes = torch.stack((bits & 15, bits >> 4), dim=-1).reshape(16, 128).long()
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])[
            codes
        ]
    else:
        values = quantized.cpu().float()
    exponent = scales.view(torch.uint8).cpu().reshape(16, -1).float() - 127
    actual = values * torch.exp2(exponent).repeat_interleave(32, -1)
    gate, up = hidden.cpu().float().chunk(2, -1)
    expected = torch.nn.functional.silu(gate.clamp(max=7.0)) * up.clamp(-7.0, 7.0)
    assert torch.isfinite(actual).all()
    relative_error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    assert relative_error < (0.3 if recipe == "w4a4" else 0.05)


@pytest.mark.parametrize("tokens,axes,bias,tp", [(1, 2, False, 1), (48, 2, True, 1), (48, 3, False, 2)])
@torch.inference_mode()
def test_model_fp32_head_matches_original_projection(tokens, axes, bias, tp):
    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
        pytest.skip("requires the minimal target PR #25711")
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.hy_v4_flash.vocab import FlashLogitsProcessor

    torch.manual_seed(1024)
    shape = (tokens, 3072) if axes == 2 else (2, tokens // 2, 3072)
    hidden = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(120832, 3072, dtype=torch.bfloat16, device="npu") * 0.01
    head = SimpleNamespace(weight=weight, quant_method=object.__new__(UnquantizedEmbeddingMethod), tp_size=tp)
    embedding_bias = torch.randn(120832, device="npu") if bias else None
    processor = object.__new__(FlashLogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.float32
    expected = torch.mm(hidden.reshape(-1, 3072), weight.t(), out_dtype=torch.float32)
    if bias:
        expected = expected + embedding_bias
    expected = expected.reshape(*shape[:-1], -1)
    actual = processor._apply_head(head, hidden, embedding_bias)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    assert torch.equal(actual.cpu(), expected.cpu())
