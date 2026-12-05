# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sfa_indexer_layer_norm import strided_indexer_layer_norm

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.STRIDED_INDEXER_LAYER_NORM),
    reason="requires the small BF16 indexer LayerNorm path",
)


def _norm(*, bias=True):
    with set_current_vllm_config(VllmConfig()):
        return LayerNorm(128, eps=1e-6, dtype=torch.float32, bias=bias).to("npu")


def _v2_context():
    return ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )


@pytest.mark.parametrize("rows,pitch,offset", [(1, 160, 0), (2, 160, 0), (16, 160, 0), (31, 176, 4), (32, 132, 0)])
@torch.inference_mode()
def test_captured_strided_key_matches_layer_norm(rows, pitch, offset):
    # This seed exercises a BF16 rounding boundary in the 32x132 case.
    generator = torch.Generator().manual_seed(814586)
    packed = torch.randn(rows, pitch, generator=generator).to(device="npu", dtype=torch.bfloat16)
    x = packed[:, offset : offset + 128]
    norm = _norm()
    norm.weight.copy_(torch.randn(128, generator=generator) * 1.6)
    norm.bias.copy_(torch.randn(128, generator=generator) * 0.8)
    if rows == 32:
        x[-1, 1] = float("nan")
    ctx = _v2_context()
    graph = torch.npu.NPUGraph()
    with override_forward_context(ctx), patch.object(norm, "_call_impl", wraps=norm._call_impl) as fallback:
        with torch.npu.graph(graph):
            ctx.additional_kwargs["capturing"] = torch.npu.is_current_stream_capturing()
            actual = strided_indexer_layer_norm(x, norm)
        fallback.assert_not_called()
    for step in range(2):
        if step:
            x.neg_()
            norm.bias.add_(0.125)
        before = packed.clone()
        graph.replay()
        expected = norm(x)
        assert actual.dtype == torch.bfloat16 and actual.shape == x.shape and actual.is_contiguous()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(packed.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize(
    "case", ["eager", "draft", "fp16", "empty", "large", "no_bias", "hook", "width_stride", "custom_forward"]
)
@torch.inference_mode()
def test_indexer_norm_fallback_calls_original_module(case):
    rows = {"empty": 0, "large": 33}.get(case, 2)
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    x = torch.randn(rows, 256 if case == "width_stride" else 160, device="npu", dtype=dtype)
    x = x[:, ::2] if case == "width_stride" else x[:, :128]
    norm = _norm(bias=case != "no_bias")
    if case == "hook":
        norm.register_forward_hook(lambda _module, _args, result: result + 1)
    if case == "custom_forward":
        norm._forward_method = lambda key: key * 2
    ctx = _v2_context()
    ctx.additional_kwargs.update(capturing=case != "eager", is_draft_model=case == "draft")
    expected = norm(x)
    with override_forward_context(ctx), patch.object(norm, "_call_impl", wraps=norm._call_impl) as fallback:
        out = strided_indexer_layer_norm(x, norm)
        fallback.assert_called_once()
    assert torch.equal(out, expected)
