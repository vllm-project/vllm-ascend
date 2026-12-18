# SPDX-License-Identifier: Apache-2.0
"""A3 eager/PIECEWISE smoke with signed W4, tie routing and an independent CPU golden.

This does not replace real-checkpoint layer/logit acceptance. Run with the
910C ARM64 wheel installed and TASK_QUEUE_ENABLE=0 before Python starts.
"""

from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.qwen_add_rms_norm_moe import (
    ExpertCarriers,
    QwenMoEAdapter,
    capture_expert_layouts,
    load_backend,
)


def fallback_down(routed):
    """Original GMM2 with the original NZ descriptor, not the raw alias."""
    x = torch.zeros((1, 512), dtype=torch.int8, device="npu")
    x[0, 0] = 127
    counts = torch.zeros(256, dtype=torch.int64, device="npu")
    counts[0] = 1
    return torch_npu.npu_grouped_matmul(
        [x],
        [routed.w2_weight],
        bias=[routed.w2_scale_bias],
        scale=[routed.w2_weight_scale],
        per_token_scale=[torch.full((1,), 1 / 127, device="npu")],
        group_list=counts,
        group_list_type=1,
        group_type=0,
        split_item=2,
        output_dtype=torch.bfloat16,
    )[0]


@pytest.fixture(scope="module", autouse=True)
def internal_format_enabled():
    # Match the production NPU worker's NZ policy; restore the caller's setting.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.fixture(scope="module")
def decoder():
    pytest.importorskip("flashinfer.fused_moe")
    torch.npu.set_device(0)
    e, h, i = 256, 2048, 512

    def zeros(shape, dtype=torch.bfloat16):
        return torch.zeros(shape, device="npu", dtype=dtype)

    # Signed coefficients: gate=3, up=-2, down varies by expert. Experts after
    # the cutoff have negative coefficients to detect incorrect tie handling.
    w13 = zeros((e, h, i), torch.int8)
    w13[:, 0, 0] = 3
    # Put -2 in output I, i.e. the LOW nibble of byte I/2.
    w13[:, 1, i // 2] = 14
    coeff = torch.arange(e, device="npu", dtype=torch.int32) % 7 + 1
    coeff[8:] = -8
    w2 = zeros((e, i, h // 2), torch.int8)
    w2[:, 0, 1] = ((coeff & 15) << 4).to(torch.int8)  # output channel 3
    a13 = zeros((e, 2 * i), torch.float32)
    a13[:, 0], a13[:, i] = 3, -2
    a2 = zeros((e, h), torch.float32)
    a2[:, 3] = 2 * coeff
    s13 = torch.full((e, 2 * i), 0.125, dtype=torch.float32).view(torch.int32).to(torch.int64).npu()
    s2 = torch.full((e, 1, h), 0.25, dtype=torch.float32).view(torch.int32).to(torch.int64).npu()
    routed = SimpleNamespace(
        w13_weight=w13, w2_weight=w2, w13_weight_scale=s13, w2_weight_scale=s2, w13_scale_bias=a13, w2_scale_bias=a2
    )
    layouts = capture_expert_layouts(routed)
    routed.w13_weight = torch_npu.npu_format_cast(w13, 29).view(torch.int32).contiguous()
    routed.w2_weight = torch_npu.npu_format_cast(w2, 29).view(torch.int32).contiguous()
    fallback_before = fallback_down(routed)
    torch.npu.synchronize()
    allocated_before = torch.npu.memory_allocated()
    routed._qwen_moe_carriers = ExpertCarriers(routed, layouts)
    torch.npu.synchronize()
    # Raw descriptors must not allocate a second W4 device buffer.
    assert torch.npu.memory_allocated() == allocated_before
    for stem in ("w13", "w2"):
        owner = getattr(routed, stem + "_weight")
        alias = getattr(routed._qwen_moe_carriers, stem)
        assert alias.data_ptr() == owner.data_ptr()
        assert alias.untyped_storage()._cdata != owner.untyped_storage()._cdata
        assert torch_npu.get_npu_format(owner) == 29
        assert torch_npu.get_npu_format(alias) == 2
    torch.testing.assert_close(fallback_down(routed), fallback_before, rtol=0, atol=0)
    del fallback_before
    up, down = zeros((2 * i, h)), zeros((h, i))
    up[0, 0], up[i, 1], down[2, 0] = 1, 1, 1
    shared = SimpleNamespace(gate_up_proj=SimpleNamespace(weight=up), down_proj=SimpleNamespace(weight=down))
    mlp = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=routed, router=SimpleNamespace(top_k=8)),
        gate=SimpleNamespace(weight=zeros((e, h))),
        shared_expert=shared,
        shared_expert_gate=SimpleNamespace(weight=zeros((1, h))),
    )
    # Non-uniform Gemma offsets explicitly test weight + 1.
    gamma_offset = (torch.arange(h) % 5 - 2).to(torch.bfloat16) / 16
    return SimpleNamespace(
        mlp=mlp, post_attention_layernorm=SimpleNamespace(weight=gamma_offset.npu(), variance_epsilon=1e-6)
    )


@pytest.mark.parametrize("tokens", [4, 8, 112, 128])
@pytest.mark.parametrize("top_k", [8, 10])
@torch.inference_mode()
def test_qwen_adapter_against_cpu(decoder, tokens, top_k):
    # Powers of two ensure the BF16 residual sum is exactly representable;
    # separate real-activation tests must cover norm rounding boundaries.
    generator = torch.Generator().manual_seed(6132)
    attention = (torch.randint(-8, 9, (tokens, 2048), generator=generator) / 16).bfloat16()
    residual = (torch.randint(-4, 5, (tokens, 2048), generator=generator) / 16).bfloat16()
    expected_residual = attention + residual
    gamma = 1.0 + decoder.post_attention_layernorm.weight.cpu()
    r = expected_residual.float()
    x = (r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()).bfloat16()
    scale = x.float().abs().amax(-1) / 127
    safe_scale = torch.where(scale > 0, scale, 1)
    gate = (x[:, 0].float() / safe_scale).round() * scale * (3 / 8)
    up = (x[:, 1].float() / safe_scale).round() * scale * (-2 / 8)
    hidden = torch.nn.functional.silu(gate) * up
    coefficients = (torch.arange(top_k) % 7 + 1).float()
    coefficients[8:] = -8
    expected = torch.zeros_like(x)
    expected[:, 3] = (hidden[:, None] * coefficients / 4).bfloat16().float().mean(-1).bfloat16()
    expected[:, 2] = (torch.nn.functional.silu(x[:, 0].float()) * x[:, 1].float()).bfloat16() * 0.5
    decoder.mlp.experts.router.top_k = top_k
    adapter = QwenMoEAdapter(decoder, "required", load_backend())
    y, residual_out = adapter(attention.npu(), residual.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(residual_out.cpu(), expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(y.cpu(), expected, rtol=0.0156, atol=0.0156)
    # The fused call must leave the original descriptor/bytes usable for a
    # subsequent original-path GMM (e.g. a T/layout-triggered fallback).
    fallback = fallback_down(decoder.mlp.experts.routed_experts).cpu()
    expected_down = torch.zeros((1, 2048), dtype=torch.bfloat16)
    expected_down[0, 3] = 0.25
    torch.testing.assert_close(fallback, expected_down, rtol=0.0156, atol=0.0156)


class CapturedPiece(torch.nn.Module):
    """Capture only a non-splitting FX piece, using stable input addresses."""

    def __init__(self, piece):
        super().__init__()
        self.piece = piece
        self.graph = None

    def forward(self, *args):
        if self.graph is None:
            # Retain the capture arguments for safety, without refreshing
            # downstream graph inputs that changed address on replay.
            self.inputs = args
            for _ in range(3):
                self.piece(*self.inputs)
            torch.npu.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph):
                self.outputs = self.piece(*self.inputs)
        for target, value in zip(self.inputs, args, strict=True):
            assert target.data_ptr() == value.data_ptr()
        self.graph.replay()
        return self.outputs


@pytest.mark.parametrize("tokens", [1, 10, 128, 208, 16384, 32768])
@pytest.mark.parametrize("capture_moe", [False, True])
@torch.inference_mode()
def test_piecewise_replay_selects_capture_or_legacy_boundary(decoder, tokens, capture_moe):
    from vllm.compilation.backends import split_graph

    from vllm_ascend.ops.fused_moe import qwen_add_rms_norm_moe as integration

    decoder.mlp.experts.router.top_k = 8
    backend = load_backend()
    if capture_moe and getattr(backend, "graph_capture_safe", False) is not True:
        pytest.skip("requires the A3 CAPTURE_SAFE FlashInfer package")
    calls = []

    @wraps(backend)
    def checked_backend(*args, **kwargs):
        capturing = torch.npu.is_current_stream_capturing()
        calls.append(capturing)
        if not capture_moe:
            assert not capturing, "non-capturable FlashInfer must stay outside graph capture"
        return backend(*args, **kwargs)

    checked_backend.graph_capture_safe = capture_moe
    decoder._qwen_moe_adapter = QwenMoEAdapter(decoder, "required", checked_backend)
    decoder._qwen_moe_adapter.layer_name = "test_layer"

    class Model(torch.nn.Module):
        def forward(self, attention, residual):
            y, r = decoder._qwen_moe_adapter.run(attention * 2, residual)
            return y + 1, r + 1

    graph = torch.fx.symbolic_trace(Model())
    split, pieces = split_graph(graph, ["vllm::ascend_qwen_moe_eager"])
    assert sum(piece.is_splitting_graph for piece in pieces) == (0 if capture_moe else 1)
    captured = []
    for piece in pieces:
        if not piece.is_splitting_graph:
            wrapped = CapturedPiece(piece.graph)
            setattr(split, piece.submod_name, wrapped)
            captured.append(wrapped)
    assert len(captured) == (1 if capture_moe else 2)
    generator = torch.Generator().manual_seed(6133)
    context = SimpleNamespace(no_compile_layers={"test_layer": decoder}, additional_kwargs={})
    # The production partitioner includes the capture-safe MoE in the piece;
    # legacy packages retain two surrounding pieces and an eager MoE boundary.
    with (
        patch.object(integration, "get_forward_context", return_value=context),
        patch("vllm_ascend.ascend_forward_context.get_forward_context", return_value=context),
    ):
        inputs = tuple(torch.empty((tokens, 2048), device="npu", dtype=torch.bfloat16) for _ in range(2))
        for _ in range(3):
            for value in inputs:
                value.copy_((torch.randint(-4, 5, value.shape, generator=generator) / 16).bfloat16())
            # Independent functional call also exercises the legacy return ABI.
            y, r = decoder._qwen_moe_adapter(inputs[0] * 2, inputs[1])
            expected = y + 1, r + 1
            calls_before = len(calls)
            actual = split(*inputs)
            torch.npu.synchronize()
            torch.testing.assert_close(actual[0], expected[0], rtol=0.0156, atol=0.0156)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            if capture_moe and calls_before > 1:
                # Subsequent replay must not execute the Python backend again.
                assert len(calls) == calls_before
    if capture_moe:
        assert calls.count(True) == 1
    else:
        assert calls == [False] * 6
    assert all(piece.graph is not None for piece in captured)
