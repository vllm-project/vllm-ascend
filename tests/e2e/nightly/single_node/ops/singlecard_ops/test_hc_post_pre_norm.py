# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(
    get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD
    or not enable_custom_op()
    or getattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", None) is None,
    reason="HcPostPreNorm is only built and enabled on Ascend A2/A3",
)
@pytest.mark.parametrize(
    ("num_tokens", "capture_graph"),
    [
        # Exercise idle AIVs and both coefficient schedules at the 32-token boundary.
        (1, False),
        (8, True),
        (31, False),
        (32, True),
        (33, False),
        (36, True),
        # One row per AIV on 20/24-Cube devices, then one extra row on a single AIV.
        (40, True),
        (41, False),
        (48, True),
        (49, False),
        (96, True),
        (127, False),
        (128, True),
        (129, True),
        (256, False),
        (257, False),
        (512, False),
        (513, True),
        (1024, False),
        (4097, False),
    ],
)
def test_hc_post_pre_norm_matches_split_path(num_tokens, capture_graph):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer

    torch.manual_seed(13)
    hidden_size = 5120
    streams = 4
    hc_eps = 1e-6
    norm_eps = 1e-20
    kwargs = dict(hc_sinkhorn_iters=20, hc_eps=hc_eps)
    attn_out = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="npu")
    residual = torch.randn(num_tokens, streams, hidden_size, dtype=torch.bfloat16, device="npu")
    attn_post = torch.rand(num_tokens, streams, device="npu")
    attn_comb = torch.rand(num_tokens, streams, streams, device="npu").softmax(-1)
    attn_pre = torch.rand(num_tokens, streams, device="npu")
    fn = torch.randn(24, streams * hidden_size, device="npu") * 0.01
    scale = torch.rand(3, device="npu")
    base = torch.rand(24, device="npu")
    weight = torch.randn(hidden_size, dtype=torch.bfloat16, device="npu")
    ops = torch.ops._C_ascend
    layer = SimpleNamespace(hc_mult=streams, norm_eps=norm_eps, **kwargs)
    args = (attn_out, residual, attn_post, attn_comb, attn_pre, fn, scale, base, weight)

    def fused(**output_options):
        return ops.npu_hc_post_pre_norm(
            *args,
            hc_norm_eps=norm_eps,
            ffn_norm_eps=norm_eps,
            **kwargs,
            **output_options,
        )

    def check(actual):
        # Follow the model's split path when its backing operators migrate to CANN.
        updated = DeepseekV41DecoderLayer.hc_post(layer, attn_out, residual, attn_post, attn_comb)
        mixed, post, comb, pre = DeepseekV41DecoderLayer.hc_pre(layer, updated, fn, scale, base, attn_pre)
        y, y_fp32 = ops.npu_rms_norm_cast(mixed, weight, norm_eps)
        torch.testing.assert_close(actual[2], updated, rtol=0, atol=0)
        torch.testing.assert_close(actual[0], y, rtol=0.016, atol=0.002)
        torch.testing.assert_close(actual[1], y_fp32, rtol=0.016, atol=0.002)
        torch.testing.assert_close(actual[1], actual[0].float(), rtol=0, atol=0)
        for result, expected in zip(actual[3:], (post, comb, pre), strict=True):
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)

    def check_bf16_only(actual, expected):
        assert actual[1] is None
        for result, reference in zip(actual[:1] + actual[2:], expected[:1] + expected[2:], strict=True):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)

    full = fused()
    check(full)
    check_bf16_only(fused(return_fp32=False), full)

    meta_args = tuple(torch.empty_like(arg, device="meta") for arg in args)
    full_meta = ops.npu_hc_post_pre_norm(*meta_args)
    bf16_meta = ops.npu_hc_post_pre_norm(*meta_args, return_fp32=False)
    assert full_meta[1].shape == (num_tokens, hidden_size)
    assert full_meta[1].dtype == torch.float32
    assert bf16_meta[1] is None
    for actual, expected in zip(bf16_meta[:1] + bf16_meta[2:], full_meta[:1] + full_meta[2:], strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype

    if capture_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
            full = fused()
            bf16_only = fused(return_fp32=False)
        for _ in range(2):
            attn_out.mul_(-1)
            weight.mul_(0.5)  # Each replay must reload gamma before reusing it across rows.
            graph.replay()
            check(full)
            check_bf16_only(bf16_only, full)
