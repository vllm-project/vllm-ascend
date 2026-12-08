# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.layernorm_gated import gdn_rms_norm_packed_z, layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
DTYPE = torch.bfloat16
HEAD_SIZE = 128
EPS = 1e-6
BF16_TOLERANCE = 2**-6


@pytest.fixture(scope="module")
def packed_z_device():
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Requires Ascend A3 or A5")
    init_device_properties_triton()


def _inputs(num_tokens, num_heads, z_head_offset, layout):
    qkvz_width = (num_heads + z_head_offset) * HEAD_SIZE
    if num_tokens == 0:
        return (
            torch.empty((0, num_heads, HEAD_SIZE), device=DEVICE, dtype=DTYPE),
            torch.empty((0, qkvz_width), device=DEVICE, dtype=DTYPE),
        )
    if layout == "padded":
        # Exercise nonzero storage offsets, head padding, and token padding.
        x = torch.randn((num_tokens + 1, num_heads + 1, HEAD_SIZE + 32), device=DEVICE, dtype=DTYPE)
        qkvz = torch.randn((num_tokens + 1, qkvz_width + 160), device=DEVICE, dtype=DTYPE)
        return x[1:, :num_heads, 16 : 16 + HEAD_SIZE], qkvz[1:, 128 : 128 + qkvz_width]

    x_rows = 1 if layout == "broadcast-x" else num_tokens
    qkvz_rows = 1 if layout == "broadcast-qkvz" else num_tokens
    x = torch.randn((x_rows, num_heads, HEAD_SIZE), device=DEVICE, dtype=DTYPE)
    qkvz = torch.randn((qkvz_rows, qkvz_width), device=DEVICE, dtype=DTYPE)
    return x.expand(num_tokens, -1, -1), qkvz.expand(num_tokens, -1)


def _flat_reference(x, qkvz, weight, z_head_offset, activation):
    z = qkvz[:, z_head_offset * HEAD_SIZE :].reshape(-1, HEAD_SIZE)
    expected, _, _ = layer_norm_fwd_npu(
        x.reshape(-1, HEAD_SIZE),
        weight,
        None,
        EPS,
        z=z,
        is_rms_norm=True,
        activation=activation,
    )
    return expected.reshape(x.size(0), x.size(1) * HEAD_SIZE)


@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "z_head_offset", "layout", "activation"),
    [
        pytest.param(0, 16, 24, "dense", "silu", id="empty"),
        pytest.param(1, 16, 24, "dense", "silu", id="decode-single-token"),
        pytest.param(120, 16, 24, "dense", "silu", id="qwen-tp4-capture"),
        pytest.param(300, 32, 48, "dense", "silu", id="qwen-tp2-decode"),
        pytest.param(128, 16, 24, "padded", "swish", id="padded-x-and-qkvz"),
        pytest.param(17, 8, 12, "broadcast-x", "sigmoid", id="qwen-tp8-broadcast-x"),
        pytest.param(17, 16, 24, "broadcast-qkvz", "silu", id="broadcast-qkvz"),
    ],
)
@torch.inference_mode()
def test_gdn_rms_norm_packed_z(packed_z_device, num_tokens, num_heads, z_head_offset, layout, activation):
    torch.manual_seed(42)
    x, qkvz = _inputs(num_tokens, num_heads, z_head_offset, layout)
    weight = torch.randn(HEAD_SIZE, device=DEVICE, dtype=DTYPE)
    actual = gdn_rms_norm_packed_z(x, qkvz, weight, EPS, z_head_offset, activation)

    assert actual.shape == (num_tokens, num_heads * HEAD_SIZE)
    assert actual.dtype == DTYPE
    assert actual.device == x.device
    assert actual.is_contiguous()
    if num_tokens == 0:
        return

    expected = _flat_reference(x, qkvz, weight, z_head_offset, activation)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    x_fp32 = x.cpu().float()
    z_fp32 = qkvz[:, z_head_offset * HEAD_SIZE :].cpu().reshape_as(x).float()
    gate = torch.sigmoid(z_fp32) if activation == "sigmoid" else F.silu(z_fp32)
    normalized = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + EPS)
    reference = (normalized * weight.cpu().float() * gate).reshape_as(actual)
    torch.testing.assert_close(actual.cpu().float(), reference, rtol=BF16_TOLERANCE, atol=BF16_TOLERANCE)


@torch.inference_mode()
@pytest.mark.parametrize(("num_tokens", "num_heads", "z_head_offset"), [(120, 16, 24), (300, 32, 48)])
def test_gdn_rms_norm_packed_z_graph_replay(packed_z_device, num_tokens, num_heads, z_head_offset):
    torch.manual_seed(42)
    x, qkvz = _inputs(num_tokens, num_heads, z_head_offset, "padded")
    weight = torch.randn(HEAD_SIZE, device=DEVICE, dtype=DTYPE)
    expected = gdn_rms_norm_packed_z(x, qkvz, weight, EPS, z_head_offset, "silu")
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = gdn_rms_norm_packed_z(x, qkvz, weight, EPS, z_head_offset, "silu")
    graph.replay()
    torch.testing.assert_close(captured.cpu(), expected.cpu(), rtol=0, atol=0)

    x.neg_()
    qkvz.mul_(0.5)
    updated = _flat_reference(x, qkvz, weight, z_head_offset, "silu")
    graph.replay()
    torch.testing.assert_close(captured.cpu(), updated.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [0, 120])
def test_gdn_rms_norm_packed_z_fake(num_tokens):
    num_heads = 16
    z_head_offset = 24
    with FakeTensorMode():
        x = torch.empty((num_tokens, num_heads, HEAD_SIZE), dtype=DTYPE)
        qkvz = torch.empty((num_tokens, (z_head_offset + num_heads) * HEAD_SIZE), dtype=DTYPE)
        weight = torch.empty(HEAD_SIZE, dtype=DTYPE)
        actual = gdn_rms_norm_packed_z(x, qkvz, weight, EPS, z_head_offset, "silu")

    assert isinstance(actual, FakeTensor)
    assert actual.shape == (num_tokens, num_heads * HEAD_SIZE)
    assert actual.dtype == DTYPE
    assert actual.device == x.device
    assert actual.is_contiguous()
