# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV vector quantization, history reconstruction and prefill operators."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.nova_kv.cache import read_history, read_vector, write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.ops.triton.nova_kv.prefill import merge_history
from vllm_ascend.ops.triton.nova_kv.query import transform

pytestmark = pytest.mark.skipif(not torch.npu.is_available() or not is_950(), reason="requires Ascend 950")


@pytest.mark.parametrize("dim,rows", [(256, 0), (256, 1), (256, 5), (256, 127), (256, 128), (256, 257), (512, 32)])
def test_vector_quantization(dim, rows):
    torch.manual_seed(143)
    x = torch.randn(rows, 1, dim)
    centers = torch.randn(1, dim // 4, 256, 4).half()
    centers[:, 0].zero_()
    matrix = torch.eye(dim).unsqueeze(0)
    codes, rms = encode_vector(x.npu(), matrix.npu(), centers.npu())
    if rows == 0:
        assert codes.numel() == rms.numel() == 0
        return
    exact_scale = x.square().mean(-1).sqrt().clamp_min(1e-8)
    normalized = (x / exact_scale[..., None]).reshape(rows, 1, dim // 4, 1, 4)
    dists = (normalized - centers.float()).square().sum(-1)
    torch.testing.assert_close(rms.cpu(), exact_scale, atol=2e-6, rtol=2e-6)
    nearest = dists.topk(2, dim=-1, largest=False)
    unique = nearest.values[..., 1] - nearest.values[..., 0] > 1e-4
    assert torch.equal(codes.cpu().long()[unique], nearest.indices[..., 0][unique])
    selected = dists.gather(-1, codes.cpu().long().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(selected, dists.amin(-1), atol=5e-6, rtol=2e-5)
    assert not codes.cpu()[..., 0].any()
    plane = torch.zeros(3, 1, dim // 4, 128, device="npu", dtype=torch.uint8)
    scales = torch.zeros(3, 1, 1, 128, device="npu", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="npu")
    write_vector(plane, scales, slots, codes, rms, 0)
    decoded = read_vector(plane, scales, torch.arange(3, dtype=torch.int32, device="npu"), centers.npu(), 0, 0, rows)
    ref = centers[0, torch.arange(dim // 4), codes.cpu().long()].reshape(rows, 1, dim)
    torch.testing.assert_close(decoded.cpu(), (ref.float() * rms.cpu().bfloat16().float()[..., None]).bfloat16())


def test_prefill_permuted_partial_pages_and_padding():
    torch.manual_seed(74)
    # A non-zero base address and a gap at the end of every physical page.
    plane = torch.randint(0, 256, (4, 2 * 64 * 128 + 32), device="npu", dtype=torch.uint8)[:, 16:-16].view(
        4, 2, 64, 128
    )
    rms = torch.rand(4, 2, 3, 128, device="npu", dtype=torch.bfloat16)
    table = torch.tensor([3, 1, 0, 2], device="npu", dtype=torch.int32)
    centers = torch.randn(2, 64, 256, 4, device="npu", dtype=torch.float16)
    for start, stop in ((0, 1), (0, 127), (0, 128), (128, 387), (15, 257)):
        expected = read_vector(plane, rms, table, centers, 1, start, stop)
        out = read_history(plane, rms, table, centers, 1, start, stop)
        assert out.is_contiguous()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_prefill_merge_partial_tile_and_empty_rows():
    torch.manual_seed(1)
    a = torch.randn(1, 3, 31, 256, device="npu")
    b = torch.randn_like(a).bfloat16()
    la = torch.randn(1, 3, 31, device="npu")
    lb = torch.randn_like(la)
    la[:, 0, :] = -torch.inf
    lb[:, :, 0] = -torch.inf
    actual = merge_history(a, la, b, lb)
    # Reconstruct the normalized segment weights independently, including
    # a row where both inputs are padding.
    logits = torch.stack((la, lb))
    weights = logits.softmax(0).nan_to_num()
    expected = (a * weights[0, ..., None] + b.float() * weights[1, ..., None], logits.logsumexp(0))
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_prefill_grouped_transform_and_mean():
    torch.manual_seed(37)
    x = torch.randn(131, 2, 6, 256).bfloat16()
    matrix = torch.randn(2, 256, 256).bfloat16().float() / 16
    mean = torch.randn(2, 256) / 16
    y, bias = transform(x.npu(), matrix.npu(), correction=mean.npu(), transpose=True)
    expected = torch.einsum("thgd,hkd->thgk", x.float(), matrix)
    torch.testing.assert_close(y.cpu(), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bias.cpu(), (x.float() * mean[None, :, None]).sum(-1), atol=1e-5, rtol=1e-5)
