# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    ("batch", "query_rows", "kv_rows", "kv_lengths"),
    [
        pytest.param(1, 512, 4096, None, id="prefill"),
        pytest.param(4, 1, 2048, [2048, 769, 65, 1], id="decode"),
    ],
)
@torch.inference_mode()
def test_hy4_qsfa_matches_fp32_reference(batch, query_rows, kv_rows, kv_lengths):
    assert enable_custom_op(), "The A5 custom operator library must be loaded"
    rng = torch.Generator().manual_seed(1024)
    heads, latent_dim, rope_dim, top_k = 32, 512, 64, 2048
    head_dim = latent_dim + rope_dim
    scale = head_dim**-0.5

    query = (torch.randn(batch, query_rows, heads, head_dim, generator=rng) * 0.5).bfloat16()
    payload = (torch.randn(batch, kv_rows, latent_dim, generator=rng) * 0.5).to(torch.float8_e4m3fn)
    rope = (torch.randn(batch, kv_rows, rope_dim, generator=rng) * 0.5).bfloat16()
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0]).expand(batch, kv_rows, 4).contiguous()
    kv = pack_c8_components(payload, rope, scales).reshape(batch, kv_rows, 1, C8_ROW_BYTES)
    sinks = torch.linspace(-3.0, 6.0, heads)

    indices = torch.randint(kv_rows, (batch, query_rows, top_k), generator=rng, dtype=torch.int32)
    # Keep both live and masked entries in the middle of tiles, including a repeated live entry.
    indices[..., :2] = 0
    indices[..., 7::17] = -1
    indices[..., 11::37] = kv_rows
    indices[-1, -1] = -1
    lengths = torch.tensor(kv_lengths, dtype=torch.int32) if kv_lengths is not None else None

    actual = torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
        query.npu(),
        kv.npu().view(torch.float8_e4m3fn),
        indices.unsqueeze(2).npu(),
        sinks.npu(),
        scale,
        lengths.npu() if lengths is not None else None,
    ).cpu()

    visible = lengths[:, None, None] if lengths is not None else kv_rows
    valid = (indices >= 0) & (indices < visible)
    assert actual.dtype == torch.bfloat16
    assert torch.count_nonzero(actual[~valid.any(dim=-1)]).item() == 0
    value = payload.float() * scales.repeat_interleave(128, dim=-1)
    key = torch.cat((value, rope.float()), dim=-1)
    # Limit the FP32 reference's memory on the long Prefill case.
    for start in range(0, query_rows, 32):
        rows = slice(start, start + 32)
        expected = _reference(query[:, rows], key, value, indices[:, rows], valid[:, rows], sinks, scale)
        torch.testing.assert_close(actual[:, rows].float(), expected, atol=2e-3, rtol=2e-2)


def _reference(query, key, value, indices, valid, sinks, scale):
    batch, rows, heads, _ = query.shape
    positions = indices.masked_fill(~valid, 0).long()
    positions = positions[:, :, None, :].expand(-1, -1, heads, -1)
    scores = query.flatten(1, 2).float() @ key.transpose(-1, -2)
    scores = scores.view(batch, rows, heads, -1).mul_(scale)
    selected = scores.gather(-1, positions).masked_fill_(~valid[:, :, None, :], -torch.inf)
    sink_logits = sinks.view(1, 1, heads, 1).expand(batch, rows, -1, -1)
    weights = torch.cat((selected, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    # Scatter-add preserves the weight of every occurrence of a repeated index.
    dense_weights = torch.zeros_like(scores).scatter_add_(-1, positions, weights)
    return (dense_weights.flatten(1, 2) @ value).view(batch, rows, heads, -1)
