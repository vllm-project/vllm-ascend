# SPDX-License-Identifier: Apache-2.0
"""CPU checks for managed INT8 pages and query scale propagation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.step5 import model
from vllm_ascend.models.step5.summary_cache import bind_int8_summary_cache


def test_strided_pages_keep_data_and_scale_in_the_same_backing():
    raw = torch.full((3 * 8192 + 32,), 91, dtype=torch.uint8)
    pages = torch.as_strided(raw, (3, 1, 16, 288), (8192, 4608, 288, 1), storage_offset=32)
    cache = bind_int8_summary_cache(pages)
    assert cache.mean.shape == (3, 16, 256)
    assert cache.scale.shape == (3, 16, 1)
    assert cache.mean.stride() == (8192, 288, 1)
    assert cache.scale.stride() == (4096, 144, 1)
    cache.mean[1, 7].fill_(-127)
    cache.scale[1, 7].fill_(0.125)
    assert torch.equal(pages[1, 0, 7, :256], torch.full((256,), 129, dtype=torch.uint8))
    assert pages[1, 0, 7, 256:258].view(torch.float16).item() == 0.125
    assert torch.all(pages[1, 0, 7, 258:] == 91)
    assert torch.all(pages[1, 0, 6] == 91)
    assert torch.all(pages[0] == 91)
    assert torch.all(raw[:32] == 91)


def test_whole_page_copy_and_recycle_include_scale():
    pages = torch.zeros((3, 1, 16, 288), dtype=torch.uint8)
    cache = bind_int8_summary_cache(pages)
    cache.mean[0].fill_(17)
    cache.scale[0].fill_(0.25)
    pages[1].copy_(pages[0])
    torch.testing.assert_close(cache.mean[1], cache.mean[0], rtol=0, atol=0)
    torch.testing.assert_close(cache.scale[1], cache.scale[0], rtol=0, atol=0)
    pages[0].zero_()
    assert torch.all(cache.mean[0] == 0) and torch.all(cache.scale[0] == 0)
    assert torch.all(cache.mean[1] == 17) and torch.all(cache.scale[1] == 0.25)


@pytest.mark.parametrize("kind", ["dtype", "width", "row_stride", "page_stride", "overlap", "offset"])
def test_reject_unsafe_summary_backing(kind):
    raw = torch.zeros(20000, dtype=torch.uint8)
    pages = raw[:9216].view(2, 1, 16, 288)
    if kind == "dtype":
        pages = pages.to(torch.int8)
    elif kind == "width":
        pages = pages[..., :256]
    elif kind == "row_stride":
        pages = torch.as_strided(raw, (2, 1, 16, 288), (6000, 4800, 300, 1))
    elif kind == "page_stride":
        pages = torch.as_strided(raw, (2, 1, 16, 288), (4609, 4608, 288, 1))
    elif kind == "overlap":
        pages = torch.as_strided(raw, (2, 1, 16, 288), (4576, 4608, 288, 1))
    else:
        pages = torch.as_strided(raw, (2, 1, 16, 288), (4608, 4608, 288, 1), storage_offset=1)
    with pytest.raises((TypeError, ValueError)):
        bind_int8_summary_cache(pages)


@pytest.mark.parametrize("dtype", ["int8", "fp8"])
def test_model_folds_query_scale_once_without_moving_signed_weights_before_relu(monkeypatch, dtype):
    q = torch.zeros((2, 512), dtype=torch.bfloat16)
    k = torch.zeros((2, 256), dtype=torch.bfloat16)
    z = torch.zeros_like(k)
    scale = torch.tensor([[0.125, 0.5], [0.25, 1.0]], dtype=torch.float16)
    fused = Mock(return_value=(q, k, z))
    quant = Mock(return_value=(q.view(2, 2, 256).to(torch.int8), scale))
    monkeypatch.setattr(model, "get_current_hardware_profile", lambda: SimpleNamespace(step5_indexer_dtype=dtype))
    monkeypatch.setattr(model, "fused_indexer_qkz_norm_rope", fused)
    monkeypatch.setattr(model, "quantize_step5_indexer_query", quant)
    raw_weights = torch.tensor([[-2.0, 3.0], [5.0, -7.0]], dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.ones(256), bias=torch.zeros(256), variance_epsilon=1e-6, zero_centered=True)
    obj = SimpleNamespace(
        sparse_config=SimpleNamespace(proxy_dim=256),
        num_kv_heads=1,
        sparse_indexer_w=lambda _: (raw_weights, None),
        sparse_indexer_q_norm=norm,
        sparse_indexer_k_norm=norm,
        sparse_indexer_rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros((2, 32)), rotary_dim=32),
    )
    out_q, out_k, out_z, weights = model.AscendStep5DSAAttention._finish_indexer(
        obj, torch.arange(2), torch.zeros((2, 4)), q, k, z
    )
    expected = raw_weights.float().view(2, 1, 2) * (2**-0.5)
    if dtype == "int8":
        expected = expected * scale.float().view(2, 1, 2)
        assert out_q.dtype == torch.int8
        quant.assert_called_once()
        assert fused.call_args.kwargs["q_output_dtype"] == torch.bfloat16
    else:
        quant.assert_not_called()
        assert fused.call_args.kwargs["q_output_dtype"] == torch.float8_e4m3fn
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
    assert weights[0, 0, 0] < 0 and weights[1, 0, 1] < 0
    assert out_k.dtype == out_z.dtype == torch.bfloat16
