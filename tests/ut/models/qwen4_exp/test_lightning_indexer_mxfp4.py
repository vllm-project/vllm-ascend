# SPDX-License-Identifier: Apache-2.0
"""Packed QSA indexer pages and the native 950 MXFP4 argument contract."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.models.qwen4_exp import test_lightning_indexer_v2 as liv2

selector = liv2.selector


@pytest.fixture
def native_quant(monkeypatch):
    def quantize(rows, *, dst_type, scale_alg, round_mode):
        assert rows.ndim == 2 and rows.shape[1] == 128 and rows.is_contiguous()
        assert dst_type == torch_npu.float4_e2m1fn_x2
        assert scale_alg == 0 and round_mode == "rint"
        size = rows.shape[0]
        keys = torch.arange(size * 64).to(torch.uint8).view(size, 64)
        scales = torch.arange(size * 4).to(torch.uint8).view(size, 2, 2)
        return keys, scales

    torch_npu = SimpleNamespace(float4_e2m1fn_x2=object(), npu_dynamic_mx_quant=Mock(side_effect=quantize))
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    return torch_npu.npu_dynamic_mx_quant


def _packet():
    # A gap between physical pages and an aligned, nonzero storage offset.
    page_stride = 32 * 96
    storage = torch.full((3 * page_stride + 2,), 255, dtype=torch.uint8)
    packet = torch.as_strided(storage, (3, 32, 1, 68), (page_stride, 68, 68, 1), storage_offset=2)
    return storage, packet


def test_store_mxfp4_keys_and_group_scales(selector, native_quant, monkeypatch):
    module, _, packing, _ = selector
    storage, packet = _packet()
    slots = torch.tensor([1, 33, -1])

    def store(cache, indices, rows):
        assert cache.dtype == torch.uint8 and cache.ndim == 4
        live = indices >= 0
        page, offset = indices[live] // 32, indices[live] % 32
        cache[page, offset] = rows[live]

    monkeypatch.setattr(packing, "qsa_store_cache_rows", store, raising=False)
    module.store_quantized_indexer_rows(packet, slots, torch.empty((3, 1, 128), dtype=torch.bfloat16))
    native_quant.assert_called_once()
    keys, scales = module.indexer_cache_views(packet)
    assert keys.shape == (3, 32, 1, 64) and keys.stride() == (32 * 96, 64, 64, 1)
    assert scales.shape == (3, 32, 1, 2, 2) and scales.stride() == (32 * 96, 4, 4, 2, 1)
    assert scales.dtype == torch.float8_e8m0fnu
    # Check the physical bytes independently of indexer_cache_views().
    expected = torch.full_like(storage, 255)
    for page in (0, 1):
        base = 2 + page * 32 * 96
        expected[base + 64 : base + 128] = torch.arange(page * 64, (page + 1) * 64, dtype=torch.uint8)
        expected[base + 32 * 64 + 4 : base + 32 * 64 + 8] = torch.arange(page * 4, (page + 1) * 4, dtype=torch.uint8)
    torch.testing.assert_close(storage, expected)


@pytest.mark.parametrize("offset,stride", [(1, 32 * 68), (0, 32 * 68 + 1)])
def test_mxfp4_packet_requires_e8m0_pair_alignment(selector, offset, stride):
    module, *_ = selector
    packet = torch.as_strided(
        torch.empty(3 * stride + 2, dtype=torch.uint8), (3, 32, 1, 68), (stride, 68, 68, 1), storage_offset=offset
    )
    with pytest.raises(ValueError, match="2-byte aligned"):
        module.indexer_cache_views(packet)


@pytest.mark.parametrize("prepared", [False, True])
def test_mxfp4_selector_and_matching_metadata(selector, native_quant, prepared):
    module, bindings, _, _ = selector
    inputs = liv2._inputs()
    _, inputs["compressed_key_cache"] = _packet()
    metadata = inputs["attn_metadata"]
    metadata.qsa_quant_lightning_v2_metadata = torch.full((1024,), 1)
    if prepared:
        metadata.qsa_mxfp4_lightning_v2_metadata = torch.full((1024,), 5)
    assert module.qsa_select_paged_tokens_lightning_v2(**inputs) is inputs["out"]
    native_quant.assert_called_once()
    args, kwargs = bindings.quant_lightning_indexer_v2.call_args
    assert kwargs["quant_mode"] == 5
    assert args[0].shape == (6, 4, 64) and args[0].dtype == torch.uint8
    assert args[1].shape == (3, 32, 1, 64) and args[1].dtype == torch.uint8
    assert args[2].dtype == torch.float32
    assert args[3].shape == (6, 4, 2, 2) and args[3].dtype == torch.float8_e8m0fnu
    assert args[4].shape == (3, 32, 1, 2, 2) and args[4].dtype == torch.float8_e8m0fnu
    if prepared:
        bindings.quant_lightning_indexer_v2_metadata.assert_not_called()
        assert kwargs["metadata"] is metadata.qsa_mxfp4_lightning_v2_metadata
    else:
        metadata_args, metadata_kwargs = bindings.quant_lightning_indexer_v2_metadata.call_args
        assert metadata_args == (4, 1, 128, 512) and metadata_kwargs["quant_mode"] == 5
        assert kwargs["metadata"] is bindings.quant_lightning_indexer_v2_metadata.return_value
