# SPDX-License-Identifier: Apache-2.0
"""Packed QSA indexer pages and the native 950 MXFP4 argument contract."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.models.qwen4_exp import test_lightning_indexer_v2 as liv2
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAKVCacheFormat,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import make_qsa_indexer_views

selector = liv2.selector


@pytest.mark.parametrize(
    "indexer_recipe,expected",
    [
        (None, QSAIndexerFormat.BF16),
        ("QK_FP8_DYNAMIC", QSAIndexerFormat.FP8_E4M3),
        ("QK_MXFP4_DYNAMIC", QSAIndexerFormat.MXFP4),
    ],
)
def test_c4_layer_resolves_independent_indexer_recipe(indexer_recipe, expected):
    prefix = "model.language_model.layers.4.self_attn"
    checkpoint = "model.layers.4.self_attn"
    description = {f"{checkpoint}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"}
    if indexer_recipe is not None:
        description[f"{checkpoint}.indexer.quant_type"] = indexer_recipe
    config = SimpleNamespace(quant_description=description)
    main = resolve_qsa_kv_cache_format(config, prefix, effective_cache_dtype="mxfp4")
    assert main is QSAKVCacheFormat.MXFP4_C4
    assert resolve_qsa_indexer_format(config, prefix, main_format=main) is expected

    skipped = resolve_qsa_kv_cache_format(config, checkpoint, effective_cache_dtype="auto")
    assert skipped is QSAKVCacheFormat.BF16
    assert resolve_qsa_indexer_format(config, checkpoint, main_format=skipped) is QSAIndexerFormat.BF16


@pytest.fixture
def mxfp4_quant(selector, monkeypatch):
    def quantize(rows):
        assert rows.shape[-1] == 128
        return (
            torch.empty(*rows.shape[:-1], 64, dtype=torch.uint8),
            torch.empty(*rows.shape[:-1], 2, 2, dtype=torch.float8_e8m0fnu),
        )

    quantizer = Mock(side_effect=quantize)
    monkeypatch.setattr(selector[0], "quantize_qsa_mxfp4", quantizer)
    return quantizer


@pytest.mark.parametrize("offset,stride", [(1, 32 * 68), (0, 32 * 68 + 1)])
def test_mxfp4_packet_requires_e8m0_pair_alignment(selector, offset, stride):
    module, *_ = selector
    packet = torch.as_strided(
        torch.empty(3 * stride + 2, dtype=torch.uint8), (3, 32, 1, 68), (stride, 68, 68, 1), storage_offset=offset
    )
    with pytest.raises(ValueError, match="2-byte aligned"):
        module.indexer_cache_views(packet)


@pytest.mark.parametrize("layout,prepared", [("packed", False), ("planar", True)])
def test_mxfp4_selector_and_matching_metadata(selector, mxfp4_quant, prepared, layout):
    module, bindings, _, _ = selector
    inputs = liv2._inputs()
    if layout == "packed":
        inputs["compressed_key_cache"] = torch.empty(6, 32, 1, 68, dtype=torch.uint8)[::2]
    else:
        slab = torch.empty(3 * 32 * 68, dtype=torch.uint8)
        spec = SimpleNamespace(head_size=68, num_kv_heads=1)
        keys, scales = make_qsa_indexer_views(slab, spec, 3, 32, 0)
        assert keys.stride() == (2048, 64, 64, 1)
        assert scales.stride() == (128, 4, 4, 2, 1)
        assert scales.storage_offset() == 3 * 2048
        inputs["compressed_key_cache"] = keys, scales
    metadata = inputs["attn_metadata"]
    metadata.qsa_quant_lightning_v2_metadata = torch.full((1024,), 1)
    if prepared:
        metadata.qsa_mxfp4_lightning_v2_metadata = torch.full((1024,), 5)
    assert module.qsa_select_paged_tokens_lightning_v2(**inputs, indexer_format=QSAIndexerFormat.MXFP4) is inputs["out"]
    mxfp4_quant.assert_called_once()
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


@pytest.mark.parametrize("dense", [True, False])
def test_mxfp4_read64_keeps_original_writer_views_and_falls_back_for_strided_cache(selector, mxfp4_quant, dense):
    module, bindings, _, _ = selector
    inputs = liv2._inputs()
    key_storage = torch.empty(8 if dense else 16, 32, 1, 64, dtype=torch.uint8)
    scale_storage = torch.empty(key_storage.shape[0], 32, 1, 2, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    keys = key_storage if dense else key_storage[::2]
    scales = scale_storage if dense else scale_storage[::2]
    inputs["compressed_key_cache"] = keys, scales
    metadata = inputs["attn_metadata"]
    read_table = torch.tensor([[1, 0], [0, 1], [3, 2]], dtype=torch.int32)

    module.qsa_select_paged_tokens_lightning_v2(**inputs, read_block_table=read_table)
    args, kwargs = bindings.quant_lightning_indexer_v2.call_args
    assert kwargs["quant_mode"] == 5
    assert args[1].data_ptr() == keys.data_ptr() and args[4].data_ptr() == scales.data_ptr()
    if dense:
        assert args[1].shape == (4, 64, 1, 64) and args[4].shape == (4, 64, 1, 2, 2)
        torch.testing.assert_close(kwargs["block_table"], read_table)
    else:
        assert args[1] is keys and args[4] is scales
        torch.testing.assert_close(kwargs["block_table"], metadata.block_table)
    assert keys.shape == (8, 32, 1, 64) and scales.shape == (8, 32, 1, 2, 2)
