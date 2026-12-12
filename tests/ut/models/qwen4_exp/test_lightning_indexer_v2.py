# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for padded request bounds and the QSA/Liv2 buffer contract."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAKVCacheFormat,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import make_qsa_indexer_views


@pytest.fixture
def selector(monkeypatch):
    # Only device kernels and the external stride utility are replaced.
    upstream = ModuleType("cann_ops_transformer")
    bindings = SimpleNamespace(
        lightning_indexer_v2_metadata=Mock(return_value=torch.empty(1024, dtype=torch.int32)),
        lightning_indexer_v2=Mock(
            side_effect=lambda q, k, w, topk, **kwargs: (
                torch.zeros(q.shape[0], 1, topk, dtype=torch.int32),
                torch.empty(0),
            )
        ),
        quant_lightning_indexer_v2_metadata=Mock(return_value=torch.empty(1024, dtype=torch.int32)),
        quant_lightning_indexer_v2=Mock(
            side_effect=lambda q, k, w, qs, ks, topk, **kwargs: (
                torch.zeros(q.shape[0], 1, topk, dtype=torch.int32),
                torch.empty(0),
            )
        ),
    )
    for name, op in (
        ("lightning_indexer_metadata", bindings.lightning_indexer_v2_metadata),
        ("lightning_indexer", bindings.lightning_indexer_v2),
        ("quant_lightning_indexer_metadata", bindings.quant_lightning_indexer_v2_metadata),
        ("quant_lightning_indexer", bindings.quant_lightning_indexer_v2),
    ):
        monkeypatch.setattr(torch.ops.cann_ops_transformer, name, op, raising=False)

    def fake_pack(groups, positions, lengths, mapping, ratio, topk, out):
        # Check buffer wiring; real packing arithmetic is covered on NPU.
        out.fill_(-1)
        out[positions >= 0] = 7

    packing = ModuleType("vllm_ascend.ops.triton.qwen4_exp.qsa")
    packing.__dict__.update(pack_qsa_group_indices_npu=Mock(side_effect=fake_pack), quantize_qsa_indexer_rows=Mock())
    utilities = ModuleType("vllm.utils.torch_utils")
    utilities.__dict__.update(canonicalize_singleton_dim_strides=Mock(side_effect=lambda tensor: tensor))
    preparation = ModuleType("vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare")

    def reference_prepare(query, lengths, starts, ratio):
        # CPU oracle for the device boundary, not execution of the Triton kernel.
        weight = torch.tensor(1 / 128**0.5, dtype=torch.bfloat16).float()
        return (
            weight.expand(query.shape[:2]).clone(),
            starts[: lengths.numel() + 1].clamp_max(query.shape[0]),
            lengths.floor_divide(ratio),
            lengths.remainder(ratio),
        )

    preparation.__dict__.update(prepare_qsa_lightning_v2_inputs=Mock(side_effect=reference_prepare))

    def quantize(rows):
        assert rows.shape[-1] == 128
        return (
            torch.empty(*rows.shape[:-1], 64, dtype=torch.uint8),
            torch.empty(*rows.shape[:-1], 2, 2, dtype=torch.float8_e8m0fnu),
        )

    quantization = ModuleType("vllm_ascend.ops.triton.qwen4_exp.mxfp4")
    quantization.quantize_qsa_mxfp4 = Mock(side_effect=quantize)
    quantization.store_mxfp4_indexer_keys = Mock()
    for module in (upstream, packing, utilities, preparation, quantization):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/lightning_indexer.py"
    spec = importlib.util.spec_from_file_location("vllm_ascend.models.qwen4_exp.qsa_liv2_contract", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, bindings, packing, utilities


def _inputs():
    return dict(
        query=torch.empty(6, 4, 128, dtype=torch.bfloat16),
        compressed_key_cache=torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)[::2],
        attn_metadata=SimpleNamespace(
            block_table=torch.arange(12, dtype=torch.int32).reshape(3, 4),
            token_to_req=torch.tensor([0, 0, 1, 1, 2, 2]),
            logical_positions=torch.tensor([31, 32, 32, 33, -1, -1]),
            seq_lens=torch.tensor([33, 34, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
            num_actual_tokens=6,
        ),
        token_topk=2048,
        compress_ratio=4,
        out=torch.full((6, 2051), 99, dtype=torch.int32),
    )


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


@pytest.mark.parametrize("offset,stride", [(1, 32 * 68), (0, 32 * 68 + 1)])
def test_mxfp4_packet_requires_e8m0_pair_alignment(selector, offset, stride):
    module, *_ = selector
    packet = torch.as_strided(
        torch.empty(3 * stride + 2, dtype=torch.uint8), (3, 32, 1, 68), (stride, 68, 68, 1), storage_offset=offset
    )
    with pytest.raises(ValueError, match="2-byte aligned"):
        module.indexer_cache_views(packet)


def _indexer_planes(pages, width):
    slab = torch.empty(pages * 32 * width, dtype=torch.uint8)
    spec = SimpleNamespace(head_size=width, num_kv_heads=1)
    return make_qsa_indexer_views(slab, spec, pages, 32, 0)


@pytest.mark.parametrize("planar", [False, True])
def test_fp8_selector_keeps_per_token_fp32_scales(selector, planar):
    module, bindings, _, _ = selector
    inputs = _inputs()
    inputs["query"].fill_(2)
    inputs["compressed_key_cache"] = (
        _indexer_planes(3, 132) if planar else torch.empty(3, 32, 1, 132, dtype=torch.uint8)
    )
    inputs["attn_metadata"].qsa_mxfp4_lightning_v2_metadata = torch.full((1024,), 5)
    module.qsa_select_paged_tokens_lightning_v2(**inputs, indexer_format=QSAIndexerFormat.FP8_E4M3)
    args, kwargs = bindings.quant_lightning_indexer_v2.call_args
    assert args[0].dtype == args[1].dtype == torch.float8_e4m3fn
    assert args[3].dtype == args[4].dtype == torch.float32
    assert args[3].shape == (6, 4) and args[4].shape == (3, 32, 1)
    torch.testing.assert_close(args[0].float() * args[3].unsqueeze(-1), inputs["query"].float())
    assert kwargs["quant_mode"] == bindings.quant_lightning_indexer_v2_metadata.call_args.kwargs["quant_mode"] == 1
    assert kwargs["metadata"] is bindings.quant_lightning_indexer_v2_metadata.return_value


@pytest.mark.parametrize("planar", [False, True])
def test_mxfp4_selector_and_matching_metadata(selector, planar):
    module, bindings, _, _ = selector
    inputs = _inputs()
    metadata = inputs["attn_metadata"]
    metadata.qsa_quant_lightning_v2_metadata = torch.full((1024,), 1)
    if planar:
        keys, scales = _indexer_planes(3, 68)
        assert keys.stride() == (2048, 64, 64, 1)
        assert scales.stride() == (128, 4, 4, 2, 1)
        assert scales.storage_offset() == 3 * 2048
        inputs["compressed_key_cache"] = keys, scales
        metadata.qsa_mxfp4_lightning_v2_metadata = torch.full((1024,), 5)
    else:
        inputs["compressed_key_cache"] = torch.empty(6, 32, 1, 68, dtype=torch.uint8)[::2]
    assert module.qsa_select_paged_tokens_lightning_v2(**inputs, indexer_format=QSAIndexerFormat.MXFP4) is inputs["out"]
    module.quantize_qsa_mxfp4.assert_called_once_with(inputs["query"])
    args, kwargs = bindings.quant_lightning_indexer_v2.call_args
    assert kwargs["quant_mode"] == 5
    assert args[0].shape == (6, 4, 64) and args[0].dtype == torch.uint8
    assert args[1].shape == (3, 32, 1, 64) and args[1].dtype == torch.uint8
    assert args[2].dtype == torch.float32
    assert args[3].shape == (6, 4, 2, 2) and args[3].dtype == torch.float8_e8m0fnu
    assert args[4].shape == (3, 32, 1, 2, 2) and args[4].dtype == torch.float8_e8m0fnu
    if planar:
        bindings.quant_lightning_indexer_v2_metadata.assert_not_called()
        assert kwargs["metadata"] is metadata.qsa_mxfp4_lightning_v2_metadata
    else:
        metadata_args, metadata_kwargs = bindings.quant_lightning_indexer_v2_metadata.call_args
        assert metadata_args == (4, 1, 128, 512) and metadata_kwargs["quant_mode"] == 5
        assert kwargs["metadata"] is bindings.quant_lightning_indexer_v2_metadata.return_value


@pytest.mark.parametrize("stride", [1, 2], ids=["dense", "strided"])
def test_mxfp4_read64_keeps_original_writer_views_and_falls_back_for_strided_cache(selector, stride):
    module, bindings, _, _ = selector
    inputs = _inputs()
    keys, scales = (plane[::stride] for plane in _indexer_planes(8 * stride, 68))
    inputs["compressed_key_cache"] = keys, scales
    metadata = inputs["attn_metadata"]
    read_table = torch.tensor([[1, 0], [0, 1], [3, 2]], dtype=torch.int32)

    module.qsa_select_paged_tokens_lightning_v2(**inputs, read_block_table=read_table)
    args, kwargs = bindings.quant_lightning_indexer_v2.call_args
    assert kwargs["quant_mode"] == 5
    assert args[1].data_ptr() == keys.data_ptr() and args[4].data_ptr() == scales.data_ptr()
    if stride == 1:
        assert args[1].shape == (4, 64, 1, 64) and args[4].shape == (4, 64, 1, 2, 2)
        torch.testing.assert_close(kwargs["block_table"], read_table)
    else:
        assert args[1] is keys and args[4] is scales
        torch.testing.assert_close(kwargs["block_table"], metadata.block_table)
    assert keys.shape == (8, 32, 1, 64) and scales.shape == (8, 32, 1, 2, 2)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "rows,starts,expected_starts",
    [
        (4, [0, 2, 4, 6], [0, 2, 4, 4]),
        (6, [0, 2, 4, 6], [0, 2, 4, 6]),
        (6, [0, 2, 4, 4], [0, 2, 4, 4]),
    ],
    ids=["trimmed-query", "dummy-query-zero-key", "repeated-terminal"],
)
def test_padded_bounds_preserve_output_and_metadata(selector, monkeypatch, rows, starts, expected_starts, prepared):
    module, bindings, packing, utilities = selector
    inputs = _inputs()
    inputs["query"] = inputs["query"][:rows]
    inputs["attn_metadata"].query_start_loc = torch.tensor(starts, dtype=torch.int32)
    if prepared:
        from tests.ut.models.qwen4_exp.test_input_adapter import (
            AscendQwen4ExpQSAAttention,
            _load_adapter,
        )

        adapter_cls, _ = _load_adapter(monkeypatch)
        monkeypatch.setattr(
            torch.ops.cann_ops_transformer, "lightning_indexer_metadata", bindings.lightning_indexer_v2_metadata
        )
        layer = AscendQwen4ExpQSAAttention()
        adapter = adapter_cls([layer])
        inputs["attn_metadata"].num_actual_tokens = rows
        adapter._prepare_lightning(layer, inputs["attn_metadata"], prepared_this_step={})
    result = module.qsa_select_paged_tokens_lightning_v2(**inputs)
    assert result is inputs["out"]
    assert torch.all(result[:4, :515] == 7)
    assert torch.all(result[:4, 515:] == -1)
    assert torch.all(result[4:] == -1)
    bindings.lightning_indexer_v2_metadata.assert_called_once()
    metadata = (
        inputs["attn_metadata"].qsa_lightning_v2_metadata
        if prepared
        else bindings.lightning_indexer_v2_metadata.return_value
    )
    metadata_kwargs = bindings.lightning_indexer_v2_metadata.call_args.kwargs
    assert metadata_kwargs["batch_size"] == 3
    bindings.lightning_indexer_v2.assert_called_once()
    args, kwargs = bindings.lightning_indexer_v2.call_args
    assert args[0] is inputs["query"]
    assert args[1] is inputs["compressed_key_cache"]
    assert not args[1].is_contiguous()
    assert args[2].dtype == torch.float32
    expected_weight = torch.tensor(1 / 128**0.5, dtype=torch.bfloat16).float()
    torch.testing.assert_close(args[2], expected_weight.expand(rows, 4))
    assert args[3] == 512
    assert kwargs["metadata"] is metadata
    assert kwargs["block_table"].shape == (3, 4)
    assert kwargs["block_table"].data_ptr() == inputs["attn_metadata"].block_table.data_ptr()
    for name in ("cu_seqlens_q", "seqused_k", "cmp_residual_k"):
        torch.testing.assert_close(metadata_kwargs[name], kwargs[name])
    torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor(expected_starts, dtype=torch.int32))
    torch.testing.assert_close(inputs["attn_metadata"].query_start_loc, torch.tensor(starts, dtype=torch.int32))
    torch.testing.assert_close(kwargs["seqused_k"], torch.tensor([8, 8, 0], dtype=torch.int32))
    torch.testing.assert_close(kwargs["cmp_residual_k"], torch.tensor([1, 2, 0], dtype=torch.int32))
    assert (kwargs["layout_q"], kwargs["layout_k"], kwargs["mask_mode"], kwargs["cmp_ratio"]) == (
        "TND",
        "PA_BBND",
        3,
        4,
    )
    utilities.canonicalize_singleton_dim_strides.assert_called_once()
    module.prepare_qsa_lightning_v2_inputs.assert_called_once()
    packing.pack_qsa_group_indices_npu.assert_called_once()


def test_empty_query_clears_output_without_launch(selector):
    module, bindings, packing, _ = selector
    inputs = _inputs()
    inputs["query"] = inputs["query"][:0]
    result = module.qsa_select_paged_tokens_lightning_v2(**inputs)
    assert result is inputs["out"]
    assert torch.all(result == -1)
    bindings.lightning_indexer_v2.assert_not_called()
    bindings.lightning_indexer_v2_metadata.assert_not_called()
    packing.pack_qsa_group_indices_npu.assert_not_called()
    module.prepare_qsa_lightning_v2_inputs.assert_not_called()


def test_further_trimmed_query_regenerates_prepared_schedule(selector):
    module, bindings, _, _ = selector
    inputs = _inputs()
    inputs["attn_metadata"].qsa_lightning_v2_metadata = torch.empty(1024, dtype=torch.int32)
    inputs["query"] = inputs["query"][:4]
    module.qsa_select_paged_tokens_lightning_v2(**inputs)
    bindings.lightning_indexer_v2_metadata.assert_called_once()
    assert (
        bindings.lightning_indexer_v2.call_args.kwargs["metadata"]
        is bindings.lightning_indexer_v2_metadata.return_value
    )
    torch.testing.assert_close(
        bindings.lightning_indexer_v2_metadata.call_args.kwargs["cu_seqlens_q"],
        torch.tensor([0, 2, 4, 4], dtype=torch.int32),
    )
