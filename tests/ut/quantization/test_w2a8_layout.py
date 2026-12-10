# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-preserving complete-FFN layout and resident-bank ownership checks."""
# ruff: noqa: F401, F811  # pytest fixtures are imported by name.

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.support.w2a8_loading_fixtures import (
    checkpoint_layer_spec,
    checkpoint_parameters,
    load_checkpoint_experts,
    modules,
)

_layout_spec = importlib.util.spec_from_file_location(
    "w2a8_layout_cpu", Path(__file__).resolve().parents[3] / "vllm_ascend/quantization/methods/w2a8/w2a8_layout.py"
)
_layout = importlib.util.module_from_spec(_layout_spec)
_layout_spec.loader.exec_module(_layout)
FP32_ONE_BITS = _layout.FP32_ONE_BITS
build_full_ffn_bank = _layout.build_full_ffn_bank
interleave_gate_up_blocks = _layout.interleave_gate_up_blocks
pack_mxfp4_zn = _layout.pack_mxfp4_zn
pack_precision_bitmap = _layout.pack_precision_bitmap
swiglu_variant_for_limit = _layout.swiglu_variant_for_limit
validate_full_ffn_geometry = _layout.validate_full_ffn_geometry


def literal_zn(row_packed):
    """Independent scalar indexing of the destination's adjacent-N nibbles."""
    rows, half_columns = row_packed.shape
    columns = half_columns * 2
    out = torch.empty((rows // 32, columns // 16, 16, 16), dtype=torch.uint8)
    for n in range(0, rows, 2):
        for k in range(columns):
            low = (int(row_packed[n, k // 2]) >> (4 * (k % 2))) & 15
            high = (int(row_packed[n + 1, k // 2]) >> (4 * (k % 2))) & 15
            out[n // 32, k // 16, k % 16, (n % 32) // 2] = low | (high << 4)
    return out


@pytest.mark.parametrize("rows,columns", [(32, 16), (64, 64), (128, 128)])
def test_fp4_raw_zn_preserves_every_code_and_axis(rows, columns):
    weight = torch.randint(
        0, 256, (rows, columns // 2), generator=torch.Generator().manual_seed(183), dtype=torch.uint8
    )
    expected = literal_zn(weight)
    actual = pack_mxfp4_zn(weight)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Explicitly include E2M1 negative zero (0x8) as both low/high codes.
    negative_zero = torch.full_like(weight, 0x88)
    assert torch.equal(pack_mxfp4_zn(negative_zero), torch.full_like(actual, 0x88))


def test_interleaving_preserves_bytes_and_does_not_touch_source():
    natural = torch.arange(8 * 3 * 16 * 8).remainder(256).to(torch.uint8).reshape(8, 3, 16, 8)
    saved = natural.clone()
    out = interleave_gate_up_blocks(natural)
    torch.testing.assert_close(out, natural[[0, 4, 1, 5, 2, 6, 3, 7]], rtol=0, atol=0)
    assert out.data_ptr() != natural.data_ptr()
    torch.testing.assert_close(natural, saved, rtol=0, atol=0)


def mixed_source(modules, *, world=1, rank=0):
    spec = checkpoint_layer_spec(modules)
    # Local test model has all three supported pairs, with non-contiguous W2
    # typed slots: 22,24,44,22. Every EP rank may have a different composition.
    spec = replace(
        spec,
        quant_types={
            "gate_up": {0: "w2", 1: "w2", 2: "mxfp4", 3: "w2"},
            "down": {0: "w2", 1: "mxfp4", 2: "mxfp4", 3: "w2"},
        },
    )
    config = NS(num_experts=4, num_logical_experts=4, num_local_experts=4 // world, ep_size=world, ep_rank=rank)
    config.swiglu_limit = 10.0
    scheme, layer = checkpoint_parameters(modules, spec, config)
    load_checkpoint_experts(modules, scheme, layer)
    for name, parameter in layer.named_parameters():
        if parameter.dtype == torch.uint8:
            parameter.data.copy_(torch.arange(parameter.numel()).remainder(251).reshape_as(parameter).to(torch.uint8))
        else:
            rows = parameter.shape[-1]
            scales = torch.linspace(0.5, 2.0, parameter.numel()).reshape(-1, rows).view(torch.int32).to(torch.int64)
            parameter.data.copy_(scales)
    return scheme, layer


@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1), (4, 2)])
def test_postload_mixed_bank_preserves_weights_and_releases_old_storage(modules, world, rank):
    scheme, layer = mixed_source(modules, world=world, rank=rank)
    originals = {name: value.detach().clone() for name, value in layer.named_parameters()}
    factory = Mock(return_value=object())
    modules.stub("vllm_ascend.ops.fused_moe.w2a8", W2A8ExpertWeights=factory)
    scheme.process_weights_after_loading(layer)
    bank = layer.w2a8_full_ffn_bank
    global_ids = tuple(e for e in scheme.layer_spec.expert_ids if scheme.is_local_expert(e))
    assert bank["expert_ids"] == tuple(e - rank * 4 // world for e in global_ids)
    assert bank["swiglu_limit"] == 10.0
    assert not list(layer.parameters())
    assert all(not hasattr(layer, name) for name in originals)
    assert factory.call_args.kwargs["graph_enabled"] is False
    assert scheme.projection_anchor(layer, "w13") is bank["fields"]["gate_weight"]
    assert scheme.projection_anchor(layer, "w2") is bank["fields"]["down_weight"]
    for kind, prefix, native, shift in (("gate_up", "w13", "gate", 0), ("down", "w2", "down", 2)):
        rows, columns = scheme.layer_spec.specs[kind].rows, scheme.layer_spec.specs[kind].columns
        flags = []
        offset = 0
        table_offset = 0
        scale_row_offset = 0
        for slot, global_expert in enumerate(global_ids):
            quant_type = scheme.layer_spec.quant_types[kind][global_expert]
            flags.append(quant_type == "mxfp4")
            if quant_type == "w2":
                source_slot = scheme.parameter_experts[f"{prefix}_packed_indices"][global_expert]
                packed = originals[f"{prefix}_packed_indices"][source_slot]
                table = originals[f"{prefix}_codebooks"][source_slot]
                if kind == "gate_up":
                    order = [tile for pair in zip(range(rows // 64), range(rows // 64, rows // 32)) for tile in pair]
                    packed, table = packed[order], table[order]
                scales = (
                    originals[f"{prefix}_out_dim_scale"][source_slot].to(torch.int64).view(torch.uint8).reshape(8, rows)
                )
                actual_table = bank["fields"][f"{native}_table"][table_offset : table_offset + table.numel()]
                table_offset += table.numel()
                torch.testing.assert_close(actual_table, table.reshape(-1), rtol=0, atol=0)
            else:
                source_slot = scheme.parameter_experts[f"{prefix}_weight"][global_expert]
                packed = literal_zn(originals[f"{prefix}_weight"][source_slot])
                mxfp4_scale = originals[f"{prefix}_weight_scale"][source_slot]
                if kind == "gate_up":
                    order = [tile for pair in zip(range(rows // 64), range(rows // 64, rows // 32)) for tile in pair]
                    packed = packed[order]
                    mxfp4_scale = mxfp4_scale.reshape(rows // 32, 32, columns // 32)[order]
                scales = mxfp4_scale.reshape(-1, rows)
            first, last = offset, offset + packed.numel()
            offset = last
            actual = bank["fields"][f"{native}_weight"][first:last]
            torch.testing.assert_close(actual, packed.reshape(-1), rtol=0, atol=0)
            actual_scales = bank["fields"][f"{native}_row_scale"][scale_row_offset : scale_row_offset + scales.shape[0]]
            scale_row_offset += scales.shape[0]
            torch.testing.assert_close(actual_scales, scales, rtol=0, atol=0)
        if all(flags):
            assert bank["fields"][f"{native}_table"] is None
        else:
            assert table_offset == bank["fields"][f"{native}_table"].numel()
        assert scale_row_offset == bank["fields"][f"{native}_row_scale"].shape[0]
        assert bank[f"{native}_w4"].device.type == "cpu"
        assert bank[f"{native}_w4"].dtype == torch.uint32
        assert bank[f"{native}_w4"].tolist() == [sum(int(flag) << bit for bit, flag in enumerate(flags))]
    for name, value in bank["fields"].items():
        if value is not None:
            assert getattr(layer, f"w2a8_full_ffn_{name}") is value


@pytest.mark.parametrize("limit,variant", [(None, 0), (0.0, 0), (10.0, 1)])
def test_postload_uses_framework_layer_swiglu_limit(modules, limit, variant):
    scheme, layer = mixed_source(modules)
    # The packing input is the framework layer, even if model/config metadata
    # held a different value while the scheme was constructed.
    layer.swiglu_limit = limit
    modules.stub("vllm_ascend.ops.fused_moe.w2a8", W2A8ExpertWeights=Mock())
    scheme.process_weights_after_loading(layer)
    assert layer.w2a8_full_ffn_bank["swiglu_limit"] == (limit or 0.0)
    assert layer.w2a8_full_ffn_bank["swiglu_variant"] == variant


def test_default_full_ffn_rejects_w4_w2_before_allocating(modules):
    spec = checkpoint_layer_spec(modules)
    spec.quant_types["down"][2] = "w2"  # Explicit unsupported W4 Gate/W2 Down.
    scheme = modules.method.AscendW2A8FusedMoEMethod(spec)
    with pytest.raises(ValueError, match="expert 2 precision pair"):
        scheme.get_weight(4, 64, 128, torch.bfloat16)
    assert not hasattr(scheme, "anchor")


def test_empty_hash_rank_has_no_fake_expert_or_weight_payload(modules):
    spec = checkpoint_layer_spec(modules, ids=(0,))
    config = NS(num_experts=4, num_logical_experts=4, num_local_experts=1, ep_size=4, ep_rank=3, swiglu_limit=10.0)
    scheme, layer = checkpoint_parameters(modules, spec, config)
    load_checkpoint_experts(modules, scheme, layer)
    modules.stub("vllm_ascend.ops.fused_moe.w2a8", W2A8ExpertWeights=Mock())
    scheme.process_weights_after_loading(layer)
    bank = layer.w2a8_full_ffn_bank
    assert bank["expert_ids"] == ()
    assert bank["gate_w4"].numel() == bank["down_w4"].numel() == 0
    assert all(value is None or value.numel() == 0 for value in bank["fields"].values())
    assert scheme.projection_anchor(layer, "w13") is layer.w2a8_anchor
    assert scheme.projection_anchor(layer, "w2") is layer.w2a8_anchor


@pytest.mark.parametrize("limit", [-1, 1.0, 9.0, 11.0, float("inf"), float("nan"), True])
def test_bad_limit_rejected_before_packing(modules, limit):
    scheme, layer = mixed_source(modules)
    with pytest.raises(ValueError, match="limit"):
        build_full_ffn_bank(layer, scheme.layer_spec, swiglu_limit=limit)


@pytest.mark.parametrize("gate,down", [((64, 128), (128, 32)), ((128, 32), (128, 64)), ((128, 128), (48, 64))])
def test_unsupported_geometry_is_rejected(gate, down):
    with pytest.raises(ValueError, match="Complete FFN requires"):
        validate_full_ffn_geometry(NS(rows=gate[0], columns=gate[1]), NS(rows=down[0], columns=down[1]))


@pytest.mark.parametrize("count", (0, 1, 31, 32, 33, 63, 64, 65))
def test_precision_bitmaps_cover_word_boundaries_without_phantom_experts(count):
    flags = tuple(index % 3 == 0 or index in (31, 32, 63, 64) for index in range(count))
    packed = pack_precision_bitmap(flags, torch.device("cpu"))
    assert packed.dtype == torch.uint32 and packed.numel() == (count + 31) // 32
    expected = [
        sum(int(flags[index]) << (index % 32) for index in range(start, min(start + 32, count)))
        for start in range(0, count, 32)
    ]
    assert packed.tolist() == expected
    assert [bool(int(packed[index // 32]) & (1 << (index % 32))) for index in range(count)] == list(flags)


@pytest.mark.parametrize("limit,variant", [(None, 0), (0.0, 0), (10.0, 1)])
def test_swiglu_variant_mapping_preserves_supported_limit_semantics(limit, variant):
    assert swiglu_variant_for_limit(limit) == variant
