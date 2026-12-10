# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.dsa_indexer_layout import (
    FP8_INDEXER_LAYOUT,
    INT8_INDEXER_LAYOUT,
    MXFP4_INDEXER_LAYOUT,
    QUANT_MODE_FP8,
    QUANT_MODE_INT8,
    QUANT_MODE_MXFP4,
    layout_from_indexer_spec,
    resolve_dsa_indexer_layout,
)


def _make_config(indexer_kv_dtype: str) -> SimpleNamespace:
    attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
    attention_config.resolve_indexer_kv_dtype = lambda default: (
        default if indexer_kv_dtype == "auto" else indexer_kv_dtype
    )
    return SimpleNamespace(attention_config=attention_config)


class TestResolveLayout:
    @pytest.mark.parametrize(
        ("indexer_kv_dtype", "supports_compressed_cache", "supports_mxfp4", "expected"),
        [
            ("auto", True, True, FP8_INDEXER_LAYOUT),
            ("fp8", True, True, FP8_INDEXER_LAYOUT),
            ("mxfp4", True, True, MXFP4_INDEXER_LAYOUT),
            # A device with V4's compressed-cache flow but without the generic
            # packed-MXFP4 contract keeps the FP8 default.
            ("auto", True, False, FP8_INDEXER_LAYOUT),
            ("auto", False, False, INT8_INDEXER_LAYOUT),
            ("int8", False, False, INT8_INDEXER_LAYOUT),
        ],
    )
    def test_resolves_per_device_and_keeps_auto_default(
        self, indexer_kv_dtype, supports_compressed_cache, supports_mxfp4, expected
    ):
        actual = resolve_dsa_indexer_layout(
            _make_config(indexer_kv_dtype),
            supports_compressed_cache=supports_compressed_cache,
            supports_mxfp4=supports_mxfp4,
        )

        assert actual is expected

    @pytest.mark.parametrize(
        ("indexer_kv_dtype", "supports_compressed_cache", "supports_mxfp4"),
        [
            ("mxfp4", True, False),
            ("mxfp4", False, False),
            ("fp8", False, False),
            ("int8", True, True),
            ("bf16", True, True),
            ("nvfp4", True, True),
        ],
    )
    def test_rejects_formats_the_device_does_not_implement(
        self, indexer_kv_dtype, supports_compressed_cache, supports_mxfp4
    ):
        with pytest.raises(ValueError, match="is not supported by the DeepSeek V4 indexer"):
            resolve_dsa_indexer_layout(
                _make_config(indexer_kv_dtype),
                supports_compressed_cache=supports_compressed_cache,
                supports_mxfp4=supports_mxfp4,
            )


class TestLayoutGeometry:
    def test_row_bytes_match_the_indexer_page_abi(self):
        assert MXFP4_INDEXER_LAYOUT.row_bytes == 64 + 4
        assert FP8_INDEXER_LAYOUT.row_bytes == 128 + 4
        assert INT8_INDEXER_LAYOUT.row_bytes == 128 + 2

    def test_quant_modes_follow_the_asc_operator_numbering(self):
        assert FP8_INDEXER_LAYOUT.quant_mode == QUANT_MODE_FP8 == 1
        assert INT8_INDEXER_LAYOUT.quant_mode == QUANT_MODE_INT8 == 2
        assert MXFP4_INDEXER_LAYOUT.quant_mode == QUANT_MODE_MXFP4 == 5

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            (
                SimpleNamespace(dtype=torch.uint8, scale_dtype=torch.uint8, scale_dim=4, head_size=64),
                MXFP4_INDEXER_LAYOUT,
            ),
            (
                SimpleNamespace(dtype=torch.float8_e4m3fn, scale_dtype=torch.float32, scale_dim=1, head_size=128),
                FP8_INDEXER_LAYOUT,
            ),
            (
                SimpleNamespace(dtype=torch.int8, scale_dtype=torch.float16, scale_dim=1, head_size=128),
                INT8_INDEXER_LAYOUT,
            ),
        ],
    )
    def test_spec_round_trip(self, spec, expected):
        assert layout_from_indexer_spec(spec) is expected

    def test_rejects_inconsistent_mxfp4_geometry(self):
        spec = SimpleNamespace(dtype=torch.uint8, scale_dtype=torch.uint8, scale_dim=1, head_size=128)

        with pytest.raises(ValueError, match="MXFP4 indexer cache spec"):
            layout_from_indexer_spec(spec)

    def test_rejects_unknown_spec(self):
        spec = SimpleNamespace(dtype=torch.bfloat16, scale_dtype=torch.bfloat16, scale_dim=0, head_size=128)

        with pytest.raises(ValueError, match="Unsupported DeepSeek V4 indexer cache spec"):
            layout_from_indexer_spec(spec)


class TestOperatorViews:
    def test_scale_views_pack_e8m0_groups(self):
        if not hasattr(torch, "float8_e8m0fnu"):
            pytest.skip("torch has no float8_e8m0fnu")

        query_scale = torch.zeros((2, 2, 4), dtype=torch.uint8)
        key_scale = torch.zeros((3, 1, 4), dtype=torch.uint8)

        assert MXFP4_INDEXER_LAYOUT.query_scale_view(query_scale).shape == (2, 2, 2, 2)
        assert MXFP4_INDEXER_LAYOUT.query_scale_view(query_scale).dtype == torch.float8_e8m0fnu
        assert MXFP4_INDEXER_LAYOUT.key_scale_view(key_scale).shape == (3, 1, 2, 2)

    def test_unpacked_layouts_pass_scales_through(self):
        scale = torch.zeros((2, 2, 1), dtype=torch.float32)

        assert FP8_INDEXER_LAYOUT.query_scale_view(scale) is scale
        assert FP8_INDEXER_LAYOUT.data_view(scale) is scale

    def test_data_view_packs_two_values_per_byte(self):
        if not hasattr(torch, "float4_e2m1fn_x2"):
            pytest.skip("torch has no float4_e2m1fn_x2 dtype")

        packed = torch.zeros((2, 1, 64), dtype=torch.uint8)
        viewed = MXFP4_INDEXER_LAYOUT.data_view(packed)

        # The operator contract is the real torch dtype; on some torch_npu
        # builds ``torch_npu.float4_e2m1fn_x2`` is only an integer type code.
        assert viewed.dtype == torch.float4_e2m1fn_x2
        assert viewed.shape == packed.shape
