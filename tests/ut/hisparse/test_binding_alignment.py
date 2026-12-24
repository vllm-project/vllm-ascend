# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 alignment preserves logical pages and the target kernel pitch contract."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT, customize_hisparse_source_spec
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.fused_ops import LIM_CACHE_BLOCK_SIZE


@pytest.fixture(autouse=True)
def _default_target(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.hisparse.binding.get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )


def _set_fused(monkeypatch, enabled):
    monkeypatch.setattr("vllm_ascend.ascend_config._ASCEND_CONFIG", SimpleNamespace(enable_hisparse_fused=enabled))


@pytest.mark.parametrize(
    "options,enabled",
    [({}, False), ({"enable_hisparse_fused": "false"}, False), ({"enable_hisparse_fused": True}, True)],
)
def test_alignment_before_config_publication(monkeypatch, options, enabled):
    monkeypatch.setattr("vllm_ascend.ascend_config._ASCEND_CONFIG", None)
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: SimpleNamespace(additional_config=options)
    )
    stride = customize_hisparse_source_spec(_c8_spec()).get_block_stride_alignment()
    assert (stride % (LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES) == 0) == enabled


def _c8_spec(**overrides) -> MLAAttentionSpec:
    fields = {
        "block_size": 128,
        "num_kv_heads": 1,
        "head_size": C8_ROW_BYTES,
        "dtype": torch.int8,
        "cache_role": SparseCacheRole.SPARSE,
    }
    fields.update(overrides)
    return MLAAttentionSpec(**fields)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_subpage_alignment_when_fused_disabled(monkeypatch, dtype):
    _set_fused(monkeypatch, False)
    spec = customize_hisparse_source_spec(_c8_spec(dtype=dtype))
    assert spec.block_stride_alignment == MultipleOf(PA_BLOCK_ALIGNMENT)
    # Sub-page packing: strides stay multiples of 16 rows, not whole pages.
    assert spec.get_block_stride_alignment() % (LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES) != 0


@pytest.mark.parametrize(
    "target,dtype,rows",
    [
        (AscendDeviceType.A3, torch.int8, 16),
        (AscendDeviceType.A3, torch.float8_e4m3fn, 128),
        (AscendDeviceType.A2, torch.int8, 128),
        (AscendDeviceType.A5, torch.float8_e4m3fn, 16),
        (AscendDeviceType.A5, torch.int8, 128),
    ],
)
def test_fused_c8_pitch(monkeypatch, target, dtype, rows):
    _set_fused(monkeypatch, True)
    monkeypatch.setattr(
        "vllm_ascend.hisparse.binding.get_current_hardware_profile", lambda: get_hardware_profile(target)
    )
    spec = customize_hisparse_source_spec(_c8_spec(dtype=dtype))
    assert spec.get_block_stride_alignment() == rows * C8_ROW_BYTES
    assert spec.block_size == LIM_CACHE_BLOCK_SIZE


def test_fused_fp8_preserves_stricter_subpage_alignment(monkeypatch):
    _set_fused(monkeypatch, True)
    spec = _c8_spec(dtype=torch.float8_e4m3fn, block_stride_alignment=MultipleOf(32))
    aligned = customize_hisparse_source_spec(spec)
    assert aligned.get_block_stride_alignment() == 32 * C8_ROW_BYTES
    assert customize_hisparse_source_spec(aligned) == aligned


def test_whole_page_alignment_for_unstrided_dtype(monkeypatch):
    _set_fused(monkeypatch, True)
    spec = customize_hisparse_source_spec(_c8_spec())
    page_bytes = LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES
    # MultipleOf(base >= block_size) degenerates to no constraint, so the
    # whole-page requirement must be declared in absolute bytes.
    assert isinstance(spec.block_stride_alignment, int)
    assert spec.block_stride_alignment % page_bytes == 0
    # Whole pages still satisfy the 16-row PA_BSND sub-page rule.
    assert spec.block_stride_alignment % (PA_BLOCK_ALIGNMENT * C8_ROW_BYTES) == 0


def test_whole_page_alignment_absorbs_existing_multiple_of(monkeypatch):
    _set_fused(monkeypatch, True)
    spec = customize_hisparse_source_spec(_c8_spec(block_stride_alignment=MultipleOf(32)))
    page_bytes = LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES
    assert isinstance(spec.block_stride_alignment, int)
    assert spec.block_stride_alignment % page_bytes == 0


def test_whole_page_alignment_bytes_branch(monkeypatch):
    _set_fused(monkeypatch, True)
    existing = 4 * C8_ROW_BYTES
    spec = customize_hisparse_source_spec(_c8_spec(block_stride_alignment=existing))
    page_bytes = LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES
    assert isinstance(spec.block_stride_alignment, int)
    assert spec.block_stride_alignment % page_bytes == 0
    assert spec.block_stride_alignment % existing == 0


def test_non_c8_spec_untouched(monkeypatch):
    _set_fused(monkeypatch, True)
    spec = customize_hisparse_source_spec(_c8_spec(head_size=C8_ROW_BYTES // 2, cache_role=None))
    assert spec.block_stride_alignment == 1
