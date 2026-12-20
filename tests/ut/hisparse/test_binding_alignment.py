# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 source-spec stride alignment: PA sub-page by default, whole LIM pages with fused ops.

The fused LIM/Copy-SFA kernels address the hot slab through the dense whole-page
alias Core derives from this spec (PagedCacheView.bind). With a 16-row sub-page
stride the slab packs at 560 rows per block slot, no alias exists, and the fused
plan bails on every forward (observed as 0/16 ranks live during graph capture).
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT, customize_hisparse_source_spec
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.fused_ops import LIM_CACHE_BLOCK_SIZE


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


def test_subpage_alignment_when_fused_disabled(monkeypatch):
    _set_fused(monkeypatch, False)
    spec = customize_hisparse_source_spec(_c8_spec())
    assert spec.block_stride_alignment == MultipleOf(PA_BLOCK_ALIGNMENT)
    # Sub-page packing: strides stay multiples of 16 rows, not whole pages.
    assert spec.get_block_stride_alignment() % (LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES) != 0


def test_whole_page_alignment_when_fused_enabled(monkeypatch):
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
