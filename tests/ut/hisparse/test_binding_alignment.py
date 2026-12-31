# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 alignment preserves logical pages and the fused kernel page contract."""

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.hisparse.binding import customize_hisparse_source_spec
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.fused_ops import LIM_CACHE_BLOCK_SIZE


def _c8_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.int8,
        cache_role=SparseCacheRole.SPARSE,
    )


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
def test_block_stride_is_a_whole_page_only_for_the_fused_decode(monkeypatch, fused):
    # The fused kernels take the block stride as a multiple of the 128-row page;
    # upstream's decode keeps the 16-row sub-page pitch.
    monkeypatch.setattr("vllm_ascend.hisparse.fused_ops.fused_ops_enabled", lambda config=None: fused)
    stride = customize_hisparse_source_spec(_c8_spec()).get_block_stride_alignment()
    assert (stride % (LIM_CACHE_BLOCK_SIZE * C8_ROW_BYTES) == 0) is fused
