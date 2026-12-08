# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from dataclasses import replace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackend,
    mxfp_cache_spec,
    mxfp_packet_section_sizes,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace
from vllm_ascend.worker.v2.attn_utils import create_kv_cache_runtime_views


def _spec(ratio=1, heads=1, v_dim=256, padding=0):
    spec = mxfp_cache_spec(
        FullAttentionSpec(
            block_size=512 * ratio,
            num_kv_heads=heads,
            head_size=256,
            head_size_v=v_dim,
            dtype=torch.float16,
        )
    )
    if padding:
        return replace(spec, page_size_padded=spec.page_size_bytes + padding * ratio)
    return spec


def _runtime_views(raw: torch.Tensor, spec: FullAttentionSpec, num_pages: int, kernel_block_size: int = 512):
    config = KVCacheConfig(
        num_blocks=num_pages,
        kv_cache_tensors=[
            KVCacheTensor(
                size=raw.numel(),
                layers=["attn"],
                offset=0,
                layer_stride=num_pages * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["attn"], kv_cache_spec=spec)],
    )
    groups = [
        AttentionGroup(
            backend=AscendC8MXFPAttentionBackend,
            layer_names=["attn"],
            kv_cache_spec=spec,
            kv_cache_group_id=0,
        )
    ]
    return create_kv_cache_runtime_views(
        config,
        raw,
        groups,
        [kernel_block_size],
        {},
        layout=KVCacheLayout.LBHNC,
    )["attn"]


@pytest.mark.parametrize("ratio", [1, 2, 8])
@pytest.mark.parametrize("heads", [1, 3])
@pytest.mark.parametrize("v_dim", [128, 256])
def test_page_views_partition_payload(ratio, heads, v_dim):
    spec = _spec(ratio, heads, v_dim)
    offset, num_pages, guard = 137, 2, 97
    backing = torch.full((offset + num_pages * spec.page_size_bytes + guard,), 93, dtype=torch.int8)
    raw = backing[offset:-guard]
    k, v, ks, vs = _runtime_views(raw, spec, num_pages)
    pitch = spec.page_size_bytes // ratio
    k_bytes, v_bytes, ks_bytes, vs_bytes = mxfp_packet_section_sizes(heads, 512, 256, v_dim)
    assert k.shape == (num_pages * ratio, heads, 8, 512, 32)
    assert v.shape == (num_pages * ratio, heads, v_dim // 32, 512, 32)
    assert ks.shape == (num_pages * ratio, heads, 32, 4, 16, 2)
    assert vs.shape == (num_pages * ratio, heads, v_dim // 16, 8, 16, 2)
    assert [t.storage_offset() for t in (k, v, ks, vs)] == [
        offset,
        offset + k_bytes,
        offset + k_bytes + v_bytes,
        offset + k_bytes + v_bytes + ks_bytes,
    ]
    for marker, view in enumerate((k, v, ks, vs), start=1):
        assert view.stride(0) == pitch
        assert view[0].is_contiguous()
        view.view(torch.uint8).fill_(marker)
    pages = raw.view(num_pages * ratio, pitch)
    start = 0
    for marker, size in enumerate((k_bytes, v_bytes, ks_bytes, vs_bytes), start=1):
        assert (pages[:, start : start + size] == marker).all()
        start += size
    assert (pages[:, start:] == 93).all()
    assert (backing[:offset] == 93).all()
    assert (backing[-guard:] == 93).all()


def test_spec_keeps_real_head_dimensions_and_metadata():
    original = FullAttentionSpec(
        block_size=512, num_kv_heads=1, head_size=256, head_size_v=128, dtype=torch.float16, non_causal=True
    )
    spec = mxfp_cache_spec(original)
    assert type(spec) is FullAttentionSpec
    assert (spec.head_size, spec.head_size_v) == (256, 128)
    assert spec.non_causal is True
    assert spec.state_content_bytes == 396
    assert spec.page_size_bytes == 512 * 396
    assert original.state_content_bytes is None


def test_d256_page_budget_includes_both_scales_once():
    assert mxfp_packet_size_bytes(1, 512, 256, 256) == 270336
    assert _spec().page_size_bytes == 270336


@pytest.mark.parametrize("ratio", [1, 2, 8])
def test_cyclic_copy_moves_all_four_payloads_with_nonzero_offset(ratio):
    spec = _spec(ratio)
    offset, guard = 128, 256
    backing = torch.full((offset + 3 * spec.page_size_bytes + guard,), 91, dtype=torch.int8)
    raw = backing[offset:-guard]
    views = _runtime_views(raw, spec, 3)
    pitch = spec.page_size_bytes // ratio
    for section, view in enumerate(views):
        for block in range(3 * ratio):
            view[block].view(torch.uint8).fill_(section * 17 + block + 1)
    before = [t.view(torch.uint8).clone().unflatten(0, (3, ratio)) for t in views]
    copies = [KVCacheBlockCopy(src_block_id=0, dst_block_id=2), KVCacheBlockCopy(src_block_id=2, dst_block_id=0)]
    # Duplicated entries catch repeated copies of an aliased region in a cycle.
    copy_kv_cache_blocks_inplace([views, views], 3, copies)
    for view, snapshot in zip(views, before):
        pages = view.view(torch.uint8).unflatten(0, (3, ratio))
        assert torch.equal(pages[0], snapshot[2])
        assert torch.equal(pages[2], snapshot[0])
        assert torch.equal(pages[1], snapshot[1])
    payload = mxfp_packet_size_bytes(1, 512, 256, 256)
    assert (raw.view(3 * ratio, pitch)[:, payload:] == 91).all()
    assert (backing[:offset] == 91).all() and (backing[-guard:] == 91).all()


@pytest.mark.parametrize("case", ["raw_short", "pitch_short", "raw_stride", "bad_v_dim", "bad_k_dim"])
def test_invalid_views_fail_before_as_strided(case):
    raw = torch.zeros(2 * 270336, dtype=torch.int8)
    kwargs = dict(num_kernel_blocks=2, num_kv_heads=1, k_dim=256, v_dim=256, block_size=512)
    if case == "raw_short":
        raw = raw[:-1]
    elif case == "pitch_short":
        kwargs["page_stride_bytes"] = 270335
    elif case == "raw_stride":
        raw = raw[::2]
    elif case == "bad_v_dim":
        kwargs["v_dim"] = 129
    else:
        kwargs["k_dim"] = 255
    with pytest.raises(ValueError):
        mxfp_paged_cache_views(raw, **kwargs)


def test_invalid_scheduler_geometry_is_rejected():
    spec = _spec(ratio=2, padding=256)
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    with pytest.raises(ValueError, match="do not support kernel block splitting"):
        _runtime_views(raw, spec, 2)
    # ratio == 1 with page_size_padded succeeds.
    padded_spec = _spec(ratio=1, padding=256)
    views = _runtime_views(torch.zeros(2 * padded_spec.page_size_bytes, dtype=torch.int8), padded_spec, 2)
    assert views[0].stride(0) == padded_spec.page_size_bytes
    with pytest.raises(ValueError, match="smaller"):
        mxfp_cache_spec(replace(_spec(), page_size_padded=1))
