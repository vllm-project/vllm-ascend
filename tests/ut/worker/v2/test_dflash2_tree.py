# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendMetadata
from vllm_ascend.models.qwen3_dflash2 import CandidateSelector
from vllm_ascend.ops.triton.spec_decode.tree_attention import ascend_tree_verify_attention
from vllm_ascend.worker.v2.spec_decode import _UPSTREAM_TO_ASCEND_SPECULATOR
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
    AscendDFlash2TreeSpeculator,
    _normalize_ascend_kv_cache_views,
)


def test_dflash2_tree_speculator_registration():
    key = "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2TreeSpeculator"
    assert key in _UPSTREAM_TO_ASCEND_SPECULATOR
    assert (
        _UPSTREAM_TO_ASCEND_SPECULATOR[key]
        == "vllm_ascend.worker.v2.spec_decode.dflash2.speculator.AscendDFlash2TreeSpeculator"
    )
    assert issubclass(AscendDFlash2TreeSpeculator, AscendDFlash2Speculator)


def test_ascend_attention_backend_declares_spec_tree_verify():
    # Upstream check_spec_tree_support inspects backend.__dict__ directly.
    assert "supports_spec_tree_verify" in AscendAttentionBackend.__dict__
    assert AscendAttentionBackend.supports_spec_tree_verify is True


def test_normalize_ascend_kv_cache_views():
    num_blocks, block_size, num_kv_heads, head_size = 4, 16, 2, 8

    # 5D NHD: (2, num_blocks, block_size, num_kv_heads, head_size)
    nhd_5d = torch.randn(2, num_blocks, block_size, num_kv_heads, head_size)
    views_nhd = _normalize_ascend_kv_cache_views(nhd_5d, num_kv_heads=num_kv_heads, block_size=block_size)
    assert len(views_nhd) == 2
    for idx, view in enumerate(views_nhd):
        assert view.shape == (num_blocks, num_kv_heads, block_size, head_size)
        assert view.stride(-1) == 1
        assert view.data_ptr() == nhd_5d[idx].data_ptr()
        torch.testing.assert_close(view, nhd_5d[idx].transpose(1, 2))

    # 5D HND: (2, num_blocks, num_kv_heads, block_size, head_size)
    hnd_5d = torch.randn(2, num_blocks, num_kv_heads, block_size, head_size)
    views_hnd = _normalize_ascend_kv_cache_views(hnd_5d, num_kv_heads=num_kv_heads, block_size=block_size)
    assert len(views_hnd) == 2
    for idx, view in enumerate(views_hnd):
        assert view.shape == (num_blocks, num_kv_heads, block_size, head_size)
        assert view.stride(-1) == 1
        assert view.data_ptr() == hnd_5d[idx].data_ptr()

    # Tuple of 4D NHD tensors
    k_t = torch.randn(num_blocks, block_size, num_kv_heads, head_size)
    v_t = torch.randn(num_blocks, block_size, num_kv_heads, head_size)
    views_tup = _normalize_ascend_kv_cache_views((k_t, v_t), num_kv_heads=num_kv_heads, block_size=block_size)
    assert len(views_tup) == 2
    assert views_tup[0].shape == (num_blocks, num_kv_heads, block_size, head_size)
    assert views_tup[1].shape == (num_blocks, num_kv_heads, block_size, head_size)


def test_candidate_selector_beta_calibration():
    torch.manual_seed(0)
    selector = CandidateSelector(
        num_steps=3,
        hidden_size=8,
        embed_dim=6,
        selector_dim=4,
        vocab_size=16,
    )
    hidden_states = torch.randn(2, 3, 8)
    candidate_ids = torch.randint(0, 16, (2, 3, 4))
    anchor_token_ids = torch.randint(0, 16, (2,))
    anchor_hidden = torch.randn(2, 8)
    embed_weight = torch.randn(16, 6)

    raw = selector(
        hidden_states,
        candidate_ids,
        anchor_token_ids,
        anchor_hidden,
        embed_weight,
        beta0=1.0,
        beta_deep=1.0,
    )
    scaled = selector(
        hidden_states,
        candidate_ids,
        anchor_token_ids,
        anchor_hidden,
        embed_weight,
        beta0=0.5,
        beta_deep=2.0,
    )
    torch.testing.assert_close(scaled[:, 0, :, :], raw[:, 0, :, :] * 0.5)
    torch.testing.assert_close(scaled[:, 1:, :, :], raw[:, 1:, :, :] * 2.0)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("sliding_window", [None, 3])
def test_ascend_tree_verify_attention_equivalence(layout: str, sliding_window: int | None):
    torch.manual_seed(42)
    num_heads = 4
    num_kv_heads = 2
    head_size = 16
    block_size = 4
    num_blocks = 8
    scale = head_size**-0.5

    # Two requests:
    # Req 0: prefix_len=3, branching tree of 4 nodes:
    #   node 0 (root, depth 0, anc={0})
    #   node 1 (child of 0, depth 1, anc={0,1})
    #   node 2 (child of 0, depth 1, anc={0,2})
    #   node 3 (child of 1, depth 2, anc={0,1,3})
    # Req 1: prefix_len=2, single-token decode (q_len=1)
    query_start_loc = torch.tensor([0, 4, 5], dtype=torch.int32)
    seq_lens = torch.tensor([7, 3], dtype=torch.int32)
    block_tables = torch.tensor(
        [
            [0, 1, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    spec_tree_depths = torch.tensor(
        [
            [0, 1, 1, 2],
            [0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    spec_tree_anc_masks = torch.tensor(
        [
            [0b0001, 0b0011, 0b0101, 0b1011],
            [0b0001, 0, 0, 0],
        ],
        dtype=torch.int64,
    )

    query = torch.randn(5, num_heads, head_size, dtype=torch.float32)
    if layout == "HND":
        k_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, dtype=torch.float32)
        v_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, dtype=torch.float32)
    else:
        k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=torch.float32)
        v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=torch.float32)

    output = torch.empty_like(query)
    ascend_tree_verify_attention(
        query=query,
        k_cache=k_cache,
        v_cache=v_cache,
        output=output,
        block_tables=block_tables,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        spec_tree_depths=spec_tree_depths,
        spec_tree_anc_masks=spec_tree_anc_masks,
        max_query_len=4,
        scale=scale,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        sliding_window=sliding_window,
    )

    # Verify node 2 (child of root 0, depth 1) does NOT attend to sibling node 1,
    # and node 3 (child of 1, depth 2) sees only {prefix in SWA, node 0, node 1, node 3}.
    def _gather_kv(req_idx: int, length: int):
        pos = torch.arange(length)
        blks = block_tables[req_idx, pos // block_size].long()
        offs = pos % block_size
        if layout == "HND":
            k = k_cache[blks, :, offs, :]
            v = v_cache[blks, :, offs, :]
        else:
            k = k_cache[blks, offs, :, :]
            v = v_cache[blks, offs, :, :]
        return k.repeat_interleave(num_heads // num_kv_heads, dim=1), v.repeat_interleave(
            num_heads // num_kv_heads, dim=1
        )

    k0, v0 = _gather_kv(0, 7)
    # Node 2: prefix_len=3, depth=1 -> logical pos = 4.
    # With sliding_window=3, visible logical positions are {2, 3 (node 0), 4 (node 2)} -> physical {2, 3, 5}.
    expected_phys_node2 = [2, 3, 5] if sliding_window == 3 else [0, 1, 2, 3, 5]
    q2 = query[2]  # [H, D]
    scores2 = torch.einsum("hd,khd->hk", q2, k0[expected_phys_node2]) * scale
    probs2 = torch.softmax(scores2, dim=-1)
    expected_out2 = torch.einsum("hk,khd->hd", probs2, v0[expected_phys_node2])
    torch.testing.assert_close(output[2], expected_out2, atol=1e-5, rtol=1e-5)

    # Node 3: prefix_len=3, depth=2 -> logical pos = 5.
    # With sliding_window=3, visible logical positions are {3 (node 0), 4 (node 1), 5 (node 3)} -> physical {3, 4, 6}.
    expected_phys_node3 = [3, 4, 6] if sliding_window == 3 else [0, 1, 2, 3, 4, 6]
    q3 = query[3]
    scores3 = torch.einsum("hd,khd->hk", q3, k0[expected_phys_node3]) * scale
    probs3 = torch.softmax(scores3, dim=-1)
    expected_out3 = torch.einsum("hk,khd->hd", probs3, v0[expected_phys_node3])
    torch.testing.assert_close(output[3], expected_out3, atol=1e-5, rtol=1e-5)

    # Req 1: single-token decode (prefix_len=2, q_len=1 -> logical pos 2, physical {0,1,2})
    k1, v1 = _gather_kv(1, 3)
    scores_r1 = torch.einsum("hd,khd->hk", query[4], k1) * scale
    probs_r1 = torch.softmax(scores_r1, dim=-1)
    expected_r1 = torch.einsum("hk,khd->hd", probs_r1, v1)
    torch.testing.assert_close(output[4], expected_r1, atol=1e-5, rtol=1e-5)


def test_ascend_metadata_has_spec_tree_fields():
    meta = AscendMetadata()
    assert meta.spec_tree_parents is None
    assert meta.spec_tree_depths is None
    assert meta.spec_tree_anc_masks is None
