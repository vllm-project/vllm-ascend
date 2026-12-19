#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import torch

from vllm_ascend._310p.ops import rotary_embedding as rotary_310
from vllm_ascend._310p.ops.rotary_embedding import (
    AscendMRotaryEmbedding310,
    AscendRotaryEmbedding310,
    set_mrope_apply_rotary_slices,
)


def _reset_mrope_globals():
    rotary_310._mrope_cos_slice = None
    rotary_310._mrope_sin_slice = None


def _build_mrope_embedding() -> AscendMRotaryEmbedding310:
    emb = AscendMRotaryEmbedding310.__new__(AscendMRotaryEmbedding310)
    emb.mrope_section = [2, 2, 2]
    emb.mrope_interleaved = False
    emb.cos_sin_cache = torch.randn(64, 12, dtype=torch.float32)
    return emb


def test_set_mrope_apply_rotary_slices_populates_globals():
    _reset_mrope_globals()
    emb = _build_mrope_embedding()
    positions = torch.randint(0, emb.cos_sin_cache.shape[0], (3, 4), dtype=torch.long)
    set_mrope_apply_rotary_slices(
        emb.cos_sin_cache,
        positions,
        mrope_section=emb.mrope_section,
        mrope_interleaved=emb.mrope_interleaved,
    )

    assert rotary_310._mrope_cos_slice is not None
    assert rotary_310._mrope_sin_slice is not None
    assert rotary_310._mrope_cos_slice.shape[1] == positions.shape[-1]


def test_set_mrope_apply_rotary_slices_reuses_buffer_address():
    _reset_mrope_globals()
    emb = _build_mrope_embedding()
    positions = torch.randint(0, emb.cos_sin_cache.shape[0], (3, 4), dtype=torch.long)

    set_mrope_apply_rotary_slices(
        emb.cos_sin_cache,
        positions,
        mrope_section=emb.mrope_section,
        mrope_interleaved=emb.mrope_interleaved,
    )
    first_ptr = rotary_310._mrope_cos_slice.data_ptr()

    set_mrope_apply_rotary_slices(
        emb.cos_sin_cache,
        positions,
        mrope_section=emb.mrope_section,
        mrope_interleaved=emb.mrope_interleaved,
    )
    second_ptr = rotary_310._mrope_cos_slice.data_ptr()

    assert first_ptr == second_ptr


def test_ascend_rotary_embedding_310_drafting_flag():
    assert hasattr(AscendRotaryEmbedding310, "_is_drafting_update_enabled")
    assert AscendRotaryEmbedding310._is_drafting_update_enabled is False
    AscendRotaryEmbedding310.set_rope_position_flag_310p(True)
    assert AscendRotaryEmbedding310._is_drafting_update_enabled is True
    AscendRotaryEmbedding310.set_rope_position_flag_310p(False)
    assert AscendRotaryEmbedding310._is_drafting_update_enabled is False


def test_apply_rotary_pos_emb_310p_returns_fresh_contiguous_outputs(monkeypatch):
    def fake_npu_apply_rotary_pos_emb(query, key, cos, sin, rotary_mode="half"):
        assert query.is_contiguous()
        assert key.is_contiguous()
        assert rotary_mode == "interleave"
        query.add_(cos)
        key.add_(sin)
        return query, key

    monkeypatch.setattr(rotary_310.torch_npu, "npu_apply_rotary_pos_emb", fake_npu_apply_rotary_pos_emb, raising=False)

    q_base = torch.randn(1, 4, 2, 16)
    k_base = torch.randn(1, 4, 2, 16)
    query = q_base[..., :8]
    key = k_base[..., :8]
    q_orig = query.clone()
    k_orig = key.clone()
    cos = torch.randn(1, 4, 1, 8)
    sin = torch.randn(1, 4, 1, 8)

    q_out, k_out = rotary_310._apply_rotary_pos_emb_310p_impl(query, key, cos, sin, rotary_mode="interleave")
    assert torch.equal(query, q_orig)
    assert torch.equal(key, k_orig)
    assert q_out.is_contiguous() and k_out.is_contiguous()
    assert q_out.data_ptr() != query.data_ptr()
    assert k_out.data_ptr() != key.data_ptr()
    assert torch.allclose(q_out, q_orig + cos)
    assert torch.allclose(k_out, k_orig + sin)

    q_fake, k_fake = rotary_310._apply_rotary_pos_emb_310p_fake(query, key, cos, sin, rotary_mode="interleave")
    assert q_fake.shape == query.shape and k_fake.shape == key.shape
    assert q_fake.is_contiguous() and k_fake.is_contiguous()
    assert q_fake.data_ptr() != query.data_ptr()
    assert k_fake.data_ptr() != key.data_ptr()


def test_draft_mrope_uses_live_positions_without_overwriting_target(monkeypatch):
    emb = _build_mrope_embedding()
    emb.head_size = 16
    emb.rotary_dim = 12
    emb.is_neox_style = True
    target = torch.zeros(1, 2, 1, 12)
    monkeypatch.setattr(rotary_310, "_mrope_cos_slice", target)
    monkeypatch.setattr(rotary_310, "_mrope_sin_slice", target)
    monkeypatch.setattr(AscendRotaryEmbedding310, "_is_drafting_update_enabled", True)
    q, k = torch.randn(2, 32), torch.randn(2, 16)
    for positions in (torch.tensor([1, 2]), torch.tensor([[3, 4], [5, 6], [7, 8]])):
        query, key = emb.forward_oot(positions, q, k)
        rows = emb.cos_sin_cache[positions]
        if positions.ndim == 2:
            rows = torch.cat([chunk[i % 3] for i, chunk in enumerate(rows.split(2, -1))], -1)
        cos, sin = rows.chunk(2, -1)
        for original, result in ((q, query), (k, key)):
            heads = original.view(2, -1, 16)
            a, b = heads[..., :12].chunk(2, -1)
            expected = torch.cat(
                (a * cos[:, None] - b * sin[:, None], b * cos[:, None] + a * sin[:, None], heads[..., 12:]), -1
            )
            torch.testing.assert_close(result, expected.reshape_as(original))
    assert not target.any()


def test_interleaved_draft_uses_partial_rotary_kernel(monkeypatch):
    emb = _build_mrope_embedding()
    emb.head_size = 256
    emb.rotary_dim = 64
    emb.is_neox_style = True
    emb.mrope_section = [11, 11, 10]
    emb.mrope_interleaved = True
    emb.cos_sin_cache = torch.randn(8, 64)
    monkeypatch.setattr(AscendRotaryEmbedding310, "_is_drafting_update_enabled", True)
    monkeypatch.setattr(rotary_310, "_mrope_cos_slice", None)
    monkeypatch.setattr(rotary_310, "_mrope_sin_slice", None)
    positions = torch.tensor([[0, 1], [2, 3], [4, 5]])
    q, k = torch.randn(2, 512), torch.randn(2, 256)

    def check_kernel(q_rot, k_rot, cos, sin, mode):
        assert mode == "half"
        assert q_rot.shape == (1, 2, 2, 64)
        assert k_rot.shape == (1, 2, 1, 64)
        for offset, actual in ((0, cos), (32, sin)):
            expected = torch.stack([emb.cos_sin_cache[positions[i % 3], offset + i] for i in range(32)], -1)
            torch.testing.assert_close(actual[0, :, 0], expected.repeat(1, 2))
        return q_rot + 1, k_rot + 1

    monkeypatch.setattr(torch.ops.vllm, "npu_apply_rotary_pos_emb_310p", check_kernel, raising=False)
    for original, result in zip((q, k), emb.forward_oot(positions, q, k), strict=True):
        diff = (result - original).view(2, -1, 256)
        torch.testing.assert_close(diff[..., :64], torch.ones_like(diff[..., :64]))
        assert not diff[..., 64:].any()
