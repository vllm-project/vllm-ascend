# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.ops.batch_invariant import gbsa


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 65])
def test_batch_invariant_gbsa_keeps_logical_rows_across_tiles(rows, monkeypatch):
    pos = torch.arange(rows)
    query = pos.bfloat16().reshape(-1, 1, 1)
    cache = torch.empty(8, 128, 1, 1, dtype=query.dtype)
    table = torch.tensor([[7], [2]])
    lengths = torch.tensor([101, 103])
    out = torch.empty_like(query)
    calls = []

    def prepare(ids, positions, seq_lens, req, pages, heads, starts):
        assert starts is None
        assert torch.equal(ids[:, 0], positions)
        return ids[None, :, :1], torch.ones(1, rows), seq_lens[req], torch.arange(rows + 1), pages[req]

    def pack(k, v, pages, ids, counts, visible):
        assert ids.shape[1] == counts.shape[1] == len(pages) == len(visible) == 32
        calls.append(ids[0, :, 0])
        return k, v, ids, visible, pages

    def attention(q, k, v, ids, counts, visible, cu_q, pages):
        assert torch.equal(cu_q, torch.arange(33))
        assert torch.equal(q[:, 0, 0], ids[0, :, 0])
        return q + (pages[:, 0] + visible)[:, None, None]

    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", prepare)
    monkeypatch.setattr(gbsa, "pack_selected_kv", pack)
    monkeypatch.setattr(gbsa, "_run_packed_gbsa", attention)
    gbsa.batch_invariant_gbsa(
        query,
        cache,
        cache,
        pos[:, None].expand(-1, 4),
        table,
        pos % 2,
        pos,
        lengths,
        out,
        fixed_width=True,
    )
    assert len(calls) == (rows + 31) // 32
    assert torch.equal(out.flatten(), pos + torch.where(pos % 2 == 0, 108, 105))


def test_gbsa_override_keeps_quantized_layout_native(monkeypatch):
    def native(*args, **kwargs):
        return kwargs["q_scale"]

    monkeypatch.setattr(gbsa, "batch_invariant_enabled", lambda: False)
    assert gbsa.override_gbsa(native) is native
    monkeypatch.setattr(gbsa, "batch_invariant_enabled", lambda: True)
    scale = torch.ones(1)
    assert gbsa.override_gbsa(native)(q_scale=scale) is scale
