# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.models.hy_v4_flash.common.model")

from vllm_ascend.models.hy_v4_flash import attention_backend as backend  # noqa: E402


def test_mixed_compact_swa_masks_padding_and_reuses_geometry(monkeypatch):
    layer = SimpleNamespace(
        use_pd_decode=False,
        mixed_c8_decode=True,
        native_decode_attention=True,
        use_fp8_cache=True,
        indexer=None,
        window=512,
        local_heads=64,
        max_model_len=4096,
        share_swa_c8_reads=True,
        topk_snapshot=None,
    )
    meta = SimpleNamespace(
        decode_seq_lens=torch.tensor([520, 0]),
        slot_mapping=torch.tensor(list(range(6)) + [-1] * 6),
        block_table=torch.zeros(2, 5, dtype=torch.int32),
    )
    ctx = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(backend, "get_forward_context", lambda: ctx)
    npu = SimpleNamespace(current_stream=lambda device: SimpleNamespace(npu_stream=1))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    seen = []

    def compact(layer, query, cache, table, block_size, selected, metadata, seq_lens):
        seen.append(selected)
        return torch.ones(12, 1)

    monkeypatch.setattr(backend, "_compact_c8_context", compact)
    monkeypatch.setattr(backend, "_head_bmm", lambda x, weight: x)
    out = torch.empty(12, 1)
    for _ in range(2):
        backend._forward_decode_graph(
            layer, meta, torch.empty(1, 4), 128, None, None, None, torch.empty(12, 1, dtype=torch.bfloat16), None, out
        )
    assert len(ctx.additional_kwargs["hy4_decode_geometry"]) == 1
    assert len(seen) == 2
    assert torch.equal(seen[0][0, -1], torch.arange(8, 520))
    assert (seen[1][1] == -1).all()
    assert out.flatten().tolist() == [1] * 6 + [0] * 6
