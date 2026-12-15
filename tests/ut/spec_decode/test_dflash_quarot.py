# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models import quarot_utils as qr


@pytest.mark.parametrize(
    "own_embed,own_head,rotate", [(True, True, True), (True, False, True), (False, True, True), (True, True, False)]
)
def test_independent_draft_alignment(monkeypatch, own_embed, own_head, rotate):
    rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    weight = torch.arange(20, dtype=torch.float32).reshape(2, 10)
    before = weight.clone()
    projection = SimpleNamespace(weight=weight)
    draft = SimpleNamespace(
        model=SimpleNamespace(fc=projection, embed_tokens=object()),
        lm_head=object(),
        has_own_embed_tokens=own_embed,
        has_own_lm_head=own_head,
        draft_id_to_target_id=torch.tensor([0, 3]),
    )
    original = draft.model.embed_tokens, draft.lm_head, draft.draft_id_to_target_id
    monkeypatch.setattr(qr, "_QWEN35_DFLASH_FC_SHAPE", (2, 10))
    monkeypatch.setattr(qr, "get_rotation_path", lambda _: "rotation" if rotate else None)
    monkeypatch.setattr(qr, "get_rotation_matrix", lambda _: rotation)
    qr.align_qwen35_dflash_fc(draft, None)
    qr.align_qwen35_dflash_fc(draft, None)
    if own_embed and own_head and rotate:
        x = torch.arange(10, dtype=torch.float32)
        rotated = (x.view(5, 2) @ rotation).flatten()
        torch.testing.assert_close(weight @ rotated, before @ x)
    else:
        torch.testing.assert_close(weight, before)
    assert draft.model.embed_tokens is original[0]
    assert draft.lm_head is original[1]
    assert draft.draft_id_to_target_id is original[2]
