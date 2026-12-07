# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dmtp2.speculator import AscendDMTP2Speculator


def build_speculator(monkeypatch, trunk_layers):
    head, embedding = torch.nn.Linear(8, 13), torch.nn.Embedding(13, 8)
    target = SimpleNamespace(
        lm_head=head,
        model=SimpleNamespace(embed_tokens=embedding),
        set_aux_hidden_state_layers=Mock(),
    )
    draft = SimpleNamespace(
        config=SimpleNamespace(num_target_layers=40),
        lm_head=head,
        model=SimpleNamespace(embed_tokens=embedding),
        mtp=SimpleNamespace(),
    )
    speculator = AscendDMTP2Speculator.__new__(AscendDMTP2Speculator)
    hf = SimpleNamespace(dflash_config={"target_layer_ids": [i - 1 for i in trunk_layers]})
    speculator.speculative_config = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf))
    monkeypatch.setattr(AscendDFlash2Speculator, "load_draft_model", lambda *args: draft)
    speculator.model = speculator.load_draft_model(target, set())
    return speculator, target


@pytest.mark.parametrize("final_shared", [False, True])
@pytest.mark.parametrize("dummy", [False, True])
def test_capture_and_route_before_target_norm(monkeypatch, final_shared, dummy):
    trunk_layers = (2, 7, 12, 17, 23, 28, 33, 40 if final_shared else 38)
    speculator, target = build_speculator(monkeypatch, trunk_layers)
    capture_layers = trunk_layers if final_shared else (*trunk_layers, 40)
    target.set_aux_hidden_state_layers.assert_called_once_with(capture_layers)

    states = [torch.full((3, 8), float(i)) for i in capture_layers]
    post_norm = torch.nn.functional.rms_norm(states[-1], (8,))
    speculator._propose_t1 = Mock()
    speculator.parallel_drafting_token_id = 0
    speculator.t1_tokens, speculator.t1_hidden = torch.zeros(1), torch.ones(1, 8)
    parent = Mock()
    monkeypatch.setattr(AscendDFlash2Speculator, "propose", parent)
    batch = SimpleNamespace(num_reqs=1)
    speculator.propose(batch, {}, {}, post_norm, states, *([None] * 6), dummy_run=dummy)

    if dummy:
        speculator._propose_t1.assert_not_called()
    else:
        assert speculator._propose_t1.call_args.args[3] is states[-1]
    assert parent.call_args.args[3] is post_norm
    trunk = parent.call_args.args[4]
    assert len(trunk) == len(trunk_layers)
    assert all(t is s for t, s in zip(trunk, states, strict=False))


@pytest.mark.parametrize("provided", [None, [], [torch.zeros(3, 8)] * 8])
def test_residual_requires_final_capture(monkeypatch, provided):
    speculator, _ = build_speculator(monkeypatch, (2, 7, 12, 17, 23, 28, 33, 38))
    with pytest.raises(ValueError, match="9 DMTP target captures"):
        speculator.propose(SimpleNamespace(num_reqs=1), {}, {}, torch.ones(3, 8), provided, *([None] * 6))
