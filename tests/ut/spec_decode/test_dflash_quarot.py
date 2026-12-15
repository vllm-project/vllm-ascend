# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm import ModelRegistry
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
from vllm.model_executor.models.utils import process_eagle_weight
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.models import quarot_utils, qwen3_dflash, register_model
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


def test_dflash_registration(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    config = SimpleNamespace(model_impl="auto")
    cls, _ = ModelRegistry.resolve_model_cls("DFlashDraftModel", config)
    assert cls is qwen3_dflash.AscendDFlashQwen3ForCausalLM
    alias, _ = ModelRegistry.resolve_model_cls("DFlashMuseGlimmerAssistantModel", config)
    assert alias is DFlashQwen3ForCausalLM


@pytest.fixture
def standalone_draft(monkeypatch):
    cls = qwen3_dflash.AscendDFlashQwen3ForCausalLM
    draft = cls.__new__(cls)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    draft.model.embed_tokens = nn.Embedding(8, 2)
    draft.lm_head = nn.Linear(2, 3, bias=False)
    draft.draft_id_to_target_id = torch.tensor([0, 2, 5])
    process_eagle_weight(draft, "model.embed_tokens.weight")
    process_eagle_weight(draft, "lm_head.weight")
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft)
    runner = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    rotation_map = {"global_rotation": "rotation.safetensors"}
    runner.vllm_config = SimpleNamespace(
        quant_config=SimpleNamespace(quant_description={"optional": {"quarot": {"rotation_map": rotation_map}}}),
        model_config=SimpleNamespace(model="target", hf_text_config=SimpleNamespace()),
    )
    return draft, runner


@pytest.mark.parametrize("width,blocks", [(2, 5), (4, 3)])
def test_standalone_alignment_once(standalone_draft, monkeypatch, width, blocks):
    draft, runner = standalone_draft
    draft.model.fc = nn.Linear(width * blocks, 3, bias=False)
    original = draft.model.fc.weight.detach().clone()
    layers = draft.model.embed_tokens, draft.lm_head, draft.draft_id_to_target_id
    rotation = torch.eye(width).roll(1, dims=1)
    rotation[0].neg_()
    load_rotation = Mock(return_value=rotation)
    monkeypatch.setattr(quarot_utils, "get_rotation_matrix", load_rotation)

    for _ in range(2):
        assert runner.load_draft_model(nn.Module(), set()) is draft

    load_rotation.assert_called_once()
    x = torch.arange(width * blocks, dtype=torch.float32)
    rotated = (x.view(blocks, width) @ rotation).flatten()
    torch.testing.assert_close(draft.model.fc(rotated), original @ x)
    assert draft.model.embed_tokens is layers[0]
    assert draft.lm_head is layers[1]
    assert draft.draft_id_to_target_id is layers[2]


@pytest.mark.parametrize("case", ["shared_embedding", "shared_head", "no_rotation", "no_fc", "quantized", "hook"])
def test_skip_alignment(standalone_draft, monkeypatch, case):
    draft, runner = standalone_draft
    if case != "no_fc":
        draft.model.fc = nn.Linear(10, 2, bias=False)
    if case == "shared_embedding":
        draft.has_own_embed_tokens = False
    elif case == "shared_head":
        draft.has_own_lm_head = False
    elif case == "no_rotation":
        runner.vllm_config.quant_config = None
    elif case == "quantized":
        draft.model.fc.weight = nn.Parameter(torch.zeros(2, 10, dtype=torch.int8), requires_grad=False)
    elif case == "hook":
        draft.post_process = Mock()

    align = Mock()
    monkeypatch.setattr(qwen3_dflash, "align_draft_weights", align)
    assert runner.load_draft_model(nn.Module(), set()) is draft
    align.assert_not_called()
    if case == "hook":
        draft.post_process.assert_called_once_with(runner.vllm_config)
