# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP shares the target embedding under PP unless the checkpoint ships its own."""

import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import mtp as mtp_module


@pytest.fixture
def mtp():
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1, n_routed_experts=0)
    model.is_rot_weight_used = False
    model.model = mtp_module.Glm5NextMultiTokenPredictor.__new__(mtp_module.Glm5NextMultiTokenPredictor)
    nn.Module.__init__(model.model)
    model.model.mtp_start_layer_idx = 45
    model.model.num_mtp_layers = 1
    model.model.embed_tokens = nn.Embedding(8, 4)
    model.model.embed_tokens.weight.data.fill_(float("nan"))
    model.model._unloaded_embed_placeholder_ref = weakref.ref(model.model.embed_tokens)
    layer = nn.Module()
    layer.enorm = nn.LayerNorm(4, bias=False)
    model.model.layers = nn.ModuleDict({"45": layer})
    with patch.object(mtp_module, "fused_moe_make_expert_params_mapping", return_value=[]):
        yield model


def _mtp_weight():
    return "model.layers.45.enorm.weight", torch.ones(4)


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_loads_checkpoint_embedding_on_last_pp_stage(mtp, prefix):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([(prefix + "embed_tokens.weight", embedding), _mtp_weight()])
    assert "model.embed_tokens.weight" not in loaded
    assert not mtp.has_own_embed_tokens
    assert mtp.model.embed_tokens is None
    assert "model.embed_tokens.weight" not in dict(mtp.named_parameters())
    target_embed = nn.Embedding.from_pretrained(embedding)
    eagle_utils.maybe_share_target_embed(mtp, mtp.model, SimpleNamespace(embed_tokens=target_embed))
    assert mtp.model.embed_tokens is target_embed


def test_no_pp_reuses_equal_target_embedding(mtp):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    assert loaded == set(dict(mtp.named_parameters()))
    target_embed = nn.Embedding.from_pretrained(embedding)
    eagle_utils.maybe_share_target_embed(mtp, mtp.model, SimpleNamespace(embed_tokens=target_embed))
    assert mtp.model.embed_tokens is target_embed


def test_missing_checkpoint_embedding_is_rejected_without_target_copy(mtp):
    mtp.load_weights([_mtp_weight()])
    assert not mtp.has_own_embed_tokens
    with pytest.raises(RuntimeError, match="needs the target input embedding"):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, SimpleNamespace(embed_tokens=PPMissingLayer()))


@pytest.mark.parametrize("shared_first", [False, True])
def test_mtp_specific_embedding_takes_precedence(mtp, shared_first):
    shared = "model.embed_tokens.weight", torch.ones(8, 4)
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    weights = [shared, own] if shared_first else [own, shared]
    mtp.load_weights([*weights, _mtp_weight()])
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])
    assert mtp.has_own_embed_tokens


def test_embedding_does_not_hide_missing_mtp_layer(mtp):
    with pytest.raises(ValueError, match="layer 45 weights missing"):
        mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])


@pytest.mark.parametrize("dummy_cold_start", [False, True])
def test_strict_loader_and_reload_preserve_shared_embedding(mtp, tmp_path, dummy_cold_start):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    save_file(
        {"model.embed_tokens.weight": embedding, "model.layers.45.enorm.weight": torch.ones(4)},
        tmp_path / "model.safetensors",
    )
    model_cfg = SimpleNamespace(
        model=str(tmp_path), revision=None, quantization=None, is_moe=False, multimodal_config=None
    )
    if not dummy_cold_start:
        loader = DefaultModelLoader(
            LoadConfig(load_format="safetensors", model_loader_extra_config={"enable_weights_track": True})
        )
        with set_current_vllm_config(VllmConfig()):
            loader.load_weights(mtp, model_cfg)
        assert not mtp.has_own_embed_tokens and mtp.model.embed_tokens is None

    target_embed = nn.Embedding.from_pretrained(embedding)
    token_ids = torch.tensor([0, 3])
    eagle_utils.maybe_share_target_embed(mtp, mtp.model, SimpleNamespace(embed_tokens=target_embed))
    assert mtp.model.embed_tokens is target_embed

    enorm_v2 = torch.full((4,), 3.0)
    save_file(
        {"model.embed_tokens.weight": embedding, "model.layers.45.enorm.weight": enorm_v2},
        tmp_path / "model.safetensors",
    )
    reload_loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    mtp.load_weights(reload_loader.get_all_weights(model_cfg, mtp))
    assert not mtp.has_own_embed_tokens and mtp.model.embed_tokens is target_embed
    torch.testing.assert_close(mtp.model.layers["45"].enorm.weight, enorm_v2)
    torch.testing.assert_close(mtp.embed_input_ids(token_ids), target_embed(token_ids))
