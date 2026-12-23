# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP must load a local embedding when the target's PP stage has none."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.model_loader.reload import direct, finish_reload, record_metadata_for_reloading, start_reload
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import mtp as mtp_module


def _draft_pp_context(pp_size):
    # vLLM main gates on in_single_pp_stage(); v0.34.0 reads the PP group size.
    if hasattr(eagle_utils, "in_single_pp_stage"):
        return patch.object(eagle_utils, "in_single_pp_stage", return_value=pp_size > 1)
    return patch.object(eagle_utils, "get_pp_group", return_value=SimpleNamespace(world_size=pp_size))


@pytest.fixture
def mtp():
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1, n_routed_experts=0)
    model.is_rot_weight_used = False
    model.model = nn.Module()
    model.model.mtp_start_layer_idx = 45
    model.model.num_mtp_layers = 1
    model.model.embed_tokens = nn.Embedding(8, 4)
    model.model.embed_tokens.weight.data.fill_(float("nan"))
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
    assert "model.embed_tokens.weight" in loaded
    assert mtp.has_own_embed_tokens
    torch.testing.assert_close(mtp.model.embed_tokens.weight, embedding)
    local_embedding = mtp.model.embed_tokens
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is local_embedding


def test_no_pp_reuses_equal_target_embedding(mtp):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    target = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(embedding))
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target.embed_tokens


def test_missing_checkpoint_embedding_is_rejected_without_target_copy(mtp):
    mtp.load_weights([_mtp_weight()])
    assert not mtp.has_own_embed_tokens
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    with (
        _draft_pp_context(2),
        pytest.raises(RuntimeError, match="needs the target input embedding"),
    ):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)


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


@pytest.mark.parametrize(
    ("reload_mode", "use_draft_embedding"),
    [("direct", False), ("layerwise", False), ("direct", True), ("layerwise", True)],
    ids=["direct-shared", "layerwise-shared", "direct-draft-first", "layerwise-draft-first"],
)
def test_reload_accepts_embedding_before_draft_layer(mtp, monkeypatch, reload_mode, use_draft_embedding):
    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    model_config = SimpleNamespace(word_embeddings_untied_by_checkpoint=False, quantization=None)
    device = torch.device("cpu")
    shared = "model.embed_tokens.weight"
    embedding_name = "model.layers.45.embed_tokens.weight" if use_draft_embedding else shared
    initial_embedding = torch.ones(8, 4)
    layer_name, initial_layer = _mtp_weight()
    record_metadata_for_reloading(mtp)
    if reload_mode == "direct" and hasattr(direct, "track_loaded_params"):
        direct.track_loaded_params(mtp)
    mtp.load_weights([(embedding_name, initial_embedding), (layer_name, initial_layer)])
    process_weights_after_loading(mtp, model_config, device)
    embedding_ptr = mtp.model.embed_tokens.weight.data_ptr()

    embedding = initial_embedding * 2
    layer = initial_layer * 3
    start_reload(mtp)
    mtp.load_weights([(embedding_name, embedding)])
    if use_draft_embedding:
        mtp.load_weights([(shared, torch.zeros_like(embedding))])
    mtp.load_weights([(layer_name, layer)])
    finish_reload(mtp, model_config, device)

    torch.testing.assert_close(mtp.model.embed_tokens.weight, embedding)
    torch.testing.assert_close(mtp.model.layers["45"].enorm.weight, layer)
    assert mtp.model.embed_tokens.weight.data_ptr() == embedding_ptr
    assert mtp.has_own_embed_tokens


def test_cold_load_rejects_unpaired_fp8_indexer_weight(mtp):
    weight = "model.layers.45.self_attn.indexer.wk.weight", torch.empty(1, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match=r"indexer\.wk\.weight_scale_inv"):
        mtp.load_weights([_mtp_weight(), weight])


@pytest.mark.parametrize("reload_mode", ["direct", "layerwise"])
def test_non_first_layer_embedding_does_not_suppress_shared_embedding(monkeypatch, reload_mode):
    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=2, n_routed_experts=0)
    model.is_rot_weight_used = False
    model.model = nn.Module()
    model.model.mtp_start_layer_idx = 45
    model.model.num_mtp_layers = 2
    model.model.embed_tokens = nn.Embedding(8, 4)
    model.model.embed_tokens.weight.data.fill_(-1.0)
    layers = {}
    for layer_idx in ("45", "46"):
        layer = nn.Module()
        layer.enorm = nn.LayerNorm(4, bias=False)
        layers[layer_idx] = layer
    model.model.layers = nn.ModuleDict(layers)

    model_config = SimpleNamespace(word_embeddings_untied_by_checkpoint=False, quantization=None)
    device = torch.device("cpu")
    layer46_embedding = ("model.layers.46.embed_tokens.weight", torch.full((8, 4), 9.0))
    initial_shared = torch.ones(8, 4)
    layer45_weight = ("model.layers.45.enorm.weight", torch.ones(4))
    layer46_weight = ("model.layers.46.enorm.weight", torch.ones(4))
    inv_freq = ("model.layers.45.self_attn.rotary_emb.inv_freq", torch.zeros(4))
    record_metadata_for_reloading(model)
    if reload_mode == "direct" and hasattr(direct, "track_loaded_params"):
        direct.track_loaded_params(model)
    with patch.object(mtp_module, "fused_moe_make_expert_params_mapping", return_value=[]):
        loaded = model.load_weights(
            [
                inv_freq,
                layer46_embedding,
                ("model.embed_tokens.weight", initial_shared),
                layer45_weight,
                layer46_weight,
            ]
        )
        process_weights_after_loading(model, model_config, device)
        assert inv_freq[0] not in loaded
        torch.testing.assert_close(model.model.embed_tokens.weight, initial_shared)
        assert not model._checkpoint_has_layer_embedding
        assert model.has_own_embed_tokens

        updated_shared = initial_shared * 2
        start_reload(model)
        model.load_weights([inv_freq, layer46_embedding])
        model.load_weights([("model.embed_tokens.weight", updated_shared)])
        model.load_weights([layer45_weight, layer46_weight])
        finish_reload(model, model_config, device)

    torch.testing.assert_close(model.model.embed_tokens.weight, updated_shared)
    assert not model._checkpoint_has_layer_embedding
