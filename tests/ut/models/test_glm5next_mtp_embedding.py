# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP shares the target embedding under PP unless the checkpoint ships its own."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload import direct
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    _model_to_pp_missing_layer_names,
    get_pp_missing_layer_names,
    is_pp_missing_parameter,
)
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import mtp as mtp_module
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode import target_embed_utils
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


def _draft_pp_context(pp_size):
    if vllm_version_is("0.35.0"):
        return patch.object(eagle_utils, "in_single_pp_stage", return_value=pp_size > 1)
    return nullcontext()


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
    target = SimpleNamespace(embed_tokens=target_embed)
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.model = mtp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    spec._target_pp_group = SimpleNamespace(world_size=2, is_last_rank=True, is_first_rank=False)
    with patch.object(target_embed_utils, "in_single_pp_stage", return_value=True):
        spec.free_unused_weights(SimpleNamespace(model=target, lm_head=nn.Linear(4, 8, bias=False)))
    assert target.embed_tokens is target_embed
    assert mtp.model.embed_tokens is target_embed


def test_no_pp_reuses_equal_target_embedding(mtp):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    assert loaded == set(dict(mtp.named_parameters()))
    target_embed = nn.Embedding.from_pretrained(embedding)
    target = SimpleNamespace(embed_tokens=target_embed)
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.model = mtp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    spec._target_pp_group = None
    spec.free_unused_weights(SimpleNamespace(model=target, lm_head=nn.Linear(4, 8, bias=False)))
    assert target.embed_tokens is target_embed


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
    # Under PP > 1 last stage, free_unused_weights releases the unused target copy
    # even while running inside single_pp_stage().
    target_inner = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(shared[1]))
    target_model = SimpleNamespace(model=target_inner, lm_head=nn.Linear(4, 8, bias=False))
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.model = mtp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    spec._target_pp_group = SimpleNamespace(world_size=2, is_last_rank=True, is_first_rank=False)
    with patch.object(target_embed_utils, "in_single_pp_stage", return_value=True):
        spec.free_unused_weights(target_model)
    assert isinstance(target_inner.embed_tokens, PPMissingLayer)
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])


def test_embedding_does_not_hide_missing_mtp_layer(mtp):
    with pytest.raises(ValueError, match="layer 45 weights missing"):
        mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])


def test_free_unused_weights_invalidates_pp_cache_and_reload_metadata(mtp, monkeypatch):
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    mtp.load_weights([own, _mtp_weight()])

    shared_emb = nn.Embedding(8, 4)
    target_inner = nn.Module()
    target_inner.embed_tokens = shared_emb
    target_model = nn.Module()
    target_model.model = target_inner
    # Register a surviving alias to the same embedding module to verify we only
    # drop parameter paths that actually disappear after replacing embed_tokens.
    target_model.alias = shared_emb
    target_model.lm_head = nn.Linear(4, 8, bias=False)
    target_model._ckpt_owner = object()
    target_model._required_params = {"model.embed_tokens.weight", "alias.weight", "lm_head.weight"}
    target_model._ckpt_param_names = frozenset({"model.embed_tokens.weight", "alias.weight", "lm_head.weight"})

    physical_pp = SimpleNamespace(world_size=2, is_last_rank=True, is_first_rank=False)
    single_pp = SimpleNamespace(world_size=1, is_last_rank=True, is_first_rank=True)
    monkeypatch.setattr(parallel_state, "_PP", physical_pp)
    monkeypatch.setattr(parallel_state, "_PP_SINGLE_STAGE", single_pp)

    class _BaseSpec:
        def __init__(self, vllm_config, model):
            self.vllm_config = vllm_config
            self.model = model

        def free_unused_weights(self, target_model):
            del target_model

    class _CleanupSpec(target_embed_utils.TargetEmbedCleanupMixin, _BaseSpec):
        pass

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    # Capture physical PP group outside single_pp_stage(), matching ModelRunner.__init__.
    spec = _CleanupSpec(vllm_config, mtp)
    assert spec._target_pp_group is physical_pp

    try:
        # Warm the PP-missing layer cache before releasing embed_tokens.
        assert get_pp_missing_layer_names(target_model) == []
        assert get_pp_missing_layer_names(target_inner) == []
        assert not is_pp_missing_parameter("model.embed_tokens.weight", target_model)
        assert not is_pp_missing_parameter("embed_tokens.weight", target_inner)

        with parallel_state.single_pp_stage():
            assert parallel_state.in_single_pp_stage()
            spec.free_unused_weights(target_model)

        assert isinstance(target_inner.embed_tokens, PPMissingLayer)
        assert is_pp_missing_parameter("model.embed_tokens.weight", target_model)
        assert is_pp_missing_parameter("embed_tokens.weight", target_inner)
        assert not is_pp_missing_parameter("alias.weight", target_model)
        assert not is_pp_missing_parameter("lm_head.weight", target_model)
        assert target_model._required_params == {"alias.weight", "lm_head.weight"}
        assert type(target_model._required_params) is set
        assert target_model._ckpt_param_names == frozenset({"alias.weight", "lm_head.weight"})
        assert type(target_model._ckpt_param_names) is frozenset

        # Surviving alias must still be enforced by direct reload completeness check.
        model_cfg = SimpleNamespace(sleep_preserve_parameter_names=())
        target_model._loaded_params = {"lm_head.weight"}
        with pytest.raises(RuntimeError, match="alias.weight"):
            direct._check_update_complete(target_model, model_cfg)
        target_model._loaded_params = {"alias.weight", "lm_head.weight"}
        direct._check_update_complete(target_model, model_cfg)
    finally:
        _model_to_pp_missing_layer_names.pop(id(target_model), None)
        _model_to_pp_missing_layer_names.pop(id(target_inner), None)


def test_strict_loader_and_second_reload_preserve_shared_embedding(mtp, tmp_path):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    enorm_v1 = torch.ones(4)
    save_file(
        {"model.embed_tokens.weight": embedding, "model.layers.45.enorm.weight": enorm_v1},
        tmp_path / "model.safetensors",
    )
    loader = DefaultModelLoader(
        LoadConfig(load_format="safetensors", model_loader_extra_config={"enable_weights_track": True})
    )
    model_cfg = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        quantization=None,
        is_moe=False,
        multimodal_config=None,
    )
    # Cold start under strict tracking: placeholder embed_tokens is dropped cleanly.
    with set_current_vllm_config(VllmConfig()):
        loader.load_weights(mtp, model_cfg)
    assert not mtp.has_own_embed_tokens
    assert mtp.model.embed_tokens is None

    target_embed = nn.Embedding.from_pretrained(embedding)
    token_ids = torch.tensor([0, 3])
    expected_embeds = target_embed(token_ids)
    target = SimpleNamespace(embed_tokens=target_embed)
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed

    # Second disk reload via DefaultModelLoader (main reload/inplace path does not
    # re-run maybe_share_target_embed): shared target embedding must stay intact.
    enorm_v2 = torch.full((4,), 3.0)
    save_file(
        {"model.embed_tokens.weight": embedding, "model.layers.45.enorm.weight": enorm_v2},
        tmp_path / "model.safetensors",
    )
    reload_loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    mtp.load_weights(reload_loader.get_all_weights(model_cfg, mtp))
    assert not mtp.has_own_embed_tokens
    assert mtp.model.embed_tokens is target_embed
    torch.testing.assert_close(mtp.model.layers["45"].enorm.weight, enorm_v2)
    torch.testing.assert_close(mtp.embed_input_ids(token_ids), expected_embeds)


def test_dummy_cold_start_first_disk_reload_preserves_shared_embedding(mtp, tmp_path):
    """Dummy cold start skips load_weights(); the first disk reload must keep shared embed_tokens."""
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    enorm_reloaded = torch.full((4,), 5.0)
    save_file(
        {"model.embed_tokens.weight": embedding, "model.layers.45.enorm.weight": enorm_reloaded},
        tmp_path / "model.safetensors",
    )
    target_embed = nn.Embedding.from_pretrained(embedding)
    token_ids = torch.tensor([1, 4])
    expected_embeds = target_embed(token_ids)
    target = SimpleNamespace(embed_tokens=target_embed)

    # Dummy cold start never calls mtp.load_weights(), then shares target_embed.
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed

    # First disk reload (as in reload/inplace.py): placeholder identity no longer
    # matches, so shared target_embed must remain bound and callable.
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    model_cfg = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        quantization=None,
        is_moe=False,
        multimodal_config=None,
    )
    mtp.load_weights(loader.get_all_weights(model_cfg, mtp))
    assert not mtp.has_own_embed_tokens
    assert mtp.model.embed_tokens is target_embed
    torch.testing.assert_close(mtp.model.layers["45"].enorm.weight, enorm_reloaded)
    torch.testing.assert_close(mtp.embed_input_ids(token_ids), expected_embeds)
