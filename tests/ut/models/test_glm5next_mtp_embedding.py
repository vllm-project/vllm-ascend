# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP must load a local embedding when the target's PP stage has none."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import mtp as mtp_module
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.worker import NPUWorker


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


@pytest.mark.parametrize("shared_first", [False, True])
def test_incremental_reload_validates_at_finish(mtp, shared_first):
    shared = "model.embed_tokens.weight", torch.ones(8, 4)
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    mtp.load_weights([own, _mtp_weight()])
    first, second = (shared, own) if shared_first else (own, shared)

    mtp.begin_incremental_checkpoint_load()
    mtp.load_weights([first])
    mtp.load_weights([second])
    mtp.load_weights([_mtp_weight()])
    mtp.process_weights_after_loading()

    assert mtp.has_own_embed_tokens
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])


def test_incomplete_retry_does_not_reuse_previous_update(mtp):
    mtp.load_weights([_mtp_weight()])
    mtp.begin_incremental_checkpoint_load()
    mtp.load_weights([_mtp_weight()])

    mtp.begin_incremental_checkpoint_load()
    mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])
    with pytest.raises(ValueError, match="layer 45 weights missing"):
        mtp.process_weights_after_loading()
    assert not mtp.has_own_embed_tokens


@pytest.mark.parametrize("missing_scale", [False, True])
def test_incremental_reload_rejects_unpaired_fp8_indexer_weight(mtp, missing_scale):
    layer_prefix = "model.layers.45.mtp_block.self_attn.indexer.wk"
    dtype = torch.float8_e4m3fn if missing_scale else torch.float32
    suffix = "weight" if missing_scale else "weight_scale_inv"
    missing = "weight_scale_inv" if missing_scale else "weight"
    mtp.begin_incremental_checkpoint_load()
    mtp.load_weights([_mtp_weight(), (f"{layer_prefix}.{suffix}", torch.empty(1, dtype=dtype))])
    with pytest.raises(ValueError, match=rf"indexer\.wk\.{missing}"):
        mtp.process_weights_after_loading()
    assert not mtp._pending_indexer_wk_fp8
    assert not hasattr(mtp, "_incrementally_loaded_weights")


@pytest.fixture
def worker(mtp):
    worker = NPUWorker.__new__(NPUWorker)
    worker._check_nz_disabled = Mock()
    worker._refresh_recurrent_gate_biases = Mock()
    worker.get_draft_model = Mock(return_value=mtp)
    worker.weight_transfer_engine = Mock()
    worker.model_runner = SimpleNamespace()
    worker.speculative_config = SimpleNamespace(draft_model_config=mtp.config, prefill_context_kv_only=False)
    worker.vllm_config = SimpleNamespace(speculative_config=worker.speculative_config)
    worker._weight_update_kv_cache_loan = ExitStack()
    worker._kv_cache_reclaimable = False
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    return worker


def test_aborted_draft_update_does_not_skip_checkpoint_embedding(worker, mtp):
    worker.start_draft_weight_update()
    mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])
    worker.weight_transfer_engine.update_weights.side_effect = RuntimeError("transfer aborted")
    with pytest.raises(RuntimeError, match="transfer aborted"):
        worker.update_weights({})
    assert not worker._weight_update_active
    assert worker.has_incomplete_weight_update()
    assert not hasattr(mtp, "_incrementally_loaded_weights")

    embedding = torch.full((8, 4), 2.0)
    mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    torch.testing.assert_close(mtp.model.embed_tokens.weight, embedding)
    with pytest.raises(ValueError, match="weights missing"):
        mtp.load_weights([("model.embed_tokens.weight", embedding)])


def test_draft_update_begin_failure_ends_worker_session(worker, mtp):
    def fail_after_begin():
        begin()
        raise RuntimeError("draft preparation failed")

    begin = mtp.begin_incremental_checkpoint_load
    with (
        patch.object(mtp, "begin_incremental_checkpoint_load", side_effect=fail_after_begin),
        pytest.raises(RuntimeError, match="draft preparation failed"),
    ):
        worker.start_draft_weight_update()
    assert not worker._weight_update_active
    assert not hasattr(mtp, "_incrementally_loaded_weights")
    worker.weight_transfer_engine.reset_weight_update_target.assert_called_once_with()


def test_failed_draft_finish_requires_a_new_session(worker, mtp, monkeypatch):
    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(gpu_worker, "direct_reload_enabled", lambda: False)
    worker.start_draft_weight_update()
    worker.weight_transfer_engine.finish_weight_update.side_effect = mtp.process_weights_after_loading
    with pytest.raises(ValueError, match="weights missing"):
        worker.finish_weight_update()
    with pytest.raises(RuntimeError, match="without a matching start"):
        worker.finish_weight_update()
    assert worker.has_incomplete_weight_update()
    worker.weight_transfer_engine.finish_weight_update.assert_called_once_with()
