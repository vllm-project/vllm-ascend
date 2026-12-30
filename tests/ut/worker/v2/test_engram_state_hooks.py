# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Engram uses the model's SWA metadata and the standard graph replay paths."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import is_forward_context_available
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.models.deepseek_v41 import model as model_mod


@pytest.fixture
def engram_model(monkeypatch):
    model = model_mod.DeepseekV41Model.__new__(model_mod.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(engram_layer_ids=[0], image_token_id=100)
    model.engram_swa_prefix = "model.layers.0.swa_cache"
    model.engram_hash = Mock()
    model.engram_hash.ensure_cache.return_value = True
    model.engram_hash.hash_tokens.return_value = torch.ones(2, 1, 3, dtype=torch.int32), torch.ones(2, dtype=torch.bool)
    table = SimpleNamespace(layer_hash_index=0)
    model.layers = [SimpleNamespace(engram=Mock(embed_tokens=table))]
    model.engram_dp_shared_memory = True
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda hashes, **kwargs: hashes)
    metadata = {model.engram_swa_prefix: SimpleNamespace(query_start_loc=torch.tensor([0, 2]))}
    context = SimpleNamespace(attn_metadata=metadata, is_padding=torch.zeros(2, dtype=torch.bool))
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    return model


def test_mrv2_hashes_without_slot_metadata(engram_model):
    history = torch.zeros((1, 3), dtype=torch.int32)
    mask, hashes = engram_model._prepare_engram(torch.arange(2), torch.arange(2), history)
    args = engram_model.engram_hash.hash_tokens.call_args.args
    context = model_mod.get_forward_context()
    assert args[2] is context.attn_metadata[engram_model.engram_swa_prefix].query_start_loc
    assert args[3] is history and args[4] is context.is_padding
    assert mask.all() and hashes is engram_model.engram_hash.hash_tokens.return_value[0]
    engram_model.layers[0].engram.prepare_embeddings.assert_called_once()


def test_mrv2_rejects_missing_history(engram_model):
    with pytest.raises(RuntimeError, match="lookback_token_ids"):
        engram_model._prepare_engram(torch.arange(2), torch.arange(2), None)


@pytest.mark.parametrize("updatable", [False, True])
@pytest.mark.parametrize("failure", [None, "replay"])
def test_full_replay_finishes_metadata_without_a_forward_context(monkeypatch, updatable, failure):
    from vllm_ascend.worker.v2 import aclgraph_utils as graph_mod

    manager = graph_mod.ModelAclGraphManager.__new__(graph_mod.ModelAclGraphManager)
    manager.update_stream = Mock()
    manager.recovery_replayed_graphs = None
    metadata = Mock()
    manager.model_runner = SimpleNamespace(model_state=SimpleNamespace(attn_metadata={}, device_metadata=metadata))

    def replay(*args):
        assert not is_forward_context_available()
        if failure:
            raise RuntimeError(failure)
        return "result"

    manager._updatable_graph_replay = replay
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8)
    manager.graphs = {desc: SimpleNamespace(tasks=[object()] if updatable else [])}
    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "run_fullgraph", replay)
    if failure is None:
        assert manager.run_fullgraph(desc) == "result"
    else:
        with pytest.raises(RuntimeError, match=failure):
            manager.run_fullgraph(desc)
    metadata.finish_replay.assert_called_once_with()


@pytest.mark.parametrize("use_breakable", [True, False])
def test_pw_replay_preserves_model_inputs(monkeypatch, use_breakable):
    from vllm_ascend.worker.v2 import aclgraph_utils as graph_mod

    metadata = Mock()
    manager = graph_mod.ModelAclGraphManager.__new__(graph_mod.ModelAclGraphManager)
    manager.use_breakable_cg = use_breakable
    manager.model_runner = SimpleNamespace(model_state=SimpleNamespace(device_metadata=metadata))
    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "run_pw_graph", lambda _self, model, inputs: inputs)
    rows = torch.ones(4)
    model_inputs = {"lookback_token_ids": rows}
    result = manager.run_pw_graph(object(), model_inputs)
    assert result["lookback_token_ids"] is rows
    if use_breakable:
        metadata.finish.assert_called_once_with()
    else:
        metadata.finish.assert_not_called()


def test_pw_replay_finishes_metadata_on_failure(monkeypatch):
    from vllm_ascend.worker.v2 import aclgraph_utils as graph_mod

    metadata = Mock()
    manager = graph_mod.ModelAclGraphManager.__new__(graph_mod.ModelAclGraphManager)
    manager.use_breakable_cg = True
    manager.model_runner = SimpleNamespace(model_state=SimpleNamespace(device_metadata=metadata))
    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "run_pw_graph", Mock(side_effect=RuntimeError("replay")))
    with pytest.raises(RuntimeError, match="replay"):
        manager.run_pw_graph(object(), {})
    metadata.finish.assert_called_once_with()
