# SPDX-License-Identifier: Apache-2.0
"""Model-state graph selection and inherited runtime policy."""

from importlib.util import find_spec
from types import SimpleNamespace
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import Mock

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.hy_v4_flash import config as flash_config
from vllm_ascend.models.hy_v4_flash.model_state import FlashAclGraphManager as Manager
from vllm_ascend.models.hy_v4_flash.model_state import FlashModelState as State
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def make_state(**fields):
    state = cast(Any, State.__new__(State))
    state.__dict__.update(fields)
    return state


def Graph(tasks=(), providers=None):
    return Mock(spec=UpdatableGraph, tasks=list(tasks), provider_sizes=providers or {})


@pytest.fixture(autouse=True)
def replay_boundary(monkeypatch):
    def replay(manager, desc):
        manager.selected = manager.graphs[desc]
        if getattr(manager, "fail", False):
            raise RuntimeError("replay failed")
        return manager.selected

    monkeypatch.setattr(ModelAclGraphManager, "run_fullgraph", replay)
    monkeypatch.setattr(AscendModelState, "prepare_attn", lambda self, batch, *a, **kw: batch)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("length", [2048, 2049])
def test_capture_selection_uses_metadata_and_restores_graph_on_failure(length, fail):
    state = make_state(attn_metadata={"layer": NS(seq_lens=(length, length))})
    manager = cast(Any, Manager.__new__(Manager))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=12, num_reqs=2)
    long_graph, short_graph = Graph(), Graph()
    manager.graphs = {desc: long_graph}
    manager._short_graphs = {desc: short_graph}
    manager._short_limits = {"layer": 2048}
    manager.model_runner = NS(model_state=state)
    manager.fail = fail
    expected = short_graph if length <= 2048 else long_graph
    if fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            manager.run_fullgraph(desc)
    else:
        assert manager.run_fullgraph(desc) is expected
    assert manager.selected is expected and manager.graphs[desc] is long_graph


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize("ascend_950", [True, False])
def test_decode_policy_distinguishes_mixed_service_from_kv_consumer(monkeypatch, role, ascend_950):
    config = SimpleNamespace(kv_transfer_config=None if role is None else SimpleNamespace(kv_role=role))
    monkeypatch.setattr(flash_config, "is_950", lambda: ascend_950)
    assert flash_config.is_decode_consumer(config) == (role == "kv_consumer")
    assert flash_config.uses_decode_fusions(config) == (ascend_950 and role != "kv_producer")
