# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.lora import moe_residency
from vllm_ascend.worker.v2 import model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.fixture
def runner(monkeypatch):
    r = object.__new__(NPUModelRunner)
    r.model_state = SimpleNamespace()
    r.pcp_manager = None
    r._target_uses_flashmla = False
    r.lora_state = SimpleNamespace(lora_requests={})
    cache: dict[int, object] = {}
    slots = [None]
    manager = object.__new__(LRUCacheWorkerLoRAManager)
    manager._adapter_manager = SimpleNamespace(
        lora_slots=1, lora_index_to_id=slots, list_adapters=cache.copy, set_adapter_mapping=Mock()
    )

    def load(req):
        if req.load_inplace or req.lora_int_id not in cache:
            cache[req.lora_int_id] = object()
        slots[0] = req.lora_int_id
        return True

    manager.add_adapter = load
    r.lora_manager = manager
    model = torch.nn.Linear(1, 1)
    model._ascend_moe_lora_context = object()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2), lora_config=SimpleNamespace(max_loras=1)
    )
    monkeypatch.setattr(GPUModelRunner, "load_lora_model", lambda *args: model)
    monkeypatch.setattr(GPUModelRunner, "gather_batch_req_state", lambda *args: (None, None))
    monkeypatch.setattr(GPUModelRunner, "prepare_dummy_attn", lambda *args: (None, None))
    monkeypatch.setattr(model_runner.expert_offload, "prepare_batch", Mock())
    monkeypatch.setattr(moe_residency, "get_ep_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(moe_residency.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        moe_residency.dist,
        "all_gather_object",
        Mock(side_effect=lambda states, local, group: states.__setitem__(slice(None), [local, local])),
    )
    r.load_lora_model(model, config, torch.device("cpu"))
    assert r.lora_manager is manager
    return r


def _step(runner, *requests):
    runner.lora_state.lora_requests = dict(enumerate(requests))
    runner.gather_batch_req_state(SimpleNamespace(num_scheduled_tokens=range(len(requests))), False)
    ids = tuple(req.lora_int_id for req in requests) or (0,)
    runner._set_active_loras(ids, ids, set(requests))


def test_native_switch_and_cache_hit_after_base(runner):
    a = LoRARequest("A", 11, "/a")
    b = LoRARequest("B", 12, "/b")
    _step(runner)
    runner.add_lora(a)
    _step(runner, a)
    _step(runner, b)
    _step(runner, a)
    runner.add_lora(LoRARequest("A", 11, "/new", load_inplace=True))
    _step(runner, LoRARequest("A", 11, "/new"))
    gather = moe_residency.dist.all_gather_object
    assert gather.call_count == 5
    assert [c.args[1][0] for c in gather.call_args_list] == [
        None,
        ((11, "A", "/a", False), 0),
        ((12, "B", "/b", False), 0),
        ((11, "A", "/a", False), 0),
        ((11, "A", "/new", False), 1),
    ]
    with pytest.raises(ValueError, match="active slot"):
        _step(runner, a)


@pytest.mark.parametrize("peer", [None, ((12, "B", "/b", False), 0), ((11, "A", "/a", False), 1)])
def test_remote_slot_must_match_only_when_used(runner, peer):
    runner.add_lora(LoRARequest("A", 11, "/a"))
    moe_residency.dist.all_gather_object.side_effect = lambda states, local, group: states.__setitem__(
        slice(None), [local, (peer, False, True)]
    )
    _step(runner)
    with pytest.raises(ValueError, match="same active adapter"):
        _step(runner, LoRARequest("A", 11, "/a"))


def test_idle_joins_after_dispatch_and_warmup_skips(runner):
    gather = moe_residency.dist.all_gather_object
    runner.prepare_dummy_attn(None)
    gather.assert_not_called()
    gather.side_effect = lambda states, local, group: states.__setitem__(
        slice(None), [local, (((11, "A", "/a", False), 0), True, True)]
    )
    with runner._runtime_idle_dp_context(True):
        with pytest.raises(ValueError, match="same active adapter"):
            runner.prepare_dummy_attn(None)
        runner.add_lora(LoRARequest("A", 11, "/a"))
        runner.prepare_dummy_attn(None)
    assert gather.call_count == 2


def test_activation_error_participates_in_collective(runner):
    runner.lora_manager.add_adapter = Mock(side_effect=RuntimeError("load failed"))
    with pytest.raises(ValueError, match="activation failed"):
        _step(runner, LoRARequest("A", 11, "/a"))
    assert moe_residency.dist.all_gather_object.call_args.args[1][-1] is False
