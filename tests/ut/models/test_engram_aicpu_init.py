# SPDX-License-Identifier: Apache-2.0
"""AICPU startup must complete before any foreign BM mapping is constructed."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import common, embedding, shared_pool


@pytest.fixture
def helper(monkeypatch):
    backend = ModuleType("vllm_ascend.attention.mixed_quant_sparse_flash_mla")
    op = Mock()
    monkeypatch.setattr(backend, "_get_mixed_quant_sparse_flash_mla_ops", lambda: (None, op), raising=False)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, **kwargs: tensor(values, dtype=kwargs["dtype"]))
    synchronize = Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0, synchronize=synchronize), raising=False)
    common.warmup_shared_engram_aicpu.cache_clear()
    yield common.warmup_shared_engram_aicpu, op, synchronize
    common.warmup_shared_engram_aicpu.cache_clear()


def test_scheduler_is_synchronized_once_before_reuse(helper):
    warm, op, synchronize = helper
    calls = []
    op.side_effect = lambda *args, **kwargs: calls.append("metadata")
    synchronize.side_effect = lambda: calls.append("synchronize")
    warm()
    warm()
    assert calls == ["metadata", "synchronize"]
    assert op.call_args.args == (64, 1, 512, 3)
    torch.testing.assert_close(op.call_args.kwargs["seqused_ori_kv"], torch.tensor([128], dtype=torch.int32))


def test_failed_startup_is_not_cached(helper):
    warm, op, synchronize = helper
    op.side_effect = RuntimeError("scheduler startup failed")
    with pytest.raises(RuntimeError, match="scheduler startup"):
        warm()
    synchronize.assert_not_called()
    op.side_effect = None
    warm()
    assert op.call_count == 2
    synchronize.assert_called_once()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_real_allocator_orders_startup_before_client_creation(monkeypatch, helper, failed, sharded):
    _, op, synchronize = helper
    calls = []

    def start(*args, **kwargs):
        calls.append("metadata")
        if failed:
            raise RuntimeError("scheduler startup failed")

    class Client:
        manifest = {"shard": {"index": 0, "count": 1}}

        def __init__(self, *args, **kwargs):
            calls.append("client")

        def view(self, key, start, end, *, rows, width, dtype):
            calls.append(key)
            return SimpleNamespace(tensor=torch.empty((end - start, width), dtype=dtype))

        def close(self):
            calls.append("close")

    class ShardedClient(Client):
        def __init__(self, *args, **kwargs):
            calls.append("sharded-client")

    op.side_effect = start
    synchronize.side_effect = lambda: calls.append("synchronize")
    monkeypatch.setattr(shared_pool, "SharedPoolClient", Client)
    monkeypatch.setattr(shared_pool, "ShardedPoolClient", ShardedClient)
    monkeypatch.setattr(embedding, "get_tp_group", lambda: SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(embedding, "in_the_same_node_as", lambda group: [True])
    monkeypatch.setattr(embedding, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(embedding, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(embedding, "get_engram_dp_group", lambda: None)
    monkeypatch.setattr(embedding, "get_engram_dp_size", lambda: 1)
    cpu = torch.device("cpu")
    monkeypatch.setattr(torch, "device", lambda *_: cpu)

    def create_table():
        return embedding.AscendParallelEngramEmbedding(
            16,
            256,
            (16,),
            0,
            cpu_offload=True,
            shared_pool_endpoint=["pool0", "pool1"] if sharded else ["pool"],
            shared_pool_identity="identity",
            shared_pool_key="table",
        )

    if failed:
        with pytest.raises(RuntimeError, match="scheduler startup"):
            create_table()
        assert calls == ["metadata"]
    else:
        create_table()
        assert calls == [
            "metadata",
            "synchronize",
            "sharded-client" if sharded else "client",
            "table.weight",
            "table.scale",
        ]
