from types import SimpleNamespace

import pytest


@pytest.fixture
def single_rank_pool_worker(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker

    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_world_size", lambda: 1)
    for name in ("get_pcp_group", "get_dcp_group"):
        monkeypatch.setattr(pool_worker, name, lambda: SimpleNamespace(world_size=1, rank_in_group=0))
