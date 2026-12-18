from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def register_core_cache_specs():
    # Local mock-env note: importing at fixture time (not module time) lets
    # _mock_deps install the vllm mocks first when running without a real
    # vLLM install; behavior with a real install is unchanged.
    from vllm.v1.core import single_type_kv_cache_manager

    # Older Core versions register built-in specs at import time. Newer ones
    # defer registration to engine startup, which connector unit tests bypass.
    register = getattr(single_type_kv_cache_manager, "register_all_kvcache_specs", None)
    if register is not None:
        register(MagicMock())


@pytest.fixture
def single_rank_pool_worker(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker

    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_world_size", lambda: 1)
    for name in ("get_pcp_group", "get_dcp_group"):
        monkeypatch.setattr(pool_worker, name, lambda: SimpleNamespace(world_size=1, rank_in_group=0))
