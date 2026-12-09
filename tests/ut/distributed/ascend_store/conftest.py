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
