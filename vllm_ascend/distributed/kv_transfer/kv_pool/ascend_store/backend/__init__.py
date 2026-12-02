#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import importlib
from collections.abc import Mapping
from typing import Any

DEFAULT_POOL_BACKEND = "mooncake"

backend_map: dict[str, dict[str, str]] = {
    "mooncake": {
        "name": "MooncakeBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend",
    },
    "memcache": {
        "name": "MemcacheBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend",
    },
    "mooncake_memfabric": {
        "name": "MooncakeMemFabricBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_memfabric",
    },
    "yuanrong": {
        "name": "YuanrongBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend",
    },
}


def _supported_backends() -> str:
    """Return the registered backend names for configuration error messages."""
    return ", ".join(sorted(backend_map))


def normalize_backend_name(value: Any) -> str:
    """Return the canonical registered name of the configured KV pool backend.

    Letter case and surrounding whitespace are not significant, matching how
    the ``backend`` key is documented in the deployment examples. An unusable
    value is rejected here, once: the connector, the scheduler and the worker
    all read the same key, so a name that one of them accepts and another
    rejects is a configuration dead end rather than a usable deployment.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"KV pool backend must be a string, got {type(value).__name__} {value!r}. "
            f"Supported backends: {_supported_backends()}."
        )
    backend_name = value.strip().lower()
    if backend_name not in backend_map:
        raise ValueError(f"Unsupported KV pool backend {value!r}. Supported backends: {_supported_backends()}.")
    return backend_name


def get_backend_class(backend_name: str) -> type[Any] | None:
    """Resolve a backend without constructing its store client, or None if unknown."""
    backend_name = backend_name.strip().lower()
    if backend_name not in backend_map:
        return None
    return _load_backend_class(backend_name)


def resolve_backend(extra_config: Mapping[str, Any]) -> tuple[str, type[Any]]:
    """Resolve the configured backend name and class, rejecting unknown names.

    The returned name is canonical, so callers can compare it against a
    backend name literally instead of re-normalizing the raw config value.
    """
    backend_name = normalize_backend_name(extra_config.get("backend", DEFAULT_POOL_BACKEND))
    return backend_name, _load_backend_class(backend_name)


def _load_backend_class(backend_name: str) -> type[Any]:
    """Import the class of a registered backend. Callers validate the name first."""
    backend = backend_map[backend_name]
    return getattr(importlib.import_module(backend["path"]), backend["name"])
