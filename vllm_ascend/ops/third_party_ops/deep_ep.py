# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to DeepEP's Engram buffer operators and capability probes."""

from __future__ import annotations

import inspect
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "deep_ep"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``deep_ep`` package is installed."""
    return _library.is_available()


def get_op(name: str) -> Any:
    """Return an operator exported by ``deep_ep``."""
    return _library.get_op(name)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    return _library.find_op(name)


def get_engram_buffer() -> Any:
    return get_op("EngramBuffer")


def get_physical_domain_size(group: Any) -> tuple[int, int]:
    return get_op("get_physical_domain_size")(group)


def host_storage_supported() -> bool:
    """Return whether the installed deep_ep wheel supports host Engram storage."""
    try:
        module = _library.import_module()
    except (ImportError, ThirdPartyOpsUnavailableError):
        return False
    buffer = getattr(module, "EngramBuffer", None)
    domain_size = getattr(module, "get_physical_domain_size", None)
    if buffer is None or domain_size is None:
        return False
    explicit = getattr(buffer, "SUPPORTS_CPU_RDMA_STORAGE", None)
    if isinstance(explicit, bool):
        return explicit
    try:
        sig = inspect.signature(buffer.__init__)
    except (TypeError, ValueError):
        return False
    if "use_cpu_rdma_storage" not in sig.parameters:
        return False
    # Upstream DeepEP-Ascend v1.1 accepts use_cpu_rdma_storage but rejects True
    # at the top of __init__. Probe with zero sizes so a compatible build fails
    # argument validation without touching NPU or distributed state.
    try:
        buffer(
            group=None,
            num_gpu_bytes=0,
            num_rdma_storage_bytes=0,
            use_cpu_rdma_storage=True,
            num_allocated_qps=0,
            qp_depth=0,
        )
    except (NotImplementedError, TypeError):
        return False
    except Exception:
        return True
    return False


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_engram_buffer",
    "get_op",
    "get_physical_domain_size",
    "host_storage_supported",
    "is_available",
]
