# SPDX-License-Identifier: Apache-2.0
"""Runtime DP padding is distinct from profiling and graph capture."""

from contextlib import contextmanager
from contextvars import ContextVar

_idle = ContextVar("idle_dp_rank", default=False)


@contextmanager
def idle_dp_rank():
    token = _idle.set(True)
    try:
        yield
    finally:
        _idle.reset(token)


def is_idle_dp_rank() -> bool:
    return _idle.get()
