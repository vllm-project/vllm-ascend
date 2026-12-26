# SPDX-License-Identifier: Apache-2.0
"""Defer Mooncake control I/O until the first peer operation."""

from __future__ import annotations

import threading
from functools import partial
from types import FunctionType
from typing import Any


class LazyControlClient:
    def __init__(self, factory: Any, timeout_ms: int) -> None:
        self._factory = factory
        self._timeout_ms = timeout_ms
        self._lock = threading.Lock()
        self._client: Any = None
        self._closed = False

    def _get(self) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("EC control client is closed")
            if self._client is None:
                self._client = self._factory(self._timeout_ms)
            return self._client

    def request(self, addr: str, payload: Any) -> Any:
        return self._get().request(addr, payload)

    def discover_shards(self, base_addr: str) -> list[str] | None:
        return self._get().discover_shards(base_addr)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            client = self._client
        if client is not None:
            client.close()


def init_with_lazy_control(init: Any, config: Any) -> None:
    """Supply a private client factory to the upstream Python constructor.

    Both upstream constructors call the module-level ControlClient directly.
    Keep the override local to this call, including the client passed to
    EventInbox. Never patch module globals during concurrent construction.
    """
    func = init.__func__
    namespace = func.__globals__
    if "ControlClient" not in namespace:
        init(config)
        return
    factory = partial(LazyControlClient, namespace["ControlClient"])
    isolated_init = FunctionType(
        func.__code__, {**namespace, "ControlClient": factory}, func.__name__, func.__defaults__, func.__closure__
    )
    isolated_init.__kwdefaults__ = func.__kwdefaults__
    isolated_init(init.__self__, config)
