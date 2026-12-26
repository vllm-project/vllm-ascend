# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-local TileLang factories and metadata-only registration of the codec."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from math import prod
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor
from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel


@dataclass(frozen=True)
class _Key:
    module: str
    builder: str
    options: tuple
    specs: tuple = ()


class _CodecJit(AscendTileLangJitKernel[_Key]):
    """Shapes and strides reproduce launches without reading real cache addresses."""

    def __init__(self):
        super().__init__()
        self._implementations: dict[tuple, Any] = {}

    def kernel(self, key: _Key):
        name = (key.module, key.builder, key.options)
        if name not in self._implementations:
            factory = getattr(import_module(f".kernels.{key.module}", __package__), key.builder)
            self._implementations[name] = factory(*key.options)
        return self._implementations[name]

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
        args = tuple(
            make_tilelang_warmup_tensor(dtype, *shape, strides=strides) for dtype, shape, strides in compile_key.specs
        )
        return {"key": compile_key, "args": args}

    @kernel_launcher
    def __call__(self, key: _Key, args: tuple):
        return (key,), args


@cache
def _worker(device: torch.device) -> _CodecJit:
    return _CodecJit()


@dataclass
class _Plan:
    device: torch.device
    keys: dict[_Key, None] = field(default_factory=dict)
    sizes: dict[tuple[str, torch.dtype], int] = field(default_factory=dict)


_plan: ContextVar[_Plan | None] = ContextVar("nova_kv_plan", default=None)


def worker_device(device: torch.device) -> torch.device:
    """Use the target geometry while tracing calls with shape-only tensors."""
    plan = _plan.get()
    return plan.device if plan is not None else device


def launch(module: str, builder: str, options: tuple, args: tuple) -> None:
    plan = _plan.get()
    if plan is not None:
        specs = tuple((t.dtype, tuple(t.shape), t.stride()) for t in args)
        plan.keys[_Key(module, builder, options, specs)] = None
        return
    _worker(args[0].device)(_Key(module, builder, options), args)


def _scratch(device: torch.device) -> dict:
    return current_workspace_manager().get_persistent_resource(("nova_kv_codec", device), dict)


def empty(name: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Borrow non-escaping temporary storage in this workspace lane only."""
    key = name, dtype
    plan = _plan.get()
    if plan is not None:
        plan.sizes[key] = max(plan.sizes.get(key, 0), prod(shape))
        return torch.empty(shape, dtype=dtype, device="meta")
    if device.type == "npu" and is_workspace_manager_initialized():
        buf = _scratch(device).get(key)
        if buf is not None and buf.numel() >= prod(shape):
            return buf[: prod(shape)].view(shape)
    # Standalone operators and larger eager prefill chunks have no decode reservation.
    return torch.empty(shape, dtype=dtype, device=device)


@contextmanager
def plan_codec(device: torch.device, *, reserve: bool = False) -> Iterator[None]:
    """Replay public wrappers on meta tensors for scratch sizing or JIT registration."""
    plan = _Plan(device)
    token = _plan.set(plan)
    try:
        yield
    finally:
        _plan.reset(token)
    if reserve:
        buffers = _scratch(device)
        for key, size in plan.sizes.items():
            if key not in buffers or buffers[key].numel() < size:
                buffers[key] = torch.empty(size, dtype=key[1], device=device)
    elif plan.keys:
        _worker(device).register_warmup(tuple(plan.keys))
