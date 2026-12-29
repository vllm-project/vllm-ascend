# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the second-round P2 private attention graph capture."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache

import torch
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.logger import logger

MAX_PRIVATE_GRAPHS = 2
_MAX_PENDING_SIGNATURES = 64


@contextmanager
def allow_triton_block_batching_during_capture():
    """Keep Triton's eager kernel selection during private attention capture.

    Triton's Ascend backend refuses block-batched candidates while a stream is
    capturing. The eager warmup run for the same signature has already selected
    and initialized the candidate; its guard depends only on static
    pointers/scalars, so capturing that selected kernel preserves eager
    numerics bit-for-bit.
    """
    try:
        from triton.backends.ascend import block_batching as _bb
    except Exception:
        yield
        return
    original = getattr(_bb, "_capture_state", None)
    if original is None:
        yield
        return
    _bb._capture_state = (lambda *args, **kwargs: False) if callable(original) else False
    try:
        yield
    finally:
        _bb._capture_state = original


@lru_cache(maxsize=1)
def get_p2_graph_pool():
    """Dedicated pool for P2 private attention graphs.

    Kept separate from the outer piecewise graph pool so independently captured
    graph lifetimes cannot reuse each other's live intermediates.
    """
    return torch.npu.graph_pool_handle()


def tensor_key(t: torch.Tensor | None):
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def tensor_tree_key(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return tensor_key(value)
    if isinstance(value, (tuple, list)):
        return tuple(tensor_tree_key(x) for x in value)
    return None


def seq_digest(value):
    """Cheap fingerprint for immutable host-side sequences."""
    if value is None:
        return None
    try:
        return (len(value), hash(value))
    except TypeError:
        return (len(value), hash(tuple(value)))


class MetadataKey:
    """Hash once per step and compare full keys across steps, including on hash collisions."""

    __slots__ = ("_key", "_hash")

    def __init__(self, key: tuple):
        self._key = key
        self._hash = hash(key)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MetadataKey) and self._hash == other._hash and self._key == other._key


def private_capture_allowed(config) -> bool:
    # Connector callbacks execute on the host, including during capture.
    return not has_kv_transfer_group() and getattr(config, "kv_transfer_config", None) is None


def private_capture_enabled(option: str) -> bool:
    # Defer config initialization until the worker enters the attention path.
    from vllm_ascend.ascend_config import get_ascend_config

    return bool(getattr(get_ascend_config().ascend_compilation_config, option, False))


def run_private_graph(layer, cache_name: str, signature: tuple, body: Callable[[], None]) -> None:
    """Warm up once, then capture and replay. A submitted graph must never be retried."""
    cache = getattr(layer, cache_name, None)
    if cache is None:
        cache = {"graphs": {}, "pending": set(), "failed": False, "capture": 0, "replay": 0, "fallback": 0}
        setattr(layer, cache_name, cache)
    graphs = cache["graphs"]
    pending = cache["pending"]
    graph = graphs.get(signature)
    if graph is None:
        if cache["failed"] or len(graphs) >= MAX_PRIVATE_GRAPHS:
            cache["fallback"] += 1
            return body()
        if signature not in pending:
            if len(pending) >= _MAX_PENDING_SIGNATURES:
                pending.clear()
            pending.add(signature)
            cache["fallback"] += 1
            return body()
        try:
            new_graph = torch.npu.NPUGraph()
            pool = get_p2_graph_pool()
        except Exception:
            # No attention work has been submitted yet.
            cache["failed"] = True
            logger.exception("Private graph allocation failed for %s", cache_name)
            cache["fallback"] += 1
            return body()

    try:
        if graph is None:
            with allow_triton_block_batching_during_capture(), torch.npu.graph(new_graph, pool=pool):
                body()
            new_graph.replay()
            graphs[signature] = new_graph
            pending.discard(signature)
            cache["capture"] += 1
        else:
            graph.replay()
            cache["replay"] += 1
    except Exception:
        # Capture or replay may have already mutated KV or recurrent state.
        cache["failed"] = True
        graphs.clear()
        pending.clear()
        raise
