# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the second-round P2 private attention graph capture."""

from __future__ import annotations

from contextlib import contextmanager

import torch

_P2_SHARED_POOL = None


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


def get_p2_graph_pool():
    """Dedicated pool for P2 private attention graphs.

    Kept separate from the outer piecewise graph pool so independently captured
    graph lifetimes cannot reuse each other's live intermediates.
    """
    global _P2_SHARED_POOL
    if _P2_SHARED_POOL is None:
        _P2_SHARED_POOL = torch.npu.graph_pool_handle()
    return _P2_SHARED_POOL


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


class MetaKeyInterner:
    """Intern once-per-step metadata keys into small integer tokens.

    QSA/GDN layers in the same cache group share one metadata object per model
    step, and consecutive single-request prefills reuse the same buffers. The
    full metadata key is therefore computed once per step (and shared across
    the group), while each layer compares a small signature that carries only
    a stable token for the step metadata. ``tokens`` are never reused even if
    the cache is cleared, so a later step with matching metadata gets the same
    token and stale entries can never alias a different key.
    """

    def __init__(self, max_entries: int = 64):
        self._max_entries = max_entries
        self._tokens: dict[object, int] = {}
        self._next = 1

    def token(self, key) -> int:
        token = self._tokens.get(key)
        if token is None:
            if len(self._tokens) >= self._max_entries:
                self._tokens.clear()
            token = self._next
            self._next += 1
            self._tokens[key] = token
        return token

    def cached_step_token(self, cache: dict, obj, build_key) -> int:
        """Resolve a metadata object's token once per object lifetime."""
        entry = cache.get(id(obj))
        if entry is not None and entry[0] is obj:
            return entry[1]
        token = self.token(build_key())
        if len(cache) >= 512:
            cache.clear()
        cache[id(obj)] = (obj, token)
        return token
