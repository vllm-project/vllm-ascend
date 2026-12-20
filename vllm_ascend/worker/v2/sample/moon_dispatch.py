# SPDX-License-Identifier: Apache-2.0
"""Route V2 sampling using published host metadata for the active requests."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident
from typing import Any

import numpy as np
import torch

_SMALL_MAX_K = 31
_WIDE_MAX_K = 128
_MAX_BATCH_SIZE = 128
_VOCAB_SIZE = 248320
_DMA_ALIGNMENT_BYTES = 32

_active: ContextVar[tuple[torch.device, int, int] | None] = ContextVar("moon_route", default=None)


def select_k_limit(states, mapping) -> int | None:
    """Return the smallest supported K limit for every active row, or None for stock."""
    if not isinstance(mapping, np.ndarray) or mapping.ndim != 1 or mapping.dtype.kind not in "iu":
        return None
    if not 1 <= mapping.size <= _MAX_BATCH_SIZE:
        return None
    ks: Any = getattr(getattr(states, "top_k", None), "np", None)
    ps: Any = getattr(getattr(states, "top_p", None), "np", None)
    if not all(isinstance(a, np.ndarray) and a.ndim == 1 for a in (ks, ps)):
        return None
    if ks.dtype.kind not in "iu" or ps.dtype != np.float32 or mapping.min() < 0:
        return None
    if mapping.max() >= min(len(ks), len(ps)):
        return None
    k, p = ks[mapping], ps[mapping]
    if not np.all((k >= 1) & (k <= _WIDE_MAX_K) & (p > 0) & (p <= 1)):
        return None
    return _SMALL_MAX_K if k.max() <= _SMALL_MAX_K else _WIDE_MAX_K


class MoonRoute:
    def __init__(self, device):
        self.owner = get_ident()
        self.device = torch.npu.current_stream(device).device

    @contextmanager
    def scope(self, sampler, batch):
        mapping = getattr(batch, "idx_mapping_np", None)
        route = None
        if (
            get_ident() == self.owner
            and mapping is not None
            and getattr(batch, "num_draft_tokens", 0) == 0
            and (limit := select_k_limit(getattr(sampler, "sampling_states", None), mapping)) is not None
        ):
            route = (self.device, mapping.size, limit)
        token = _active.set(route)
        try:
            yield
        finally:
            _active.reset(token)


def try_moon_filter(logits, k, p):
    if k is None or torch.compiler.is_compiling() or torch.jit.is_tracing():
        return None
    route = _active.get()
    if route is None:
        return None
    device, b, limit = route
    if (
        logits.shape != (b, _VOCAB_SIZE)
        or k.shape != (b,)
        or logits.dtype != torch.float32
        or k.dtype != torch.int32
        or (p is not None and (p.shape != (b,) or p.dtype != torch.float32))
        or logits.requires_grad
        or torch.npu.is_current_stream_capturing()
        or not all(
            t.device == device and t.is_contiguous() and t.data_ptr() % _DMA_ALIGNMENT_BYTES == 0
            for t in (logits, k, p)
            if t is not None
        )
    ):
        return None
    if limit == _WIDE_MAX_K:
        op = getattr(torch.ops._C_ascend, "_moon_wide", None)
        return op(logits, k, p)[0] if op is not None else None
    return torch.ops._C_ascend._moon_device(logits, k, p)[0]
