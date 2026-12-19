# SPDX-License-Identifier: Apache-2.0
"""Route V2 sampling using published host metadata for the active requests."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident
from typing import Any

import numpy as np
import torch

_active: ContextVar[tuple[torch.device, int, int] | None] = ContextVar("moon_route", default=None)


def eligible(states, mapping):
    if not isinstance(mapping, np.ndarray) or mapping.ndim != 1 or mapping.dtype.kind not in "iu":
        return False
    if not 1 <= mapping.size <= 128:
        return False
    ks: Any = getattr(getattr(states, "top_k", None), "np", None)
    ps: Any = getattr(getattr(states, "top_p", None), "np", None)
    if not all(isinstance(a, np.ndarray) and a.ndim == 1 for a in (ks, ps)):
        return False
    if ks.dtype.kind not in "iu" or ps.dtype != np.float32 or mapping.min() < 0:
        return False
    if mapping.max() >= min(len(ks), len(ps)):
        return False
    k, p = ks[mapping], ps[mapping]
    if not np.all((k >= 1) & (k <= 128) & (p > 0) & (p <= 1)):
        return False
    return 31 if k.max() <= 31 else 128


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
            and getattr(batch, "num_draft_tokens", 0) == 0
            and isinstance(mapping, np.ndarray)
            and (limit := eligible(getattr(sampler, "sampling_states", None), mapping))
        ):
            route = (self.device, mapping.size, limit)
        token = _active.set(route)
        try:
            yield
        finally:
            _active.reset(token)


def try_replay(logits, k, p):
    if k is None or torch.compiler.is_compiling() or torch.jit.is_tracing():
        return None
    route = _active.get()
    if route is None:
        return None
    device, b, limit = route
    if (
        logits.shape != (b, 248320)
        or k.shape != (b,)
        or logits.dtype != torch.float32
        or k.dtype != torch.int32
        or (p is not None and (p.shape != (b,) or p.dtype != torch.float32))
        or logits.requires_grad
        or torch.npu.is_current_stream_capturing()
        or not all(
            t.device == device and t.is_contiguous() and t.data_ptr() % 32 == 0 for t in (logits, k, p) if t is not None
        )
    ):
        return None
    if limit == 128:
        op = getattr(torch.ops._C_ascend, "_moon_wide", None)
        return op(logits, k, p)[0] if op is not None else None
    return torch.ops._C_ascend._moon_device(logits, k, p)[0]
