# SPDX-License-Identifier: Apache-2.0
"""Route V2 sampling using published host metadata for the active requests."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import get_ident
from typing import Any

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

SMALL_MAX_K = 31
_WIDE_MAX_K = 128
_MAX_BATCH_SIZE = 128
_VOCAB_SIZE = 248320
_DMA_ALIGNMENT_BYTES = 32


@dataclass(slots=True)
class _BatchRoute:
    device: torch.device
    rows: int
    limit: int
    owner: int | None


_active: ContextVar[_BatchRoute | None] = ContextVar("moon_route", default=None)


def supports_moon_config(config) -> bool:
    # With the multiprocessing launcher, world_size counts ranks within one DP replica.
    return (
        config.parallel_config.world_size_across_dp == 1
        and config.speculative_config is None
        and not config.model_config.enforce_eager
        and config.model_config.get_vocab_size() == _VOCAB_SIZE
    )


def is_moon_tracing(logits, k, p) -> bool:
    # make_fx installs a proxy mode; symbolic_trace passes Proxy objects instead.
    return (
        torch.jit.is_tracing()
        or get_proxy_mode() is not None
        or isinstance(logits, torch.fx.Proxy)
        or isinstance(k, torch.fx.Proxy)
        or isinstance(p, torch.fx.Proxy)
    )


def supports_moon_inputs(logits, k, p, device, rows: int) -> bool:
    if (
        k is None
        or not 1 <= rows <= _MAX_BATCH_SIZE
        or logits.shape != (rows, _VOCAB_SIZE)
        or k.shape != (rows,)
        or logits.dtype != torch.float32
        or k.dtype != torch.int32
        or (p is not None and (p.shape != (rows,) or p.dtype != torch.float32))
        or logits.requires_grad
    ):
        return False
    return all(
        t.device == device and t.is_contiguous() and t.data_ptr() % _DMA_ALIGNMENT_BYTES == 0
        for t in (logits, k, p)
        if t is not None
    )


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
    if ks.dtype.kind not in "iu" or ps.dtype != np.float32:
        return None
    if mapping.size == 1:
        # Avoid array gathers and reductions for a single active request.
        i = int(mapping[0])
        if not (0 <= i < len(ks) and i < len(ps)):
            return None
        k0 = int(ks[i])
        if not (1 <= k0 <= _WIDE_MAX_K and 0 < float(ps[i]) <= 1):
            return None
        return SMALL_MAX_K if k0 <= SMALL_MAX_K else _WIDE_MAX_K
    if mapping.min() < 0 or mapping.max() >= min(len(ks), len(ps)):
        return None
    k, p = ks[mapping], ps[mapping]
    if not np.all((k >= 1) & (k <= _WIDE_MAX_K) & (p > 0) & (p <= 1)):
        return None
    return SMALL_MAX_K if k.max() <= SMALL_MAX_K else _WIDE_MAX_K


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
            route = _BatchRoute(self.device, mapping.size, limit, self.owner)
        token = _active.set(route)
        try:
            yield
        finally:
            # Reset only affects this context. Invalidate the shared decision
            # in any context copied while this batch was being sampled.
            if route is not None:
                route.owner = None
            _active.reset(token)


def try_moon_filter(logits, k, p):
    if k is None or torch.compiler.is_compiling():
        return None
    route = _active.get()
    if route is None or route.owner != get_ident() or is_moon_tracing(logits, k, p):
        return None
    if not supports_moon_inputs(logits, k, p, route.device, route.rows):
        return None
    # The capture query describes only the current device.
    if torch.npu.current_device() != route.device.index or torch.npu.is_current_stream_capturing():
        return None
    name = "_moon_wide" if route.limit == _WIDE_MAX_K else "_moon_device"
    op = getattr(torch.ops._C_ascend, name, None)
    return op(logits, k, p)[0] if op is not None else None
