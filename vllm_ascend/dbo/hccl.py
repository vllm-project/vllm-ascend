# SPDX-License-Identifier: Apache-2.0
"""r45: shared DBO communication ledger.

One ``HCCL_CALL`` event per call (begin/end merged).  Entries are inert when
the recorder is disabled.  While the current stream is being captured no
timing Event is created: a captured Event cannot be read back per replay
step, so only ``capturing``/``nbytes`` are recorded.
"""

from __future__ import annotations

import time


def _fr():
    try:
        from vllm_ascend.dbo import recorder

        return recorder
    except Exception:  # noqa: BLE001
        return None


def _enabled() -> bool:
    fr = _fr()
    try:
        return fr is not None and fr.enabled()
    except Exception:  # noqa: BLE001
        return False


def _sid(stream) -> int:
    try:
        return int(getattr(stream, "npu_stream", -1))
    except Exception:  # noqa: BLE001
        return id(stream)


def _nbytes(x):
    try:
        return int(x.numel() * x.element_size())
    except Exception:  # noqa: BLE001
        return None


def _shape(x):
    try:
        return [int(v) for v in x.shape]
    except Exception:  # noqa: BLE001
        return None


def hccl_begin(op, x, *, group="TP", layer=None, do_comm=True):
    """Start one ledger entry; returns an opaque context or None."""
    if not _enabled():
        return None
    try:
        import torch

        ts = time.time()
        capturing = bool(torch.npu.is_current_stream_capturing())
        ev = None
        if not capturing:
            ev = torch.npu.Event(enable_timing=True)
            ev.record()
        return (ev, ts, capturing, str(group), layer, str(op), _shape(x), _nbytes(x), bool(do_comm))
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return None


def hccl_end(ctx, *, op=None, x=None):
    """Emit the single ``HCCL_CALL`` event (op/group/ms/nbytes/stream/capturing)."""
    if ctx is None or not _enabled():
        return
    try:
        import torch

        ev, ts, capturing, group, layer, op0, shape0, nbytes0, do_comm = ctx
        fr = _fr()
        ms = None
        if ev is not None:
            ev1 = torch.npu.Event(enable_timing=True)
            ev1.record()
            try:
                ms = float(ev.elapsed_time(ev1))
            except Exception:  # noqa: BLE001
                ms = None
        t1 = time.time()
        fr.event(
            "HCCL_CALL",
            op=str(op or op0),
            group=group,
            layer="" if layer is None else str(layer)[:64],
            layer_idx=fr.layer_index(layer) if layer is not None else None,
            shape=shape0 if x is None else _shape(x),
            nbytes=nbytes0 if x is None else _nbytes(x),
            stream_id=_sid(torch.npu.current_stream()),
            capturing=capturing,
            do_comm=do_comm,
            ms=ms,
            ts=t1,
            dt_s=round(t1 - ts, 6),
        )
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        pass
