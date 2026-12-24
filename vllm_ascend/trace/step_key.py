#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Deterministic engine-step keys shared by the scheduler-side and worker-side trace snippets.

The scheduler process and the worker processes cannot exchange a step id through the
``SchedulerOutput``: msgspec only serializes declared dataclass fields, so an attribute
attached at runtime is dropped by the EngineCore -> worker IPC. Both sides therefore derive
the same key from information that does survive the transfer:

* the content of the scheduler output (request ids and scheduled token counts), hashed;
* a per-side count of non-empty steps: vLLM hands every ``schedule()`` result to
  ``execute_model`` exactly once, so counting steps with ``total_num_scheduled_tokens > 0``
  advances in lockstep on both sides;
* a stream tag taken from the first non-empty step, which keeps the keys of two engine-core
  processes that write into one log directory apart.

The key is ``<stream tag>-<step index>-<content digest>``, contains no ``|`` and is written as
the last field of the ``profile:`` / ``profile_mainmodel:`` / ``profile_mtpmodel:`` lines.
Synthetic steps (``dummy_run``, ``is_profile`` and the request ids of the V2 kernel warmup)
are filtered by the namelist snippets before a key is derived, so they neither consume an
index nor lock a stream tag the scheduler never sees.
"""

import hashlib
import os
import threading
from collections.abc import Mapping
from typing import Any

_SIDES = ("scheduler", "worker")
_LOCK = threading.Lock()
# side -> [stream tag, number of non-empty steps counted so far]
_STEP_STATE: dict[str, list[Any]] = {side: [None, 0] for side in _SIDES}
# Key of the step the worker is executing; ``propose()`` runs while that step is sampled.
_WORKER_CURRENT_KEY: list[str | None] = [None]

# Request-id prefixes of the synthetic steps vLLM builds without the scheduler: the dummy
# runs (``_dummy_req_*``) and the warmup helpers of ``vllm.v1.worker.gpu.warmup`` (``_warmup*``,
# ``_context_warmup*``, ``_v2_mixed_warmup*``). ``compile_or_warm_up_model`` runs them through
# ``execute_model`` on the worker side only; counting them would desynchronise every later key.
_SYNTHETIC_ID_PREFIXES = ("_dummy_req_", "_warmup", "_context_warmup", "_v2_mixed_warmup")


def _reset_after_fork() -> None:
    """Rebind the state of a forked child: an inherited lock may be held by a dead thread."""
    global _LOCK, _STEP_STATE, _WORKER_CURRENT_KEY
    _LOCK = threading.Lock()
    _STEP_STATE = {side: [None, 0] for side in _SIDES}
    _WORKER_CURRENT_KEY = [None]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def reset_step_keys() -> None:
    """Forget every step counted so far."""
    with _LOCK:
        for state in _STEP_STATE.values():
            state[:] = [None, 0]
        _WORKER_CURRENT_KEY[0] = None


def _get(source: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an attribute-style object or from a mapping (a decoded output is a dict)."""
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _step_request_ids(source: Any) -> list[Any]:
    num_tokens = _get(source, "num_scheduled_tokens") or {}
    ids = list(num_tokens)
    ids.extend(_get(req, "req_id", "") for req in _get(source, "scheduled_new_reqs") or ())
    ids.extend(_get(_get(source, "scheduled_cached_reqs"), "req_ids", None) or ())
    return ids


def is_synthetic_id(request_id: Any) -> bool:
    return str(request_id).startswith(_SYNTHETIC_ID_PREFIXES)


def is_synthetic_step(scheduler_output: Any) -> bool:
    """Whether ``scheduler_output`` is a synthetic step (dummy run / kernel warmup).

    Recognised by an explicit ``is_dummy`` flag or by request ids that all carry a synthetic
    prefix: a step with only ``_warmup*`` / ``_dummy_req_*`` ids never went through a real
    ``schedule()``. A step that mixes a real id with synthetic ones is not synthetic."""
    if _get(scheduler_output, "is_dummy", False):
        return True
    ids = _step_request_ids(scheduler_output)
    return bool(ids) and all(is_synthetic_id(request_id) for request_id in ids)


def is_synthetic_batch(batch: Any) -> bool:
    """Whether ``batch`` is a synthetic (dummy / warmup) batch, the ``propose()`` equivalent."""
    if getattr(batch, "is_dummy", False):
        return True
    ids = list(getattr(batch, "req_ids", None) or ())
    return bool(ids) and all(is_synthetic_id(request_id) for request_id in ids)


def step_digest(scheduler_output: Any) -> str:
    """Hash the request ids and scheduled token counts of a scheduler output."""
    num_tokens = _get(scheduler_output, "num_scheduled_tokens") or {}
    parts = [str(_get(scheduler_output, "total_num_scheduled_tokens", 0))]
    parts.extend(f"{request_id}:{num}" for request_id, num in sorted(num_tokens.items()))
    parts.extend(str(_get(req, "req_id", "")) for req in _get(scheduler_output, "scheduled_new_reqs") or ())
    cached_reqs = _get(scheduler_output, "scheduled_cached_reqs")
    parts.extend(str(request_id) for request_id in _get(cached_reqs, "req_ids", None) or ())
    return hashlib.blake2b("\n".join(parts).encode("utf-8"), digest_size=8).hexdigest()


def scheduler_step_key(scheduler_output: Any) -> str | None:
    """Key of the step a ``schedule()`` call just produced; ``None`` for an empty step."""
    return _step_key("scheduler", scheduler_output)


def worker_step_key(scheduler_output: Any) -> str | None:
    """Key of the step a worker starts executing; ``None`` for an empty step.

    The key stays the "current" one until the next non-empty ``execute_model`` of this process."""
    key = _step_key("worker", scheduler_output)
    if key is not None:
        with _LOCK:
            _WORKER_CURRENT_KEY[0] = key
    return key


def worker_mtp_step_key() -> str | None:
    """Key of the step whose tokens the worker is currently sampling.

    ``propose()`` runs inside the model runner's ``sample()`` / ``sample_tokens()`` of the step
    whose ``execute_model()`` is the most recent one in this worker process, so the current
    worker key is the key of that step."""
    with _LOCK:
        return _WORKER_CURRENT_KEY[0]


def _step_key(side: str, scheduler_output: Any) -> str | None:
    if not _get(scheduler_output, "total_num_scheduled_tokens", 0):
        return None
    if is_synthetic_step(scheduler_output):
        # no tag is locked and no index consumed: the scheduler side never counts this step
        return None
    try:
        digest = step_digest(scheduler_output)
    except Exception:
        digest = "unknown"
    with _LOCK:
        tag, index = _STEP_STATE[side]
        index += 1
        if tag is None:
            tag = "0000000000" if digest == "unknown" else f"{int(digest[:8], 16):010d}"
        _STEP_STATE[side] = [tag, index]
        return f"{tag}-{index:010d}-{digest}"
