# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Opt-in CPU timelines for model execution, KV transfer and DP padding.

No device queries, device reads or new collectives are introduced. Trace state is
instance-owned; the ContextVar only propagates an execution through its current
thread. A bounded, non-blocking queue keeps JSON and file I/O off execution and
transfer threads. This is diagnostic instrumentation, not a performance fix.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import logging
import os
import queue
import socket
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import Any

DEFAULT_MAX_EVENTS = 20000
QUEUE_CAPACITY = 2048
FLUSH_SECONDS = 0.25
CLOSE_TIMEOUT_SECONDS = 2.0
MAX_CPU_VALUES = 256
MAX_REQUESTS = 64
ARM_FILE = "ENABLE"


@dataclass(frozen=True)
class KVPipelineDiagnosticsConfig:
    """Typed additional_config.kv_pipeline_diagnostics; absent means disabled."""

    output_dir: str | None = None
    max_events: int = DEFAULT_MAX_EVENTS
    scheduler_admission: bool = True
    scheduler_interval_ms: int = 1000

    def __post_init__(self):
        if not isinstance(self.scheduler_admission, bool):
            raise ValueError("kv_pipeline_diagnostics.scheduler_admission must be boolean")
        if (
            isinstance(self.scheduler_interval_ms, bool)
            or not isinstance(self.scheduler_interval_ms, int)
            or self.scheduler_interval_ms <= 0
        ):
            raise ValueError("kv_pipeline_diagnostics.scheduler_interval_ms must be a positive integer")
        if self.output_dir is not None and not isinstance(self.output_dir, str):
            raise ValueError("kv_pipeline_diagnostics.output_dir must be a string or null")
        if isinstance(self.max_events, bool) or not isinstance(self.max_events, int) or self.max_events <= 0:
            raise ValueError("kv_pipeline_diagnostics.max_events must be a positive integer")


@dataclass(frozen=True)
class _TraceContext:
    trace: Any
    execution: int | None = None
    request: str | None = None
    job: int | None = None
    parent: int | None = None
    scheduler_step: str | None = None


_CONTEXT: ContextVar[_TraceContext | None] = ContextVar("kv_pipeline_diagnostics", default=None)


def request_key(request_id) -> str:
    """Stable request correlation without persisting request IDs or token IDs."""
    return hashlib.sha256(str(request_id).encode()).hexdigest()[:16]


def job_fields(request) -> dict:
    return {"request": request_key(request.req_id), "job": getattr(request, "store_job_id", None)}


class PipelineTrace:
    """One bounded sink per scheduler/worker; never fail the serving path."""

    def __init__(self, config: KVPipelineDiagnosticsConfig, **identity):
        self.config = config
        self.directory = Path(config.output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = dict(host=socket.gethostname(), pid=os.getpid(), **identity)
        self.path = self.directory / (
            f"{self.identity['host']}_{self.identity['pid']}_dp{identity.get('dp', 'na')}_"
            f"{identity.get('role', 'worker')}_{uuid.uuid4().hex[:8]}.jsonl"
        )
        self._queue = queue.Queue(maxsize=QUEUE_CAPACITY)
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._healthy = True
        self._counter = 0
        self._accepted = 0
        self._dropped = 0
        self._writer = threading.Thread(target=self._write, name="KVTraceWriter", daemon=True)
        self._writer.start()
        self.emit("session", phase="session", schema=1, config=dict(max_events=config.max_events), force=True)
        atexit.register(self.close)

    @classmethod
    def create(cls, vllm_config, **identity):
        raw = (vllm_config.additional_config or {}).get("kv_pipeline_diagnostics")
        if not raw:
            return None
        config = raw if isinstance(raw, KVPipelineDiagnosticsConfig) else KVPipelineDiagnosticsConfig(**raw)
        if not config.output_dir:
            return None
        try:
            return cls(config, **identity)
        except OSError as exc:
            logging.getLogger("vllm_ascend.kv_pipeline_diagnostics").warning("KV diagnostics disabled: %s", exc)
            return None

    def armed(self) -> bool:
        try:
            return self._healthy and not self._closing.is_set() and (self.directory / ARM_FILE).is_file()
        except OSError:
            return False

    def next_id(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def emit(self, event: str, *, force=False, **fields) -> None:
        """Only CPU metadata; full queues/budgets drop records instead of waiting."""
        try:
            context = _CONTEXT.get()
            if not self._healthy or (not force and context is None and not self.armed()):
                return
            record = dict(
                schema=1,
                **self.identity,
                wall_ns=time.time_ns(),
                mono_ns=time.monotonic_ns(),
                tid=threading.get_native_id(),
                thread=threading.current_thread().name,
                event=event,
            )
            if context is not None and context.trace is self:
                record.update(
                    execution=context.execution,
                    request=context.request,
                    job=context.job,
                    parent=context.parent,
                    scheduler_step=context.scheduler_step,
                )
            record.update(fields)
            with self._lock:
                if self._accepted >= self.config.max_events:
                    self._dropped += 1
                    return
                self._accepted += 1
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                with self._lock:
                    self._dropped += 1
        except Exception:
            # Recording must not replace a model or transport exception.
            with self._lock:
                self._dropped += 1

    @contextmanager
    def scope(self, phase: str, *, context=None, **fields):
        current = context or _CONTEXT.get()
        if current is None or current.trace is not self:
            if not self.armed():
                yield None
                return
            current = _TraceContext(self)
        span = self.next_id()
        current = replace(
            current,
            request=fields.get("request", current.request),
            job=fields.get("job", current.job),
            scheduler_step=fields.get("scheduler_step", current.scheduler_step),
        )
        token = _CONTEXT.set(replace(current, parent=span))
        self.emit("begin", phase=phase, span=span, parent_span=current.parent, **fields)
        error = None
        try:
            yield span
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self.emit("end", phase=phase, span=span, error=error)
            _CONTEXT.reset(token)

    def _write(self):
        try:
            with self.path.open("x", encoding="utf-8") as output:
                last_flush = time.monotonic()
                reported_drops = -1
                while not self._closing.is_set() or not self._queue.empty():
                    try:
                        row = self._queue.get(timeout=FLUSH_SECONDS)
                    except queue.Empty:
                        reported_drops = self._write_health(output, reported_drops)
                        output.flush()
                        continue
                    output.write(json.dumps(row, ensure_ascii=False, default=lambda value: type(value).__name__) + "\n")
                    if time.monotonic() - last_flush >= FLUSH_SECONDS:
                        reported_drops = self._write_health(output, reported_drops)
                        output.flush()
                        last_flush = time.monotonic()
                output.write(json.dumps(dict(event="summary", **self.identity, dropped=self._dropped)) + "\n")
        except Exception as exc:
            self._healthy = False
            logging.getLogger("vllm_ascend.kv_pipeline_diagnostics").warning("KV diagnostics writer stopped: %s", exc)

    def _write_health(self, output, reported_drops):
        with self._lock:
            dropped, accepted = self._dropped, self._accepted
        if dropped != reported_drops:
            output.write(json.dumps(dict(event="health", **self.identity, dropped=dropped, accepted=accepted)) + "\n")
        return dropped

    def close(self):
        self._closing.set()
        if threading.current_thread() is not self._writer:
            self._writer.join(timeout=CLOSE_TIMEOUT_SECONDS)


def phase(name, **fields):
    context = _CONTEXT.get()
    return context.trace.scope(name, **fields) if context is not None else nullcontext()


def find_trace(connector):
    """Known MultiConnector nesting only; do not touch any device state."""
    pending, seen, traces = [connector], set(), []
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        for owner_name in ("connector_worker", "connector_scheduler"):
            owner = getattr(item, owner_name, None)
            trace = getattr(owner, "_kv_pipeline_trace", None)
            if isinstance(trace, PipelineTrace) and all(trace is not previous for previous in traces):
                traces.append(trace)
        for attr in ("_connectors", "connectors"):
            children = getattr(item, attr, None)
            if isinstance(children, dict):
                pending.extend(children.values())
            elif isinstance(children, (list, tuple)):
                pending.extend(children)
    # Avoid attributing one runner execution to several independent Store sinks.
    return traces[0] if len(traces) == 1 else None


def metadata_step(metadata):
    """Read a diagnostic-only dispatch ID through known MultiConnector metadata."""
    if metadata is None:
        return None
    value = getattr(metadata, "pipeline_diag_step", None)
    if value is not None:
        return value
    children = getattr(metadata, "metadata", ())
    if isinstance(children, (tuple, list)):
        values = [v for child in children if (v := metadata_step(child)) is not None]
        if values and len(set(values)) == 1:
            return values[0]
    return None


def initialize_runner_trace(runner, resolver, **identity):
    """Bind one worker sink after KV connector initialization, before warmup.

    A Store worker already owns a sink shared with its transfer threads. Reuse
    it; otherwise the runner owns an independent sink, including when no KV
    connector is configured. No device state is inspected here.
    """
    if hasattr(runner, "_kv_pipeline_trace"):
        return
    raw = (runner.vllm_config.additional_config or {}).get("kv_pipeline_diagnostics")
    if not raw:
        return
    try:
        trace = find_trace(resolver())
    except Exception:
        # get_kv_transfer_group asserts when there is no connector.
        trace = None
    if trace is None:
        trace = PipelineTrace.create(
            runner.vllm_config,
            role="worker",
            trace_source="runner",
            kv_transfer_configured=getattr(runner.vllm_config, "kv_transfer_config", None) is not None,
            local_prefix_caching=bool(runner.vllm_config.cache_config.enable_prefix_caching),
            **identity,
        )
    runner._kv_pipeline_trace = trace


def trace_runner_phase(resolver, name):
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(self, *args, **kwargs):
            if name == "sample_tokens":
                context = getattr(self, "_kv_pipeline_trace_context", None)
                if context is None:
                    return function(self, *args, **kwargs)
                try:
                    with context.trace.scope(name, context=context):
                        return function(self, *args, **kwargs)
                finally:
                    self._kv_pipeline_trace_context = None
            raw = (self.vllm_config.additional_config or {}).get("kv_pipeline_diagnostics")
            if not raw:
                return function(self, *args, **kwargs)
            trace = getattr(self, "_kv_pipeline_trace", None)
            if trace is None:
                try:
                    trace = find_trace(resolver())
                except Exception:
                    trace = None
            if trace is None or not trace.armed():
                self._kv_pipeline_trace_context = None
                return function(self, *args, **kwargs)
            bound = signature.bind(self, *args, **kwargs).arguments
            output = bound["scheduler_output"]
            scheduled = output.num_scheduled_tokens
            step = metadata_step(output) or metadata_step(getattr(output, "kv_connector_metadata", None))
            context = _TraceContext(
                trace,
                execution=trace.next_id(),
                scheduler_step=step,
            )
            self._kv_pipeline_trace_context = context
            try:
                with trace.scope(
                    name,
                    context=context,
                    dummy=bool(bound.get("dummy_run", False)),
                    profile=bool(bound.get("is_profile", False)),
                    scheduler_step=step,
                    scheduled_reqs=len(scheduled),
                    scheduled_tokens=sum(scheduled.values()),
                    token_counts=list(scheduled.values())[:MAX_REQUESTS],
                ):
                    return function(self, *args, **kwargs)
            except BaseException:
                self._kv_pipeline_trace_context = None
                raise

        return wrapped

    return decorate


def trace_save_wait(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        trace = getattr(self, "_kv_pipeline_trace", None)
        batch = self._previous_save_batch
        if trace is None or batch is None:
            return function(self, *args, **kwargs)
        with trace.scope(
            "save_fence_wait", batch=getattr(batch, "pipeline_diag_id", None), already_done=batch.done.is_set()
        ):
            return function(self, *args, **kwargs)

    return wrapped


def trace_transfer_request(function):
    @wraps(function)
    def wrapped(self, request, *args, **kwargs):
        trace = getattr(self, "_kv_pipeline_trace", None)
        if trace is None or (_CONTEXT.get() is None and not trace.armed()):
            return function(self, request, *args, **kwargs)
        if hasattr(request, "done") and not hasattr(request, "req_id"):
            with trace.scope("save_batch_signal", batch=getattr(request, "pipeline_diag_id", None)):
                return function(self, request, *args, **kwargs)
        fields = job_fields(request)
        context = _TraceContext(trace, request=fields["request"], job=fields["job"])
        name = "save_request" if "Sending" in type(self).__name__ else "load_request"
        with trace.scope(name, context=context):
            return function(self, request, *args, **kwargs)

    return wrapped


def trace_store_load(function):
    @wraps(function)
    def wrapped(self, metadata, *args, **kwargs):
        trace = getattr(self, "_kv_pipeline_trace", None)
        if trace is None or (_CONTEXT.get() is None and not trace.armed()):
            return function(self, metadata, *args, **kwargs)
        plans = []
        for request in metadata.requests[:MAX_REQUESTS]:
            spec = request.load_spec
            plans.append(
                dict(
                    request=request_key(request.req_id),
                    can_load=bool(spec and spec.can_load),
                    external_cached=getattr(spec, "kvpool_cached_tokens", 0),
                    local_cached=getattr(spec, "vllm_cached_tokens", 0),
                )
            )
        with trace.scope(
            "store_load",
            scheduler_step=metadata_step(metadata),
            requests=len(metadata.requests),
            plans=plans,
            load_async=self.load_async,
        ):
            return function(self, metadata, *args, **kwargs)

    return wrapped


def trace_lookup(function):
    @wraps(function)
    def wrapped(self, request, num_computed_tokens):
        trace = getattr(self, "_kv_pipeline_trace", None)
        if trace is None or (_CONTEXT.get() is None and not trace.armed()):
            return function(self, request, num_computed_tokens)
        with trace.scope(
            "external_lookup",
            request=request_key(request.request_id),
            prompt_tokens=len(request.prompt_token_ids),
            local_computed=num_computed_tokens,
            lookup_enabled=self.enable_lookup,
        ):
            result = function(self, request, num_computed_tokens)
            trace.emit("lookup_result", external_to_allocate=result[0], load_async=result[1])
            return result

    return wrapped


def trace_backend_io(name):
    def decorate(function):
        @wraps(function)
        def wrapped(self, keys, addrs, sizes, *args, **kwargs):
            if _CONTEXT.get() is None:
                return function(self, keys, addrs, sizes, *args, **kwargs)
            # sizes is already a host list. Never inspect a Tensor's values.
            try:
                total = sum(sum(int(value) for value in row) for row in sizes)
            except Exception:
                total = None
            with phase("backend_" + name, keys=len(keys), bytes=total):
                result = function(self, keys, addrs, sizes, *args, **kwargs)
                codes = result if isinstance(result, (list, tuple)) else None
                successes = None
                if codes is not None:
                    successes = sum(bool(code) if name == "put" else code == 0 for code in codes)
                _CONTEXT.get().trace.emit(
                    "backend_io_result",
                    operation=name,
                    returned_none=result is None,
                    result_count=len(codes) if codes is not None else None,
                    scalar_result=result if isinstance(result, (bool, int, float)) else None,
                    success_keys=successes,
                )
                return result

        return wrapped

    return decorate


def cpu_snapshot(tensor):
    """Bounded CPU-only status payload; never materialize a device Tensor."""
    result = dict(shape=list(tensor.shape), device=str(tensor.device))
    if getattr(tensor.device, "type", None) == "cpu" and tensor.numel() <= MAX_CPU_VALUES:
        result["values"] = tensor.tolist()
    return result


def trace_cpu_all_reduce(function):
    if getattr(function, "_kv_pipeline_wrapped", False) is True:
        return function

    @wraps(function)
    def wrapped(self, tensor, *args, **kwargs):
        context = _CONTEXT.get()
        if context is None:
            return function(self, tensor, *args, **kwargs)
        with phase(
            "cpu_all_reduce",
            group=getattr(self, "unique_name", None),
            members=getattr(self, "ranks", None),
            rank=getattr(self, "rank_in_group", None),
            input=cpu_snapshot(tensor),
        ):
            result = function(self, tensor, *args, **kwargs)
            context.trace.emit("cpu_reduce_result", output=cpu_snapshot(tensor))
            return result

    wrapped._kv_pipeline_wrapped = True
    return wrapped


def trace_method_phase(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with phase(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
