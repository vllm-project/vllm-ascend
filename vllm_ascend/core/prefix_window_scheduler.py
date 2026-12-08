"""PrefixWindowScheduler: static dual-threshold prefix window (vllm-ascend).

Thin subclass of the stock vLLM Scheduler: the scheduling loop is NOT copied.
The window decision needs only the connector's answer, and the scheduler reads
that answer exclusively through ``self.connector.get_num_new_matched_tokens``.
The subclass therefore swaps in a short-lived proxy connector around a single
``super().schedule()`` call: inside the window the proxy returns 0 external
tokens (exactly what the copied-loop variant did by zeroing the increment);
everything else is delegated to the real connector.

Benefits over a schedule() copy: no duplicated scheduling loop, no binding to a
specific vLLM version, and nothing outside ``schedule()`` ever sees the proxy
(``finally`` restores the original connector).

Config: additional_config.prefix_recompute_window = {enabled, tau1, tau2};
disabled by default -> the stock Scheduler path is used unchanged.

Decision input: the connector's INCREMENTAL external hit token count (``ext``)
returned by ``get_num_new_matched_tokens``; local prefix-cache hits are NOT
included. This matches upstream vLLM PR #69843 and the calibration experiments
(they coincide when the local prefix cache is disabled).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from vllm.config import SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.utils import get_ascend_config


@dataclass
class PrefixWindowSchedulerConfig(SchedulerConfig):
    scheduler_cls: str | type[object] = (
        "vllm_ascend.core.prefix_window_scheduler.PrefixWindowScheduler"
    )

    @classmethod
    def initialize_from_config(cls, vllm_config: VllmConfig):
        vllm_scheduler_config = vllm_config.scheduler_config
        scheduler_config = {
            field.name: getattr(vllm_scheduler_config, field.name)
            for field in fields(vllm_scheduler_config)
            if field.init
        }
        scheduler_config["scheduler_cls"] = (
            "vllm_ascend.core.prefix_window_scheduler.AsyncPrefixWindowScheduler"
            if vllm_scheduler_config.async_scheduling
            else "vllm_ascend.core.prefix_window_scheduler.PrefixWindowScheduler"
        )
        scheduler_config["max_model_len"] = vllm_config.model_config.max_model_len
        scheduler_config["is_encoder_decoder"] = vllm_config.model_config.is_encoder_decoder
        return cls(**scheduler_config)


class _WindowedConnector(KVConnectorBase_V1):
    """Proxy connector: window decision for hits inside (tau1, tau2).

    Exists only for the duration of one ``Scheduler.schedule()`` call. All
    other calls/attributes are delegated to the real connector; ``None``
    lookups (async KV not ready yet) are passed through untouched.

    NOTE: forcing recompute zeroes the external increment. This relies on the
    inner connector NOT holding a reservation between
    ``get_num_new_matched_tokens`` and ``update_state_after_alloc(0)`` (the
    vLLM offloading connector releases its sync-load budget there; the LMCache
    connector holds none, so this is a no-op on the target stack).
    """

    def __init__(self, inner, tau1: int, tau2: int):
        self._inner = inner
        self._tau1 = int(tau1)
        self._tau2 = int(tau2)

    # ---- the only behavioural override ---------------------------------
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        ext, load_async = self._inner.get_num_new_matched_tokens(
            request, num_computed_tokens)
        if ext is None:
            return None, load_async
        ext = int(ext)
        if ext > 0 and self._tau1 < ext < self._tau2:
            logger.debug(
                "prefix_window: force recompute req=%s ext=%d window=(%d,%d)",
                request.request_id, ext, self._tau1, self._tau2)
            return 0, False                  # force recompute: no external load
        return ext, load_async

    # ---- abstract methods of KVConnectorBase_V1, explicit delegation ----
    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return self._inner.update_state_after_alloc(
            request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        return self._inner.build_connector_meta(scheduler_output)

    def start_load_kv(self, *args, **kwargs):
        return self._inner.start_load_kv(*args, **kwargs)

    def wait_for_layer_load(self, *args, **kwargs):
        return self._inner.wait_for_layer_load(*args, **kwargs)

    def save_kv_layer(self, *args, **kwargs):
        return self._inner.save_kv_layer(*args, **kwargs)

    def wait_for_save(self, *args, **kwargs):
        return self._inner.wait_for_save(*args, **kwargs)

    # ---- other connector entry points the scheduler calls ---------------
    def bind_kv_cache_manager(self, *args, **kwargs):
        return self._inner.bind_kv_cache_manager(*args, **kwargs)

    def get_kv_connector_stats(self, *args, **kwargs):
        return self._inner.get_kv_connector_stats(*args, **kwargs)

    def has_pending_block_frees(self, *args, **kwargs):
        return self._inner.has_pending_block_frees(*args, **kwargs)

    def has_pending_push_work(self, *args, **kwargs):
        return self._inner.has_pending_push_work(*args, **kwargs)

    def on_new_request(self, *args, **kwargs):
        return self._inner.on_new_request(*args, **kwargs)

    def register_finished_partial_tail(self, *args, **kwargs):
        return self._inner.register_finished_partial_tail(*args, **kwargs)

    def request_finished(self, *args, **kwargs):
        return self._inner.request_finished(*args, **kwargs)

    def request_finished_all_groups(self, *args, **kwargs):
        return self._inner.request_finished_all_groups(*args, **kwargs)

    def requires_kv_delivery(self, *args, **kwargs):
        return self._inner.requires_kv_delivery(*args, **kwargs)

    def reset_cache(self, *args, **kwargs):
        return self._inner.reset_cache(*args, **kwargs)

    def shutdown(self, *args, **kwargs):
        return self._inner.shutdown(*args, **kwargs)

    def take_events(self, *args, **kwargs):
        return self._inner.take_events(*args, **kwargs)

    def update_connector_output(self, *args, **kwargs):
        return self._inner.update_connector_output(*args, **kwargs)

    # ---- fallback for attributes not shadowed by the base class ---------
    def __getattr__(self, name):
        return getattr(self._inner, name)


def _delegate_public(name: str):
    def _fn(self, *args, **kwargs):
        return getattr(self._inner, name)(*args, **kwargs)
    _fn.__name__ = name
    return _fn


# The base class defines many concrete helpers; a class-level attr lookup would
# find the base implementation and bypass the real connector. Delegate every
# remaining public member so nothing can shadow the inner object.
for _name in dir(KVConnectorBase_V1):
    if _name.startswith("_"):
        continue
    if _name in _WindowedConnector.__dict__:
        continue
    _attr = getattr(KVConnectorBase_V1, _name)
    if callable(_attr):
        setattr(_WindowedConnector, _name, _delegate_public(_name))
    else:
        setattr(_WindowedConnector, _name,
                property(lambda self, _n=_name: getattr(self._inner, _n)))


class PrefixWindowScheduler(Scheduler):
    """Static dual-threshold prefix window (stock schedule() + connector proxy)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _cfg = getattr(get_ascend_config(), "prefix_recompute_window", None)
        self._pw_enabled = bool(getattr(_cfg, "enabled", False))
        self._pw_tau1 = int(getattr(_cfg, "tau1", 1024))
        self._pw_tau2 = int(getattr(_cfg, "tau2", 23296))

    def schedule(self, *args, **kwargs) -> SchedulerOutput:
        # Forward verbatim so an upstream signature change cannot break us.
        if not self._pw_enabled or self.connector is None:
            return super().schedule(*args, **kwargs)
        original = self.connector
        self.connector = _WindowedConnector(
            original, self._pw_tau1, self._pw_tau2)
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.connector = original


class AsyncPrefixWindowScheduler(AsyncScheduler, PrefixWindowScheduler):
    """Async variant: identical window proxy around the async schedule path."""
