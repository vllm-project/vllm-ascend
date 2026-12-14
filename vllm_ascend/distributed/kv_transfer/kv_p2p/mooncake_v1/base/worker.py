# SPDX-License-Identifier: Apache-2.0
"""Shared lifecycle scaffold for the mooncake V1 workers.

The pull and layerwise workers used to duplicate their shutdown and
startup-readiness handling with only the log labels, thread attribute names and
the resource-release step differing. The base now owns registration guards,
startup rollback, thread readiness and shutdown.

Contract for subclasses:
  * _thread_label / _shutdown_log_name / _ready_thread_failed_message /
    _ready_timeout_message must be set (missing attributes raise AttributeError,
    never a silent no-op);
  * _register_kv_caches() validates the cache layout and starts transfers.
  * _transfer_threads() returns the (recv, send) thread attributes, either may
    be None;
  * _rollback_registration() releases this startup's native registration and
    must be idempotent;
  * _close_shutdown_resources() releases executor/socket resources AFTER the
    threads have been stopped and joined. Return False if a retry is needed.
"""

import time
from threading import Thread
from typing import Any

from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import (
    KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS,
    SHUTDOWN_JOIN_TIMEOUT_SECONDS,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import BufferRegistrationError, global_te


class MooncakeConnectorWorkerBase:
    """Idempotent shutdown, bounded startup wait and buffer-claim accounting."""

    _thread_label: str
    _shutdown_lock: Any
    _registration_started: bool = False
    _registering: bool = False
    _shutdown_started: bool = False
    _resources_closed: bool = False
    _waiting_for_exit: bool = False
    _rollback_pending: bool = False
    kv_caches: dict[str, Any]
    _registered_kv_buffers: list[tuple[int, int]]
    engine_id: str
    _shutdown_log_name: str
    _ready_thread_failed_message: str
    _ready_timeout_message: str

    def _transfer_threads(self):
        raise NotImplementedError

    def _rollback_registration(self) -> None:
        raise NotImplementedError

    def _close_shutdown_resources(self) -> bool:
        raise NotImplementedError

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Roll back all startup failures, including layout and region validation."""
        # A rejected second registration must leave the original worker intact.
        with self._shutdown_lock:
            if self._shutdown_started:
                raise RuntimeError(f"Cannot register {self._thread_label} KV caches after shutdown")
            if self._registration_started:
                raise RuntimeError(f"{self._thread_label} KV cache registration already started")
            # The runner clears its mapping in place during teardown. Retain
            # the tensor views backing native addresses until all transfers
            # have drained, even if shutdown has already returned.
            self.kv_caches = kv_caches.copy()
            self._registration_started = True
            self._registering = True

        # Registration and readiness waits must not block shutdown from
        # signalling cancellation. The registering thread finishes cleanup.
        succeeded = False
        try:
            self._register_kv_caches(self.kv_caches)
            succeeded = True
        finally:
            with self._shutdown_lock:
                self._registering = False
                rollback = not succeeded or self._shutdown_started
                if rollback:
                    self._rollback_pending = True
            if rollback:
                self.shutdown()
        if rollback:
            raise RuntimeError(f"{self._thread_label} KV cache registration interrupted by shutdown")

    def _register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        raise NotImplementedError

    def _start_transfer_thread(self, thread: Thread) -> None:
        # A concurrent shutdown must either see a started thread to join or
        # prevent it from ever starting. Wait for readiness outside this lock.
        with self._shutdown_lock:
            if self._shutdown_started:
                raise RuntimeError(f"Cannot start {self._thread_label} transfer thread after shutdown")
            thread.start()

    @property
    def shutdown_complete(self) -> bool:
        return self._resources_closed and not self._rollback_pending

    def shutdown(self) -> None:
        """Reject new work permanently, allowing another bounded cleanup attempt."""
        with self._shutdown_lock:
            if self.shutdown_complete:
                return
            self._shutdown_started = True
            if self._registering:
                return
            if not self._resources_closed:
                if not self._stop_transfer_threads() or not self._close_shutdown_resources():
                    return
                self._resources_closed = True
            if self._rollback_pending:
                self._rollback_registration()
                self._rollback_pending = bool(
                    self._registered_kv_buffers or getattr(self, "_registered_engine_buffers", None)
                )
                if self._rollback_pending:
                    return
            if self._registration_started:
                self.kv_caches.clear()
            logger.info("%s shutdown complete. engine_id=%s", self._shutdown_log_name, self.engine_id)

    def _retry_shutdown_on_exit(self, thread: Thread) -> None:
        # vLLM can discard the connector after one shutdown call. Retain the
        # worker until the timed-out thread exits, without blocking that caller
        # or starting more waiters on repeated shutdown attempts.
        if self._waiting_for_exit or not isinstance(thread, Thread):
            return

        def wait_for_exit() -> None:
            try:
                thread.join()
            except Exception as error:
                logger.warning("Failed waiting for %s to exit. error=%s", thread.name, error)
                return
            finally:
                with self._shutdown_lock:
                    self._waiting_for_exit = False
            self.shutdown()

        self._waiting_for_exit = True
        try:
            Thread(target=wait_for_exit, name="MooncakeDeferredShutdown", daemon=True).start()
        except RuntimeError as error:
            self._waiting_for_exit = False
            logger.warning("Failed to start Mooncake shutdown waiter. error=%s", error)

    def _stop_transfer_threads(self) -> bool:
        label_lower = self._thread_label.lower()
        threads = [t for t in self._transfer_threads() if t is not None]
        joined = True
        for thread in threads:
            try:
                thread.stop()
            except Exception as error:
                logger.warning(
                    "Failed to signal %s thread stop. thread=%s. error=%s. ",
                    label_lower,
                    thread.name,
                    error,
                )
        for thread in threads:
            # Thread.start() itself can fail, leaving no native thread to
            # join. A started thread retains its ident even after exiting.
            if isinstance(thread, Thread) and thread.ident is None:
                continue
            try:
                thread.join(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
                if thread.is_alive():
                    joined = False
                    self._retry_shutdown_on_exit(thread)
                    logger.warning(
                        "%s thread did not stop within %.1f s. thread=%s. ",
                        self._thread_label,
                        SHUTDOWN_JOIN_TIMEOUT_SECONDS,
                        thread.name,
                    )
            except Exception as error:
                joined = False
                logger.warning(
                    "Failed to join %s thread. thread=%s. error=%s. ",
                    label_lower,
                    thread.name,
                    error,
                )
        fatal_error = self.get_thread_fatal_error()
        if fatal_error is not None:
            logger.error(
                "%s transfer thread reported a fatal error. engine_id=%s. error=%s. ",
                self._thread_label,
                self.engine_id,
                fatal_error,
            )
        return joined

    def _shutdown_after_startup_failure(self) -> None:
        # Normal shutdown keeps native registrations. Only a failed startup
        # requests rollback, including any remaining regions after a failure.
        with self._shutdown_lock:
            self._rollback_pending = True
        self.shutdown()

    def _can_rollback_registration(self) -> bool:
        if self._shutdown_started and not self._resources_closed:
            logger.warning("Retaining Mooncake registrations because transfer work has not stopped.")
            return False
        return True

    def _wait_until_ready(self, thread, ready_event) -> None:
        """Wait for a transfer thread to become ready; roll back on failure.

        The thread is stopped and joined before the native registrations are
        released. unregister_memory also disconnects peers, so releasing it
        while a thread is still alive would race with an in-flight transfer.
        """
        start_wait_time = time.time()
        while not ready_event.is_set():
            if self._shutdown_started or not thread.is_alive():
                self._shutdown_after_startup_failure()
                raise RuntimeError(self._ready_thread_failed_message)
            if time.time() - start_wait_time > KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS:
                self._shutdown_after_startup_failure()
                raise RuntimeError(self._ready_timeout_message)
            time.sleep(3)
        # Some threads set ready before entering their loop. A failure between
        # that signal and this check must not be reported as successful startup.
        error = getattr(thread, "fatal_error", None)
        if self._shutdown_started or error is not None or not thread.is_alive():
            self._shutdown_after_startup_failure()
            raise RuntimeError(self._ready_thread_failed_message) from error

    def _claim_kv_buffer_registration(self, register_regions) -> None:
        """Track only new regions registered by this worker's startup."""
        try:
            registered = global_te.register_buffer(register_regions.ptrs, register_regions.lengths)
        except BufferRegistrationError as error:
            # A partial registration can itself fail to roll back. Keep its
            # ownership so the outer startup guard can retry only our regions.
            self._registered_kv_buffers.extend(error.remaining_regions)
            raise
        if registered:
            self._registered_kv_buffers.extend(zip(register_regions.ptrs, register_regions.lengths))

    def _raise_if_transfer_failed(self) -> None:
        """Surface fatal background failures without releasing live peer writes."""
        error = self.get_thread_fatal_error()
        if isinstance(error, BaseException):
            raise RuntimeError(f"{self._thread_label} transfer thread failed: {error}") from error

    def get_thread_fatal_error(self) -> BaseException | None:
        """Return the first fatal error reported by a transfer thread, if any."""
        for thread in self._transfer_threads():
            error = getattr(thread, "fatal_error", None) if thread is not None else None
            if error is not None:
                return error
        return None
