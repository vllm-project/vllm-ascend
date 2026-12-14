from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from vllm.logger import logger

DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD = 3
DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S = 10.0

CircuitPlane = Literal["metadata", "transfer"]


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD
    cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S

    @property
    def enabled(self) -> bool:
        return self.failure_threshold > 0


@dataclass(frozen=True)
class CallToken:
    plane: CircuitPlane
    is_probe: bool


def parse_circuit_breaker_config(extra_config: dict[str, Any] | None) -> CircuitBreakerConfig:
    """Parse and validate circuit breaker knobs from ``kv_connector_extra_config``."""
    if not extra_config:
        return CircuitBreakerConfig()

    threshold = extra_config.get(
        "circuit_breaker_failure_threshold",
        DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    )
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError(
            f"Invalid circuit_breaker_failure_threshold {threshold!r} in kv_connector_extra_config: "
            "must be a non-negative integer (0 disables the circuit breaker)."
        )

    cooldown = extra_config.get(
        "circuit_breaker_cooldown_s",
        DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    )
    if (
        isinstance(cooldown, bool)
        or not isinstance(cooldown, (int, float))
        or not math.isfinite(cooldown)
        or cooldown <= 0
    ):
        raise ValueError(
            f"Invalid circuit_breaker_cooldown_s {cooldown!r} in kv_connector_extra_config: "
            "must be a positive finite number of seconds."
        )

    return CircuitBreakerConfig(
        failure_threshold=threshold,
        cooldown_s=float(cooldown),
    )


def parse_rpc_timeout_ms(extra_config: dict[str, Any] | None) -> int | None:
    """Parse and validate ``rpc_timeout_ms`` from ``kv_connector_extra_config``.

    Returns ``None`` when unset so existing defaults remain unchanged.
    """
    if not extra_config or "rpc_timeout_ms" not in extra_config:
        return None
    timeout_ms = extra_config["rpc_timeout_ms"]
    if timeout_ms is None:
        return None
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        raise ValueError(
            f"Invalid rpc_timeout_ms {timeout_ms!r} in kv_connector_extra_config: "
            "must be a positive integer in milliseconds."
        )
    return timeout_ms


class StoreCircuitBreaker:
    """Thread-safe two-plane circuit breaker for external KV store calls.

    Metadata RPCs (``exists`` -> master) and data-plane transfers (``get`` /
    ``put`` -> storage peers) can fail independently: for example, a dead
    standalone storage daemon leaves the master answering ``exists`` hits while
    every transfer hangs on peer timeout until ``client_ttl`` expires. Tracking
    consecutive failures per plane prevents healthy metadata responses from
    masking consecutive transfer outages, and keeps the circuit open until a
    probe on the broken plane succeeds.
    """

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._open_reason: CircuitPlane | None = None
        self._opened_at: float = 0.0
        self._metadata_failures = 0
        self._transfer_failures = 0
        self._probe_in_flight = False
        self._transfer_probe_armed = False

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._state

    @property
    def open_reason(self) -> CircuitPlane | None:
        with self._lock:
            return self._open_reason

    def reset(self) -> None:
        """Reset breaker state (e.g. after store release/recovery)."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._open_reason = None
            self._opened_at = 0.0
            self._metadata_failures = 0
            self._transfer_failures = 0
            self._probe_in_flight = False
            self._transfer_probe_armed = False

    def acquire(self, plane: CircuitPlane) -> CallToken | None:
        """Return a call token if the call may proceed, or ``None`` to fast-fail."""
        if not self._config.enabled:
            return CallToken(plane=plane, is_probe=False)
        with self._lock:
            if self._state is CircuitState.CLOSED:
                return CallToken(plane=plane, is_probe=False)
            if self._probe_in_flight:
                return None
            if plane == "transfer" and self._transfer_probe_armed:
                self._transfer_probe_armed = False
                self._probe_in_flight = True
                self._state = CircuitState.HALF_OPEN
                return CallToken(plane="transfer", is_probe=True)
            if self._clock() - self._opened_at < self._config.cooldown_s:
                return None
            self._probe_in_flight = True
            self._state = CircuitState.HALF_OPEN
            return CallToken(plane=plane, is_probe=True)

    def record_success(self, token: CallToken) -> None:
        """Record a healthy SDK response for ``token``."""
        if not self._config.enabled:
            return
        with self._lock:
            if token.is_probe:
                self._probe_in_flight = False
                if self._open_reason == "transfer" and token.plane == "metadata":
                    # Master is reachable, but the circuit opened on data-plane
                    # transfer failures. Re-arm the cooldown and allow one
                    # follow-up transfer call to verify data-plane recovery.
                    self._state = CircuitState.OPEN
                    self._opened_at = self._clock()
                    self._transfer_probe_armed = True
                    self._metadata_failures = 0
                    return
                self._state = CircuitState.CLOSED
                self._open_reason = None
                self._metadata_failures = 0
                self._transfer_failures = 0
                self._transfer_probe_armed = False
                logger.info(
                    "External KV store circuit breaker closed after %s recovery probe succeeded.",
                    token.plane,
                )
                return

            if token.plane == "metadata":
                self._metadata_failures = 0
            else:
                self._transfer_failures = 0

    def record_failure(self, token: CallToken) -> None:
        """Record an outage/connectivity failure for ``token``."""
        if not self._config.enabled:
            return
        with self._lock:
            if token.is_probe:
                self._probe_in_flight = False
                self._state = CircuitState.OPEN
                self._open_reason = token.plane
                self._opened_at = self._clock()
                self._transfer_probe_armed = False
                logger.warning(
                    "External KV store recovery probe failed (%s); keeping circuit open for %.1fs.",
                    token.plane,
                    self._config.cooldown_s,
                )
                return

            if token.plane == "metadata":
                self._metadata_failures += 1
                failures = self._metadata_failures
            else:
                self._transfer_failures += 1
                failures = self._transfer_failures

            if self._state is CircuitState.CLOSED and failures >= self._config.failure_threshold:
                self._state = CircuitState.OPEN
                self._open_reason = token.plane
                self._opened_at = self._clock()
                self._transfer_probe_armed = False
                logger.warning(
                    "External KV store circuit breaker opened after %d consecutive %s failures; "
                    "short-circuiting store operations for %.1fs.",
                    failures,
                    token.plane,
                    self._config.cooldown_s,
                )

    def record_neutral(self, token: CallToken) -> None:
        """Finish a call that neither proved recovery nor indicated an outage.

        Examples include capacity exhaustion (``NO_AVAILABLE_HANDLE``) or
        per-key eviction (``OBJECT_NOT_FOUND``), as well as interrupted probes.
        """
        if not self._config.enabled:
            return
        with self._lock:
            if token.is_probe:
                self._probe_in_flight = False
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._transfer_probe_armed = False
