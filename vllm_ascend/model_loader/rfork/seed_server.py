#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from __future__ import annotations

import errno
import hmac
import math
import queue
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response
from vllm.logger import logger

from vllm_ascend.model_loader.rfork.types import (
    RFORK_PROTOCOL_VERSION,
    SeedTransferInfo,
    generate_seed_token,
    validate_seed_token,
)

SERVER_STARTUP_QUEUE_TIMEOUT_SEC = 15.0
SERVER_STOP_TIMEOUT_SEC = 5.0
HEALTH_POLL_INTERVAL_SEC = 0.05

DEFAULT_AUTH_FAILURE_WINDOW_SEC = 60.0
DEFAULT_AUTH_MAX_FAILURES_PER_CLIENT = 5
DEFAULT_AUTH_BASE_LOCKOUT_SEC = 30.0
DEFAULT_AUTH_MAX_LOCKOUT_SEC = 300.0
DEFAULT_AUTH_GLOBAL_MAX_FAILURES = 50
DEFAULT_AUTH_MAX_TRACKED_CLIENTS = 1024


@dataclass(slots=True)
class _ClientFailureState:
    failures: deque[float] = field(default_factory=deque)
    locked_until: float = 0.0
    lockout_count: int = 0
    last_seen: float = 0.0


class _AuthFailureThrottle:
    """Non-blocking per-client and global auth failure throttle shared across seed routes."""

    def __init__(
        self,
        *,
        window_sec: float = DEFAULT_AUTH_FAILURE_WINDOW_SEC,
        max_failures_per_client: int = DEFAULT_AUTH_MAX_FAILURES_PER_CLIENT,
        base_lockout_sec: float = DEFAULT_AUTH_BASE_LOCKOUT_SEC,
        max_lockout_sec: float = DEFAULT_AUTH_MAX_LOCKOUT_SEC,
        global_max_failures: int = DEFAULT_AUTH_GLOBAL_MAX_FAILURES,
        max_tracked_clients: int = DEFAULT_AUTH_MAX_TRACKED_CLIENTS,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._window_sec = float(window_sec)
        self._max_failures_per_client = int(max_failures_per_client)
        self._base_lockout_sec = float(base_lockout_sec)
        self._max_lockout_sec = float(max_lockout_sec)
        self._global_max_failures = int(global_max_failures)
        self._max_tracked_clients = int(max_tracked_clients)
        self._time = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._clients: dict[str, _ClientFailureState] = {}
        self._global_failures: deque[float] = deque()
        self._global_locked_until: float = 0.0

    def _prune_deque(self, timestamps: deque[float], cutoff: float) -> None:
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

    def _evict_if_needed_locked(self, now: float) -> None:
        if len(self._clients) < self._max_tracked_clients:
            return
        cutoff = now - self._window_sec
        stale_keys = [
            key
            for key, state in self._clients.items()
            if state.locked_until <= now
            and (not state.failures or state.failures[-1] <= cutoff)
            and (now - state.last_seen) >= self._max_lockout_sec
        ]
        for key in stale_keys:
            del self._clients[key]
        if len(self._clients) >= self._max_tracked_clients:
            # Never evict entries with an active lockout; doing so would reset
            # both the lockout window and the exponential backoff level.
            unlocked = [(key, state) for key, state in self._clients.items() if state.locked_until <= now]
            if not unlocked:
                return
            oldest_key = min(unlocked, key=lambda item: item[1].last_seen)[0]
            del self._clients[oldest_key]

    def check_allowed(self, client_key: str) -> float | None:
        """Return remaining retry-after seconds when throttled, or None if allowed."""
        now = self._time()
        with self._lock:
            retry_after = 0.0
            if self._global_locked_until > now:
                retry_after = max(retry_after, self._global_locked_until - now)
            state = self._clients.get(client_key)
            if state is not None and state.locked_until > now:
                retry_after = max(retry_after, state.locked_until - now)
            return retry_after if retry_after > 0.0 else None

    def record_success(self, client_key: str) -> None:
        with self._lock:
            self._clients.pop(client_key, None)

    def record_failure(self, client_key: str) -> None:
        now = self._time()
        cutoff = now - self._window_sec
        client_lockout: float | None = None
        global_lockout: float | None = None

        with self._lock:
            self._prune_deque(self._global_failures, cutoff)
            self._global_failures.append(now)
            if len(self._global_failures) >= self._global_max_failures:
                self._global_locked_until = max(self._global_locked_until, now + self._base_lockout_sec)
                self._global_failures.clear()
                global_lockout = self._global_locked_until - now

            state = self._clients.get(client_key)
            if state is None:
                self._evict_if_needed_locked(now)
                if len(self._clients) >= self._max_tracked_clients:
                    # Table saturated by active locks; global failure accounting above
                    # still bounds invalid attempts without evicting locked clients.
                    return
                state = _ClientFailureState()
                self._clients[client_key] = state
            elif state.locked_until <= now and (now - state.last_seen) >= self._max_lockout_sec:
                # Reset exponential backoff after a full quiet period.
                state.lockout_count = 0

            state.last_seen = now
            self._prune_deque(state.failures, cutoff)
            state.failures.append(now)
            if len(state.failures) >= self._max_failures_per_client:
                state.lockout_count += 1
                lockout_sec = min(
                    self._base_lockout_sec * (2 ** (state.lockout_count - 1)),
                    self._max_lockout_sec,
                )
                state.locked_until = now + lockout_sec
                state.failures.clear()
                client_lockout = lockout_sec

        if client_lockout is not None:
            logger.warning(
                "[RFork Seed] throttling authentication failures from %s for %.1fs",
                client_key,
                client_lockout,
            )
        if global_lockout is not None:
            logger.warning(
                "[RFork Seed] throttling seed authentication globally for %.1fs after repeated failures",
                global_lockout,
            )


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Extract a non-empty Bearer token from an Authorization header."""
    if not authorization:
        return None
    scheme, sep, token = authorization.strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None
    token = token.strip()
    return token or None


def _client_key_from_request(request: Request) -> str:
    # uvicorn runs with proxy_headers=False, so request.client reflects the TCP
    # socket peer rather than spoofable X-Forwarded-For headers.
    client = request.client
    if client is not None and client.host:
        return str(client.host)
    return "unknown"


def create_seed_app(
    expected_seed_key: str,
    info: SeedTransferInfo,
    *,
    expected_seed_token: str,
    auth_throttle: _AuthFailureThrottle | None = None,
) -> FastAPI:
    """Build the FastAPI application serving authenticated RFork seed metadata."""
    if not isinstance(expected_seed_key, str) or not expected_seed_key:
        raise ValueError("RFork seed key must be a non-empty string")
    validated_token = validate_seed_token(expected_seed_token)
    expected_key_bytes = expected_seed_key.encode("utf-8")
    validated_token_bytes = validated_token.encode("utf-8")
    throttle = auth_throttle or _AuthFailureThrottle()

    # Disable interactive OpenAPI UI on the internal weight-metadata listener.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    rfork_transfer_engine_info = (info.session_id, info.weights)
    rfork_seed_format_info = dict(info.formats or {})

    def _authorize(request: Request, seed_key: str | None, failure_status: HTTPStatus) -> Response | None:
        client_key = _client_key_from_request(request)
        provided_key = seed_key if isinstance(seed_key, str) else ""
        provided_token = _extract_bearer_token(request.headers.get("authorization")) or ""
        # Compare UTF-8 bytes unconditionally in constant time: hmac.compare_digest on
        # str raises TypeError for non-ASCII inputs, and evaluating both digests before
        # combining ensures wrong-token probes cannot distinguish valid vs invalid keys.
        # Valid credentials always succeed even during a lockout so unauthenticated
        # failure floods from shared-NAT or multi-IP peers cannot DoS legitimate receivers.
        key_ok = hmac.compare_digest(provided_key.encode("utf-8"), expected_key_bytes)
        token_ok = hmac.compare_digest(provided_token.encode("utf-8"), validated_token_bytes)
        if bool(key_ok & token_ok):
            throttle.record_success(client_key)
            return None

        retry_after = throttle.check_allowed(client_key)
        if retry_after is not None:
            return Response(
                status_code=HTTPStatus.TOO_MANY_REQUESTS,
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
        throttle.record_failure(client_key)
        return Response(status_code=failure_status)

    @app.get("/get_rfork_transfer_engine_info")
    def get_rfork_transfer_engine_info(request: Request, seed_key: str | None = None):
        rejected = _authorize(request, seed_key, HTTPStatus.NOT_FOUND)
        if rejected is not None:
            return rejected
        return {
            "rfork_protocol_version": RFORK_PROTOCOL_VERSION,
            "rfork_transfer_engine_info": rfork_transfer_engine_info,
            "rfork_transfer_engine_format_info": rfork_seed_format_info,
        }

    @app.get("/health_check_with_key")
    def health_check_with_key(request: Request, seed_key: str | None = None):
        rejected = _authorize(request, seed_key, HTTPStatus.BAD_REQUEST)
        if rejected is not None:
            return rejected
        return Response(status_code=HTTPStatus.OK)

    return app


@dataclass(slots=True)
class _ServerStartup:
    server: uvicorn.Server
    sock: socket.socket
    port: int
    seed_token: str = field(repr=False)


@dataclass(slots=True)
class _ServerStartupState:
    """Share startup resources before the worker hands them to the caller."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    startup: _ServerStartup | None = None


class RForkSeedServerHandle:
    """Own the RFork HTTP server and prevent failed health checks from leaving zombie threads."""

    def __init__(
        self,
        *,
        server: uvicorn.Server,
        sock: socket.socket,
        thread: threading.Thread,
        port: int,
        seed_token: str = "",
    ) -> None:
        self.server = server
        self.sock = sock
        self.thread = thread
        self.port = port
        self.seed_token = seed_token
        self._stop_lock = threading.Lock()
        self._stopped = False

    @property
    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def stop(self, timeout: float = SERVER_STOP_TIMEOUT_SEC) -> bool:
        """Request shutdown and join the server thread, idempotently."""
        with self._stop_lock:
            if not self._stopped:
                self.server.should_exit = True
                # Closing the socket wakes uvicorn versions waiting for socket activity.
                with suppress(OSError):
                    self.sock.close()
                self._stopped = True

        if self.thread is not threading.current_thread():
            self.thread.join(timeout=max(float(timeout), 0.0))
        stopped = not self.thread.is_alive()
        if not stopped:
            logger.warning("[RFork Seed] server thread did not stop within %.2fs", timeout)
        return stopped


class RForkSeedServerStartupError(RuntimeError):
    """Report seed-server startup failure and retain a live server handle when available."""

    def __init__(self, message: str, *, handle: RForkSeedServerHandle | None = None) -> None:
        super().__init__(message)
        self.handle = handle


def _create_bound_socket(bind_host: str, port: int = 0) -> socket.socket:
    """Create an IPv4 or IPv6 listener from the bind host's resolver result."""
    host = bind_host or "0.0.0.0"
    infos = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM, 0, socket.AI_PASSIVE)
    last_error: OSError | None = None
    for family, socktype, protocol, _, sockaddr in infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socktype, protocol)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(socket.SOMAXCONN)
            return sock
        except OSError as exc:
            last_error = exc
            if sock is not None:
                sock.close()
    if last_error is None:
        raise OSError(f"unable to resolve RFork seed bind host {host!r}")
    raise OSError(f"unable to bind RFork seed host {host!r} port {port}: {last_error}") from last_error


def _health_url(bind_host: str, sock: socket.socket, port: int) -> str:
    if sock.family == socket.AF_INET6:
        # Use the resolved address because IPv6 brackets require a literal rather than a hostname.
        host = str(sock.getsockname()[0]) or "::1"
        if host == "::" or host == "0:0:0:0:0:0:0:0":
            host = "::1"
        return f"http://[{host}]:{port}/health_check_with_key"
    host = str(sock.getsockname()[0]) or bind_host or "127.0.0.1"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    return f"http://{host}:{port}/health_check_with_key"


def _abort_startup(server: uvicorn.Server, sock: socket.socket) -> None:
    """Stop a bound server that must not start serving, releasing its listener socket."""
    server.should_exit = True
    with suppress(OSError):
        sock.close()


def start_fastapi_server(
    port_queue: queue.Queue[Any],
    expected_seed_key,
    info: SeedTransferInfo,
    *,
    expected_seed_token: str,
    stop_event: threading.Event,
    startup_state: _ServerStartupState,
    bind_host: str = "0.0.0.0",
    port: int = 0,
    fallback_to_dynamic_port: bool = False,
    auth_throttle: _AuthFailureThrottle | None = None,
):
    logger.debug("[RFork Seed] Preparing socket with port %s on %s...", port if port > 0 else "dynamic", bind_host)

    sock: socket.socket | None = None
    try:
        validated_token = validate_seed_token(expected_seed_token)
        app = create_seed_app(
            expected_seed_key,
            info,
            expected_seed_token=validated_token,
            auth_throttle=auth_throttle,
        )
        try:
            sock = _create_bound_socket(bind_host, port)
        except OSError as exc:
            bind_error = exc.__cause__ if isinstance(exc.__cause__, OSError) else exc
            if port <= 0 or not fallback_to_dynamic_port or bind_error.errno != errno.EADDRINUSE:
                raise
            logger.warning(
                "[RFork Seed] configured port %d on %s is already in use; falling back to an OS-assigned port",
                port,
                bind_host,
            )
            sock = _create_bound_socket(bind_host, 0)
        _, actual_port = sock.getsockname()[:2]
        logger.debug("[RFork Seed] Bound to port: %s", actual_port)

        # Disable ProxyHeadersMiddleware so X-Forwarded-For from loopback or
        # FORWARDED_ALLOW_IPS environments cannot spoof the per-client throttle key.
        config = uvicorn.Config(app, host=None, port=None, log_level="warning", proxy_headers=False)
        server = uvicorn.Server(config)
        startup = _ServerStartup(server=server, sock=sock, port=actual_port, seed_token=validated_token)
        # Publish before queue handoff so timeout cleanup always owns the socket.
        with startup_state.lock:
            startup_state.startup = startup
            if stop_event.is_set():
                _abort_startup(server, sock)
                return
            # Put the startup handle to the queue while still holding the lock to prevent
            # a race where _stop_startup_thread() closes the socket between the stop check
            # and the queue handoff.
            try:
                port_queue.put(startup)
            except Exception as exc:
                logger.error("[RFork Seed] Failed to send server handle via queue: %s", exc)
                _abort_startup(server, sock)
                return

        # A stop may arrive after the handoff but before the server starts serving.
        with startup_state.lock:
            if stop_event.is_set():
                _abort_startup(server, sock)
                return

        logger.debug("[RFork Seed] FastAPI server starting on port %s...", actual_port)
        server.run(sockets=[sock])
    except Exception as exc:
        logger.error("[RFork Seed] server thread failed: %s", exc)
        with suppress(Exception):
            port_queue.put_nowait(exc)
    finally:
        if sock is not None:
            with suppress(OSError):
                sock.close()


def _stop_startup_thread(
    thread: threading.Thread,
    startup_state: _ServerStartupState,
    stop_event: threading.Event,
    timeout: float = SERVER_STOP_TIMEOUT_SEC,
) -> bool:
    # Atomically cancel and snapshot the published resource to close the pre-handoff race.
    with startup_state.lock:
        stop_event.set()
        startup = startup_state.startup
        if startup is not None:
            startup.server.should_exit = True
            with suppress(OSError):
                startup.sock.close()
    thread.join(timeout=max(float(timeout), 0.0))
    if thread.is_alive():
        logger.warning("[RFork Seed] failed to join startup thread within %.2fs", timeout)
        return False
    return True


def start_rfork_server(
    seed_key,
    rfork_transfer_engine_info: SeedTransferInfo,
    health_timeout_sec: float = 30.0,
    *,
    bind_host: str = "0.0.0.0",
    port: int = 0,
    fallback_to_dynamic_port: bool = False,
    seed_token: str | None = None,
    auth_throttle: _AuthFailureThrottle | None = None,
) -> RForkSeedServerHandle:
    if isinstance(health_timeout_sec, bool) or not isinstance(health_timeout_sec, (int, float)):
        raise ValueError("health_timeout_sec must be a finite positive number")
    if not math.isfinite(float(health_timeout_sec)) or float(health_timeout_sec) <= 0:
        raise ValueError("health_timeout_sec must be a finite positive number")
    if not isinstance(seed_key, str) or not seed_key:
        raise ValueError("RFork seed key must be a non-empty string")
    effective_seed_token = generate_seed_token() if seed_token is None else validate_seed_token(seed_token)

    port_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
    startup_stop_event = threading.Event()
    startup_state = _ServerStartupState()

    def run_server() -> None:
        start_fastapi_server(
            port_queue,
            seed_key,
            rfork_transfer_engine_info,
            expected_seed_token=effective_seed_token,
            bind_host=bind_host,
            port=port,
            fallback_to_dynamic_port=fallback_to_dynamic_port,
            stop_event=startup_stop_event,
            startup_state=startup_state,
            auth_throttle=auth_throttle,
        )

    thread = threading.Thread(target=run_server, daemon=True, name="RForkSeedServer")
    thread.start()
    deadline = time.monotonic() + float(health_timeout_sec)

    try:
        remaining = deadline - time.monotonic()
        startup = port_queue.get(timeout=min(SERVER_STARTUP_QUEUE_TIMEOUT_SEC, max(remaining, 0.0)))
        if isinstance(startup, BaseException):
            raise RuntimeError("Child thread failed to start server") from startup
        if not isinstance(startup, _ServerStartup):
            raise RuntimeError(f"Child thread returned invalid server startup state: {startup!r}")
        with startup_state.lock:
            if startup_state.startup is not startup:
                raise RuntimeError("Child thread returned an unshared server startup state")
    except Exception as exc:
        logger.error("[RFork Seed] start server error for seed_key=%s: %s", seed_key, exc)
        stopped = _stop_startup_thread(thread, startup_state, startup_stop_event)
        with startup_state.lock:
            startup = startup_state.startup
        handle = (
            RForkSeedServerHandle(
                server=startup.server,
                sock=startup.sock,
                thread=thread,
                port=startup.port,
                seed_token=startup.seed_token,
            )
            if startup is not None
            else None
        )
        if not stopped:
            logger.warning("[RFork Seed] startup cleanup is incomplete; retaining the server handle for retry")
        raise RForkSeedServerStartupError("RFork seed server failed to start", handle=handle) from exc

    handle = RForkSeedServerHandle(
        server=startup.server,
        sock=startup.sock,
        thread=thread,
        port=startup.port,
        seed_token=startup.seed_token,
    )
    url = _health_url(bind_host, startup.sock, startup.port)
    healthy = False
    retry_count = 0
    last_error: object | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            response = requests.get(
                url,
                params={"seed_key": seed_key},
                headers={"Authorization": f"Bearer {effective_seed_token}"},
                timeout=min(10.0, remaining),
                allow_redirects=False,
            )
            if response.status_code == HTTPStatus.OK:
                healthy = True
                break
            last_error = f"unexpected status code {response.status_code} from health check"
        except Exception as exc:
            last_error = str(exc)
        retry_count += 1
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(HEALTH_POLL_INTERVAL_SEC, remaining))

    if healthy:
        if retry_count > 1:
            logger.info(
                "[RFork Seed] health check passed after %d retries for port %s",
                retry_count - 1,
                startup.port,
            )
        return handle

    logger.error(
        "[RFork Seed] health check timed out after %.1fs for port %s, last error: %s",
        health_timeout_sec,
        startup.port,
        last_error,
    )
    # Give cleanup a separate bounded budget so health timeout cannot leave a live thread.
    stopped = handle.stop()
    if not stopped:
        logger.warning("[RFork Seed] health check cleanup is incomplete; retaining the server handle for retry")
    raise RForkSeedServerStartupError(
        f"RFork seed server health check failed: {last_error}",
        handle=handle,
    )
