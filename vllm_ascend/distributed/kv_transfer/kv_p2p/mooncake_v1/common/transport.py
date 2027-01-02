# SPDX-License-Identifier: Apache-2.0
"""V1 socket lifetime, DEALER support and polling."""

import contextlib
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Any

import zmq
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket


@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Iterator[Any]:  # type: ignore
    """Context manager for a ZMQ socket"""

    if socket_type not in (zmq.ROUTER, zmq.REQ, zmq.DEALER):  # type: ignore
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None  # type: ignore
    try:
        ctx = zmq.Context()  # type: ignore
        yield make_zmq_socket(ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER)  # type: ignore
    finally:
        if ctx is not None:
            ctx.destroy(linger=0)


class RemoteSocketPool:
    """Pool REQ sockets by endpoint with bounded send and receive times.

    Closing is terminal. Borrowers retain their sockets and ZMQ contexts
    until they return or discard them, even if the pool closes first.
    """

    def __init__(self, timeout: float = 1.0):
        self.timeout = timeout
        self.lock = threading.Lock()
        self.sockets: dict[str, deque[Any]] = defaultdict(deque)
        # Sockets created by ``get`` own the context stored here; it is used by
        # ``close``/``return_socket`` to destroy the contexts this pool created.
        # Contexts of checked-out sockets stay here until they are returned.
        self._contexts: dict[Any, Any] = {}
        # Terminal state; set by ``close``.
        self._closed = False

    def get(self, remote_host: str, remote_handshake_port: int) -> Any:  # type: ignore
        """Get a socket to the remote host."""
        remote_path = make_zmq_path("tcp", remote_host, remote_handshake_port)
        with self.lock:
            if self._closed:
                raise RuntimeError("RemoteSocketPool is closed")
            if self.sockets[remote_path]:
                return self.sockets[remote_path].popleft()

            ctx = zmq.Context()  # type: ignore
            sock = make_zmq_socket(
                ctx=ctx,
                path=remote_path,
                socket_type=zmq.REQ,  # type: ignore
                bind=False,
            )
            sock.setsockopt(
                zmq.SNDTIMEO,  # type: ignore
                int(self.timeout * 1000),
            )
            sock.setsockopt(
                zmq.RCVTIMEO,  # type: ignore
                int(self.timeout * 1000),
            )
            self._contexts[sock] = ctx
            return sock

    def return_socket(
        self,
        sock: Any,  # type: ignore
        remote_host: str,
        remote_handshake_port: int,
    ) -> None:
        """Release a borrowed socket instead of pooling it after shutdown."""
        remote_path = make_zmq_path("tcp", remote_host, remote_handshake_port)
        with self.lock:
            if not self._closed:
                self.sockets[remote_path].append(sock)
                return
            ctx = self._contexts.pop(sock, None)
        self._close_socket(sock, ctx, remote_path)

    def close(self) -> None:
        """Detach idle sockets under the lock and close them outside it."""
        with self.lock:
            if self._closed:
                return
            self._closed = True
            pooled = [
                (remote_path, sock, self._contexts.pop(sock, None))
                for remote_path, sock_queue in self.sockets.items()
                for sock in sock_queue
            ]
            self.sockets = defaultdict(deque)
        for remote_path, sock, ctx in pooled:
            self._close_socket(sock, ctx, remote_path)

    def discard(self, sock: Any) -> None:  # type: ignore
        """Release a failed socket and the context it owns."""
        with self.lock:
            ctx = self._contexts.pop(sock, None)
        self._close_socket(sock, ctx, "<discarded>")

    def _close_socket(self, sock: Any, ctx: Any, remote_path: str) -> None:  # type: ignore
        """Close one socket and destroy its context, logging failures."""
        try:
            sock.close(linger=0)
        except Exception:
            logger.warning("Failed to close pooled socket. path=%s. ", remote_path)
        if ctx is None:
            return
        try:
            ctx.destroy(linger=0)
        except Exception:
            logger.warning("Failed to destroy socket context. path=%s. ", remote_path)


def ensure_zmq_recv_with_poller(
    socket: zmq.Socket,  # type: ignore
    poller: zmq.Poller,  # type: ignore
    path: str,
    timeout: float = 1.0,
    max_retries: int = 3,
) -> bytes:
    retries_left = max_retries
    while True:
        try:
            if dict(poller.poll(int(timeout * 1000))):  # milliseconds
                data = socket.recv()
                return data
            else:
                raise zmq.ZMQError("Receive timeout")  # type: ignore
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Receive failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Receive failed after all retries. error=%s. ", e)
                raise RuntimeError(f"Failed to receive data from {path} after {max_retries} retries: {e}")
