# SPDX-License-Identifier: Apache-2.0
"""HTTP client for the layerwise connector metaserver.

The client bundles the TLS/plain ``httpx.Client`` construction and the retry
loop that used to live in ``MooncakeLayerwiseConnectorScheduler`` so the
scheduler only composes it. Requests use a finite timeout so a hung metaserver
cannot block the scheduler executor forever, and ``close()`` is wired into the
scheduler shutdown (idempotent, best effort).

This module must not import ``vllm_ascend`` or the old V1 connector modules.
"""

from typing import TYPE_CHECKING, Any

import httpx
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The example metaserver can await producer dispatch/inference before replying.
# A read timeout is therefore not proof that P never started. Five seconds
# covers the TCP/TLS handshake and a connection-pool wait. Replaying a
# registration after a read/write failure could launch a second producer.
METASERVER_CONNECT_TIMEOUT_SECONDS = 5.0
METASERVER_READ_TIMEOUT_SECONDS = 30.0
METASERVER_WRITE_TIMEOUT_SECONDS = 30.0
METASERVER_POOL_TIMEOUT_SECONDS = 5.0
METASERVER_CONNECT_ATTEMPTS = 3


class MetaserverError(RuntimeError):
    """A failed registration and whether it is safe to release receive blocks."""

    def __init__(self, message: str, *, definitely_not_dispatched: bool) -> None:
        super().__init__(message)
        self.definitely_not_dispatched = definitely_not_dispatched


def _build_metaserver_timeout() -> httpx.Timeout:
    """Build the finite metaserver timeout from the module constants.

    Kept as a function so the values are read when the client is constructed:
    tests can shorten the constants instead of waiting for the 30 s read
    timeout.
    """
    return httpx.Timeout(
        connect=METASERVER_CONNECT_TIMEOUT_SECONDS,
        read=METASERVER_READ_TIMEOUT_SECONDS,
        write=METASERVER_WRITE_TIMEOUT_SECONDS,
        pool=METASERVER_POOL_TIMEOUT_SECONDS,
    )


class MetaserverClient:
    """Metaserver HTTP client with the connector's TLS and retry behaviour."""

    def __init__(self, vllm_config: "VllmConfig") -> None:
        tls_config: dict[str, Any] = vllm_config.kv_transfer_config.get_from_extra_config("tls_config", {})
        ssl_keyfile = tls_config.get("ssl_keyfile")
        ssl_certfile = tls_config.get("ssl_certfile")
        ssl_ca_certs = tls_config.get("ssl_ca_certs", False)
        ssl_keyfile_password = tls_config.get("ssl_keyfile_password")
        self.cert_path = (ssl_certfile, ssl_keyfile, ssl_keyfile_password)
        self.ssl_enable = tls_config.get("ssl_enable", False)
        self.ca_path = ssl_ca_certs
        timeout = _build_metaserver_timeout()
        if self.ssl_enable:
            self._client = httpx.Client(
                limits=httpx.Limits(max_connections=100000), timeout=timeout, cert=self.cert_path, verify=self.ca_path
            )
        else:
            self._client = httpx.Client(limits=httpx.Limits(max_connections=100000), timeout=timeout)
        self._closed = False

    def access(self, url, message) -> None:
        if self._closed:
            raise MetaserverError("Metaserver client is closed", definitely_not_dispatched=True)
        if not isinstance(url, (str, httpx.URL)):
            raise MetaserverError("Metaserver URL must be a string or httpx.URL", definitely_not_dispatched=True)
        for attempt in range(1, METASERVER_CONNECT_ATTEMPTS + 1):
            try:
                response = self._client.post(url, json=message)
                response.raise_for_status()
                return
            except Exception as error:
                retryable = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
                definitely_not_dispatched = retryable or isinstance(
                    error, (httpx.InvalidURL, httpx.UnsupportedProtocol)
                )
                logger.error("Metaserver registration failed. url=%s, attempt=%d, error=%s", url, attempt, error)
                if retryable and attempt < METASERVER_CONNECT_ATTEMPTS:
                    continue
                # HTTP errors can follow dispatch. Wait for P's terminal signal.
                raise MetaserverError(str(error), definitely_not_dispatched=definitely_not_dispatched) from error

    def close(self) -> None:
        """Close the underlying client once; idempotent and best effort."""
        if self._closed:
            return
        self._closed = True
        try:
            self._client.close()
        except Exception as e:
            logger.warning("Failed to close metaserver client. error=%s. ", e)


__all__ = ["MetaserverClient", "MetaserverError"]
