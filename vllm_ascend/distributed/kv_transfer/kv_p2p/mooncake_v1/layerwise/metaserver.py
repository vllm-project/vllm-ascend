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
# covers the TCP/TLS handshake and a connection-pool wait. Replaying a legacy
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

    def claim(self, url: str, message: dict[str, Any]) -> dict[str, Any]:
        """Only this P attempt may repeat a claim after a lost response."""
        for attempt in range(METASERVER_CONNECT_ATTEMPTS):
            try:
                response = self._client.post(url, json=message, timeout=METASERVER_CONNECT_TIMEOUT_SECONDS)
                if response.status_code == 410:
                    return {}
                response.raise_for_status()
                return response.json()
            except Exception:
                if attempt + 1 == METASERVER_CONNECT_ATTEMPTS:
                    # No destination reached the scheduler. A lost response
                    # may still have recorded our ownership at the proxy.
                    if not message.get("abandon"):
                        self.claim(url, dict(message, abandon=True))
                    raise
        return {}

    def access(self, url, message, *, received=None) -> None:
        if self._closed:
            raise MetaserverError("Metaserver client is closed", definitely_not_dispatched=True)
        if not isinstance(url, (str, httpx.URL)):
            raise MetaserverError("Metaserver URL must be a string or httpx.URL", definitely_not_dispatched=True)
        generation = message.get("remote_request_id") if message.get("use_prefill_claim") else None
        may_have_dispatched = False
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._client.post(url, json=message)
                # A live P claim can span multiple read deadlines. Recheck
                # only this same generation, never resubmit a legacy POST.
                if generation and response.status_code == 202 and response.json().get("pending") == generation:
                    if self._closed or message.get("received"):
                        return
                    may_have_dispatched = True
                    # A valid reply resets consecutive failures. When D has
                    # drained, retry only the final acknowledgement.
                    attempt = 0
                    if received is not None and received():
                        message = dict(message, received=True)
                    continue
                # A generic 404/5xx can arrive after P started writing. Only an
                # explicit rejection for this registration proves it never could.
                if generation and response.status_code == 410 and response.json().get("not_dispatched") == generation:
                    raise MetaserverError("Prefill was not dispatched", definitely_not_dispatched=True)
                response.raise_for_status()
                return
            except MetaserverError:
                raise
            except Exception as error:
                retryable = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
                definitely_not_dispatched = retryable or isinstance(
                    error, (httpx.InvalidURL, httpx.UnsupportedProtocol)
                )
                logger.error("Metaserver registration failed. url=%s, attempt=%d, error=%s", url, attempt, error)
                # The negotiated proxy deduplicates registrations and can
                # repeat an explicit rejection if its first reply was lost.
                # A later connect error cannot settle an earlier ambiguous POST.
                may_have_dispatched |= not definitely_not_dispatched
                if attempt < METASERVER_CONNECT_ATTEMPTS and (
                    retryable or (generation and isinstance(error, httpx.HTTPError))
                ):
                    continue
                raise MetaserverError(str(error), definitely_not_dispatched=not may_have_dispatched) from error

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
