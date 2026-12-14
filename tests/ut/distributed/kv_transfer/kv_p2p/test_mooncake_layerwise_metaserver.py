"""Tests for the layerwise metaserver client.

The real ``httpx.Client`` is replaced with a mock so no network call is made;
the retry loop is exercised through a mock ``post``.
"""

import types
from unittest.mock import MagicMock, patch

import httpx
import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    MetaserverClient,
    MetaserverError,
)


def _fake_config(tls_config):
    get_from_extra_config = MagicMock(return_value=tls_config)
    return types.SimpleNamespace(
        kv_transfer_config=types.SimpleNamespace(get_from_extra_config=get_from_extra_config)
    ), get_from_extra_config


def _assert_finite_timeout(timeout):
    assert timeout is not None
    assert timeout.connect == metaserver.METASERVER_CONNECT_TIMEOUT_SECONDS
    assert timeout.read == metaserver.METASERVER_READ_TIMEOUT_SECONDS
    assert timeout.write == metaserver.METASERVER_WRITE_TIMEOUT_SECONDS
    assert timeout.pool == metaserver.METASERVER_POOL_TIMEOUT_SECONDS


def test_default_timeout_is_finite():
    _assert_finite_timeout(metaserver._build_metaserver_timeout())
    assert metaserver.METASERVER_CONNECT_TIMEOUT_SECONDS <= 5.0
    assert metaserver.METASERVER_READ_TIMEOUT_SECONDS >= 30.0


@pytest.mark.parametrize("tls", [False, True])
def test_client_construction(tls):
    tls_config = {
        "ssl_keyfile": "key.pem",
        "ssl_certfile": "cert.pem",
        "ssl_ca_certs": "ca.pem",
        "ssl_keyfile_password": "secret",
        "ssl_enable": True,
    }
    config, lookup = _fake_config(tls_config if tls else {})
    with patch.object(metaserver.httpx, "Client") as create:
        client = MetaserverClient(config)
    lookup.assert_called_once_with("tls_config", {})
    kwargs = create.call_args.kwargs
    assert kwargs["limits"] == httpx.Limits(max_connections=100000)
    _assert_finite_timeout(kwargs["timeout"])
    assert client._client is create.return_value
    assert client._closed is False
    assert client.ssl_enable is tls
    if tls:
        assert kwargs["cert"] == client.cert_path == ("cert.pem", "key.pem", "secret")
        assert kwargs["verify"] == client.ca_path == "ca.pem"
    else:
        assert "cert" not in kwargs and "verify" not in kwargs
        assert client.cert_path == (None, None, None)
        assert client.ca_path is False


@pytest.fixture
def mock_client():
    config, _ = _fake_config({})
    with patch.object(metaserver.httpx, "Client") as create:
        client = MetaserverClient(config)
    return client, create.return_value


def test_client_timeout_follows_module_constants(monkeypatch):
    """The timeout is rebuilt per client so tests can shorten the constants."""
    monkeypatch.setattr(metaserver, "METASERVER_CONNECT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(metaserver, "METASERVER_READ_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_WRITE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(metaserver, "METASERVER_POOL_TIMEOUT_SECONDS", 0.4)
    config, _ = _fake_config({})
    with patch.object(metaserver.httpx, "Client") as mock_client_cls:
        MetaserverClient(config)

    _assert_finite_timeout(mock_client_cls.call_args.kwargs["timeout"])


def test_access_posts_once(mock_client):
    client, mock_http_client = mock_client
    client.access("http://metaserver", {"request_id": "req-1"})
    mock_http_client.post.assert_called_once_with("http://metaserver", json={"request_id": "req-1"})
    mock_http_client.post.return_value.raise_for_status.assert_called_once_with()


def test_access_retries_three_times_then_raises(mock_client):
    client, mock_http_client = mock_client
    errors = [httpx.ConnectError("first"), httpx.ConnectTimeout("second"), httpx.PoolTimeout("last")]
    mock_http_client.post.side_effect = errors

    with patch.object(metaserver, "logger") as mock_logger, pytest.raises(MetaserverError, match="last") as exc:
        client.access("http://metaserver", {"request_id": "req-1"})

    assert mock_http_client.post.call_count == 3
    assert mock_logger.error.call_count == 3
    assert exc.value.definitely_not_dispatched
    assert exc.value.__cause__ is errors[-1]


def test_access_retries_then_succeeds(mock_client):
    client, mock_http_client = mock_client
    mock_http_client.post.side_effect = [httpx.ConnectError("first"), httpx.PoolTimeout("second"), MagicMock()]

    with patch.object(metaserver, "logger") as mock_logger:
        client.access("http://metaserver", {"request_id": "req-1"})

    assert mock_http_client.post.call_count == 3
    assert mock_logger.error.call_count == 2


@pytest.mark.parametrize(
    "error_type", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, RuntimeError]
)
def test_ambiguous_dispatch_error_is_not_retried(mock_client, error_type):
    client, mock_http_client = mock_client
    error = error_type("reply lost")
    mock_http_client.post.side_effect = error
    with pytest.raises(MetaserverError) as exc:
        client.access("http://metaserver", {"request_id": "req-1"})
    assert not exc.value.definitely_not_dispatched
    assert exc.value.__cause__ is error
    assert mock_http_client.post.call_count == 1


@pytest.mark.parametrize("status", [400, 404, 410, 503])
def test_http_failure_is_reported_without_replaying_dispatch(status):
    calls = []

    def service(request):
        calls.append(request)
        return httpx.Response(status, request=request)

    client = MetaserverClient.__new__(MetaserverClient)
    client._closed = False
    client._client = httpx.Client(transport=httpx.MockTransport(service))
    try:
        with pytest.raises(MetaserverError) as exc:
            client.access("http://metaserver", {"request_id": "req-1"})
        assert not exc.value.definitely_not_dispatched
        assert isinstance(exc.value.__cause__, httpx.HTTPStatusError)
        assert len(calls) == 1
    finally:
        client.close()


@pytest.mark.parametrize("url", [None, 123, "ftp://metaserver", ""])
def test_invalid_url_is_known_not_dispatched(url):
    client = MetaserverClient.__new__(MetaserverClient)
    client._closed = False
    client._client = httpx.Client()
    try:
        with pytest.raises(MetaserverError) as exc:
            client.access(url, {"request_id": "req-1"})
        assert exc.value.definitely_not_dispatched
    finally:
        client.close()


@pytest.mark.parametrize("fails", [False, True])
def test_close_is_terminal_and_idempotent(mock_client, fails):
    client, mock_http_client = mock_client
    if fails:
        mock_http_client.close.side_effect = RuntimeError("close failed")
    with patch.object(metaserver, "logger") as logger:
        client.close()
        client.close()
    mock_http_client.close.assert_called_once_with()
    assert logger.warning.call_count == int(fails)
    assert client._closed is True
    with pytest.raises(MetaserverError) as exc:
        client.access("http://metaserver", {})
    assert exc.value.definitely_not_dispatched
    mock_http_client.post.assert_not_called()
