"""Layerwise metaserver client construction, retries and failure classification."""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_metaserver_client
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    MetaserverClient,
    MetaserverError,
)


def _mock_client(tls_config=None):
    lookup = MagicMock(return_value=tls_config or {})
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=lookup))
    with patch.object(httpx, "Client") as create:
        client = MetaserverClient(config)
    lookup.assert_called_once_with("tls_config", {})
    return client, create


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
    client, create = _mock_client(tls_config if tls else {})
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
    client, create = _mock_client()
    return client, create.return_value


def test_client_timeout_follows_module_constants(monkeypatch):
    """The timeout is rebuilt per client so tests can shorten the constants."""
    monkeypatch.setattr(metaserver, "METASERVER_CONNECT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(metaserver, "METASERVER_READ_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_WRITE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(metaserver, "METASERVER_POOL_TIMEOUT_SECONDS", 0.4)
    _, create = _mock_client()
    _assert_finite_timeout(create.call_args.kwargs["timeout"])


def test_access_posts_once(mock_client):
    client, mock_http_client = mock_client
    client.access("http://metaserver", {"request_id": "req-1"})
    mock_http_client.post.assert_called_once_with("http://metaserver", json={"request_id": "req-1"})
    mock_http_client.post.return_value.raise_for_status.assert_called_once_with()


@pytest.mark.parametrize("succeeds", [False, True])
def test_access_retries_only_connection_failures(mock_client, succeeds):
    client, http = mock_client
    errors = [httpx.ConnectError("first"), httpx.PoolTimeout("second") if succeeds else httpx.ConnectTimeout("second")]
    final = MagicMock() if succeeds else httpx.PoolTimeout("last")
    http.post.side_effect = [*errors, final]
    with patch.object(metaserver, "logger") as logger:
        if succeeds:
            client.access("http://metaserver", {"request_id": "req-1"})
        else:
            with pytest.raises(MetaserverError, match="last") as exc:
                client.access("http://metaserver", {"request_id": "req-1"})
            assert exc.value.definitely_not_dispatched
            assert exc.value.__cause__ is final
    assert http.post.call_count == 3
    assert logger.error.call_count == (2 if succeeds else 3)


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
    service = MagicMock(return_value=httpx.Response(status))
    with closing(make_metaserver_client(service)) as client, pytest.raises(MetaserverError) as exc:
        client.access("http://metaserver", {"request_id": "req-1"})
    assert not exc.value.definitely_not_dispatched
    assert isinstance(exc.value.__cause__, httpx.HTTPStatusError)
    service.assert_called_once()


@pytest.mark.parametrize("url", [None, 123, "ftp://metaserver", ""])
def test_invalid_url_is_known_not_dispatched(url):
    with closing(make_metaserver_client()) as client, pytest.raises(MetaserverError) as exc:
        client.access(url, {"request_id": "req-1"})
    assert exc.value.definitely_not_dispatched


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
