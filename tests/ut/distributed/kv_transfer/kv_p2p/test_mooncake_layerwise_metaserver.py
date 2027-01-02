# SPDX-License-Identifier: Apache-2.0
"""Layerwise metaserver HTTP contracts. Scheduler tests cover dispatch outcomes."""

import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_metaserver_client
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    MetaserverClient,
    MetaserverError,
)

URL = "http://metaserver"
MESSAGE = {"request_id": "req-1"}


@pytest.mark.parametrize("tls", [False, True])
def test_client_tls_and_timeouts(tls):
    options = {
        "ssl_keyfile": "key.pem",
        "ssl_certfile": "cert.pem",
        "ssl_ca_certs": "ca.pem",
        "ssl_keyfile_password": "secret",
        "ssl_enable": True,
    }
    config = {"tls_config": options} if tls else {}
    with patch.object(httpx, "Client") as create:
        MetaserverClient(SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=config.get)))
    kwargs = create.call_args.kwargs
    assert kwargs["timeout"] == httpx.Timeout(connect=5, pool=5, read=30, write=30)
    if tls:
        assert kwargs["cert"] == ("cert.pem", "key.pem", "secret")
        assert kwargs["verify"] == "ca.pem"
    else:
        assert "cert" not in kwargs and "verify" not in kwargs


def test_connection_retries_preserve_registration():
    service = Mock(side_effect=[httpx.ConnectError("offline"), httpx.PoolTimeout("busy"), httpx.Response(200)])
    with closing(make_metaserver_client(service)) as client:
        client.access(URL, MESSAGE)
    assert service.call_count == 3
    for (request,) in (attempt.args for attempt in service.call_args_list):
        assert request.method == "POST" and request.url == httpx.URL(URL)
        assert json.loads(request.content) == MESSAGE


@pytest.mark.parametrize(
    "failure",
    [400, 404, 410, 503, httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, RuntimeError],
)
def test_ambiguous_dispatch_error_is_not_retried(failure):
    if isinstance(failure, int):
        service = Mock(return_value=httpx.Response(failure))
        failure = httpx.HTTPStatusError
    else:
        service = Mock(side_effect=failure("lost"))
    with closing(make_metaserver_client(service)) as client, pytest.raises(MetaserverError) as exc:
        client.access(URL, MESSAGE)
    assert not exc.value.definitely_not_dispatched
    assert isinstance(exc.value.__cause__, failure)
    service.assert_called_once()


@pytest.mark.parametrize("url", [None, 123, "ftp://metaserver", ""])
def test_invalid_url_is_known_not_dispatched(url):
    with closing(make_metaserver_client()) as client, pytest.raises(MetaserverError) as exc:
        client.access(url, MESSAGE)
    assert exc.value.definitely_not_dispatched


@pytest.mark.parametrize("fails", [False, True])
def test_close_is_terminal_and_idempotent(fails):
    service = Mock()
    client = make_metaserver_client(service)
    with patch.object(client._client, "close", side_effect=RuntimeError("close failed") if fails else None) as close:
        client.close()
        client.close()
        close.assert_called_once_with()
    with pytest.raises(MetaserverError) as exc:
        client.access(URL, MESSAGE)
    assert exc.value.definitely_not_dispatched
    service.assert_not_called()
