# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for Mooncake V1 layerwise scheduler and transfer tests."""

from types import SimpleNamespace

import httpx
from vllm.config.kv_transfer import KVTransferConfig

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import MetaserverClient


def make_metaserver_client(service=None):
    if service is None:
        return MetaserverClient(SimpleNamespace(kv_transfer_config=KVTransferConfig()))
    client = MetaserverClient.__new__(MetaserverClient)
    client._closed = False
    client._client = httpx.Client(transport=httpx.MockTransport(service))
    return client
