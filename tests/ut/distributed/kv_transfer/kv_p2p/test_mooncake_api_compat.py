# SPDX-License-Identifier: Apache-2.0
"""Mooncake V1 connector discovery and legacy request IDs."""

import pytest
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, SupportsHMA
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_ascend.distributed.kv_transfer import register_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_connector as pull
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_layerwise_connector as layerwise
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_d2rh_connector import MooncakeD2RHConnectorV1


@pytest.mark.parametrize(
    "connector_cls", [pull.MooncakeConnector, layerwise.MooncakeLayerwiseConnector, MooncakeD2RHConnectorV1]
)
def test_mooncake_cache_registration_and_hit_source(connector_cls):
    config = KVTransferConfig(kv_connector=connector_cls.__name__, kv_role="kv_both", kv_buffer_device="npu")
    assert connector_cls.kv_cache_access(config) == KVCacheAccess.REGISTERS
    instance = connector_cls.__new__(connector_cls)
    request = object()
    assert instance.get_external_cache_hit_sources(request, 64) == {CacheHitSource.P2P: 64}
    assert instance.get_external_cache_hit_sources(request, 0) == {}


@pytest.mark.parametrize("disabled, suffix", [(None, "-abcdef01"), ("0", "-abcdef01"), ("1", "")])
def test_layerwise_external_request_id_preserves_sample_and_user_suffix(monkeypatch, disabled, suffix):
    if disabled is None:
        monkeypatch.delenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", raising=False)
    else:
        monkeypatch.setenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", disabled)
    external_id = "1_chatcmpl-user-12345678"
    assert layerwise.get_external_request_id(external_id + suffix) == external_id


def test_connector_factory_resolves_entry_classes(monkeypatch):
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    register_connector()
    for name, entry in (
        ("MooncakeConnectorV1", pull.MooncakeConnector),
        ("MooncakeLayerwiseConnector", layerwise.MooncakeLayerwiseConnector),
        ("MooncakeD2RHConnectorV1", MooncakeD2RHConnectorV1),
    ):
        assert KVConnectorFactory.get_connector_class_by_name(name) is entry
        assert issubclass(entry, KVConnectorBase_V1)
        assert issubclass(entry, SupportsHMA)
