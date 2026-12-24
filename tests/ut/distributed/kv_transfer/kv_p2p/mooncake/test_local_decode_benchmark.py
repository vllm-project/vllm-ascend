# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import connector

from . import test_push_scheduler, test_virtual_pull

push_scheduler = test_push_scheduler.scheduler


def make_connector(extra, role="kv_consumer", scheduler=None):
    transfer = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config=extra)
    config = SimpleNamespace(kv_transfer_config=transfer)
    cache = SimpleNamespace(kv_cache_groups=[object(), object()], transfer_group_ids=(0, 1))
    with (
        patch.object(connector, "MooncakePullConnectorScheduler", return_value=scheduler),
        patch.object(connector, "MooncakePushConnectorScheduler", return_value=scheduler),
    ):
        return connector.MooncakeConnectorV2(config, KVConnectorRole.SCHEDULER, cache)


@pytest.mark.parametrize("value", ["false", 1, None])
def test_reject_non_boolean(value):
    with pytest.raises(ValueError, match="local_decode_benchmark must be a boolean"):
        make_connector({"local_decode_benchmark": value})


def test_reject_producer():
    with pytest.raises(ValueError, match="requires kv_role='kv_consumer'"):
        make_connector({"local_decode_benchmark": True}, role="kv_producer")


@pytest.mark.parametrize("extra", [{}, {"local_decode_benchmark": False}])
def test_disabled_keeps_request_routing(extra):
    c = make_connector(extra, scheduler=MagicMock())
    for params in (None, test_virtual_pull.params(), test_virtual_pull.params(virtual=True)):
        req = SimpleNamespace(kv_transfer_params=params)
        c.on_new_request(req)
        assert req.kv_transfer_params is params


@pytest.mark.parametrize("layerwise", [False, True])
def test_all_requests_use_virtual_prefill(push_scheduler, layerwise):
    scheduler = push_scheduler if layerwise else test_virtual_pull.scheduler()
    scheduler.need_truncate = True
    if layerwise:
        scheduler.metaserver_client = MagicMock()
        scheduler.metaserver_client.get_failed_requests.return_value = {}
    c = make_connector({"local_decode_benchmark": True, "use_layerwise": layerwise}, scheduler=scheduler)
    scheduler.kv_transfer_config = c.kv_transfer_config
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2], [3, 4])
    blocks.get_unhashed_block_ids_all_groups.return_value = ([2], [4])
    original = test_virtual_pull.params()
    for name, length, params in (("a", 32, None), ("b", 48, original), ("hit", 17, None)):
        req = SimpleNamespace(
            request_id=name, num_prompt_tokens=length, prompt_token_ids=list(range(length)), kv_transfer_params=params
        )
        c.on_new_request(req)
        assert req.kv_transfer_params["do_virtual"] is True
        external = length - 1 - 16
        assert c.get_num_new_matched_tokens(req, 16) == (external, external > 0)
        if external:
            assert c.get_loaded_kv_cache_group_ids(req) == ()
        c.update_state_after_alloc(req, blocks, external)
        assert c.get_num_new_matched_tokens(req, 16) == (0, False)

    assert original == test_virtual_pull.params()
    meta = c.build_connector_meta(MagicMock())
    requests = meta.push_requests if layerwise else meta.requests
    assert set(requests) == {"a", "b"}
    assert all(r.do_virtual for r in requests.values())
    assert (requests["a"].num_external_tokens, requests["b"].num_external_tokens) == (15, 31)
    if layerwise:
        scheduler.metaserver_client.submit.assert_not_called()
    else:
        assert requests["a"].remote_request_id == "a"
        assert requests["b"].remote_num_prompt_tokens == 48
        assert len(requests["a"].remote_block_ids) == 2
        scheduler._heartbeat_thread.add_request.assert_not_called()
        scheduler._recving_thread.add_request.assert_not_called()
        assert not scheduler._reqs_recv_info
