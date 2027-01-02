# SPDX-License-Identifier: Apache-2.0
"""Public payloads exchanged with the scheduler and the legacy D2RH queue."""

from dataclasses import asdict
from queue import Queue

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_d2rh_connector import KVCacheRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import (
    GroupPull,
    MooncakeConnectorMetadata,
)


def test_d2rh_queue_preserves_payload_and_field_order():
    receiver = object.__new__(KVCacheRecvingThread)
    receiver.request_queue = Queue()
    payload = {
        "request_id": "req",
        "local_block_ids": ([1, 2],),
        "remote_block_ids": ([3, 4],),
        "local_block_ids_replicate_k": ([1],),
        "remote_block_ids_replicate_k": ([3],),
        "group_pulls": [GroupPull(0, 0, 1)],
        "remote_engine_id": "engine",
        "remote_request_id": "remote",
        "remote_host": "host",
        "remote_handshake_port": 5555,
        "num_computed_tokens": 8,
        "remote_port_send_num": {5555: {"num": 1, "host": "host"}},
        "all_task_done": True,
        "shard_idx": 1,
        "remote_block_size": 16,
        "awaiting_kvs": False,
    }
    receiver.add_request(**payload)
    assert list(receiver.request_queue.get_nowait().items()) == list(payload.items())


def test_scheduler_metadata_preserves_group_layout_and_legacy_defaults():
    metadata = MooncakeConnectorMetadata()
    peer = {
        "remote_block_ids": ([7, 8],),
        "remote_engine_id": "engine",
        "remote_request_id": "remote",
        "remote_host": "host",
        "remote_port": 5555,
    }
    layout = {
        "num_computed_tokens": 4,
        "remote_pcp_size": 2,
        "remote_dcp_size": 4,
        "remote_ptp_size": 8,
        "remote_multi_nodes_meta_mapping": {"1": {"handshake_port": 5560}},
        "num_prompt_blocks": 3,
        "remote_block_size": 16,
        "do_virtual": True,
        "remote_group_page_tokens": [8],
        "remote_group_first_pages": [4],
    }
    metadata.add_new_req("grouped", ([1, 2],), 2, peer | layout, local_full_block_ids=([1],))
    assert asdict(metadata.requests["grouped"]) == {
        **peer,
        **layout,
        "local_block_ids": ([1, 2],),
        "num_external_tokens": 2,
        "local_full_block_ids": ([1],),
    }

    metadata.add_new_req("legacy", ([],), 0, peer)
    legacy = metadata.requests["legacy"]
    assert legacy.num_computed_tokens == legacy.num_prompt_blocks == legacy.remote_block_size == 0
    assert legacy.remote_pcp_size == legacy.remote_dcp_size == 1
    assert legacy.remote_ptp_size is None
    assert legacy.remote_multi_nodes_meta_mapping == {}
    assert legacy.local_full_block_ids == ()
    assert legacy.do_virtual is False
    assert legacy.remote_group_page_tokens is legacy.remote_group_first_pages is None
