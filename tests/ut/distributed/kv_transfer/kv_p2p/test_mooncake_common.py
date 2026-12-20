"""Mooncake V1 wire format and task tracker contracts."""

import sys
import time
from dataclasses import dataclass

import msgspec
from vllm import envs

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common import protocol, tracker

# Field order of the metadata encoded on the wire. Hardcoded on purpose: it must
# not follow the implementation, otherwise a wire regression would go unnoticed.
PULL_AGENT_METADATA_FIELDS = (
    "engine_id",
    "te_rpc_port",
    "kv_group2layeridx",
    "block_size",
    "kv_caches_base_addr",
    "block_size_scale",
    "num_blocks",
    "block_lens",
    "block_strides",
    "local_ip",
    "handshake_port",
)
PULL_AGENT_METADATA_DEFAULT_FIELDS = ("local_ip", "handshake_port")
LAYERWISE_AGENT_METADATA_FIELDS = ("te_rpc_port", "layer_metadata")
LAYER_METADATA_FIELDS = ("tensor_group_idx", "kv_caches_base_addr", "block_len", "block_size_scale", "block_stride")


def test_agent_metadata_preserves_fields_and_adds_optional_stride():
    assert protocol.PullAgentMetadata.__struct_fields__ == PULL_AGENT_METADATA_FIELDS
    assert protocol.LayerwiseAgentMetadata.__struct_fields__ == LAYERWISE_AGENT_METADATA_FIELDS

    pull_metadata = protocol.PullAgentMetadata(
        engine_id="engine-0",
        te_rpc_port=9090,
        kv_group2layeridx={0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0])},
        block_size=128,
        kv_caches_base_addr=[[1024]],
        block_size_scale=[[1]],
        num_blocks=4,
        block_lens=[[1024]],
        block_strides=[[16]],
        local_ip="127.0.0.1",
        handshake_port=12345,
    )
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(pull_metadata))
    assert list(decoded) == list(PULL_AGENT_METADATA_FIELDS)

    # omit_defaults=True is part of the wire contract: default fields are absent.
    minimal_metadata = protocol.PullAgentMetadata(
        engine_id="engine-0",
        te_rpc_port=9090,
        kv_group2layeridx={},
        block_size=128,
        kv_caches_base_addr=[],
        block_size_scale=[],
        num_blocks=0,
        block_lens=[],
        block_strides=[],
    )
    decoded_minimal = msgspec.msgpack.decode(msgspec.msgpack.encode(minimal_metadata))
    assert list(decoded_minimal) == [
        field for field in PULL_AGENT_METADATA_FIELDS if field not in PULL_AGENT_METADATA_DEFAULT_FIELDS
    ]

    layer_metadata = protocol.LayerMetadata(
        tensor_group_idx=[0],
        kv_caches_base_addr=[1024],
        block_len=[1024],
        block_size_scale=[1],
    )
    layerwise_metadata = protocol.LayerwiseAgentMetadata(
        te_rpc_port=9090,
        layer_metadata={"layer_0": layer_metadata},
    )
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(layerwise_metadata))
    assert list(decoded) == list(LAYERWISE_AGENT_METADATA_FIELDS)
    assert list(decoded["layer_metadata"]["layer_0"]) == list(LAYER_METADATA_FIELDS)


def test_tracker_module_patch_surface():
    """The tracker module keeps ``time``/``envs`` module attributes for patching."""
    module = sys.modules[tracker.KVCacheTaskTracker.__module__]
    assert module is tracker
    assert module.time is time
    assert module.envs is envs


def test_tracker_behavior_unchanged():
    task_tracker = tracker.KVCacheTaskTracker()
    task_tracker.add_req_to_process("req-done")
    assert task_tracker.get_and_clear_finished_requests() == set()
    task_tracker.update_done_task_count("req-done")
    assert task_tracker.get_and_clear_finished_requests() == {"req-done"}
    assert task_tracker.get_and_clear_finished_requests() == set()

    task_tracker.add_req_to_process("req-not-transferred")
    task_tracker.add_not_transfer_request("req-not-transferred")
    assert task_tracker.get_and_clear_finished_requests() == {"req-not-transferred"}


def test_layerwise_stride_metadata_decodes_legacy_peers():
    old_layer = {"tensor_group_idx": [0], "kv_caches_base_addr": [1024], "block_len": [64], "block_size_scale": [1]}
    wire = msgspec.msgpack.encode({"te_rpc_port": 9090, "layer_metadata": {"layer": old_layer}})
    decoded = msgspec.msgpack.decode(wire, type=protocol.LayerwiseAgentMetadata)
    assert decoded.layer_metadata["layer"].block_stride == []

    @dataclass
    class LegacyLayerMetadata:
        tensor_group_idx: list[int]
        kv_caches_base_addr: list[int]
        block_len: list[int]
        block_size_scale: list[int]

    new_layer = protocol.LayerMetadata(**old_layer, block_stride=[128])
    legacy = msgspec.msgpack.decode(msgspec.msgpack.encode(new_layer), type=LegacyLayerMetadata)
    assert legacy.block_len == [64]
    assert legacy.kv_caches_base_addr == [1024]
