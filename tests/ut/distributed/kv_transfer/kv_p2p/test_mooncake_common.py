"""Mooncake V1 wire compatibility."""

from dataclasses import dataclass

import msgspec

from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_connector as pull
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_layerwise_connector as layerwise


def test_pull_wire_field_order_and_omitted_defaults():
    fields = (
        "engine_id",
        "te_rpc_port",
        "kv_group2layeridx",
        "block_size",
        "kv_caches_base_addr",
        "block_size_scale",
        "num_blocks",
        "block_lens",
        "block_strides",
    )
    metadata = pull.MooncakeAgentMetadata("engine-0", 9090, {}, 128, [[1024]], [[1]], 4, [[1024]], [[16]])
    assert tuple(msgspec.msgpack.decode(msgspec.msgpack.encode(metadata))) == fields

    metadata.local_ip = "127.0.0.1"
    metadata.handshake_port = 12345
    assert tuple(msgspec.msgpack.decode(msgspec.msgpack.encode(metadata))) == (*fields, "local_ip", "handshake_port")


def test_layerwise_stride_metadata_decodes_legacy_peers():
    @dataclass
    class LegacyLayerMetadata:
        tensor_group_idx: list[int]
        kv_caches_base_addr: list[int]
        block_len: list[int]
        block_size_scale: list[int]

    legacy = LegacyLayerMetadata([0], [1024], [64], [1])
    wire = msgspec.msgpack.encode({"te_rpc_port": 9090, "layer_metadata": {"layer": legacy}})
    decoded = msgspec.msgpack.decode(wire, type=layerwise.MooncakeAgentMetadata)
    assert decoded.layer_metadata["layer"].block_stride == []

    decoded.layer_metadata["layer"].block_stride = [128]
    current = msgspec.msgpack.decode(msgspec.msgpack.encode(decoded))
    assert list(current) == ["te_rpc_port", "layer_metadata"]
    layer = current["layer_metadata"]["layer"]
    assert list(layer) == [*vars(legacy), "block_stride"]
    assert msgspec.convert(layer, type=LegacyLayerMetadata) == legacy
