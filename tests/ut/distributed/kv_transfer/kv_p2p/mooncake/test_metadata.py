# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for Mooncake KV transfer metadata dataclasses."""

from dataclasses import replace

import msgspec
import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePCPTransferMetadata,
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)

from .helpers import make_metadata_groups, make_pp_metadata, make_transfer_metadata


def _make_transfer_metadata(**overrides):
    """Two-layer fixture for nested per-layer / multi-tensor validation cases."""
    defaults = dict(
        engine_id="engine-0",
        te_rpc_port=15000,
        block_size=128,
        cp_kv_cache_interleave_size=128,
        num_blocks=16,
        layer_names=["layer.0", "layer.1"],
        layer_dcp_sizes=[1, 2],
        layer_block_sizes=[128, 128],
        group_indices=[0, 0],
        kv_caches_base_addr=[[1000, 2000], [3000]],
        block_strides=[[64, 64], [128]],
        block_lens=[[64, 64], [128]],
        block_shapes=[[(2, 128, 8), (2, 128, 8)], [(1, 128, 16)]],
        block_size_scales=[[1, 1], [1]],
        indexer_replication_sizes=[0, 1],
        dcp_sharded=[False, True],
    )
    defaults.update(overrides)
    return MooncakeTransferMetadata(**defaults)


def _make_pp_metadata(**overrides):
    """Two-layer PP fixture for layer_name_to_index and PP dcp validation."""
    tp_meta = MooncakeTPTransferMetadata(
        te_rpc_port=15000,
        layer_indices=[0, 1],
        kv_caches_base_addr=[[1000, 2000], [3000]],
        local_ip="127.0.0.1",
        handshake_port=16000,
    )
    defaults = dict(
        block_size=128,
        cp_kv_cache_interleave_size=128,
        num_blocks=16,
        layer_names=["layer.0", "layer.1"],
        layer_dcp_sizes=[1, 2],
        layer_block_sizes=[128, 128],
        group_indices=[0, 0],
        block_strides=[[64, 64], [128]],
        block_lens=[[64, 64], [128]],
        block_shapes=[[(2, 128, 8), (2, 128, 8)], [(1, 128, 16)]],
        block_size_scales=[[1, 1], [1]],
        dcp_sharded=[False, True],
        metadata_by_pcp_rank={0: MooncakePCPTransferMetadata(metadata_by_tp_rank={0: tp_meta})},
        indexer_replication_sizes=[0, 1],
    )
    defaults.update(overrides)
    return MooncakePPTransferMetadata(**defaults)


@pytest.mark.parametrize("builder", [make_transfer_metadata, make_pp_metadata])
@pytest.mark.parametrize("sizes", [[], [0], [-1], [1, 2], [True], [1.5]])
def test_handshake_rejects_invalid_layer_dcp_sizes(builder, sizes):
    with pytest.raises(ValueError, match="layer_dcp_sizes"):
        builder(layer_dcp_sizes=sizes)


@pytest.mark.parametrize("builder", [make_transfer_metadata, make_pp_metadata])
def test_handshake_requires_layer_dcp_sizes_on_both_peers(builder):
    metadata = builder(layer_dcp_sizes=[4])
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(metadata))
    del decoded["layer_dcp_sizes"]
    with pytest.raises(msgspec.ValidationError, match="layer_dcp_sizes"):
        msgspec.msgpack.decode(msgspec.msgpack.encode(decoded), type=type(metadata))


@pytest.mark.parametrize("tp", [2, 4])
def test_handshake_merges_layer_dcp_sizes_by_name_and_checks_all_owners(tp):
    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    thread.engine_id, thread.pp_size, thread.pcp_size, thread.tp_size = "engine-p", 1, 1, tp
    thread.use_kv_pp = False
    # The layer order differs across ranks. Raw flags remain untouched.
    metadata = {
        rank: make_transfer_metadata(
            layer_names=["main", "index"] if rank % 2 == 0 else ["index", "main"],
            layer_dcp_sizes=[1, tp] if rank % 2 == 0 else [tp, 1],
        )
        for rank in range(tp)
    }
    merged = thread._merge_metadata_by_pp_rank(metadata)[0]
    assert merged.layer_names == ["index", "main"]
    assert merged.layer_dcp_sizes == [tp, 1]
    assert merged.dcp_sharded == [True, True]
    bad = {**metadata, tp - 1: replace(metadata[tp - 1], layer_dcp_sizes=[1, 1])}
    with pytest.raises(ValueError, match="mismatch in.*layer_dcp_sizes"):
        thread._merge_metadata_by_pp_rank(bad)
    thread.use_kv_pp = True
    with pytest.raises(ValueError, match="KVPP.*per-layer"):
        thread._merge_metadata_by_pp_rank(metadata)


def test_transfer_metadata_accepts_aligned_layer_fields() -> None:
    metadata = make_transfer_metadata(
        layer_names=["layer.0", "layer.1"],
        base_addrs=[[1000, 2000], [3000]],
        block_strides=[[128, 128], [256]],
        block_lens=[[64, 64], [256]],
        block_shapes=[[(1, 16, 2), (1, 16, 2)], [(2, 16, 4)]],
        block_size_scales=[[1, 1], [2]],
    )

    assert metadata.layer_names == ["layer.0", "layer.1"]
    assert metadata.kv_caches_base_addr[0] == [1000, 2000]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"layer_names": ["layer.0", "layer.1"], "group_indices": [0]}, "group_indices.*1 layers, expected 2"),
        ({"layer_names": ["layer.0", "layer.1"], "layer_block_sizes": [16]}, "layer_block_sizes.*1 layers, expected 2"),
        (
            {"layer_names": ["layer.0"], "base_addrs": [[1000, 2000]], "block_strides": [[128]]},
            "layer 'layer.0'.*block_strides",
        ),
    ],
)
def test_transfer_metadata_rejects_misaligned_fields(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_transfer_metadata(**kwargs)


def test_transfer_metadata_groups_msgpack_round_trip() -> None:
    groups = make_metadata_groups()

    encoded = msgspec.msgpack.encode(groups)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(encoded, type=MooncakeTransferMetadataGroups)

    assert decoded == groups
    assert decoded.metadata_by_pp_rank[0].metadata_by_pcp_rank[0].metadata_by_tp_rank[0].te_rpc_port == 9000


def test_connector_metadata_adds_complete_request() -> None:
    metadata = MooncakeConnectorMetadata()
    metadata.add_new_req(
        request_id="request-d",
        local_block_ids=([10, 11],),
        local_full_block_ids=([1, 2, 10, 11],),
        local_num_prompt_tokens=32,
        num_external_tokens=16,
        kv_transfer_params={
            "num_computed_tokens": 16,
            "remote_block_ids": ([20, 21],),
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_engine_id": "engine-p",
            "remote_request_id": "request-p",
            "remote_num_prompt_tokens": 31,
        },
    )

    request = metadata.requests["request-d"]
    assert request.local_block_ids == ([10, 11],)
    assert request.local_full_block_ids == ([1, 2, 10, 11],)
    assert request.local_num_prompt_tokens == 32
    assert request.num_computed_tokens == 16
    assert request.remote_request_id == "request-p"


@pytest.mark.parametrize("sizes", [[0], [1], [8]])
def test_transfer_metadata_accepts_indexer_replication_sizes(sizes) -> None:
    metadata = replace(make_transfer_metadata(), indexer_replication_sizes=sizes)
    encoded = msgspec.msgpack.encode(metadata)
    decoded: MooncakeTransferMetadata = msgspec.msgpack.decode(encoded, type=type(metadata))
    assert decoded.indexer_replication_sizes == sizes


@pytest.mark.parametrize("sizes", [[-1], [], [0, 1]])
def test_transfer_metadata_rejects_invalid_indexer_replication_sizes(sizes) -> None:
    with pytest.raises(ValueError, match="Invalid per-layer indexer replication sizes"):
        replace(make_transfer_metadata(), indexer_replication_sizes=sizes)


@pytest.mark.parametrize("null_field", [False, True])
def test_transfer_metadata_requires_indexer_replication_sizes(null_field) -> None:
    payload = msgspec.to_builtins(make_transfer_metadata())
    if null_field:
        payload["indexer_replication_sizes"] = None
    else:
        del payload["indexer_replication_sizes"]
    with pytest.raises(msgspec.ValidationError, match="indexer_replication_sizes"):
        msgspec.msgpack.decode(msgspec.msgpack.encode(payload), type=type(make_transfer_metadata()))


@pytest.mark.parametrize("interleave", [0, -1])
def test_transfer_metadata_rejects_nonpositive_cp_interleave(interleave) -> None:
    with pytest.raises(ValueError, match="interleave size must be positive"):
        replace(make_transfer_metadata(), cp_kv_cache_interleave_size=interleave)


def test_transfer_metadata_valid_defaults():
    meta = _make_transfer_metadata()
    assert meta.local_ip == ""
    assert meta.handshake_port == 0
    assert meta.hisparse_host_layers == ()
    assert meta.hisparse_shared_host is False
    assert meta.nhd_layers == ()


@pytest.mark.parametrize("bad_dcp", [[1], [1, 0], [1, -1], [1, True], [1, False]])
def test_transfer_metadata_rejects_multi_layer_invalid_dcp_sizes(bad_dcp):
    with pytest.raises(ValueError, match="layer_dcp_sizes"):
        _make_transfer_metadata(layer_dcp_sizes=bad_dcp)


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("layer_block_sizes", [128]),
        ("group_indices", [0]),
        ("dcp_sharded", [False]),
        ("kv_caches_base_addr", [[1000, 2000]]),
        ("block_strides", [[64, 64]]),
        ("block_lens", [[64, 64]]),
        ("block_shapes", [[(2, 128, 8), (2, 128, 8)]]),
        ("block_size_scales", [[1, 1]]),
    ],
)
def test_transfer_metadata_rejects_per_layer_length_mismatch(field_name, bad_value):
    with pytest.raises(ValueError, match=field_name):
        _make_transfer_metadata(**{field_name: bad_value})


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("block_strides", [[64], [128]]),
        ("block_lens", [[64], [128]]),
        ("block_shapes", [[(2, 128, 8)], [(1, 128, 16)]]),
        ("block_size_scales", [[1], [1]]),
    ],
)
def test_transfer_metadata_rejects_nested_cache_length_mismatch(field_name, bad_value):
    with pytest.raises(ValueError, match=field_name):
        _make_transfer_metadata(**{field_name: bad_value})


def test_pp_metadata_layer_name_to_index_and_dcp_validation():
    pp_meta = _make_pp_metadata()
    assert pp_meta.layer_name_to_index == {"layer.0": 0, "layer.1": 1}

    with pytest.raises(ValueError, match="layer_dcp_sizes"):
        _make_pp_metadata(layer_dcp_sizes=[1, True])


def test_connector_metadata_push_request_registration():
    meta = MooncakeConnectorMetadata()

    meta.add_new_req(
        request_id="req-pull",
        local_block_ids=([1, 2],),
        local_num_prompt_tokens=256,
        num_external_tokens=128,
        kv_transfer_params={
            "remote_block_ids": ([3, 4],),
            "remote_host": "10.0.0.1",
            "remote_port": 30000,
            "remote_engine_id": "prefill-0",
            "remote_request_id": "remote-req-pull",
            "remote_num_prompt_tokens": 256,
        },
    )
    pull_req = meta.requests["req-pull"]
    assert pull_req.num_computed_tokens == 0
    assert pull_req.local_full_block_ids == ()
    assert pull_req.do_virtual is False

    meta.add_new_push_req(
        request_id="req-push",
        local_block_ids=[[5, 6]],
        num_external_tokens=64,
        kv_transfer_params={"num_computed_tokens": 128, "do_virtual": True},
    )
    push_req = meta.push_requests["req-push"]
    assert push_req.local_block_ids == ((5, 6),)
    assert push_req.num_computed_tokens == 128
    assert push_req.do_virtual is True

    meta.add_new_push_send_req(
        request_id="req-send",
        local_block_ids=[[7, 8]],
        num_prompt_tokens=256,
        num_computed_tokens=128,
        num_scheduled_tokens=128,
        kv_transfer_params={
            "remote_request_id": "d-req-send",
            "remote_engine_id": "decode-0",
            "remote_host": "10.0.0.2",
            "remote_port": 30001,
            "remote_block_ids": [[9, 10]],
            "remote_num_computed_tokens": 0,
            "remote_num_external_tokens": 128,
            "remote_worker_addresses": [[0, 0, 0, "10.0.0.2:15000"]],
        },
        num_external_tokens=64,
    )
    send_req = meta.push_send_requests["req-send"]
    assert send_req.request_id == "d-req-send"
    assert send_req.local_block_ids == ((7, 8),)
    assert send_req.remote_block_ids == ((9, 10),)
    assert send_req.remote_worker_addresses == ((0, 0, 0, "10.0.0.2:15000"),)
    assert send_req.num_external_tokens == 64
