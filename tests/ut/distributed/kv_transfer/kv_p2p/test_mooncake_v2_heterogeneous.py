# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.model_layouts.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16,
    DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.mooncake_heterogeneous_adapter import (
    STAGING_ALIGNMENT_BYTES,
    HeterogeneousTransferPolicy,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.transfer_layout import (
    LAYOUT_METADATA_VERSION,
    KVCacheTensorLayout,
    LayoutOffer,
    WorkerLayout,
)


def test_layout_offer_negotiates_only_registered_directional_route():
    source = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_INT8_BF16)
    target = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_FP8_PACKED)
    reply = source.reply(msgspec.msgpack.encode(target), b"metadata")

    decoded_source, metadata = target.unwrap(reply)

    assert decoded_source == source
    assert metadata == b"metadata"
    with pytest.raises(ValueError, match="Unsupported KV transfer"):
        LayoutOffer(LAYOUT_METADATA_VERSION, "unknown.layout.v1").reply(msgspec.msgpack.encode(target), b"metadata")


def test_layout_offer_rejects_version_and_identity_mismatch():
    source = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_INT8_BF16)
    target = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_FP8_PACKED)
    reply = source.reply(msgspec.msgpack.encode(target), b"metadata")
    wrong_target = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_INT8_BF16)

    with pytest.raises(ValueError, match="Inconsistent Mooncake KV layout"):
        wrong_target.unwrap(reply)
    with pytest.raises(ValueError, match="Unsupported KV layout handshake version"):
        LayoutOffer(LAYOUT_METADATA_VERSION - 1, source.kind).route_to(target)


def test_worker_layout_msgpack_round_trip_keeps_per_component_geometry():
    layout = WorkerLayout(
        version=LAYOUT_METADATA_VERSION,
        kind=DEEPSEEK_V4_FLASH_INT8_BF16,
        group_sizes=[32],
        layers={
            "layer.k_cache": [
                KVCacheTensorLayout(
                    name="layer.k_cache",
                    region_index=0,
                    offset=64,
                    shape=[64, 32, 1, 512],
                    stride=[16384, 512, 512, 1],
                    dtype="torch.bfloat16",
                    group_ids=[0],
                    tensor_index=0,
                )
            ]
        },
    )

    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(layout), type=WorkerLayout)

    assert decoded == layout


def test_v2_policy_uses_registered_model_strategy_without_connector_branches():
    policy = HeterogeneousTransferPolicy()

    assert len(policy.strategies) == 1
    assert policy.strategies[0].target_kind == DEEPSEEK_V4_FLASH_FP8_PACKED
    assert policy.strategies[0].converter_key == DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8



def test_staging_allocation_is_aligned_and_partitions_registered_storage():
    staging_size = 4096
    buffer_count = 3
    allocation = HeterogeneousTransferPolicy.allocate_staging(
        torch.device("cpu"), staging_size, buffer_count
    )
    assert allocation.registered_base_addr % STAGING_ALIGNMENT_BYTES == 0
    assert allocation.registered_size_bytes == staging_size * buffer_count
    assert [buffer.numel() for buffer in allocation.buffers] == [staging_size] * buffer_count
    assert [buffer.data_ptr() for buffer in allocation.buffers] == [
        allocation.registered_base_addr + index * staging_size
        for index in range(buffer_count)
    ]


def test_worker_layout_validation_rejects_component_outside_registered_page():
    view = KVCacheTensorLayout(
        name="layer.k_cache", region_index=0, offset=0, shape=[2, 4],
        stride=[4, 1], dtype="torch.uint8", group_ids=[0], tensor_index=0,
    )
    layout = WorkerLayout(
        version=LAYOUT_METADATA_VERSION,
        kind=DEEPSEEK_V4_FLASH_INT8_BF16,
        group_sizes=[4],
        layers={"layer.k_cache": [view]},
    )
    metadata = SimpleNamespace(
        layer_names=["layer.k_cache"], group_indices=[0], num_blocks=2,
        block_size_scales=[[1]], block_strides=[[4]],
    )
    layout.validate(metadata, [0], [[4096]])
    invalid_view = msgspec.structs.replace(view, offset=1)
    invalid_layout = msgspec.structs.replace(
        layout, layers={"layer.k_cache": [invalid_view]}
    )
    with pytest.raises(ValueError, match="Invalid page stride or extent"):
        invalid_layout.validate(metadata, [0], [[4096]])


def test_v2_policy_rejects_peer_without_versioned_worker_layout():
    view = KVCacheTensorLayout(
        name="layer.k_cache", region_index=0, offset=0, shape=[2, 4],
        stride=[4, 1], dtype="torch.uint8", group_ids=[0], tensor_index=0,
    )
    layout = WorkerLayout(
        version=LAYOUT_METADATA_VERSION,
        kind=DEEPSEEK_V4_FLASH_INT8_BF16,
        group_sizes=[4],
        layers={"layer.k_cache": [view]},
    )
    local = SimpleNamespace(
        layer_names=["layer.k_cache"], group_indices=[0], num_blocks=2,
        block_size_scales=[[1]], block_strides=[[4]],
        kv_caches_base_addr=[[4096]],
    )
    remote = SimpleNamespace(metadata_by_pp_rank={
        0: SimpleNamespace(metadata_by_pcp_rank={
            0: SimpleNamespace(metadata_by_tp_rank={
                0: SimpleNamespace(transfer_layout=None)
            })
        })
    })
    policy = HeterogeneousTransferPolicy(strategies=())
    policy.target = layout
    policy.offer = LayoutOffer(LAYOUT_METADATA_VERSION, layout.kind)
    with pytest.raises(ValueError, match="requires a versioned layout"):
        policy.resolve_peer_plan(local, remote, {}, {})
