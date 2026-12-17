# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-exact CPU coverage of cross-PCP GDN state serialization."""

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.head_shard_transfer import plan_gdn_head_shards


@pytest.mark.parametrize("channel_axis", [0, 1])
@pytest.mark.parametrize("num_shards", [1, 2, 4])
@pytest.mark.parametrize("element_size", [1, 2, 4])
def test_gdn_producer_objects_reconstruct_consumer_state(channel_axis, num_shards, element_size):
    parts = (8, 8, 16)
    shape = (sum(parts), 3) if channel_axis == 0 else (3, sum(parts))
    ssm = (8, 3, 2)
    original = [
        bytes((i * 17 + component * 31) % 251 for i in range(count * element_size))
        for component, count in enumerate([shape[0] * shape[1], 48])
    ]
    plans = plan_gdn_head_shards(shape, (shape[1], 1), parts, ssm, (6, 2, 1), (element_size, element_size), num_shards)
    restored = [bytearray(len(data)) for data in original]
    coverage = [bytearray(len(data)) for data in original]
    for plan in plans:
        # Construct the actual compact producer state, then independently plan
        # its serialization with one shard. Each producer object must match
        # the sizes and order expected by the consumer's scatter descriptors.
        producer = [
            b"".join(
                original[s.component][s.offset_bytes : s.offset_bytes + s.size_bytes]
                for s in plan
                if s.component == component
            )
            for component in [0, 1]
        ]
        local_shape = (shape[0] // num_shards, shape[1]) if channel_axis == 0 else (shape[0], shape[1] // num_shards)
        (local_plan,) = plan_gdn_head_shards(
            local_shape,
            (local_shape[1], 1),
            tuple(x // num_shards for x in parts),
            (ssm[0] // num_shards, *ssm[1:]),
            (6, 2, 1),
            (element_size, element_size),
            1,
        )
        assert len(plan) == len(local_plan)
        for destination, source in zip(plan, local_plan):
            assert destination.component == source.component
            assert destination.size_bytes == source.size_bytes
            data = producer[source.component][source.offset_bytes : source.offset_bytes + source.size_bytes]
            offset = destination.offset_bytes
            restored[destination.component][offset : offset + len(data)] = data
            for i in range(offset, offset + len(data)):
                coverage[destination.component][i] += 1
    assert [bytes(x) for x in restored] == original
    assert all(all(count == 1 for count in component) for component in coverage)


def test_gdn_qkv_partition_is_not_flat_buffer_halving():
    plan = plan_gdn_head_shards((3, 32), (32, 1), (8, 8, 16), (8, 3, 2), (6, 2, 1), (2, 2), 2)
    assert [(s.offset_bytes, s.size_bytes) for s in plan[0][:3]] == [(0, 8), (16, 8), (32, 16)]
    assert plan[1][0].offset_bytes == 8


@pytest.mark.parametrize("change", ["nondivisible", "conv_stride", "ssm_stride", "ambiguous", "zero_shards"])
def test_gdn_head_shard_planner_rejects_unsafe_geometry(change):
    args = dict(
        conv_shape=(3, 32),
        conv_stride=(32, 1),
        conv_parts=(8, 8, 16),
        ssm_shape=(8, 3, 2),
        ssm_stride=(6, 2, 1),
        element_sizes=(2, 2),
        num_shards=2,
    )
    if change == "nondivisible":
        args["num_shards"] = 3
    elif change == "conv_stride":
        args["conv_stride"] = (33, 1)
    elif change == "ssm_stride":
        args["ssm_stride"] = (7, 2, 1)
    elif change == "ambiguous":
        args["conv_shape"] = (32, 32)
        args["conv_stride"] = (32, 1)
    else:
        args["num_shards"] = 0
    with pytest.raises(ValueError):
        plan_gdn_head_shards(**args)


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_exp_text"])
@pytest.mark.parametrize("role,local_pcp,peer_pcp", [("kv_producer", 2, 1), ("kv_consumer", 1, 2)])
def test_actual_outer_and_text_config_types_enable_the_same_wire(model_type, role, local_pcp, peer_pcp):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.head_shard_transfer import resolve_gdn_wire_heads
    from vllm_ascend.models import uses_gdn_head_sharding

    assert uses_gdn_head_sharding(model_type)
    assert resolve_gdn_wire_heads(True, role, 2, local_pcp, 2, peer_pcp) == 4
    assert resolve_gdn_wire_heads(True, role, 2, 1, 2, 1) == 0


def test_gdn_wire_does_not_silently_accept_unimplemented_topologies():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.head_shard_transfer import resolve_gdn_wire_heads
    from vllm_ascend.models import uses_gdn_head_sharding

    assert not uses_gdn_head_sharding("other_model")
    assert resolve_gdn_wire_heads(False, "kv_consumer", 2, 1, 2, 2) == 0
    with pytest.raises(NotImplementedError):
        resolve_gdn_wire_heads(True, "kv_consumer", 2, 1, 4, 2)
    with pytest.raises(NotImplementedError):
        resolve_gdn_wire_heads(True, "kv_producer", 2, 2, 2, 1, layerwise=True)
