# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression for arbitrary contiguous PP plans and mixed cache groups."""

import re

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ChunkedTokenDatabase,
    KeyMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pp_partition import (
    PPTransferAddresses,
    cache_entry_layer_ids,
    layer_pp_rank,
    pp_pool_namespace,
    resolve_pp_partitions,
)

PLANS = [(12, 12, 12, 12), (12, 13, 13, 10), (13, 13, 13, 9), (25, 23), (26, 22)]
GROUPS = [
    list(range(3, 48, 4)),
    *[list(range(i, 48, 4)) for i in range(3)],
    [1],
    [48, 49],
    [],
]


@pytest.mark.parametrize("parts", PLANS)
def test_partition_ranges_and_draft_ownership(parts):
    assert resolve_pp_partitions(48, len(parts), ",".join(map(str, parts))) == parts
    start = 0
    for rank, count in enumerate(parts):
        assert [layer_pp_rank(i, parts) for i in range(start, start + count)] == [rank] * count
        start += count
    assert layer_pp_rank(48, parts) == layer_pp_rank(49, parts) == len(parts) - 1


@pytest.mark.parametrize(
    "size,expected",
    [
        (1, (48,)),
        (2, (24, 24)),
        (3, (16, 16, 16)),
        (4, (12,) * 4),
        (6, (8,) * 6),
        (8, (6,) * 8),
    ],
)
def test_default_partition_matches_core(size, expected):
    assert resolve_pp_partitions(48, size) == expected


@pytest.mark.parametrize("value", ["13,13,13", "13,13,13,8", "-1,13,13,23", "x,12,12,12", "", "0,0,0,0"])
def test_invalid_partition_rejected(value):
    with pytest.raises(ValueError):
        resolve_pp_partitions(48, 4, value)


def _database(parts, layers, segmented=False):
    counts = [2 if segmented else 1 + i % 3 for i in range(len(layers))]
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    n = offsets[-1]
    db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0)], [16], list(parts))
    db.set_group_buffers(
        {0: [10000 * (i + 1) for i in range(n)]},
        {0: [64] * n},
        group_num_layers={0: len(layers)},
        group_layer_cache_entry_offsets={0: offsets},
        group_physical_layer_indices={0: layers},
        group_cache_entry_segments={0: [(i, 2) for _ in layers for i in range(2)]} if segmented else None,
    )
    return db


@pytest.mark.parametrize("parts", PLANS)
@pytest.mark.parametrize("layers", GROUPS, ids=["qsa", "gdn0", "gdn1", "gdn2", "ple", "draft", "empty"])
@pytest.mark.parametrize("segmented", [False, True], ids=["full", "partial"])
def test_group_descriptors_round_trip_without_missing_or_duplicate_owners(parts, layers, segmented):
    db = _database(parts, layers, segmented)
    addresses, sizes, _ = db.prepare_value(4 if segmented else 0, 8 if segmented else 16, [2])
    keys, routed, byte_sizes = db.decode_adaptor_prefill_pp(["m@pp_rank:0@g:0@h"], [addresses], [sizes])
    ends = []
    end = 0
    for count in parts:
        end += count
        ends.append(end)
    expected = {}
    for index, physical in enumerate(getattr(addresses, "layer_ids", ())):
        rank = next((r for r, stop in enumerate(ends) if physical < stop), len(parts) - 1)
        expected.setdefault(rank, []).append(index)
    assert len(keys) == len(expected)
    for key, values, lengths in zip(keys, routed, byte_sizes):
        rank = int(re.search(r"@pp_rank:(\d+)", key).group(1))
        assert values == [addresses[i] for i in expected[rank]]
        assert lengths == [sizes[i] for i in expected[rank]]
        assert values
    assert sorted(v for values in routed for v in values) == sorted(addresses)
    # Lookup expansion must ask the identical owner ranks, including PLE/draft.
    lookup, _, _ = db.decode_adaptor_prefill_pp(["m@pp_rank:0@g:0@h"], [[]], [[]])
    assert lookup == keys


def test_clipped_addresses_keep_source_ownership():
    db = _database((12, 13, 13, 10), [1, 12, 25, 38], segmented=True)
    addresses, sizes, _ = db.prepare_value(4, 8, [2])
    assert isinstance(addresses, PPTransferAddresses)
    assert addresses.layer_ids == (1, 12, 25, 38)
    assert len(addresses) == 4  # Not the eight registered descriptors.
    assert sizes == [32] * 4


@pytest.mark.parametrize(
    "layers,offsets,n",
    [
        ([1], [0, 1], 2),
        ([1, 2], [0, 2, 1], 1),
        ([1, 1], [0, 1, 2], 2),
        ([-1], [0, 1], 1),
    ],
)
def test_invalid_cache_descriptor_metadata_rejected(layers, offsets, n):
    with pytest.raises(ValueError):
        cache_entry_layer_ids(layers, offsets, n)


def test_unknown_legacy_layout_fails_closed_for_nonuniform_pp():
    db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0)], [16], [13, 13, 13, 9])
    with pytest.raises(ValueError, match="ownership"):
        db.decode_adaptor_prefill_pp(["m@pp_rank:0"], [[1, 2]], [[4, 4]])


def test_namespace_separates_plans_and_legacy_objects():
    keys = {pp_pool_namespace("model", parts) for parts in PLANS}
    assert len(keys) == len(PLANS)
    assert "model" not in keys
    assert pp_pool_namespace("model", None) == pp_pool_namespace("model", (48,)) == "model"
    assert pp_pool_namespace("model", PLANS[1]) == pp_pool_namespace("model", list(PLANS[1]))


@pytest.mark.parametrize("parts", [(0, 24, 24, 0), (48,), (1, 47)])
def test_empty_and_singleton_stage_boundaries(parts):
    assert resolve_pp_partitions(48, len(parts), ",".join(map(str, parts))) == parts
    expected = [rank for rank, count in enumerate(parts) for _ in range(count)]
    assert [layer_pp_rank(layer, parts) for layer in range(48)] == expected
    assert layer_pp_rank(48, parts) == len(parts) - 1


@pytest.mark.parametrize("layers,size,expected", [(10, 4, (2, 3, 3, 2)), (5, 2, (3, 2))])
def test_uneven_default_matches_core(layers, size, expected):
    assert resolve_pp_partitions(layers, size) == expected


@pytest.mark.parametrize("parts", PLANS)
def test_gdn_head_and_pp_ownership_survive_full_checkpoint_address_preparation(parts):
    db = ChunkedTokenDatabase([KeyMetadata("m", 1, 0, 0)], [16], list(parts))
    db.set_group_buffers(
        {0: [1000, 2000, 3000, 4000]},
        {0: [16] * 4},
        {0: [64] * 4},
        group_num_layers={0: 2},
        group_layer_cache_entry_offsets={0: [0, 2, 4]},
        group_physical_layer_indices={0: [0, 47]},
        group_head_ranks={0: (2, 3, 2, 3)},
    )
    addresses, sizes, _ = db.prepare_value(0, 16, [2])
    key = "m@head_or_tp_rank:1@pp_rank:0@group:0@cache_role:kv@hash"
    keys, destination, lengths = db.decode_adaptor_prefill_pp([key], [addresses], [sizes])
    assert len(keys) == 4
    assert destination == [[1128], [2128], [3128], [4128]]
    assert lengths == [[16]] * 4
    assert [int(re.search(r"@head_or_tp_rank:(\d+)", k)[1]) for k in keys] == [2, 3, 2, 3]
    assert [int(re.search(r"@pp_rank:(\d+)", k)[1]) for k in keys] == [0, 0, len(parts) - 1, len(parts) - 1]
    with pytest.raises(ValueError, match="complete state"):
        db.prepare_value(0, 8, [2])


def test_full_block_groups_reused_and_replaced_on_registration(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import token_database

    db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0)], [16], [24, 24])
    key = "m@pp_rank:0@group:0@cache_role:kv@hash"
    calls = []

    def rank(layer, parts):
        calls.append(layer)
        return layer_pp_rank(layer, parts)

    monkeypatch.setattr(token_database, "layer_pp_rank", rank)
    for layers, expected in [([0, 47], [[100], [200]]), ([25, 47], [[100, 200]])]:
        db.set_group_buffers(
            {0: [100, 200]},
            {0: [16, 16]},
            group_layer_cache_entry_offsets={0: [0, 1, 2]},
            group_physical_layer_indices={0: layers},
        )
        calls.clear()
        addr, sizes, _ = db.prepare_value(0, 16, [0])
        _, dest, _ = db.decode_adaptor_prefill_pp([key] * 256, [addr] * 256, [sizes] * 256)
        assert dest == expected * 256
        assert not calls
        clipped = PPTransferAddresses([200], [47])
        assert db.decode_adaptor_prefill_pp([key], [clipped], [[8]]) == (
            [key.replace("@pp_rank:0", "@pp_rank:1")],
            [[200]],
            [[8]],
        )
        assert calls == [47]
