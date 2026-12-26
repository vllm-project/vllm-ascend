# SPDX-License-Identifier: Apache-2.0

import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import utils
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    SizedDict,
    as_kv_cache_tensors,
    coalesce_adjacent_page_components,
    collect_configured_register_regions,
    ensure_zmq_recv,
    ensure_zmq_send,
    get_global_kv_cache_groups,
    get_group_distinct_specs,
    get_spec_dcp_rank,
    get_spec_dcp_size,
    group_concurrent_contiguous,
    split_if_not_byte_contiguous,
    string_to_int64_hash,
    zmq_ctx,
)

from .helpers import make_circular_spec, make_full_spec, make_kv_cache_tensor, make_sfa_indexer_spec


@pytest.mark.parametrize("ordinary_dcp_size", [1, 2, 4])
@pytest.mark.parametrize("sharded", [False, True])
def test_spec_transfer_width_preserves_ordinary_dcp(ordinary_dcp_size, sharded):
    spec = replace(make_full_spec(), dcp_sharded=sharded)
    assert get_spec_dcp_size(spec, ordinary_dcp_size, is_circular=False) == (ordinary_dcp_size if sharded else 1)
    assert get_spec_dcp_rank(spec, ordinary_dcp_rank=1, tp_rank=3) == 1


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_transfer_width_follows_planned_spec_without_model_config(tp, enabled, sharded):
    span = 128 * tp
    full = make_full_spec(block_size=span)
    index = replace(
        make_sfa_indexer_spec(block_size=span, replication_size=1),
        indexer_cp_size=tp if enabled else 1,
        dcp_sharded=sharded,
    )
    assert get_spec_dcp_size(full, 1, is_circular=False) == 1
    assert get_spec_dcp_size(index, 1, is_circular=False) == (tp if enabled else 1)
    assert get_spec_dcp_rank(index, ordinary_dcp_rank=0, tp_rank=tp - 1) == (tp - 1 if enabled else 0)
    assert index.block_size == span and index.dcp_sharded is sharded


def test_transfer_width_keeps_replicated_indexer_unsharded():
    assert get_spec_dcp_size(make_sfa_indexer_spec(replication_size=4), 4, is_circular=False) == 1


def test_transfer_width_uses_group_policy_before_legacy_layout_tags():
    spec = replace(make_circular_spec(), dcp_sharded=True)
    assert get_spec_dcp_size(spec, 4, is_circular=False) == 4
    assert get_spec_dcp_size(make_full_spec(), 4, is_circular=True) == 1


def test_as_kv_cache_tensors_normalizes_supported_inputs() -> None:
    first = torch.empty(1)
    second = torch.empty(1)

    assert as_kv_cache_tensors(first) == (first,)
    assert as_kv_cache_tensors([first, second]) == (first, second)
    with pytest.raises(TypeError, match="must be a tensor"):
        as_kv_cache_tensors([first, object()])


def test_sized_dict_evicts_oldest_entry_and_initializes_missing_value() -> None:
    values: SizedDict[str, dict[int, list[int]]] = SizedDict(max_size=2)
    values["a"] = {0: [1]}
    values["b"] = {0: [2]}
    values["c"] = {0: [3]}

    assert list(values) == ["b", "c"]
    assert values["missing"] == {}
    assert list(values) == ["c", "missing"]


def test_collect_register_regions_deduplicates_shared_storage() -> None:
    backing = torch.empty(128, dtype=torch.uint8)
    config = SimpleNamespace(
        kv_cache_tensors=[
            make_kv_cache_tensor(
                layers=["layer.0"],
                layer_stride=64,
                block_stride=64,
                offset=0,
                size=backing.nbytes,
            ),
            make_kv_cache_tensor(
                layers=["layer.1"],
                layer_stride=64,
                block_stride=64,
                offset=64,
                size=backing.nbytes,
            ),
        ]
    )

    regions = collect_configured_register_regions(
        config,
        {"layer.0": backing[:64], "layer.1": backing[64:]},
    )

    assert regions.ptrs == [backing.data_ptr()]
    assert regions.lengths == [backing.nbytes]
    assert regions.logical_tensor_count == 2


def test_collect_register_regions_handles_independent_storages() -> None:
    first = torch.empty(32, dtype=torch.uint8)
    second = torch.empty(48, dtype=torch.uint8)
    config = SimpleNamespace(
        kv_cache_tensors=[
            make_kv_cache_tensor(
                layers=["layer.0", "layer.1"],
                layer_stride=40,
                block_stride=40,
                offset=0,
                size=80,
            )
        ]
    )

    regions = collect_configured_register_regions(config, {"layer.0": first, "layer.1": second})

    assert set(zip(regions.ptrs, regions.lengths)) == {
        (first.data_ptr(), first.nbytes),
        (second.data_ptr(), second.nbytes),
    }


def test_collect_register_regions_recovers_aligned_backing_before_view() -> None:
    alignment = 2 * 1024 * 1024
    backing_size = 2 * alignment
    raw = torch.empty(backing_size + alignment, dtype=torch.uint8)
    aligned_offset = (-raw.data_ptr()) % alignment
    backing = raw[aligned_offset : aligned_offset + backing_size]
    logical_view = backing[alignment + 64 :]
    config = SimpleNamespace(
        kv_cache_tensors=[
            make_kv_cache_tensor(
                layers=["layer.0"],
                layer_stride=backing_size,
                block_stride=alignment,
                offset=alignment,
                size=backing_size,
            )
        ]
    )

    regions = collect_configured_register_regions(
        config,
        {"layer.0": logical_view},
    )

    assert regions.ptrs == [backing.data_ptr()]
    assert regions.lengths == [backing_size]


def test_group_concurrent_contiguous_honors_byte_strides() -> None:
    src_groups, dst_groups = group_concurrent_contiguous(
        [1, 2, 4],
        [10, 11, 13],
        src_block_stride=64,
        dst_block_stride=64,
        block_len=64,
    )

    assert src_groups == [[1, 2], [4]]
    assert dst_groups == [[10, 11], [13]]


def test_split_if_not_byte_contiguous_preserves_fast_path_identity() -> None:
    src = [[1, 2]]
    dst = [[3, 4]]

    result_src, result_dst = split_if_not_byte_contiguous(src, dst, 64, 64, 64)

    assert result_src is src
    assert result_dst is dst


def test_string_hash_is_stable_and_distinguishes_inputs() -> None:
    assert string_to_int64_hash("request") == string_to_int64_hash("request")
    assert string_to_int64_hash("request") != string_to_int64_hash("other")


def test_zmq_ctx_rejects_unknown_socket_type() -> None:
    with pytest.raises(ValueError, match="Unexpected socket type"), zmq_ctx(-1, "tcp://127.0.0.1:1"):
        pass


@pytest.mark.parametrize("detach_parent_package", [False, True])
def test_zmq_ctx_destroys_context(monkeypatch: pytest.MonkeyPatch, detach_parent_package: bool) -> None:
    if detach_parent_package:
        # Other CPU tests can replace parent packages while child modules stay cached.
        parent = importlib.import_module("vllm_ascend.distributed.kv_transfer")
        monkeypatch.delattr(parent, "kv_p2p", raising=False)
    context = MagicMock()
    socket = MagicMock()
    monkeypatch.setattr(zmq, "Context", MagicMock(return_value=context))
    monkeypatch.setattr(
        utils,
        "make_zmq_socket",
        MagicMock(return_value=socket),
    )

    with zmq_ctx(zmq.REQ, "tcp://127.0.0.1:1") as result:  # type: ignore[attr-defined]
        assert result is socket

    context.destroy.assert_called_once_with(linger=0)


def test_zmq_retry_helpers_succeed_after_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils.time, "sleep", MagicMock())
    socket = MagicMock()
    socket.send.side_effect = [zmq.ZMQError("transient"), None]  # type: ignore[attr-defined]
    socket.recv.side_effect = [zmq.ZMQError("transient"), b"response"]  # type: ignore[attr-defined]

    ensure_zmq_send(socket, b"request", "tcp://peer", max_retries=2)
    assert ensure_zmq_recv(socket, "tcp://peer", max_retries=2) == b"response"
    assert socket.send.call_count == 2
    assert socket.recv.call_count == 2


def test_zmq_retry_helpers_raise_after_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils.time, "sleep", MagicMock())
    socket = MagicMock()
    socket.send.side_effect = zmq.ZMQError("failed")  # type: ignore[attr-defined]
    socket.recv.side_effect = zmq.ZMQError("failed")  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="Failed to send"):
        ensure_zmq_send(socket, b"request", "tcp://peer", max_retries=2)
    with pytest.raises(RuntimeError, match="Failed to receive"):
        ensure_zmq_recv(socket, "tcp://peer", max_retries=2)


def test_coalesce_adjacent_page_components_merges_full_packed_pages_and_respects_boundaries() -> None:
    assert coalesce_adjacent_page_components([]) == []
    # Four byte-adjacent components [K | V | K_scale | V_scale] filling one 1088-byte page.
    packed = [
        (1000, 5000, 1088, 1088, 512),
        (1512, 5512, 1088, 1088, 512),
        (2024, 6024, 1088, 1088, 32),
        (2056, 6056, 1088, 1088, 32),
    ]
    assert coalesce_adjacent_page_components(packed) == [(1000, 5000, 1088, 1088, 1088)]

    # Partial adjacency: K and V are adjacent, K_scale sits in an independent contiguous bank.
    mixed = [
        (1000, 5000, 1024, 1024, 512),
        (1512, 5512, 1024, 1024, 512),
        (9000, 19000, 32, 32, 32),
    ]
    assert coalesce_adjacent_page_components(mixed) == [
        (1000, 5000, 1024, 1024, 1024),
        (9000, 19000, 32, 32, 32),
    ]

    # Gap on either peer prevents merging so out-of-band bytes are never overwritten.
    gapped = [
        (1000, 5000, 1088, 1088, 512),
        (1528, 5528, 1088, 1088, 512),
    ]
    assert coalesce_adjacent_page_components(gapped) == gapped

    # Different local vs. remote page strides still merge intra-page components when each peer's
    # own component strides match; mismatched strides across components on the same peer do not.
    differing_peer_strides = [
        (1000, 5000, 1088, 2048, 512),
        (1512, 5512, 1088, 2048, 512),
    ]
    assert coalesce_adjacent_page_components(differing_peer_strides) == [(1000, 5000, 1088, 2048, 1024)]
    mismatched_component_strides = [
        (1000, 5000, 1088, 2048, 512),
        (1512, 5512, 1088, 1088, 512),
    ]
    assert coalesce_adjacent_page_components(mismatched_component_strides) == mismatched_component_strides

    # Non-positive length or crossing page stride prevents merging.
    overflow = [
        (1000, 5000, 512, 512, 512),
        (1512, 5512, 512, 512, 512),
    ]
    assert coalesce_adjacent_page_components(overflow) == overflow
    zero_len = [(1000, 5000, 512, 512, 0), (1000, 5000, 512, 512, 512)]
    assert coalesce_adjacent_page_components(zero_len) == zero_len


@pytest.mark.parametrize("is_v035", [True, False])
def test_group_distinct_specs_handles_empty_local_pp_group_across_vllm_versions(
    monkeypatch: pytest.MonkeyPatch,
    is_v035: bool,
) -> None:
    monkeypatch.setattr(utils, "vllm_version_is", lambda version: is_v035 and version == "0.35.0")
    remote_spec = make_full_spec(block_size=16)
    local_spec = make_full_spec(block_size=32)
    if is_v035:
        local_groups = [
            SimpleNamespace(kv_cache_specs={}, distinct_specs=(remote_spec,)),
            SimpleNamespace(kv_cache_specs={"l1": local_spec}, distinct_specs=(local_spec,)),
        ]
        kv_cache_config = SimpleNamespace(kv_cache_groups=local_groups)
    else:
        local_groups = [
            SimpleNamespace(kv_cache_specs={}),
            SimpleNamespace(kv_cache_specs={"l1": local_spec}),
        ]
        global_groups = (
            SimpleNamespace(kv_cache_specs={"l0a": remote_spec, "l0b": remote_spec}),
            SimpleNamespace(kv_cache_specs={"l1": local_spec}),
        )
        kv_cache_config = SimpleNamespace(kv_cache_groups=local_groups, global_kv_cache_groups=global_groups)

    groups = get_global_kv_cache_groups(kv_cache_config)  # type: ignore[arg-type]
    assert [get_group_distinct_specs(group) for group in groups] == [(remote_spec,), (local_spec,)]
