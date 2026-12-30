# SPDX-License-Identifier: Apache-2.0
"""CPU-only DCP WRITE tests: real host buffers, mocked NPU fences."""

import ctypes
from dataclasses import replace
from unittest.mock import Mock

import msgspec
import pytest
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake import test_push_sending
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import make_attention_spec, make_group
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_push_sending import (
    drive,
    multi_cache_remote,
    remote_metadata,
    target_params,
)
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeConnectorMetadata

worker = test_push_sending.worker


def configure(worker, monkeypatch, dcp=2, tp=2, interleave=4, local_scale=1, remote_scale=1, pcp=1):
    spec = Mock(spec=push_worker.MLAAttentionSpec, dcp_sharded=True, sliding_window=None, is_circular=False)
    worker.kv_cache_specs = [spec]
    local = worker.transfer_metadata
    local.layer_block_sizes[:] = [4 * local_scale]
    local.block_size_scales[:] = [[local_scale]]
    local.block_shapes[:] = [[(1, 4, 1)]]
    local.block_lens[:] = [[4]]
    local.block_strides[:] = [[4]]
    remote = replace(remote_metadata(tp_size=tp, heads=1, pcp_size=pcp), dcp_size=dcp)
    pp = replace(remote.metadata_by_pp_rank[0], cp_kv_cache_interleave_size=interleave, layer_dcp_sizes=[dcp])
    remote.metadata_by_pp_rank[0] = pp
    pp.layer_block_sizes[:] = [4 * remote_scale]
    pp.block_size_scales[:] = [[remote_scale]]
    pp.block_shapes[:] = [[(1, 4, 1)]]
    pp.block_lens[:] = [[4]]
    pp.block_strides[:] = [[4]]
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda _: remote)
    return remote


def metadata(computed, end, prompt=29, prefix=0, remote_blocks=(10, 11, 12, 13), tp=2, pcp=1):
    target = target_params()
    target.update(
        remote_num_computed_tokens=prefix,
        remote_num_external_tokens=prompt - prefix,
        remote_block_ids=[list(remote_blocks)],
        remote_worker_addresses=[
            (0, pcp_rank, tp_rank, f"tcp://127.0.0.1:{9001 + pcp_rank * tp + tp_rank}")
            for pcp_rank in range(pcp)
            for tp_rank in range(tp)
        ],
    )
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", (list(range(1, 10)),), prompt, computed, end - computed, target)
    return meta


@pytest.mark.parametrize("dcp,tp", [(2, 2), (2, 4), (4, 4)])
@pytest.mark.parametrize("interleave,local_scale,remote_scale", [(4, 1, 1), (4, 2, 4), (8, 4, 2)])
@pytest.mark.parametrize("prefix", [0, 8])
@pytest.mark.parametrize("cache_kind", ["mla", "sharded_indexer", "replicated_indexer"])
def test_chunked_write_matches_token_oracle(
    worker, monkeypatch, dcp, tp, interleave, local_scale, remote_scale, prefix, cache_kind
):
    remote = configure(worker, monkeypatch, dcp, tp, interleave, local_scale, remote_scale)
    effective_dcp = dcp
    if cache_kind != "mla":
        worker.kv_cache_specs = [
            Mock(
                spec=AscendSFAIndexerCacheSpec,
                dcp_sharded=True,
                sliding_window=None,
                is_circular=False,
                sfa_dcp_replicated_indexer_size=1,
                indexer_cp_size=1,
            )
        ]
        if cache_kind == "replicated_indexer":
            remote.metadata_by_pp_rank[0].indexer_replication_sizes[:] = [dcp]
            remote.metadata_by_pp_rank[0].layer_dcp_sizes[:] = [1]
            effective_dcp = 1
    source = (ctypes.c_ubyte * 256)(*([255] * 256))
    targets = [(ctypes.c_ubyte * 256)(*([255] * 256)) for _ in range(tp)]
    for token in range(32):
        page, offset = divmod(token, 4 * local_scale)
        source[(page + 1) * 4 * local_scale + offset] = token + 1
    worker.transfer_metadata.kv_caches_base_addr[:] = [[ctypes.addressof(source)]]
    pp = remote.metadata_by_pp_rank[0]
    for rank, target in enumerate(targets):
        pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[rank].kv_caches_base_addr[:] = [[ctypes.addressof(target)]]
    copies = []

    def copy(session, src, dst, lengths):
        for source_addr, target_addr, size in zip(src, dst, lengths):
            copies.append((source_addr, target_addr, size))
            ctypes.memmove(target_addr, source_addr, size)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = copy
    previous = 0
    for end in [3, 9, 17, 29]:
        worker.start_load_kv(metadata(previous, end, prefix=prefix, tp=tp, remote_blocks=tuple(range(10, 18))))
        worker.save_kv_layer(worker.transfer_metadata.layer_names[0])
        worker.wait_for_save()
        test_push_sending.wait_for_completions(worker)
        ready = end // 4 * 4 if end < 29 else 32
        # Independent token-by-token oracle, including final block padding.
        for rank, target in enumerate(targets):
            expected = [255] * 256
            local_token = 0
            for token in range(32):
                if (token // interleave) % effective_dcp != rank % effective_dcp:
                    continue
                if prefix <= token < ready:
                    page, offset = divmod(local_token, 4 * remote_scale)
                    expected[(10 + page) * 4 * remote_scale + offset] = token + 1
                local_token += 1
            assert list(target) == expected
        if end < 29:
            worker._send_done.assert_not_called()
        previous = end
    # DONE workers record calls concurrently. Mock.call_count can lose increments.
    assert len(worker._send_done.call_args_list) == tp
    assert all(call.args[1] is None for call in worker._send_done.call_args_list)
    assert len(copies) == len(set(copies)), "A later chunk must not resend a completed block"


@pytest.mark.parametrize("pcp_size,pcp_rank", [(size, rank) for size in (4, 8) for rank in range(size)])
def test_kpool_push_writes_each_prefill_ranks_pooled_pages(worker, monkeypatch, pcp_size, pcp_rank):
    remote = configure(worker, monkeypatch, dcp=1, tp=1)
    worker.dcp_size = worker.pcp_size = pcp_size
    worker.dcp_rank = worker.pcp_rank = pcp_rank
    worker.kv_cache_specs = [
        Mock(
            spec=AscendIndexerKPoolSpec,
            dcp_sharded=True,
            sliding_window=None,
            is_circular=False,
        )
    ]
    pp = remote.metadata_by_pp_rank[0]
    for layout in (worker.transfer_metadata, pp):
        layout.indexer_replication_sizes[:] = [1]
        layout.block_shapes[:] = [[(1, 2, 1)]]
        layout.block_lens[:] = [[2]]
        layout.block_strides[:] = [[2]]
    source = (ctypes.c_ubyte * 32)(*range(32))
    target = (ctypes.c_ubyte * 32)()
    source_base, target_base = ctypes.addressof(source), ctypes.addressof(target)
    worker.transfer_metadata.kv_caches_base_addr[:] = [[source_base]]
    remote_pcp = pp.metadata_by_pcp_rank[0]
    remote_pcp.metadata_by_tp_rank[0].kv_caches_base_addr[:] = [[target_base]]

    def copy(session, src, dst, lengths):
        for source_addr, target_addr, length in zip(src, dst, lengths, strict=True):
            assert source_base <= source_addr < source_addr + length <= source_base + len(source)
            assert target_base <= target_addr < target_addr + length <= target_base + len(target)
            ctypes.memmove(target_addr, source_addr, length)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = copy
    worker.start_load_kv(metadata(0, 29, prompt=29, remote_blocks=tuple(range(1, 9)), tp=1))
    worker.save_kv_layer(worker.transfer_metadata.layer_names[0])
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    expected = [0] * len(target)
    for local_block, global_block in enumerate(range(pcp_rank, 8, pcp_size), start=1):
        offset = 2 * (global_block + 1)
        expected[offset : offset + 2] = source[2 * local_block : 2 * local_block + 2]
    assert list(target) == expected
    assert worker._send_done.call_count == 1
    assert worker._send_done.call_args.args[1] is None


def test_kpool_push_rejects_replicated_peer(worker, monkeypatch):
    remote = configure(worker, monkeypatch)
    worker.kv_cache_specs = [Mock(spec=AscendIndexerKPoolSpec, dcp_sharded=True, is_circular=False)]
    remote.metadata_by_pp_rank[0].indexer_replication_sizes[:] = [2]
    with pytest.raises(ValueError, match="same GLM KPool cache layout"):
        worker._get_layer_dcp_sizes("model.layers.0.attn", remote, (0, 0, 0))


def test_empty_final_stripe_completes_without_write(worker, monkeypatch):
    configure(worker, monkeypatch, dcp=4, tp=4)
    worker.start_load_kv(metadata(0, 3, prompt=3, tp=4))
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_count == 1
    assert len(worker._send_done.call_args_list) == 4
    assert all(call.args[1] is None for call in worker._send_done.call_args_list)


@pytest.mark.parametrize("p_tp,d_tp,dcp", [(4, 2, 2), (2, 4, 2), (4, 4, 4)])
def test_one_producer_replica_per_destination(worker, monkeypatch, p_tp, d_tp, dcp):
    remote = configure(worker, monkeypatch, dcp=dcp, tp=d_tp)
    worker.tp_size = p_tp
    for d_rank in range(d_tp):
        owners = []
        for p_rank in range(p_tp):
            worker.tp_rank = p_rank
            # This fixture switches between otherwise distinct producer workers.
            worker._transfer_partition_cache.clear()
            if worker._get_transfer_partitions(remote, (0, 0, d_rank)).get("model.layers.0.attn") is not None:
                owners.append(p_rank)
        assert owners == [d_rank % p_tp]


@pytest.mark.parametrize("interleave", [0, 2, 6, 8])
def test_invalid_interleave_fails_request(worker, monkeypatch, interleave):
    configure(worker, monkeypatch, interleave=interleave)
    worker.start_load_kv(metadata(0, 8, prompt=8))
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    worker.engine.batch_transfer_sync_write.assert_not_called()
    assert len(worker._send_done.call_args_list) == 2
    assert all("interleave" in call.args[1] for call in worker._send_done.call_args_list)


def test_short_destination_table_fails_without_writing(worker, monkeypatch):
    configure(worker, monkeypatch)
    worker.start_load_kv(metadata(0, 29, remote_blocks=()))
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    worker.engine.batch_transfer_sync_write.assert_not_called()
    assert all("block tables" in call.args[1] for call in worker._send_done.call_args_list)


@pytest.mark.parametrize("p_tp,d_tp", [(3, 2), (2, 3)])
def test_mamba_dcp_rejects_noninteger_tp_ratio_before_write(worker, monkeypatch, p_tp, d_tp):
    remote = configure(worker, monkeypatch, dcp=d_tp, tp=d_tp)
    remote.metadata_by_pp_rank[0].dcp_sharded[:] = [False]
    worker.tp_size = worker.dcp_size = p_tp
    worker.kv_cache_specs = [Mock(spec=push_worker.MambaSpec, dcp_sharded=False, tp_replicated=False)]
    worker.start_load_kv(metadata(0, 8, prompt=8, tp=d_tp))
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    worker.engine.batch_transfer_sync_write.assert_not_called()
    assert len(worker._send_done.call_args_list) == d_tp
    assert all("integer ratio" in call.args[1] for call in worker._send_done.call_args_list)


@pytest.mark.parametrize("kind", ["swa", "circular", "replicated_indexer", "sharded_indexer"])
def test_effective_dcp_depends_on_cache_layout(worker, monkeypatch, kind):
    remote = configure(worker, monkeypatch)
    spec_type = {
        "swa": push_worker.SlidingWindowMLASpec,
        "circular": push_worker.MLAAttentionSpec,
        "replicated_indexer": AscendSFAIndexerCacheSpec,
        "sharded_indexer": AscendSFAIndexerCacheSpec,
    }[kind]
    worker.kv_cache_specs = [
        Mock(
            spec=spec_type,
            dcp_sharded=kind != "swa",
            sfa_dcp_replicated_indexer_size=1,
            indexer_cp_size=1,
        )
    ]
    if kind == "circular":
        worker.dcp_size = 2
        worker.kv_cache_config.kv_cache_groups[0] = make_group(
            replace(make_attention_spec(4), dcp_sharded=True), CircularBufferManager.config()
        )
    remote.metadata_by_pp_rank[0].dcp_sharded[:] = [kind != "swa"]
    remote.metadata_by_pp_rank[0].indexer_replication_sizes[:] = [2 if kind == "replicated_indexer" else 1]
    remote.metadata_by_pp_rank[0].layer_dcp_sizes[:] = [2 if kind == "sharded_indexer" else 1]
    assert worker._get_layer_dcp_sizes("model.layers.0.attn", remote, (0, 0, 0)) == (
        1,
        2 if kind == "sharded_indexer" else 1,
    )


@pytest.mark.parametrize("p_sharded,d_sharded", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("p_dcp,d_dcp", [(1, 4), (2, 4), (4, 2)])
def test_dcp_sharding_flags_are_independent(worker, monkeypatch, p_sharded, d_sharded, p_dcp, d_dcp):
    remote = configure(worker, monkeypatch, dcp=d_dcp, tp=4)
    worker.dcp_size = p_dcp
    worker.kv_cache_specs[0].dcp_sharded = p_sharded
    remote.metadata_by_pp_rank[0].dcp_sharded[:] = [d_sharded]
    remote.metadata_by_pp_rank[0].layer_dcp_sizes[:] = [d_dcp if d_sharded else 1]
    assert worker._get_layer_dcp_sizes("model.layers.0.attn", remote, (0, 0, 0)) == (
        p_dcp if p_sharded else 1,
        d_dcp if d_sharded else 1,
    )


@pytest.mark.parametrize("worker", ["dspark"], indirect=True)
def test_dcp_flags_follow_layer_names_across_peers(worker):
    worker.dcp_size = 2
    sharded, _, unsharded = worker.transfer_metadata.layer_names
    worker.kv_cache_specs = [
        Mock(spec=push_worker.MLAAttentionSpec, dcp_sharded=flag, is_circular=False) for flag in (True, False)
    ]
    worker.layer_name_to_spec_index[unsharded] = 1
    remote = replace(multi_cache_remote(worker), dcp_size=4)
    pp = remote.metadata_by_pp_rank[0]
    indices = pp.layer_name_to_index
    assert indices[sharded] == 0
    assert pp.layer_name_to_index is indices
    # Remote layer order and layout need not match the local spec order.
    remote.metadata_by_pp_rank[0] = replace(
        pp,
        layer_names=[unsharded, pp.layer_names[1], sharded],
        dcp_sharded=[True, True, False],
        layer_dcp_sizes=[4, 4, 1],
    )
    assert worker._get_layer_dcp_sizes(sharded, remote, (0, 0, 0)) == (2, 1)
    assert worker._get_layer_dcp_sizes(unsharded, remote, (0, 0, 0)) == (1, 4)
    assert remote.metadata_by_pp_rank[0].layer_name_to_index[sharded] == 2
    assert pp.layer_name_to_index is indices


@pytest.mark.parametrize("p_sharded,d_sharded", [(False, False), (False, True), (True, False), (True, True)])
def test_full_attention_with_tp_axis_dcp_requires_unsharded_layout(worker, monkeypatch, p_sharded, d_sharded):
    # PCP is 1 on both peers, so any DCP sharding here spans TP ranks.
    remote = configure(worker, monkeypatch, dcp=4, tp=4, pcp=1)
    worker.tp_size = 4
    worker.dcp_size = 2
    worker.kv_cache_specs = [Mock(spec=AttentionSpec, dcp_sharded=p_sharded)]
    pp = remote.metadata_by_pp_rank[0]
    pp.dcp_sharded[:] = [d_sharded]
    pp.layer_dcp_sizes[:] = [4 if d_sharded else 1]
    worker.transfer_metadata.block_shapes[:] = [[(2, 4, 1)]]
    pp.block_shapes[:] = [[(2, 4, 1)]]
    if p_sharded or d_sharded:
        with pytest.raises(ValueError, match="DCP to span exactly the PCP axis"):
            worker._get_transfer_partitions(remote, (0, 0, 0))
    else:
        for p_rank in range(4):
            worker.tp_rank = p_rank
            worker._transfer_partition_cache.clear()
            for d_rank in range(4):
                assert worker._get_transfer_partitions(remote, (0, 0, d_rank)).get("model.layers.0.attn") == (
                    (0, 0, 2) if p_rank == d_rank else None
                )


def test_dcp_keeps_layer_event_snapshot(worker, monkeypatch):
    configure(worker, monkeypatch)
    worker.start_load_kv(metadata(0, 4, prompt=8))
    state = worker._reqs_send_state["d-request"]
    state.destinations[(0, 0, 0)].metadata_future.result(timeout=3)
    # Capture submission without launching a WRITE until the event is checked.
    monkeypatch.setattr(worker, "_process_sending_requests", Mock())
    worker.save_kv_layer("model.layers.0.attn")
    destination = state.destinations[(0, 0, 0)]
    request, event = worker._build_layer_transfer_request("d-request", state, destination, "model.layers.0.attn")
    state.metadata = replace(state.metadata, num_computed_tokens=4, num_scheduled_tokens=4)
    worker.save_kv_layer("model.layers.0.attn")
    assert event is not state.available_layers["model.layers.0.attn"][1]
    assert request.end_token == 4
    assert request.local_block_ids == (1,)
    event.synchronize()


@pytest.mark.parametrize("worker", ["dspark"], indirect=True)
@pytest.mark.parametrize("p_dcp", [1, 2, 4])
def test_dcp_draft_waits_for_its_own_hook(worker, monkeypatch, p_dcp):
    worker.dcp_size = worker.tp_size = p_dcp
    worker.kv_cache_specs = [
        Mock(spec=push_worker.MLAAttentionSpec, dcp_sharded=True, sliding_window=None, is_circular=False)
    ]
    remote = replace(multi_cache_remote(worker), dcp_size=2, tp_size=2)
    pp = remote.metadata_by_pp_rank[0]
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[1] = replace(pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0])
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda _: remote)
    meta = metadata(0, 8, prompt=8)
    meta.push_send_requests["p-request"] = replace(
        meta.push_send_requests["p-request"], local_block_ids=((1, 2), (3, 4)), remote_block_ids=((10, 11), (12, 13))
    )
    worker.start_load_kv(meta)
    attention, indexer, draft = worker.transfer_metadata.layer_names
    state = worker._reqs_send_state["d-request"]
    worker.save_kv_layer(attention)
    drive(worker, lambda: all(len(dest.sent_tokens) == 2 for dest in state.destinations.values()))
    assert draft not in state.available_layers
    worker._send_done.assert_not_called()
    worker.save_kv_layer(draft)
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    assert len(worker._send_done.call_args_list) == 2
    assert all(call.args[1] is None for call in worker._send_done.call_args_list)


@pytest.mark.parametrize(
    "dcp,tp,pcp",
    [
        (1, 1, 1),
        (2, 4, 1),
        (4, 4, 1),
        (1, 4, 2),
        (2, 4, 2),
        (8, 4, 2),
    ],
)
@pytest.mark.parametrize("p_dcp,p_tp,p_pcp", [(1, 1, 1), (2, 2, 1), (1, 4, 2), (2, 4, 2), (8, 4, 2)])
def test_metadata_handshake_accepts_pcp_dcp(worker, monkeypatch, dcp, tp, pcp, p_dcp, p_tp, p_pcp):
    remote = replace(remote_metadata(tp_size=tp, pcp_size=pcp), dcp_size=dcp)
    worker.pcp_size = p_pcp
    worker.dcp_size, worker.tp_size = p_dcp, p_tp
    monkeypatch.setattr(push_worker, "make_zmq_socket", Mock(return_value=Mock()))
    monkeypatch.setattr(push_worker, "ensure_zmq_send", Mock())
    monkeypatch.setattr(push_worker, "ensure_zmq_recv", Mock(return_value=msgspec.msgpack.encode(remote)))
    params = dict(scheduler_address="tcp://127.0.0.1:9000", consumer_engine_id="d")
    assert push_worker.MooncakePushConnectorWorker._get_remote_metadata(worker, params) == remote
