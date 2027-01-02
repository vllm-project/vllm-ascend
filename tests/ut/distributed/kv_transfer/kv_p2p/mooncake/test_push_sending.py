# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""P control, chunk planning and WRITE boundaries without an NPU."""

import ctypes
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from zmq.constants import SocketOption, SocketType
from zmq.sugar.context import Context

from tests.ut.kvpp_utils import indexer_name, layer_name, make_cache_config, make_kvpp_config, make_kvpp_specs
from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePCPTransferMetadata,
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.models.deepseek_v4 import cache_reuse

from .helpers import make_attention_spec, make_group, make_mamba_spec


class Event:
    def __init__(self):
        self.recorded = False

    def record(self):
        self.recorded = True

    def synchronize(self):
        assert self.recorded


def descriptor(layer_name="model.layers.0.attn"):
    return MooncakeTransferMetadata(
        engine_id="p",
        te_rpc_port=1,
        block_size=4,
        cp_kv_cache_interleave_size=4,
        num_blocks=100,
        layer_names=[layer_name],
        layer_dcp_sizes=[1],
        layer_block_sizes=[4],
        group_indices=[0],
        kv_caches_base_addr=[[1000]],
        block_strides=[[32]],
        block_lens=[[32]],
        block_shapes=[[(2, 4, 2)]],
        block_size_scales=[[1]],
        indexer_replication_sizes=[0],
        dcp_sharded=[True],
    )


def remote_metadata(pcp_size=1, tp_size=1, heads=2, *, layer_name="model.layers.0.attn"):
    return MooncakeTransferMetadataGroups(
        engine_id="d",
        scheduler_host="127.0.0.1",
        scheduler_port=9000,
        pp_size=1,
        pcp_size=pcp_size,
        dcp_size=1,
        tp_size=tp_size,
        use_kv_pp=False,
        metadata_by_pp_rank={
            0: MooncakePPTransferMetadata(
                block_size=4,
                cp_kv_cache_interleave_size=4,
                num_blocks=100,
                layer_names=[layer_name],
                layer_dcp_sizes=[1],
                layer_block_sizes=[4],
                group_indices=[0],
                block_strides=[[heads * 16]],
                block_lens=[[heads * 16]],
                block_shapes=[[(heads, 4, 2)]],
                block_size_scales=[[1]],
                indexer_replication_sizes=[0],
                dcp_sharded=[True],
                metadata_by_pcp_rank={
                    pcp: MooncakePCPTransferMetadata(
                        {tp: MooncakeTPTransferMetadata(2, [0], [[10000]], "127.0.0.1", 9001) for tp in range(tp_size)}
                    )
                    for pcp in range(pcp_size)
                },
            )
        },
    )


def target_params(message=None):
    message = message or destination_message()
    host, port = message["scheduler_address"].removeprefix("tcp://").rsplit(":", 1)
    return dict(
        remote_request_id=message["request_id"],
        remote_engine_id="d",
        remote_host=host,
        remote_port=int(port),
        remote_block_ids=message["block_ids"],
        remote_num_computed_tokens=message["num_computed_tokens"],
        remote_num_external_tokens=message["num_external_tokens"],
        remote_worker_addresses=[[*message["consumer_rank"], message["completion_address"]]],
    )


def source_meta(computed=0, scheduled=4, prompt=8, target=None):
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2],), prompt, computed, scheduled, target_params(target))
    return meta


def destination_message(rank=(0, 0, 0)):
    return dict(
        request_id="d-request",
        producer_engine_id="p",
        producer_rank=[0, 0, 0],
        consumer_engine_id="d",
        consumer_rank=list(rank),
        scheduler_address="tcp://127.0.0.1:9000",
        completion_address="tcp://127.0.0.1:9001",
        block_ids=[[10, 11]],
        num_computed_tokens=0,
        num_external_tokens=8,
    )


def drive(worker, predicate):
    """Advance WRITE work without finalizing the step or sending DONE."""
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        worker._process_sending_requests()
        worker.get_transfer_results()
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail("Push worker did not make progress")


def wait_for_writes(worker):
    while worker._pending_sends:
        _, pending = wait([future for _, future in worker._pending_sends], timeout=3)
        assert not pending
        # The next step collects completed WRITEs and submits any deferred tail.
        worker.wait_for_save()


def wait_for_completions(worker):
    wait_for_writes(worker)
    for state in worker._reqs_send_state.values():
        for destination in state.destinations.values():
            if destination.completion is not None:
                destination.completion.result(timeout=3)


@pytest.fixture
def worker(monkeypatch, request):
    spec = Mock(spec=AttentionSpec, dcp_sharded=True)
    config = SimpleNamespace(
        speculative_config=None,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="test")),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )

    def initialize(self, *args):
        self.engine_id = "p"
        self.vllm_config = config
        self.pp_rank = self.pcp_rank = self.tp_rank = self.dcp_rank = 0
        self.pp_size = self.pcp_size = self.tp_size = self.dcp_size = 1
        self.side_channel_host = "127.0.0.1"
        self.handshake_port = 0
        self.kv_transfer_config = SimpleNamespace(
            is_kv_producer=True, get_from_extra_config=lambda name, default: default
        )
        self.vllm_config.kv_transfer_config = self.kv_transfer_config
        self.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
        self.kvpp_layer_owners = {}
        layout = getattr(request, "param", None)
        self.transfer_metadata = (
            descriptor("model.layers.0.self_attn.swa_cache") if layout == "swa_only" else descriptor()
        )
        if layout is not None and layout != "swa_only":
            names = ["model.layers.0.attn", "model.layers.0.indexer", "model.layers.1.attn"]
            if layout == "longcat":
                config.model_config.hf_text_config.model_type = "longcat_flash"
                names = ["model.layers.0.attn.0", "model.layers.0.attn.0.indexer", "model.layers.0.attn.1"]
            elif layout == "three_layers":
                names = [f"model.layers.{i}.attn" for i in range(3)]
            elif layout in ("mtp", "eagle3", "dspark"):
                names[-1] = f"{layout}.layer.0.self_attn"
            self.transfer_metadata = replace(
                self.transfer_metadata,
                layer_names=names,
                layer_dcp_sizes=[1] * len(names),
                layer_block_sizes=[4, 4, 4],
                group_indices=[0, 1, 0],
                kv_caches_base_addr=[[1000], [2000], [3000]],
                block_strides=[[32], [32], [32]],
                block_lens=[[32], [32], [32]],
                block_shapes=[[(2, 4, 2)]] * 3,
                block_size_scales=[[1], [1], [1]],
                indexer_replication_sizes=[0, 0, 0],
                dcp_sharded=[True] * 3,
            )
        self.kv_cache_specs = [spec]
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                make_group(make_attention_spec(4)) for _ in range(max(self.transfer_metadata.group_indices) + 1)
            ]
        )
        self.layer_name_to_spec_index = {name: 0 for name in self.transfer_metadata.layer_names}
        self.engine = SimpleNamespace(batch_transfer_sync_write=Mock(return_value=0))

    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", initialize)
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "register_kv_caches", lambda *args: None)
    monkeypatch.setattr(
        push_worker,
        "torch",
        SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0, set_device=lambda device: None, Event=Event)),
    )
    obj = push_worker.MooncakePushConnectorWorker(
        SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1)), "p", None
    )
    obj.register_kv_caches({})
    if getattr(request, "param", None) == "swa_only":
        monkeypatch.setattr(
            obj, "_get_remote_metadata", lambda _: remote_metadata(layer_name=obj.transfer_metadata.layer_names[0])
        )
    else:
        monkeypatch.setattr(obj, "_get_remote_metadata", lambda _: remote_metadata())
    monkeypatch.setattr(obj, "_send_done", Mock(return_value=True))
    # Keep per-request outcome assertions in the planning tests. The real-socket
    # test below exercises the actual batch wire format and one-event publication.
    monkeypatch.setattr(
        obj,
        "_send_done_batch",
        Mock(side_effect=lambda completions: all(obj._send_done(*item) for item in completions)),
    )
    yield obj
    obj.shutdown()
    assert obj._sender_executor is None
    assert obj._zmq_context is None


@pytest.mark.parametrize("dcp", [1, 2])
def test_proxy_destinations_and_two_chunks(worker, monkeypatch, dcp):
    worker.dcp_size = worker.tp_size = dcp
    worker.kv_cache_specs[0].dcp_sharded = False
    worker.transfer_metadata.dcp_sharded[:] = [False]
    remote = replace(remote_metadata(tp_size=dcp), dcp_size=dcp)
    remote.metadata_by_pp_rank[0].dcp_sharded[:] = [False]
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda _: remote)

    def chunk(computed=0):
        meta = source_meta(computed, 4)
        meta.push_send_requests["p-request"] = replace(
            meta.push_send_requests["p-request"],
            remote_worker_addresses=tuple((0, 0, rank, f"tcp://127.0.0.1:{9001 + rank}") for rank in range(dcp)),
        )
        return meta

    worker.start_load_kv(chunk())
    # Deferred finalization may collect results before all cache hooks run.
    # Polling must not publish unfinished caches or reset this step's state.
    assert not worker.get_transfer_results().finished_sending
    assert not worker._reqs_send_state["d-request"].available_layers
    assert worker._prefilling_request_ids == ("d-request",)
    worker.save_kv_layer("model.layers.0.attn")
    worker.wait_for_save()
    wait_for_completions(worker)
    drive(worker, lambda: worker.engine.batch_transfer_sync_write.call_count == 1)
    worker.wait_for_save()
    wait_for_completions(worker)
    # This P rank can finish D workers whose TP head slices it does not own.
    assert worker._send_done.call_count == dcp - 1
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1032], [10320], [32])
    worker.start_load_kv(chunk(4))
    worker.save_kv_layer("model.layers.0.attn")
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_count == 2
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1064], [10352], [32])
    # Sending DONE does not retire a request until scheduler reports its end.
    assert not worker.get_transfer_results().finished_sending
    terminal = MooncakeConnectorMetadata()
    terminal.requests_to_send = {"p-request": time.monotonic()}
    worker.start_load_kv(terminal)
    results = worker.get_transfer_results()
    assert results.finished_sending == {"p-request"}


@pytest.mark.parametrize("worker", ["swa_only"], indirect=True)
@pytest.mark.parametrize("shared", [False, True], ids=["resident", "rotating"])
def test_save_uses_registered_cache_name_only_for_rotating_layers(worker, monkeypatch, shared):
    owner = worker.transfer_metadata.layer_names[0]
    layer_name = "model.layers.0.self_attn.attn"
    layout = SimpleNamespace(reused_cache_names={owner if shared else "model.layers.1.self_attn.swa_cache"})
    monkeypatch.setattr(cache_reuse, "is_v1_kv_transfer_group", lambda: True)
    monkeypatch.setattr(cache_reuse, "get_kv_transfer_group", SimpleNamespace)
    monkeypatch.setattr(cache_reuse, "get_layerwise_reuse_layout", lambda _: layout)
    if shared:
        worker._shared_layer_indices[owner] = 0
    worker.start_load_kv(source_meta())

    save_layer_name = cache_reuse.get_swa_save_layer_name(layer_name, owner)
    assert save_layer_name == (owner if shared else layer_name)
    worker.save_kv_layer(save_layer_name)
    if shared:
        worker.wait_for_layer_reuse(0)
        worker.engine.batch_transfer_sync_write.assert_called_once()
        ((batch, _),) = worker._pending_sends
        assert batch.layer_name == owner and batch.requests[0].end_token == 4
    else:
        worker.engine.batch_transfer_sync_write.assert_not_called()
    worker.wait_for_save()
    wait_for_writes(worker)
    worker.engine.batch_transfer_sync_write.assert_called_once()
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1032], [10320], [32])


def test_shared_layer_hook_does_not_schedule_a_transfer(worker, monkeypatch):
    worker.vllm_config.compilation_config.static_forward_context["model.layers.4.attn"] = SimpleNamespace(
        kv_sharing_target_layer_name="model.layers.0.attn"
    )
    worker.start_load_kv(source_meta())
    record_event = Mock()
    monkeypatch.setattr(push_worker.torch.npu, "Event", record_event)

    worker.save_kv_layer("model.layers.4.attn")

    assert not worker._reqs_send_state["d-request"].available_layers
    record_event.assert_not_called()
    worker.engine.batch_transfer_sync_write.assert_not_called()


def test_partial_block_waits_for_later_chunk(worker):
    worker.start_load_kv(source_meta(0, 3))
    worker.wait_for_save()
    drive(worker, lambda: worker._reqs_send_state["d-request"].destinations[(0, 0, 0)].required_layers is not None)
    assert not worker.engine.batch_transfer_sync_write.called
    worker.start_load_kv(source_meta(3, 5))
    worker.wait_for_save()
    wait_for_completions(worker)


@pytest.mark.parametrize("trimmed", [False, True])
def test_swa_is_final_chunk_only_and_pcp_replicated(worker, trimmed):
    spec = make_attention_spec(4)
    worker.kv_cache_specs = [spec]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(spec, SlidingWindowManager.config(sliding_window=4))
    worker.pcp_size = 2
    assert worker._compute_transfer_partition("model.layers.0.attn", remote_metadata(), (0, 0, 0)) == (0, 0, 2)
    worker.pcp_rank = 1
    assert worker._compute_transfer_partition("model.layers.0.attn", remote_metadata(), (0, 0, 0)) is None
    worker.pcp_rank = 0
    first = source_meta()
    final = source_meta(4, 4)
    if trimmed:
        for meta in (first, final):
            meta.push_send_requests["p-request"] = replace(
                meta.push_send_requests["p-request"],
                local_block_ids=((2,),),
                remote_block_ids=((11,),),
            )
    worker.start_load_kv(first)
    worker.wait_for_save()
    drive(worker, lambda: worker._reqs_send_state["d-request"].destinations[(0, 0, 0)].required_layers is not None)
    assert not worker.engine.batch_transfer_sync_write.called
    worker.start_load_kv(final)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1064], [10352], [32])


@pytest.mark.parametrize(
    "p_tp,p_pcp,p_dcp,d_dcp", [(1, 2, 1, 1), (1, 2, 2, 1), (2, 2, 2, 1), (1, 4, 4, 1), (1, 2, 2, 4), (1, 2, 1, 2)]
)
def test_gqa_push_covers_each_destination_head_and_block_once(worker, p_tp, p_pcp, p_dcp, d_dcp):
    # Two global KV heads, one per Decode TP rank. Give each Prefill shard
    # a distinct block table so a wrong source stripe cannot pass by count.
    layer = "model.layers.0.attn"
    worker.tp_size, worker.pcp_size, worker.dcp_size = p_tp, p_pcp, p_dcp
    worker.kv_cache_specs[0].dcp_sharded = p_dcp > 1
    worker.transfer_metadata.block_shapes[0][0] = (2 // p_tp, 4, 2)
    remote = replace(remote_metadata(pcp_size=d_dcp, tp_size=2, heads=1), dcp_size=d_dcp)
    remote.metadata_by_pp_rank[0].layer_dcp_sizes[0] = d_dcp
    remote_blocks = tuple(range(11, 11 + 8 // d_dcp))
    for head in range(2):
        for d_rank in range(d_dcp):
            rank = (0, d_rank, head)
            params = dict(destination_message(rank), block_ids=(remote_blocks,), num_external_tokens=32)
            meta = source_meta(scheduled=32, prompt=32, target=params).push_send_requests["p-request"]
            writes: list[tuple[int, int]] = []
            for tp in range(p_tp):
                worker.tp_rank = tp
                for pcp in range(p_pcp):
                    worker.pcp_rank, worker.dcp_rank = pcp, pcp % p_dcp
                    part = worker._compute_transfer_partition(layer, remote, rank)
                    if part is None:
                        continue
                    assert part == (head % (2 // p_tp), 0, 1)
                    assert tp == head // (2 // p_tp)
                    blocks = tuple(range(1 + pcp, 9, p_dcp))
                    state = push_worker.SendReqInfo("p-request", metadata=replace(meta, local_block_ids=(blocks,)))
                    state.available_layers[layer] = (32, Event())
                    dest = push_worker.RemoteReqInfo(params, metadata_future=None)
                    req, _ = worker._build_layer_transfer_request("d-request", state, dest, layer, remote)
                    writes.extend(zip(req.local_block_ids.tolist(), req.remote_block_ids.tolist(), strict=True))
            assert sorted(writes) == [(i + 1, 11 + i // d_dcp) for i in range(d_rank, 8, d_dcp)]


@pytest.mark.parametrize("p_dcp,d_dcp", [(2, 1), (1, 2)])
def test_push_rejects_sharded_sliding_window_on_either_peer(worker, p_dcp, d_dcp):
    worker.pcp_size = 2
    worker.dcp_size = p_dcp
    spec = replace(make_attention_spec(4), dcp_sharded=p_dcp > 1)
    worker.kv_cache_specs = [spec]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(spec, SlidingWindowManager.config(sliding_window=4))
    remote = replace(remote_metadata(pcp_size=d_dcp, tp_size=2, heads=1), dcp_size=d_dcp)
    remote.metadata_by_pp_rank[0].layer_dcp_sizes[0] = d_dcp

    with pytest.raises(ValueError, match="sliding-window"):
        worker._compute_transfer_partition("model.layers.0.attn", remote, (0, 0, 0))


@pytest.mark.parametrize("prefix", [0, 4])
def test_gqa_push_replicated_heads_build_each_destination_block_once(worker, prefix):
    # P TP ranks (0, 1) and (2, 3) each replicate one KV head. Within each
    # TP rank, the two PCP ranks own alternating four-token blocks.
    layer = "model.layers.0.attn"
    worker.tp_size = 4
    worker.pcp_size = worker.dcp_size = 2
    worker.kv_cache_specs[0].dcp_sharded = True
    worker.transfer_metadata.block_shapes[0][0] = (1, 4, 2)
    remote = remote_metadata(tp_size=2, heads=1)
    meta = source_meta(prompt=32).push_send_requests["p-request"]

    for head in range(2):
        rank = (0, 0, head)
        writes: list[tuple[int, int]] = []
        for tp in range(4):
            worker.tp_rank = tp
            for pcp in range(2):
                worker.pcp_rank = worker.dcp_rank = pcp
                part = worker._compute_transfer_partition(layer, remote, rank)
                if part is None:
                    continue
                assert tp // 2 == head
                assert part == (0, 0, 1)
                blocks = tuple(range(1 + pcp, 9, 2))
                state = push_worker.SendReqInfo("p-request", metadata=replace(meta, local_block_ids=(blocks,)))
                dest = push_worker.RemoteReqInfo(
                    dict(
                        block_ids=(tuple(range(11, 19)),),
                        consumer_rank=rank,
                        num_computed_tokens=prefix,
                        num_external_tokens=32 - prefix,
                    ),
                    metadata_future=None,
                )
                # The first chunk ends inside a block. Defer that block to the final chunk.
                for end in (15, 32):
                    state.available_layers[layer] = (end, Event())
                    req, _ = worker._build_layer_transfer_request("d-request", state, dest, layer, remote)
                    assert req.end_token == (12 if end == 15 else 32)
                    writes.extend(zip(req.local_block_ids.tolist(), req.remote_block_ids.tolist(), strict=True))
                    dest.sent_tokens[layer] = req.end_token
        assert sorted(writes) == [(i + 1, i + 11) for i in range(prefix // 4, 8)]


@pytest.mark.parametrize("p_dcp,d_dcp", [(4, 1), (1, 4)])
def test_gqa_push_rejects_dcp_spanning_tp(worker, p_dcp, d_dcp):
    worker.pcp_size = worker.tp_size = 2
    worker.dcp_size = p_dcp
    worker.kv_cache_specs[0].dcp_sharded = True
    remote = replace(remote_metadata(pcp_size=2, tp_size=2), dcp_size=d_dcp)
    remote.metadata_by_pp_rank[0].layer_dcp_sizes[0] = d_dcp
    with pytest.raises(ValueError, match="PCP axis"):
        worker._compute_transfer_partition("model.layers.0.attn", remote, (0, 0, 0))


def test_gqa_push_rejects_misaligned_pcp_and_dcp_ranks(worker):
    worker.pcp_size = worker.dcp_size = 2
    worker.pcp_rank = 1
    worker.dcp_rank = 0
    worker.kv_cache_specs[0].dcp_sharded = True
    with pytest.raises(ValueError, match="rank order"):
        worker._compute_transfer_partition("model.layers.0.attn", remote_metadata(), (0, 0, 0))


def test_tp_head_slices_and_replicas(worker, monkeypatch):
    compute = Mock(wraps=worker._compute_transfer_partition)
    monkeypatch.setattr(worker, "_compute_transfer_partition", compute)
    remote = remote_metadata(tp_size=2, heads=1)
    for _ in range(2):
        assert worker._get_transfer_partitions(remote, (0, 0, 1)).get("model.layers.0.attn") == (1, 0, 1)
    assert compute.call_count == 1
    assert worker._get_transfer_partitions(remote, (0, 0, 0))["model.layers.0.attn"] == (0, 0, 1)
    assert compute.call_count == 2
    worker.tp_size = 4
    worker.transfer_metadata.block_shapes[0][0] = (1, 4, 2)
    worker.tp_rank = 2
    remote = remote_metadata(tp_size=2, heads=1)
    for _ in range(2):
        assert worker._get_transfer_partitions(remote, (0, 0, 1)).get("model.layers.0.attn") is None
    assert compute.call_count == 3
    worker.tp_rank = 3
    assert worker._get_transfer_partitions(remote_metadata(tp_size=2, heads=1), (0, 0, 1))["model.layers.0.attn"] == (
        0,
        0,
        1,
    )
    assert compute.call_count == 4


def test_engine_caches_retain_more_than_128_decode_replicas(worker):
    assert worker._remote_metadata.maxsize == worker._transfer_partition_cache.maxsize == 16000
    template = remote_metadata()
    remotes = [replace(template, engine_id=f"decode_dp{rank}") for rank in range(1024)]
    first = worker._get_transfer_partitions(remotes[0], (0, 0, 0))
    for remote in remotes:
        future: Future[MooncakeTransferMetadataGroups] = Future()
        future.set_result(remote)
        worker._remote_metadata[remote.engine_id, "tcp://peer"] = future
        worker._get_transfer_partitions(remote, (0, 0, 0))
    assert worker._remote_metadata[remotes[0].engine_id, "tcp://peer"].result() is remotes[0]
    assert worker._get_transfer_partitions(remotes[0], (0, 0, 0)) is first


def test_partition_lru_evicts_whole_engines_and_replaces_snapshots(worker):
    worker._transfer_partition_cache = push_worker.LRUCache(maxsize=2)
    first = remote_metadata(tp_size=2, heads=1)
    second = replace(first, engine_id="second")
    third = replace(first, engine_id="third")
    rank0, rank1 = (0, 0, 0), (0, 0, 1)
    get = worker._get_transfer_partitions
    old_rank0 = get(first, rank0)
    old_rank1 = get(first, rank1)
    cold_rank0 = get(second, rank0)
    cold_rank1 = get(second, rank1)
    assert get(first, rank0) is old_rank0
    get(third, rank0)
    assert get(first, rank1) is old_rank1
    assert get(second, rank0) is not cold_rank0
    assert get(second, rank1) is not cold_rank1

    refreshed = remote_metadata()
    assert get(refreshed, rank0)["model.layers.0.attn"] == (0, 0, 2)
    assert old_rank0["model.layers.0.attn"] == (0, 0, 1)
    assert old_rank1["model.layers.0.attn"] == (1, 0, 1)


def test_mamba_flattens_pcp_tp(worker):
    worker.kv_cache_specs = [Mock(spec=push_worker.MambaSpec, tp_replicated=False)]
    worker.pcp_size = 2
    worker.pcp_rank = 1
    assert worker._compute_transfer_partition("model.layers.0.attn", remote_metadata(tp_size=2), (0, 0, 1)) is not None
    assert worker._compute_transfer_partition("model.layers.0.attn", remote_metadata(tp_size=2), (0, 0, 0)) is None


@pytest.mark.parametrize("tp,pcp", [(1, 4), (4, 1), (2, 2)])
@pytest.mark.parametrize("source", range(4))
def test_push_rotates_mla_replicas_across_batches(worker, tp, pcp, source):
    worker.tp_size, worker.pcp_size = tp, pcp
    worker.tp_rank, worker.pcp_rank = divmod(source, pcp)
    worker.kv_cache_specs = [Mock(spec=push_worker.MLAAttentionSpec, block_size=4, sliding_window=None)]
    for batch in ((0, 1, 2), (3,), (4,)):
        meta = MooncakeConnectorMetadata()
        for i in batch:
            msg = dict(destination_message(), request_id=f"d-{i}", block_ids=[[10 + 2 * i, 11 + 2 * i]])
            meta.add_new_push_send_req(f"p-{i}", ([1, 2],), 8, 0, 8, target_params(msg))
        worker.start_load_kv(meta)
        worker.wait_for_save()
        wait_for_completions(worker)
    writes = worker.engine.batch_transfer_sync_write.call_args_list
    # Each request coalesces two consecutive 32-byte blocks into one WRITE.
    assert sorted(pair for call in writes for pair in zip(call.args[2], call.args[3], strict=True)) == [
        (10320 + 64 * i, 64) for i in range(source, 5, 4)
    ]
    assert worker._send_done.call_count == 5


def test_push_rotates_complete_dcp_groups(worker):
    worker.tp_size, worker.dcp_size = 4, 2
    worker.kv_cache_specs = [Mock(spec=push_worker.MLAAttentionSpec, dcp_sharded=True, is_circular=False)]
    remote = remote_metadata(tp_size=2)
    for index in range(3):
        for dst in range(2):
            owners = []
            for src in range(4):
                worker.tp_rank = src
                if worker._compute_transfer_partition("model.layers.0.attn", remote, (0, 0, dst), index) is not None:
                    owners.append(src)
            assert owners == ([0, 1] if (dst + index) % 2 == 0 else [2, 3])


def test_push_rotates_across_engines_and_keeps_chunk_selection(worker):
    worker.pcp_size = 4
    for i, engine in enumerate(("a", "b", "a", "b", "a")):
        for computed in (0, 4):
            meta = MooncakeConnectorMetadata()
            params = dict(target_params(), remote_engine_id=engine, remote_request_id=f"d-{i}")
            meta.add_new_push_send_req(f"p-{i}", ([1, 2],), 8, computed, 4, params)
            worker.start_load_kv(meta)
            assert worker._reqs_send_state[f"d-{i}"].selection_index == i


@pytest.mark.parametrize("order", ["abab", "abba"])
@pytest.mark.parametrize("source", [0, 1])
def test_push_selects_mla_write_owners_across_engines(worker, monkeypatch, order, source):
    worker.tp_size, worker.tp_rank = 2, source
    worker.kv_cache_specs = [Mock(spec=push_worker.MLAAttentionSpec, block_size=4, sliding_window=None)]
    remotes = {engine: replace(remote_metadata(), engine_id=engine) for engine in ("a", "b")}
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda params: remotes[params["consumer_engine_id"]])

    expected = []
    for batch in ((0, 1, 2), (3,)):
        meta = MooncakeConnectorMetadata()
        for i in batch:
            engine = order[i]
            blocks = [1, 2] if engine == "a" else [1]
            tokens = 4 * len(blocks)
            # Disjoint destination ranges identify the request even if WRITEs are batched.
            start = 10 + 2 * i
            msg = dict(
                destination_message(),
                request_id=f"d-{i}",
                block_ids=[list(range(start, start + len(blocks)))],
                num_external_tokens=tokens,
            )
            params = dict(target_params(msg), remote_engine_id=engine, remote_port=9000 if engine == "a" else 9001)
            meta.add_new_push_send_req(f"p-{i}", (blocks,), tokens, 0, tokens, params)
            # Global rotation assigns requests 0 and 2 to P0, 1 and 3 to P1 in both orders.
            if i % 2 == source:
                expected.append((10000 + 32 * start, 32 * len(blocks)))
        worker.start_load_kv(meta)
        worker.wait_for_save()
        wait_for_completions(worker)

    writes = worker.engine.batch_transfer_sync_write.call_args_list
    assert sorted(pair for call in writes for pair in zip(call.args[2], call.args[3], strict=True)) == expected
    assert worker._send_done.call_count == len(order)


def test_non_owner_sends_done_without_write(worker):
    worker.pcp_size = 2
    worker.pcp_rank = 1
    worker.start_load_kv(source_meta())
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker._send_done.call_args.args[1] is None
    assert not worker.engine.batch_transfer_sync_write.called


def test_callback_failure_after_success_does_not_pin_p(worker):
    worker._send_done.return_value = False
    worker.start_load_kv(source_meta(0, 8))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker._send_done.call_args.args[1] is None
    terminal = MooncakeConnectorMetadata()
    terminal.requests_to_send = {"p-request": time.monotonic()}
    worker.start_load_kv(terminal)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


@pytest.mark.parametrize("failure", ["negative", "exception", "empty_exception", "future"])
def test_write_failure_notifies_d_and_keeps_p_running(worker, monkeypatch, failure):
    if failure == "exception":
        worker.engine.batch_transfer_sync_write.side_effect = RuntimeError("native exception")
    elif failure == "empty_exception":
        worker.engine.batch_transfer_sync_write.side_effect = RuntimeError()
    elif failure == "future":

        def fail(batch):
            raise RuntimeError("sender task exception")

        monkeypatch.setattr(worker, "_execute_layer_transfer", fail)
    else:
        worker.engine.batch_transfer_sync_write.return_value = -1
    worker.start_load_kv(source_meta(0, 8))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker._send_done.call_args.args[1]
    assert not worker._pending_sends
    assert not worker._stop_event.is_set()
    terminal = MooncakeConnectorMetadata()
    terminal.requests_to_send = {"p-request": time.monotonic()}
    worker.start_load_kv(terminal)
    assert worker.get_transfer_results().finished_sending == {"p-request"}
    assert not worker._reqs_send_state

    # A subsequent request can still transfer and notify normally.
    worker.engine.batch_transfer_sync_write.side_effect = None
    worker.engine.batch_transfer_sync_write.return_value = 0
    monkeypatch.setattr(
        worker,
        "_execute_layer_transfer",
        push_worker.MooncakePushConnectorWorker._execute_layer_transfer.__get__(worker),
    )
    next_target = dict(destination_message(), request_id="next-d")
    worker.start_load_kv(source_meta(0, 8, target=next_target))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker._send_done.call_args.args[0]["request_id"] == "next-d"
    assert worker._send_done.call_args.args[1] is None


def test_abort_before_dispatch_notifies_every_d_rank(worker, monkeypatch):
    discovery = Mock(side_effect=AssertionError("Abort must not query cache metadata"))
    monkeypatch.setattr(worker, "_get_remote_metadata", discovery)
    params = target_params()
    params["remote_worker_addresses"].append([0, 0, 1, "tcp://127.0.0.1:9002"])
    meta = MooncakeConnectorMetadata()
    meta.push_aborted_requests = {"p-request": params}
    worker.start_load_kv(meta)
    worker.wait_for_save()
    wait_for_completions(worker)
    # Concurrent Mock.call_count increments can be lost; count recorded calls.
    assert len(worker._send_done.call_args_list) == 2
    assert {
        (tuple(call.args[0]["consumer_rank"]), call.args[0]["completion_address"])
        for call in worker._send_done.call_args_list
    } == {
        ((0, 0, 0), "tcp://127.0.0.1:9001"),
        ((0, 0, 1), "tcp://127.0.0.1:9002"),
    }
    assert all(call.args[1] == "P request aborted" for call in worker._send_done.call_args_list)
    assert worker.get_transfer_results().finished_sending == {"p-request"}

    discovery.assert_not_called()
    worker.engine.batch_transfer_sync_write.assert_not_called()
    assert all(call.args[0]["request_id"] == "d-request" for call in worker._send_done.call_args_list)
    assert all(call.args[0]["consumer_engine_id"] == "d" for call in worker._send_done.call_args_list)


@pytest.mark.parametrize("aborted", [False, True])
def test_wait_for_save_returns_before_write_but_release_waits(worker, aborted):
    entered, release = threading.Event(), threading.Event()

    def blocked_write(*args):
        entered.set()
        assert release.wait(3)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = blocked_write
    worker.start_load_kv(source_meta(0, 4 if aborted else 8))
    worker.save_kv_layer("model.layers.0.attn")
    drive(worker, entered.is_set)
    meta = MooncakeConnectorMetadata()
    if aborted:
        meta.push_aborted_requests = {"p-request": target_params()}
    else:
        meta.requests_to_send = {"p-request": time.monotonic()}
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            executor.submit(worker.wait_for_save).result(timeout=1)
            worker.start_load_kv(meta)
            executor.submit(worker.wait_for_save).result(timeout=1)
            worker._send_done.assert_not_called()
            assert not worker.get_transfer_results().finished_sending
        finally:
            release.set()
    wait_for_completions(worker)
    worker._send_done.assert_called_once()
    assert worker._send_done.call_args.args[1] == ("P request aborted" if aborted else None)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


@pytest.mark.parametrize("aborted", [False, True])
def test_multi_connector_drains_write_and_only_reports_cancelled_requests(worker, monkeypatch, aborted):
    worker.delay_free = False
    release = threading.Event()
    waiting = threading.Event()

    def blocked_write(*args):
        assert release.wait(5)
        return 0

    def observe_wait(futures):
        futures = list(futures)
        if any(future is write for future in futures):
            waiting.set()
        return wait(futures)

    worker.engine.batch_transfer_sync_write.side_effect = blocked_write
    worker.start_load_kv(source_meta(0, 8))
    worker.save_kv_layer("model.layers.0.attn")
    drive(worker, lambda: bool(worker._pending_sends))
    write = worker._pending_sends[0][1]
    monkeypatch.setattr(push_worker, "wait_futures", observe_wait)
    with ThreadPoolExecutor(max_workers=1) as executor:
        save = executor.submit(worker.wait_for_save)
        try:
            assert waiting.wait(3)
            assert not save.done()
        finally:
            release.set()
        save.result(timeout=3)
    assert not worker._pending_sends
    meta = MooncakeConnectorMetadata()
    meta.requests_to_send = {"p-request": time.monotonic()}
    if aborted:
        meta.push_aborted_requests = {"p-request": target_params()}
    worker.start_load_kv(meta)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.get_transfer_results().finished_sending == ({"p-request"} if aborted else set())
    assert not worker._reqs_send_state


def test_done_socket_timeout_is_bounded(worker, monkeypatch):
    monkeypatch.setattr(
        worker, "_send_done_batch", push_worker.MooncakePushConnectorWorker._send_done_batch.__get__(worker)
    )
    monkeypatch.setattr(push_worker.envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", 0.02)
    message = destination_message()
    with Context() as ctx, ctx.socket(SocketType.REP) as sock:
        sock.bind("tcp://127.0.0.1:*")
        message["completion_address"] = sock.getsockopt(SocketOption.LAST_ENDPOINT).decode()
        assert not push_worker.MooncakePushConnectorWorker._send_done(worker, message, "failed")


@pytest.mark.parametrize("write_fails", [False, True])
@pytest.mark.parametrize("request_count", [1, 3])
def test_metadata_query_and_done_real_sockets(worker, monkeypatch, write_fails, request_count):
    """Run P's actual metadata query and completion against D protocol servers."""

    result_queue: queue.SimpleQueue = queue.SimpleQueue()
    d = SimpleNamespace(
        _stop_event=threading.Event(),
        engine_id="d",
        pp_rank=0,
        pcp_rank=0,
        tp_rank=0,
        side_channel_host="127.0.0.1",
        handshake_port=0,
        _result_queue=result_queue,
    )
    completion = push_worker.MooncakeDecodeListenerThread(d)
    completion.start()
    started = threading.Event()
    address = []

    def serve_metadata():
        with Context() as ctx, ctx.socket(SocketType.REP) as sock:
            sock.setsockopt(SocketOption.RCVTIMEO, 3000)
            sock.bind("tcp://127.0.0.1:*")
            address.append(sock.getsockopt(SocketOption.LAST_ENDPOINT).decode())
            started.set()
            assert msgspec.msgpack.decode(sock.recv()) == [b"get_meta_msg", "d"]
            sock.send(msgspec.msgpack.encode(remote_metadata()))

    thread = threading.Thread(target=serve_metadata)
    thread.start()
    assert started.wait(3)
    monkeypatch.setattr(
        worker, "_get_remote_metadata", push_worker.MooncakePushConnectorWorker._get_remote_metadata.__get__(worker)
    )
    monkeypatch.setattr(worker, "_send_done", push_worker.MooncakePushConnectorWorker._send_done.__get__(worker))
    send_batch = Mock(wraps=push_worker.MooncakePushConnectorWorker._send_done_batch.__get__(worker))
    monkeypatch.setattr(worker, "_send_done_batch", send_batch)
    message = destination_message()
    message.update(scheduler_address=address[0], completion_address=completion.address)
    if write_fails:
        worker.engine.batch_transfer_sync_write.side_effect = RuntimeError("WRITE failed")
    try:
        meta = source_meta(0, 8, target=message)
        for i in range(1, request_count):
            target = dict(message, request_id=f"d-request-{i}")
            meta.add_new_push_send_req(f"p-request-{i}", ([1, 2],), 8, 0, 8, target_params(target))
        worker.start_load_kv(meta)
        worker.wait_for_save()
        drive(worker, lambda: not result_queue.empty())
        kind, request_id, payload = result_queue.get_nowait()
        send_batch.assert_called_once()
        assert len(send_batch.call_args.args[0]) == request_count
        if request_count == 1:
            assert (kind, request_id) == ("done", "d-request")
            payload = [payload]
        else:
            assert (kind, request_id) == ("done_batch", "")
        assert len(payload) == request_count
        assert all(item["status"] == ("error" if write_fails else "ok") for item in payload)
        assert {item["request_id"] for item in payload} == {req.request_id for req in meta.push_send_requests.values()}
        assert result_queue.empty()
    finally:
        completion.shutdown()
        thread.join(4)
        assert not thread.is_alive()


@pytest.mark.parametrize("write_error", [None, "shared WRITE failed"])
def test_done_batch_does_not_wait_for_unrelated_writes(worker, write_error):
    shared: Future = Future()
    slow: Future = Future()
    ids = np.array([1], dtype=np.uint64)
    worker._reqs_send_state = {}
    worker._pending_sends = []
    for names, future in [(("a", "b"), shared), (("slow",), slow)]:
        requests = []
        for name in names:
            params = dict(destination_message(), request_id=name)
            dest = push_worker.RemoteReqInfo(params, None, required_layers={"layer": (0, 0, 1)})
            state = push_worker.SendReqInfo(name, destinations={(0, 0, 0): dest})
            if name == "a":
                state.error = "request aborted"
            worker._reqs_send_state[name] = state
            requests.append(push_worker.LayerTransferRequest(name, ids, ids, 0, 8))
        batch = push_worker.LayerTransferBatch("layer", (0, 0, 0), remote_metadata(), tuple(requests), None, (0, 0, 1))
        worker._pending_sends.append((batch, future))
    try:
        worker._send_completions()
        a, b, slow_dest = [worker._reqs_send_state[name].destinations[(0, 0, 0)] for name in ("a", "b", "slow")]
        assert a.completion is not None and slow_dest.completion is not None
        assert a.completion is b.completion and a.completion is not slow_dest.completion
        worker._send_done_batch.assert_not_called()
        shared.set_result(write_error)
        assert a.completion.result(timeout=3)
        assert not slow_dest.completion.done()
        worker._send_done_batch.assert_called_once()
        outcomes = {params["request_id"]: error for params, error in worker._send_done_batch.call_args.args[0]}
        assert outcomes == {"a": "request aborted", "b": write_error}
        worker._send_completions()
        assert a.completion is b.completion
    finally:
        slow.set_result(None)
        worker._pending_sends.clear()


def test_circular_waits_for_final_chunk(worker):
    worker.kv_cache_config.kv_cache_groups[0] = make_group(make_attention_spec(4), CircularBufferManager.config())
    message = destination_message()
    message["block_ids"] = [[10]]
    first = source_meta(target=message)

    first.push_send_requests["p-request"] = replace(first.push_send_requests["p-request"], local_block_ids=((1,),))
    worker.start_load_kv(first)
    worker.wait_for_save()
    drive(worker, lambda: worker._reqs_send_state["d-request"].destinations[(0, 0, 0)].required_layers is not None)
    assert not worker.engine.batch_transfer_sync_write.called
    final = source_meta(4, 4, target=message)
    final.push_send_requests["p-request"] = replace(final.push_send_requests["p-request"], local_block_ids=((1,),))
    worker.start_load_kv(final)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_count == 1


def test_discovery_failure_reports_failure_and_next_request_retries(worker, monkeypatch):
    query = Mock(side_effect=[TimeoutError("D scheduler unavailable"), remote_metadata()])
    monkeypatch.setattr(worker, "_get_remote_metadata", query)
    worker.start_load_kv(source_meta(0, 8))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker._send_done.call_args.args[1] == "D scheduler unavailable"
    assert not worker.engine.batch_transfer_sync_write.called
    target = dict(destination_message(), request_id="next-d")
    worker.start_load_kv(source_meta(0, 8, target=target))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert query.call_count == 2
    assert worker.engine.batch_transfer_sync_write.call_count == 1
    assert worker._send_done.call_args.args[0]["request_id"] == "next-d"
    assert worker._send_done.call_args.args[1] is None


def test_head_split_copies_correct_bytes(worker, monkeypatch):
    runner = threading.current_thread()
    get_partitions = worker._get_transfer_partitions

    def runner_partitions(remote, rank, selection_index):
        assert threading.current_thread() is runner
        return get_partitions(remote, rank, selection_index)

    monkeypatch.setattr(worker, "_get_transfer_partitions", runner_partitions)
    source = ctypes.create_string_buffer(bytes(range(96)))
    destination = ctypes.create_string_buffer(b"\xff" * 64)
    worker.transfer_metadata.kv_caches_base_addr[0][0] = ctypes.addressof(source)
    other_destination = ctypes.create_string_buffer(b"\xff" * 64)
    remote = remote_metadata(tp_size=2, heads=1)
    remote.metadata_by_pp_rank[0].metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[0][0] = (
        ctypes.addressof(other_destination)
    )
    remote.metadata_by_pp_rank[0].metadata_by_pcp_rank[0].metadata_by_tp_rank[1].kv_caches_base_addr[0][0] = (
        ctypes.addressof(destination)
    )
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: remote)

    def copy(session, src, dst, lengths):
        for s, d, size in zip(src, dst, lengths):
            ctypes.memmove(d, s, size)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = copy
    message = destination_message((0, 0, 1))
    message["block_ids"] = [[1, 2]]
    meta = source_meta(0, 8, target=message)
    target = meta.push_send_requests["p-request"]
    meta.push_send_requests["p-request"] = replace(
        target, remote_worker_addresses=((0, 0, 0, "tcp://127.0.0.1:9001"), *target.remote_worker_addresses)
    )
    worker.start_load_kv(meta)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert destination.raw[:16] == b"\xff" * 16
    assert destination.raw[16:32] == source.raw[48:64]
    assert destination.raw[32:48] == source.raw[80:96]
    assert destination.raw[48:64] == b"\xff" * 16


def test_kvpp_push_writes_every_decode_replica_and_deduplicates_mtp(monkeypatch):
    target_layers = [layer_name(i) for i in (9, 10, 11, 12)]
    indexer = indexer_name(11)
    mtp = layer_name(17)
    names = [*target_layers, indexer, mtp]
    all_specs = make_kvpp_specs()
    specs = {name: all_specs[name] for name in names}
    cache_config = make_cache_config(specs)
    p_config = make_kvpp_config(tp=2, pcp=2)
    d_config = make_kvpp_config(tp=2)
    d_config.additional_config["enable_kvpp"] = False
    for config in (p_config, d_config):
        config.model_config.hf_text_config = SimpleNamespace(model_type="glm_moe_dsa")
        config.parallel_config.cp_kv_cache_interleave_size = 2

    def initialize(self, config, engine_id, kv_cache_config):
        self.engine_id, self.vllm_config, self.kv_cache_config = engine_id, config, kv_cache_config
        self.pp_rank, self.pp_size = 0, 1
        self.tp_size = config.parallel_config.tensor_parallel_size
        self.pcp_size = config.parallel_config.prefill_context_parallel_size
        self.dcp_size = config.parallel_config.decode_context_parallel_size
        self.dcp_rank = 0
        self.ascend_config = SimpleNamespace(kvpp_config=KVPPConfig.from_vllm_config(config))
        self.kv_transfer_config = SimpleNamespace(
            is_kv_producer=engine_id == "p", get_from_extra_config=lambda name, default: default
        )
        self.vllm_config.kv_transfer_config = self.kv_transfer_config
        self.block_size, self.side_channel_host, self.handshake_port = 2, "127.0.0.1", 0
        self.te_rpc_port = 1

    def make_caches(fill: int) -> dict[str, tuple[torch.Tensor, ...]]:
        caches: dict[str, tuple[torch.Tensor, ...]] = {}
        for i, name in enumerate(names):
            spec = specs[name]
            rows = (cache_config.num_blocks, spec.block_size, 1)
            caches[name] = (torch.full((*rows, spec.head_size), fill + i, dtype=spec.dtype),)
            if name == indexer:
                caches[name] += (torch.full((*rows, spec.scale_dim), fill + i, dtype=spec.scale_dtype),)
        return caches

    monkeypatch.setattr(base_worker, "global_te", Mock())
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", initialize)
    monkeypatch.setattr(
        push_worker,
        "torch",
        SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0, set_device=lambda device: None, Event=Event)),
    )
    d_caches = {tp: make_caches(-30) for tp in range(2)}
    d_metadata = {}
    for tp, caches in d_caches.items():
        d = MooncakeBaseConnectorWorker(d_config, "d", cache_config)
        d.pcp_rank, d.tp_rank = 0, tp
        d.te_rpc_port = 9001 + tp
        d.register_kv_caches(caches)
        d_metadata[tp] = d.transfer_metadata
    thread = MooncakeMetadataThread("127.0.0.1", 9000, "d", d_metadata, 2, 1, 1, 1, False, threading.Event())
    remote: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    target = destination_message()
    target.update(block_ids=[[2]], num_external_tokens=2)
    params = target_params(target)
    params["remote_worker_addresses"] = [(0, 0, tp, f"tcp://127.0.0.1:{9001 + tp}") for tp in d_caches]
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1],), 2, 0, 2, params)
    writes = []
    producers = {}
    for pcp in range(2):
        for tp in range(2):
            p = push_worker.MooncakePushConnectorWorker(p_config, "p", cache_config)
            p.pcp_rank, p.tp_rank = pcp, tp
            caches = make_caches(10 * (pcp * 2 + tp))
            producers[pcp, tp] = caches

            def copy(session, src, dst, lengths):
                for src_addr, dst_addr, size in zip(src, dst, lengths, strict=True):
                    writes.append(dst_addr)
                    ctypes.memmove(dst_addr, src_addr, size)
                return 0

            p.engine = SimpleNamespace(batch_transfer_sync_write=copy)
            p._get_remote_metadata = Mock(return_value=remote)
            p._send_done = Mock(return_value=True)
            try:
                p.register_kv_caches(caches)
                p.start_load_kv(meta)
                for name in (*target_layers, mtp):
                    p.save_kv_layer(name)
                p.wait_for_save()
                wait_for_completions(p)
                assert len(p._send_done.call_args_list) == len(d_caches)
                assert all(call.args[1] is None for call in p._send_done.call_args_list)
            finally:
                p.shutdown()

    # Target ownership uses PCP-major ranks; replicated MTP keeps TP-major routing.
    source_rank = dict(zip(target_layers, ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True))
    source_rank[indexer] = source_rank[target_layers[2]]
    for tp, caches in d_caches.items():
        source_rank[mtp] = (tp, 0)
        for name, tensors in caches.items():
            source = producers[source_rank[name]][name]
            for dst, src in zip(tensors, source, strict=True):
                assert torch.equal(dst[2], src[1]), (tp, name)
                assert writes.count(dst[2].data_ptr()) == 1, (tp, name)


def test_mamba_final_chunk_merges_pcp_conv_projections_and_state(worker, monkeypatch):
    backends = SimpleNamespace(MAMBA1="mamba1", MAMBA2="mamba2", GDN_ATTN="gdn")
    monkeypatch.setattr(base_worker, "MambaAttentionBackendEnum", backends, raising=False)
    monkeypatch.setattr(
        base_worker, "torch", SimpleNamespace(tensor=lambda *args, **kwargs: SimpleNamespace(element_size=lambda: 1))
    )
    worker.kv_cache_config.kv_cache_groups[0] = make_group(make_mamba_spec(4), MambaManager.config())
    spec = Mock(spec=push_worker.MambaSpec)
    spec.tp_replicated = False
    spec.mamba_type = backends.GDN_ATTN
    spec.dtypes = ("byte", "byte")
    worker.kv_cache_specs = [spec]
    worker.pcp_size = 2
    worker.pcp_rank = 1
    local = worker.transfer_metadata
    local.kv_caches_base_addr[:] = [[1000, 2000]]
    local.block_strides[:] = [[12, 4]]
    local.block_lens[:] = [[12, 4]]
    local.block_shapes[:] = [[(2, 6), (1, 2, 2)]]
    local.block_size_scales[:] = [[1, 1]]
    remote = remote_metadata()
    pp = remote.metadata_by_pp_rank[0]
    pp.block_strides[:] = [[24, 8]]
    pp.block_lens[:] = [[24, 8]]
    pp.block_shapes[:] = [[(2, 12), (2, 2, 2)]]
    pp.block_size_scales[:] = [[1, 1]]
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[:] = [[10000, 20000]]
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: remote)
    worker.start_load_kv(source_meta())
    worker.wait_for_save()
    drive(worker, lambda: worker._reqs_send_state["d-request"].destinations[(0, 0, 0)].required_layers is not None)
    assert not worker.engine.batch_transfer_sync_write.called
    worker.start_load_kv(source_meta(4, 4))
    worker.wait_for_save()
    wait_for_completions(worker)
    _, src, dst, sizes = worker.engine.batch_transfer_sync_write.call_args.args
    assert src == [1024, 1030, 1026, 1032, 1028, 1034, 2008]
    assert dst == [10266, 10278, 10270, 10282, 10274, 10286, 20092]
    assert sizes == [2, 2, 2, 2, 2, 2, 4]


@pytest.mark.parametrize("invalid_second", [False, True])
@pytest.mark.parametrize("prefix_hit", [False, True])
def test_layer_batch_groups_valid_requests_and_isolates_invalid_blocks(worker, invalid_second, prefix_hit):
    second = dict(destination_message(), request_id="d-request-2", block_ids=[[12, 13]])
    computed, scheduled = (8, 0) if prefix_hit else (0, 8)
    meta = source_meta(computed, scheduled)
    local_blocks = ([0, 4],) if invalid_second else ([3, 4],)
    meta.add_new_push_send_req("p-request-2", local_blocks, 8, computed, scheduled, target_params(second))
    worker.start_load_kv(meta)
    if prefix_hit:
        layer = "model.layers.0.attn"
        assert (
            worker._reqs_send_state["d-request"].available_layers[layer][1]
            is worker._reqs_send_state["d-request-2"].available_layers[layer][1]
        )
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_count == 1
    expected_src = [1032] if invalid_second else [1032, 1096]
    expected_dst = [10320] if invalid_second else [10320, 10384]
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == (
        expected_src,
        expected_dst,
        [64] * len(expected_src),
    )
    outcomes = {call.args[0]["request_id"]: call.args[1] for call in worker._send_done.call_args_list}
    assert outcomes == {
        "d-request": None,
        "d-request-2": "Required Push block is not resident" if invalid_second else None,
    }


def test_cached_destination_prefix_is_not_written(worker):
    message = destination_message()
    message.update(num_computed_tokens=4, num_external_tokens=4)
    worker.start_load_kv(source_meta(4, 4, target=message))
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1064], [10352], [32])


def multi_cache_remote(worker):
    remote = remote_metadata()
    pp = remote.metadata_by_pp_rank[0]
    # P/D groups intentionally have different ordering.
    remote.metadata_by_pp_rank[0] = replace(
        pp,
        layer_names=worker.transfer_metadata.layer_names,
        layer_dcp_sizes=[1] * len(worker.transfer_metadata.layer_names),
        layer_block_sizes=[4, 4, 4],
        group_indices=[1, 0, 1],
        block_strides=[[32], [32], [32]],
        block_lens=[[32], [32], [32]],
        block_shapes=[[(2, 4, 2)]] * 3,
        block_size_scales=[[1], [1], [1]],
        indexer_replication_sizes=[0, 0, 0],
        dcp_sharded=[True] * 3,
        metadata_by_pcp_rank={
            0: MooncakePCPTransferMetadata(
                {0: MooncakeTPTransferMetadata(2, [0, 1, 2], [[10000], [20000], [30000]], "127.0.0.1", 9001)}
            )
        },
    )
    return remote


@pytest.mark.parametrize("worker", ["multi_cache"], indirect=True)
def test_failed_layer_waits_for_other_submitted_writes_before_done(worker, monkeypatch):
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: multi_cache_remote(worker))
    entered, release = threading.Event(), threading.Event()

    def write(session, src, dst, lengths):
        if src[0] == 1032:
            raise RuntimeError("first layer failed")
        entered.set()
        assert release.wait(3)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = write
    message = dict(destination_message(), block_ids=[[20, 21], [10, 11]])
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    worker.start_load_kv(meta)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker.wait_for_save)
        try:
            assert entered.wait(3)
            worker._send_done.assert_not_called()
            future.result(timeout=1)
        finally:
            release.set()
    wait_for_completions(worker)
    worker._send_done.assert_called_once()
    assert worker._send_done.call_args.args[1] == "first layer failed"
    assert not worker._pending_sends
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3


@pytest.mark.parametrize("worker", ["multi_cache", "longcat"], indirect=True)
def test_layer_hook_sends_all_caches_across_groups(worker, monkeypatch):
    build_request = Mock(wraps=worker._build_layer_transfer_request)
    monkeypatch.setattr(worker, "_build_layer_transfer_request", build_request)
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: multi_cache_remote(worker))
    message = destination_message()
    message["block_ids"] = [[20, 21], [10, 11]]
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    worker.start_load_kv(meta)
    state = worker._reqs_send_state["d-request"]
    drive(worker, lambda: state.destinations[(0, 0, 0)].required_layers is not None)
    attention, indexer, next_layer = worker.transfer_metadata.layer_names
    worker.save_kv_layer(attention)
    drive(worker, lambda: len(state.destinations[(0, 0, 0)].sent_tokens) == 2)
    assert set(state.available_layers) == {attention, indexer}
    assert state.available_layers[attention][1] is state.available_layers[indexer][1]
    assert not worker._send_done.called
    transfers = {
        tuple(call.args[1]): (call.args[2], call.args[3])
        for call in worker.engine.batch_transfer_sync_write.call_args_list
    }
    assert transfers == {
        (1032,): ([10320], [64]),
        (2096,): ([20640], [64]),
    }
    # Another hook for the same physical layer must not send the caches twice.
    worker.save_kv_layer(indexer)
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 2
    worker.save_kv_layer(next_layer)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    assert build_request.call_count == 3


@pytest.mark.parametrize("worker", ["mtp", "eagle3", "dspark"], indirect=True)
@pytest.mark.parametrize("draft_hook", [False, True])
def test_draft_namespace_does_not_share_target_readiness(worker, monkeypatch, draft_hook):
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: multi_cache_remote(worker))
    message = dict(destination_message(), block_ids=[[20, 21], [10, 11]])
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    worker.start_load_kv(meta)
    state = worker._reqs_send_state["d-request"]
    destination = state.destinations[(0, 0, 0)]
    destination.metadata_future.result(timeout=3)
    attention, indexer, draft = worker.transfer_metadata.layer_names

    worker.save_kv_layer(attention)
    assert set(state.available_layers) == {attention, indexer}
    assert state.available_layers[attention][1] is state.available_layers[indexer][1]
    drive(worker, lambda: len(destination.sent_tokens) == 2)
    worker.save_kv_layer(indexer)
    assert draft not in state.available_layers
    assert destination.completion is None

    if draft_hook:
        worker.save_kv_layer(draft)
        drive(worker, lambda: len(destination.sent_tokens) == 3)
        assert state.available_layers[draft][1] is not state.available_layers[attention][1]
        # No namespace's numeric last layer can finalize the entire step.
        assert destination.completion is None
    worker._send_done.assert_not_called()

    # The deferred runner finalization also covers draft caches without hooks.
    worker.wait_for_save()
    wait_for_completions(worker)
    assert set(destination.sent_tokens) == {attention, indexer, draft}
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    worker._send_done.assert_called_once()
    assert worker._send_done.call_args.args[1] is None


@pytest.mark.parametrize("worker", ["multi_cache"], indirect=True)
def test_shared_layer_event_preserves_final_chunk_only_state(worker, monkeypatch):
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: multi_cache_remote(worker))
    attention, circular, _ = worker.transfer_metadata.layer_names
    worker.kv_cache_config.kv_cache_groups[1] = make_group(make_attention_spec(4), CircularBufferManager.config())
    message = destination_message()
    message["block_ids"] = [[20], [10, 11]]
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3]), 8, 0, 4, target_params(message))
    worker.start_load_kv(meta)
    state = worker._reqs_send_state["d-request"]
    drive(worker, lambda: state.destinations[(0, 0, 0)].required_layers is not None)
    worker.save_kv_layer(attention)
    drive(worker, lambda: attention in state.destinations[(0, 0, 0)].sent_tokens)
    assert circular in state.available_layers
    assert circular not in state.destinations[(0, 0, 0)].sent_tokens
    assert worker.engine.batch_transfer_sync_write.call_count == 1
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3]), 8, 4, 4, target_params(message))
    worker.start_load_kv(meta)
    worker.save_kv_layer(attention)
    drive(
        worker,
        lambda: all(state.destinations[(0, 0, 0)].sent_tokens.get(layer) == 8 for layer in (attention, circular)),
    )
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    assert any(
        call.args[1:] == ([2096], [20640], [32]) for call in worker.engine.batch_transfer_sync_write.call_args_list
    )


def test_new_progress_while_write_pending_is_not_lost(worker):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def blocked_write(session, src, dst, lengths):
        calls.append((src, dst, lengths))
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = blocked_write
    worker.start_load_kv(source_meta(4, 4))
    drive(worker, entered.is_set)
    try:
        # The cached prefix is still being sent when this forward finishes.
        worker.save_kv_layer("model.layers.0.attn")
        assert len(calls) == 1
    finally:
        release.set()
    worker.wait_for_save()
    wait_for_completions(worker)
    assert calls == [([1032], [10320], [32]), ([1064], [10352], [32])]


def test_layers_ready_before_metadata_query_finishes_are_backfilled(worker, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def delayed_metadata(message):
        entered.set()
        assert release.wait(3)
        return remote_metadata()

    monkeypatch.setattr(worker, "_get_remote_metadata", delayed_metadata)
    worker.start_load_kv(source_meta(0, 8))
    assert entered.wait(3)
    worker.save_kv_layer("model.layers.0.attn")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker.wait_for_save)
        try:
            with pytest.raises(TimeoutError):
                future.result(timeout=0.05)
            assert not worker.engine.batch_transfer_sync_write.called
        finally:
            release.set()
        future.result(timeout=3)
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_count == 1
    assert worker._send_done.called


@pytest.mark.parametrize("request_count", [1, 3])
@pytest.mark.parametrize("ack_success", [True, False])
def test_ack_wait_does_not_block_next_step(worker, monkeypatch, request_count, ack_success):
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda message: remote_metadata(pcp_size=2))
    entered, release = threading.Event(), threading.Event()

    def done(params, error):
        if params["consumer_rank"] == [0, 1, 0] and params["request_id"] != "next-d":
            entered.set()
            assert release.wait(3)
            return ack_success
        return True

    monkeypatch.setattr(worker, "_send_done", Mock(side_effect=done))
    meta = source_meta(0, 8)
    target = meta.push_send_requests["p-request"]
    meta.push_send_requests["p-request"] = replace(
        target, remote_worker_addresses=(*target.remote_worker_addresses, (0, 1, 0, "tcp://127.0.0.1:9002"))
    )
    for i in range(1, request_count):
        meta.push_send_requests[f"p-request-{i}"] = replace(
            meta.push_send_requests["p-request"], request_id=f"d-request-{i}"
        )
    worker.start_load_kv(meta)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker.wait_for_save)
        try:
            assert entered.wait(3)
            future.result(timeout=1)
            assert not worker._prefilling_request_ids
            terminal = MooncakeConnectorMetadata()
            terminal.requests_to_send = {req_id: time.monotonic() for req_id in meta.push_send_requests}
            worker.start_load_kv(terminal)
            assert not worker.get_transfer_results().finished_sending
            pending = worker._reqs_send_state["d-request"].destinations[(0, 1, 0)].completion
            assert pending is not None and not pending.done()
            assert all(
                state.destinations[(0, 1, 0)].completion is pending for state in worker._reqs_send_state.values()
            )

            # A new forward can WRITE while the previous step's ACK is pending.
            next_meta = source_meta(0, 8, target=dict(destination_message(), request_id="next-d"))
            next_meta.push_send_requests["p-next"] = replace(
                next_meta.push_send_requests.pop("p-request"),
                remote_worker_addresses=meta.push_send_requests["p-request"].remote_worker_addresses,
            )
            worker.start_load_kv(next_meta)
            executor.submit(worker.wait_for_save).result(timeout=1)
            wait_for_writes(worker)
            assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 4
            assert not pending.done()
            assert not worker.get_transfer_results().finished_sending
        finally:
            release.set()
    wait_for_completions(worker)
    assert worker.get_transfer_results().finished_sending == set(meta.push_send_requests)
    assert set(worker._reqs_send_state) == {"next-d"}


def test_blocked_done_does_not_block_another_decoder(worker, monkeypatch):
    monkeypatch.setattr(push_worker, "_DONE_MAX_WORKERS", 1)
    entered, release = threading.Event(), threading.Event()

    def done(params, error):
        if params["request_id"] == "d-request":
            entered.set()
            assert release.wait(5)
        return True

    monkeypatch.setattr(worker, "_send_done", done)
    with ThreadPoolExecutor(max_workers=1) as step:
        try:
            worker.start_load_kv(source_meta(0, 8))
            step.submit(worker.wait_for_save).result(timeout=2)
            assert entered.wait(2)

            queued = dict(destination_message(), request_id="queued-d")
            meta = source_meta(0, 8, target=queued)
            healthy = dict(
                target_params(),
                remote_engine_id="healthy",
                remote_request_id="healthy-d",
                remote_worker_addresses=[[0, 0, 0, "tcp://127.0.0.1:9003"]],
            )
            meta.add_new_push_send_req("healthy-p", ([5, 6],), 8, 0, 8, healthy)
            worker.start_load_kv(meta)
            step.submit(worker.wait_for_save).result(timeout=2)

            states = worker._reqs_send_state
            assert states["healthy-d"].destinations[(0, 0, 0)].completion.result(timeout=2)
            assert not states["queued-d"].destinations[(0, 0, 0)].completion.done()
            # The healthy decoder's DONE does not wait for the queued decoder's WRITE.
            wait_for_writes(worker)
            assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
        finally:
            release.set()
    wait_for_completions(worker)


def test_done_executor_retires_idle_addresses(worker, monkeypatch):
    monkeypatch.setattr(push_worker, "_DONE_MAX_WORKERS", 1)
    idle_timeout = 10.0
    monkeypatch.setattr(push_worker, "_DONE_EXECUTOR_IDLE_TIMEOUT", idle_timeout, raising=False)
    now = time.monotonic()
    monkeypatch.setattr(push_worker, "time", SimpleNamespace(monotonic=lambda: now))
    entered, release = threading.Event(), threading.Event()

    def done(params, error):
        if params["request_id"] == "blocked":
            entered.set()
            assert release.wait(5)
        return True

    def submit_done(request_id, address):
        target = dict(destination_message(), request_id=request_id, completion_address=address)
        metadata = MooncakeConnectorMetadata()
        metadata.push_aborted_requests[request_id] = target_params(target)
        worker.start_load_kv(metadata)
        worker.wait_for_save()
        return worker._reqs_send_state[request_id].destinations[(0, 0, 0)].completion

    monkeypatch.setattr(worker, "_send_done", done)
    busy_address = "tcp://127.0.0.1:9001"
    try:
        blocked = submit_done("blocked", busy_address)
        assert entered.wait(2)
        queued = submit_done("queued", busy_address)
        busy_pool = worker._done_executors[busy_address]
        for port in (9002, 9003, 9004):
            address = f"tcp://127.0.0.1:{port}"
            assert submit_done("complete", address).result(timeout=2)
            assert worker.get_transfer_results().finished_sending == {"complete"}
            pool = worker._done_executors[address]
            now += idle_timeout / 2
            assert submit_done("reused", address).result(timeout=2)
            assert worker._done_executors[address] is pool
            assert worker.get_transfer_results().finished_sending == {"reused"}
            now += idle_timeout / 2
            worker.get_transfer_results()
            assert worker._done_executors[address] is pool
            now += idle_timeout / 2
            assert not worker.get_transfer_results().finished_sending
            assert worker._done_executors == {busy_address: busy_pool}
            with pytest.raises(RuntimeError, match="after shutdown"):
                pool.executor.submit(lambda: None)
            assert not blocked.done()
            assert not queued.done()
    finally:
        release.set()

    assert blocked.result(timeout=2)
    assert queued.result(timeout=2)
    assert worker.get_transfer_results().finished_sending == {"blocked", "queued"}
    now += idle_timeout
    worker.get_transfer_results()
    assert not worker._done_executors


@pytest.mark.parametrize("worker", ["multi_cache"], indirect=True)
def test_last_layer_flushes_backlog_after_metadata_arrives(worker, monkeypatch):
    release = threading.Event()

    def metadata_query(params):
        assert release.wait(3)
        return multi_cache_remote(worker)

    monkeypatch.setattr(worker, "_get_remote_metadata", metadata_query)
    message = dict(destination_message(), block_ids=[[20, 21], [10, 11]])
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    worker.start_load_kv(meta)
    attention, indexer, next_layer = worker.transfer_metadata.layer_names
    try:
        worker.save_kv_layer(attention)
        assert not worker.engine.batch_transfer_sync_write.called
    finally:
        release.set()
    state = worker._reqs_send_state["d-request"]
    state.destinations[(0, 0, 0)].metadata_future.result(timeout=3)
    # Polling results must not backfill old layers or submit any WRITE.
    worker.get_transfer_results()
    assert not worker.engine.batch_transfer_sync_write.called
    worker.save_kv_layer(next_layer)
    assert {batch.layer_name for batch, _ in worker._pending_sends} == {attention, indexer, next_layer}
    for batch, future in worker._pending_sends:
        future.result(timeout=3)
    state.destinations[(0, 0, 0)].completion.result(timeout=3)
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    worker._send_done.assert_called_once()
    worker.wait_for_save()
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    assert set(state.destinations[(0, 0, 0)].sent_tokens) == {attention, indexer, next_layer}
    worker._send_done.assert_called_once()


def test_cancel_only_step_finishes_without_waiting_for_metadata(worker, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def metadata_query(params):
        entered.set()
        assert release.wait(3)
        return remote_metadata()

    monkeypatch.setattr(worker, "_get_remote_metadata", metadata_query)
    worker.start_load_kv(source_meta(0, 0))
    assert entered.wait(3)
    events = Mock(side_effect=Event)
    monkeypatch.setattr(push_worker.torch.npu, "Event", events)
    try:
        cancelled = MooncakeConnectorMetadata()
        cancelled.push_aborted_requests = {"p-request": target_params()}
        worker.start_load_kv(cancelled)
        assert not worker._prefilling_request_ids
        worker._send_done.assert_not_called()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(worker.wait_for_save)
            try:
                future.result(timeout=1)
            finally:
                release.set()
        wait_for_completions(worker)
        events.assert_not_called()
        assert not worker.engine.batch_transfer_sync_write.called
        worker._send_done.assert_called_once()
        assert worker._send_done.call_args.args[1] == "P request aborted"
        assert worker.get_transfer_results().finished_sending == {"p-request"}
    finally:
        release.set()


def test_send_timeout_is_processed_in_a_no_forward_step(worker):
    worker.start_load_kv(source_meta(0, 0))
    state = worker._reqs_send_state["d-request"]
    state.start_time -= push_worker.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 1
    worker.start_load_kv(MooncakeConnectorMetadata())
    assert not worker._prefilling_request_ids
    assert not worker.engine.batch_transfer_sync_write.called
    worker._send_done.assert_not_called()
    worker.wait_for_save()
    wait_for_completions(worker)
    worker._send_done.assert_called_once()
    assert worker._send_done.call_args.args[1] == "Push transfer timed out"


def test_metadata_wait_crossing_deadline_does_not_start_write(worker, monkeypatch):
    release = threading.Event()

    def metadata_query(params):
        assert release.wait(3)
        # Model a query that completes only after the request deadline.
        worker._reqs_send_state["d-request"].start_time -= push_worker.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 1
        return remote_metadata()

    class EndOfForwardEvent(Event):
        def record(self):
            super().record()
            release.set()

    monkeypatch.setattr(worker, "_get_remote_metadata", metadata_query)
    monkeypatch.setattr(push_worker.torch.npu, "Event", EndOfForwardEvent)
    try:
        worker.start_load_kv(source_meta(0, 8))
        worker.wait_for_save()
        wait_for_completions(worker)
        worker.engine.batch_transfer_sync_write.assert_not_called()
        worker._send_done.assert_called_once()
        assert worker._send_done.call_args.args[1] == "Push transfer timed out"
    finally:
        release.set()


@pytest.mark.parametrize("worker", ["three_layers"], indirect=True)
@pytest.mark.parametrize("failure", [None, "negative"])
def test_busy_engine_defers_middle_layer_but_last_layer_submits(worker, monkeypatch, failure):
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda params: multi_cache_remote(worker))
    entered, release, last_written = threading.Event(), threading.Event(), threading.Event()

    def write(session, src, dst, lengths):
        if src[0] == 1032:
            entered.set()
            assert release.wait(3)
            if failure == "negative":
                return -1
        if src[0] == 3032:
            last_written.set()
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = write
    message = dict(destination_message(), block_ids=[[20, 21], [10, 11]])
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    worker.start_load_kv(meta)
    destination = worker._reqs_send_state["d-request"].destinations[(0, 0, 0)]
    destination.metadata_future.result(timeout=3)
    first, middle, last = worker.transfer_metadata.layer_names
    try:
        worker.save_kv_layer(first)
        assert entered.wait(3)
        worker.save_kv_layer(middle)
        assert [batch.layer_name for batch, _ in worker._pending_sends] == [first]
        worker.save_kv_layer(last)
        assert last_written.wait(3)
        assert {batch.layer_name for batch, _ in worker._pending_sends} == {first, middle, last}
        assert destination.completion is not None
        assert not destination.completion.done()
        worker._send_done.assert_not_called()
    finally:
        release.set()
    # DONE is emitted by the pool without a wait_for_save or results poll.
    destination.completion.result(timeout=3)
    worker._send_done.assert_called_once()
    assert bool(worker._send_done.call_args.args[1]) == (failure is not None)
    worker.save_kv_layer(last)
    worker.wait_for_save()
    worker.wait_for_save()
    assert len(worker.engine.batch_transfer_sync_write.call_args_list) == 3
    assert not worker._sending_futures
    worker._send_done.assert_called_once()


@pytest.mark.parametrize("worker", ["three_layers"], indirect=True)
def test_busy_engine_does_not_block_another_engine(worker, monkeypatch):
    monkeypatch.setattr(
        worker,
        "_get_remote_metadata",
        lambda params: replace(multi_cache_remote(worker), engine_id=params["consumer_engine_id"]),
    )
    entered, release = threading.Event(), threading.Event()

    def write(session, src, dst, lengths):
        if src[0] == 1032:
            entered.set()
            assert release.wait(3)
        return 0

    worker.engine.batch_transfer_sync_write.side_effect = write
    message = dict(destination_message(), block_ids=[[20, 21], [10, 11]])
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req("p-request", ([1, 2], [3, 4]), 8, 0, 8, target_params(message))
    params = dict(target_params(message), remote_engine_id="other", remote_request_id="other-request")
    meta.add_new_push_send_req("other-p", ([5, 6], [7, 8]), 8, 0, 8, params)
    worker.start_load_kv(meta)
    for state in worker._reqs_send_state.values():
        state.destinations[(0, 0, 0)].metadata_future.result(timeout=3)
    first, middle, _ = worker.transfer_metadata.layer_names
    try:
        worker.save_kv_layer(first)
        assert entered.wait(3)
        for future in worker._sending_futures["other"]:
            future.result(timeout=3)
        worker.save_kv_layer(middle)
        for future in worker._sending_futures["other"]:
            future.result(timeout=3)
        assert any(
            call.args[1:] == ([2224], [20640], [64]) for call in worker.engine.batch_transfer_sync_write.call_args_list
        )
        assert not any(call.args[1] == [2096] for call in worker.engine.batch_transfer_sync_write.call_args_list)
    finally:
        release.set()
    worker.wait_for_save()
    wait_for_completions(worker)
    assert len(worker._send_done.call_args_list) == 2


@pytest.mark.parametrize("mode", ["heads", "whole", "empty", "mismatch"])
def test_layer_transfer_vector_addresses(mode):
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(make_attention_spec(4))])
    name = "model.layers.0.attn"
    worker._layer_indices = {name: 0}
    worker.layer_name_to_spec_index = {name: 0}
    spec_type = push_worker.MLAAttentionSpec if mode == "whole" else AttentionSpec
    worker.kv_cache_specs = [Mock(spec=spec_type, is_circular=False)]
    worker.transfer_metadata = replace(
        descriptor(),
        kv_caches_base_addr=[[2**63 + 1000, 2**63 + 2000]],
        block_strides=[[128, 256]],
        block_lens=[[64, 128]],
        block_shapes=[[(4, 4, 2), (4, 4, 4)]],
        block_size_scales=[[1, 1]],
    )
    remote = remote_metadata()
    pp = remote.metadata_by_pp_rank[0]
    pp.block_strides[:] = [[96, 192]]
    pp.block_lens[:] = [[32, 64]] if mode != "whole" else [[64, 128]]
    pp.block_shapes[:] = [[(2, 4, 2), (2, 4, 4)]]
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[:] = [[2**63 + 3000, 2**63 + 4000]]
    offsets = (0, 0, 1) if mode == "whole" else (1, 1, 1)
    event = Mock()
    write = Mock(side_effect=lambda *args: event.synchronize.assert_called_once_with() or 0)
    worker.engine = SimpleNamespace(batch_transfer_sync_write=write)
    requests: tuple[push_worker.LayerTransferRequest, ...] = (
        push_worker.LayerTransferRequest(
            "a", np.array([3, 1], dtype=np.uint64), np.array([7, 4], dtype=np.uint64), 0, 8
        ),
        push_worker.LayerTransferRequest("b", np.array([8], dtype=np.uint64), np.array([2], dtype=np.uint64), 0, 4),
    )
    if mode == "empty":
        requests = ()
    elif mode == "mismatch":
        # Equal total counts must not hide mismatched per-request pairs.
        requests = (
            replace(requests[0], remote_block_ids=np.array([7], dtype=np.uint64)),
            replace(requests[1], remote_block_ids=np.array([4, 2], dtype=np.uint64)),
        )
    batch = push_worker.LayerTransferBatch(name, (0, 0, 0), remote, requests, event, offsets)
    error = worker._execute_layer_transfer(batch)
    if mode == "mismatch":
        assert error is not None
        event.synchronize.assert_not_called()
        write.assert_not_called()
        return
    assert error is None
    event.synchronize.assert_called_once_with()
    if mode == "empty":
        write.assert_not_called()
        return
    src, dst, lengths = [], [], []
    for cache, size in enumerate((64, 128) if mode == "whole" else (16, 32)):
        for req in requests:
            for local_block, remote_block in zip(
                req.local_block_ids.tolist(), req.remote_block_ids.tolist(), strict=True
            ):
                src.append(2**63 + 1000 * (cache + 1) + local_block * (128, 256)[cache] + offsets[0] * size)
                dst.append(2**63 + 1000 * (cache + 3) + remote_block * (96, 192)[cache] + offsets[1] * size)
                lengths.append(size)
    write.assert_called_once_with("127.0.0.1:2", src, dst, lengths)
    assert all(type(value) is int for values in write.call_args.args[1:] for value in values)


def test_qsa_compressed_push_request_accepts_prefill_only_pcp(
    qsa_compressed_block_scales: tuple[int, int, int],
) -> None:
    manager_block_size, prefill_scale, decode_scale = qsa_compressed_block_scales
    layer_name = "model.layers.0.self_attn.indexer.compressed_key_cache"
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker.pcp_size = 2
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker._layer_indices = {layer_name: 0}
    worker.layer_name_to_spec_index = {layer_name: 0}
    worker.kv_cache_specs = [make_attention_spec(manager_block_size)]
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(worker.kv_cache_specs[0])])
    worker.transfer_metadata = replace(
        descriptor(layer_name),
        block_size=manager_block_size,
        layer_block_sizes=[manager_block_size],
        block_size_scales=[[prefill_scale]],
        dcp_sharded=[False],
    )
    remote = remote_metadata(pcp_size=1, tp_size=1, heads=1, layer_name=layer_name)
    pp = remote.metadata_by_pp_rank[0]
    pp = replace(
        pp,
        block_size=manager_block_size,
        layer_block_sizes=[manager_block_size],
        block_size_scales=[[decode_scale]],
        dcp_sharded=[False],
    )
    remote = replace(remote, metadata_by_pp_rank={0: pp})

    event = Event()
    message = destination_message()
    message.update(block_ids=[[5, 6]], num_computed_tokens=512, num_external_tokens=1536)
    meta = source_meta(scheduled=2048, prompt=2048, target=message)
    state = push_worker.SendReqInfo(
        local_request_id="p-request",
        metadata=meta.push_send_requests["p-request"],
        available_layers={layer_name: (2048, event)},
    )
    destination = push_worker.RemoteReqInfo(
        transfer_params=message,
        metadata_future=SimpleNamespace(result=lambda: remote),
    )

    built = worker._build_layer_transfer_request("d-request", state, destination, layer_name)
    assert built is not None
    req, returned_event = built
    assert returned_event is event
    np.testing.assert_array_equal(req.local_block_ids, [3, 4, 5])
    np.testing.assert_array_equal(req.remote_block_ids, [11, 12, 13])
    assert req.start_token == 512
    assert req.end_token == 2048


@pytest.mark.parametrize("array_api", ["available", "missing", "not_callable"])
@pytest.mark.parametrize("base_addr", [0x1000, 0xFF00000000200000])
def test_write_arrays_api_and_legacy_fallback(worker, monkeypatch, array_api, base_addr):
    calls = []

    def record(api, session, src, dst, lengths):
        calls.append((api, session, src, dst, lengths))
        for col in (src, dst, lengths):
            if array_api == "available":
                assert (
                    isinstance(col, np.ndarray) and col.dtype == np.uint64 and col.ndim == 1 and col.flags.c_contiguous
                )
            else:
                assert isinstance(col, list) and all(type(v) is int for v in col)
        return 0

    worker.engine = SimpleNamespace(batch_transfer_sync_write=lambda *args: record("list", *args))
    if array_api == "available":
        worker.engine.batch_transfer_sync_write_arrays = lambda *args: record("arrays", *args)
    elif array_api == "not_callable":
        worker.engine.batch_transfer_sync_write_arrays = "not-callable"

    local = worker.transfer_metadata
    local.kv_caches_base_addr[:] = [[base_addr, base_addr + 0x10000]]
    local.block_strides[:], local.block_lens[:], local.block_shapes[:] = [[64, 64]], [[32, 32]], [[(2, 4, 2)] * 2]
    remote = remote_metadata(tp_size=1, heads=2)
    pp = remote.metadata_by_pp_rank[0]
    pp.block_strides[:], pp.block_lens[:], pp.block_shapes[:] = [[64, 64]], [[32, 32]], [[(2, 4, 2)] * 2]
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[:] = [
        [base_addr + 0x20000, base_addr + 0x30000]
    ]
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda _: remote)

    meta = source_meta(0, 8)
    second = dict(destination_message(), request_id="d-request-2", block_ids=[[12, 13]])
    meta.add_new_push_send_req("p-request-2", ([3, 4],), 8, 0, 8, target_params(second))
    worker.start_load_kv(meta)
    worker.wait_for_save()
    wait_for_completions(worker)

    assert len(calls) == 1
    api, session, got_src, got_dst, got_lengths = calls[0]
    assert (api, session) == ("arrays" if array_api == "available" else "list", "127.0.0.1:2")
    np.testing.assert_array_equal(
        got_src,
        [base_addr + b * 64 for b in (1, 2, 3, 4)] + [base_addr + 0x10000 + b * 64 for b in (1, 2, 3, 4)],
    )
    np.testing.assert_array_equal(
        got_dst,
        [base_addr + 0x20000 + b * 64 for b in (10, 11, 12, 13)]
        + [base_addr + 0x30000 + b * 64 for b in (10, 11, 12, 13)],
    )
    np.testing.assert_array_equal(got_lengths, [32] * 8)
    assert worker._send_done.call_count == 2
    assert all(call.args[1] is None for call in worker._send_done.call_args_list)


def test_build_attention_transfer_arrays_rejects_slice_length_mismatch(worker):
    remote = remote_metadata()
    pp = remote.metadata_by_pp_rank[0]
    tp_worker = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    pp.block_lens[0][0] = 64
    bad_len = push_worker.LayerTransferBatch(
        "model.layers.0.attn",
        (0, 0, 0),
        remote,
        (push_worker.LayerTransferRequest("d-2", (1,), (10,), 0, 4),),
        Event(),
        (0, 0, 2),
    )
    with pytest.raises(ValueError, match="P/D cache slice lengths differ"):
        worker._build_attention_transfer_arrays(bad_len, 0, 0, pp, tp_worker, worker.kv_cache_specs[0])


def test_mamba_layer_transfer_uses_write_arrays(worker, monkeypatch):
    backends = SimpleNamespace(MAMBA1="mamba1", MAMBA2="mamba2", GDN_ATTN="gdn")
    monkeypatch.setattr(base_worker, "MambaAttentionBackendEnum", backends, raising=False)
    monkeypatch.setattr(
        base_worker, "torch", SimpleNamespace(tensor=lambda *args, **kwargs: SimpleNamespace(element_size=lambda: 1))
    )
    worker.kv_cache_config.kv_cache_groups[0] = make_group(make_mamba_spec(4), MambaManager.config())
    spec = Mock(spec=push_worker.MambaSpec)
    spec.tp_replicated = False
    spec.mamba_type = backends.GDN_ATTN
    spec.dtypes = ("byte", "byte")
    worker.kv_cache_specs = [spec]
    local = worker.transfer_metadata
    local.kv_caches_base_addr[:] = [[0xFF00000000001000, 0xFF00000000002000]]
    local.block_strides[:], local.block_lens[:] = [[12, 4]], [[12, 4]]
    local.block_shapes[:], local.block_size_scales[:] = [[(2, 6), (1, 2, 2)]], [[1, 1]]
    remote = remote_metadata()
    pp = remote.metadata_by_pp_rank[0]
    pp.block_strides[:], pp.block_lens[:] = [[12, 4]], [[12, 4]]
    pp.block_shapes[:], pp.block_size_scales[:] = [[(2, 6), (1, 2, 2)]], [[1, 1]]
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[:] = [
        [0xFF00000000010000, 0xFF00000000020000]
    ]
    write_list = Mock(return_value=0)
    write_arrays = Mock(return_value=0)
    worker.engine = SimpleNamespace(
        batch_transfer_sync_write=write_list,
        batch_transfer_sync_write_arrays=write_arrays,
    )
    event = Event()
    event.record()
    batch = push_worker.LayerTransferBatch(
        "model.layers.0.attn",
        (0, 0, 0),
        remote,
        (
            push_worker.LayerTransferRequest(
                "d-mamba", np.array([2], dtype=np.uint64), np.array([3], dtype=np.uint64), 0, 4
            ),
        ),
        event,
        (0, 0, 1),
    )
    assert worker._execute_layer_transfer(batch) is None
    write_list.assert_not_called()
    write_arrays.assert_called_once()
    session, src, dst, lengths = write_arrays.call_args.args
    assert session == "127.0.0.1:2"
    for col in (src, dst, lengths):
        assert isinstance(col, np.ndarray) and col.dtype == np.uint64 and col.ndim == 1 and col.flags.c_contiguous
    np.testing.assert_array_equal(src, [0xFF00000000001000 + 24, 0xFF00000000002000 + 8])
    np.testing.assert_array_equal(dst, [0xFF00000000010000 + 36, 0xFF00000000020000 + 12])
    np.testing.assert_array_equal(lengths, [12, 4])


@pytest.mark.parametrize(
    "p_scale,d_scale,p_dcp,d_dcp,p_interleave,d_interleave",
    [
        (1, 1, 1, 1, 1, 1),
        (2, 4, 1, 1, 1, 1),
        (4, 2, 2, 4, 2, 1),
        (2, 4, 4, 2, 1, 2),
        (4, 4, 4, 4, 2, 4),
    ],
)
def test_push_block_mapping_matches_scalar(worker, p_scale, d_scale, p_dcp, d_dcp, p_interleave, d_interleave):
    # Unequal scales/interleaves, prefix offsets, and empty ownership.
    p_blocks = tuple(range(101, 165))
    d_blocks = tuple(range(501, 565))
    for p_rank in range(p_dcp):
        for d_rank in range(d_dcp):
            for first, last in ((0, 1), (3, 19), (17, 63)):
                expected: list[list[int]] = [[], []]
                for index in range(first, last):
                    pair = []
                    for size, rank, interleave, scale, blocks in (
                        (p_dcp, p_rank, p_interleave, p_scale, p_blocks),
                        (d_dcp, d_rank, d_interleave, d_scale, d_blocks),
                    ):
                        stripe, offset = divmod(index, interleave)
                        if stripe % size != rank:
                            break
                        kernel = stripe // size * interleave + offset
                        page, inner = divmod(kernel, scale)
                        pair.append(blocks[page] * scale + inner)
                    if len(pair) == 2:
                        expected[0].append(pair[0])
                        expected[1].append(pair[1])
                actual = worker.map_push_blocks(
                    p_blocks,
                    d_blocks,
                    first,
                    last,
                    p_scale,
                    d_scale,
                    (p_dcp, p_rank, p_interleave),
                    (d_dcp, d_rank, d_interleave),
                )
                assert actual[0].tolist() == expected[0]
                assert actual[1].tolist() == expected[1]
                assert not actual[0].flags.writeable


def test_push_block_mapping_rejects_missing_blocks(worker):
    with pytest.raises(ValueError, match="not resident"):
        worker.map_push_blocks((0,), (42,), 0, 1, 1, 1, (1, 0, 1), (1, 0, 1))
    with pytest.raises(ValueError, match="do not cover"):
        worker.map_push_blocks((12,), (42,), -1, 1, 1, 1, (1, 0, 1), (1, 0, 1))


@pytest.mark.parametrize(
    "local_stride,remote_stride,length,expected",
    [
        (64, 64, 64, [192, 64]),
        (128, 64, 64, [64] * 4),
        (64, 96, 64, [64] * 4),
        (64, 64, 32, [32] * 4),
    ],
)
@pytest.mark.parametrize("array_api", [False, True])
@pytest.mark.parametrize("num_requests", [1, 2])
def test_push_byte_ranges_preserve_padding(
    worker, monkeypatch, local_stride, remote_stride, length, expected, array_api, num_requests
):
    probe = Mock(wraps=push_worker._resolve_batch_arrays_fn)
    monkeypatch.setattr(push_worker, "_resolve_batch_arrays_fn", probe)
    write = worker.engine.batch_transfer_sync_write
    if array_api:
        write = worker.engine.batch_transfer_sync_write_arrays = Mock(return_value=0)
    remote = remote_metadata(heads=2)
    pp = remote.metadata_by_pp_rank[0]
    worker.transfer_metadata.block_strides[:] = [[local_stride]]
    pp.block_strides[:] = [[remote_stride]]
    worker.transfer_metadata.block_lens[:] = pp.block_lens[:] = [[length]]
    request = push_worker.LayerTransferRequest(
        "request", np.array([3, 4, 5, 9], dtype=np.uint64), np.array([7, 8, 9, 12], dtype=np.uint64), 0, 16
    )
    event = Event()
    event.record()
    requests: tuple[push_worker.LayerTransferRequest, ...] = (request,)
    if num_requests == 2:
        requests += (
            replace(
                request,
                request_id="other",
                local_block_ids=request.local_block_ids + 20,
                remote_block_ids=request.remote_block_ids + 30,
            ),
        )
    batch = push_worker.LayerTransferBatch("model.layers.0.attn", (0, 0, 0), remote, requests, event, (0, 0, 2))
    assert worker._execute_layer_transfer(batch) is None
    src, dst, lengths = write.call_args.args[1:]
    indices = [0, 3] if len(expected) == 2 else [0, 1, 2, 3]
    np.testing.assert_array_equal(
        src, [1000 + int(req.local_block_ids[i]) * local_stride for req in requests for i in indices]
    )
    np.testing.assert_array_equal(
        dst, [10000 + int(req.remote_block_ids[i]) * remote_stride for req in requests for i in indices]
    )
    np.testing.assert_array_equal(lengths, expected * num_requests)

    cached = request.byte_range_cache[(local_stride, remote_stride, length)]
    assert all(not array.flags.writeable for array in cached)
    if array_api:
        worker.engine.batch_transfer_sync_write.assert_not_called()
        if num_requests == 1:
            assert lengths is cached[2]
    # Other layers reuse relative offsets while supplying their own base addresses.
    worker.transfer_metadata.kv_caches_base_addr[0][0] += 100000
    pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr[0][0] += 200000
    assert worker._execute_layer_transfer(batch) is None
    for actual, expected_column in zip(
        write.call_args.args[1:],
        (
            [address + 100000 for address in src],
            [address + 200000 for address in dst],
            expected * num_requests,
        ),
    ):
        np.testing.assert_array_equal(actual, expected_column)
    assert request.get_byte_ranges(local_stride, remote_stride, length) is cached
    assert probe.call_count == 1
    # A different component layout must not reuse this entry.
    other = request.get_byte_ranges(local_stride + 16, remote_stride + 32, length)
    np.testing.assert_array_equal(other[0], request.local_block_ids * (local_stride + 16))
    np.testing.assert_array_equal(other[1], request.remote_block_ids * (remote_stride + 32))
    np.testing.assert_array_equal(other[2], [length] * 4)
    shorter = request.get_byte_ranges(local_stride + 16, remote_stride + 32, length // 2)
    np.testing.assert_array_equal(shorter[2], [length // 2] * 4)
    assert len(request.byte_range_cache) == 3

    # Senders sharing a fresh mapping publish one immutable entry.
    fresh = push_worker.LayerTransferRequest("next", request.local_block_ids, request.remote_block_ids, 0, 16)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: fresh.get_byte_ranges(local_stride, remote_stride, length), range(8)))
    assert all(result is results[0] for result in results)
    assert len(fresh.byte_range_cache) == 1
    for actual, expected_array in zip(results[0], cached):
        np.testing.assert_array_equal(actual, expected_array)


@pytest.mark.parametrize("worker", ["multi_cache"], indirect=True)
def test_push_block_mapping_tracks_layer_progress_and_metadata(worker, monkeypatch):
    remote = multi_cache_remote(worker)
    monkeypatch.setattr(worker, "_get_remote_metadata", lambda _: remote)
    monkeypatch.setattr(worker, "_process_sending_requests", Mock())
    target = destination_message()
    target["block_ids"] = [[20, 21], [10, 11]]
    meta = source_meta(scheduled=8, target=target)
    meta.push_send_requests["p-request"] = replace(
        meta.push_send_requests["p-request"], local_block_ids=((1, 2), (3, 4))
    )
    worker.start_load_kv(meta)
    state = worker._reqs_send_state["d-request"]
    dest = state.destinations[(0, 0, 0)]
    dest.metadata_future.result(timeout=3)
    names = worker.transfer_metadata.layer_names
    event = Event()
    event.record()
    state.available_layers = {name: (8, event) for name in names}
    first = worker._build_layer_transfer_request("d-request", state, dest, names[0])[0]
    other_event = Event()
    state.available_layers[names[2]] = (8, other_event)
    last, last_event = worker._build_layer_transfer_request("d-request", state, dest, names[2])
    assert first is last
    assert last_event is other_event
    other_group = worker._build_layer_transfer_request("d-request", state, dest, names[1])[0]
    assert other_group.local_block_ids.tolist() == [3, 4]
    assert other_group.remote_block_ids.tolist() == [20, 21]
    assert len(dest.block_mapping_cache) == 2
    # Another destination must not reuse this peer's block IDs.
    other_dest = push_worker.RemoteReqInfo(
        dict(dest.transfer_params, block_ids=((30, 31), (40, 41))), dest.metadata_future
    )
    other_request = worker._build_layer_transfer_request("d-request", state, other_dest, names[0])[0]
    assert other_request.remote_block_ids.tolist() == [40, 41]
    assert other_request is not first
    # Token progress belongs to each layer even when its block IDs are equal.
    dest.sent_tokens[names[2]] = 1
    partial = worker._build_layer_transfer_request("d-request", state, dest, names[2])[0]
    assert partial is not first
    assert (first.start_token, partial.start_token) == (0, 1)
    assert partial.local_block_ids.tolist() == first.local_block_ids.tolist()
    assert len(dest.block_mapping_cache) == 2
    assert worker._build_layer_transfer_request("d-request", state, dest, names[2])[0] is partial
    # An older range can be rebuilt; neither replacement changes old snapshots.
    rebuilt = worker._build_layer_transfer_request("d-request", state, dest, names[0])[0]
    assert rebuilt is not first and rebuilt is not partial
    assert (rebuilt.start_token, rebuilt.end_token) == (0, 8)
    assert len(dest.block_mapping_cache) == 2
    dest.sent_tokens.clear()
    changed = replace(meta.push_send_requests["p-request"], local_block_ids=((5, 6), (3, 4)))
    meta.push_send_requests["p-request"] = changed
    worker.start_load_kv(meta)
    assert not dest.block_mapping_cache
    next_step = worker._build_layer_transfer_request("d-request", state, dest, names[0])[0]
    assert next_step is not first
    assert first.local_block_ids.tolist() == [1, 2]
    assert next_step.local_block_ids.tolist() == [5, 6]
    # Same group/spec does not imply the same physical block expansion.
    pp = remote.metadata_by_pp_rank[0]
    worker.transfer_metadata.block_size_scales[2] = pp.block_size_scales[2] = [2]
    scaled = worker._build_layer_transfer_request("d-request", state, dest, names[2])[0]
    assert scaled.local_block_ids.tolist() == [10, 11, 12, 13]
    assert scaled.remote_block_ids.tolist() == [20, 21, 22, 23]
    worker.transfer_metadata.block_size_scales[2] = pp.block_size_scales[2] = [1]
    # Effective D sharding is per layer, even within the same destination.
    dest.metadata_future = Future()
    dest.metadata_future.set_result(replace(remote, dcp_size=2))
    pp.layer_dcp_sizes[0] = 2
    pp.dcp_sharded[2] = False
    sharded = worker._build_layer_transfer_request("d-request", state, dest, names[0])[0]
    unsharded = worker._build_layer_transfer_request("d-request", state, dest, names[2])[0]
    assert sharded.local_block_ids.tolist() == [5]
    assert unsharded is next_step


@pytest.mark.parametrize("spec_type", [AttentionSpec, push_worker.SlidingWindowMLASpec, AscendSlidingWindowMLASpec])
@pytest.mark.parametrize("extra", [0, 15])
@pytest.mark.parametrize("scale", [1, 4])
@pytest.mark.parametrize("p_dcp,d_dcp", [(1, 1), (2, 4)])
@pytest.mark.parametrize("prompt,remote_end", [(96, 96), (97, 96), (97, 97)])
@pytest.mark.parametrize("prefix_hit", [False, True])
def test_swa_suffix_alignment_matches_full_tables(
    worker, scale, p_dcp, d_dcp, prompt, remote_end, prefix_hit, spec_type, extra
):
    window, kernel_size = 10, 4
    layer = "model.layers.0.attn"
    page_size = kernel_size * scale
    spec = spec_type(
        block_size=page_size,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float16,
        dcp_sharded=False,
        **({} if spec_type is AttentionSpec else {"sliding_window": 1}),
    )
    policy = SlidingWindowManager.config(sliding_window=window, extra_retained_tokens=extra)
    worker.kv_cache_config.kv_cache_groups = [
        make_group(spec, policy),
        make_group(spec, SlidingWindowManager.config(sliding_window=1)),
    ]
    worker.kv_cache_specs = [spec, spec]
    worker.tp_size = worker.dcp_size = p_dcp
    worker.transfer_metadata.layer_block_sizes[:] = [page_size]
    worker.transfer_metadata.block_size_scales[:] = [[scale]]
    remote = replace(remote_metadata(tp_size=d_dcp), dcp_size=d_dcp)
    remote.metadata_by_pp_rank[0].layer_block_sizes[:] = [page_size]
    remote.metadata_by_pp_rank[0].block_size_scales[:] = [[scale]]
    remote.metadata_by_pp_rank[0].dcp_sharded[:] = [False]
    shorter_layer = "model.layers.1.attn"
    worker.layer_name_to_spec_index[shorter_layer] = 1
    worker._layer_indices[shorter_layer] = 1
    for descriptor in (worker.transfer_metadata, remote.metadata_by_pp_rank[0]):
        descriptor.layer_names.append(shorter_layer)
        descriptor.group_indices.append(1)
        for field_name in ("layer_block_sizes", "block_size_scales", "dcp_sharded"):
            values = getattr(descriptor, field_name)
            values.append(values[0])
    future: Future[MooncakeTransferMetadataGroups] = Future()
    future.set_result(remote)
    p_full = tuple(101 + i * 7 for i in range((prompt + page_size - 1) // page_size))
    d_full = tuple(501 + i * 11 for i in range((remote_end + page_size - 1) // page_size))
    # Mirror core allocation: pages before the retained history are null.
    retained = window - 1 + extra
    p_skip = max(0, prompt - 1 - retained) // page_size
    d_skip = max(0, remote_end - retained) // page_size
    p_full = (0,) * p_skip + p_full[p_skip:]
    d_full = (0,) * d_skip + d_full[d_skip:]
    keep = (window + extra + page_size - 1) // page_size + 1
    p_tail, d_tail = p_full[-keep:], d_full[-keep:]
    computed = remote_end - 6 if prefix_hit else 0
    d_origin = max(d_skip, computed // page_size)
    meta = source_meta(prompt=prompt).push_send_requests["p-request"]
    event = Event()
    event.record()
    kernel_indices = range(d_origin * scale, min(len(p_full), len(d_full)) * scale)
    expected_local = [p_full[i // scale] * scale + i % scale for i in kernel_indices]
    expected_remote = [d_full[i // scale] * scale + i % scale for i in kernel_indices]
    # Scheduler suffixes can retain null/cache-hit pages; the worker skips them.
    for p_blocks, d_blocks in ((p_full, d_full), (p_tail, d_full), (p_full, d_tail), (p_tail, d_tail)):
        state = push_worker.SendReqInfo(
            "p-request",
            metadata=replace(meta, local_block_ids=(p_blocks, p_blocks)),
            available_layers={layer: (prompt, event)},
        )
        destination = push_worker.RemoteReqInfo(
            dict(
                block_ids=(d_blocks, d_blocks),
                consumer_rank=(0, 0, 0),
                num_computed_tokens=computed,
                num_external_tokens=remote_end - computed,
            ),
            future,
        )
        request, _ = worker._build_layer_transfer_request("d-request", state, destination, layer)
        assert request.local_block_ids.tolist() == expected_local
        assert request.remote_block_ids.tolist() == expected_remote
        assert (request.start_token, request.end_token) == (computed, remote_end)
        assert not request.local_block_ids.flags.writeable
        assert worker._build_layer_transfer_request("d-request", state, destination, layer)[0] is request

    # Identical layouts in distinct groups must use their own SWA windows.
    state.available_layers[shorter_layer] = (prompt, event)
    shorter = worker._build_layer_transfer_request("d-request", state, destination, shorter_layer)[0]
    assert shorter is not request
    assert len(shorter.local_block_ids) < len(request.local_block_ids)

    if isinstance(spec, push_worker.SlidingWindowMLASpec):
        # MLA transfers the complete latent page, independent of TP head slicing.
        partition = worker._get_transfer_partitions(remote, (0, 0, 0))[layer]
        assert partition == (0, 0, 1)
        batch = push_worker.LayerTransferBatch(layer, (0, 0, 0), remote, (request,), event, partition)
        assert worker._execute_layer_transfer(batch) is None
        worker.engine.batch_transfer_sync_write.assert_called_once_with(
            "127.0.0.1:2",
            [1000 + block * 32 for block in expected_local[::scale]],
            [10000 + block * 32 for block in expected_remote[::scale]],
            [32 * scale] * (len(expected_local) // scale),
        )


def test_swa_push_with_unequal_logical_pages(worker):
    layer = "model.layers.0.attn"
    worker.kv_cache_specs = [make_attention_spec(8)]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(
        worker.kv_cache_specs[0], SlidingWindowManager.config(sliding_window=64)
    )
    worker.transfer_metadata.layer_block_sizes[:] = [8]
    worker.transfer_metadata.block_size_scales[:] = [[2]]
    remote = remote_metadata()
    remote.metadata_by_pp_rank[0].layer_block_sizes[:] = [16]
    remote.metadata_by_pp_rank[0].block_size_scales[:] = [[4]]
    state = push_worker.SendReqInfo(
        "p-request",
        metadata=replace(source_meta(prompt=43).push_send_requests["p-request"], local_block_ids=((11, 0, 17, 23),)),
        available_layers={layer: (43, Event())},
    )
    destination = push_worker.RemoteReqInfo(
        dict(block_ids=((7, 13),), consumer_rank=(0, 0, 0), num_computed_tokens=21, num_external_tokens=22),
        metadata_future=None,
    )

    request, _ = worker._build_layer_transfer_request("d-request", state, destination, layer, remote)

    # Tokens [21, 43) span kernel blocks 5 through 10. P's null page removes blocks 6 and 7.
    assert list(zip(request.local_block_ids.tolist(), request.remote_block_ids.tolist(), strict=True)) == [
        (23, 29),
        (34, 52),
        (35, 53),
        (46, 54),
    ]


@pytest.mark.parametrize(
    "p_page,d_page,p_scale,d_scale,error",
    [
        (8, 16, 2, 2, "same P/D kernel block size"),
        (8, 8, 2, 1, "equal P/D kernel block sizes"),
    ],
)
def test_swa_rejects_incompatible_layout(worker, p_page, d_page, p_scale, d_scale, error):
    layer = "model.layers.0.attn"
    worker.kv_cache_specs = [make_attention_spec(p_page)]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(
        worker.kv_cache_specs[0], SlidingWindowManager.config(sliding_window=4)
    )
    worker.transfer_metadata.layer_block_sizes[:] = [p_page]
    worker.transfer_metadata.block_size_scales[:] = [[p_scale]]
    remote = remote_metadata()
    remote.metadata_by_pp_rank[0].layer_block_sizes[:] = [d_page]
    remote.metadata_by_pp_rank[0].block_size_scales[:] = [[d_scale]]
    future: Future[MooncakeTransferMetadataGroups] = Future()
    future.set_result(remote)
    state = push_worker.SendReqInfo(
        "p-request",
        metadata=source_meta().push_send_requests["p-request"],
        available_layers={layer: (8, Event())},
    )
    destination = push_worker.RemoteReqInfo(
        dict(block_ids=((10, 11),), consumer_rank=(0, 0, 0), num_computed_tokens=0, num_external_tokens=8),
        future,
    )
    with pytest.raises(ValueError, match=error):
        worker._build_layer_transfer_request("d-request", state, destination, layer)


@pytest.mark.parametrize("computed,prefill_start", [(0, 8), (12, 12)])
def test_swa_push_streams_backed_windows_before_source_retirement(worker, computed, prefill_start):
    spec = make_attention_spec(4)
    worker.kv_cache_specs = [spec]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(spec, SlidingWindowManager.config(sliding_window=4))
    params = target_params()
    params.update(
        remote_block_ids=[[0, 0, 12, 13, 14, 15]],
        remote_num_computed_tokens=computed,
        remote_num_external_tokens=21 - computed,
        retained_window_groups=(0,),
        retained_window_start=prefill_start,
    )

    first = MooncakeConnectorMetadata()
    first.add_new_push_send_req("p-request", ([0, 0, 3, 4],), 21, prefill_start, 16 - prefill_start, params)
    worker.start_load_kv(first)
    worker.wait_for_save()
    wait_for_writes(worker)
    assert not worker._send_done.called
    first_page = prefill_start // 4
    # Push coalesces consecutive pages into a single write.
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == (
        [1000 + (first_page + 1) * 32],
        [10000 + (first_page + 10) * 32],
        [(4 - first_page) * 32],
    )

    final = MooncakeConnectorMetadata()
    # The earlier source pages have now been reclaimed. Only 4 and 5 are live.
    final.add_new_push_send_req("p-request", ([0, 0, 0, 0, 5, 6],), 21, 16, 5, params)
    worker.start_load_kv(final)
    worker.wait_for_save()
    wait_for_completions(worker)
    assert worker.engine.batch_transfer_sync_write.call_args.args[1:] == ([1160], [10448], [64])


@pytest.mark.parametrize("origin", ["local", "pool", "missing"])
def test_push_reuses_checkpoint_page_and_skips_unrequested_window(worker, origin):
    spec = make_attention_spec(4)
    worker.kv_cache_specs = [spec]
    worker.kv_cache_config.kv_cache_groups[0] = make_group(spec, SlidingWindowManager.config(sliding_window=4))
    # P resumes at 12. Its cached page 2 backs the checkpoint. D only
    # requests this page and the two live pages around position 21.
    params = target_params()
    params.update(
        remote_block_ids=[[0, 0, 12, 0, 14, 15]],
        remote_num_computed_tokens=0,
        remote_num_external_tokens=21,
        retained_window_groups=(0,),
        retained_window_start=12,
    )
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req(
        "p-request",
        ([0, 0, 0 if origin == "missing" else 3, 0, 5, 6],),
        21,
        12,
        9,
        params,
        num_external_tokens=12 if origin == "pool" else 0,
    )
    worker.start_load_kv(meta)
    worker.wait_for_save()
    wait_for_completions(worker)
    done, error = worker._send_done.call_args.args
    if origin == "missing":
        assert "not resident" in error
        return
    assert error is None and done["retained_window_start"] == 12
    # A local prefix can be sent before the live pages become ready.
    # Check every write across batches, including duplicates and unexpected pages.
    writes = [
        span
        for call in worker.engine.batch_transfer_sync_write.call_args_list
        for span in zip(*call.args[1:], strict=True)
    ]
    assert sorted(writes) == [(1096, 10384, 32), (1160, 10448, 64)]
