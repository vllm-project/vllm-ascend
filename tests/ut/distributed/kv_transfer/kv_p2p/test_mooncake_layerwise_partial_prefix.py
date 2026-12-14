# SPDX-License-Identifier: Apache-2.0
"""Partial prefix transfers through the V1 scheduler, planner and sender."""

import queue
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from tests.ut.distributed.kv_transfer.kv_p2p.test_mooncake_layerwise_metaserver_failures import make_scheduler_worker
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec as MambaSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheSendingLayerThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


def _producer(rank, *, tp=1, pcp=1, dcp=1, heads=1, layers=None):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True))
    worker.tp_size, worker.pcp_size, worker.dcp_size = tp, pcp, dcp
    worker.tp_rank, worker.pcp_rank, worker.dcp_rank = rank % tp, rank // tp, rank % dcp
    worker.pd_head_ratio = 1
    worker.total_num_kv_heads, worker.use_mla = heads, heads == 1
    if layers is None:
        layers = {"kv": FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16)}
    worker.kv_cache_specs = list(layers.values())
    worker.block_size = [spec.block_size for spec in worker.kv_cache_specs]
    worker.kernel_block_size_scale = [1] * len(layers)
    worker.total_layers = worker.num_kv_cache_groups = len(layers)
    worker.index_to_name = {i: [name] for i, name in enumerate(layers)}
    worker.layer_metadata = {name: LayerMetadata([i], [1000], [128], [1]) for i, name in enumerate(layers)}
    worker.sparse_sfa_c8_layers = set()
    return worker


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
def test_decoder_adopts_shared_prefix_before_computed_tokens_are_published(deferred, hybrid):
    scheduler, _, _, req, client = make_scheduler_worker(None, allocate=False)
    with closing(client):
        scheduler.need_truncate = hybrid
        req.prompt_token_ids = list(range(257 if hybrid else 256))
        original = req.kv_transfer_params
        # A fresh lookup after a failed admission must supersede the old one.
        assert scheduler.get_num_new_matched_tokens(req, 0) == (256, True)
        count, load = scheduler.get_num_new_matched_tokens(req, 128)
        assert (count, load, req.num_computed_tokens) == (128, True, 0)
        shared = KVCacheBlock(7)
        shared.ref_cnt = 2
        if deferred:
            req.num_computed_tokens = 256
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([shared, KVCacheBlock(8)],)), count)
        assert original["do_remote_prefill"]
        message = scheduler.executor.kwargs["message"]
        assert message["remote_cached_tokens"] == 128
        assert message["remote_block_ids"] == ([7, 8],)

    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "req",
        [[20, 21]],
        message,
        chunk_finish=True,
        prompt_len=256,
        local_computed_tokens=256,
        remote_cache_tokens=message["remote_cached_tokens"],
    )
    worker = _producer(0)
    worker.prepare_layerwise_step(metadata)
    planned = worker._layerwise_step_plan.requests["req"]
    assert planned.local_block_ids == [[21]]
    assert planned.remote_block_ids == [[8]]


@pytest.mark.parametrize("hybrid", [False, True])
def test_embedding_only_request_uses_embedding_length_for_remote_suffix(hybrid):
    scheduler, _, _, template, client = make_scheduler_worker(None, allocate=False)
    with closing(client):
        scheduler.need_truncate = hybrid
        req = Request(
            template.request_id,
            None,
            SamplingParams(max_tokens=1),
            None,
            prompt_embeds=torch.zeros(257 if hybrid else 256, 8),
            block_hashes=[],
        )
        req.kv_transfer_params = template.kv_transfer_params
        count, load = scheduler.get_num_new_matched_tokens(req, 128)
        assert (count, load) == (128, True)
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(7), KVCacheBlock(8)],)), count)
        message = scheduler.executor.kwargs["message"]
        assert message["remote_cached_tokens"] == 128
        assert message["remote_block_ids"] == ([7, 8],)


def test_warm_hybrid_producer_reserves_forward_token_before_cache_lookup():
    scheduler, _, _, _, client = make_scheduler_worker(None, allocate=False)
    client.close()
    attention = _producer(0).kv_cache_specs[0]
    state = MambaSpec(
        block_size=128,
        shapes=((2, 3), (2, 2)),
        dtypes=(torch.float32, torch.float32),
        mamba_cache_mode="align",
        page_size_padded=attention.page_size_bytes,
    )
    groups = [KVCacheGroupSpec(["kv"], attention), KVCacheGroupSpec(["state"], state)]
    config = KVCacheConfig(128, [], groups, hash_block_size=128)
    scheduler.need_truncate = True
    scheduler.kv_cache_config = config
    scheduler.vllm_config.num_hash_lookahead_tokens = 0
    facade = object.__new__(MooncakeLayerwiseConnector)
    facade.connector_scheduler = scheduler
    upstream = object.__new__(Scheduler)
    upstream.connector = facade
    cache = upstream.kv_cache_manager = KVCacheManager(config, 1024, 128, 128)
    hashes = [bytes(32)]
    warm = Request("warm", list(range(128)), SamplingParams(max_tokens=1), None, block_hashes=hashes)
    cache.allocate_slots(warm, 128)
    cache.cache_blocks(warm, 128)
    cache.free(warm)
    cache.new_step_starts()
    req = Request("producer", list(range(129)), SamplingParams(max_tokens=1), None, block_hashes=hashes.copy())
    req.kv_transfer_params = {"do_remote_decode": True}
    assert upstream._get_local_prefix_cache_hit(req)[1] == 128
    facade.on_new_request(req)
    local = upstream._get_local_prefix_cache_hit(req)[1]
    assert facade.get_num_new_matched_tokens(req, local) == (0, False)
    assert req.num_tokens == 128 and local < req.num_tokens
    assert req.block_hashes == hashes


def _chunk(local, remote, *, hit, prompt, end=None, previous=0, dcp=1, tp=1, remote_size=128):
    if end is None:
        end = prompt
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "req",
        [local],
        dict(
            remote_host="D",
            remote_port=30000,
            remote_tp_size=tp,
            remote_dcp_size=dcp,
            remote_pcp_size=1,
            remote_block_size=[remote_size],
            remote_block_ids=[remote],
        ),
        chunk_finish=end == prompt,
        prompt_len=prompt,
        local_computed_tokens=end,
        local_transed_tokens=previous,
        remote_cache_tokens=hit,
    )
    return metadata


def _send_chunk(worker, thread, metadata):
    worker.kv_send_layer_thread = thread
    worker.prepare_layerwise_step(metadata)
    plan = worker._layerwise_step_plan
    if plan.requests:
        controller = worker._layerwise_step_controller
        controller._cache_write_events = [MagicMock() for _ in range(worker.total_layers)]
        controller.update_decoder_info = lambda req_id, req_meta: req_meta
        controller._mark_layer_reuse_pending = MagicMock()
        for name in worker.layer_metadata:
            controller.save_layer(name, [], None, plan)
            thread._handle_request(thread.send_queue.get_nowait())
    return plan.requests.get("req")


def _sender(worker):
    thread = object.__new__(KVCacheSendingLayerThread)
    thread.total_layers = worker.total_layers
    thread.kv_cache_specs = worker.kv_cache_specs
    thread.pd_head_ratio = worker.pd_head_ratio
    thread.layer_metadata = worker.layer_metadata
    thread.send_queue = queue.Queue()
    thread.failed_reqs = set()
    thread.reuse_completion_callback = None
    thread.callback_func = MagicMock()
    thread._transfer_kv_cache = MagicMock(return_value=None)
    return thread


@pytest.mark.parametrize("kernel_scale,padding", [(1, 0), (1, 64), (2, 0), (2, 64)])
def test_suffix_subblocks_respect_decoder_kernel_layout(kernel_scale, padding):
    worker = _producer(0)
    # Each D page represents two P blocks. Page 7 is a shared prefix;
    # pages 8 and 10 are writable. Padding separates physical blocks.
    metadata = _chunk([1, 2, 3, 4, 5, 6], [7, 8, 10], hit=256, prompt=768, remote_size=256)
    worker.prepare_layerwise_step(metadata)
    plan = worker._layerwise_step_plan.requests["req"]
    block_len = 256 // kernel_scale
    stride = block_len + padding
    plan.remote_layer_metadata = {"kv": LayerMetadata([0], [0], [block_len], [kernel_scale], [stride])}
    sender = _sender(worker)
    src, dst, lengths = sender.get_transfer_meta(SendTask(), "req", plan, "kv", 0)

    def byte_positions(addresses):
        return [pos for start, size in zip(addresses, lengths, strict=True) for pos in range(start, start + size)]

    assert byte_positions(src) == list(range(1000 + 3 * 128, 1000 + 7 * 128))
    assert byte_positions(dst) == [
        (page * kernel_scale + slot) * stride + offset
        for page in (8, 10)
        for slot in range(kernel_scale)
        for offset in range(block_len)
    ]


@pytest.mark.parametrize("remote_size", [128, 256])
def test_sliding_window_never_targets_decoder_null_page(remote_size):
    spec = SlidingWindowSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16, sliding_window=256)
    worker = _producer(0, layers={"kv": spec})
    remote = [0, 0, 0, 6, 7] if remote_size == 128 else [0, 6, 7]
    metadata = _chunk([6, 7, 8, 9, 10], remote, hit=0, prompt=640, remote_size=remote_size)
    worker.prepare_layerwise_step(metadata)
    plan = worker._layerwise_step_plan.requests["req"]
    assert plan.remote_block_ids == ([[6, 7]] if remote_size == 128 else [[12, 13, 14]])
    assert plan.local_block_ids == ([[9, 10]] if remote_size == 128 else [[8, 9, 10]])
    assert plan.trans_count == [1] and plan.chunk_finish


def test_pcp_counts_only_suffix_writers_and_drains_prior_chunk_failure():
    # P0 owns the shared prefix. P1 and P2 write in separate chunks,
    # and P3 has no block. All P replicas have the full local table.
    first = _chunk([10, 11], [7, 8, 9], hit=128, end=256, prompt=257)
    final = _chunk([10, 11, 12], [7, 8, 9], hit=128, prompt=257, previous=256)
    for rank in range(4):
        worker = _producer(rank, pcp=4, heads=8)
        thread = _sender(worker)
        thread._transfer_kv_cache.side_effect = RuntimeError("first chunk failed")
        prior = _send_chunk(worker, thread, first)
        thread.callback_func.assert_not_called()
        thread._transfer_kv_cache.side_effect = None
        last = _send_chunk(worker, thread, final)
        if rank in (0, 3):
            assert prior is last is None
            thread.callback_func.assert_not_called()
            continue
        if rank == 1:
            assert prior.local_block_ids == [[11]] and prior.remote_block_ids == [[8]]
            assert last.local_block_ids == last.remote_block_ids == [[]]
        else:
            assert prior is None
            assert last.local_block_ids == [[12]] and last.remote_block_ids == [[9]]
        assert last.trans_count == [2]
        thread.callback_func.assert_called_once_with("req", last, 0, trans_flag=rank == 2)
        assert not thread.failed_reqs


@pytest.mark.parametrize("end,hybrid", [(None, False), (0, True), (64, False), (256, False), (256, True)])
def test_cancelled_prefill_reports_all_final_writers_without_another_forward(end, hybrid, monkeypatch):
    # Rank 1 writes the first uncached page. Rank 2 has no work until
    # the missing last chunk. A shorter first chunk uses no rank at all.
    if end is None:
        monkeypatch.setenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "1")
    scheduler, decoder, receiver, receive, client = make_scheduler_worker(None, allocate=False)
    client.close()
    groups = 2 if hybrid else 1
    scheduler.block_size = [128] * groups
    receive.prompt_token_ids = list(range(257))
    suffix, _ = scheduler.get_num_new_matched_tokens(receive, 128)
    targets = KVCacheBlocks(tuple([KVCacheBlock(7), KVCacheBlock(8), KVCacheBlock(9)] for _ in range(groups)))
    scheduler.update_state_after_alloc(receive, targets, suffix)
    decoder.start_load_kv(scheduler.build_connector_meta(SchedulerOutput.make_empty()))
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    params = scheduler.executor.kwargs["message"]
    req = SimpleNamespace(request_id="req", all_token_ids=receive.prompt_token_ids, kv_transfer_params=params)
    blocks = KVCacheBlocks(tuple([KVCacheBlock(10), KVCacheBlock(11)] for _ in range(groups)))
    scheduler.on_new_request(req)
    output = SchedulerOutput.make_empty()
    # Cancel in the admission queue, after allocation or after a partial forward.
    if end is not None:
        scheduler.update_state_after_alloc(req, blocks, 0)
    if end:
        output.num_scheduled_tokens["req"] = end
    first = scheduler.build_connector_meta(output)
    if end == 256 and not hybrid:
        # Preemption followed by a sibling connector's async pool hit:
        # cancellation can precede the first forward with the new blocks.
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(12)],)), 0)
    scheduler.request_finished(req, [])
    generations = [params["remote_request_id"]]
    if end is None:
        # P can queue and cancel another generation under the same ID before
        # any worker gets the first cancellation.
        next_params = dict(params, remote_request_id="next")
        next_req = SimpleNamespace(request_id="req", all_token_ids=req.all_token_ids, kv_transfer_params=next_params)
        scheduler.on_new_request(next_req)
        scheduler.request_finished(next_req, [])
        generations.append("next")
    output = SchedulerOutput.make_empty()
    output.finished_req_ids.add("req")
    retired = scheduler.build_connector_meta(output)
    scheduler.request_finished_all_groups(req, ())
    assert not retired.requests and not scheduler.build_connector_meta(output).cancelled_sends
    if end:
        assert not first.requests["req"].chunk_finish
    else:
        assert not first.requests
    layers = {"kv": _producer(0).kv_cache_specs[0]}
    if hybrid:
        layers["state"] = MambaSpec(block_size=128, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))
    for rank in range(4):
        worker = _producer(rank, pcp=4, heads=8, layers=layers)
        thread = _sender(worker)
        thread.raise_if_stopped = MagicMock()
        prior = _send_chunk(worker, thread, first)
        assert bool(prior) == (end == 256 and rank == 1)
        worker.send_done_send_signal = MagicMock()
        worker.prepare_layerwise_step(retired)
        if not hybrid and rank not in (1, 2):
            worker.send_done_send_signal.assert_not_called()
            continue
        notifications = worker.send_done_send_signal.call_args_list
        assert [call.args[1].remote_request_id for call in notifications] == generations
        assert all(call.args[0] == "req" and not call.kwargs["trans_flag"] for call in notifications)
        _, route, group = notifications[0].args
        assert route.remote_port == 30000 and not any(route.local_block_ids) and not any(route.remote_block_ids)
        receiver.update_failed_task(
            (route.remote_external_request_id, route.remote_request_id), route.trans_count[group], f"P{rank}"
        )
        result = decoder.get_transfer_results()
        expected = {receive.request_id} if rank == (3 if hybrid else 2) else set()
        assert result.finished_recving == result.failed_recving == expected


@pytest.mark.parametrize("case", ["unregistered", "local", "virtual", "completed"])
def test_finish_without_pending_send_does_not_report_failure(case):
    scheduler, _, _, _, client = make_scheduler_worker(None)
    client.close()
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    params = scheduler.executor.kwargs["message"]
    req = SimpleNamespace(request_id="req", all_token_ids=list(range(128)), kv_transfer_params=params)
    if case == "local":
        req.kv_transfer_params = None
    elif case == "virtual":
        params["do_virtual"] = True
    if case != "unregistered":
        scheduler.on_new_request(req)
    if case == "completed":
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(10)],)), 0)
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens["req"] = 128
        assert scheduler.build_connector_meta(output).requests["req"].chunk_finish
    scheduler.request_finished(req, [])
    assert not scheduler.build_connector_meta(SchedulerOutput.make_empty()).cancelled_sends


@pytest.mark.parametrize("sizes", [(128, 256), (256, 128)])
@pytest.mark.parametrize("pcp,hit,prompt", [(2, 0, 192), (4, 256, 384)])
def test_mixed_page_sizes_have_one_completion_count_across_groups(sizes, pcp, hit, prompt):
    # Without a hit the 256-token group needs only rank 0. A 256-token
    # hit shifts the two groups' next writers to different PCP ranks.
    tables = {128: [1, 2, 3], 256: [4, 5]}
    metadata = _chunk([], [], hit=hit, prompt=prompt)
    req = metadata.requests["req"]
    req.local_block_ids = [tables[size][: (prompt + size - 1) // size] for size in sizes]
    req.remote_block_ids = req.local_block_ids
    req.remote_block_size = list(sizes)
    writes: dict[int, list[int]] = {128: [], 256: []}
    for rank in range(pcp):
        layers = {
            name: FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=32768 // size, dtype=torch.float16)
            for name, size in zip(("a", "b"), sizes, strict=True)
        }
        worker = _producer(rank, pcp=pcp, heads=8, layers=layers)
        thread = _sender(worker)
        _send_chunk(worker, thread, metadata)
        thread.callback_func.assert_called_once()
        _, plan, group = thread.callback_func.call_args.args
        assert plan.trans_count[group] == pcp
        for size, blocks in zip(sizes, plan.remote_block_ids, strict=True):
            writes[size].extend(blocks)
    assert writes == ({128: [1, 2], 256: [4]} if not hit else {128: [3], 256: [5]})


def test_idle_decoder_dcp_rank_receives_completion_without_block_access():
    metadata = _chunk([10, 11], [7, 8], hit=256, prompt=257, dcp=2, tp=2)
    for rank in range(2):
        worker = _producer(rank, tp=2, dcp=2)
        thread = _sender(worker)
        planned = _send_chunk(worker, thread, metadata)
        assert planned.remote_port == 30000 + rank
        assert planned.local_block_ids == ([[11]] if rank == 0 else [[]])
        assert planned.remote_block_ids == ([[8]] if rank == 0 else [[]])
        assert planned.trans_count == [1]
        thread.callback_func.assert_called_once_with("req", planned, 0, trans_flag=True)


@pytest.mark.parametrize("quant", ["enable_c8_quant", "enable_kv_quant"])
def test_idle_quantized_group_only_signals_completion(quant):
    # This PCP rank wrote the preceding chunk. Its final task has no
    # blocks to gather or reshard, but still owes a terminal notification.
    metadata = _chunk([10, 11, 12], [7, 8, 9], hit=128, prompt=257, previous=256)
    worker = _producer(2, pcp=4, tp=2, heads=8)
    worker.pd_head_ratio = 2
    worker.attn_resharding_group_idx = {0}
    worker.k_buffer = SimpleNamespace(device="cpu")
    worker.vllm_config.quant_config = SimpleNamespace(c8_quant_layers={0}, kvcache_quant_layers={0})
    setattr(worker, quant, True)
    thread = _sender(worker)
    planned = _send_chunk(worker, thread, metadata)
    assert planned.local_block_ids == [[]]
    thread.callback_func.assert_called_once_with("req", planned, 0, trans_flag=True)


def test_chunk_reordering_keeps_the_same_head_replica_per_destination():
    chunks = [
        _chunk([10, 11], [7, 8, 9], hit=128, end=256, prompt=384, tp=4),
        _chunk([10, 11, 12], [7, 8, 9], hit=128, prompt=384, previous=256, tp=4),
    ]
    replicas = []
    for position, chunk in enumerate(chunks):
        writers = {}
        for rank in range(8):
            worker = _producer(rank, tp=8, heads=2)
            route = worker._get_kv_split_metadata(chunk.requests["req"], position, "req", 0)
            if route:
                assert list(route) == [("D", 30000 + rank // 2)]
                assert next(iter(route.values()))["remote_block_ids"] == [8 + position]
                writers[rank] = rank // 2
        assert sorted(writers.values()) == [0, 1, 2, 3]
        replicas.append(writers)
    assert replicas[0] == replicas[1]


@pytest.mark.parametrize("dcp,rank_order", [(2, [0, 0, 1, 1]), (4, [0, 2, 1, 3]), (4, [0, 1, 2, 3])])
def test_stacked_mla_uses_runtime_dcp_order_without_double_counting_pcp(dcp, rank_order):
    # Physical TP2 x PCP2. DCP2 spans PCP. DCP4 spans all workers,
    # ordered PCP-first on the pinned upstream or by global rank on 0.34.
    local = [10, 11, 12] if dcp == 2 else [10, 11]
    metadata = _chunk(local, [7, 8, 9], hit=256, prompt=513, dcp=2, tp=2)
    writes = []
    senders = [0, 0]
    for rank, dcp_rank in enumerate(rank_order):
        worker = _producer(rank, tp=2, pcp=2, dcp=dcp)
        worker.dcp_rank = dcp_rank
        thread = _sender(worker)
        planned = _send_chunk(worker, thread, metadata)
        if planned is None:
            thread.callback_func.assert_not_called()
            continue
        target = dcp_rank % 2
        assert planned.remote_port == 30000 + target
        thread.callback_func.assert_called_once_with("req", planned, 0, trans_flag=True)
        assert planned.trans_count == [2 if dcp == 4 and target == 0 else 1]
        senders[target] += 1
        for src, dst in zip(planned.local_block_ids[0], planned.remote_block_ids[0], strict=True):
            logical = 2 * (dst - 7) + target
            assert logical % dcp == dcp_rank
            assert src == local[logical // dcp]
            writes.append(logical)
    assert sorted(writes) == [2, 3, 4]
    assert senders == ([1, 1] if dcp == 2 else [2, 1])


def test_prompt_scoring_never_requests_remote_prefill():
    # A recompute scheduler can consult the connector without filtering
    # external KV reads. The producer cannot serve scored rows from cache.
    scheduler, _, _, template, client = make_scheduler_worker(None, allocate=False)
    with closing(client):
        req = Request(
            "scored", list(range(128)), SamplingParams(max_tokens=1, prompt_logprobs=1), None, block_hashes=[]
        )
        req.kv_transfer_params = template.kv_transfer_params
        assert req.skip_reading_external_kv
        assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(7)],)), 0)
        assert not scheduler._reqs_need_recv and not scheduler._metaserver_futures
        assert template.kv_transfer_params["do_remote_prefill"]
