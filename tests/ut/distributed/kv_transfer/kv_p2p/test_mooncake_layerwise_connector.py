# SPDX-License-Identifier: Apache-2.0
"""CPU transfers, scheduling and cache registration for the V1 layerwise connector."""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from itertools import chain
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
import zmq
from vllm.config.kv_transfer import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request
from vllm.v1.worker.gpu import kv_connector

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import (
    copy_transfer_bytes,
    make_blocks,
    make_decoder_scheduler,
    make_facade,
    make_receive_request,
    make_worker,
    run_receiver,
    tensor_metadata,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
    GET_META_MSG,
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
    KVConnectorRole,
    LayerMetadata,
    MLAAttentionSpec,
    MooncakeAgentMetadata,
    MooncakeLayerwiseConnector,
    MooncakeLayerwiseConnectorMetadata,
    MooncakeLayerwiseConnectorWorker,
    SendTask,
    UniformTypeKVCacheSpecs,
    ensure_zmq_recv,
    group_concurrent_contiguous,
    group_contiguous_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads, worker

MAIN = "model.layers.0.self_attn.attn"
INDEXER = "model.layers.0.self_attn.indexer.k_cache"


def _config(*, producer=True):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=True, get_num_layers=lambda _: 1, hf_text_config=SimpleNamespace(model_type="default")
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_rank=0,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeLayerwiseConnector", kv_role="kv_producer" if producer else "kv_consumer"
        ),
        quant_config=None,
    )


def _cache_config(*groups, spec=None):
    spec = spec or FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32)
    return KVCacheConfig(10, [], [KVCacheGroupSpec(names, spec) for names in groups])


def _metadata(local, remote, *, tp=1, dcp=1, tokens=16):
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "req",
        [local],
        dict(
            remote_block_ids=[remote],
            remote_block_size=[16],
            remote_host="127.0.0.1",
            remote_port=7000,
            remote_te_rpc_port=6000,
            remote_tp_size=tp,
            remote_dcp_size=dcp,
            remote_pcp_size=1,
        ),
        prompt_len=tokens,
        local_computed_tokens=tokens,
        chunk_finish=True,
    )
    return metadata


class TestKVCacheSendingLayerThread(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.batch_transfer_sync_write.return_value = 0
        config = _cache_config([MAIN])
        self.thread = KVCacheSendingLayerThread(
            engine=self.engine,
            vllm_config=_config(),
            kv_cache_config=config,
            kv_cache_specs=[config.kv_cache_groups[0].kv_cache_spec],
            attn_resharding_group_idx=set(),
            total_layers=1,
            ready_event=threading.Event(),
            tp_size=1,
            tp_rank=0,
            pd_head_ratio=1,
            num_head_replica=1,
            layer_metadata={MAIN: LayerMetadata([0, 0], [1000, 2000], [64, 64], [1, 1])},
            use_mla=True,
            use_attn_mamba_hybrid=False,
            k_buffer=None,
            v_buffer=None,
            enable_kv_quant=False,
            enable_c8_quant=False,
            resharding_stream=Mock(),
            callback_func=Mock(),
        )
        self.req = _metadata([5, 6], [10, 11]).requests["req"]
        self.req.remote_layer_metadata = {MAIN: LayerMetadata([0, 0], [4000, 5000], [64, 64], [1, 1])}
        self.task = SendTask(send_request={"req": self.req}, wait_event=Mock(), layer_name=MAIN)

    def test_transfer_preserves_interleaved_kv_blocks_and_unselected_memory(self):
        def layout(tensor, interleaved):
            if interleaved:
                return tensor.view(8, 2, 4, 1, 2).transpose(0, 1)
            return tensor.view(2, 8, 4, 1, 2)

        req = self.req
        req.local_block_ids = [[1, 2, 4]]
        req.remote_block_ids = [[2, 3, 5]]
        for src_interleaved, dst_interleaved in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(source=src_interleaved, destination=dst_interleaved):
                source = layout(torch.arange(2 * 8 * 4 * 2, dtype=torch.float32), src_interleaved)
                destination = layout(torch.full((source.numel(),), -1, dtype=source.dtype), dst_interleaved)
                self.thread.layer_metadata = {MAIN: tensor_metadata(source)}
                req.remote_layer_metadata = {MAIN: tensor_metadata(destination)}
                # Older peers omit stride and are supported for contiguous layouts.
                if not dst_interleaved:
                    req.remote_layer_metadata[MAIN].block_stride = []
                descriptors = self.thread.get_transfer_meta(self.task, "req", req, MAIN, 0)
                copy_transfer_bytes(descriptors, [source], [destination])
                torch.testing.assert_close(destination[:, [2, 3, 5]], source[:, [1, 2, 4]])
                assert torch.all(destination[:, [0, 1, 4, 6, 7]] == -1)

    def test_staging_preserves_unselected_heads_and_padding(self):
        # Two P blocks target strided K/V pages. Only the second head is ours when resharding.
        for quantized in (False, True):
            with self.subTest(quantized=quantized), patch.object(threads, "npu_stream_switch", nullcontext):
                self.engine.reset_mock()
                self.task = SendTask(
                    send_request={"req": self.req}, layer_name=MAIN, group_rearrange_block_ids=[[5, 6]]
                )
                key = torch.arange(64, dtype=torch.int8).view(2, 32)
                value = torch.arange(128 if quantized else 64, dtype=torch.int8).view(2, -1) + 1
                destination = torch.full((8, 2, 64), -1, dtype=torch.int8)
                self.req.remote_block_ids = [[1, 2]] if quantized else [[1, 4]]
                remote = tensor_metadata(destination.transpose(0, 1))
                self.req.remote_layer_metadata = {MAIN: remote}
                self.thread.k_buffer = torch.empty_like(key)
                self.thread.v_buffer = torch.empty_like(value)
                self.thread.pd_head_ratio = 1 if quantized else 2
                self.thread.tp_rank = 1
                self.thread.enable_kv_quant = quantized
                expected = torch.full_like(destination, -1)
                if quantized:
                    self.thread.layer_metadata[MAIN].block_len = [64, 64]
                    remote.block_len = [32, 64]
                    self.task.k_quant_cache, self.task.v_quant_cache = key, value
                    expected[1:3, 0, :32], expected[1:3, 1] = key, value
                else:
                    self.thread.layer_metadata[MAIN].block_len = [32, 32]
                    self.task.k_cache, self.task.v_cache = key, value
                    expected[[1, 4], 0, 32:] = key
                    expected[[1, 4], 1, 32:] = value
                self.thread._transfer_kv_cache(self.task)
                self.engine.batch_transfer_sync_write.assert_called_once()
                session, src, dst, lengths = self.engine.batch_transfer_sync_write.call_args.args
                self.assertEqual(session, "127.0.0.1:6000")
                copy_transfer_bytes((src, dst, lengths), [self.thread.k_buffer, self.thread.v_buffer], [destination])
                torch.testing.assert_close(destination, expected)

    def test_transfer_merges_main_and_indexer_components(self):
        self.thread.layer_metadata[INDEXER] = LayerMetadata([0, 0], [3000, 3500], [32, 4], [1, 1])
        self.req.remote_layer_metadata[INDEXER] = LayerMetadata([0, 0], [6000, 6500], [32, 4], [1, 1])
        self.task.layer_names = [MAIN, INDEXER]
        self.thread._transfer_kv_cache(self.task)

        self.engine.batch_transfer_sync_write.assert_called_once_with(
            "127.0.0.1:6000",
            [1000 + 5 * 64, 2000 + 5 * 64, 3000 + 5 * 32, 3500 + 5 * 4],
            [4000 + 10 * 64, 5000 + 10 * 64, 6000 + 10 * 32, 6500 + 10 * 4],
            [2 * 64, 2 * 64, 2 * 32, 2 * 4],
        )

        # A quantized main component must not redirect the indexer to the staging buffer.
        self.thread.enable_kv_quant = True
        self.task.k_quant_cache = torch.empty(1)
        self.assertEqual(
            self.thread.get_transfer_meta(self.task, "req", self.req, INDEXER, 0), ([3160, 3520], [6320, 6540], [64, 8])
        )

    def test_sparse_sfa_c8_transfers_packed_main_indexer_and_scale_bytes(self):
        # Opaque packed bytes include NoPE, RoPE and dynamic scales. FP8
        # payloads may include NaNs, so compare bytes instead of float values.
        main = torch.randint(0, 256, (6, 16, 1, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
        indexer = torch.randint(0, 256, (6, 16, 1, 128), dtype=torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.randn(6, 16, 1, 1, dtype=torch.float32)
        sources = {MAIN: (main,), INDEXER: (indexer, scale)}
        self.thread.layer_metadata = {name: tensor_metadata(tensors) for name, tensors in sources.items()}
        self.thread.enable_c8_quant = self.thread.enable_kv_quant = True
        self.req.local_block_ids = [[0, 1, 4]]
        self.req.remote_block_ids = [[2, 3, 5]]
        self.task.layer_names = [MAIN, INDEXER]

        def write_after_cache_ready(_session, *descriptors):
            self.task.wait_event.synchronize.assert_called_once_with()
            copy_transfer_bytes(
                descriptors,
                list(chain.from_iterable(sources.values())),
                list(chain.from_iterable(destinations.values())),
            )
            return 0

        self.engine.batch_transfer_sync_write.side_effect = write_after_cache_ready
        for head_ratio in (1, 4):
            with self.subTest(head_ratio=head_ratio):
                self.thread.pd_head_ratio = head_ratio
                self.engine.reset_mock()
                self.task.wait_event.reset_mock()
                destinations = {name: tuple(torch.zeros_like(t) for t in group) for name, group in sources.items()}
                self.req.remote_layer_metadata = {name: tensor_metadata(t) for name, t in destinations.items()}
                self.thread._transfer_kv_cache(self.task)
                self.thread.resharding_stream.synchronize.assert_not_called()
                self.engine.batch_transfer_sync_write.assert_called_once()
                for name, tensors in sources.items():
                    for source, destination in zip(tensors, destinations[name], strict=True):
                        expected = torch.zeros_like(source.view(torch.uint8))
                        expected[[2, 3, 5]] = source.view(torch.uint8)[[0, 1, 4]]
                        torch.testing.assert_close(destination.view(torch.uint8), expected)

    def test_transfer_skips_empty_blocks(self):
        self.req.local_block_ids = [[]]
        self.thread._transfer_kv_cache(self.task)
        self.engine.batch_transfer_sync_write.assert_not_called()

    def test_transfer_negative_return_reports_reuse_error(self):
        self.engine.batch_transfer_sync_write.return_value = -1
        self.assertIn("ret=-1", self.thread._transfer_kv_cache(self.task))
        self.assertIn("req", self.thread.failed_reqs)

    def test_sender_reports_failure_after_all_sync_writes_return(self):
        self.task.send_request = {host: replace(self.req, remote_host=host) for host in ("host1", "host2")}
        completed: set[str] = set()

        def write(session, *_):
            completed.add(session)
            return -1

        def notify(_req_id, _req, _group, trans_flag):
            self.assertEqual(completed, {"host1:6000", "host2:6000"})
            self.assertFalse(trans_flag)

        self.engine.batch_transfer_sync_write.side_effect = write
        self.thread.callback_func.side_effect = notify
        self.thread.send_queue.put(self.task)
        self.thread._handle_request(self.thread.send_queue.get_nowait())
        self.assertCountEqual([call.args[0] for call in self.thread.callback_func.call_args_list], ["host1", "host2"])

    def test_final_layer_releases_reuse_gate_and_reports_status(self):
        self.thread.total_layers = 3
        for outcome in ("success", "write failed", "invalid metadata"):
            with self.subTest(outcome=outcome):
                self.thread.reuse_completion_callback = Mock()
                self.thread.callback_func.reset_mock()
                task = SendTask(wait_event=Mock(), layer_name=MAIN, layer_idx=2)
                if outcome == "invalid metadata":
                    task.failed_requests["req"] = self.req
                else:
                    task.send_request["req"] = self.req
                error = "write failed" if outcome == "write failed" else None
                self.engine.batch_transfer_sync_write.side_effect = RuntimeError(error) if error else None
                self.thread.send_queue.put(task)
                self.thread._handle_request(self.thread.send_queue.get_nowait())
                self.thread.reuse_completion_callback.assert_called_once_with(2, error)
                self.thread.callback_func.assert_called_once_with("req", self.req, 0, trans_flag=outcome == "success")
                self.assertEqual(self.thread.send_queue.unfinished_tasks, 0)


class TestLayerwiseTransport(unittest.TestCase):
    def test_group_concurrent_contiguous(self):
        src = [1, 2, 3, 5, 6]
        self.assertEqual(group_concurrent_contiguous(src), ([[1, 2, 3], [5, 6]], []))
        self.assertEqual(group_contiguous_ids(src, []), ([[1, 2, 3], [5, 6]], []))
        self.assertEqual(
            group_concurrent_contiguous(src, [10, 11, 12, 14, 15]),
            ([[1, 2, 3], [5, 6]], [[10, 11, 12], [14, 15]]),
        )
        # A gap in either sequence forces a boundary in both.
        self.assertEqual(
            group_concurrent_contiguous(src, [10, 12, 13, 14, 15]),
            ([[1], [2, 3], [5, 6]], [[10], [12, 13], [14, 15]]),
        )
        self.assertEqual(group_contiguous_ids([], []), ([], []))

    def test_receive_with_poller(self):
        socket, poller = Mock(), Mock()
        socket.recv.return_value = b"response"
        poller.poll.return_value = [(socket, 1)]
        self.assertEqual(ensure_zmq_recv(socket, poller, "peer"), b"response")
        poller.poll.return_value = []
        with self.assertRaisesRegex(RuntimeError, "after 2 retries"):
            ensure_zmq_recv(socket, poller, "peer", timeout=0.01, max_retries=2)

    def test_receive_loop_recovers_after_malformed_frames_and_waits_for_both_senders(self):
        _, receiver = make_worker()
        encode = msgspec.msgpack.encode
        frames = [
            [b"peer", encode((b"get_meta_msg",))],
            [b"peer", encode((b"done_sending_msg", "req", 2, "sender1"))],
            [b"peer"],
            [b"peer", encode((b"unexpected",))],
            [b"peer", encode((b"done_sending_msg", "req", 2, "sender2"))],
        ]
        responses: list[tuple] = []

        def on_reply(reply):
            responses.append(reply)
            if len(responses) == 2:
                self.assertEqual(receiver.get_and_clear_done_requests(), set())

        run_receiver(receiver, frames, on_reply)
        ack = (b"peer", b"", b"ACK")
        self.assertEqual(responses, [(b"peer", b"", encode(receiver.metadata)), ack, ack])
        self.assertEqual(receiver.get_and_clear_done_requests(), {"req"})
        self.assertEqual(receiver.get_and_clear_done_requests(), set())

    def test_failed_sender_waits_for_remaining_writes_before_reporting_failure(self):
        _, receiver = make_worker()
        receiver.update_failed_task("req", 2, "sender1")
        self.assertEqual(receiver.get_and_clear_failed_requests(), set())
        receiver.update_done_task("req", 2, "sender2")
        self.assertEqual(receiver.get_and_clear_done_requests(), {"req"})
        self.assertEqual(receiver.get_and_clear_failed_requests(), {"req"})
        self.assertEqual(receiver.get_and_clear_failed_requests(), set())


class TestLayerwiseScheduler(unittest.TestCase):
    def test_decoder_allocates_once_and_trims_last_token_only_block_for_hybrid(self):
        for hybrid, tokens, cached, expected, advertised in (
            (False, 4, 0, 4, [4]),
            (False, 32, 16, 16, [4, 5]),
            (True, 17, 0, 16, [4]),
        ):
            with self.subTest(hybrid=hybrid, tokens=tokens):
                scheduler = make_decoder_scheduler(block_size=16)
                scheduler.need_truncate = hybrid
                request = make_receive_request("req", tokens)
                request.kv_transfer_params.update(
                    remote_block_ids=[[1, 2]], remote_engine_id="remote", remote_host="localhost", remote_port=5000
                )
                self.assertEqual(scheduler.get_num_new_matched_tokens(request, cached), (expected, True))
                blocks = [4] if tokens == 4 else [4, 5]
                scheduler.update_state_after_alloc(request, make_blocks(blocks), expected)
                self.assertFalse(request.kv_transfer_params["do_remote_prefill"])
                self.assertEqual(scheduler.executor.messages[0]["remote_block_ids"], (advertised,))
                req = scheduler.build_connector_meta(None).requests["req"]
                self.assertEqual(req.local_block_ids, (blocks,))
                self.assertEqual(req.remote_block_ids, [[1, 2]])
                self.assertEqual(
                    (req.remote_engine_id, req.remote_host, req.remote_port), ("remote", "localhost", 5000)
                )
                self.assertFalse(scheduler.build_connector_meta(None).requests)

    def test_hybrid_legacy_producer_truncates_once(self):
        scheduler = make_decoder_scheduler()
        scheduler.need_truncate = True
        request = Request("req", list(range(4)), SamplingParams(max_tokens=16), None, block_hashes=[])
        request.kv_transfer_params = {}
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
        request.kv_transfer_params = {"do_remote_decode": True}
        for _ in range(2):
            self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
            self.assertEqual(request.prompt_token_ids, [0, 1, 2])
            self.assertEqual(list(request.all_token_ids), [0, 1, 2])
            self.assertEqual((request.num_prompt_tokens, request.max_tokens), (3, 1))

    def test_producer_accumulates_blocks_and_stops_sending_after_final_chunk(self):
        connector = MooncakeLayerwiseConnector(_config(), KVConnectorRole.SCHEDULER, _cache_config([MAIN]))
        self.addCleanup(connector.shutdown)
        request = SimpleNamespace(
            request_id="req",
            all_token_ids=list(range(32)),
            kv_transfer_params={
                "do_remote_decode": True,
                "remote_block_ids": [[4, 5]],
                "remote_block_size": [16],
                "remote_cached_tokens": 16,
            },
        )
        connector.update_state_after_alloc(request, make_blocks([1]), 0)

        def schedule(computed, scheduled, extra=None, draft=()):
            output = SimpleNamespace(
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req"], new_block_ids=[extra], num_computed_tokens=[computed]
                ),
                scheduled_new_reqs=[SimpleNamespace(req_id="other", num_computed_tokens=0)],
                num_scheduled_tokens={"req": scheduled, "other": 1} if scheduled else {},
                scheduled_spec_decode_tokens={"req": draft},
            )
            return connector.build_connector_meta(output).requests

        # A cached but unscheduled request retains its block allocation for the next chunk.
        self.assertFalse(schedule(0, 0, ([50],)))
        schedule(16, 2)
        requests = schedule(18, 8, draft=[7, 8])
        self.assertEqual(list(requests), ["req"])
        first = requests["req"]
        self.assertEqual(first.local_block_ids, [[1, 50]])
        self.assertEqual(first.remote_cache_tokens, 16)
        self.assertEqual((first.local_transed_tokens, first.local_computed_tokens), (16, 24))
        self.assertFalse(first.chunk_finish)
        last = schedule(24, 8)["req"]
        self.assertEqual((last.local_transed_tokens, last.local_computed_tokens), (16, 32))
        self.assertTrue(last.chunk_finish)
        # Rescheduling after preemption must not write to already released destinations.
        connector.update_state_after_alloc(request, make_blocks([9, 10]), 0)
        self.assertFalse(schedule(24, 8))
        self.assertEqual(connector.request_finished(request, [9, 10]), (False, None))


def _cache(*widths, blocks=10, dtype=torch.float32):
    return tuple(torch.empty((blocks, 16, 1, width), dtype=dtype) for width in widths)


class TestLayerwiseWorker(unittest.TestCase):
    def setUp(self):
        # Use the real worker, queue, and CPU tensors. Keep background I/O disabled.
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(
            patch.multiple(
                worker,
                get_tensor_model_parallel_rank=lambda: 0,
                get_ip=lambda: "127.0.0.1",
                get_ascend_config=lambda: SimpleNamespace(pd_head_ratio=1, num_head_replica=1),
            )
        )
        stack.enter_context(patch.object(threads, "get_ip", return_value="127.0.0.1"))
        stack.enter_context(patch.object(worker.global_te, "get_transfer_engine"))
        self.register = stack.enter_context(patch.object(worker.global_te, "register_buffer", return_value=[]))
        stack.enter_context(patch.object(MooncakeLayerwiseConnectorWorker, "_start_transfer_thread"))
        stack.enter_context(patch.object(MooncakeLayerwiseConnectorWorker, "_wait_until_ready"))

    def _worker(self, *groups, spec=None, producer=True):
        return MooncakeLayerwiseConnectorWorker(_config(producer=producer), _cache_config(*groups, spec=spec), "test")

    def test_decoder_handshake_releases_socket_before_shutdown(self):
        instance = self._worker([MAIN])
        self.addCleanup(instance.shutdown)
        req = _metadata([0], [1]).requests["req"]
        with (
            zmq.Context() as context,  # type: ignore[attr-defined]
            context.socket(zmq.REP) as peer,  # type: ignore[attr-defined]
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(worker, "ensure_zmq_send", wraps=worker.ensure_zmq_send) as send,
        ):
            req.remote_port = peer.bind_to_random_port("tcp://127.0.0.1")
            peer.rcvtimeo = 2000
            for rpc_port in (4567, 4568, 4569):
                req.remote_engine_id = f"decoder-{rpc_port}"
                query = pool.submit(instance.update_decoder_info, "req", req)
                self.assertEqual(msgspec.msgpack.decode(peer.recv()), [GET_META_MSG, "req"])
                peer.send(msgspec.msgpack.encode(MooncakeAgentMetadata(rpc_port, {})))
                self.assertEqual(query.result(timeout=2).remote_te_rpc_port, rpc_port)
                sock = send.call_args.args[0]
                self.assertTrue(sock.closed)
                self.assertTrue(sock.context.closed)

            cached = instance.update_decoder_info("cached", replace(req, remote_te_rpc_port=None))
            self.assertEqual(cached.remote_te_rpc_port, rpc_port)
            self.assertEqual(send.call_count, 3)

    def test_validation_failure_releases_worker_cache_views(self):
        instance = self._worker([MAIN])
        caches = {MAIN: _cache(16, 16)}
        with (
            patch.object(worker, "validate_register_region_count", side_effect=ValueError("too many regions")),
            self.assertRaisesRegex(ValueError, "too many regions"),
        ):
            instance.register_kv_caches(caches)
        self.assertFalse(instance.kv_caches)
        self.assertTrue(caches)
        self.assertTrue(instance.shutdown_complete)
        self.register.assert_not_called()

    def test_dcp_routes_uneven_blocks_to_the_matching_decode_rank(self):
        config = _config()
        config.parallel_config.tensor_parallel_size = config.parallel_config.decode_context_parallel_size = 2
        # Three blocks alternate between ranks. Only rank 0 owns the tail.
        for rank, local, remote in ((0, [5, 8], [10, 20]), (1, [5], [10])):
            with (
                self.subTest(rank=rank),
                patch.object(worker, "get_tensor_model_parallel_rank", return_value=rank),
                patch.object(worker, "get_dcp_group", return_value=SimpleNamespace(rank_in_group=rank)),
            ):
                instance = MooncakeLayerwiseConnectorWorker(config, _cache_config([MAIN]), "test")
                instance.prepare_layerwise_step(_metadata([5, 8], [10, 20], tp=2, dcp=2, tokens=48))
                req = instance._layerwise_step_plan.requests["req"]
                self.assertEqual((req.remote_host, req.remote_port), ("127.0.0.1", 7000 + rank))
                self.assertEqual((req.local_block_ids, req.remote_block_ids, req.trans_count), ([local], [remote], [1]))

    def test_register_keeps_views_and_records_physical_strides(self):
        interleaved = torch.empty(10, 2, 16, 1, 16).unbind(1)
        for producer, tensors, lengths, strides in (
            (True, interleaved, [1024, 1024], [2048, 2048]),
            (False, _cache(16, 8), [1024, 512], [1024, 512]),
        ):
            with self.subTest(producer=producer):
                instance = self._worker([MAIN], producer=producer)
                caches = {MAIN: tensors}
                instance.register_kv_caches(caches)
                caches.clear()
                self.assertEqual(set(instance.kv_caches), {MAIN})
                metadata = instance.layer_metadata[MAIN]
                self.assertEqual(metadata.block_len, lengths)
                self.assertEqual(metadata.block_stride, strides)
                if producer:
                    self.assertIsInstance(instance.kv_send_layer_thread, KVCacheSendingLayerThread)
                    self.assertIsNone(instance.kv_recv_layer_thread)
                else:
                    self.assertIsNone(instance.kv_send_layer_thread)
                    self.assertIsInstance(instance.kv_recv_layer_thread, KVCacheRecvingLayerThread)

    def test_indexer_follows_its_layer_but_never_selects_quant_staging(self):
        second = "model.layers.1.self_attn.attn"
        instance = self._worker([INDEXER, MAIN, second])
        instance.enable_kv_quant = True
        caches = {INDEXER: _cache(16)[0], MAIN: _cache(16, 16), second: _cache(16, 16)}
        with patch.object(instance, "create_kv_buffer") as create:
            instance.register_kv_caches(caches)
        create.assert_called_once_with(caches[MAIN])
        self.assertEqual(instance.index_to_name, {0: [MAIN, INDEXER], 1: [second]})
        self.assertEqual(instance.total_layers, 2)

    def test_indexer_must_share_cache_group_and_block_scale(self):
        instance = self._worker([MAIN, INDEXER])
        with self.assertRaisesRegex(NotImplementedError, "DCP replicated indexer cache"):
            instance.register_kv_caches({MAIN: _cache(16), INDEXER: _cache(16, blocks=20)})
        self.register.assert_not_called()

        instance = self._worker([MAIN], [INDEXER])
        with self.assertRaisesRegex(AssertionError, "must share one KV cache group"):
            instance.register_kv_caches({MAIN: _cache(16, 16), INDEXER: _cache(16)})

    def _packed_worker(self, *, producer=True, turboquant=False, legacy=False):
        @dataclass(frozen=True, kw_only=True)
        class LegacyC8Spec(MLAAttentionSpec):
            cache_sparse_sfa_c8: bool = True

        fields = dict(block_size=16, num_kv_heads=1, head_size=656, dtype=torch.float8_e4m3fn)
        main = (
            LegacyC8Spec(**fields)
            if legacy
            else AscendMLAAttentionSpec(
                **fields,
                cache_sparse_sfa_c8=not turboquant,
                cache_sparse_sfa_turboquant=turboquant,
            )
        )
        index = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn)
        spec = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={MAIN: main, INDEXER: index})
        instance = self._worker([MAIN, INDEXER], spec=spec, producer=producer)
        instance.enable_c8_quant = instance.enable_kv_quant = True
        return instance

    def test_packed_c8_cache_skips_quant_staging_and_keeps_reuse_gate(self):
        for producer, legacy in ((True, False), (False, False), (True, True)):
            with self.subTest(producer=producer, legacy=legacy):
                instance = self._packed_worker(producer=producer, legacy=legacy)
                cache = _cache(656, dtype=torch.float8_e4m3fn)
                with patch.object(instance, "create_kv_buffer") as create:
                    instance.register_kv_caches({INDEXER: _cache(128, 1, dtype=torch.uint8), MAIN: cache})
                create.assert_not_called()
                self.assertEqual(instance.index_to_name[0], [MAIN, INDEXER])
                self.assertEqual(instance.layer_metadata[MAIN].block_len, [16 * 656])
                self.assertEqual(instance.layer_metadata[INDEXER].block_len, [16 * 128, 16])
                self.assertFalse(instance.attn_resharding_group_idx)
                if producer:
                    instance.vllm_config.quant_config = SimpleNamespace(c8_quant_layers=[0], kvcache_quant_layers=[0])
                    instance.update_decoder_info = lambda _id, req: req
                    metadata = _metadata([1], [5])
                    instance.prepare_layerwise_step(metadata)
                    instance.on_kv_cache_written(MAIN)
                    event = instance._cache_write_events[0]
                    instance.save_kv_layer(MAIN, list(cache), None, metadata)
                    task = instance.kv_send_layer_thread.send_queue.get_nowait()
                    self.assertIs(task.wait_event, event)
                    self.assertEqual(task.layer_names, [MAIN, INDEXER])
                    self.assertTrue(task.k_cache is task.v_cache is task.k_quant_cache is task.v_quant_cache is None)
                    self.assertEqual(instance._pending_reuse_layers, {0})

    def test_packed_cache_rejects_split_noncontiguous_or_turboquant_layout(self):
        (cache,) = _cache(656)
        for tensors in ((cache.transpose(1, 3),), (cache, cache)):
            with (
                self.subTest(count=len(tensors)),
                self.assertRaisesRegex(NotImplementedError, "one contiguous packed cache tensor"),
            ):
                self._packed_worker().register_kv_caches({MAIN: tensors})
        instance = self._packed_worker(turboquant=True)
        with self.assertRaisesRegex(NotImplementedError, "does not support packed SFA main KV caches"):
            instance.register_kv_caches({MAIN: (cache,)})
        self.assertEqual(instance.layer_metadata, {})

    def test_shared_storage_waits_for_completion_and_propagates_write_errors(self):
        other = "model.layers.1.self_attn.attn"
        instance = self._worker([MAIN, other])
        cache = _cache(16, 16)
        instance.register_kv_caches({MAIN: cache, other: cache})
        self.assertEqual(instance.layer_storage_slots[0], instance.layer_storage_slots[1])
        events = instance.storage_send_done_events
        self.assertEqual(len(events), 2)
        for error in (None, "write failed"):
            self.assertTrue(all(event.is_set() for event in events))
            instance._mark_layer_reuse_pending(0)
            self.assertFalse(any(event.is_set() for event in events))
            instance._complete_layer_reuse(0, error)
            self.assertTrue(all(event.is_set() for event in events))
            if error:
                with self.assertRaisesRegex(RuntimeError, error):
                    instance.wait_for_layer_reuse(1)
            else:
                instance.wait_for_layer_reuse(1)

    def test_producer_runner_prepares_once_across_forward_and_mtp(self):
        mtp = "mtp.layer1"
        for sync in (False, True):
            config = _config()
            cache_config = _cache_config([MAIN, mtp])
            connector = MooncakeLayerwiseConnector(config, KVConnectorRole.WORKER, cache_config)
            instance = connector.connector_worker
            instance.update_decoder_info = lambda _id, req: req
            instance.wait_for_save = Mock()
            caches = {name: _cache(16, 16, blocks=20) for name in (MAIN, mtp)}
            with (
                self.subTest(sync=sync),
                patch.object(kv_connector, "get_kv_transfer_group", return_value=connector),
                patch.object(kv_connector, "is_forward_context_available", return_value=True),
                patch.object(kv_connector, "get_forward_context", return_value=SimpleNamespace()),
            ):
                runner = kv_connector.ActiveKVConnector(config, cache_config, caches, None)
                for step in range(2):
                    metadata = _metadata([3], [5])
                    output = SimpleNamespace(
                        kv_connector_metadata=metadata,
                        has_sync_kv_loads=sync,
                        has_pending_kv_transfers=False,
                        finished_req_ids=set(),
                    )
                    runner.pre_forward(output)
                    self.assertEqual(instance.current_layer, 0)
                    self.assertEqual(instance._cache_write_events, [None, None])
                    for idx, name in enumerate((MAIN, mtp)):
                        if idx == 1:
                            # A deferred load must not reset MTP or expand the block IDs a second time.
                            runner.post_forward(set(), defer_finalize=True)
                        connector.on_kv_cache_written(name)
                        event = instance._cache_write_events[idx]
                        connector.save_kv_layer(name, [], None)
                        task = instance.kv_send_layer_thread.send_queue.get_nowait()
                        self.assertIs(task.wait_event, event)
                        self.assertEqual(task.layer_idx, idx)
                        self.assertIsNone(instance._cache_write_events[idx])
                        sent = task.send_request["req"]
                        self.assertEqual((sent.local_block_ids, sent.remote_block_ids), ([[6, 7]], [[10, 11]]))
                        instance._complete_layer_reuse(idx, None)
                    self.assertEqual(instance.current_layer, 2)
                    self.assertTrue(instance.kv_send_layer_thread.send_queue.empty())
                    original = metadata.requests["req"]
                    self.assertEqual((original.local_block_ids, original.remote_block_ids), ([[3]], [[5]]))
                    runner.finalize_step()
                    self.assertEqual(instance.wait_for_save.call_count, step + 1)
                    self.assertFalse(connector.has_connector_metadata())

    def test_cache_written_noops_with_unbound_or_empty_plan(self):
        instance = self._worker([MAIN])
        connector = make_facade(instance)
        connector._is_kv_producer = True
        instance.on_kv_cache_written = Mock()
        connector._connector_metadata = MooncakeLayerwiseConnectorMetadata()
        connector.on_kv_cache_written(MAIN)
        connector._connector_metadata = _metadata([1], [2])
        connector.on_kv_cache_written(MAIN)
        instance.prepare_layerwise_step(MooncakeLayerwiseConnectorMetadata())
        connector.on_kv_cache_written(MAIN)
        instance.on_kv_cache_written.assert_not_called()

    def test_consumer_tracking_starts_after_bind(self):
        instance, receiver = make_worker()
        connector = make_facade(instance)
        connector._is_kv_producer = False
        metadata = MooncakeLayerwiseConnectorMetadata()
        metadata.add_new_req("req-12345678", [[1]], {})
        metadata.add_new_req("virtual", [[]], {"do_virtual": True})
        connector.bind_connector_metadata(metadata)
        self.assertEqual(instance.request_map, {})
        connector.start_load_kv(None)
        self.assertEqual(instance.request_map, {"req": "req-12345678"})
        self.assertEqual(connector.get_transfer_results(set()).finished_recving, {"virtual"})
        receiver.update_done_task("req", 1, "source")
        self.assertEqual(connector.get_transfer_results(set()).finished_recving, {"req-12345678"})
