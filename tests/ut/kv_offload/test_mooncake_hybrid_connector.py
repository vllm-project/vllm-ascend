import ctypes
import queue
import sys
import threading
import time
import types
import unittest
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch

import torch

fake_engine = types.ModuleType("mooncake.engine")
fake_engine.TransferEngine = MagicMock()  # type: ignore[attr-defined]
sys.modules["mooncake.engine"] = fake_engine

from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (  # noqa: E402
    MAX_REQUESTS_PER_PEER_HANDLER,
    KVCacheRecvingThread,
    KVCacheSendingThread,
    KVCacheTaskTracker,
    MooncakeAgentMetadata,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeConnectorWorker,
    _reconstruct_shared_pages,
)
from vllm_ascend.utils import vllm_version_is  # noqa: E402


class MockRequest:
    def __init__(
        self,
        request_id,
        prompt_token_ids,
        kv_transfer_params,
        status,
        num_prompt_tokens=None,
    ):
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids
        if num_prompt_tokens is None:
            num_prompt_tokens = len(prompt_token_ids) if prompt_token_ids is not None else 0
        self.num_prompt_tokens = num_prompt_tokens
        self.kv_transfer_params = kv_transfer_params
        self.status = status
        self.output_token_ids = [101]


class TestHybridKVCacheRecvingThreadDispatch(unittest.TestCase):
    def _make_thread(self):
        thread = object.__new__(KVCacheRecvingThread)
        thread.executor = ThreadPoolExecutor(max_workers=2)
        thread.peer_request_queues = defaultdict(deque)
        thread.active_peer_request_handlers = set()
        thread.peer_request_queues_lock = threading.Lock()
        thread.request_task_counts = defaultdict(int)
        thread.finished_request_markers = set()
        thread.request_task_counts_lock = threading.Lock()
        return thread

    def test_group_transfer_and_completion(self):
        thread = self._make_thread()
        self.addCleanup(thread.executor.shutdown, wait=True)
        thread.use_hybrid = True
        thread.tp_rank = 0
        thread._prefill_pp_size = 1
        thread.hma_group_size = 2
        thread.kv_cache_specs = [MagicMock(), MagicMock(spec=MambaSpec)]
        thread.task_tracker = KVCacheTaskTracker()
        thread.request_queue = queue.Queue()
        thread.proc_not_transfer_request = {}
        thread.proc_not_transfer_request_lock = threading.Lock()
        thread.side_channel_port = thread.local_handshake_port = 32000
        thread.local_engine_id = "decode"
        thread.remote_metadata_lock = threading.Lock()
        thread.kv_caches_base_addr = {
            "decode": {32000: [0x1000, 0x2000, 0x3000]},
            "prefill": {31002: [0x4000, 0x5000, 0x6000]},
        }
        thread.remote_te_port = {"prefill": {31002: 7777}}
        # Two buffers share the first group's blocks; the state group has its own stride.
        thread.addr_group_idx = [[0], [0], [1]]
        thread.block_len_per_addr = [16, 8, 32]
        thread.block_stride_per_addr = [32, 16, 64]
        thread.engine = MagicMock()
        thread._send_done_recv_signal = MagicMock()

        for outcome in ("success", "empty", "failure"):
            with self.subTest(outcome=outcome):
                request_id = f"decode-{outcome}"
                remote_request_id = f"prefill-{outcome}"
                thread.engine.reset_mock()
                thread.engine.batch_transfer_sync_read.return_value = -1 if outcome == "failure" else 0
                thread._send_done_recv_signal.reset_mock()
                thread.task_tracker.add_req_to_process(request_id)
                thread.add_request(
                    request_id=request_id,
                    remote_request_id=remote_request_id,
                    local_block_ids=([], []) if outcome == "empty" else ([2, 3], [4]),
                    remote_block_ids=([1, 2], [3]),
                    remote_engine_id="prefill",
                    remote_host="192.0.2.1",
                    remote_handshake_port=31002,
                    offset=0,
                    tp_num_need_pulls=1,
                    all_task_done=True,
                )
                req_meta = thread.request_queue.get_nowait()
                thread._mark_request_task_submitted(req_meta)
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.logger.exception"
                ) as log_exception:
                    thread._handle_request(req_meta)
                self.assertEqual(log_exception.call_count, int(outcome == "failure"))
                if outcome == "empty":
                    thread.engine.batch_transfer_sync_read.assert_not_called()
                else:
                    thread.engine.batch_transfer_sync_read.assert_called_once_with(
                        "192.0.2.1:7777",
                        [0x1040, 0x2020, 0x3100],
                        [0x4020, 0x5010, 0x60C0],
                        [32, 16, 32],
                    )
                thread._send_done_recv_signal.assert_called_once_with(remote_request_id, "192.0.2.1", 31002, {})
                self.assertEqual(thread.get_and_clear_finished_requests(), {request_id})
                self.assertEqual(thread.get_and_clear_finished_requests(), set())
                self.assertFalse(thread.task_tracker.reqs_to_process)
                self.assertFalse(thread.request_task_counts)
                self.assertFalse(thread.finished_request_markers)
                self.assertFalse(thread.proc_not_transfer_request)
                self.assertEqual(thread.request_queue.unfinished_tasks, 0)

    def test_executor_workers_bind_kv_cache_device_before_handling_requests(self):
        expected_device_index = 5
        kv_cache = MagicMock(device=expected_device_index)
        model_config = types.SimpleNamespace(
            is_deepseek_mla=False,
            hf_config=types.SimpleNamespace(compress_ratios=[1]),
            hf_text_config=types.SimpleNamespace(
                num_hidden_layers=1,
                head_dim=64,
                num_key_value_heads=8,
            ),
        )
        vllm_config = types.SimpleNamespace(
            model_config=model_config,
            cache_config=types.SimpleNamespace(block_size=16),
        )
        kv_cache_config = types.SimpleNamespace(kv_cache_groups=[])
        worker_events: defaultdict[int, list[tuple[str, int | str]]] = defaultdict(list)
        events_lock = threading.Lock()
        both_workers_started = threading.Event()
        release_workers = threading.Event()

        def record_set_device(device):
            device_index = device if isinstance(device, int) else torch.device(device).index
            with events_lock:
                worker_events[threading.get_ident()].append(("set_device", device_index))

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.torch.npu.set_device",
                side_effect=record_set_device,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.is_vl_model",
                return_value=False,
            ),
        ):
            thread = KVCacheRecvingThread(
                tp_rank=1,
                tp_size=2,
                _prefill_pp_size=1,
                engine=MagicMock(),
                local_engine_id="local_engine",
                local_handshake_port=5555,
                side_channel_port=30000,
                local_kv_caches_base_addr=[0x1000],
                block_len_per_addr=[1024],
                block_stride_per_addr=[1024],
                addr_group_idx=[[0]],
                mamba_ssm_size=(0, 0),
                use_hybrid=False,
                has_mamba=False,
                hma_group_size=1,
                ready_event=threading.Event(),
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                kv_caches={"layer.0": (kv_cache, kv_cache)},
            )

            def handle_request(req_meta: dict[str, Any]):
                with events_lock:
                    worker_events[threading.get_ident()].append(("handle", req_meta["request_id"]))
                    handled_worker_count = sum(
                        any(event == "handle" for event, _ in events) for events in worker_events.values()
                    )
                    if handled_worker_count == 2:
                        both_workers_started.set()
                release_workers.wait()

            thread._handle_request = handle_request  # type: ignore[method-assign]
            try:
                for index in range(2):
                    thread._submit_request(
                        {
                            "request_id": f"req-{index}",
                            "remote_host": f"host-{index}",
                            "remote_handshake_port": 6000 + index,
                            "all_task_done": True,
                        }
                    )
                self.assertTrue(both_workers_started.wait(timeout=5.0), "executor did not start two workers")
            finally:
                release_workers.set()
                thread.executor.shutdown(wait=True, cancel_futures=True)

        handled_worker_events = [events for events in worker_events.values() if any(e == "handle" for e, _ in events)]
        self.assertEqual(len(handled_worker_events), 2)
        for events in handled_worker_events:
            self.assertEqual(events[0], ("set_device", expected_device_index))
            self.assertEqual(events[1][0], "handle")

    def test_submit_request_serializes_same_peer_fifo(self):
        thread = self._make_thread()
        release_first_request = threading.Event()
        first_request_started = threading.Event()
        other_peer_started = threading.Event()
        handled_requests: list[str] = []
        active_by_peer: defaultdict[tuple[str, int], int] = defaultdict(int)
        max_active_by_peer: defaultdict[tuple[str, int], int] = defaultdict(int)
        state_lock = threading.Lock()

        def handle_request(req_meta: dict[str, Any]):
            peer_key = (req_meta["remote_host"], req_meta["remote_handshake_port"])
            with state_lock:
                active_by_peer[peer_key] += 1
                max_active_by_peer[peer_key] = max(max_active_by_peer[peer_key], active_by_peer[peer_key])
                handled_requests.append(req_meta["request_id"])

            if req_meta["request_id"] == "same-peer-1":
                first_request_started.set()
                self.assertTrue(release_first_request.wait(timeout=2.0))
            elif req_meta["request_id"] == "other-peer-1":
                other_peer_started.set()

            time.sleep(0.01)
            with state_lock:
                active_by_peer[peer_key] -= 1

        thread._handle_request = handle_request  # type: ignore[method-assign]
        same_peer_1 = {
            "request_id": "same-peer-1",
            "remote_host": "host-a",
            "remote_handshake_port": 6000,
            "all_task_done": False,
        }
        same_peer_2 = {
            "request_id": "same-peer-2",
            "remote_host": "host-a",
            "remote_handshake_port": 6000,
            "all_task_done": True,
        }
        other_peer = {
            "request_id": "other-peer-1",
            "remote_host": "host-b",
            "remote_handshake_port": 6001,
            "all_task_done": True,
        }

        try:
            thread._submit_request(same_peer_1)
            self.assertTrue(first_request_started.wait(timeout=1.0))
            thread._submit_request(same_peer_2)
            thread._submit_request(other_peer)

            self.assertTrue(other_peer_started.wait(timeout=1.0))
            time.sleep(0.05)
            self.assertNotIn("same-peer-2", handled_requests)
        finally:
            release_first_request.set()
            thread.executor.shutdown(wait=True, cancel_futures=True)

        self.assertLess(handled_requests.index("same-peer-1"), handled_requests.index("same-peer-2"))
        self.assertEqual(max_active_by_peer[("host-a", 6000)], 1)
        self.assertEqual(max_active_by_peer[("host-b", 6001)], 1)

    def test_peer_handler_yields_after_batch_limit(self):
        thread = self._make_thread()
        peer_key = ("host-a", 6000)
        requests = [
            {
                "request_id": f"req-{idx}",
                "remote_host": peer_key[0],
                "remote_handshake_port": peer_key[1],
            }
            for idx in range(MAX_REQUESTS_PER_PEER_HANDLER + 1)
        ]
        handled_requests: list[str] = []
        thread.peer_request_queues[peer_key].extend(requests)
        thread.active_peer_request_handlers.add(peer_key)
        thread.executor = MagicMock()

        def handle_request(req_meta: dict[str, Any]):
            handled_requests.append(req_meta["request_id"])

        thread._handle_request = handle_request  # type: ignore[method-assign]

        thread._handle_peer_requests(peer_key)

        self.assertEqual(handled_requests, [f"req-{idx}" for idx in range(MAX_REQUESTS_PER_PEER_HANDLER)])
        self.assertEqual(
            [req["request_id"] for req in thread.peer_request_queues[peer_key]],
            [f"req-{MAX_REQUESTS_PER_PEER_HANDLER}"],
        )
        self.assertIn(peer_key, thread.active_peer_request_handlers)
        thread.executor.submit.assert_called_once_with(thread._handle_peer_requests, peer_key)


class TestMooncakeHybridConnectorWorker(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch.dict("os.environ"),
            patch.multiple(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
                init_ascend_config=MagicMock(),
                get_ascend_config=MagicMock(),
                get_transfer_timeout_value=MagicMock(return_value=30),
                get_ip=MagicMock(return_value="127.0.0.1"),
                get_tp_group=MagicMock(),
                get_pp_group=MagicMock(return_value=types.SimpleNamespace(rank_in_group=0)),
                global_te=MagicMock(),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _make_worker(self, prefill_tp_size, decode_tp_size, tp_rank, pcp_size, pcp_rank, dp_rank, use_mamba, role):
        tp_size = prefill_tp_size if role == "kv_producer" else decode_tp_size
        dp_size = 2 if role == "kv_producer" else 1
        extra_config = {
            "prefill": {"tp_size": prefill_tp_size, "dp_size": 2},
            "decode": {"tp_size": decode_tp_size, "dp_size": 1},
        }
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                tensor_parallel_size=tp_size,
                prefill_context_parallel_size=pcp_size,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_rank=dp_rank,
                data_parallel_size=dp_size,
                data_parallel_rank_local=dp_rank,
                data_parallel_size_local=dp_size,
            ),
            kv_transfer_config=types.SimpleNamespace(
                kv_role=role,
                kv_port=31000 if role == "kv_producer" else 32000,
                kv_connector_extra_config=extra_config,
                get_from_extra_config=extra_config.get,
            ),
            model_config=types.SimpleNamespace(
                is_deepseek_mla=not use_mamba,
                hf_config=types.SimpleNamespace(**({} if use_mamba else {"compress_ratios": [1, 4]})),
                hf_text_config=types.SimpleNamespace(num_key_value_heads=8),
            ),
            cache_config=types.SimpleNamespace(block_size=128),
            scheduler_config=types.SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        )
        state_shapes = ((2, 2), (2, 2))
        state_dtypes = (torch.float32, torch.float32)
        if vllm_version_is("0.34.0"):
            state_spec = (
                MagicMock(spec=MambaSpec, block_size=128, shapes=state_shapes, dtypes=state_dtypes)
                if use_mamba
                else types.SimpleNamespace(block_size=128)
            )
            groups = [
                types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=512), layer_names=["layer.0"]),
                types.SimpleNamespace(kv_cache_spec=state_spec, layer_names=["layer.1"]),
            ]
        else:
            from vllm.v1.kv_cache_interface import KVCacheGroup

            attention = FullAttentionSpec(block_size=512, num_kv_heads=1, head_size=8, dtype=torch.float32)
            if use_mamba:
                state = MambaSpec(block_size=128, shapes=state_shapes, dtypes=state_dtypes)
                state_layer = MambaManager.layer_config(state)
            else:
                state = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=8, dtype=torch.float32)
                state_layer = SlidingWindowManager.layer_config(state, sliding_window=512)
            groups = [
                KVCacheGroup.from_layers({"layer.0": FullAttentionManager.layer_config(attention)}),
                KVCacheGroup.from_layers({"layer.1": state_layer}),
            ]
        cache_config = types.SimpleNamespace(kv_cache_groups=groups)
        host = f"192.0.2.{pcp_rank * tp_size + tp_rank + 1}"
        engine_id = f"{role}-{dp_rank}-{pcp_rank}-{tp_rank}"
        with patch.multiple(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
            get_tensor_model_parallel_rank=MagicMock(return_value=tp_rank),
            get_tensor_model_parallel_world_size=MagicMock(return_value=tp_size),
            get_pcp_group=MagicMock(return_value=types.SimpleNamespace(rank_in_group=pcp_rank, world_size=pcp_size)),
            get_ip=MagicMock(return_value=host),
        ):
            worker = MooncakeConnectorWorker(config, engine_id, cache_config)
            worker.use_sparse = False
            if role == "kv_producer":
                metadata = MooncakeAgentMetadata(engine_id, 7777, 128, [], 0, [], (0, 0), [], local_ip=host)
                worker.kv_send_thread = KVCacheSendingThread(
                    config,
                    tp_rank,
                    prefill_tp_size,
                    engine_id,
                    host,
                    worker.side_channel_port,
                    metadata,
                    threading.Event(),
                    {},
                    pcp_rank,
                )
            else:
                worker.kv_recv_thread = MagicMock()
        return worker

    def test_start_load_kv_replica_routing_and_completion(self):
        cases = [
            # PCP, P-TP, D-TP, P-DP rank, Mamba receive branch.
            (1, 2, 2, 0, False),
            (2, 2, 2, 0, False),
            (1, 4, 2, 1, False),
            (4, 4, 2, 1, False),
            (1, 2, 2, 1, True),
            (2, 2, 2, 1, True),
        ]
        for pcp_size, prefill_tp_size, decode_tp_size, dp_rank, use_mamba in cases:
            with self.subTest(pcp_size=pcp_size, prefill_tp_size=prefill_tp_size, mamba=use_mamba):
                senders: dict[int, MooncakeConnectorWorker] = {}
                handshake_metadata = {}
                for pcp_rank in range(pcp_size):
                    for tp_rank in range(prefill_tp_size):
                        worker = self._make_worker(
                            prefill_tp_size,
                            decode_tp_size,
                            tp_rank,
                            pcp_size,
                            pcp_rank,
                            dp_rank,
                            use_mamba,
                            "kv_producer",
                        )
                        self.assertNotIn(worker.handshake_port, senders)
                        senders[worker.handshake_port] = worker
                        key = (0, tp_rank) if pcp_size == 1 else (0, pcp_rank, tp_rank)
                        handshake_metadata[key] = worker.kv_send_thread.metadata
                        with (
                            patch(
                                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.zmq_ctx"
                            ) as ctx,
                            patch.object(worker.kv_send_thread, "run_busy_loop") as run_busy_loop,
                        ):
                            worker.kv_send_thread.run()
                            self.assertEqual(
                                ctx.call_args.args[1], f"tcp://{worker.side_channel_host}:{worker.handshake_port}"
                            )
                            run_busy_loop.assert_called_once()

                scheduler = MooncakeConnectorScheduler(worker.vllm_config, "prefill", worker.kv_cache_config)
                scheduler.set_xfer_handshake_metadata_from_workers(handshake_metadata)
                base_port = 31000 + dp_rank * prefill_tp_size * pcp_size
                self.assertEqual(scheduler.side_channel_port, base_port)
                self.assertEqual(set(senders), set(range(base_port, base_port + prefill_tp_size * pcp_size)))
                decoders = [
                    self._make_worker(prefill_tp_size, decode_tp_size, rank, 1, 0, 0, use_mamba, "kv_consumer")
                    for rank in range(decode_tp_size)
                ]

                # Reuse the workers across requests, with different P and D request IDs.
                for request_id in ("req-0", "req-1", "req-2", "req-3"):
                    with self.subTest(request_id=request_id):
                        request = MockRequest(
                            request_id,
                            list(range(513)),
                            {"do_remote_decode": True},
                            RequestStatus.FINISHED_LENGTH_CAPPED,
                        )
                        # Admission records the send intent that later seeds the
                        # sender tracker.
                        scheduler.update_state_after_alloc(request, MagicMock(), 0)
                        delay_free, params = scheduler.request_finished_all_groups(request, ([10, 11, 12], [30, 31]))
                        self.assertTrue(delay_free)
                        assert params is not None
                        self.assertEqual(params["remote_block_ids"], ([10, 11], [30, 31]))
                        if pcp_size == 1:
                            # Old request metadata defaults to one replica.
                            params.pop("remote_pcp_size")
                        metadata = MooncakeConnectorMetadata()
                        metadata.add_new_req(f"decode-{request_id}", ([20, 21], [40, 41]), 513, params)
                        metadata.reqs_in_batch = {f"decode-{request_id}"}
                        source_ports = set()
                        for decoder in decoders:
                            decoder.kv_recv_thread.reset_mock()
                            decoder.start_load_kv(metadata)
                            decoder.kv_recv_thread.add_request.assert_called_once()
                            pull = decoder.kv_recv_thread.add_request.call_args.kwargs
                            port = pull["remote_handshake_port"]
                            self.assertIn(port, senders)
                            source_ports.add(port)
                            self.assertEqual(pull["remote_host"], senders[port].side_channel_host)
                            self.assertEqual(pull["remote_engine_id"], senders[port].engine_id)
                            self.assertEqual(pull["request_id"], f"decode-{request_id}")
                            self.assertEqual(pull["remote_request_id"], request_id)
                            self.assertEqual(pull["local_block_ids"], ([20, 21], [40, 41]))
                            self.assertEqual(pull["remote_block_ids"], ([10, 11], [30, 31]))
                            self.assertEqual(
                                (pull["offset"], pull["tp_num_need_pulls"], pull["all_task_done"]), (0, 1, True)
                            )
                            self.assertIsNone(pull.get("remote_port_send_num"))
                            if prefill_tp_size == decode_tp_size:
                                self.assertEqual((port - base_port) % prefill_tp_size, decoder.tp_rank)
                        self.assertEqual(len(source_ports), decode_tp_size)
                        self.assertEqual(len({(port - base_port) // prefill_tp_size for port in source_ports}), 1)

                        send_metadata = scheduler.build_connector_meta(MagicMock())
                        self.assertEqual(send_metadata.send_req_ids, {request_id})
                        for port, sender in senders.items():
                            sender.start_load_kv(send_metadata)
                            send_thread = sender.kv_send_thread
                            assert send_thread is not None
                            tracker = send_thread.task_tracker
                            if port in source_ports:
                                self.assertEqual(tracker.get_and_clear_finished_requests(), set())
                                self.assertEqual(set(tracker.delayed_free_requests), {request_id})
                                # Only actual sources wait for D's DONE message.
                                tracker.update_done_task_count(request_id)
                            self.assertEqual(tracker.get_and_clear_finished_requests(), {request_id})
                            self.assertEqual(tracker.get_and_clear_finished_requests(), set())
                            self.assertFalse(tracker.delayed_free_requests)
                            self.assertFalse(tracker.reqs_to_process)

    def test_seed_task_trackers_routes_each_direction(self):
        """A mixed P/D batch must not cross-seed the two trackers."""
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.kv_send_thread = MagicMock()
        worker.kv_recv_thread = MagicMock()
        metadata = MooncakeConnectorMetadata()
        metadata.requests = {"recv": MagicMock()}
        metadata.send_req_ids = {"send"}
        metadata.requests_to_send = {"late-send": time.time()}

        worker._seed_task_trackers(metadata)

        send_tracker = worker.kv_send_thread.task_tracker
        recv_tracker = worker.kv_recv_thread.task_tracker
        self.assertEqual({c.args[0] for c in send_tracker.add_req_to_process.call_args_list}, {"send", "late-send"})
        self.assertEqual({c.args[0] for c in recv_tracker.add_req_to_process.call_args_list}, {"recv"})

    def test_send_intent_survives_until_request_finishes(self):
        """Admission seeds the sender; the finishing step can still delay free."""
        tracker = KVCacheTaskTracker()
        send_thread = MagicMock()
        send_thread.task_tracker = tracker
        send_thread.add_delayed_request.side_effect = tracker.add_delayed_request
        send_thread.add_not_transfer_request.side_effect = tracker.add_not_transfer_request

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.kv_send_thread = send_thread
        worker.kv_recv_thread = None
        worker.tp_rank = 0
        worker.pcp_rank = 0
        worker.pcp_size = 1
        worker.requests_to_send = {}
        worker._prefill_get_remote_rank = lambda req_id: [0]

        admission = MooncakeConnectorMetadata()
        admission.send_req_ids = {"req-0"}
        worker._seed_task_trackers(admission)
        self.assertIn("req-0", tracker.reqs_to_process)

        finishing = MooncakeConnectorMetadata()
        finishing.requests_to_send = {"req-0": time.time()}
        worker.start_load_kv(finishing)

        self.assertIn("req-0", tracker.delayed_free_requests)
        tracker.update_done_task_count("req-0")
        self.assertEqual(tracker.get_and_clear_finished_requests(), {"req-0"})

    def test_get_finished_follows_thread_presence(self):
        cases = [
            ("kv_producer", True, False),
            ("kv_consumer", False, True),
            ("kv_both", True, True),
        ]
        for role, has_send, has_recv in cases:
            with self.subTest(role=role):
                worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
                worker.kv_role = role
                worker.tp_rank = 1
                worker.kv_send_thread = MagicMock() if has_send else None
                worker.kv_recv_thread = MagicMock() if has_recv else None
                if has_send:
                    assert worker.kv_send_thread is not None
                    worker.kv_send_thread.get_and_clear_finished_requests.return_value = {"sent"}
                if has_recv:
                    assert worker.kv_recv_thread is not None
                    worker.kv_recv_thread.get_and_clear_finished_requests.return_value = {"received"}

                self.assertEqual(
                    worker.get_finished(),
                    ({"sent"} if has_send else set(), {"received"} if has_recv else set()),
                )

    def test_kv_both_rejects_pcp(self):
        with self.assertRaisesRegex(ValueError, "PCP only on the prefill"):
            self._make_worker(2, 2, 0, 2, 0, 0, False, "kv_both")

    def test_kv_both_rejects_asymmetric_layout(self):
        with self.assertRaisesRegex(ValueError, "kv_both requires prefill.tp_size == decode.tp_size"):
            self._make_worker(4, 2, 0, 1, 0, 0, False, "kv_both")

    def test_kv_both_accepts_symmetric_layout(self):
        worker = self._make_worker(2, 2, 0, 1, 0, 0, False, "kv_both")

        self.assertEqual(worker.kv_role, "kv_both")
        self.assertEqual(worker._prefill_tp_size, worker._decode_tp_size)
        self.assertEqual(worker._prefill_tp_size, worker.tp_size)

    def test_wait_for_transfer_threads_detects_dead_thread(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        dead_thread = MagicMock()
        dead_thread.is_alive.return_value = False

        with self.assertRaisesRegex(RuntimeError, "sender thread failed to start"):
            worker._wait_for_transfer_threads([("sender", dead_thread, threading.Event())])

    def test_start_transfer_threads_follows_kv_role(self):
        import vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector as mod

        created: dict[str, list[Any]] = {"send": [], "recv": []}

        class _FakeThread:
            def __init__(self, *args, **kwargs):
                self._ready = next((a for a in args if isinstance(a, threading.Event)), None)
                self.started = False

            def start(self):
                self.started = True
                if self._ready is not None:
                    self._ready.set()

            def is_alive(self):
                return True

        class FakeSend(_FakeThread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created["send"].append(self)

        class FakeRecv(_FakeThread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created["recv"].append(self)

        cases = [
            ("kv_producer", True, False),
            ("kv_consumer", False, True),
            ("kv_both", True, True),
        ]
        for role, expect_send, expect_recv in cases:
            with self.subTest(role=role):
                created["send"].clear()
                created["recv"].clear()
                worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
                worker.kv_role = role
                worker.kv_send_thread = None
                worker.kv_recv_thread = None
                worker.vllm_config = MagicMock()
                worker.tp_rank = 0
                worker._prefill_tp_size = 1
                worker.engine_id = "engine"
                worker.side_channel_host = "127.0.0.1"
                worker.side_channel_port = 6000
                worker.pcp_rank = 0
                worker.kv_caches = {}
                worker.tp_size = 1
                worker._prefill_pp_size = 1
                worker.engine = MagicMock()
                worker.handshake_port = 6000
                worker.kv_caches_base_addr = []
                worker.block_len_per_addr = []
                worker.block_stride_per_addr = []
                worker.addr_group_idx = []
                worker._mamba_ssm_size = (0, 0)
                worker.use_hybrid = False
                worker.use_mamba = False
                worker.hma_group_size = 1
                worker.kv_cache_config = MagicMock()
                worker._prefill_pp_layer_partition = None

                with (
                    patch.object(mod, "KVCacheSendingThread", FakeSend),
                    patch.object(mod, "KVCacheRecvingThread", FakeRecv),
                ):
                    worker._start_transfer_threads(MagicMock())

                self.assertEqual(bool(created["send"]), expect_send)
                self.assertEqual(bool(created["recv"]), expect_recv)
                self.assertTrue(all(t.started for t in created["send"] + created["recv"]))


class TestMooncakeHybridConnectorRegistration(unittest.TestCase):
    def test_dense_registration_preserves_logical_views_and_registers_storage_once(self):
        alignment = 2 * 1024 * 1024
        num_blocks = 4
        block_width = 16
        module = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"

        for layout in ("aligned_interleaved", "short_config_interleaved", "interleaved", "independent"):
            with self.subTest(layout=layout):
                backing_size = num_blocks * 2 * block_width * 2
                if layout in ("aligned_interleaved", "short_config_interleaved"):
                    raw = torch.empty(backing_size + alignment, dtype=torch.uint8)
                    offset = (-raw.data_ptr()) % alignment
                    backing = raw[offset : offset + backing_size].view(torch.float16)
                else:
                    backing = torch.empty(backing_size // 2, dtype=torch.float16)
                if layout == "independent":
                    caches = tuple(torch.empty((num_blocks, block_width), dtype=torch.float16) for _ in range(2))
                else:
                    interleaved = backing.view(num_blocks, 2, block_width)
                    caches = (interleaved[:, 0], interleaved[:, 1])
                    self.assertFalse(caches[0].is_contiguous())

                def register_nonoverlapping(ptrs, lengths):
                    ranges = sorted(zip(ptrs, lengths))
                    for (start, length), (next_start, _) in zip(ranges, ranges[1:]):
                        if start + length > next_start:
                            raise ValueError("overlapping consumer registration")

                # The old dense path registered logical payload lengths at
                # interleaved view pointers, overlapping and missing tail bytes.
                if layout != "independent":
                    with self.assertRaisesRegex(ValueError, "overlapping consumer registration"):
                        register_nonoverlapping(
                            [cache.data_ptr() for cache in caches], [cache.nbytes for cache in caches]
                        )

                worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
                worker.vllm_config = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(is_deepseek_mla=False, hf_text_config=types.SimpleNamespace())
                )
                worker.kv_cache_config = types.SimpleNamespace(
                    num_blocks=num_blocks,
                    kv_cache_tensors=[
                        types.SimpleNamespace(
                            size=backing_size // 2 if layout == "short_config_interleaved" else backing_size,
                            layers=["attn"],
                            shared_by=["attn"],
                        )
                    ],
                )
                worker.use_hybrid = worker.use_mamba = worker.use_compress = False
                worker.kv_role = "kv_consumer"
                worker.engine_id = "decode"
                worker.engine = "engine"
                worker.te_rpc_port = worker.handshake_port = worker.side_channel_port = 32000
                worker.block_size = block_width
                worker.tp_rank = 0
                worker.tp_size = worker._prefill_pp_size = worker.hma_group_size = 1
                worker._mamba_ssm_size = (0, 0)
                worker._prefill_pp_layer_partition = None
                logical_ptrs = [cache.data_ptr() for cache in caches]
                logical_strides = [cache.stride() for cache in caches]

                def ready_receiver(*args):
                    args[15].set()
                    return MagicMock()

                with (
                    patch(
                        f"{module}.global_te.register_buffer", side_effect=register_nonoverlapping
                    ) as register_buffer,
                    patch(f"{module}.KVCacheRecvingThread", side_effect=ready_receiver) as receiver,
                    patch(f"{module}.get_ip", return_value="127.0.0.1"),
                ):
                    worker.register_kv_caches({"attn": caches})

                ptrs, lengths = register_buffer.call_args.args
                expected_ranges = (
                    [(cache.data_ptr(), cache.nbytes) for cache in caches]
                    if layout == "independent"
                    else [(backing.data_ptr(), backing_size)]
                )
                if layout == "short_config_interleaved":
                    # A config smaller than the physical strided span must
                    # fall back to the actual allocation, never truncate it.
                    expected_ranges = [(backing.data_ptr(), raw.data_ptr() + raw.nbytes - backing.data_ptr())]
                self.assertEqual(list(zip(ptrs, lengths)), expected_ranges)
                if layout == "aligned_interleaved":
                    self.assertEqual(ptrs[0] % alignment, 0)
                    self.assertEqual(lengths, [backing_size])
                for cache in caches:
                    span = cache.element_size() * (
                        1 + sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))
                    )
                    self.assertTrue(
                        any(
                            start <= cache.data_ptr() and cache.data_ptr() + span <= start + length
                            for start, length in zip(ptrs, lengths)
                        )
                    )
                self.assertEqual(worker.kv_caches_base_addr, logical_ptrs)
                self.assertEqual(worker.xfer_handshake_metadata.kv_caches_base_addr, logical_ptrs)
                self.assertEqual(worker.xfer_handshake_metadata.block_lens, [block_width * 2] * 2)
                expected_strides = [cache.stride(0) * cache.element_size() for cache in caches]
                self.assertEqual(worker.xfer_handshake_metadata.block_strides, expected_strides)
                self.assertEqual(receiver.call_args.args[7:10], (logical_ptrs, [block_width * 2] * 2, expected_strides))
                self.assertEqual([cache.stride() for cache in caches], logical_strides)

    def test_dense_pull_copies_payload_without_crossing_block_gaps(self):
        """Copy strided block payloads while preserving gap bytes and validating geometry."""
        module = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"
        for local_gap, remote_gap, pulls, offset in ((1, 1, 1, 0), (2, 1, 1, 0), (0, 0, 1, 0), (2, 1, 2, 1)):
            with self.subTest(local_gap=local_gap, remote_gap=remote_gap, pulls=pulls):
                num_blocks, width = 6, 8
                local = torch.full((num_blocks, 1 + local_gap, 2, 2, 2 * pulls), -1, dtype=torch.int32)
                remote = torch.full((num_blocks, 1 + remote_gap, 2, 2, 2), -2, dtype=torch.int32)
                if local_gap:
                    local_caches = (local[:, 0], local[:, 1])
                else:
                    local_caches = tuple(
                        torch.full((num_blocks, 2, 2, 2 * pulls), -1, dtype=torch.int32) for _ in range(2)
                    )
                if remote_gap:
                    remote_caches = (remote[:, 0], remote[:, 1])
                else:
                    remote_caches = tuple(torch.empty((num_blocks, 2, 2, 2), dtype=torch.int32) for _ in range(2))
                for component, cache in enumerate(remote_caches):
                    for block in range(num_blocks):
                        cache[block].view(-1)[:] = torch.arange(width) + 1000 * component + 100 * block
                expected = [cache.clone() for cache in local_caches]
                for remote_block, local_block in zip((1, 2, 4), (2, 3, 5)):
                    for component in range(2):
                        expected[component][local_block].view(-1)[offset * width : (offset + 1) * width] = (
                            remote_caches[component][remote_block].view(-1)
                        )
                remote_before = remote.clone()

                thread = object.__new__(KVCacheRecvingThread)
                thread.remote_metadata_lock = threading.Lock()
                thread.local_engine_id = "decode"
                thread.local_handshake_port = 32000
                thread.tp_rank = 0
                thread._prefill_pp_size = 1
                thread.pp_layer_indices = [(0, 1)]
                thread.kv_caches = {"attn": local_caches}
                thread.kv_caches_base_addr = {
                    "decode": {32000: [cache.data_ptr() for cache in local_caches]},
                    "prefill": {31000: [cache.data_ptr() for cache in remote_caches]},
                }
                thread.block_len_per_addr = [cache[0].nbytes for cache in local_caches]
                thread.block_stride_per_addr = [cache.stride(0) * cache.element_size() for cache in local_caches]
                thread.remote_block_lens = {"prefill": {31000: [cache[0].nbytes for cache in remote_caches]}}
                thread.remote_block_strides = {
                    "prefill": {31000: [cache.stride(0) * cache.element_size() for cache in remote_caches]}
                }
                thread.remote_te_port = {"prefill": {31000: 7777}}
                thread.vllm_config = types.SimpleNamespace(speculative_config=None)
                thread.reformat_kv_cache = MagicMock()

                def native_read(
                    _session,
                    local_addrs,
                    remote_addrs,
                    lengths,
                    local_caches=local_caches,
                    remote_caches=remote_caches,
                ):
                    for local_addr, remote_addr, length in zip(local_addrs, remote_addrs, lengths):
                        for address, caches in ((local_addr, local_caches), (remote_addr, remote_caches)):
                            self.assertTrue(
                                any(
                                    cache.untyped_storage().data_ptr() <= address
                                    and address + length
                                    <= cache.untyped_storage().data_ptr() + cache.untyped_storage().nbytes()
                                    for cache in caches
                                )
                            )
                        ctypes.memmove(local_addr, remote_addr, length)
                    return 0

                thread.engine = types.SimpleNamespace(batch_transfer_sync_read=MagicMock(side_effect=native_read))
                request = dict(
                    request_id="decode-request",
                    remote_request_id="prefill-request",
                    remote_block_ids=[[1, 2, 4]],
                    local_block_ids=[[2, 3, 5]],
                    remote_engine_id="prefill",
                    remote_host="127.0.0.1",
                    remote_handshake_port=31000,
                    offset=offset,
                    tp_num_need_pulls=pulls,
                )
                with patch(
                    f"{module}.get_ascend_config",
                    return_value=types.SimpleNamespace(enable_kv_nz=False, enable_transpose_kv_cache_by_block=False),
                ):
                    thread._transfer_kv_cache(request)
                for actual, wanted in zip(local_caches, expected):
                    self.assertTrue(torch.equal(actual, wanted))
                if local_gap:
                    self.assertTrue(torch.all(local[:, 2:] == -1))
                self.assertTrue(torch.equal(remote, remote_before))
                lengths = thread.engine.batch_transfer_sync_read.call_args.args[3]
                self.assertEqual(len(lengths), 4 if local_gap == remote_gap == 0 else 6)
                if pulls > 1:
                    thread.reformat_kv_cache.assert_called_once()
                thread.engine.batch_transfer_sync_read.reset_mock()
                thread.remote_block_lens["prefill"][31000][0] += 1
                with self.assertRaisesRegex(ValueError, "geometry is incompatible"):
                    thread._transfer_kv_cache(request)
                thread.engine.batch_transfer_sync_read.assert_not_called()

    def test_dense_remote_metadata_retains_producer_geometry(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"
        metadata = MooncakeAgentMetadata("prefill", 7777, 128, [100, 200], 8, [64, 64], (0, 0), [256, 256])
        thread = object.__new__(KVCacheRecvingThread)
        thread.local_engine_id = "decode"
        thread.remote_metadata_lock = threading.Lock()
        thread.kv_caches_base_addr = {"prefill": {}}
        thread.remote_te_port = {"prefill": {}}
        thread.remote_block_lens = {"prefill": {}}
        thread.remote_block_strides = {"prefill": {}}
        thread.encoder = MagicMock()
        thread.decoder = MagicMock()
        thread.decoder.decode.return_value = metadata
        thread._get_remote_socket = MagicMock()
        thread._return_remote_socket = MagicMock()
        with patch(f"{module}.ensure_zmq_send"), patch(f"{module}.ensure_zmq_recv"):
            thread._get_remote_metadata("127.0.0.1", 31000)
        self.assertEqual(thread.kv_caches_base_addr["prefill"][31000], [100, 200])
        self.assertEqual(thread.remote_block_lens["prefill"][31000], [64, 64])
        self.assertEqual(thread.remote_block_strides["prefill"][31000], [256, 256])

    def test_singleton_components_share_slot_with_different_page_sizes(self):
        num_blocks = 2
        backing = torch.empty(num_blocks * (80 + 96), dtype=torch.uint8)
        descriptors = []
        kv_caches = {}
        slot_offset = 0
        for slot, block_stride in enumerate((80, 96)):
            for component, offset, width in (("kv", 0, 64), ("index", 64, 8), ("state", 0, block_stride)):
                name = f"slot.{slot}.{component}"
                descriptors.append(
                    types.SimpleNamespace(
                        size=backing.numel(),
                        layers=[name],
                        offset=slot_offset + offset,
                        layer_stride=num_blocks * block_stride,
                        block_stride=block_stride,
                    )
                )
                kv_caches[name] = backing[slot_offset + offset :].as_strided((num_blocks, width), (block_stride, 1))
            slot_offset += num_blocks * block_stride

        pages = _reconstruct_shared_pages(
            types.SimpleNamespace(num_blocks=num_blocks, kv_cache_tensors=descriptors), kv_caches
        )

        self.assertEqual(len(pages), 2)
        for slot, page in enumerate(pages):
            self.assertEqual(
                page.placements,
                ((f"slot.{slot}.kv", 0), (f"slot.{slot}.index", 64), (f"slot.{slot}.state", 0)),
            )
            self.assertEqual(page.block_stride, (80, 96)[slot])

    def test_zero_layer_stride_uses_descriptor_layers_as_shared_by(self):
        num_blocks = 2
        block_stride = 80
        layer_names = [
            "long_kv_cache",
            "indexer.k_cache",
            "state_cache",
        ]
        backing = torch.empty((num_blocks, block_stride), dtype=torch.uint8)
        other_backing = torch.empty((num_blocks, block_stride), dtype=torch.uint8)
        kv_caches = {
            layer_names[0]: backing.as_strided((num_blocks, 64), (block_stride, 1)),
            layer_names[1]: backing[:, 64:72],
            layer_names[2]: backing,
            "other_cache": other_backing,
        }

        pages = _reconstruct_shared_pages(
            types.SimpleNamespace(
                kv_cache_tensors=[
                    types.SimpleNamespace(
                        layers=layer_names,
                        layer_stride=0,
                        block_stride=block_stride,
                        offset=0,
                    ),
                    types.SimpleNamespace(
                        layers=["other_cache"],
                        layer_stride=0,
                        block_stride=block_stride,
                        offset=0,
                    ),
                ]
            ),
            kv_caches,
        )

        self.assertEqual(len(pages), 2)
        self.assertEqual(
            pages[0].placements,
            ((layer_names[0], 0), (layer_names[1], 64), (layer_names[2], 0)),
        )
        self.assertEqual(pages[0].block_stride, block_stride)
        self.assertEqual(pages[1].placements, (("other_cache", 0),))

    def test_reconstruct_shared_pages_uses_indexed_descriptor_placement(self):
        num_blocks = 2
        block_stride = 80
        layer_stride = num_blocks * block_stride
        dummy_layers = ["dummy.0", "dummy.1"]
        shared_layers = ["long_kv_cache", "indexer.k_cache"]

        backing = torch.empty(2 * layer_stride, dtype=torch.uint8)
        dummy_cache = backing.as_strided((num_blocks, block_stride), (block_stride, 1))
        long_kv_cache = backing[layer_stride:].as_strided((num_blocks, 64), (block_stride, 1))
        indexer_k_cache = backing[layer_stride + 64 :].as_strided((num_blocks, 8), (block_stride, 1))
        indexer_scale = backing[layer_stride + 72 :].as_strided((num_blocks, 2), (block_stride, 1))
        kv_caches = {
            dummy_layers[0]: dummy_cache,
            dummy_layers[1]: dummy_cache,
            shared_layers[0]: long_kv_cache,
            shared_layers[1]: (indexer_k_cache, indexer_scale),
        }
        descriptors = [
            types.SimpleNamespace(
                size=2 * layer_stride,
                layers=[dummy_layer, shared_layer],
                layer_stride=layer_stride,
                block_stride=block_stride,
                offset=0,
            )
            for dummy_layer, shared_layer in zip(dummy_layers, shared_layers)
        ]

        pages = _reconstruct_shared_pages(
            types.SimpleNamespace(
                num_blocks=num_blocks,
                kv_cache_tensors=descriptors,
            ),
            kv_caches,
        )

        shared_page = next(
            page for page in pages if {layer_name for layer_name, _ in page.placements} == set(shared_layers)
        )
        self.assertEqual(
            shared_page.placements,
            ((shared_layers[0], 0), (shared_layers[1], 64)),
        )
        self.assertEqual(shared_page.block_stride, block_stride)

    def test_dsv4_registration_reconstructs_one_entry_per_shared_page(self):
        alignment = 2 * 1024 * 1024
        num_blocks = 2
        block_stride = 80
        backing_size = num_blocks * block_stride
        raw_tensor = torch.empty(
            backing_size + alignment,
            dtype=torch.uint8,
        )
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        backing = raw_tensor[aligned_offset : aligned_offset + backing_size]

        indexer_layer = "model.layers.2.self_attn.indexer.k_cache"
        state_layer = "model.layers.2.self_attn.indexer.compressor.state_cache"
        indexer_k = backing.as_strided((num_blocks, 64), (block_stride, 1))
        indexer_scale = backing[64:].as_strided(
            (num_blocks, 16),
            (block_stride, 1),
        )
        state_cache = backing.as_strided(
            (num_blocks, 64),
            (block_stride, 1),
        )
        kv_caches = {
            indexer_layer: [indexer_k, indexer_scale],
            state_layer: [state_cache],
        }

        descriptors = [
            types.SimpleNamespace(
                size=backing_size,
                layers=[layer_name],
                layer_stride=backing_size,
                block_stride=block_stride,
                offset=0,
            )
            for layer_name in (indexer_layer, state_layer)
        ]
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                is_deepseek_mla=True,
                hf_text_config=types.SimpleNamespace(),
            )
        )
        worker.kv_cache_config = types.SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[
                types.SimpleNamespace(layer_names=[indexer_layer]),
                types.SimpleNamespace(layer_names=[state_layer]),
            ],
            kv_cache_tensors=descriptors,
        )
        worker.use_hybrid = True
        worker.use_mamba = False
        worker.use_compress = True

        class RegistrationCaptured(Exception):
            pass

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.global_te.register_buffer",
                side_effect=RegistrationCaptured,
            ),
            self.assertRaises(RegistrationCaptured),
        ):
            worker.register_kv_caches(kv_caches)

        self.assertEqual(
            worker.kv_caches_base_addr,
            [backing.data_ptr()],
        )
        self.assertEqual(worker.addr_group_idx, [[0, 1]])
        self.assertEqual(worker.block_stride_per_addr, [block_stride])
        self.assertEqual(worker.block_len_per_addr, [block_stride])
        self.assertNotIn(
            indexer_scale.data_ptr(),
            worker.kv_caches_base_addr,
        )

    def test_registration_recovers_page_base_from_runtime_offsets(self):
        alignment = 2 * 1024 * 1024
        num_blocks = 2
        block_stride = 80
        backing_size = num_blocks * block_stride
        raw_tensor = torch.empty(backing_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        backing = raw_tensor[aligned_offset : aligned_offset + backing_size]

        long_layer = "model.layers.0.self_attn.long_kv_cache"
        indexer_layer = "model.layers.0.self_attn.indexer.k_cache"
        state_layer = "model.layers.0.self_attn.indexer.compressor.state_cache"
        long_kv_cache = backing.as_strided((num_blocks, 64), (block_stride, 1))
        indexer_k_cache = backing[64:].as_strided((num_blocks, 8), (block_stride, 1))
        indexer_scale = backing[72:].as_strided((num_blocks, 2), (block_stride, 1))
        state_cache = backing.as_strided((num_blocks, block_stride), (block_stride, 1))
        kv_caches = {
            long_layer: long_kv_cache,
            indexer_layer: (indexer_k_cache, indexer_scale),
            state_layer: state_cache,
        }

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                is_deepseek_mla=True,
                hf_text_config=types.SimpleNamespace(),
            )
        )
        worker.kv_cache_config = types.SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[
                types.SimpleNamespace(layer_names=[long_layer, indexer_layer]),
                types.SimpleNamespace(layer_names=[state_layer]),
            ],
            kv_cache_tensors=[
                types.SimpleNamespace(
                    size=backing_size,
                    layers=[long_layer, indexer_layer, state_layer],
                    layer_stride=0,
                    block_stride=block_stride,
                    offset=0,
                )
            ],
        )
        worker.use_hybrid = True
        worker.use_mamba = False
        worker.use_compress = True

        class RegistrationCaptured(Exception):
            pass

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.global_te.register_buffer",
                side_effect=RegistrationCaptured,
            ) as register_buffer,
            self.assertRaises(RegistrationCaptured),
        ):
            worker.register_kv_caches(kv_caches)

        self.assertEqual(worker.kv_caches_base_addr, [backing.data_ptr()])
        self.assertEqual(worker.addr_group_idx, [[0, 1]])
        self.assertEqual(worker.block_stride_per_addr, [block_stride])
        self.assertEqual(worker.block_len_per_addr, [block_stride])
        register_buffer.assert_called_once_with([backing.data_ptr()], [backing_size])

    def test_registration_keeps_independent_pages_with_same_stride_separate(self):
        num_blocks = 2
        block_stride = 80
        layer_names = ["long_kv_cache.0", "long_kv_cache.1"]
        kv_caches = {
            layer_name: torch.empty((num_blocks, block_stride), dtype=torch.uint8) for layer_name in layer_names
        }

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                is_deepseek_mla=True,
                hf_text_config=types.SimpleNamespace(),
            )
        )
        worker.kv_cache_config = types.SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[types.SimpleNamespace(layer_names=[name]) for name in layer_names],
            kv_cache_tensors=[
                types.SimpleNamespace(
                    size=num_blocks * block_stride,
                    layers=[name],
                    layer_stride=0,
                    block_stride=block_stride,
                    offset=0,
                )
                for name in layer_names
            ],
        )
        worker.use_hybrid = True
        worker.use_mamba = False
        worker.use_compress = True

        class RegistrationCaptured(Exception):
            pass

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.global_te.register_buffer",
                side_effect=RegistrationCaptured,
            ),
            self.assertRaises(RegistrationCaptured),
        ):
            worker.register_kv_caches(kv_caches)

        self.assertEqual(
            worker.kv_caches_base_addr,
            [kv_caches[name].data_ptr() for name in layer_names],
        )
        self.assertEqual(worker.addr_group_idx, [[0], [1]])
        self.assertEqual(worker.block_stride_per_addr, [block_stride, block_stride])
        self.assertEqual(worker.block_len_per_addr, [block_stride, block_stride])

    def test_hybrid_registration_uses_configured_backing_range(self):
        alignment = 2 * 1024 * 1024
        backing_size = 4 * alignment
        layer_names = [
            "model.layers.0.self_attn",
            "model.layers.1.self_attn",
        ]
        raw_tensor = torch.empty(backing_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        backing = raw_tensor[aligned_offset : aligned_offset + backing_size]
        kv_caches = {
            layer_names[0]: backing[: 2 * alignment].view(1, -1),
            layer_names[1]: backing[alignment : 3 * alignment].view(1, -1),
        }

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                is_deepseek_mla=False,
                hf_text_config=types.SimpleNamespace(),
            )
        )
        worker.kv_cache_config = types.SimpleNamespace(
            num_blocks=1,
            kv_cache_groups=[types.SimpleNamespace(layer_names=layer_names)],
            kv_cache_tensors=[
                types.SimpleNamespace(
                    size=backing_size,
                    layers=[layer_name],
                    shared_by=[layer_name],
                    layer_stride=backing_size,
                    block_stride=2 * alignment,
                    offset=layer_idx * alignment,
                )
                for layer_idx, layer_name in enumerate(layer_names)
            ],
        )
        worker.use_hybrid = True
        worker.use_mamba = False
        worker.use_compress = True

        class RegistrationCaptured(Exception):
            pass

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector.global_te.register_buffer",
                side_effect=RegistrationCaptured,
            ) as register_buffer,
            self.assertRaises(RegistrationCaptured),
        ):
            worker.register_kv_caches(kv_caches)

        register_buffer.assert_called_once_with(
            [backing.data_ptr()],
            [backing_size],
        )


class TestMooncakeHybridConnectorScheduler(unittest.TestCase):
    def _make_scheduler(self):
        scheduler = object.__new__(MooncakeConnectorScheduler)
        scheduler.use_hybrid = True
        scheduler.use_compress = True
        scheduler.num_swa_blocks = [0, 2]
        # C4 exposes a 512-token logical block backed by one 128-token page.
        scheduler.group_block_size = [512, 128]
        scheduler._reqs_need_send = {}
        scheduler.block_size = 128
        scheduler.engine_id = "engine"
        scheduler.side_channel_host = "127.0.0.1"
        scheduler.side_channel_port = 12345
        scheduler.tp_size = 1
        scheduler.pcp_size = 1
        scheduler.multi_nodes_meta_mapping = {}
        return scheduler

    def test_send_intent_only_for_remote_decode(self):
        scheduler = self._make_scheduler()
        scheduler._reqs_need_recv = {}
        scheduler._reqs_in_batch = set()
        scheduler._reqs_send_intent = set()

        decode_req = MockRequest(
            "send-req",
            prompt_token_ids=list(range(8)),
            kv_transfer_params={"do_remote_decode": True},
            status=RequestStatus.RUNNING,
        )
        prefill_req = MockRequest(
            "recv-req",
            prompt_token_ids=list(range(8)),
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": ([1],),
                "remote_engine_id": "engine",
                "remote_host": "127.0.0.1",
                "remote_port": 1,
                "remote_request_id": "remote-req",
            },
            status=RequestStatus.RUNNING,
        )
        scheduler.update_state_after_alloc(decode_req, MagicMock(), 0)
        scheduler.update_state_after_alloc(prefill_req, MagicMock(), 1)

        meta = scheduler.build_connector_meta(MagicMock())

        self.assertEqual(meta.send_req_ids, {"send-req"})
        self.assertEqual(set(meta.requests), {"recv-req"})
        self.assertEqual(scheduler._reqs_send_intent, set())

    def test_compute_transfer_block_ids_trims_swa_groups(self):
        scheduler = self._make_scheduler()
        block_ids = (list(range(10)), [100, 101, 102, 103])

        transfer_block_ids = scheduler._compute_transfer_block_ids(block_ids, prompt_len=129)

        self.assertEqual(transfer_block_ids, ([0], [100, 101]))

    def test_compute_transfer_block_ids_preserves_circular_groups(self):
        scheduler = self._make_scheduler()
        scheduler.kv_cache_specs = [
            [types.SimpleNamespace(is_circular=True)],
            [types.SimpleNamespace(is_circular=False)],
        ]
        block_ids = (list(range(10)), [100, 101, 102, 103])

        transfer_block_ids = scheduler._compute_transfer_block_ids(block_ids, prompt_len=129)

        self.assertEqual(transfer_block_ids, (list(range(10)), [100, 101]))

    def test_request_finished_preserves_group_layout_with_pcp(self):
        scheduler = self._make_scheduler()
        scheduler.group_block_size = [512, 16384, 128]
        scheduler.num_swa_blocks = [0, 0, 2]
        request = MockRequest(
            "req-compressed",
            prompt_token_ids=list(range(513)),
            kv_transfer_params={"do_remote_decode": True},
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
        )

        for pcp_size in (1, 2, 4):
            with self.subTest(pcp_size=pcp_size):
                scheduler.pcp_size = pcp_size
                delay_free, params = scheduler.request_finished_all_groups(
                    request,
                    ([10, 11, 12], [20, 21], [30, 31, 32, 33, 34, 35]),
                )
                self.assertTrue(delay_free)
                self.assertIsNotNone(params)
                assert params is not None
                self.assertEqual(params["remote_block_ids"], ([10, 11], [20], [33, 34]))
                self.assertEqual(params["remote_pcp_size"], pcp_size)
                self.assertEqual(params["remote_ptp_size"], scheduler.tp_size)
                self.assertIn(request.request_id, scheduler._reqs_need_send)
                # This unused compatibility field remains in the legacy physical-block unit.
                self.assertEqual(params["num_prompt_blocks"], 5)

    def test_request_finished_trims_before_swa_clip(self):
        scheduler = self._make_scheduler()
        request = MockRequest(
            "req1",
            prompt_token_ids=list(range(129)),
            kv_transfer_params={"do_remote_decode": True},
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
        )
        block_ids = (list(range(10)), [100, 101, 102, 103])

        delay_free, params = scheduler.request_finished_all_groups(request, block_ids)

        self.assertTrue(delay_free)
        self.assertIsNotNone(params)
        self.assertEqual(params["remote_block_ids"], ([0], [100, 101]))
        self.assertEqual(params["num_prompt_blocks"], 2)
        self.assertIn("req1", scheduler._reqs_need_send)

    def test_request_finished_uses_num_prompt_tokens(self):
        scheduler = self._make_scheduler()
        request = MockRequest(
            "req1",
            prompt_token_ids=None,
            kv_transfer_params={"do_remote_decode": True},
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            num_prompt_tokens=129,
        )
        block_ids = (list(range(10)), [100, 101, 102, 103])

        delay_free, params = scheduler.request_finished_all_groups(request, block_ids)

        self.assertTrue(delay_free)
        self.assertIsNotNone(params)
        self.assertEqual(params["remote_block_ids"], ([0], [100, 101]))
        self.assertEqual(params["num_prompt_blocks"], 2)


class TestMooncakeHybridConnectorLoadedGroups(unittest.TestCase):
    def test_loaded_group_ids_hook_is_version_gated(self):
        self.assertIn("get_loaded_kv_cache_group_ids", MooncakeConnector.__dict__)
