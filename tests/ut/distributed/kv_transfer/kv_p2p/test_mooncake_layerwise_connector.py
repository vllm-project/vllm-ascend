import asyncio
import contextlib
import ctypes
import importlib.util
import inspect
import os
import sys
import threading
import types
import unittest
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import msgspec
import pytest
import torch
from zmq.constants import DONTWAIT, EADDRINUSE, POLLIN, REP, REQ, ROUTER
from zmq.error import ZMQError
from zmq.sugar.context import Context

fake_engine = types.ModuleType("mooncake.engine")
fake_engine.TransferEngine = MagicMock()  # type: ignore[attr-defined]
sys.modules["mooncake.engine"] = fake_engine
fake_torch_npu = types.ModuleType("torch_npu")
fake_torch_npu.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
fake_torch_npu.npu = MagicMock()  # type: ignore[attr-defined]
fake_torch_npu.npu.is_available.return_value = False
fake_torch_npu.npu.current_device = MagicMock(return_value=0)  # type: ignore[attr-defined]
fake_torch_npu.npu.Stream = MagicMock  # type: ignore[attr-defined]
fake_torch_npu.npu_fusion_attention = MagicMock()  # type: ignore[attr-defined]
sys.modules.setdefault("torch_npu", fake_torch_npu)
torch.npu = fake_torch_npu.npu  # type: ignore[attr-defined]
fake_uvloop = types.ModuleType("uvloop")
fake_uvloop.__spec__ = importlib.util.spec_from_loader("uvloop", loader=None)
sys.modules.setdefault("uvloop", fake_uvloop)

# Clean up stale mock modules installed by other test files
# (e.g., ascend_store/_mock_deps.py) that replace real kv_transfer
# subpackages with MagicMock/fake modules, breaking our imports.
# We save the removed modules so we can restore them after our imports
# complete, so other test files (ascend_store) still see their mocks.
_kv_xfer = "vllm_ascend.distributed.kv_transfer"
_vllm_kv_xfer = "vllm.distributed.kv_transfer"
_saved_modules: dict[str, types.ModuleType] = {}
_to_remove = []
for k in list(sys.modules):
    if k.startswith(_kv_xfer):
        suffix = k[len(_kv_xfer) :]
        if suffix == "" or suffix.startswith(".utils") or suffix.startswith(".kv_p2p"):
            _to_remove.append(k)
    elif k.startswith(_vllm_kv_xfer):
        _to_remove.append(k)
for _m in _to_remove:
    _saved_modules[_m] = sys.modules.pop(_m)


from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_layerwise_connector as layerwise  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (  # noqa: E402
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
    KVConnectorRole,
    LayerMetadata,
    MLAAttentionSpec,
    MooncakeAgentMetadata,
    MooncakeLayerwiseConnector,
    MooncakeLayerwiseConnectorMetadata,
    MooncakeLayerwiseConnectorScheduler,
    MooncakeLayerwiseConnectorWorker,
    ReqMeta,
    SendReqInfo,
    SendTask,
    UniformTypeKVCacheSpecs,
    ensure_zmq_recv,
    ensure_zmq_send,
    group_concurrent_contiguous,
    string_to_int64_hash,
    zmq_ctx,
)

# Restore the mocked modules so other test files still work correctly.
# For keys that our real import loaded, overwrite with the saved mock.
for _k, _v in _saved_modules.items():
    sys.modules[_k] = _v

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector  # noqa: E402

from vllm_ascend.utils import vllm_version_is  # noqa: E402

# The deferred-finalize hook only exists on the newer connector API; the
# release lane finalizes inside post_forward().
DEFERS_FINALIZE = "defer_finalize" in inspect.signature(ActiveKVConnector.post_forward).parameters

GET_META_MSG = b"get_meta_msg"
DONE_SENDING_MSG = b"done_sending_msg"
FAILED_SENDING_MSG = b"failed_sending_msg"
TRANSFER_A = "a" * 32
TRANSFER_B = "b" * 32


def _layerwise_config():
    return SimpleNamespace(pd_tp_ratio=1, num_head_replica=1, pd_head_ratio=1, kv_transfer_timeout_seconds=360.0)


@pytest.fixture(autouse=True)
def _mock_layerwise_ascend_config():
    with patch.object(layerwise, "get_ascend_config", return_value=_layerwise_config()):
        yield


def _make_layer_metadata(**overrides):
    defaults = dict(
        tensor_group_idx=[0],
        kv_caches_base_addr=[1000, 2000],
        block_len=[1024],
        block_size_scale=[1],
    )
    defaults.update(overrides)
    return LayerMetadata(**defaults)


def _make_mock_kv_cache_config(block_size=16):
    kv_cache_spec = MagicMock()
    kv_cache_spec.block_size = block_size
    group_spec = MagicMock()
    group_spec.kv_cache_spec = kv_cache_spec
    group_spec.layer_names = ["layer0"]
    kv_cache_config = MagicMock()
    kv_cache_config.kv_cache_groups = [group_spec]
    return kv_cache_config


def _make_prefill_worker(block_sizes, *, tp=(1, 0), pcp=(1, 0), dcp=(1, 0), heads=8, mla=False):
    worker, _ = _make_worker_for_cache_write_event_test()
    worker.tp_size, worker.tp_rank = tp
    worker.pcp_size, worker.pcp_rank = pcp
    worker.dcp_size, worker.dcp_rank = dcp
    worker.total_num_kv_heads = heads
    worker.use_mla = mla
    worker.num_kv_cache_groups = len(block_sizes)
    worker.block_size = block_sizes
    worker.kv_cache_specs = [SimpleNamespace(block_size=size) for size in block_sizes]
    worker.kernel_block_size_scale = [1] * len(block_sizes)
    worker.attn_resharding_group_idx = set()
    return worker


def _prefill_metadata(blocks, params, prompt_len, *, computed=None, transferred=0):
    metadata = MooncakeLayerwiseConnectorMetadata()
    computed = prompt_len if computed is None else computed
    metadata.add_new_req(
        "req",
        blocks,
        params,
        prompt_len=prompt_len,
        chunk_finish=computed == prompt_len,
        remote_cache_tokens=params.get("remote_cached_tokens", 0),
        local_computed_tokens=computed,
        local_transed_tokens=transferred,
    )
    return metadata


def _completion_peer(port, transfer_id):
    return SimpleNamespace(
        remote_host="127.0.0.1", remote_port=port, trans_count=[1], chunk_finish=True, layerwise_transfer_id=transfer_id
    )


def _make_shutdown_worker(timeout, *, sender=None, receiver=None):
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.kv_transfer_timeout_seconds = timeout
    worker.kv_send_layer_thread = sender
    worker.kv_recv_layer_thread = receiver
    worker._shutdown_complete = False
    return worker


class TestKVCacheSendingLayerThread(unittest.TestCase):
    def _process_layer(self, task):
        completed = self.thread._handle_request(task)
        if completed:
            self.thread._notify_batch(task.layer_name, completed)

    def setUp(self):
        world = patch.object(layerwise, "get_world_group", return_value=SimpleNamespace(local_rank=0))
        world.start()
        self.addCleanup(world.stop)
        self.engine = MagicMock()
        self.engine.register_memory.return_value = 0
        self.engine.batch_transfer_sync_write.return_value = 1
        fake_stream = MagicMock(name="FakeStream")
        fake_stream.synchronize = MagicMock()

        self.first_kv_cache = torch.zeros((2, 2, 2, 8), dtype=torch.float32, device="cpu")

        self.ready_event = threading.Event()

        self.fake_k_buffer = MagicMock()
        self.fake_v_buffer = MagicMock()
        fake_resharding_stream = MagicMock()

        self.layer_metadata = {
            "layer0": _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[1000, 2000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
            "layer1": _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[3000, 4000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
            "layer2": _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[5000, 6000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
        }

        self.vllm_config = MagicMock()
        self.vllm_config.cache_config.mamba_cache_mode = None
        self.vllm_config.speculative_config = None

        self.kv_cache_config = _make_mock_kv_cache_config()
        self.kv_cache_specs = [MagicMock(block_size=16)]

        self.key = torch.zeros((4, 8), dtype=torch.float32)
        self.value = torch.zeros((4, 8), dtype=torch.float32)
        self.thread = KVCacheSendingLayerThread(
            engine=self.engine,
            vllm_config=self.vllm_config,
            kv_cache_config=self.kv_cache_config,
            kv_cache_specs=self.kv_cache_specs,
            attn_resharding_group_idx=set(),
            total_layers=3,
            ready_event=self.ready_event,
            tp_size=1,
            tp_rank=0,
            pd_head_ratio=1,
            num_head_replica=1,
            layer_metadata=self.layer_metadata,
            use_mla=True,
            use_attn_mamba_hybrid=False,
            k_buffer=self.fake_k_buffer,
            v_buffer=self.fake_v_buffer,
            enable_kv_quant=False,
            enable_c8_quant=False,
            resharding_stream=fake_resharding_stream,
            callback_func=MagicMock(),
        )

        self.req_meta_base = ReqMeta(
            local_block_ids=[[5, 8]],
            token_ids=[1, 2, 3],
            remote_block_ids=[[10, 20]],
            remote_block_size=[[16]],
            remote_engine_id="remote_engine",
            remote_host="127.0.0.1",
            remote_port=7777,
            remote_te_rpc_port=6000,
            remote_layer_metadata={
                "layer0": _make_layer_metadata(
                    kv_caches_base_addr=[4000, 8000],
                    block_len=[64, 64],
                    block_size_scale=[1, 1],
                ),
            },
            metaserver="http://dummy",
            remote_tp_size=8,
            remote_pcp_size=1,
            remote_dcp_size=1,
            chunk_finish=False,
        )

    def _queue_final_group(self, worker, metadata):
        self.thread.total_layers = 1
        worker.kv_send_layer_thread = self.thread
        worker.layer_metadata = self.thread.layer_metadata
        worker.layer_metadata["layer0"].tensor_group_idx = [worker.num_kv_cache_groups - 1]
        worker._cache_write_events[0] = MagicMock()
        worker.save_kv_layer("layer0", [], None, metadata)
        return self.thread.send_queue.get_nowait()

    def _send_params(self, sizes, blocks, *, tp=1, transfer_id=TRANSFER_A, cached=0):
        return dict(
            vars(self.req_meta_base),
            remote_block_ids=blocks,
            remote_block_size=sizes,
            remote_tp_size=tp,
            layerwise_transfer_id=transfer_id,
            remote_cached_tokens=cached,
        )

    def test_pcp_signals_once_when_final_group_has_no_write(self):
        # A prefix hit, a cold prompt, and a final chunk after both groups wrote earlier.
        for rank, cached, length, transferred, expected in (
            (0, 16, 24, 0, [7]),
            (1, 0, 16, 0, [6]),
            (1, 0, 33, 32, []),
        ):
            with self.subTest(rank=rank, cached=cached, transferred=transferred):
                self.thread.callback_func.reset_mock()
                worker = _make_prefill_worker([8, 16], pcp=(2, rank))
                if transferred:
                    # Completion-only layers must skip quantization of empty blocks.
                    worker.enable_kv_quant = True
                    worker.vllm_config.quant_config = SimpleNamespace(kvcache_quant_layers=[0])
                    worker.attn_resharding_group_idx = {1}
                    worker.k_buffer = torch.empty(1)
                params = self._send_params([8, 16], [[10, 11, 12, 13, 14], [20, 21, 22]], cached=cached)
                metadata = _prefill_metadata([[5, 6, 7, 8, 9], [30, 31, 32]], params, length, transferred=transferred)
                self._check_completion_only(worker, metadata, expected)

    def _check_completion_only(self, worker, metadata, first_group):
        worker.prepare_layerwise_step(metadata)
        mapped = metadata.requests["req"]
        self.assertEqual(mapped.local_block_ids, [first_group, []])
        self.assertEqual(mapped.trans_count, [2, 2])
        task = self._queue_final_group(worker, metadata)
        self.assertFalse(task.send_request)
        self._process_layer(task)
        self.engine.batch_transfer_sync_write.assert_not_called()
        self.thread.callback_func.assert_called_once_with("req", mapped, 1, trans_flag=True)

    def test_hybrid_mamba_writers_report_even_without_final_attention_blocks(self):
        # P0 and P1 each own half the Mamba state for D0. Only one writes
        # attention KV, but D must wait for both, including failed sends.
        for rank in range(8):
            with self.subTest(rank=rank):
                self.thread.callback_func.reset_mock()
                worker = _make_prefill_worker([16, 16], tp=(8, rank), heads=2)
                worker.kv_cache_specs[0] = MagicMock(spec=MambaSpec)
                params = self._send_params([16, 16], [[10], [20]], tp=4, transfer_id=TRANSFER_B)
                metadata = _prefill_metadata([[5], [8]], params, 16)
                worker.prepare_layerwise_step(metadata)
                mapped = metadata.requests["req"]
                self.assertEqual(mapped.remote_port, self.req_meta_base.remote_port + rank // 2)
                self.assertEqual(mapped.local_block_ids, [[5], [8] if rank % 2 else []])
                self.assertEqual(mapped.trans_count, [2, 2])
                self.thread._transfer_kv_cache = MagicMock()
                if rank % 2 == 0:
                    self.thread.failed_reqs.add("req")
                self._process_layer(self._queue_final_group(worker, metadata))
                self.thread.callback_func.assert_called_once_with("req", mapped, 1, trans_flag=bool(rank % 2))

    def test_reused_request_keeps_failure_of_new_transfer(self):
        worker, metadata = _make_worker_for_cache_write_event_test()
        worker.kv_send_layer_thread = self.thread
        worker.attn_resharding_group_idx = set()
        self.thread.total_layers = 1
        self.thread._transfer_kv_cache = MagicMock()
        self.thread.failed_reqs.update({"aborted", "req"})
        metadata.requests.clear()
        metadata.finished_req_ids = {"aborted", "req"}
        worker.prepare_layerwise_step(metadata)
        self.assertFalse(self.thread.failed_reqs)

        req = self.req_meta_base
        req.layerwise_transfer_id = TRANSFER_A
        for final in (False, True):
            req.chunk_finish = final
            task = SendTask(layer_idx=0, layer_name="layer0")
            (task.send_request if final else task.failed_requests)["req"] = req
            self.thread.send_queue.put(task)
            self._process_layer(self.thread.send_queue.get_nowait())
            if not final:
                worker.get_finished(metadata.finished_req_ids)
        self.thread.callback_func.assert_called_once_with("req", req, 0, trans_flag=False)

    def test_stacked_pcp_dcp_maps_each_mla_block_once_per_decode_replica(self):
        # TP2 + PCP2. MRV2 sorts each DCP group by global rank before
        # assigning slots: [[0, 2], [1, 3]] for DCP2, [[0, 1, 2, 3]] for DCP4.
        for dcp, decode_tp, decode_dcp in ((2, 1, 1), (2, 2, 1), (2, 2, 2), (4, 1, 1), (4, 2, 2)):
            with self.subTest(dcp=dcp, decode_tp=decode_tp, decode_dcp=decode_dcp):
                writes = []
                for rank in range(4):
                    pcp_rank, tp_rank = divmod(rank, 2)
                    dcp_rank = pcp_rank if dcp == 2 else rank
                    worker = _make_prefill_worker(
                        [128], tp=(2, tp_rank), pcp=(2, pcp_rank), dcp=(dcp, dcp_rank), heads=1, mla=True
                    )
                    params = self._send_params(
                        [128], [list(range(10, 10 + 8 // decode_dcp))], tp=decode_tp, transfer_id=TRANSFER_B
                    )
                    params["remote_dcp_size"] = decode_dcp
                    metadata = _prefill_metadata([list(range(20, 20 + 8 // dcp))], params, 8 * 128)
                    mapped = worker._map_send_request("req", metadata.requests["req"])
                    if mapped is None:
                        continue
                    replica, dst_rank = divmod(mapped.remote_port - params["remote_port"], decode_dcp)
                    self.assertEqual(mapped.trans_count, [dcp // decode_dcp])
                    for src, dst in zip(mapped.local_block_ids[0], mapped.remote_block_ids[0], strict=True):
                        block = (src - 20) * dcp + dcp_rank
                        self.assertEqual((dst - 10) * decode_dcp + dst_rank, block)
                        writes.append((replica, block))
                self.assertCountEqual(writes, [(r, b) for r in range(decode_tp // decode_dcp) for b in range(8)])

    def test_stacked_pcp_dcp_signals_once_for_an_earlier_chunk(self):
        # After a prefix hit, shard 1 wrote blocks 1 and 3. Only shard 0
        # writes block 4 in the final chunk. Both shards owe one DONE.
        worker = _make_prefill_worker([128, 128], tp=(2, 1), pcp=(2, 1), dcp=(2, 1), heads=1, mla=True)
        params = self._send_params(
            [128, 128], [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], transfer_id=TRANSFER_B, cached=128
        )
        metadata = _prefill_metadata([[5, 6, 7], [8, 9, 10]], params, 513, transferred=512)
        self._check_completion_only(worker, metadata, [])

    def test_dcp_sender_waits_for_global_final_chunk(self):
        # Rank 1 owns only block 1. The scheduler can preempt after 256
        # tokens and reissue that block from a new allocation on resume.
        worker = _make_prefill_worker([128], tp=(2, 1), dcp=(2, 1), heads=1, mla=True)
        params = self._send_params([128], [[10, 11, 12]])

        def send_chunk(computed, transferred, blocks):
            metadata = _prefill_metadata([blocks], params, 257, computed=computed, transferred=transferred)
            worker.prepare_layerwise_step(metadata)
            self._process_layer(self._queue_final_group(worker, metadata))
            return metadata.requests["req"]

        for resumed, failed in ((False, False), (True, False), (False, True)):
            with self.subTest(resumed=resumed, failed=failed):
                self.thread.callback_func.reset_mock()
                write = self.engine.batch_transfer_sync_write
                write.reset_mock()
                write.return_value = -1 if failed else 0
                first = send_chunk(256, 0, [5])
                self.assertEqual(first.local_block_ids, [[5]])
                write.assert_called_once()
                self.thread.callback_func.assert_not_called()
                write.return_value = 0
                final = send_chunk(257, 0, [8, 9]) if resumed else send_chunk(257, 256, [5, 6])
                self.assertEqual(final.local_block_ids, [[8]] if resumed else [[]])
                self.assertEqual(final.trans_count, [2])
                self.assertEqual(write.call_count, 2 if resumed else 1)
                self.thread.callback_func.assert_called_once_with("req", final, 0, trans_flag=not failed)
                self.assertFalse(self.thread.failed_reqs)

    def test_chunked_prefill_expands_decode_blocks_once(self):
        worker = _make_prefill_worker([128])
        params = self._send_params([256], [[5, 6]])
        for offset, expected in ((0, [10, 11]), (256, [12, 13])):
            metadata = _prefill_metadata([[1, 2, 3, 4]], params, 512, computed=offset + 256, transferred=offset)
            worker.prepare_layerwise_step(metadata)
            self.assertEqual(metadata.requests["req"].remote_block_ids, [expected])
        self.assertEqual(params["remote_block_ids"], [[5, 6]])

    def test_chunked_mla_prefill_keeps_the_same_sender_after_batch_reordering(self):
        worker = _make_prefill_worker([128], tp=(8, 0), heads=1, mla=True)
        params = self._send_params([128], [[21, 22]])
        for transferred in (0, 128):
            with self.subTest(transferred=transferred):
                ranks = []
                for rank in range(worker.tp_size):
                    worker.tp_rank = rank
                    metadata = _prefill_metadata(
                        [[11, 12]], params, 256, computed=transferred + 128, transferred=transferred
                    )
                    if worker._get_kv_split_metadata(metadata.requests["req"], "req", 0):
                        ranks.append(rank)
                self.assertEqual(ranks, [int(TRANSFER_A, 16) % 8])

    def test_ack_loss_does_not_block_other_decoders_next_step_or_shutdown(self):
        worker = _make_shutdown_worker(2, sender=self.thread)
        worker.side_channel_host, worker.handshake_port, worker.timeout = "127.0.0.1", 1234, 10
        self.thread.callback_func = worker.send_done_send_signal
        before = set(threading.enumerate())
        make_socket = layerwise.make_zmq_socket
        sockets = []

        def connect(*args, **kwargs):
            socket = make_socket(*args, **kwargs)
            sockets.append(socket)
            return socket

        with (
            Context() as ctx,
            ctx.socket(ROUTER) as silent,
            ctx.socket(REP) as healthy,
            patch.object(layerwise, "make_zmq_socket", connect),
            patch.object(self.thread, "_transfer_kv_cache", return_value=None),
        ):
            stalled = _completion_peer(silent.bind_to_random_port("tcp://127.0.0.1"), TRANSFER_A)
            peer = _completion_peer(healthy.bind_to_random_port("tcp://127.0.0.1"), TRANSFER_B)
            task = SendTask(
                send_request={**{f"req-{i}": stalled for i in range(16)}, "healthy-12345678": peer},
                layer_idx=2,
                layer_name="layer2",
                source_released=threading.Event(),
            )
            self.thread.start_and_wait()
            try:
                self.thread.send_queue.put(task)
                self.assertTrue(silent.poll(2000, POLLIN))
                self.assertTrue(healthy.poll(2000, POLLIN))
                self.assertEqual(msgspec.msgpack.decode(healthy.recv())[1], "healthy")
                healthy.send(b"ACK")
                self.assertTrue(task.source_released.is_set())
                next_step = SendTask(layer_idx=0, layer_name="layer0", source_released=threading.Event())
                self.thread.send_queue.put(next_step)
                self.assertTrue(next_step.source_released.wait(1))
            finally:
                worker.shutdown()

        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.thread.send_queue.unfinished_tasks, 0)
        self.assertEqual(len(sockets), 17)
        self.assertTrue(all(socket.closed for socket in sockets))
        self.assertFalse(any(t.name == "MooncakeNotify" for t in set(threading.enumerate()) - before))

    def test_sender_startup_propagates_device_initialization_failure(self):
        error = RuntimeError("device unavailable")
        self.addCleanup(self.thread.shutdown, timeout=2)
        with (
            patch.object(torch.npu, "set_device", side_effect=error),
            self.assertRaisesRegex(RuntimeError, "Failed to start Mooncake KVCacheSendingLayerThread") as failed,
        ):
            self.thread.start_and_wait()
        self.thread.shutdown(timeout=2)
        self.assertIs(failed.exception.__cause__, error)
        self.assertFalse(self.thread.is_alive())

    def test_idle_sender_stops_even_with_sub_poll_transfer_deadline(self):
        worker = _make_shutdown_worker(0.001, sender=self.thread)
        polling = threading.Event()
        get = self.thread.send_queue.get

        def observe_get(*args, **kwargs):
            polling.set()
            return get(*args, **kwargs)

        with patch.object(self.thread.send_queue, "get", side_effect=observe_get):
            self.addCleanup(self.thread.shutdown, timeout=2)
            self.thread.start_and_wait()
            self.assertTrue(polling.wait(2))
            worker.shutdown()
            self.assertFalse(self.thread.is_alive())
            self.engine.batch_transfer_sync_write.assert_not_called()

    @contextlib.contextmanager
    def _block_sender_at_layer(self, layer_idx):
        active, release = threading.Event(), threading.Event()

        def transfer(task):
            if task.layer_idx == layer_idx:
                active.set()
                release.wait(2)

        with patch.object(self.thread, "_transfer_kv_cache", side_effect=transfer):
            self.thread.start()
            try:
                yield active, release
            finally:
                release.set()
                self.thread.shutdown(timeout=2)

    def test_wait_for_save_protects_sources_until_last_transfer_finishes(self):
        worker = _make_shutdown_worker(0.02, sender=self.thread)
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector._is_kv_producer = True
        connector.connector_worker = worker
        first, last = threading.Event(), threading.Event()
        worker._last_source_release = last

        with self._block_sender_at_layer(1) as (active, release):
            self.thread.send_queue.put(SendTask(layer_idx=0, source_released=first))
            self.thread.send_queue.put(SendTask(layer_idx=1, source_released=last))
            self.assertTrue(active.wait(2))
            self.assertTrue(first.is_set())
            with self.assertRaisesRegex(RuntimeError, "finish reading prefill KV"):
                connector.wait_for_save()
            self.assertIs(worker._last_source_release, last)
            release.set()
            worker.kv_transfer_timeout_seconds = 2
            connector.wait_for_save()
            self.assertTrue(last.is_set())
            self.assertIsNone(worker._last_source_release)

    def test_shutdown_refuses_to_release_an_active_sender(self):
        with self._block_sender_at_layer(0) as (active, _):
            self.thread.send_queue.put(SendTask(layer_idx=0, layer_name="layer0"))
            self.assertTrue(active.wait(2))
            with self.assertRaisesRegex(RuntimeError, "retaining registered KV buffers"):
                self.thread.shutdown(timeout=0.01)
            self.assertTrue(self.thread.is_alive())
        self.assertFalse(self.thread.is_alive())

    @staticmethod
    def _tensor_metadata(parts):
        return LayerMetadata(
            tensor_group_idx=[0, 0],
            kv_caches_base_addr=[part.data_ptr() for part in parts],
            block_len=[part[0].nbytes for part in parts],
            block_size_scale=[1, 1],
            block_stride=[part.stride(0) * part.element_size() for part in parts],
        )

    def _copy_blocks(self, task):
        addresses = self.thread.get_transfer_meta(task, "req", self.req_meta_base, "layer0", 0)
        for src, dst, length in zip(*addresses, strict=True):
            ctypes.memmove(dst, src, length)

    def test_transfer_preserves_interleaved_kv_blocks_and_unselected_memory(self):
        def layout(tensor, interleaved):
            if interleaved:
                return tensor.view(8, 2, 4, 1, 2).transpose(0, 1)
            return tensor.view(2, 8, 4, 1, 2)

        for source_interleaved, destination_interleaved in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(source=source_interleaved, destination=destination_interleaved):
                source = torch.arange(2 * 8 * 4 * 2, dtype=torch.float32)
                destination = torch.full_like(source, -1)
                source = layout(source, source_interleaved)
                destination = layout(destination, destination_interleaved)
                self.thread.layer_metadata = {"layer0": self._tensor_metadata(source)}
                req_meta = self.req_meta_base
                req_meta.local_block_ids = [[1, 2, 4]]
                req_meta.remote_block_ids = [[2, 3, 5]]
                req_meta.remote_layer_metadata = {"layer0": self._tensor_metadata(destination)}
                # Older peers omit stride and are supported for contiguous layouts.
                if not destination_interleaved:
                    req_meta.remote_layer_metadata["layer0"].block_stride = []
                task = SendTask(send_request={"req": req_meta}, layer_idx=0, layer_name="layer0")
                self._copy_blocks(task)

                torch.testing.assert_close(destination[:, [2, 3, 5]], source[:, [1, 2, 4]])
                assert torch.all(destination[:, [0, 1, 4, 6, 7]] == -1)

    def test_mamba_transfer_preserves_padding_other_pages_and_tp_shards(self):
        # Each page holds two conv rows (Q, K, V), an SSM state and trailing padding.
        def metadata(pages, shards):
            conv = pages[:, : 12 * shards]
            ssm = pages[:, 12 * shards : 16 * shards]
            return self._tensor_metadata((conv, ssm))

        source = torch.arange(8 * 20, dtype=torch.float32).view(8, 20)
        self.thread.layer_metadata = {"layer0": metadata(source, 1)}
        self.thread.kv_cache_specs = [
            MambaSpec(block_size=16, shapes=((2, 6), (1, 2, 2)), dtypes=(torch.float32, torch.float32))
        ]
        self.thread.mamba_cache_mode = "align"
        self.thread.num_speculative_tokens = 1
        req = self.req_meta_base
        req.local_block_ids = [[1, 2, 3]]
        req.remote_block_ids = [[4, 5, 6]]
        req.remote_tp_size = 1
        for ratio, rank in ((1, 0), (2, 0), (2, 1)):
            with self.subTest(tp_ratio=ratio, rank=rank):
                self.thread.tp_size, self.thread.tp_rank = ratio, rank
                self.vllm_config.model_config.hf_text_config = SimpleNamespace(
                    linear_key_head_dim=2,
                    linear_num_key_heads=ratio,
                    linear_value_head_dim=2,
                    linear_num_value_heads=ratio,
                )
                destination = torch.full((8, 40), -1, dtype=torch.float32)
                req.remote_layer_metadata = {"layer0": metadata(destination, ratio)}
                expected = destination.clone()
                expected[5, : 12 * ratio].view(2, 3, ratio, 2)[:, :, rank] = source[2, :12].view(2, 3, 2)
                expected[5, 12 * ratio : 16 * ratio].view(ratio, 4)[rank] = source[2, 12:16]
                self._copy_blocks(SendTask())
                torch.testing.assert_close(destination, expected)

    def _copy_staged_blocks(self, local_lengths, remote_lengths, **buffers):
        destination = torch.full((8, 2, 64), -1, dtype=torch.int8)
        self.thread.layer_metadata = {"layer0": _make_layer_metadata(block_len=local_lengths)}
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[1, 2]]
        parts = [destination[:, i, :length] for i, length in enumerate(remote_lengths)]
        req_meta.remote_layer_metadata = {"layer0": self._tensor_metadata(parts)}
        task = SendTask(
            send_request={"req": req_meta}, layer_name="layer0", group_rearrange_block_ids=[[5, 6]], **buffers
        )
        self._copy_blocks(task)
        assert torch.all(destination[[0, 3, 4, 5, 6, 7]] == -1)
        return destination

    def test_quantized_staging_respects_destination_block_stride(self):
        self.thread.k_buffer = torch.arange(64, dtype=torch.int8)
        self.thread.v_buffer = torch.arange(128, dtype=torch.int8)
        self.thread.enable_kv_quant = True
        destination = self._copy_staged_blocks([64, 64], [32, 64], k_quant_cache=self.thread.k_buffer)
        torch.testing.assert_close(destination[[1, 2], 0, :32], self.thread.k_buffer.view(2, 32))
        torch.testing.assert_close(destination[[1, 2], 1], self.thread.v_buffer.view(2, 64))
        assert torch.all(destination[[1, 2], 0, 32:] == -1)

    def test_resharded_staging_preserves_other_heads_in_strided_destination(self):
        self.thread.k_buffer = torch.arange(64, dtype=torch.int8)
        self.thread.v_buffer = torch.arange(64, dtype=torch.int8) + 1
        self.thread.pd_head_ratio = 2
        self.thread.tp_rank = 1
        destination = self._copy_staged_blocks([32, 32], [64, 64], k_cache=self.thread.k_buffer)
        torch.testing.assert_close(destination[[1, 2], 0, 32:], self.thread.k_buffer.view(2, 32))
        torch.testing.assert_close(destination[[1, 2], 1, 32:], self.thread.v_buffer.view(2, 32))
        assert torch.all(destination[[1, 2], :, :32] == -1)

    def test_final_layer_transfer_error_completes_reuse_gate_and_request(self):
        req_meta = self.req_meta_base
        req_meta.chunk_finish = True
        callback = MagicMock()
        self.thread.reuse_completion_callback = callback
        self.thread._transfer_kv_cache = MagicMock(side_effect=RuntimeError("write failed"))
        task = SendTask(
            send_request={"req": req_meta},
            layer_idx=2,
            layer_name="layer2",
        )
        self.thread.send_queue.put(task)

        self._process_layer(task)

        callback.assert_called_once_with(2, "write failed")
        self.thread.callback_func.assert_called_once_with("req", req_meta, 0, trans_flag=False)
        self.assertEqual(self.thread.send_queue.unfinished_tasks, 0)

    def test_delayed_ack_does_not_release_next_steps_slot_or_lose_failure(self):
        worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
        worker.vllm_config = self.vllm_config
        worker.vllm_config.kv_transfer_config.is_kv_consumer = False
        worker.kv_send_layer_thread = self.thread
        worker.index_to_name = {2: ["layer2"]}
        worker.layer_metadata = self.layer_metadata
        worker._pending_reuse_layers = set()
        worker._storage_send_errors = {}
        worker._init_layerwise_reuse_state()
        worker._mark_layer_reuse_pending(2)
        self.thread.reuse_completion_callback = worker._complete_layer_reuse
        self.thread._transfer_kv_cache = MagicMock(return_value=None)
        self.req_meta_base.chunk_finish = True
        task = SendTask(
            send_request={"first": self.req_meta_base, "second": self.req_meta_base},
            layer_idx=2,
            layer_name="layer2",
            source_released=threading.Event(),
        )
        self.thread.failed_reqs.update({"second", "active"})
        signals = {}

        def on_signal(req_id, _meta, _group, trans_flag):
            signals[req_id] = trans_flag
            if req_id == "first":
                # wait_for_save can return before the first ACK arrives.
                self.assertTrue(task.source_released.is_set())
                self.assertNotIn(2, worker._pending_reuse_layers)
                worker._mark_layer_reuse_pending(2)
                worker.get_finished({"first", "second"})

        self.thread.callback_func = on_signal
        self.thread.send_queue.put(task)
        self._process_layer(task)
        self.assertEqual(signals, {"first": True, "second": False})
        self.assertEqual(self.thread.failed_reqs, {"active"})
        self.assertIn(2, worker._pending_reuse_layers)
        self.assertFalse(any(event.is_set() for event in worker.storage_send_done_events))

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.npu_stream_switch",
        side_effect=lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.torch.Tensor.data_ptr",
        autospec=True,
        return_value=0x200000,
    )
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.align_memory",
        side_effect=lambda x, _align: x,
    )
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.torch.npu.synchronize")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.group_concurrent_contiguous")
    def test_transfer_pd_gt1_uses_buffers_and_calls_engine(
        self, mock_group, _mock_sync, _mock_align, _mock_dataptr, mock_stream_switch
    ):
        fake_resharding_stream = MagicMock()

        layer_metadata = {
            "layer0": _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[1111, 2222],
                block_len=[64, 64],
                block_size_scale=[1, 1],
            ),
        }

        vllm_config = MagicMock()
        vllm_config.cache_config.mamba_cache_mode = None
        vllm_config.speculative_config = None

        kv_cache_config = _make_mock_kv_cache_config()
        kv_cache_specs = [MagicMock(block_size=16)]

        thread = KVCacheSendingLayerThread(
            engine=self.engine,
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            kv_cache_specs=kv_cache_specs,
            attn_resharding_group_idx=set(),
            total_layers=2,
            ready_event=self.ready_event,
            tp_size=1,
            tp_rank=0,
            pd_head_ratio=2,
            num_head_replica=1,
            layer_metadata=layer_metadata,
            use_mla=False,
            use_attn_mamba_hybrid=False,
            k_buffer=self.fake_k_buffer,
            v_buffer=self.fake_v_buffer,
            enable_kv_quant=False,
            enable_c8_quant=False,
            resharding_stream=fake_resharding_stream,
            callback_func=MagicMock(),
        )

        req_meta = self.req_meta_base
        req_meta.remote_block_ids = [[10, 20]]
        req_meta.remote_layer_metadata = {
            "layer0": _make_layer_metadata(
                kv_caches_base_addr=[4000, 8000],
                block_len=[64, 64],
                block_size_scale=[1, 1],
            ),
        }

        mock_group.return_value = ([[10, 11], [20, 21]], [])
        key = torch.zeros((1, 8), dtype=torch.float32)
        value = torch.zeros((1, 8), dtype=torch.float32)

        send_task = SendTask(
            send_request={"req1": req_meta},
            wait_event=MagicMock(),
            k_cache=key,
            v_cache=value,
            layer_idx=0,
            layer_name="layer0",
            group_rearrange_block_ids=[[5, 8]],
        )

        thread._transfer_kv_cache(send_task)

        self.engine.batch_transfer_sync_write.assert_called_once()
        session_id, src_list, dst_list, length_list = self.engine.batch_transfer_sync_write.call_args[0]
        self.assertEqual(session_id, "127.0.0.1:6000")

        self.assertEqual(len(src_list), 4)
        self.assertEqual(len(dst_list), 4)
        self.assertEqual(len(length_list), 4)

        for L in length_list:
            self.assertGreater(L, 0)
            self.assertEqual(L % 64, 0)

        remote_block_len = 64
        expected_offsets = [10 * remote_block_len, 20 * remote_block_len]
        self.assertEqual(dst_list[0] - 4000, expected_offsets[0])
        self.assertEqual(dst_list[1] - 4000, expected_offsets[1])
        self.assertEqual(dst_list[2] - 8000, expected_offsets[0])
        self.assertEqual(dst_list[3] - 8000, expected_offsets[1])

    def test_transfer_skips_when_no_local_blocks(self):
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[]]
        send_task = SendTask(
            send_request={"req2": req_meta},
            wait_event=MagicMock(),
            k_cache=torch.zeros((1, 8)),
            v_cache=torch.zeros((1, 8)),
            layer_idx=0,
            layer_name="layer0",
            group_rearrange_block_ids=[[]],
        )
        self.thread._transfer_kv_cache(send_task)
        self.engine.batch_transfer_sync_write.assert_not_called()

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.group_concurrent_contiguous",
        side_effect=group_concurrent_contiguous,
    )
    def test_transfer_merges_main_and_indexer_components(self, _mock_group):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        self.thread.layer_metadata = {
            main_name: _make_layer_metadata(
                tensor_group_idx=[0, 0],
                kv_caches_base_addr=[1000, 2000],
                block_len=[64, 64],
                block_size_scale=[1, 1],
            ),
            indexer_name: _make_layer_metadata(
                tensor_group_idx=[0, 0],
                kv_caches_base_addr=[3000, 3500],
                block_len=[32, 4],
                block_size_scale=[1, 1],
            ),
        }
        self.thread.kv_cache_specs = [MagicMock(block_size=16)]
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[10, 11]]
        req_meta.remote_layer_metadata = {
            main_name: _make_layer_metadata(
                tensor_group_idx=[0, 0],
                kv_caches_base_addr=[4000, 5000],
                block_len=[64, 64],
                block_size_scale=[1, 1],
            ),
            indexer_name: _make_layer_metadata(
                tensor_group_idx=[0, 0],
                kv_caches_base_addr=[6000, 6500],
                block_len=[32, 4],
                block_size_scale=[1, 1],
            ),
        }
        send_task = SendTask(
            send_request={"req": req_meta},
            wait_event=MagicMock(),
            layer_idx=0,
            layer_name=main_name,
            layer_names=[main_name, indexer_name],
        )

        self.thread._transfer_kv_cache(send_task)

        self.engine.batch_transfer_sync_write.assert_called_once_with(
            "127.0.0.1:6000",
            [1000 + 5 * 64, 2000 + 5 * 64, 3000 + 5 * 32, 3500 + 5 * 4],
            [4000 + 10 * 64, 5000 + 10 * 64, 6000 + 10 * 32, 6500 + 10 * 4],
            [2 * 64, 2 * 64, 2 * 32, 2 * 4],
        )

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.group_concurrent_contiguous",
        side_effect=group_concurrent_contiguous,
    )
    def test_sparse_sfa_c8_transfers_packed_main_indexer_and_scale_bytes(self, _mock_group):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        # Opaque packed bytes include NoPE, RoPE and dynamic scales. FP8
        # payloads may include NaNs, so compare bytes instead of float values.
        main = torch.randint(0, 256, (6, 16, 1, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
        indexer = torch.randint(0, 256, (6, 16, 1, 128), dtype=torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.randn(6, 16, 1, 1, dtype=torch.float32)
        sources = {main_name: (main,), indexer_name: (indexer, scale)}
        destinations = {
            name: tuple(torch.zeros_like(t.view(torch.uint8)).view(t.dtype) for t in tensors)
            for name, tensors in sources.items()
        }

        def make_metadata(caches):
            return {
                name: _make_layer_metadata(
                    tensor_group_idx=[0] * len(tensors),
                    kv_caches_base_addr=[t.data_ptr() for t in tensors],
                    block_len=[t[0].numel() * t.element_size() for t in tensors],
                    block_size_scale=[1] * len(tensors),
                )
                for name, tensors in caches.items()
            }

        self.thread.layer_metadata = make_metadata(sources)
        self.thread.enable_c8_quant = True
        self.thread.enable_kv_quant = True
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[0, 1, 4]]
        req_meta.remote_block_ids = [[2, 3, 5]]
        req_meta.remote_layer_metadata = make_metadata(destinations)
        send_task = SendTask(
            send_request={"req": req_meta},
            wait_event=MagicMock(),
            layer_idx=0,
            layer_name=main_name,
            layer_names=[main_name, indexer_name],
        )

        def copy_bytes(_session, src, dst, lengths):
            send_task.wait_event.synchronize.assert_called_once_with()
            for src_addr, dst_addr, length in zip(src, dst, lengths):
                ctypes.memmove(dst_addr, src_addr, length)
            return 0

        self.engine.batch_transfer_sync_write.side_effect = copy_bytes
        for head_ratio in (1, 4):
            with self.subTest(head_ratio=head_ratio):
                self.thread.pd_head_ratio = head_ratio
                self.engine.batch_transfer_sync_write.reset_mock()
                send_task.wait_event.reset_mock()
                for tensors in destinations.values():
                    for tensor in tensors:
                        tensor.view(torch.uint8).zero_()
                self.thread._transfer_kv_cache(send_task)
                self.engine.batch_transfer_sync_write.assert_called_once()
                self.thread.resharding_stream.synchronize.assert_not_called()
                for name, tensors in sources.items():
                    for source, destination in zip(tensors, destinations[name]):
                        expected = torch.zeros_like(source.view(torch.uint8))
                        expected[[2, 3, 5]] = source.view(torch.uint8)[[0, 1, 4]]
                        self.assertTrue(torch.equal(destination.view(torch.uint8), expected))

    def test_quantized_main_staging_buffer_not_used_for_indexer(self):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        self.thread.enable_kv_quant = True
        self.thread.layer_metadata = {
            main_name: _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[1000, 2000],
                block_len=[64, 64],
            ),
            indexer_name: _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[3000],
                block_len=[32],
            ),
        }
        self.thread.kv_cache_specs = [MagicMock(block_size=16)]
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[10, 11]]
        req_meta.remote_layer_metadata = {
            main_name: _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[4000, 5000],
                block_len=[64, 64],
            ),
            indexer_name: _make_layer_metadata(
                tensor_group_idx=[0],
                kv_caches_base_addr=[6000],
                block_len=[32],
            ),
        }
        send_task = SendTask(
            k_quant_cache=MagicMock(),
            v_quant_cache=MagicMock(),
            layer_name=main_name,
            layer_names=[main_name, indexer_name],
        )

        src, dst, length = self.thread.get_transfer_meta(
            send_task,
            "req",
            req_meta,
            indexer_name,
            0,
        )

        self.assertEqual(src, [3000 + 5 * 32])
        self.assertEqual(dst, [6000 + 10 * 32])
        self.assertEqual(length, [2 * 32])

    def test_transfer_negative_return_reports_reuse_error(self):
        self.engine.batch_transfer_sync_write.return_value = -1
        send_task = SendTask(
            send_request={"req2": self.req_meta_base},
            wait_event=MagicMock(),
            layer_idx=0,
            layer_name="layer0",
            group_rearrange_block_ids=[[5, 8]],
        )

        error = self.thread._transfer_kv_cache(send_task)

        self.assertIn("ret=-1", error or "")
        self.assertIn("req2", self.thread.failed_reqs)

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.group_concurrent_contiguous",
        side_effect=group_concurrent_contiguous,
    )
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.torch.npu.synchronize")
    def test_callback_invoked_on_final_layer(self, _mock_sync, _mock_group):
        req_meta = self.req_meta_base
        req_meta.chunk_finish = True
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[10, 11]]
        req_meta.remote_layer_metadata = {
            "layer0": _make_layer_metadata(
                kv_caches_base_addr=[7000, 8000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
            "layer1": _make_layer_metadata(
                kv_caches_base_addr=[9000, 10000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
            "layer2": _make_layer_metadata(
                kv_caches_base_addr=[11000, 12000],
                block_len=[1024, 2048],
                block_size_scale=[1, 1],
            ),
        }

        key = torch.zeros((1, 8), dtype=torch.float32)
        value = torch.zeros((1, 8), dtype=torch.float32)

        send_task = SendTask(
            send_request={"req5": req_meta},
            wait_event=MagicMock(),
            k_cache=key,
            v_cache=value,
            layer_idx=2,
            layer_name="layer2",
            group_rearrange_block_ids=[[]],
        )
        self.thread.send_queue.put(send_task)
        self._process_layer(send_task)

        self.thread.callback_func.assert_called_once()

    def test_final_layer_metadata_error_sends_failed_completion(self):
        req_meta = self.req_meta_base
        req_meta.chunk_finish = True
        send_task = SendTask(
            failed_requests={"req": req_meta},
            wait_event=MagicMock(),
            layer_idx=2,
            layer_name="layer2",
        )
        self.thread.send_queue.put(send_task)

        self._process_layer(send_task)

        self.thread.callback_func.assert_called_once_with("req", req_meta, 0, trans_flag=False)


class TestKVCacheRecvingLayerThread(unittest.TestCase):
    def setUp(self):
        self.meta = MooncakeAgentMetadata(
            engine_id="engineA",
            te_rpc_port=6000,
            layer_metadata={"layer0": _make_layer_metadata()},
        )
        self.ready_event = threading.Event()

    def test_update_failed_task_aggregates_by_pd_head_ratio(self):
        th = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=5555,
            tp_size=2,
            pd_head_ratio=2,
            local_engine_id="engineA",
            metadata=self.meta,
            ready_event=self.ready_event,
        )

        with th.lock:
            th.task_tracker["reqX"] = set()
            th.request_map = MagicMock()

        th.update_failed_task("reqX")
        with th.lock:
            self.assertNotIn("reqX", th.task_tracker)
            self.assertIn("reqX", th.failed_requests)

    def test_update_done_task_aggregates_by_pd_head_ratio(self):
        th = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=5555,
            tp_size=2,
            pd_head_ratio=2,
            local_engine_id="engineA",
            metadata=self.meta,
            ready_event=self.ready_event,
        )

        with th.lock:
            th.task_tracker["reqX"] = set()

        th.update_done_task("reqX", 2, "path1")
        with th.lock:
            self.assertIn("reqX", th.task_tracker)
            self.assertNotIn("reqX", th.done_requests)

        th.update_done_task("reqX", 2, "path2")
        with th.lock:
            self.assertNotIn("reqX", th.task_tracker)
            self.assertIn("reqX", th.done_requests)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_ip", return_value="127.0.0.1")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.make_zmq_socket")
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.make_zmq_path",
        side_effect=lambda proto, host, port: f"{proto}://{host}:{port}",
    )
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.msgspec.msgpack.Decoder")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.msgspec.msgpack.Encoder")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.zmq_ctx")
    def test_run_loop_handles_meta_done_invalid_unexpected_and_ack(
        self, mock_zmq_ctx, mock_Encoder, mock_Decoder, _mock_make_path, _mock_make_sock, _mock_get_ip, mock_logger
    ):
        enc_inst = MagicMock()
        enc_inst.encode.return_value = b"ENCODED_META"
        mock_Encoder.return_value = enc_inst

        dec_inst = MagicMock()
        dec_inst.decode.side_effect = [
            (GET_META_MSG,),
            (DONE_SENDING_MSG, "reqA", 1, "path1", TRANSFER_A),
            (b"weird_msg",),
        ]
        mock_Decoder.return_value = dec_inst

        sock = MagicMock()

        sock.recv_multipart.side_effect = [
            [b"ID", b"SOME_PAYLOAD"],
            [b"ID", b"SOME_PAYLOAD2"],
            [b"ONLY_ID"],
            [b"ID", b"SOME_PAYLOAD3"],
            SystemExit,
        ]

        cm = MagicMock()
        cm.__enter__.return_value = sock
        mock_zmq_ctx.return_value = cm

        ready_event = threading.Event()
        th = KVCacheRecvingLayerThread(
            tp_rank=1,
            side_channel_port=6000,
            tp_size=2,
            pd_head_ratio=1,
            local_engine_id="engineZ",
            metadata=self.meta,
            ready_event=ready_event,
        )

        with th.lock:
            th.task_tracker[TRANSFER_A] = set()

        with self.assertRaises(SystemExit):
            th.run()

        self.assertTrue(ready_event.is_set())

        self.assertGreaterEqual(sock.send_multipart.call_count, 2)
        calls = [c.args for c in sock.send_multipart.call_args_list]

        meta_call = calls[0]
        self.assertEqual(meta_call[0][0], b"ID")
        self.assertEqual(meta_call[0][1], b"")
        self.assertEqual(meta_call[0][2], b"ENCODED_META")

        ack_call = calls[1]
        self.assertEqual(ack_call[0][0], b"ID")
        self.assertEqual(ack_call[0][1], b"")
        self.assertEqual(ack_call[0][2], b"ACK")

        self.assertTrue(mock_logger.error.called)

        finished, _ = th.pop_registered_results({TRANSFER_A: "reqA"})
        self.assertIn("reqA", finished)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_ip", return_value="127.0.0.1")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.msgspec.msgpack.Decoder")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.msgspec.msgpack.Encoder")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.zmq_ctx")
    def test_run_loop_pd_head_ratio_gt1_requires_multiple_done(
        self, mock_zmq_ctx, mock_Encoder, mock_Decoder, _mock_get_ip, _mock_logger
    ):
        enc_inst = MagicMock()
        enc_inst.encode.return_value = b"ENC"
        mock_Encoder.return_value = enc_inst

        dec_inst = MagicMock()
        dec_inst.decode.side_effect = [
            (DONE_SENDING_MSG, "reqB", 2, "path1", TRANSFER_B),
            (DONE_SENDING_MSG, "reqB", 2, "path2", TRANSFER_B),
        ]
        mock_Decoder.return_value = dec_inst

        sock = MagicMock()
        sock.recv_multipart.side_effect = [
            [b"ID", b"PAY1"],
            [b"ID", b"PAY2"],
            SystemExit,
        ]
        cm = MagicMock()
        cm.__enter__.return_value = sock
        mock_zmq_ctx.return_value = cm

        th = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=5555,
            tp_size=2,
            pd_head_ratio=2,
            local_engine_id="engineY",
            metadata=self.meta,
            ready_event=self.ready_event,
        )
        with th.lock:
            th.task_tracker[TRANSFER_B] = set()
        with self.assertRaises(SystemExit):
            th.run()
        finished, _ = th.pop_registered_results({TRANSFER_B: "reqB"})
        self.assertIn("reqB", finished)


class MockVllmConfig:
    def __init__(self):
        self.instance_id = "test_instance"
        self.num_hash_lookahead_tokens = 0
        self.model_config = MagicMock()
        self.parallel_config = MagicMock()
        self.cache_config = MagicMock()
        self.kv_transfer_config = MagicMock()
        self.speculative_config = None
        self.quant_config = None
        self.model_config.use_mla = True
        self.parallel_config.tensor_parallel_size = 2
        self.parallel_config.data_parallel_rank_local = 0
        self.parallel_config.data_parallel_size_local = 1
        self.parallel_config.data_parallel_size = 1
        self.parallel_config.data_parallel_rank = 0
        self.parallel_config.prefill_context_parallel_size = 1
        self.parallel_config.decode_context_parallel_size = 1
        self.cache_config.block_size = 16
        self.cache_config.mamba_cache_mode = None
        self.model_config.hf_config.num_key_value_heads = 1
        self.model_config.get_num_layers = MagicMock(return_value=1)
        self.model_config.get_total_num_kv_heads = MagicMock(return_value=1)
        self.model_config.hf_text_config = MagicMock()
        self.model_config.hf_text_config.model_type = "default"

        self.kv_transfer_config.engine_id = "test_engine"
        self.kv_transfer_config.kv_port = 5000
        self.kv_transfer_config.is_kv_producer = True
        self.kv_transfer_config.is_kv_consumer = False
        self.kv_transfer_config.get_from_extra_config = MagicMock()
        self.kv_transfer_config.get_from_extra_config.side_effect = lambda k, d: {
            "prefill": {"tp_size": 2, "dp_size": 1},
            "decode": {"tp_size": 2, "dp_size": 1},
        }.get(k, d)


class MockKVCacheConfig:
    def __init__(self, block_size=16):
        self.hash_block_size = block_size
        kv_cache_spec = MagicMock()
        kv_cache_spec.block_size = block_size
        group_spec = MagicMock()
        group_spec.kv_cache_spec = kv_cache_spec
        group_spec.layer_names = ["encoder.layer.0"]
        self.kv_cache_groups = [group_spec]
        self.kv_cache_tensors = []
        self.num_blocks = 10


class MockRequest:
    def __init__(self, request_id, prompt_token_ids=None, kv_transfer_params=None, status=None):
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids or [1, 2, 3, 4]
        self.prompt_embeds = None
        self.kv_transfer_params = kv_transfer_params or {}
        self.status = status or "running"
        self.output_token_ids = [101, 102]
        self.num_computed_tokens = 0
        self.num_prompt_tokens = len(self.prompt_token_ids)
        self.max_tokens = 16

        self.all_token_ids = list(self.prompt_token_ids)
        self._all_token_ids = list(self.prompt_token_ids)


class TestMooncakeLayerwiseConnectorMetadata(unittest.TestCase):
    def test_add_new_req(self):
        meta = MooncakeLayerwiseConnectorMetadata()
        self.assertEqual(len(meta.requests), 0)

        meta.add_new_req(
            request_id="req1",
            local_block_ids=[[1, 2, 3]],
            kv_transfer_params={
                "remote_block_ids": [[4, 5, 6]],
                "remote_block_size": [[16]],
                "remote_engine_id": "remote_engine",
                "remote_host": "localhost",
                "remote_port": 5000,
            },
        )

        self.assertEqual(len(meta.requests), 1)
        req_meta = meta.requests["req1"]
        self.assertIsInstance(req_meta, ReqMeta)
        self.assertEqual(req_meta.local_block_ids, [[1, 2, 3]])
        self.assertEqual(req_meta.remote_block_ids, [[4, 5, 6]])
        self.assertEqual(req_meta.remote_engine_id, "remote_engine")
        self.assertEqual(req_meta.remote_host, "localhost")
        self.assertEqual(req_meta.remote_port, 5000)


def _prefill_request(request_id, prompt_len, **sampling):
    request = Request(
        request_id=request_id,
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=8, **sampling),
        pooling_params=None,
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    return request


class TestMooncakeLayerwiseConnectorSchedulerMatchedTokens(unittest.TestCase):
    def setUp(self):
        config = MockVllmConfig()
        kv_cache_config = MockKVCacheConfig()
        self.scheduler = MooncakeLayerwiseConnectorScheduler(config, kv_cache_config, "test_engine")
        self.addCleanup(self.scheduler.shutdown)

    def test_get_num_new_matched_tokens(self):
        request = MockRequest("req1")
        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(tokens, 0)
        self.assertFalse(async_flag)

        request.kv_transfer_params = {"do_remote_prefill": True}
        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(tokens, 4)
        self.assertTrue(async_flag)

    def test_get_num_new_matched_tokens_hybrid_excludes_last_token(self):
        self.scheduler.need_truncate = True
        request = MockRequest("req1", prompt_token_ids=list(range(17)), kv_transfer_params={"do_remote_prefill": True})

        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)

        self.assertEqual(tokens, 16)
        self.assertTrue(async_flag)

    def test_get_num_new_matched_tokens_hybrid_truncates_prefill_request(self):
        self.scheduler.need_truncate = True
        request = _prefill_request("req1", 4)

        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)

        self.assertEqual(tokens, 0)
        self.assertFalse(async_flag)
        self.assertEqual(request.prompt_token_ids, [0, 1, 2])
        self.assertEqual(request._all_token_ids, [0, 1, 2])
        self.assertEqual(request.num_prompt_tokens, 3)
        self.assertEqual(request.max_tokens, 1)
        self.assertTrue(request.kv_transfer_params["_p_side_truncated"])

    def test_hybrid_truncation_precedes_prefill_prefix_lookup(self):
        self.scheduler.need_truncate = True
        self.scheduler.vllm_config.num_hash_lookahead_tokens = 1
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector.connector_scheduler = self.scheduler
        request = _prefill_request("prefill", 33)
        request.block_hashes = [b"first", b"second"]

        connector.on_new_request(request)
        connector.on_new_request(request)
        self.assertEqual(request.num_prompt_tokens, 32)
        self.assertEqual(request.block_hashes, [b"first"])
        # vLLM leaves the final token for sampling when looking up local blocks.
        local_hit = (request.num_tokens - 1) // 16 * 16
        self.assertEqual(local_hit, 16)
        self.assertEqual(connector.get_num_new_matched_tokens(request, local_hit), (0, False))
        self.assertEqual(request.num_tokens, 32)

    def test_build_connector_meta(self):
        self.scheduler.vllm_config.kv_transfer_config.is_kv_consumer = True
        request = MockRequest("req1")

        self.scheduler._reqs_need_recv["req1"] = (request, 0, ([4, 5, 6],))
        request.kv_transfer_params = {
            "remote_block_ids": [[1, 2, 3]],
            "remote_block_size": [[16]],
            "remote_engine_id": "remote",
            "remote_host": "localhost",
            "remote_port": 5000,
        }

        meta = self.scheduler.build_connector_meta(MagicMock())
        self.assertIsInstance(meta, MooncakeLayerwiseConnectorMetadata)
        self.assertEqual(len(meta.requests), 1)
        self.assertEqual(meta.requests["req1"].local_block_ids, [[4, 5, 6]])
        self.assertEqual(meta.requests["req1"].remote_block_ids, [[1, 2, 3]])
        self.assertEqual(len(self.scheduler._reqs_need_recv), 0)

    def test_update_state_after_alloc_hybrid_trims_remote_block_with_only_last_token(self):
        self.scheduler.need_truncate = True
        request = MockRequest(
            "req1",
            prompt_token_ids=list(range(17)),
            kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://meta"},
        )
        blocks = _MockBlocks(unhashed=[], block_ids_tuple=([4, 5],))
        self.scheduler._submit_metaserver = MagicMock()

        self.scheduler.update_state_after_alloc(request, blocks, num_external_tokens=16)

        _, kwargs = self.scheduler._submit_metaserver.call_args
        self.assertEqual(kwargs["message"]["remote_block_ids"], ([4],))


class _MockBlocks:
    def __init__(self, unhashed, block_ids_tuple=None):
        self._unhashed = list(unhashed)
        self._block_ids_tuple = block_ids_tuple if block_ids_tuple is not None else ([1, 2],)

    def get_unhashed_block_ids(self):
        return list(self._unhashed)

    def get_block_ids(self):
        return self._block_ids_tuple


@pytest.fixture
def scheduler():
    config = MockVllmConfig()
    config.kv_transfer_config.is_kv_consumer = True
    config.kv_transfer_config.is_kv_producer = False
    with patch.object(httpx, "AsyncClient", partial(httpx.AsyncClient, trust_env=False)):
        scheduler = MooncakeLayerwiseConnectorScheduler(config, MockKVCacheConfig(), "timeout_test")
    try:
        assert scheduler.metaserver_client.timeout.read == 360.0
        yield scheduler
    finally:
        scheduler.shutdown()


def _mock_metaserver(scheduler, **responses):
    handler = MagicMock(**responses)
    asyncio.run_coroutine_threadsafe(scheduler.metaserver_client.aclose(), scheduler._metaserver_loop).result(timeout=2)
    scheduler.metaserver_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return handler


@pytest.mark.parametrize(
    ("hybrid", "pcp_size", "pcp_rank"), [(False, 1, 0), (True, 1, 0), (False, 2, 0), (False, 2, 1)]
)
def test_remote_write_skips_decode_prefix_hit(scheduler, hybrid, pcp_size, pcp_rank):
    scheduler.need_truncate = hybrid
    scheduler.vllm_config.parallel_config.tensor_parallel_size = 1
    # The final token stays on D for hybrid models. Only the two prefill
    # blocks have been allocated, and the first one is shared with a reader.
    request = MockRequest(
        "shared-12345678",
        prompt_token_ids=list(range(32 + int(hybrid))),
        kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://meta"},
    )
    matched, load_async = scheduler.get_num_new_matched_tokens(request, 16)
    assert (matched, load_async) == (16, True)
    assert request.num_computed_tokens == 0
    with patch.object(scheduler, "_submit_metaserver") as submit:
        scheduler.update_state_after_alloc(request, _MockBlocks([21], ([7, 21],)), matched)
    params = submit.call_args.kwargs["message"]
    assert params["remote_cached_tokens"] == 16
    assert params["remote_block_ids"] == ([7, 21],)

    # Run P's actual mapping with a cold prefix on P. A wrong cache offset
    # would issue a write into the shared D block even if the reply succeeds.
    worker = _make_prefill_worker([16], pcp=(pcp_size, pcp_rank))
    metadata = _prefill_metadata([[11, 12]], params, 32)
    worker.prepare_layerwise_step(metadata)
    if pcp_size == 2 and pcp_rank == 0:
        # This rank owns only a D cache hit and owes no completion.
        assert not metadata.requests
        return
    assert metadata.requests["req"].local_block_ids == [[12]]
    assert metadata.requests["req"].remote_block_ids == [[21]]
    assert metadata.requests["req"].trans_count == [1]


def test_hybrid_handoff_keeps_mamba_state_and_speculative_pages(scheduler):
    scheduler.need_truncate = True
    scheduler.block_size.append(16)
    scheduler.kv_cache_config.kv_cache_groups.append(SimpleNamespace(kv_cache_spec=MagicMock(spec=MambaSpec)))
    assert scheduler._trim_hybrid_remote_block_ids(([4, 5], [6, 7]), 17) == ([4], [6, 7])


@pytest.mark.parametrize("prompt_scoring", [False, True])
def test_zero_external_tokens_skip_callback_and_receive(scheduler, worker, prompt_scoring):
    scheduler.need_truncate = not prompt_scoring
    request = _prefill_request("local-12345678", 17, prompt_logprobs=1 if prompt_scoring else None)
    request.kv_transfer_params = {"do_remote_prefill": True, "metaserver": "http://meta"}
    matched, _ = scheduler.get_num_new_matched_tokens(request, 0 if prompt_scoring else 16)
    if prompt_scoring:
        assert matched == 17
        # vLLM's scheduler suppresses external hits when scoring a prompt.
        assert request.skip_reading_external_kv
        matched = 0
    assert matched == 0
    with patch.object(scheduler, "_submit_metaserver") as submit:
        scheduler.update_state_after_alloc(request, _MockBlocks([], ([7, 21],)), matched)
    submit.assert_not_called()
    assert not request.kv_transfer_params["do_remote_prefill"]
    assert not scheduler._pending_remote_recvs
    metadata = scheduler.build_connector_meta(MagicMock())
    assert not metadata.requests
    worker.start_load_kv(metadata)
    assert not worker.request_map
    assert not worker._recving_metadata
    assert not worker._recv_started_at


def test_metaserver_tls_options_are_passed_to_async_client():
    config = MockVllmConfig()
    config.kv_transfer_config.is_kv_consumer = True
    config.kv_transfer_config.get_from_extra_config = MagicMock(
        return_value={
            "ssl_enable": True,
            "ssl_keyfile": "client.key",
            "ssl_certfile": "client.crt",
            "ssl_ca_certs": "ca.crt",
            "ssl_keyfile_password": "test",
        }
    )
    with patch.object(httpx, "AsyncClient", autospec=True) as client:
        scheduler = MooncakeLayerwiseConnectorScheduler(config, MockKVCacheConfig(), "tls_test")
        scheduler.shutdown()
    assert client.call_args.kwargs["verify"] == "ca.crt"
    assert client.call_args.kwargs["cert"] == ("client.crt", "client.key", "test")
    assert client.call_args.kwargs["timeout"] == 360.0
    client.return_value.aclose.assert_awaited_once()


def _start_handoff(scheduler, url="http://meta"):
    request = MockRequest("req-12345678", kv_transfer_params={"do_remote_prefill": True, "metaserver": url})
    scheduler.update_state_after_alloc(request, _MockBlocks([], ([1],)), num_external_tokens=4)
    return request


@pytest.mark.parametrize(
    "failure",
    [400, 502, 504, httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, httpx.ConnectError],
)
def test_metaserver_failure_stops_scheduler_and_limits_retries(scheduler, failure):
    if isinstance(failure, int):
        handler = _mock_metaserver(scheduler, return_value=httpx.Response(failure))
        expected = httpx.HTTPStatusError
    else:
        handler = _mock_metaserver(scheduler, side_effect=failure("transport failure"))
        expected = failure
    recorded: Future[Future[None]] = Future()
    record_result = scheduler._record_metaserver_result

    def record(req_id, transfer_id, future):
        record_result(req_id, transfer_id, future)
        recorded.set_result(future)

    scheduler._record_metaserver_result = record
    request = _start_handoff(scheduler)
    callback = recorded.result(timeout=2)
    with pytest.raises(expected) as error:
        callback.result(timeout=2)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="handoff failed.*stopping the decode engine") as failed:
            scheduler.build_connector_meta(MagicMock())
        assert failed.value.__cause__ is error.value
    # Only a failed connection guarantees the request never reached the peer.
    assert handler.call_count == (3 if failure is httpx.ConnectError else 1)
    assert request.request_id in scheduler._reqs_need_recv, "failed handoff must not release receive metadata"


@pytest.mark.parametrize("connect_error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_metaserver_retries_only_connection_failures(scheduler, connect_error):
    handler = _mock_metaserver(scheduler, side_effect=[connect_error("not connected"), httpx.Response(200)])
    scheduler._submit_metaserver("http://meta", {}).result(timeout=2)
    assert handler.call_count == 2


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("late_error", ["http_500", "read_timeout"])
def test_late_callback_failure_requires_confirmed_receive_completion(scheduler, completed, late_error):
    callback: Future[None] = Future()
    with patch.object(scheduler, "_submit_metaserver", return_value=callback):
        request = _start_handoff(scheduler)
    scheduler.build_connector_meta(MagicMock())
    if completed:
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector.connector_scheduler = scheduler
        connector.update_connector_output(KVConnectorOutput(finished_recving={request.request_id}))
    else:
        # Client cancellation calls these hooks without proving RDMA stopped.
        scheduler.request_finished(request, [1])
        scheduler.request_finished_all_groups(request, ([1],))
        assert scheduler._pending_remote_recvs == {
            request.request_id: request.kv_transfer_params["layerwise_transfer_id"]
        }
    error = httpx.ReadTimeout("late reply")
    if late_error == "http_500":
        response = httpx.Response(500, request=httpx.Request("POST", "http://meta"))
        error = httpx.HTTPStatusError("late reply", request=response.request, response=response)
    callback.set_exception(error)
    if completed:
        assert scheduler.build_connector_meta(MagicMock()).requests == {}
        assert not scheduler._pending_remote_recvs
    else:
        with pytest.raises(RuntimeError, match="handoff failed"):
            scheduler.build_connector_meta(MagicMock())


def test_connector_shutdown_closes_scheduler_client_and_cancels_pending_work(scheduler):
    scheduler._metaserver_slots = asyncio.Semaphore(1)
    scheduler._METASERVER_SHUTDOWN_TIMEOUT = 2
    connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    connector.connector_scheduler = scheduler
    connector.connector_worker = None
    received = threading.Event()
    disconnected = threading.Event()

    class NoReplyHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.connection.settimeout(5)
            self.rfile.read(int(self.headers["Content-Length"]))
            received.set()
            # Wait for the client to disconnect without sending an HTTP reply.
            if self.rfile.read(1) == b"":
                disconnected.set()

    with HTTPServer(("127.0.0.1", 0), NoReplyHandler) as server:
        server.timeout = 5
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            request = _start_handoff(scheduler, url)
            assert received.wait(2)
            queued = scheduler._submit_metaserver(url, {})
            connector.shutdown()
            connector.shutdown()
            assert disconnected.wait(1)
            assert queued.cancelled()
        finally:
            thread.join(timeout=6)
    assert not thread.is_alive()
    assert not scheduler._metaserver_thread.is_alive()
    assert scheduler._metaserver_loop.is_closed()
    assert scheduler.metaserver_client.is_closed
    assert scheduler._pending_remote_recvs == {request.request_id: request.kv_transfer_params["layerwise_transfer_id"]}
    assert scheduler._metaserver_errors.empty()
    with pytest.raises(RuntimeError, match="shutting down"):
        scheduler._submit_metaserver(url, {})


def test_metaserver_shutdown_reports_stalled_loop_and_can_retry(scheduler):
    entered = threading.Event()
    release = threading.Event()

    def stall():
        entered.set()
        release.wait(5)

    handler = _mock_metaserver(scheduler, return_value=httpx.Response(200))
    scheduler._metaserver_loop.call_soon_threadsafe(stall)
    try:
        assert entered.wait(2)
        queued = scheduler._submit_metaserver("http://meta", {})
        with (
            patch.object(scheduler, "_METASERVER_SHUTDOWN_TIMEOUT", 0.01),
            pytest.raises(RuntimeError, match="did not stop"),
        ):
            scheduler.shutdown()
    finally:
        release.set()
        scheduler.shutdown()
    assert queued.cancelled()
    handler.assert_not_called()
    assert scheduler.metaserver_client.is_closed
    assert not scheduler._metaserver_thread.is_alive()


@pytest.fixture
def worker():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker.vllm_config = SimpleNamespace(
        max_concurrent_batches=2, kv_transfer_config=SimpleNamespace(is_kv_consumer=True)
    )
    worker.kv_transfer_timeout_seconds = 10.0
    worker.request_map = {}
    worker._recving_metadata = {}
    worker._recv_started_at = {}
    worker.virtual_request = set()
    worker._invalid_block_ids = set()
    worker.kv_recv_layer_thread = KVCacheRecvingLayerThread(
        tp_rank=0,
        side_channel_port=1,
        tp_size=1,
        pd_head_ratio=1,
        local_engine_id="D",
        metadata=MooncakeAgentMetadata(te_rpc_port=1, layer_metadata={}, engine_id="D"),
        ready_event=threading.Event(),
    )
    return worker


@pytest.mark.parametrize(
    ("prompt_len", "cached", "block_sizes", "rank", "has_write"),
    [
        (30, 0, [128], 0, True),
        (30, 0, [128], 1, False),
        (129, 0, [128], 1, True),
        # Rank 1 owns no uncached 16-token block, but does own an 8-token block.
        (48, 32, [16], 0, True),
        (48, 32, [16], 1, False),
        (48, 32, [16, 8], 1, True),
        (48, 32, [8, 16], 1, True),
    ],
)
def test_dcp_waits_only_for_ranks_with_writes(scheduler, worker, prompt_len, cached, block_sizes, rank, has_write):
    scheduler.vllm_config.parallel_config.decode_context_parallel_size = 2
    scheduler.block_size = block_sizes
    request = MockRequest("dcp-12345678", list(range(prompt_len)), {"do_remote_prefill": True})
    blocks_by_size = {128: [21], 16: [1, 2], 8: [3, 4, 5]}
    blocks = tuple(blocks_by_size[size] for size in block_sizes)
    with patch.object(scheduler, "_submit_metaserver") as submit:
        scheduler.update_state_after_alloc(request, _MockBlocks([], blocks), num_external_tokens=prompt_len - cached)

    producer = _make_prefill_worker(block_sizes, tp=(2, rank), dcp=(2, rank), heads=1, mla=True)
    local_blocks = [list(range(11, 11 + len(group))) for group in blocks]
    metadata = _prefill_metadata(local_blocks, submit.call_args.kwargs["message"], prompt_len)
    producer.prepare_layerwise_step(metadata)
    assert bool(metadata.requests) == has_write

    worker.dcp_size, worker.dcp_rank = 2, rank
    worker.kv_cache_specs = producer.kv_cache_specs
    worker.start_load_kv(scheduler.build_connector_meta(MagicMock()))
    if has_write:
        assert worker.get_finished() == (set(), set())
        assert request.request_id in worker._recv_started_at
        mapped = metadata.requests["req"]
        assert mapped.trans_count == [1] * len(block_sizes)
        assert mapped.layerwise_transfer_id == request.kv_transfer_params["layerwise_transfer_id"]
        worker.kv_recv_layer_thread.update_done_task(mapped.layerwise_transfer_id, 1, f"P-rank{rank}")
    else:
        assert not worker._recv_started_at
    assert worker.get_finished() == (set(), {request.request_id})
    assert not worker._recv_started_at
    assert worker.get_finished() == (set(), set())


@pytest.mark.parametrize("success", [True, False])
def test_layerwise_result_identifies_allocation(success):
    worker, _ = _make_worker_for_cache_write_event_test()
    worker.side_channel_host, worker.handshake_port, worker.timeout = "127.0.0.1", 1234, 1
    meta = _completion_peer(1357, TRANSFER_B)
    sent = worker.kv_send_layer_thread.send_completion = MagicMock()
    worker.send_done_send_signal("chatcmpl-x-abcdef12", meta, 0, trans_flag=success)
    sent.assert_called_once()
    assert msgspec.msgpack.decode(sent.call_args.args[1]) == [
        DONE_SENDING_MSG if success else FAILED_SENDING_MSG,
        "chatcmpl-x",
        1,
        "127.0.0.1:1234",
        TRANSFER_B,
    ]


@pytest.mark.parametrize("ack_on_retry", [True, False])
def test_completion_retries_keep_the_same_allocation(ack_on_retry):
    connection = MagicMock()
    socket = connection.return_value.__enter__.return_value
    socket.send = AsyncMock()
    socket.recv = AsyncMock(side_effect=[TimeoutError(), b"ACK"] if ack_on_retry else TimeoutError())
    with patch.object(layerwise, "make_zmq_socket", connection), patch.object(layerwise, "logger") as logger:
        asyncio.run(
            layerwise._send_completion(MagicMock(), "tcp://127.0.0.1:1357", b"completion", 1, asyncio.Semaphore(1))
        )
    attempts = 2 if ack_on_retry else 3
    assert socket.send.await_count == socket.recv.await_count == attempts
    assert all(call.args == (b"completion",) for call in socket.send.await_args_list)
    assert connection.return_value.__exit__.call_count == attempts
    assert logger.error.call_count == (0 if ack_on_retry else 1)


def test_completion_burst_limits_open_sockets_without_dropping_results():
    active = peak = 0

    async def receive():
        await asyncio.sleep(0)
        return b"ACK"

    socket = SimpleNamespace(send=AsyncMock(), recv=AsyncMock(side_effect=receive))

    @contextlib.contextmanager
    def connection(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            yield socket
        finally:
            active -= 1

    async def burst():
        ctx = MagicMock()
        slots = asyncio.Semaphore(2)
        await asyncio.gather(*(layerwise._send_completion(ctx, "peer", bytes([i]), 1, slots) for i in range(20)))

    with patch.object(layerwise, "make_zmq_socket", connection):
        asyncio.run(burst())
    assert peak == 2 and active == 0
    assert socket.recv.await_count == 20
    assert {call.args[0] for call in socket.send.await_args_list} == {bytes([i]) for i in range(20)}


def _receive_metadata(request_id, transfer_id, blocks, **kwargs):
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(request_id, [blocks], {"layerwise_transfer_id": transfer_id}, **kwargs)
    return metadata


def test_pop_registered_results(worker):
    thread = worker.kv_recv_layer_thread
    with thread.lock:
        thread.done_requests.update({"r1", "r2"})
        thread.failed_requests.update({"r3", "r4"})
    known = {"r1": "a", "r3": "c"}
    assert thread.pop_registered_results(known) == ({"a"}, {"c"})
    assert thread.pop_registered_results(known) == (set(), set())
    assert thread.pop_registered_results({"r2": "b", "r4": "d"}) == ({"b"}, {"d"})


def test_reused_request_id_cannot_consume_a_previous_allocations_result(worker):
    thread = worker.kv_recv_layer_thread
    request_id = "same-request-id"
    for transfer_id in (TRANSFER_A, TRANSFER_B):
        worker.start_load_kv(_receive_metadata(request_id, transfer_id, [11]))
        assert worker.get_finished() == (set(), set())
        thread.update_done_task(transfer_id, 1, "P")
        assert worker.get_finished() == (set(), {request_id})
        # P resends the old completion if the first ACK was lost.
        thread.update_done_task(transfer_id, 1, "P")


def test_late_callback_error_ignores_reused_request_id(scheduler):
    scheduler._pending_remote_recvs["req"] = TRANSFER_B
    failed: Future[None] = Future()
    failed.set_exception(RuntimeError("late callback failure"))
    scheduler._record_metaserver_result("req", TRANSFER_A, failed)
    scheduler._raise_metaserver_failure()
    assert scheduler._pending_remote_recvs == {"req": TRANSFER_B}


def test_remote_prefill_counts_prompt_embeddings_without_token_ids(scheduler):
    request = MockRequest("embeds-abcdef12", kv_transfer_params={"do_remote_prefill": True, "do_virtual": True})
    request.prompt_token_ids = None
    request.num_prompt_tokens = 24
    request.prompt_embeds = torch.zeros(24, 8)
    tokens, load_async = scheduler.get_num_new_matched_tokens(request, num_computed_tokens=16)
    assert (tokens, load_async) == (8, True)
    scheduler.update_state_after_alloc(request, _MockBlocks([]), num_external_tokens=tokens)
    meta = scheduler.build_connector_meta(MagicMock()).requests[request.request_id]
    assert (meta.prompt_len, meta.remote_cache_tokens) == (24, 16)


def test_batched_prefill_selects_the_child_allocation(scheduler):
    allocations = {
        f"cmpl-batch-{index}": {"do_remote_decode": True, "layerwise_transfer_id": transfer_id}
        for index, transfer_id in enumerate((TRANSFER_A, TRANSFER_B))
    }
    payload = {**allocations["cmpl-batch-0"], "batch_kv_transfer_params": allocations}
    for child, params in allocations.items():
        request = MockRequest(f"{child}-abcdef12", kv_transfer_params=payload)
        scheduler.on_new_request(request)
        assert request.kv_transfer_params == params
    missing = MockRequest("cmpl-batch-2-abcdef12", kv_transfer_params=payload)
    with pytest.raises(RuntimeError, match="Missing Mooncake layerwise allocation"):
        scheduler.on_new_request(missing)


@pytest.mark.parametrize("disabled", [True, False, None])
def test_request_id_matches_callback_and_receive_cleanup(scheduler, worker, disabled):
    # The external ID can itself end with a suffix that looks random.
    external = "chatcmpl-test-12345678"
    internal = external if disabled else external + "-abcdef12"
    envs = SimpleNamespace()
    if disabled is not None:
        envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION = disabled
    request = MockRequest(internal, kv_transfer_params={"do_remote_prefill": True})
    with (
        patch.object(layerwise, "vllm_envs", envs),
        patch.object(scheduler, "_submit_metaserver") as submit,
    ):
        scheduler.update_state_after_alloc(request, _MockBlocks([]), num_external_tokens=4)
        assert submit.call_args.kwargs["message"]["request_id"] == external
        worker.start_load_kv(scheduler.build_connector_meta(MagicMock()))
        transfer_id = submit.call_args.kwargs["message"]["layerwise_transfer_id"]
        assert worker.request_map == {transfer_id: internal}
        worker.kv_recv_layer_thread.update_done_task(transfer_id, 1, "P")
        assert worker.get_finished() == (set(), {internal})
        assert not worker.request_map
        assert not worker._recv_started_at


@pytest.mark.parametrize("failed", [False, True])
def test_early_notification_survives_previous_batch_and_idle_polls(worker, failed):
    thread = worker.kv_recv_layer_thread
    # The scheduler has dispatched B before the worker starts A's deferred load.
    if failed:
        thread.update_failed_task(TRANSFER_B)
    else:
        thread.update_done_task(TRANSFER_B, 1, "P")
    worker.start_load_kv(_receive_metadata("A-00000000", TRANSFER_A, [11]))
    thread.update_done_task(TRANSFER_A, 1, "P")
    assert worker.get_finished() == (set(), {"A-00000000"})
    for _ in range(4):
        worker.start_load_kv(MooncakeLayerwiseConnectorMetadata())
        assert worker.get_finished() == (set(), set())
    worker.start_load_kv(_receive_metadata("B-11111111", TRANSFER_B, [22]))
    if failed:
        with pytest.raises(RuntimeError, match="KV transfer failed.*B-11111111"):
            worker.get_finished()
    else:
        assert worker.get_finished() == (set(), {"B-11111111"})
        assert not worker._recv_started_at
        assert worker.get_finished() == (set(), set())
    assert not thread._unmatched_batches


def test_receive_batch_expires_unmatched_retries_but_keeps_active_ranks(worker):
    thread = worker.kv_recv_layer_thread
    thread.update_done_task(TRANSFER_A, 2, "P0")
    thread.update_done_task("late", 1, "P0")
    thread.update_failed_task("old")
    thread.update_done_task("partial", 2, "P0")
    for index in range(worker.vllm_config.max_concurrent_batches):
        batch = MooncakeLayerwiseConnectorMetadata()
        if index == 0:
            batch.add_new_req("active-00000000", [[11]], {"layerwise_transfer_id": TRANSFER_A})
        transfer_id = f"{index:032x}"
        batch.add_new_req(f"batch{index}-12345678", [[20 + index]], {"layerwise_transfer_id": transfer_id})
        worker.start_load_kv(batch)
        thread.update_done_task(transfer_id, 1, "P0")
        assert worker.get_finished() == (set(), {f"batch{index}-12345678"})
    assert not thread._unmatched_batches
    assert not thread.done_requests and not thread.failed_requests
    assert thread.task_tracker == {TRANSFER_A: {"P0"}}
    thread.update_done_task(TRANSFER_A, 2, "P1")
    thread.update_done_task(TRANSFER_A, 2, "P1")
    assert worker.get_finished() == (set(), {"active-00000000"})
    assert not thread.task_tracker


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_empty_table_is_not_a_local_dcp_completion(worker, dcp_size):
    worker.dcp_size = dcp_size
    worker.dcp_rank = dcp_size - 1
    metadata = _receive_metadata("empty-12345678", TRANSFER_A, [], prompt_len=48, remote_cache_tokens=32)
    worker.start_load_kv(metadata)
    assert worker.get_finished() == (set(), set())


def test_receive_thread_shutdown_closes_its_control_socket(worker):
    thread = worker.kv_recv_layer_thread
    context = MagicMock()
    socket = context.__enter__.return_value
    socket.poll.side_effect = lambda *_: thread._stop_requested.wait(0.01) and 0
    with patch.object(layerwise, "zmq_ctx", return_value=context):
        thread.start_and_wait()
        thread.shutdown(timeout=2)
    assert not thread.is_alive()
    context.__exit__.assert_called_once()


def test_receiver_startup_propagates_bind_failure(worker):
    thread = worker.kv_recv_layer_thread
    error = ZMQError(EADDRINUSE)
    context = MagicMock()
    context.__enter__.side_effect = error
    with (
        patch.object(layerwise, "zmq_ctx", return_value=context),
        pytest.raises(RuntimeError, match="Failed to start Mooncake KVCacheRecvingLayerThread") as failed,
    ):
        thread.start_and_wait()
    thread.shutdown(timeout=2)
    assert failed.value.__cause__ is error
    assert not thread.is_alive()


def test_receiver_startup_timeout_requests_stop(worker):
    thread = worker.kv_recv_layer_thread
    with (
        patch.object(thread, "_run", side_effect=lambda: thread._stop_requested.wait(2)),
        patch.object(layerwise, "LAYERWISE_THREAD_STARTUP_TIMEOUT_SECONDS", 0.01),
        pytest.raises(RuntimeError, match="Timed out starting Mooncake"),
    ):
        thread.start_and_wait()
    assert thread._stop_requested.is_set()
    thread.shutdown(timeout=2)
    assert not thread.is_alive()


@pytest.mark.parametrize("producer", [False, True])
def test_worker_shutdown_defers_unregistration_until_shared_users_stop(producer):
    thread = MagicMock()
    worker = _make_shutdown_worker(1, sender=thread if producer else None, receiver=None if producer else thread)
    worker._main_buffers_registered = True
    worker._registered_staging_ptrs = {0x2000, 0x3000} if producer else set()
    engine = worker.engine = MagicMock()
    engine.unregister_memory.return_value = 0
    worker.k_buffer = worker.v_buffer = object()
    with (
        patch.object(layerwise.global_te, "release_buffers") as unregister,
        patch.object(layerwise.global_te, "release_worker_engine") as release,
    ):
        with pytest.raises(RuntimeError, match="threads must stop"):
            worker.release_registered_buffers()
        thread.shutdown.side_effect = [RuntimeError("still active"), None]
        with pytest.raises(RuntimeError, match="still active"):
            worker.shutdown()
        assert not worker._shutdown_complete
        unregister.assert_not_called()
        worker.shutdown()
        unregister.assert_not_called()
        worker.engine.unregister_memory.assert_not_called()
        worker.release_registered_buffers()
        worker.release_registered_buffers()
        worker.shutdown()
        unregister.assert_called_once_with()
        release.assert_called_once_with(engine)
        assert engine.unregister_memory.call_count == (2 if producer else 0)
        assert worker.engine is None
        if producer:
            assert worker.kv_send_layer_thread.engine is None
        assert worker._registered_staging_ptrs == set()
        assert worker.k_buffer is worker.v_buffer is None


@pytest.mark.parametrize("failure", ["deadline", "failed_sending"])
@pytest.mark.parametrize("partial_completion", [False, True])
def test_receive_failure_stops_engine_without_recycling_blocks(worker, failure, partial_completion):
    request_id = "req-12345678"
    metadata = _receive_metadata(request_id, TRANSFER_A, [11, 12])
    with patch.object(layerwise, "time") as clock:
        clock.monotonic.return_value = 100
        worker.start_load_kv(metadata)
        clock.monotonic.return_value = 109
        if partial_completion:
            worker.kv_recv_layer_thread.update_done_task(TRANSFER_A, 2, "P-rank0")
        if failure == "deadline":
            worker.start_load_kv(metadata)
            assert worker.get_finished() == (set(), set())
            assert worker._recv_started_at == {request_id: 100}, "repeated metadata must not extend the deadline"
            clock.monotonic.return_value = 110
            error = "KV receive timed out"
        else:
            worker.kv_recv_layer_thread.update_failed_task(TRANSFER_A)
            error = "KV transfer failed"
        with pytest.raises(RuntimeError, match=f"{error}.*without recycling their KV blocks"):
            worker.get_finished()

    assert worker._invalid_block_ids == set(), "failed remote writes must not trigger local block recompute"
    assert worker.request_map == {TRANSFER_A: request_id}
    assert worker._recving_metadata[request_id] is metadata.requests[request_id]
    assert worker._recv_started_at == {request_id: 100}


def test_receive_completion_clears_deadline(worker):
    metadata = _receive_metadata("req-12345678", TRANSFER_A, [11])
    metadata.requests["virtual-12345678"] = SimpleNamespace(do_virtual=True, local_block_ids=[])
    with patch.object(layerwise, "time") as clock:
        clock.monotonic.return_value = 100
        worker.start_load_kv(metadata)
        worker.kv_recv_layer_thread.update_done_task(TRANSFER_A, 1, "P-rank0")
        clock.monotonic.return_value = 109
        assert worker.get_finished() == (set(), {"req-12345678", "virtual-12345678"})
        assert worker._recv_started_at == {}
        assert worker.request_map == {}
        assert worker._recving_metadata == {}
        assert worker._invalid_block_ids == set()
        clock.monotonic.return_value = 1000
        assert worker.get_finished() == (set(), set())


class _MockSchedulerOutput:
    def __init__(
        self,
        cached_req_ids=None,
        cached_new_block_ids=None,
        cached_num_computed=None,
        new_reqs=None,
        num_sched=None,
        scheduled_spec_decode_tokens=None,
    ):
        self.finished_req_ids = set()
        self.scheduled_cached_reqs = SimpleNamespace(
            req_ids=cached_req_ids or [],
            new_block_ids=cached_new_block_ids or [],
            num_computed_tokens=cached_num_computed or [],
        )
        self.scheduled_spec_decode_tokens = scheduled_spec_decode_tokens or {}
        self.scheduled_new_reqs = new_reqs or []
        self.num_scheduled_tokens = num_sched or {}


def _decode_params(transfer_id=TRANSFER_A, *, cached=0, **params):
    return {
        "do_remote_decode": True,
        "remote_cached_tokens": cached,
        "layerwise_transfer_id": transfer_id,
        **params,
    }


class TestMooncakeLayerwiseConnectorScheduler_More(unittest.TestCase):
    def setUp(self):
        self.config = MockVllmConfig()
        self.kv_cache_config = MockKVCacheConfig()
        self.scheduler = MooncakeLayerwiseConnectorScheduler(self.config, self.kv_cache_config, "test_engine")
        self.addCleanup(self.scheduler.shutdown)

    def test_get_num_new_matched_tokens_with_prefill_block_aligned(self):
        req = MockRequest(
            "req_prefill", prompt_token_ids=list(range(32)), kv_transfer_params={"do_remote_prefill": True}
        )
        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(req, num_computed_tokens=16)
        self.assertEqual(tokens, 16)
        self.assertTrue(async_flag)

    def test_update_state_after_alloc_prefill_records_and_resets_flag(self):
        req = MockRequest("req_u1", prompt_token_ids=list(range(24)), kv_transfer_params={"do_remote_prefill": True})
        req.num_computed_tokens = 0
        blocks = _MockBlocks(unhashed=[4, 5, 6], block_ids_tuple=([[4, 5, 6]],))

        with patch.object(self.scheduler, "_submit_metaserver"):
            self.scheduler.update_state_after_alloc(req, blocks, num_external_tokens=8)
        self.assertIn("req_u1", self.scheduler._reqs_need_recv)
        record = self.scheduler._reqs_need_recv["req_u1"]
        self.assertIs(record[0], req)
        self.assertEqual(record[1], 16)
        self.assertEqual(record[2], ([[4, 5, 6]],))
        self.assertFalse(req.kv_transfer_params.get("do_remote_prefill", True))

    def test_update_state_after_alloc_decode_records_send_layerwise(self):
        req = MockRequest(
            "req_u2",
            prompt_token_ids=list(range(10)),
            kv_transfer_params=_decode_params(remote_block_ids=[]),
        )
        blocks = _MockBlocks(unhashed=[], block_ids_tuple=([[7, 8, 9]],))
        self.scheduler.update_state_after_alloc(req, blocks, num_external_tokens=0)
        self.assertIn("req_u2", self.scheduler._reqs_need_send_layerwise)
        info = self.scheduler._reqs_need_send_layerwise["req_u2"]
        self.assertEqual(info.local_block_ids, [[[7, 8, 9]]])
        self.assertIs(info.request, req)

    def test_resume_after_final_prefill_does_not_replay_remote_writes(self):
        params = _decode_params(remote_block_ids=[[11, 12]])
        request = MockRequest("b", list(range(24)), params)

        def schedule(req, blocks, tokens):
            self.scheduler.update_state_after_alloc(req, _MockBlocks([], (blocks,)), num_external_tokens=0)
            output = _MockSchedulerOutput(
                new_reqs=[SimpleNamespace(req_id=req.request_id, num_computed_tokens=0)],
                num_sched={req.request_id: tokens},
            )
            return self.scheduler.build_connector_meta(output).requests

        # Preempting a partial chunk still requires a send from the new blocks.
        self.assertFalse(schedule(request, [1], 16)["b"].chunk_finish)
        final = schedule(request, [2, 3], 24)["b"]
        self.assertTrue(final.chunk_finish)
        self.assertEqual(final.local_block_ids, [[2, 3]])
        self.assertEqual(final.layerwise_transfer_id, TRANSFER_A)

        # Async scheduling can preempt B before the worker returns its output.
        # D may already have received DONE and reused that page.
        self.assertEqual(schedule(request, [4, 5], 24), {})
        self.assertNotIn("b", self.scheduler._reqs_need_send_layerwise)
        retry = MockRequest("b", list(range(24)), {**params, "layerwise_transfer_id": TRANSFER_B})
        self.assertEqual(schedule(retry, [6, 7], 24)["b"].layerwise_transfer_id, TRANSFER_B)

    def test_build_connector_meta_consumes_reqs_need_recv_and_clears(self):
        self.scheduler.vllm_config.kv_transfer_config.is_kv_consumer = True
        req = MockRequest(
            "req_b1",
            kv_transfer_params={
                "remote_block_ids": [[1, 2]],
                "remote_block_size": [[16]],
                "remote_engine_id": "E",
                "remote_host": "H",
                "remote_port": 5555,
                "remote_te_rpc_port": 6000,
                "remote_layer_metadata": {"layer0": _make_layer_metadata()},
            },
        )
        self.scheduler._reqs_need_recv["req_b1"] = (req, 0, ([100, 101],))
        meta = self.scheduler.build_connector_meta(_MockSchedulerOutput())
        self.assertIsInstance(meta, MooncakeLayerwiseConnectorMetadata)
        self.assertIn("req_b1", meta.requests)
        self.assertEqual(meta.requests["req_b1"].local_block_ids, [[100, 101]])
        self.assertEqual(len(self.scheduler._reqs_need_recv), 0)

    def test_build_connector_meta_accumulates_cached_blocks(self):
        send_req = SendReqInfo([[1, 2]], 0, 24, MockRequest("req_b2"))
        self.scheduler._reqs_need_send_layerwise["req_b2"] = send_req
        out = _MockSchedulerOutput(
            cached_req_ids=["req_b2"],
            cached_new_block_ids=[([3, 4],)],
            cached_num_computed=[24],
        )
        out.finished_req_ids = {"old"}
        meta = self.scheduler.build_connector_meta(out)
        self.assertEqual(meta.finished_req_ids, {"old"})
        self.assertEqual(meta.requests, {})
        self.assertEqual(send_req.local_block_ids, [[1, 2, 3, 4]])

    def test_build_connector_meta_excludes_speculative_tokens_before_final_send(self):
        params = _decode_params(cached=16, remote_block_ids=[[4, 5, 6]])
        request = MockRequest("req_b3", list(range(40)), params)
        self.scheduler._reqs_need_send_layerwise["req_b3"] = SendReqInfo([[1, 2]], 16, 24, request)
        out = _MockSchedulerOutput(
            cached_req_ids=["req_b3"],
            cached_new_block_ids=[([3],)],
            cached_num_computed=[24],
            num_sched={"req_b3": 16, "other": 8},
            scheduled_spec_decode_tokens={"req_b3": [100, 101]},
        )
        meta = self.scheduler.build_connector_meta(out)
        self.assertEqual(set(meta.requests), {"req_b3"})
        chunk = meta.requests["req_b3"]
        self.assertEqual(chunk.local_block_ids, [[1, 2, 3]])
        self.assertEqual(chunk.local_transed_tokens, 16)
        self.assertEqual(chunk.local_computed_tokens, 38)
        self.assertFalse(chunk.chunk_finish)
        self.assertTrue(request.kv_transfer_params["do_remote_decode"])

        final = self.scheduler.build_connector_meta(
            _MockSchedulerOutput(cached_req_ids=["req_b3"], cached_num_computed=[38], num_sched={"req_b3": 2})
        ).requests["req_b3"]
        self.assertTrue(final.chunk_finish)
        self.assertEqual(final.local_transed_tokens, 32)
        self.assertEqual(final.local_computed_tokens, 40)
        self.assertEqual(final.remote_cache_tokens, 16)
        self.assertFalse(request.kv_transfer_params["do_remote_decode"])
        self.assertTrue(params["do_remote_decode"])
        self.assertNotIn("req_b3", self.scheduler._reqs_need_send_layerwise)

    def test_build_connector_meta_keeps_allocation_if_final_metadata_fails(self):
        request = MockRequest("req_b4", kv_transfer_params={"do_remote_decode": True, "remote_cached_tokens": 0})
        send_req = SendReqInfo([[1]], 0, 0, request)
        self.scheduler._reqs_need_send_layerwise["req_b4"] = send_req
        out = _MockSchedulerOutput(num_sched={"req_b4": request.num_prompt_tokens})
        with (
            patch.object(MooncakeLayerwiseConnectorMetadata, "add_new_req", side_effect=RuntimeError("cannot emit")),
            self.assertRaisesRegex(RuntimeError, "cannot emit"),
        ):
            self.scheduler.build_connector_meta(out)
        self.assertTrue(request.kv_transfer_params["do_remote_decode"])
        self.assertIs(self.scheduler._reqs_need_send_layerwise["req_b4"], send_req)

    def test_request_finished_returns_false_none(self):
        ok, params = self.scheduler.request_finished(MockRequest("req_fin"), [1, 2])
        self.assertFalse(ok)
        self.assertIsNone(params)

    def test_abort_chunked_prefill_releases_only_cancelled_send_state(self):
        aborted = MockRequest("abort", kv_transfer_params=_decode_params(TRANSFER_A))
        keep = MockRequest("keep", kv_transfer_params=_decode_params(TRANSFER_B))
        for request in (aborted, keep):
            self.scheduler.update_state_after_alloc(request, _MockBlocks([]), 0)
        self.scheduler.request_finished_all_groups(aborted, ([1, 2],))
        self.assertEqual(set(self.scheduler._reqs_need_send_layerwise), {"keep"})
        self.scheduler.request_finished(keep, [1, 2])
        self.assertFalse(self.scheduler._reqs_need_send_layerwise)


class TestHelperFunctions(unittest.TestCase):
    def test_group_concurrent_contiguous(self):
        src: list[int] = [1, 2, 3, 5, 6]
        dst: list[int] = [10, 11, 12, 14, 15]
        src_groups, dst_groups = group_concurrent_contiguous(src, dst)
        self.assertEqual(len(src_groups), 2)
        self.assertEqual(src_groups[0], [1, 2, 3])
        self.assertEqual(src_groups[1], [5, 6])
        self.assertEqual(dst_groups[0], [10, 11, 12])
        self.assertEqual(dst_groups[1], [14, 15])

    def test_group_concurrent_contiguous_empty(self):
        src: list[int] = []
        dst: list[int] = []
        src_groups, dst_groups = group_concurrent_contiguous(src, dst)
        self.assertEqual(src_groups, [])
        self.assertEqual(dst_groups, [])

    def test_string_to_int64_hash(self):
        hash1 = string_to_int64_hash("test_string")
        hash2 = string_to_int64_hash("test_string")
        self.assertEqual(hash1, hash2)

        hash3 = string_to_int64_hash("different_string")
        self.assertNotEqual(hash1, hash3)

    def test_zmq_ctx_invalid_type(self):
        with self.assertRaises(ValueError), zmq_ctx("INVALID", "tcp://127.0.0.1:5555"):
            pass

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.make_zmq_socket")
    def test_zmq_ctx_ok(self, mock_make_socket):
        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket
        with zmq_ctx(REQ, "tcp://localhost:1234") as s:
            self.assertEqual(s, mock_socket)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    def test_ensure_zmq_send_success(self, _):
        mock_socket = MagicMock()
        path = "127.0.0.1:12345"
        ensure_zmq_send(mock_socket, b"hello", path)
        mock_socket.send.assert_called_once_with(b"hello")

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    def test_ensure_zmq_send_retry_and_fail(self, _):
        mock_socket = MagicMock()
        path = "127.0.0.1:12345"
        mock_socket.send.side_effect = ZMQError("send failed")
        with self.assertRaises(RuntimeError):
            ensure_zmq_send(mock_socket, b"hello", path, max_retries=2)
        self.assertEqual(mock_socket.send.call_count, 2)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    def test_ensure_zmq_recv_success(self, _):
        mock_socket = MagicMock()
        mock_socket.recv.return_value = b"response"
        mock_socket.poll.return_value = POLLIN
        data = ensure_zmq_recv(mock_socket, "127.0.0.1:12345")
        self.assertEqual(data, b"response")
        mock_socket.poll.assert_called_once_with(1000, POLLIN)
        mock_socket.recv.assert_called_once_with(flags=DONTWAIT)

    def test_ensure_zmq_recv_timeout_and_fail(self):
        sock = MagicMock()
        sock.poll.return_value = 0
        with self.assertRaises(RuntimeError):
            ensure_zmq_recv(sock, "unresponsive", timeout=0.01, max_retries=2)
        sock.recv.assert_not_called()
        self.assertEqual(sock.poll.call_count, 2)

    def test_metadata_timeout_releases_request_socket(self):
        worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
        worker._step_decoders = {}
        worker.encoder = MagicMock()
        worker.timeout = 0.01
        req = MagicMock(remote_host="127.0.0.1", remote_port=12345)
        ctx = MagicMock()
        sock = ctx.__enter__.return_value
        sock.poll.return_value = 0
        with (
            patch.object(layerwise, "zmq_ctx", return_value=ctx),
            self.assertRaisesRegex(RuntimeError, "Failed to receive"),
        ):
            worker.update_decoder_info("req", req)
        ctx.__exit__.assert_called_once()
        sock.recv.assert_not_called()

        with self.assertRaisesRegex(RuntimeError, "metadata unavailable"):
            worker.update_decoder_info("req", req)
        ctx.__enter__.assert_called_once()

    def test_restart_at_same_endpoint_rejects_previous_allocation_before_writing(self):
        worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.total_layers = 2
        worker.attn_resharding_group_idx = []
        worker.engine_id = "prefill"
        worker.engine = MagicMock()
        worker.pd_head_ratio = 1
        first = MooncakeAgentMetadata(6000, {}, "decode:1")
        restarted = MooncakeAgentMetadata(6001, {}, "decode:2")
        worker._query_decoder = MagicMock(side_effect=[first, restarted])
        req = SimpleNamespace(remote_engine_id="decode:1", remote_host="localhost", remote_port=1234)

        worker.prepare_layerwise_step(MooncakeLayerwiseConnectorMetadata())
        for _ in range(worker.total_layers):
            self.assertEqual(worker.update_decoder_info("a", req).remote_te_rpc_port, 6000)
        worker._query_decoder.assert_called_once()

        # The previous P task's next chunk still names the old D. Check before
        # even attempting to establish the unequal-TP transfer link.
        worker.prepare_layerwise_step(MooncakeLayerwiseConnectorMetadata())
        worker.pd_head_ratio = 2
        with self.assertRaisesRegex(RuntimeError, "instance mismatch"):
            worker.update_decoder_info("a", req)
        worker.engine.batch_transfer_sync_write.assert_not_called()
        worker.pd_head_ratio = 1
        fresh = SimpleNamespace(remote_engine_id="decode:2", remote_host="localhost", remote_port=1234)
        self.assertEqual(worker.update_decoder_info("b", fresh).remote_te_rpc_port, 6001)
        self.assertEqual(worker._query_decoder.call_count, 2)


class TestMooncakeLayerwiseConnectorForScheduler(unittest.TestCase):
    def _make_config(self):
        config = MockVllmConfig()
        kv_cache_config = MockKVCacheConfig()
        return config, kv_cache_config

    def test_restart_changes_scheduler_engine_id(self):
        config, kv_cache_config = self._make_config()
        original = MooncakeLayerwiseConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        config.instance_id = "restarted"
        restarted = MooncakeLayerwiseConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        self.assertNotEqual(original.connector_scheduler.engine_id, restarted.connector_scheduler.engine_id)

    def test_scheduler_role(self):
        config, kv_cache_config = self._make_config()
        connector = MooncakeLayerwiseConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        self.assertIsNotNone(connector.connector_scheduler)
        self.assertIsNone(connector.connector_worker)


class MockKVCacheBlocks:
    def get_unhashed_block_ids(self):
        return [4, 5, 6]


class MockSchedulerOutput:
    pass


class MockForwardContext:
    pass


class TestMooncakeLayerwiseConnector(unittest.TestCase):
    def setUp(self):
        self.config = MockVllmConfig()
        self.kv_cache_config = MockKVCacheConfig()
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0,1"

    def test_cache_written_hook_delegates_to_worker(self):
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector._is_kv_producer = True
        connector._connector_metadata = MooncakeLayerwiseConnectorMetadata()
        connector._connector_metadata.requests["req"] = MagicMock()
        connector.connector_worker = MagicMock()

        connector.on_kv_cache_written("layer0")

        connector.connector_worker.on_kv_cache_written.assert_called_once_with("layer0")


def test_layerwise_reuse_state_tracks_shared_physical_slots():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.index_to_name = {1: ["layer1"], 4: ["layer4"]}
    worker.layer_metadata = {
        "layer1": _make_layer_metadata(kv_caches_base_addr=[1000, 2000]),
        "layer4": _make_layer_metadata(kv_caches_base_addr=[1000, 2000]),
    }
    worker._storage_send_errors = {}
    worker._pending_reuse_layers = set()
    worker.kv_send_layer_thread = MagicMock()
    worker.kv_send_layer_thread.is_alive.return_value = True

    worker._init_layerwise_reuse_state()
    worker._mark_layer_reuse_pending(1)

    assert worker.layer_storage_slots[1] == worker.layer_storage_slots[4]
    assert all(not event.is_set() for event in worker.storage_send_done_events)
    worker._complete_layer_reuse(1, None)
    worker.wait_for_layer_reuse(4)


def test_layerwise_reuse_wait_propagates_mooncake_error():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.index_to_name = {1: ["layer1"], 4: ["layer4"]}
    worker.layer_metadata = {
        "layer1": _make_layer_metadata(kv_caches_base_addr=[1000, 2000]),
        "layer4": _make_layer_metadata(kv_caches_base_addr=[1000, 2000]),
    }
    worker._storage_send_errors = {}
    worker._pending_reuse_layers = set()
    worker.kv_send_layer_thread = MagicMock()
    worker.kv_send_layer_thread.is_alive.return_value = True

    worker._init_layerwise_reuse_state()
    worker._mark_layer_reuse_pending(1)
    worker._complete_layer_reuse(1, "write failed")

    with unittest.TestCase().assertRaisesRegex(RuntimeError, "write failed"):
        worker.wait_for_layer_reuse(4)


def _make_worker_for_cache_write_event_test():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        max_concurrent_batches=2,
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        model_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    worker.current_layer = 0
    worker.total_layers = 1
    worker.index_to_name = {0: ["layer0"]}
    worker.layer_metadata = {"layer0": _make_layer_metadata(tensor_group_idx=[0])}
    worker._cache_write_events = [None]
    worker.pd_head_ratio = 1
    worker.enable_c8_quant = False
    worker.enable_kv_quant = False
    worker.sparse_sfa_c8_layers = set()
    worker.kv_cache_specs = [MagicMock()]
    worker.kv_send_layer_thread = MagicMock()
    worker.kv_transfer_timeout_seconds = 1
    worker.update_decoder_info = MagicMock(side_effect=lambda _req_id, req_meta: req_meta)
    worker._mark_layer_reuse_pending = MagicMock()

    connector_metadata = MooncakeLayerwiseConnectorMetadata()
    req_meta = MagicMock()
    req_meta.local_block_ids = [[1]]
    connector_metadata.requests["req"] = req_meta
    return worker, connector_metadata


def test_mooncake_save_consumes_early_cache_write_event():
    worker, connector_metadata = _make_worker_for_cache_write_event_test()
    cache_write_event = MagicMock()

    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.torch.npu.Event",
        return_value=cache_write_event,
    ):
        worker.on_kv_cache_written("layer0")
        worker.save_kv_layer("layer0", [MagicMock(), MagicMock()], MagicMock(), connector_metadata)

    cache_write_event.record.assert_called_once_with()
    queued_send_task = worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
    assert worker._last_source_release is queued_send_task.source_released
    assert not worker._last_source_release.is_set()
    assert queued_send_task.wait_event is cache_write_event
    assert worker._cache_write_events == [None]


def test_mooncake_save_records_fallback_event_without_early_hook():
    worker, connector_metadata = _make_worker_for_cache_write_event_test()
    fallback_event = MagicMock()

    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.torch.npu.Event",
        return_value=fallback_event,
    ):
        worker.save_kv_layer("layer0", [MagicMock(), MagicMock()], MagicMock(), connector_metadata)

    fallback_event.record.assert_called_once_with()
    queued_send_task = worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
    assert queued_send_task.wait_event is fallback_event


def test_sparse_sfa_c8_save_skips_legacy_quantization_and_preserves_reuse_gate():
    worker, metadata = _make_worker_for_cache_write_event_test()
    worker.sparse_sfa_c8_layers = {"layer0"}
    worker.enable_c8_quant = True
    worker.enable_kv_quant = True
    worker.vllm_config.quant_config = SimpleNamespace(c8_quant_layers=[0], kvcache_quant_layers=[0])
    worker.resharding_stream = None
    worker.k_buffer = None
    worker.v_buffer = None
    write_event = MagicMock()
    worker._cache_write_events[0] = write_event
    worker.save_kv_layer("layer0", [torch.empty(2, 16, 1, 656, dtype=torch.float8_e4m3fn)], MagicMock(), metadata)

    task = worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
    assert task.wait_event is write_event
    assert task.k_cache is task.v_cache is task.k_quant_cache is task.v_quant_cache is None
    assert task.layer_names == ["layer0"]
    worker._mark_layer_reuse_pending.assert_called_once_with(0)
    assert worker.current_layer == 1


class TestMooncakeLayerwiseStepLifecycle(unittest.TestCase):
    def setUp(self):
        self.worker, _ = _make_worker_for_cache_write_event_test()
        # Reproduce a fresh worker: initialization used to happen only in
        # start_load_kv, which the runner can defer until after forward.
        del self.worker.current_layer
        self.worker.total_layers = 2
        self.worker.index_to_name = {0: ["layer0"], 1: ["mtp.layer1"]}
        # This step-order test replaces the sender, so complete its reads synchronously.
        self.worker.kv_send_layer_thread.send_queue.put.side_effect = lambda task, **_: task.source_released.set()
        self.worker.layer_metadata["mtp.layer1"] = _make_layer_metadata(tensor_group_idx=[0])
        self.worker.num_kv_cache_groups = 1
        self.worker.kernel_block_size_scale = [2]
        self.worker.attn_resharding_group_idx = set()
        self.worker._align_remote_block_ids = MagicMock()
        self.worker._get_kv_split_metadata = MagicMock(
            return_value={("decoder", 30300): {"local_block_ids": [3], "remote_block_ids": [5], "trans_count": 1}}
        )
        self.connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        self.connector._kv_transfer_config = self.worker.vllm_config.kv_transfer_config
        self.connector._is_kv_producer = True
        self.connector._connector_metadata = None
        self.connector.connector_worker = self.worker
        # Completion polling is unrelated to step initialization and requires
        # background transfer threads. Keep the real bind/load/save hooks.
        self.connector.get_transfer_results = MagicMock()
        self.connector.get_block_ids_with_load_errors = MagicMock(return_value=set())
        self.connector.get_kv_connector_stats = MagicMock(return_value=None)
        self.connector.get_kv_connector_kv_cache_events = MagicMock(return_value=None)
        self.connector.build_connector_worker_meta = MagicMock(return_value=None)

    def _run_producer_steps(self, has_sync_kv_loads):
        # register_kv_caches is the only constructor hook that needs a real
        # kv_cache_config; bind/load/save stay real throughout the test.
        self.connector.register_kv_caches = MagicMock()
        with (
            patch(
                "vllm.v1.worker.gpu.kv_connector.get_kv_transfer_group",
                return_value=self.connector,
            ),
            patch("vllm.v1.worker.gpu.kv_connector.is_forward_context_available", return_value=True),
            patch("vllm.v1.worker.gpu.kv_connector.get_forward_context", return_value=SimpleNamespace()),
            patch("torch.npu.Event", side_effect=lambda: MagicMock()),
        ):
            if vllm_version_is("0.35.0"):
                runner = ActiveKVConnector(self.worker.vllm_config, {})
            else:
                self.worker.vllm_config.kv_transfer_config.enable_kv_checksum = False
                runner = ActiveKVConnector(self.worker.vllm_config, MagicMock(), {}, MagicMock())
            for step in range(2):
                metadata = MooncakeLayerwiseConnectorMetadata()
                metadata.requests["req"] = SimpleNamespace(local_block_ids=[[3]], remote_block_ids=[[5]])
                scheduler_output = SimpleNamespace(
                    kv_connector_metadata=metadata,
                    has_sync_kv_loads=has_sync_kv_loads,
                    has_pending_kv_transfers=False,
                    finished_req_ids=set(),
                )
                # Execute the runner's pre-forward hook: bind the step metadata
                # (which prepares layerwise counters and send mappings), then
                # start sync loads. Async loads are deferred to post_forward.
                runner.pre_forward(scheduler_output)
                self.assertEqual(self.worker.current_layer, 0)
                self.assertEqual(self.worker._cache_write_events, [None, None])
                self.assertEqual(metadata.requests["req"].local_block_ids, [[6, 7]])
                self.assertEqual(metadata.requests["req"].remote_block_ids, [[10, 11]])
                self.connector.on_kv_cache_written("layer0")
                event = self.worker._cache_write_events[0]
                self.connector.save_kv_layer("layer0", [], MagicMock())
                task = self.worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
                self.assertIs(task.wait_event, event)
                self.assertEqual(task.layer_idx, 0)
                # The deferred start_load_kv (in post_forward) must not reset
                # the MTP position or expand the scheduler block IDs a second
                # time.
                runner.post_forward(set(), defer_finalize=True)
                self.assertEqual(self.worker.current_layer, 1)
                self.assertEqual(metadata.requests["req"].local_block_ids, [[6, 7]])
                self.connector.on_kv_cache_written("mtp.layer1")
                self.connector.save_kv_layer("mtp.layer1", [], MagicMock())
                task = self.worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
                self.assertEqual(task.layer_idx, 1)
                self.assertEqual(self.worker.current_layer, 2)
                self.assertEqual(self.worker._get_kv_split_metadata.call_count, step + 1)
                runner.finalize_step()
                self.assertFalse(self.connector.has_connector_metadata())

    @unittest.skipUnless(
        DEFERS_FINALIZE,
        "the connector API has no deferred finalize hook on this vLLM version",
    )
    def test_producer_step_lifecycle_deferred_and_pre_forward_loads(self):
        # has_sync_kv_loads=False: deferred load prepares the first forward
        # and preserves MTP across steps.
        # has_sync_kv_loads=True: pre-forward load does not prepare twice.
        for has_sync_kv_loads in (False, True):
            with self.subTest(has_sync_kv_loads=has_sync_kv_loads):
                # Each case needs a fresh worker/connector: the step counters
                # asserted in _run_producer_steps are per-case absolutes, and
                # the fixture built in setUp would carry calls over.
                self.setUp()
                self._run_producer_steps(has_sync_kv_loads=has_sync_kv_loads)

    def test_empty_producer_step_resets_state_without_sending(self):
        self.worker.current_layer = 2
        self.worker._cache_write_events = [MagicMock(), MagicMock()]
        self.connector.bind_connector_metadata(MooncakeLayerwiseConnectorMetadata())
        self.connector.start_load_kv(None)
        self.connector.on_kv_cache_written("layer0")
        self.connector.save_kv_layer("layer0", [], MagicMock())
        self.assertEqual(self.worker.current_layer, 0)
        self.assertEqual(self.worker._cache_write_events, [None, None])
        self.worker.kv_send_layer_thread.send_queue.put.assert_not_called()
        self.worker._get_kv_split_metadata.assert_not_called()

    def test_consumer_receive_tracking_stays_in_start_load(self):
        self.connector._is_kv_producer = False
        self.worker.dcp_size = 1
        self.worker.vllm_config.kv_transfer_config = SimpleNamespace(is_kv_producer=False, is_kv_consumer=True)
        self.connector._kv_transfer_config = self.worker.vllm_config.kv_transfer_config
        self.worker.request_map = {}
        self.worker._recving_metadata = {}
        self.worker._recv_started_at = {}
        self.worker.virtual_request = set()
        self.worker.kv_recv_layer_thread = MagicMock()
        metadata = MooncakeLayerwiseConnectorMetadata()
        metadata.requests = {
            "req": SimpleNamespace(do_virtual=False, local_block_ids=[[1]], layerwise_transfer_id=TRANSFER_A),
            "virtual": SimpleNamespace(do_virtual=True),
        }
        self.connector.bind_connector_metadata(metadata)
        self.assertEqual(self.worker.request_map, {})
        self.connector.start_load_kv(None)
        self.assertEqual(self.worker.request_map, {TRANSFER_A: "req"})
        self.assertIs(self.worker._recving_metadata["req"], metadata.requests["req"])
        self.assertEqual(self.worker.virtual_request, {"virtual"})
        self.worker._get_kv_split_metadata.assert_not_called()


class TestMooncakeLayerwiseConnectorWorker(unittest.TestCase):
    def setUp(self):
        self.mock_transfer_engine = MagicMock()
        self.mock_transfer_engine.get_rpc_port.return_value = 9090
        self.mock_transfer_engine.initialize.return_value = 0
        self.mock_transfer_engine.register_memory.return_value = 0

        self.patches = [
            patch("torch.Tensor.size", return_value=(10, 16, 8, 16)),
            patch("torch.Tensor.element_size", return_value=4),
            patch("torch.Tensor.data_ptr", return_value=0x1000),
            patch("math.prod", return_value=128),
            patch("random.Random"),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_tp_group",
                return_value=None,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_ip",
                return_value="127.0.0.1",
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.string_to_int64_hash",
                side_effect=lambda s: hash(s),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.global_te.get_transfer_engine",
                return_value=self.mock_transfer_engine,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.global_te.register_buffer",
                return_value=None,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.KVCacheSendingLayerThread",
                MagicMock(),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.KVCacheRecvingLayerThread",
                MagicMock(),
            ),
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger", MagicMock()),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.threading.Event", MagicMock()
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_ascend_config",
                return_value=_layerwise_config(),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_pcp_group",
            ),
        ]

        for p in self.patches:
            p.start()  # type: ignore

        self.vllm_config = MockVllmConfig()
        self.engine_id = "test_engine"
        mock_k = MagicMock()
        mock_k.shape = (10, 16, 8, 16)
        mock_k.data_ptr.return_value = 0x1000
        mock_k.element_size.return_value = 4
        mock_v = MagicMock()
        mock_v.shape = (10, 16, 8, 16)
        mock_v.data_ptr.return_value = 0x2000
        mock_v.element_size.return_value = 4
        self.kv_caches = {"encoder.layer.0": (mock_k, mock_v)}
        self.vllm_config.parallel_config.tensor_parallel_size = 1
        self.vllm_config.parallel_config.prefill_context_parallel_size = 1
        self.vllm_config.parallel_config.decode_context_parallel_size = 1
        self.vllm_config.parallel_config.data_parallel_rank = 0
        self.vllm_config.kv_transfer_config.kv_port = 1234

        self.kv_cache_config = MockKVCacheConfig()

    def tearDown(self):
        for p in self.patches:
            p.stop()  # type: ignore

    def test_register_records_physical_stride_for_interleaved_kv_cache(self):
        # Use real tensor sizes, pointers, and shape products for this layout.
        for patcher in self.patches[:4]:
            patcher.stop()
        cache = torch.empty((10, 2, 16, 1, 16), dtype=torch.float32).permute(1, 0, 2, 3, 4)
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, self.kv_cache_config, self.engine_id)
        worker.register_kv_caches({"encoder.layer.0": (cache[0], cache[1])})
        metadata = worker.layer_metadata["encoder.layer.0"]
        assert metadata.block_len == [1024, 1024]
        assert metadata.block_stride == [2048, 2048]

    def test_dcp_routes_uneven_blocks_to_the_matching_decode_rank(self):
        module = MooncakeLayerwiseConnectorWorker.__module__
        parallel = self.vllm_config.parallel_config
        parallel.tensor_parallel_size = parallel.decode_context_parallel_size = 2
        # Three blocks alternate between ranks. Only rank 0 owns the tail.
        for rank, local_ids, remote_ids in ((0, [5, 8], [10, 20]), (1, [5], [10])):
            with (
                self.subTest(rank=rank),
                patch(f"{module}.get_tensor_model_parallel_rank", return_value=rank),
                patch(f"{module}.get_dcp_group", return_value=SimpleNamespace(world_size=2, rank_in_group=rank)),
            ):
                worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, self.kv_cache_config, self.engine_id)
                meta = ReqMeta(
                    local_block_ids=[[5, 8]],
                    token_ids=None,
                    remote_block_ids=[[10, 20]],
                    remote_block_size=[[16]],
                    remote_engine_id="decode",
                    remote_host="localhost",
                    remote_port=7000,
                    remote_te_rpc_port=None,
                    remote_layer_metadata=None,
                    metaserver=None,
                    remote_tp_size=2,
                    remote_pcp_size=1,
                    remote_dcp_size=2,
                    prompt_len=48,
                    local_computed_tokens=48,
                    chunk_finish=True,
                )
                transfers = worker._get_kv_split_metadata(meta, "req", 0)
                self.assertEqual(
                    transfers,
                    {
                        ("localhost", 7000 + rank): {
                            "local_block_ids": local_ids,
                            "remote_block_ids": remote_ids,
                            "trans_count": 1,
                        }
                    },
                )

    def test_register_kv_caches_producer(self):
        self.vllm_config.kv_transfer_config.is_kv_producer = True
        self.vllm_config.kv_transfer_config.is_kv_consumer = False
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, self.kv_cache_config, self.engine_id)
        worker.register_kv_caches(self.kv_caches)
        self.assertEqual(len(worker.layer_metadata), 1)
        self.assertIsNotNone(worker.kv_send_layer_thread)
        self.assertIsNone(worker.kv_recv_layer_thread)

    def test_register_kv_caches_consumer(self):
        self.vllm_config.kv_transfer_config.is_kv_producer = False
        self.vllm_config.kv_transfer_config.is_kv_consumer = True
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, self.kv_cache_config, self.engine_id)
        worker.register_kv_caches(self.kv_caches)
        self.assertEqual(len(worker.layer_metadata), 1)
        self.assertIsNone(worker.kv_send_layer_thread)
        self.assertIsNotNone(worker.kv_recv_layer_thread)

    def test_register_kv_caches_mla_case(self):
        mla_cache1 = MagicMock()
        mla_cache1.size.return_value = (10, 16, 1, 16)
        mla_cache1.shape = (10, 16, 1, 16)
        mla_cache1.data_ptr.return_value = 0x1000
        mla_cache1.element_size.return_value = 4
        mla_cache2 = MagicMock()
        mla_cache2.size.return_value = (10, 16, 1, 8)
        mla_cache2.shape = (10, 16, 1, 8)
        mla_cache2.data_ptr.return_value = 0x2000
        mla_cache2.element_size.return_value = 4
        mla_caches = {"encoder.layer.0": (mla_cache1, mla_cache2)}
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, self.kv_cache_config, self.engine_id)
        worker.register_kv_caches(mla_caches)
        self.assertTrue(worker.use_mla)
        self.assertEqual(len(worker.layer_metadata["encoder.layer.0"].block_len), 2)

    def _make_packed_sfa_worker(self, *, c8=True):
        layer_name = "model.layers.0.self_attn.attn"
        group = MagicMock()
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={
                layer_name: AscendMLAAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=656,
                    dtype=torch.float8_e4m3fn,
                    cache_sparse_sfa_c8=c8,
                    cache_sparse_sfa_turboquant=not c8,
                )
            },
        )
        group.layer_names = [layer_name]
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = [group]
        kv_cache_config.kv_cache_tensors = []
        kv_cache_config.num_blocks = 10
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, kv_cache_config, self.engine_id)
        return worker, layer_name

    def test_register_kv_caches_accepts_sparse_sfa_c8_without_quant_staging(self):
        for producer in (True, False):
            with self.subTest(producer=producer):
                self.vllm_config.kv_transfer_config.is_kv_producer = producer
                self.vllm_config.kv_transfer_config.is_kv_consumer = not producer
                worker, layer_name = self._make_packed_sfa_worker()
                worker.enable_c8_quant = worker.enable_kv_quant = True
                indexer_name = "model.layers.0.self_attn.indexer.k_cache"
                group = worker.kv_cache_config.kv_cache_groups[0]
                group.layer_names.append(indexer_name)
                group.kv_cache_spec.kv_cache_specs[indexer_name] = MagicMock()
                caches: dict[str, tuple[MagicMock, ...]] = {}
                # Register indexer first to check it never selects quant staging.
                for name, count in ((indexer_name, 2), (layer_name, 1)):
                    tensors: list[MagicMock] = []
                    for _ in range(count):
                        cache = MagicMock()
                        cache.shape = (10, 16, 1, 128)
                        cache.element_size.return_value = 1
                        cache.data_ptr.return_value = 0x1000 * (len(caches) * 2 + len(tensors) + 1)
                        cache.is_contiguous.return_value = True
                        tensors.append(cache)
                    caches[name] = tuple(tensors)
                with patch.object(worker, "create_kv_buffer") as create_buffer:
                    worker.register_kv_caches(caches)
                create_buffer.assert_not_called()
                self.assertEqual(worker.sparse_sfa_c8_layers, {layer_name})
                self.assertEqual(worker.attn_resharding_group_idx, set())
                self.assertEqual(len(worker.layer_metadata[layer_name].block_len), 1)
                self.assertEqual(len(worker.layer_metadata[indexer_name].block_len), 2)
                self.assertEqual(worker.index_to_name[0], [layer_name, indexer_name])
                if producer:
                    # Legacy quant flags must not access an absent staging buffer.
                    worker.prepare_layerwise_step(MooncakeLayerwiseConnectorMetadata())

    def test_register_kv_caches_rejects_noncontiguous_or_split_sparse_sfa_c8(self):
        for split in (False, True):
            with self.subTest(split=split):
                worker, layer_name = self._make_packed_sfa_worker()
                cache = MagicMock()
                cache.is_contiguous.return_value = False
                caches = (cache, cache) if split else (cache,)
                with self.assertRaisesRegex(NotImplementedError, "one contiguous packed cache tensor"):
                    worker.register_kv_caches({layer_name: caches})

    def test_register_c8_spec_without_packed_layout_property(self):
        @dataclass(frozen=True, kw_only=True)
        class C8Spec(MLAAttentionSpec):
            cache_sparse_sfa_c8: bool = True

        worker, layer_name = self._make_packed_sfa_worker()
        spec = C8Spec(block_size=16, num_kv_heads=1, head_size=656, dtype=torch.float8_e4m3fn)
        self.assertFalse(hasattr(spec, "uses_packed_sfa_main_cache"))
        worker.kv_cache_specs[0].kv_cache_specs[layer_name] = spec
        cache = MagicMock()
        cache.shape = (10, 16, 1, 656)
        cache.data_ptr.return_value = 0x1000
        cache.element_size.return_value = 1
        cache.is_contiguous.return_value = True
        with patch.object(worker, "create_kv_buffer") as create_buffer:
            worker.register_kv_caches({layer_name: (cache,)})
        create_buffer.assert_not_called()
        self.assertEqual(worker.sparse_sfa_c8_layers, {layer_name})

    def test_register_kv_caches_still_rejects_turboquant_main_cache(self):
        worker, layer_name = self._make_packed_sfa_worker(c8=False)

        with self.assertRaisesRegex(NotImplementedError, "does not support packed SFA main KV caches"):
            worker.register_kv_caches({layer_name: (MagicMock(),)})

        self.assertEqual(worker.layer_metadata, {})

    def test_register_kv_caches_groups_optional_indexer_by_physical_layer(self):
        main_0 = "model.layers.0.self_attn.attn"
        indexer_0 = "model.layers.0.self_attn.indexer.k_cache"
        main_1 = "model.layers.1.self_attn.attn"
        group = MagicMock()
        group.kv_cache_spec = MagicMock(block_size=16)
        group.layer_names = [main_0, indexer_0, main_1]
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = [group]
        kv_cache_config.kv_cache_tensors = []
        kv_cache_config.num_blocks = 10

        def make_cache(addr, tensor_count=2):
            caches = []
            for offset in range(tensor_count):
                cache = MagicMock()
                cache.shape = (10, 16, 1, 16)
                cache.data_ptr.return_value = addr + offset * 0x1000
                cache.element_size.return_value = 4
                caches.append(cache)
            return tuple(caches)

        kv_caches = {
            main_0: make_cache(0x10000),
            indexer_0: make_cache(0x20000, tensor_count=1),
            main_1: make_cache(0x30000),
        }
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, kv_cache_config, self.engine_id)

        worker.register_kv_caches(kv_caches)

        self.assertEqual(worker.index_to_name[0], [main_0, indexer_0])
        self.assertEqual(worker.index_to_name[1], [main_1])
        self.assertEqual(worker.total_layers, 2)

    def test_register_kv_caches_rejects_dcp_replicated_indexer_scale(self):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        group = MagicMock()
        group.kv_cache_spec = MagicMock(block_size=16)
        group.layer_names = [main_name, indexer_name]
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = [group]
        kv_cache_config.kv_cache_tensors = []
        kv_cache_config.num_blocks = 10

        main_cache = MagicMock()
        main_cache.shape = (10, 16, 1, 16)
        main_cache.data_ptr.return_value = 0x10000
        main_cache.element_size.return_value = 4
        indexer_cache = MagicMock()
        indexer_cache.shape = (20, 16, 1, 16)
        indexer_cache.data_ptr.return_value = 0x20000
        indexer_cache.element_size.return_value = 4
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, kv_cache_config, self.engine_id)

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.global_te.register_buffer"
            ) as register_buffer,
            self.assertRaisesRegex(NotImplementedError, "DCP replicated indexer cache"),
        ):
            worker.register_kv_caches(
                {
                    main_name: (main_cache,),
                    indexer_name: (indexer_cache,),
                }
            )

        register_buffer.assert_not_called()

    def test_register_kv_caches_rejects_components_in_different_groups(self):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        main_group = MagicMock()
        main_group.kv_cache_spec = MagicMock(block_size=16)
        main_group.layer_names = [main_name]
        indexer_group = MagicMock()
        indexer_group.kv_cache_spec = MagicMock(block_size=16)
        indexer_group.layer_names = [indexer_name]
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = [main_group, indexer_group]
        kv_cache_config.kv_cache_tensors = []
        kv_cache_config.num_blocks = 10

        def make_cache(addr, tensor_count):
            caches = []
            for offset in range(tensor_count):
                cache = MagicMock()
                cache.shape = (10, 16, 1, 16)
                cache.data_ptr.return_value = addr + offset * 0x1000
                cache.element_size.return_value = 4
                caches.append(cache)
            return tuple(caches)

        kv_caches = {
            main_name: make_cache(0x10000, 2),
            indexer_name: make_cache(0x20000, 1),
        }
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, kv_cache_config, self.engine_id)

        with self.assertRaisesRegex(AssertionError, "must share one KV cache group"):
            worker.register_kv_caches(kv_caches)

    def test_register_kv_caches_uses_main_cache_for_quant_staging_buffer(self):
        main_name = "model.layers.0.self_attn.attn"
        indexer_name = "model.layers.0.self_attn.indexer.k_cache"
        group = MagicMock()
        group.kv_cache_spec = MagicMock(block_size=16)
        group.layer_names = [indexer_name, main_name]
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = [group]
        kv_cache_config.kv_cache_tensors = []
        kv_cache_config.num_blocks = 10

        indexer_cache = MagicMock()
        indexer_cache.shape = (10, 16, 1, 16)
        indexer_cache.data_ptr.return_value = 0x10000
        indexer_cache.element_size.return_value = 4
        main_k_cache = MagicMock()
        main_k_cache.shape = (10, 16, 1, 16)
        main_k_cache.data_ptr.return_value = 0x20000
        main_k_cache.element_size.return_value = 4
        main_v_cache = MagicMock()
        main_v_cache.shape = (10, 16, 1, 16)
        main_v_cache.data_ptr.return_value = 0x30000
        main_v_cache.element_size.return_value = 4
        main_cache = (main_k_cache, main_v_cache)
        kv_caches = {
            indexer_name: (indexer_cache,),
            main_name: main_cache,
        }
        worker = MooncakeLayerwiseConnectorWorker(self.vllm_config, kv_cache_config, self.engine_id)
        worker.enable_kv_quant = True
        worker.create_kv_buffer = MagicMock()

        worker.register_kv_caches(kv_caches)

        worker.create_kv_buffer.assert_called_once_with(main_cache)
