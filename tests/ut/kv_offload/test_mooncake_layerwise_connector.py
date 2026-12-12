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
from unittest.mock import MagicMock, patch

import httpx
import pytest
import torch
import zmq

fake_engine = types.ModuleType("mooncake.engine")
fake_engine.TransferEngine = MagicMock()  # type: ignore[attr-defined]
sys.modules["mooncake.engine"] = fake_engine
fake_torch_npu = types.ModuleType("torch_npu")
fake_torch_npu.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
fake_torch_npu.npu = MagicMock()  # type: ignore[attr-defined]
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

# The deferred-finalize hook only exists on the newer connector API; the
# release lane finalizes inside post_forward().
DEFERS_FINALIZE = "defer_finalize" in inspect.signature(ActiveKVConnector.post_forward).parameters

GET_META_MSG = b"get_meta_msg"
DONE_SENDING_MSG = b"done_sending_msg"


@pytest.fixture(autouse=True)
def _mock_layerwise_ascend_config():
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_ascend_config",
        return_value=SimpleNamespace(
            pd_tp_ratio=1, num_head_replica=1, pd_head_ratio=1, kv_transfer_timeout_seconds=360.0
        ),
    ):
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


class TestKVCacheSendingLayerThread(unittest.TestCase):
    def setUp(self):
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

    def test_pcp_prefix_hit_signals_when_final_group_has_no_write(self):
        # For the 8-token suffix, rank 0 writes only group 0 and rank 1
        # writes only group 1. D needs one notification from each rank.
        worker, metadata = _make_worker_for_cache_write_event_test()
        worker.tp_size = worker.dcp_size = 1
        worker.pcp_size = 2
        worker.tp_rank = worker.dcp_rank = worker.pcp_rank = 0
        worker.total_num_kv_heads = 8
        worker.use_mla = False
        worker.num_kv_cache_groups = 2
        worker.block_size = [8, 16]
        worker.kv_cache_specs = [SimpleNamespace(block_size=size) for size in worker.block_size]
        worker.kernel_block_size_scale = [1, 1]
        worker.attn_resharding_group_idx = set()
        req = self.req_meta_base
        req.remote_tp_size = 1
        req.local_block_ids = [[5, 8], [9]]
        req.remote_block_ids = [[10, 11, 12], [20, 21]]
        req.remote_block_size = [8, 16]
        req.remote_cache_tokens = 16
        req.local_computed_tokens = req.prompt_len = 24
        req.chunk_finish = True
        metadata.requests = {"req": req}
        worker.prepare_layerwise_step(metadata)
        mapped = metadata.requests["req"]
        self.assertEqual(mapped.local_block_ids, [[8], []])
        self.assertEqual(mapped.trans_count, [2, 2])

        worker.layer_metadata["layer0"].tensor_group_idx = [1]
        worker._cache_write_events = [MagicMock()]
        worker.save_kv_layer("layer0", [], None, metadata)
        task = worker.kv_send_layer_thread.send_queue.put.call_args.args[0]
        self.assertFalse(task.send_request)
        self.thread.total_layers = 1
        self.thread.layer_metadata = worker.layer_metadata
        self.thread.send_queue.put(task)
        self.thread._handle_request(self.thread.send_queue.get_nowait())
        self.engine.batch_transfer_sync_write.assert_not_called()
        self.thread.callback_func.assert_called_once_with("req", mapped, 1, trans_flag=True)

    def test_shutdown_joins_idle_sender(self):
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_world_group",
            return_value=SimpleNamespace(local_rank=0),
        ):
            self.thread.start()
            self.assertTrue(self.ready_event.wait(2))
            self.thread.shutdown(timeout=2)
        self.assertFalse(self.thread.is_alive())
        self.engine.batch_transfer_sync_write.assert_not_called()

    def test_sender_startup_propagates_device_initialization_failure(self):
        error = RuntimeError("device unavailable")
        self.addCleanup(self.thread.shutdown, timeout=2)
        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_world_group",
                return_value=SimpleNamespace(local_rank=0),
            ),
            patch.object(torch.npu, "set_device", side_effect=error),
            self.assertRaisesRegex(RuntimeError, "Failed to start Mooncake KVCacheSendingLayerThread") as failed,
        ):
            self.thread.start_and_wait()
        self.thread.shutdown(timeout=2)
        self.assertIs(failed.exception.__cause__, error)
        self.assertFalse(self.thread.is_alive())

    def test_wait_for_save_protects_sources_until_last_transfer_finishes(self):
        active, release = threading.Event(), threading.Event()
        worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
        worker.kv_transfer_timeout_seconds = 0.02
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector._is_kv_producer = True
        connector.connector_worker = worker
        first, last = threading.Event(), threading.Event()
        worker._last_source_release = last

        def transfer(task):
            if task.layer_idx == 1:
                active.set()
                release.wait(2)

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_world_group",
                return_value=SimpleNamespace(local_rank=0),
            ),
            patch.object(self.thread, "_transfer_kv_cache", side_effect=transfer),
        ):
            self.thread.start()
            try:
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
            finally:
                release.set()
                self.thread.shutdown(timeout=2)

    def test_shutdown_refuses_to_release_an_active_sender(self):
        active, release = threading.Event(), threading.Event()

        def transfer(task):
            active.set()
            release.wait(2)

        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_world_group",
                return_value=SimpleNamespace(local_rank=0),
            ),
            patch.object(self.thread, "_transfer_kv_cache", side_effect=transfer),
        ):
            self.thread.start()
            try:
                self.thread.send_queue.put(SendTask(layer_idx=0, layer_name="layer0"))
                self.assertTrue(active.wait(2))
                with self.assertRaisesRegex(RuntimeError, "retaining registered KV buffers"):
                    self.thread.shutdown(timeout=0.01)
                self.assertTrue(self.thread.is_alive())
            finally:
                release.set()
                self.thread.shutdown(timeout=2)
        self.assertFalse(self.thread.is_alive())

    def test_transfer_preserves_interleaved_kv_blocks_and_unselected_memory(self):
        for source_interleaved, destination_interleaved in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(source=source_interleaved, destination=destination_interleaved):
                source = torch.arange(2 * 8 * 4 * 2, dtype=torch.float32)
                destination = torch.full_like(source, -1)
                source = (
                    source.view(8, 2, 4, 1, 2).permute(1, 0, 2, 3, 4)
                    if source_interleaved
                    else source.view(2, 8, 4, 1, 2)
                )
                destination = (
                    destination.view(8, 2, 4, 1, 2).permute(1, 0, 2, 3, 4)
                    if destination_interleaved
                    else destination.view(2, 8, 4, 1, 2)
                )

                def metadata(tensor):
                    return LayerMetadata(
                        tensor_group_idx=[0, 0],
                        kv_caches_base_addr=[part.data_ptr() for part in tensor],
                        block_len=[32, 32],
                        block_size_scale=[1, 1],
                        block_stride=[part.stride(0) * part.element_size() for part in tensor],
                    )

                self.thread.pd_head_ratio = 1
                self.thread.layer_metadata = {"layer0": metadata(source)}
                req_meta = self.req_meta_base
                req_meta.local_block_ids = [[1, 2, 4]]
                req_meta.remote_block_ids = [[2, 3, 5]]
                req_meta.remote_layer_metadata = {"layer0": metadata(destination)}
                # Older peers omit stride and are supported for contiguous layouts.
                if not destination_interleaved:
                    req_meta.remote_layer_metadata["layer0"].block_stride = []
                task = SendTask(send_request={"req": req_meta}, layer_idx=0, layer_name="layer0")
                sources, destinations, lengths = self.thread.get_transfer_meta(task, "req", req_meta, "layer0", 0)
                for src, dst, length in zip(sources, destinations, lengths):
                    ctypes.memmove(dst, src, length)

                torch.testing.assert_close(destination[:, [2, 3, 5]], source[:, [1, 2, 4]])
                assert torch.all(destination[:, [0, 1, 4, 6, 7]] == -1)

    def test_quantized_staging_respects_destination_block_stride(self):
        destination = torch.full((8, 2, 64), -1, dtype=torch.int8)
        self.thread.k_buffer = torch.arange(64, dtype=torch.int8)
        self.thread.v_buffer = torch.arange(128, dtype=torch.int8)
        self.thread.pd_head_ratio = 1
        self.thread.enable_kv_quant = True
        self.thread.layer_metadata = {"layer0": _make_layer_metadata(block_len=[64, 64])}
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[1, 2]]
        req_meta.remote_layer_metadata = {
            "layer0": _make_layer_metadata(
                kv_caches_base_addr=[destination[:, i].data_ptr() for i in range(2)],
                block_len=[32, 64],
                block_stride=[128, 128],
            )
        }
        task = SendTask(send_request={"req": req_meta}, layer_idx=0, layer_name="layer0")
        task.k_quant_cache = self.thread.k_buffer
        task.group_rearrange_block_ids = [[5, 6]]
        sources, destinations, lengths = self.thread.get_transfer_meta(task, "req", req_meta, "layer0", 0)
        for src, dst, length in zip(sources, destinations, lengths):
            ctypes.memmove(dst, src, length)
        torch.testing.assert_close(destination[[1, 2], 0, :32], self.thread.k_buffer.view(2, 32))
        torch.testing.assert_close(destination[[1, 2], 1], self.thread.v_buffer.view(2, 64))
        assert torch.all(destination[[1, 2], 0, 32:] == -1)
        assert torch.all(destination[[0, 3, 4, 5, 6, 7]] == -1)

    def test_resharded_staging_preserves_other_heads_in_strided_destination(self):
        destination = torch.full((8, 2, 64), -1, dtype=torch.int8)
        self.thread.k_buffer = torch.arange(64, dtype=torch.int8)
        self.thread.v_buffer = torch.arange(64, dtype=torch.int8) + 1
        self.thread.pd_head_ratio = 2
        self.thread.tp_rank = 1
        self.thread.num_head_replica = 1
        self.thread.layer_metadata = {"layer0": _make_layer_metadata(block_len=[32, 32])}
        req_meta = self.req_meta_base
        req_meta.local_block_ids = [[5, 6]]
        req_meta.remote_block_ids = [[1, 2]]
        req_meta.remote_layer_metadata = {
            "layer0": _make_layer_metadata(
                kv_caches_base_addr=[destination[:, i].data_ptr() for i in range(2)],
                block_len=[64, 64],
                block_stride=[128, 128],
            )
        }
        task = SendTask(send_request={"req": req_meta}, layer_idx=0, layer_name="layer0")
        task.k_cache = self.thread.k_buffer
        task.group_rearrange_block_ids = [[5, 6]]
        sources, destinations, lengths = self.thread.get_transfer_meta(task, "req", req_meta, "layer0", 0)
        for src, dst, length in zip(sources, destinations, lengths):
            ctypes.memmove(dst, src, length)
        torch.testing.assert_close(destination[[1, 2], 0, 32:], self.thread.k_buffer.view(2, 32))
        torch.testing.assert_close(destination[[1, 2], 1, 32:], self.thread.v_buffer.view(2, 32))
        assert torch.all(destination[[1, 2], :, :32] == -1)
        assert torch.all(destination[[0, 3, 4, 5, 6, 7]] == -1)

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

        self.thread._handle_request(task)

        callback.assert_called_once_with(2, "write failed")
        self.thread.callback_func.assert_called_once_with("req", req_meta, 0, trans_flag=False)
        self.assertEqual(self.thread.send_queue.unfinished_tasks, 0)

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
        self.thread._handle_request(send_task)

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

        self.thread._handle_request(send_task)

        self.thread.callback_func.assert_called_once_with("req", req_meta, 0, trans_flag=False)


class TestKVCacheRecvingLayerThread(unittest.TestCase):
    def setUp(self):
        self.meta = MooncakeAgentMetadata(
            te_rpc_port=6000,
            layer_metadata={"layer0": _make_layer_metadata()},
        )
        self.ready_event = threading.Event()

    def test_get_and_clear_done_requests(self):
        th = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=5555,
            tp_size=2,
            pd_head_ratio=1,
            local_engine_id="engineA",
            metadata=self.meta,
            ready_event=self.ready_event,
        )

        with th.lock:
            th.done_requests.update({"r1", "r2"})
        got = th.get_and_clear_done_requests()
        self.assertEqual(got, {"r1", "r2"})

        got2 = th.get_and_clear_done_requests()
        self.assertEqual(got2, set())

    def test_get_and_clear_failed_requests(self):
        th = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=5555,
            tp_size=2,
            pd_head_ratio=1,
            local_engine_id="engineA",
            metadata=self.meta,
            ready_event=self.ready_event,
        )

        with th.lock:
            th.failed_requests.update({"r1", "r2"})
        got = th.get_and_clear_failed_requests()
        self.assertEqual(got, {"r1", "r2"})

        got2 = th.get_and_clear_failed_requests()
        self.assertEqual(got2, set())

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
            (DONE_SENDING_MSG, "reqA", 1, "path1"),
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
            th.task_tracker["reqA"] = set()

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

        finished = th.get_and_clear_done_requests()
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
            (DONE_SENDING_MSG, "reqB", 2, "path1"),
            (DONE_SENDING_MSG, "reqB", 2, "path2"),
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
            th.task_tracker["reqB"] = set()
        with self.assertRaises(SystemExit):
            th.run()
        finished = th.get_and_clear_done_requests()
        self.assertIn("reqB", finished)


class MockVllmConfig:
    def __init__(self):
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
        request = Request(
            request_id="req1",
            prompt_token_ids=list(range(4)),
            sampling_params=SamplingParams(max_tokens=8),
            pooling_params=None,
        )
        request.kv_transfer_params = {"do_remote_decode": True}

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
        request = Request(
            request_id="prefill",
            prompt_token_ids=list(range(33)),
            sampling_params=SamplingParams(max_tokens=8),
            pooling_params=None,
        )
        request.kv_transfer_params = {"do_remote_decode": True}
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
def handoff_scheduler():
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


def _mock_metaserver(scheduler, handler):
    asyncio.run_coroutine_threadsafe(scheduler.metaserver_client.aclose(), scheduler._metaserver_loop).result(timeout=2)
    scheduler.metaserver_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(("hybrid", "pcp_size"), [(False, 1), (True, 1), (False, 2)])
def test_remote_write_skips_decode_prefix_hit(handoff_scheduler, hybrid, pcp_size):
    scheduler = handoff_scheduler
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
    worker, metadata = _make_worker_for_cache_write_event_test()
    worker.tp_size = worker.dcp_size = 1
    worker.tp_rank = worker.dcp_rank = 0
    worker.pcp_size = pcp_size
    worker.pcp_rank = pcp_size - 1
    worker.total_num_kv_heads = 8
    worker.use_mla = False
    worker.num_kv_cache_groups = 1
    worker.block_size = [16]
    worker.kernel_block_size_scale = [1]
    worker.attn_resharding_group_idx = set()
    metadata.add_new_req(
        "req",
        [[11, 12]] if pcp_size == 1 else [[12]],
        params,
        prompt_len=32,
        chunk_finish=True,
        remote_cache_tokens=params["remote_cached_tokens"],
        local_computed_tokens=32,
    )
    worker.prepare_layerwise_step(metadata)
    assert metadata.requests["req"].local_block_ids == [[12]]
    assert metadata.requests["req"].remote_block_ids == [[21]]
    # With two P ranks, rank 0 owns only the cache hit and sends no signal.
    assert metadata.requests["req"].trans_count == [1]


def test_hybrid_handoff_keeps_mamba_state_and_speculative_pages(handoff_scheduler):
    scheduler = handoff_scheduler
    scheduler.need_truncate = True
    scheduler.block_size.append(16)
    scheduler.kv_cache_config.kv_cache_groups.append(SimpleNamespace(kv_cache_spec=MagicMock(spec=MambaSpec)))
    assert scheduler._trim_hybrid_remote_block_ids(([4, 5], [6, 7]), 17) == ([4], [6, 7])


@pytest.mark.parametrize("prompt_scoring", [False, True])
def test_zero_external_tokens_skip_callback_and_receive(handoff_scheduler, receiving_worker, prompt_scoring):
    scheduler = handoff_scheduler
    scheduler.need_truncate = not prompt_scoring
    request = Request(
        request_id="local-12345678",
        prompt_token_ids=list(range(17)),
        sampling_params=SamplingParams(max_tokens=8, prompt_logprobs=1 if prompt_scoring else None),
        pooling_params=None,
    )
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
    receiving_worker.start_load_kv(metadata)
    assert not receiving_worker.request_map
    assert not receiving_worker._recving_metadata
    assert not receiving_worker._recv_started_at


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


@pytest.mark.parametrize("status", [400, 502, 504])
def test_metaserver_http_failure_stops_scheduler_without_replay(handoff_scheduler, status):
    scheduler = handoff_scheduler
    handler = MagicMock(return_value=httpx.Response(status))
    _mock_metaserver(scheduler, handler)
    callback_done = threading.Event()
    record_result = scheduler._record_metaserver_result

    def record(req_id, future):
        record_result(req_id, future)
        callback_done.set()

    scheduler._record_metaserver_result = record
    request = MockRequest("req-12345678", kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://meta"})
    scheduler.update_state_after_alloc(request, _MockBlocks([], ([1],)), num_external_tokens=4)
    assert callback_done.wait(2), "the HTTP callback did not finish"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="stopping the decode engine") as failed:
            scheduler.build_connector_meta(MagicMock())
        assert isinstance(failed.value.__cause__, httpx.HTTPStatusError)
    assert handler.call_count == 1
    assert "req-12345678" in scheduler._reqs_need_recv, "failed handoff must not release receive metadata"


@pytest.mark.parametrize("connect_error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_metaserver_retries_only_connection_failures(handoff_scheduler, connect_error):
    scheduler = handoff_scheduler
    handler = MagicMock(side_effect=[connect_error("not connected"), httpx.Response(200)])
    _mock_metaserver(scheduler, handler)
    scheduler._submit_metaserver("http://meta", {}).result(timeout=2)
    assert handler.call_count == 2


def test_metaserver_gives_up_after_three_connection_attempts(handoff_scheduler):
    handler = MagicMock(side_effect=httpx.ConnectError("not connected"))
    _mock_metaserver(handoff_scheduler, handler)
    with pytest.raises(httpx.ConnectError):
        handoff_scheduler._submit_metaserver("http://meta", {}).result(timeout=2)
    assert handler.call_count == 3


@pytest.mark.parametrize("transport_error", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError])
def test_metaserver_ambiguous_transport_failure_is_not_replayed(handoff_scheduler, transport_error):
    scheduler = handoff_scheduler
    handler = MagicMock(side_effect=transport_error("request may have been accepted"))
    _mock_metaserver(scheduler, handler)
    future = scheduler._submit_metaserver("http://meta", {})
    with pytest.raises(transport_error):
        future.result(timeout=2)
    scheduler._pending_remote_recvs.add("req")
    scheduler._record_metaserver_result("req", future)
    with pytest.raises(RuntimeError, match="handoff failed"):
        scheduler.build_connector_meta(MagicMock())
    assert handler.call_count == 1


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("late_error", ["http_500", "read_timeout"])
def test_late_callback_failure_requires_confirmed_receive_completion(handoff_scheduler, completed, late_error):
    scheduler = handoff_scheduler
    request = MockRequest("req-12345678", kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://meta"})
    callback = Future()
    with patch.object(scheduler, "_submit_metaserver", return_value=callback):
        scheduler.update_state_after_alloc(request, _MockBlocks([], ([1],)), num_external_tokens=4)
    scheduler.build_connector_meta(MagicMock())
    if completed:
        connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
        connector.connector_scheduler = scheduler
        connector.update_connector_output(KVConnectorOutput(finished_recving={request.request_id}))
    else:
        # Client cancellation calls these hooks without proving RDMA stopped.
        scheduler.request_finished(request, [1])
        scheduler.request_finished_all_groups(request, ([1],))
        assert scheduler._pending_remote_recvs == {request.request_id}
    error = httpx.ReadTimeout("late reply")
    if late_error == "http_500":
        response = httpx.Response(500, request=httpx.Request("POST", "http://meta"))
        error = httpx.HTTPStatusError("late reply", request=response.request, response=response)
    callback.set_exception(error)
    if completed:
        assert scheduler.build_connector_meta(MagicMock()).requests == {}
        assert scheduler._pending_remote_recvs == set()
    else:
        with pytest.raises(RuntimeError, match="handoff failed"):
            scheduler.build_connector_meta(MagicMock())


def test_connector_shutdown_closes_scheduler_client_and_cancels_pending_work(handoff_scheduler):
    scheduler = handoff_scheduler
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
            request = MockRequest("req-12345678", kv_transfer_params={"do_remote_prefill": True, "metaserver": url})
            scheduler.update_state_after_alloc(request, _MockBlocks([], ([1],)), num_external_tokens=4)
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
    assert scheduler._pending_remote_recvs == {request.request_id}
    assert scheduler._metaserver_errors.empty()
    with pytest.raises(RuntimeError, match="shutting down"):
        scheduler._submit_metaserver(url, {})


def test_metaserver_shutdown_reports_stalled_loop_and_can_retry(handoff_scheduler):
    entered = threading.Event()
    release = threading.Event()

    def stall():
        entered.set()
        release.wait(5)

    scheduler = handoff_scheduler
    handler = MagicMock(return_value=httpx.Response(200))
    _mock_metaserver(scheduler, handler)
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
def receiving_worker():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=True))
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
        metadata=MooncakeAgentMetadata(te_rpc_port=1, layer_metadata={}),
        ready_event=threading.Event(),
    )
    return worker


@pytest.mark.parametrize(
    ("rank", "block_sizes", "local_completion"),
    [(0, [16], False), (1, [16], True), (1, [16, 8], False), (1, [8, 16], False)],
)
def test_dcp_prefix_hit_skips_only_ranks_with_no_pending_group(
    handoff_scheduler, receiving_worker, rank, block_sizes, local_completion
):
    scheduler = handoff_scheduler
    scheduler.vllm_config.parallel_config.decode_context_parallel_size = 2
    scheduler.block_size = block_sizes
    request = MockRequest(
        "dcp-12345678",
        prompt_token_ids=list(range(48)),
        kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://meta"},
    )
    # Rank 1 has no uncached 16-token block, but owns an 8-token block
    # whenever a second cache group is present.
    blocks = tuple([1, 2] if size == 16 else [3, 4, 5] for size in block_sizes)
    with patch.object(scheduler, "_submit_metaserver"):
        scheduler.update_state_after_alloc(request, _MockBlocks([], blocks), num_external_tokens=16)
    worker = receiving_worker
    worker.dcp_size = 2
    worker.dcp_rank = rank
    worker.kv_cache_specs = [SimpleNamespace(block_size=size) for size in block_sizes]
    worker.start_load_kv(scheduler.build_connector_meta(MagicMock()))
    if local_completion:
        assert not worker._recv_started_at
    else:
        assert worker.get_finished() == (set(), set())
        assert request.request_id in worker._recv_started_at
        worker.kv_recv_layer_thread.update_done_task("dcp", 1, "P-rank0")
    assert worker.get_finished() == (set(), {request.request_id})
    assert worker.get_finished() == (set(), set())


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_empty_table_is_not_a_local_dcp_completion(receiving_worker, dcp_size):
    receiving_worker.dcp_size = dcp_size
    receiving_worker.dcp_rank = dcp_size - 1
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req("empty-12345678", [[]], {}, prompt_len=48, remote_cache_tokens=32)
    receiving_worker.start_load_kv(metadata)
    assert receiving_worker.get_finished() == (set(), set())


def test_receive_thread_shutdown_closes_its_control_socket(receiving_worker):
    thread = receiving_worker.kv_recv_layer_thread
    context = MagicMock()
    socket = context.__enter__.return_value
    socket.poll.side_effect = lambda *_: thread._stop_requested.wait(0.01) and 0
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.zmq_ctx", return_value=context):
        thread.start_and_wait()
        thread.shutdown(timeout=2)
    assert not thread.is_alive()
    context.__exit__.assert_called_once()


def test_receiver_startup_propagates_bind_failure(receiving_worker):
    thread = receiving_worker.kv_recv_layer_thread
    error = zmq.ZMQError(zmq.EADDRINUSE)
    context = MagicMock()
    context.__enter__.side_effect = error
    with (
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.zmq_ctx", return_value=context),
        pytest.raises(RuntimeError, match="Failed to start Mooncake KVCacheRecvingLayerThread") as failed,
    ):
        thread.start_and_wait()
    thread.shutdown(timeout=2)
    assert failed.value.__cause__ is error
    assert not thread.is_alive()


def test_receiver_startup_timeout_requests_stop(receiving_worker):
    thread = receiving_worker.kv_recv_layer_thread
    with (
        patch.object(thread, "_run", side_effect=lambda: thread._stop_requested.wait(2)),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.LAYERWISE_THREAD_STARTUP_TIMEOUT_SECONDS",
            0.01,
        ),
        pytest.raises(RuntimeError, match="Timed out starting Mooncake"),
    ):
        thread.start_and_wait()
    assert thread._stop_requested.is_set()
    thread.shutdown(timeout=2)
    assert not thread.is_alive()


@pytest.mark.parametrize("producer", [False, True])
def test_worker_shutdown_defers_unregistration_until_shared_users_stop(producer):
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.kv_transfer_timeout_seconds = 1
    worker._shutdown_complete = False
    worker._main_buffers_registered = True
    worker._registered_staging_ptrs = {0x2000, 0x3000} if producer else set()
    worker.kv_send_layer_thread = MagicMock() if producer else None
    worker.kv_recv_layer_thread = None if producer else MagicMock()
    worker.engine = MagicMock()
    worker.engine.unregister_memory.return_value = 0
    worker.k_buffer = worker.v_buffer = object()
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.global_te.release_buffers"
    ) as unregister:
        with pytest.raises(RuntimeError, match="threads must stop"):
            worker.release_registered_buffers()
        worker.shutdown()
        unregister.assert_not_called()
        worker.engine.unregister_memory.assert_not_called()
        worker.release_registered_buffers()
        worker.release_registered_buffers()
        worker.shutdown()
        unregister.assert_called_once_with()
        assert worker.engine.unregister_memory.call_count == (2 if producer else 0)
        assert worker._registered_staging_ptrs == set()
        assert worker.k_buffer is worker.v_buffer is None


def test_worker_shutdown_keeps_registration_if_sender_cannot_stop():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker._shutdown_complete = False
    worker.kv_transfer_timeout_seconds = 0.1
    worker.kv_send_layer_thread = MagicMock()
    worker.kv_send_layer_thread.shutdown.side_effect = RuntimeError("sender is still active")
    worker.kv_recv_layer_thread = None
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.global_te.release_buffers"
        ) as unregister,
        pytest.raises(RuntimeError, match="sender is still active"),
    ):
        worker.shutdown()
    assert not worker._shutdown_complete
    unregister.assert_not_called()


@pytest.mark.parametrize("partial_completion", [False, True])
def test_receive_deadline_stops_engine_without_recycling_blocks(receiving_worker, partial_completion):
    worker = receiving_worker
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.requests["req-12345678"] = SimpleNamespace(do_virtual=False, local_block_ids=[[11, 12]])
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=100
    ):
        worker.start_load_kv(metadata)
    if partial_completion:
        worker.kv_recv_layer_thread.update_done_task("req", 2, "P-rank0")
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=109
    ):
        worker.start_load_kv(metadata)
        assert worker.get_finished() == (set(), set())
    assert worker._recv_started_at == {"req-12345678": 100}, "repeated metadata must not extend the deadline"
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=110
        ),
        pytest.raises(RuntimeError, match="without recycling their KV blocks"),
    ):
        worker.get_finished()
    assert worker._invalid_block_ids == set()
    assert worker.request_map == {"req": "req-12345678"}
    assert worker._recving_metadata["req-12345678"] is metadata.requests["req-12345678"]
    assert worker._recv_started_at == {"req-12345678": 100}


@pytest.mark.parametrize("partial_completion", [False, True])
def test_failed_sending_stops_engine_without_recycling_blocks(receiving_worker, partial_completion):
    worker = receiving_worker
    metadata = MooncakeLayerwiseConnectorMetadata()
    request_id = "req-12345678"
    metadata.requests[request_id] = SimpleNamespace(do_virtual=False, local_block_ids=[[11, 12]])
    worker.start_load_kv(metadata)
    started = worker._recv_started_at[request_id]
    if partial_completion:
        worker.kv_recv_layer_thread.update_done_task("req", 2, "P-rank0")
    worker.kv_recv_layer_thread.update_failed_task("req")

    with pytest.raises(RuntimeError, match="KV transfer failed.*without recycling their KV blocks"):
        worker.get_finished()

    assert worker._invalid_block_ids == set(), "failed remote writes must not trigger local block recompute"
    assert worker.request_map == {"req": request_id}
    assert worker._recving_metadata[request_id] is metadata.requests[request_id]
    assert worker._recv_started_at == {request_id: started}


def test_receive_completion_clears_deadline(receiving_worker):
    worker = receiving_worker
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.requests["req-12345678"] = SimpleNamespace(do_virtual=False, local_block_ids=[[11]])
    metadata.requests["virtual-12345678"] = SimpleNamespace(do_virtual=True, local_block_ids=[])
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=100
    ):
        worker.start_load_kv(metadata)
    worker.kv_recv_layer_thread.update_done_task("req", 1, "P-rank0")
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=109
    ):
        assert worker.get_finished() == (set(), {"req-12345678", "virtual-12345678"})
    assert worker._recv_started_at == {}
    assert worker.request_map == {}
    assert worker._recving_metadata == {}
    assert worker._invalid_block_ids == set()
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.time.monotonic", return_value=1000
    ):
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
        self.scheduled_cached_reqs = SimpleNamespace(
            req_ids=cached_req_ids or [],
            new_block_ids=cached_new_block_ids or [],
            num_computed_tokens=cached_num_computed or [],
        )
        self.scheduled_spec_decode_tokens = scheduled_spec_decode_tokens or {}
        self.scheduled_new_reqs = new_reqs or []
        self.num_scheduled_tokens = num_sched or {}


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
            kv_transfer_params={"do_remote_decode": True, "remote_block_ids": [], "remote_cached_tokens": 0},
        )
        blocks = _MockBlocks(unhashed=[], block_ids_tuple=([[7, 8, 9]],))
        self.scheduler.update_state_after_alloc(req, blocks, num_external_tokens=0)
        self.assertIn("req_u2", self.scheduler._reqs_need_send_layerwise)
        info = self.scheduler._reqs_need_send_layerwise["req_u2"]
        self.assertEqual(info.local_block_ids, [[[7, 8, 9]]])
        self.assertIs(info.request, req)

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
        req_meta = MagicMock(spec=SendReqInfo)
        req_meta.local_block_ids = [[1, 2, 3]]
        req_meta.local_transferred_tokens = 50
        req_meta.local_computed_tokens = 75
        req_meta.request = MagicMock()
        req_meta.extend_local_block_ids = MagicMock()
        req_meta.update_computed_tokens = MagicMock()
        req_meta.update_transferred_tokens = MagicMock()
        req_meta.unpack = MagicMock(
            return_value=(
                req_meta.local_block_ids,
                req_meta.local_transferred_tokens,
                req_meta.local_computed_tokens,
                req_meta.request,
            )
        )

        self.scheduler._reqs_need_send_layerwise["req_b2"] = req_meta

        out = _MockSchedulerOutput(
            cached_req_ids=["req_b2"],
            cached_new_block_ids=[([[3, 4]],)],
            cached_num_computed=[4],
            new_reqs=[],
            num_sched={},
        )
        meta = self.scheduler.build_connector_meta(out)
        self.assertEqual(len(meta.requests), 0)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.group_concurrent_contiguous")
    def test_build_connector_meta_emits_when_tokens_reach_total(self, mock_group_concurrent_contiguous):
        send_req_info = MagicMock(spec=SendReqInfo)
        send_req_info.local_block_ids = [[1, 2, 3]]
        send_req_info.local_transferred_tokens = 50
        send_req_info.local_computed_tokens = 75
        send_req_info.request = MagicMock()
        send_req_info.request.kv_transfer_params = {
            "remote_block_ids": [[4, 5]],
            "remote_block_size": [[16]],
            "remote_cached_tokens": 100,
        }
        send_req_info.request.all_token_ids = list(range(80))
        send_req_info.extend_local_block_ids = MagicMock()
        send_req_info.update_computed_tokens = MagicMock()
        send_req_info.update_transferred_tokens = MagicMock()
        send_req_info.unpack = MagicMock(
            return_value=(
                send_req_info.local_block_ids,
                send_req_info.local_transferred_tokens,
                send_req_info.local_computed_tokens,
                send_req_info.request,
            )
        )

        self.scheduler._reqs_need_send_layerwise["req_b3"] = send_req_info
        out = _MockSchedulerOutput(
            cached_req_ids=["req_b3"],
            cached_new_block_ids=[([[50]],)],
            cached_num_computed=[8],
            new_reqs=[MagicMock(req_id="other", num_computed_tokens=0)],
            num_sched={"req_b3": 4},
        )
        meta = self.scheduler.build_connector_meta(out)
        send_req_info.extend_local_block_ids.assert_called_once_with(([[50]],))
        self.assertIn("req_b3", meta.requests)

    def test_request_finished_returns_false_none(self):
        ok, params = self.scheduler.request_finished(MockRequest("req_fin"), [1, 2])
        self.assertFalse(ok)
        self.assertIsNone(params)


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
        with zmq_ctx(zmq.REQ, "tcp://localhost:1234") as s:  # type: ignore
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
        mock_socket.send.side_effect = zmq.ZMQError(  # type: ignore
            "send failed"
        )
        with self.assertRaises(RuntimeError):
            ensure_zmq_send(mock_socket, b"hello", path, max_retries=2)
        self.assertEqual(mock_socket.send.call_count, 2)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.logger")
    def test_ensure_zmq_recv_success(self, _):
        mock_socket = MagicMock()
        mock_socket.recv.return_value = b"response"
        mock_socket.poll.return_value = zmq.POLLIN
        data = ensure_zmq_recv(mock_socket, "127.0.0.1:12345")
        self.assertEqual(data, b"response")
        mock_socket.poll.assert_called_once_with(1000, zmq.POLLIN)
        mock_socket.recv.assert_called_once_with(flags=zmq.DONTWAIT)

    def test_ensure_zmq_recv_timeout_and_fail(self):
        sock = MagicMock()
        sock.poll.return_value = 0
        with self.assertRaises(RuntimeError):
            ensure_zmq_recv(sock, "unresponsive", timeout=0.01, max_retries=2)
        sock.recv.assert_not_called()
        self.assertEqual(sock.poll.call_count, 2)

    def test_metadata_timeout_releases_request_socket(self):
        worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
        worker.remote_layer_metadata = {}
        worker.encoder = MagicMock()
        worker.timeout = 0.01
        req = MagicMock(remote_host="127.0.0.1", remote_port=12345)
        ctx = MagicMock()
        sock = ctx.__enter__.return_value
        sock.poll.return_value = 0
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.zmq_ctx", return_value=ctx),
            self.assertRaisesRegex(RuntimeError, "Failed to receive"),
        ):
            worker.update_decoder_info("req", req)
        ctx.__exit__.assert_called_once()
        sock.recv.assert_not_called()


class TestMooncakeLayerwiseConnectorForScheduler(unittest.TestCase):
    def _make_config(self):
        config = MockVllmConfig()
        kv_cache_config = MockKVCacheConfig()
        return config, kv_cache_config

    def test_scheduler_role(self):
        config, kv_cache_config = self._make_config()
        connector = MooncakeLayerwiseConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        self.assertIsNotNone(connector.connector_scheduler)
        self.assertIsNone(connector.connector_worker)

    @patch.object(MooncakeLayerwiseConnectorScheduler, "get_num_new_matched_tokens")
    def test_scheduler_methods(self, mock_method):
        config, kv_cache_config = self._make_config()
        connector = MooncakeLayerwiseConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        request = MockRequest("req1")
        connector.get_num_new_matched_tokens(request, 0)
        mock_method.assert_called_once_with(request, 0)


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

    def test_scheduler_initialization(self):
        connector = MooncakeLayerwiseConnector(self.config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        self.assertIsNotNone(connector.connector_scheduler)
        self.assertIsNone(connector.connector_worker)

    @patch.object(MooncakeLayerwiseConnectorScheduler, "get_num_new_matched_tokens")
    def test_get_num_new_matched_tokens(self, mock_method):
        connector = MooncakeLayerwiseConnector(self.config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        request = MockRequest("req1")
        connector.get_num_new_matched_tokens(request, 0)
        mock_method.assert_called_once_with(request, 0)

    @patch.object(MooncakeLayerwiseConnectorScheduler, "update_state_after_alloc")
    def test_update_state_after_alloc(self, mock_method):
        connector = MooncakeLayerwiseConnector(self.config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        request = MockRequest("req1")
        blocks = MockKVCacheBlocks()
        connector.update_state_after_alloc(request, blocks, 3)
        mock_method.assert_called_once_with(request, blocks, 3)

    @patch.object(MooncakeLayerwiseConnectorScheduler, "build_connector_meta")
    def test_build_connector_meta(self, mock_method):
        connector = MooncakeLayerwiseConnector(self.config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        scheduler_output = MockSchedulerOutput()
        connector.build_connector_meta(scheduler_output)
        mock_method.assert_called_once_with(scheduler_output)

    @patch.object(MooncakeLayerwiseConnectorScheduler, "request_finished")
    def test_request_finished(self, mock_method):
        connector = MooncakeLayerwiseConnector(self.config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        request = MockRequest("req1")
        connector.request_finished(request, [1, 2, 3])
        mock_method.assert_called_once_with(request, [1, 2, 3])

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
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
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
            runner = ActiveKVConnector(self.worker.vllm_config, {})
            for step in range(2):
                metadata = MooncakeLayerwiseConnectorMetadata()
                metadata.requests["req"] = SimpleNamespace(local_block_ids=[[3]], remote_block_ids=[[5]])
                scheduler_output = SimpleNamespace(
                    kv_connector_metadata=metadata,
                    has_sync_kv_loads=has_sync_kv_loads,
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
    def test_deferred_load_prepares_first_forward_and_preserves_mtp_across_steps(self):
        self._run_producer_steps(has_sync_kv_loads=False)

    @unittest.skipUnless(
        DEFERS_FINALIZE,
        "the connector API has no deferred finalize hook on this vLLM version",
    )
    def test_pre_forward_load_does_not_prepare_twice(self):
        self._run_producer_steps(has_sync_kv_loads=True)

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
        self.worker.request_map = {}
        self.worker._recving_metadata = {}
        self.worker._recv_started_at = {}
        self.worker.virtual_request = set()
        self.worker.kv_recv_layer_thread = MagicMock()
        metadata = MooncakeLayerwiseConnectorMetadata()
        metadata.requests = {
            "req": SimpleNamespace(do_virtual=False, local_block_ids=[[1]]),
            "virtual": SimpleNamespace(do_virtual=True),
        }
        self.connector.bind_connector_metadata(metadata)
        self.assertEqual(self.worker.request_map, {})
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_external_request_id",
            return_value="external",
        ):
            self.connector.start_load_kv(None)
        self.assertEqual(self.worker.request_map, {"external": "req"})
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
                return_value=SimpleNamespace(
                    pd_tp_ratio=1, num_head_replica=1, pd_head_ratio=1, kv_transfer_timeout_seconds=360.0
                ),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_pcp_group",
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector.get_decode_context_model_parallel_rank",
                return_value=0,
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
