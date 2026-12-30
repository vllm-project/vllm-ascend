# SPDX-License-Identifier: Apache-2.0
"""CPU-only execution of transfer control flow with tensor/engine mocks.

Extract actual source definitions to avoid importing the NPU plugin on developer
machines without torch/vLLM. These tests exercise routing, addresses, failures
and synchronization ordering, not numerical correctness of conversion kernels.
Can also run directly with Python's standard-library unittest runner.
"""

from __future__ import annotations

import ast
import math
import queue
import struct
import threading
import time
import unittest
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, Protocol
from unittest.mock import MagicMock, patch

import msgspec
import regex as re

ROOT = Path(__file__).resolve().parents[5]
KV_TRANSFER = ROOT / "vllm_ascend/distributed/kv_transfer"
KV_P2P = KV_TRANSFER / "kv_p2p"
PD_HETEROGENEOUS = KV_TRANSFER / "pd_heterogeneous"
CONVERTER = PD_HETEROGENEOUS / "strategies" / "deepseek_v4_executor.py"


class HandshakeMetadata(msgspec.Struct):
    layout_kind: str
    heterogeneous_enabled: bool
    metadata_version: int
    engine_id: str


def staging_buffer(name: str | None = None) -> MagicMock:
    """A staging buffer mock that satisfies the constructor capacity check."""
    buffer = MagicMock(name=name) if name else MagicMock()
    buffer.numel.return_value = 1 << 22
    return buffer


def load_transfer_definitions():
    namespace = {
        "__name__": __name__,
        "dataclass": dataclass,
        "Iterator": Iterator,
        "MappingProxyType": MappingProxyType,
        "Any": Any,
        "math": math,
        "queue": queue,
        "threading": threading,
        "time": time,
        "OrderedDict": OrderedDict,
        "defaultdict": defaultdict,
        "nullcontext": nullcontext,
        "logger": MagicMock(),
        "torch": MagicMock(),
        "MambaSpec": type("MambaSpec", (), {}),
        "get_ip": lambda: "127.0.0.1",
        "group_concurrent_contiguous": MagicMock(),
        "KVCacheTensorLayout": SimpleNamespace,
        "MooncakeAgentMetadata": Any,
        "Counter": __import__("collections").Counter,
        "Literal": Literal,
        "Protocol": Protocol,
        "re": re,
        "msgspec": msgspec,
        "GET_META_MSG": b"get_meta_msg",
        "GET_META_REPLY_MSG": b"get_meta_reply",
        "DONE_RECVING_MSG": b"done_recving_msg",
    }
    layout_path = PD_HETEROGENEOUS / "layout_compatibility.py"
    layout_source = layout_path.read_text(encoding="utf-8")
    layout_tree = ast.parse(layout_source)
    layout_tree.body = [
        node
        for node in layout_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign, ast.AnnAssign))
    ]
    exec(compile(layout_tree, str(layout_path), "exec"), namespace)
    namespace.update(
        DEEPSEEK_V4_FLASH_INT8_BF16="deepseek_v4_flash.dsa.int8_bf16.v1",
        DEEPSEEK_V4_FLASH_FP8_PACKED="deepseek_v4_flash.dsa.fp8_packed.v1",
        DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8="deepseek_v4_flash.dsa.int8_bf16-to-fp8_packed.v1",
        LEGACY_DSA_INT8_BF16="DSA_INT8_BF16",
    )
    registry = namespace["CacheLayoutRegistry"]()
    registry.register_converter_route(
        namespace["DEEPSEEK_V4_FLASH_INT8_BF16"],
        namespace["DEEPSEEK_V4_FLASH_FP8_PACKED"],
        namespace["DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8"],
    )
    registry.register_legacy_layout_alias(
        namespace["LEGACY_DSA_INT8_BF16"],
        target_prefix="deepseek_v4_flash.dsa",
        physical_encoding="int8_bf16",
    )
    namespace["BUILTIN_CACHE_LAYOUT_REGISTRY"] = registry.freeze()
    # The staging defaults live in a standard-library-only module, so the real
    # source is executed instead of duplicating the constants here.
    staging_path = PD_HETEROGENEOUS / "staging_config.py"
    exec(compile(staging_path.read_text(encoding="utf-8"), str(staging_path), "exec"), namespace)
    tree = ast.parse(CONVERTER.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign))]
    exec(compile(tree, str(CONVERTER), "exec"), namespace)

    layout_contract = (PD_HETEROGENEOUS / "transfer_contract.py").read_text(encoding="utf-8")
    contract_tree = ast.parse(layout_contract)
    storage_size_helper = next(
        node
        for node in contract_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_get_group_storage_block_size"
    )
    exec(compile(ast.Module(body=[storage_size_helper], type_ignores=[]), "transfer_contract.py", "exec"), namespace)
    return namespace


class TestHeterogeneousTransfer(unittest.TestCase):
    def setUp(self):
        self.ns = load_transfer_definitions()
        self.torch = self.ns["torch"]
        self.torch.bfloat16.itemsize = 2
        self.torch.float16.itemsize = 2
        self.engine = MagicMock()
        self.engine.batch_transfer_sync_read.return_value = 0
        self.staging = staging_buffer()
        self.staging.__getitem__.side_effect = lambda span: MagicMock(
            **{"data_ptr.return_value": 1000 + (span.start or 0)}
        )
        self.cache = MagicMock(shape=(100, 16, 1, 608), dtype="torch.float8_e4m3fn")
        # A single buffer keeps the serial one-block-per-batch behaviour that
        # these control-flow tests were written against.
        self.converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], self.staging, batch_blocks=1
        )
        self.peer = self.ns["DeepSeekV4PeerPayload"](
            base_addrs=[100000],
            block_strides=[131072],
            tensor_layouts=[
                SimpleNamespace(
                    name="layer.k_cache",
                    region_index=0,
                    group_ids=[0],
                    dtype="torch.bfloat16",
                    offset=64,
                    shape=[100, 128, 512],
                )
            ],
            group_block_sizes=[32],
            transfer_port=6001,
        )
        self.req = {
            "remote_request_id": "request-1",
            "remote_engine_id": "remote",
            "remote_host": "host",
            "remote_handshake_port": 6000,
            "remote_block_ids": [[71]],
            "local_block_ids": [[7, 8]],
        }

    def test_group_storage_block_size_uses_num_states_and_uniform_components(self):
        get_size = self.ns["_get_group_storage_block_size"]
        group = SimpleNamespace(
            kv_cache_specs={
                "attention": SimpleNamespace(num_states=32, block_size=128),
                "indexer": SimpleNamespace(num_states=32, block_size=128),
            }
        )
        self.assertEqual(get_size(group), 32)
        self.assertEqual(get_size(SimpleNamespace(block_size=16)), 16)
        group.kv_cache_specs["indexer"] = SimpleNamespace(num_states=16, block_size=128)
        with self.assertRaisesRegex(ValueError, "same storage block size"):
            get_size(group)

    def test_mapping_is_head_aligned_and_keeps_physical_ids(self):
        spans = self.ns["iter_block_token_spans"]
        self.assertEqual(list(spans([71], [7, 8], 32, 16)), [(71, 0, 7, 0, 16), (71, 16, 8, 0, 16)])
        self.assertEqual(list(spans([70, 71], [7], 32, 16)), [(70, 0, 7, 0, 16)])
        self.assertEqual(list(spans([], [7], 32, 16)), [])
        with self.assertRaises(ValueError):
            list(spans([71], [7], 0, 16))

    def test_span_batches_keep_contiguous_slots_together(self):
        spans = [
            (71, 0, 7, 0, 8),
            (72, 0, 7, 8, 8),
            (73, 0, 8, 0, 8),
        ]
        batches = list(self.converter._span_batches(spans, 16))
        self.assertEqual(batches, [spans[:2], spans[2:]])

    def test_span_batches_allow_noncontiguous_slots(self):
        spans = [
            (71, 0, 7, 0, 8),
            (72, 0, 11, 0, 8),
        ]
        self.assertEqual(list(self.converter._span_batches(spans, 16)), [spans])

    def test_staging_pool_skips_busy_head_for_ready_buffer(self):
        class Event:
            def __init__(self, ready):
                self.ready = ready
                self.synchronize_calls = 0

            def query(self):
                return self.ready

            def synchronize(self):
                self.synchronize_calls += 1

        ready_buffer = staging_buffer()
        busy_buffer = staging_buffer()
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [busy_buffer, ready_buffer]
        )
        busy_event = Event(False)
        busy_state, ready_state = converter._staging_free
        busy_state.ready_event = busy_event

        acquired = converter._acquire_staging_buffer()

        self.assertIs(acquired, ready_state)
        self.assertIs(acquired.storage, ready_buffer)
        self.assertEqual(busy_event.synchronize_calls, 0)
        self.assertEqual(converter._staging_free, [busy_state])

    def test_multi_buffer_pool_owns_independent_npu_streams(self):
        streams = [MagicMock(name="stream-0"), MagicMock(name="stream-1")]
        self.torch.npu.Stream.side_effect = streams
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )

        first = converter._staging_free.pop(0)
        second = converter._staging_free.pop(0)

        self.assertIs(first.stream, streams[0])
        self.assertIs(second.stream, streams[1])
        self.assertEqual(converter._batch_blocks, self.ns["DEFAULT_STAGING_BATCH_BLOCKS"])

        converter._release_staging_buffer(first, writeback_submitted=True)
        self.torch.npu.Event.return_value.record.assert_called_once_with(streams[0])
        self.assertEqual(converter._staging_free, [first])

    def test_multi_buffer_writeback_streams_wait_for_shared_slots(self):
        streams = [MagicMock(name="stream-0"), MagicMock(name="stream-1")]
        self.torch.npu.Stream.side_effect = streams
        second_cache = MagicMock(shape=(100, 16, 1, 608), dtype="torch.float8_e4m3fn")
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine,
            {"layer.k_cache": self.cache, "layer2.k_cache": second_cache},
            [16],
            [staging_buffer(), staging_buffer()],
        )
        peer = self.ns["DeepSeekV4PeerPayload"](
            base_addrs=[100000, 300000],
            block_strides=[131072, 131072],
            tensor_layouts=[
                SimpleNamespace(
                    name=name,
                    region_index=region,
                    group_ids=[0],
                    dtype="torch.bfloat16",
                    offset=64,
                    shape=[100, 128, 512],
                )
                for region, name in enumerate(("layer.k_cache", "layer2.k_cache"))
            ],
            group_block_sizes=[32],
            transfer_port=6001,
        )

        converter._transfer_deepseek_v4_groups_locked(self.req, peer, batch_blocks=1)

        self.assertEqual(self.torch.ops.cann_ops_transformer.kv_compress_epilog.call_count, 4)
        self.assertEqual(streams[1].wait_event.call_count, 2)
        self.assertEqual(self.torch.arange.return_value.record_stream.call_count, 2)

    def test_staging_pool_waits_once_when_all_buffers_are_busy(self):
        class Event:
            def __init__(self):
                self.synchronize_calls = 0

            def query(self):
                return False

            def synchronize(self):
                self.synchronize_calls += 1

        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )
        first_event = Event()
        second_event = Event()
        first_state, second_state = converter._staging_free
        first_state.ready_event = first_event
        second_state.ready_event = second_event

        acquired = converter._acquire_staging_buffer()

        self.assertIs(acquired, first_state)
        self.assertEqual(first_event.synchronize_calls, 1)
        self.assertEqual(second_event.synchronize_calls, 0)
        # The other busy buffer stays queued instead of being pinned by the
        # thread that waits on its own event.
        self.assertEqual(converter._staging_free, [second_state])

    def test_concurrent_acquire_release_never_pins_or_duplicates_buffers(self):
        buffers = [staging_buffer(f"buffer-{index}") for index in range(8)]
        converter = self.ns["DeepSeekV4CacheMaterializer"](self.engine, {"layer.k_cache": self.cache}, [16], buffers)
        # ``torch.npu.Event()`` is a MagicMock here, so ``query()`` reports a
        # completed writeback and no thread has to wait on a device event.
        in_flight: set[int] = set()
        guard = threading.Lock()
        errors: list[BaseException] = []
        acquired: list[Any] = []
        start = threading.Barrier(12)

        def worker():
            try:
                start.wait()
                state = converter._acquire_staging_buffer()
                with guard:
                    if id(state.storage) in in_flight:
                        errors.append(AssertionError("a staging buffer was handed out twice"))
                    in_flight.add(id(state.storage))
                    acquired.append(state.storage)
                time.sleep(0.001)
                with guard:
                    in_flight.discard(id(state.storage))
                converter._release_staging_buffer(state, writeback_submitted=True)
            except BaseException as exc:  # noqa: BLE001 - reported by the assertions below
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual([thread for thread in threads if thread.is_alive()], [])
        self.assertEqual(len(acquired), 12)
        self.assertEqual(len(converter._staging_free), 8)

    def test_failed_ready_event_synchronizes_the_stream_before_reuse(self):
        streams = [MagicMock(name="stream-0"), MagicMock(name="stream-1")]
        self.torch.npu.Stream.side_effect = streams
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )
        state = converter._staging_free.pop(0)
        converter._staging_free.pop(0)
        self.torch.npu.Event.side_effect = RuntimeError("event unsupported")

        event = converter._release_staging_buffer(state, writeback_submitted=True)

        # Dropping the event alone would hand the buffer out while its
        # writeback kernel may still run, so the stream is drained first.
        self.assertIsNone(event)
        self.assertIsNone(state.ready_event)
        streams[0].synchronize.assert_called_once_with()
        self.assertEqual(self.ns["logger"].warning.call_count, 1)
        self.assertEqual(converter._staging_free, [state])

    def test_failed_ready_event_and_failed_sync_never_returns_the_buffer(self):
        streams = [MagicMock(name="stream-0"), MagicMock(name="stream-1")]
        streams[0].synchronize.side_effect = RuntimeError("sync failed")
        self.torch.npu.Stream.side_effect = streams
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )
        state = converter._staging_free.pop(0)
        remaining = list(converter._staging_free)
        self.torch.npu.Event.side_effect = RuntimeError("event unsupported")

        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            converter._release_staging_buffer(state, writeback_submitted=True)
        self.assertEqual(converter._staging_free, remaining)

    def test_event_query_separates_unsupported_from_pending(self):
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )

        self.assertIs(converter._event_query(SimpleNamespace(query=lambda: True)), True)
        self.assertIs(converter._event_query(SimpleNamespace(query=lambda: False)), False)
        self.assertIs(converter._event_query(SimpleNamespace()), None)
        self.assertIs(converter._event_query(SimpleNamespace(query=lambda: False)), False)
        self.assertIs(converter._event_query(SimpleNamespace(query=MagicMock(side_effect=RuntimeError("boom")))), None)

        # A pending event is normal and stays silent; the capability gap is
        # reported once instead of on every acquire.
        self.assertEqual(self.ns["logger"].warning.call_count, 1)

    def test_unqueryable_event_blocks_acquire_instead_of_reusing_the_buffer(self):
        converter = self.ns["DeepSeekV4CacheMaterializer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [staging_buffer(), staging_buffer()]
        )
        first, second = converter._staging_free
        first_event = SimpleNamespace(synchronize=MagicMock())
        second_event = SimpleNamespace(synchronize=MagicMock())
        first.ready_event = first_event
        second.ready_event = second_event

        acquired = converter._acquire_staging_buffer()

        # An unanswerable query must not be read as "complete": the oldest
        # buffer is waited on, and the other one stays queued for others.
        self.assertIs(acquired, first)
        first_event.synchronize.assert_called_once_with()
        self.assertIsNone(first.ready_event)
        self.assertEqual(converter._staging_free, [second])
        second_event.synchronize.assert_not_called()
        self.assertEqual(self.ns["logger"].warning.call_count, 1)

    def _use_state_cache(self):
        state = MagicMock(shape=(100, 16, 1, 1024), dtype="torch.float32")
        state.data_ptr.return_value = 200000
        # A5 page is padded to 81920 bytes, not 16 * 640 bytes.
        state.stride.return_value = (20480, 1024, 1024, 1)
        self.converter.kv_caches = {"layer.compressor.state_cache": (state,)}
        self.peer.tensor_layouts[:] = [
            SimpleNamespace(
                name="layer.compressor.state_cache",
                region_index=0,
                group_ids=[0],
                dtype="torch.float32",
                offset=0,
                shape=[100, 32, 1, 1024],
                stride=[32768, 1024, 1024, 1],
                tensor_index=0,
            )
        ]
        return state

    def test_fp32_state_is_copied_without_quantization_to_its_padded_page(self):
        self._use_state_cache()
        with patch("os.path.exists", return_value=False):
            self.converter.transfer(self.req, self.peer)
        first, second = self.engine.batch_transfer_sync_read.call_args_list
        self.assertEqual(first.args, ("host:6001", [200000 + 7 * 81920], [100000 + 71 * 131072], [16 * 1024 * 4]))
        self.assertEqual(
            second.args, ("host:6001", [200000 + 8 * 81920], [100000 + 71 * 131072 + 16 * 1024 * 4], [16 * 1024 * 4])
        )
        # Old code scattered FP8 through an attention alias at 7*16*640,
        # not the state page at 7*81920, and overwrote unrelated physical pages.
        self.assertNotEqual(first.args[1][0], 200000 + 7 * 16 * 640)
        self.torch.ops._C_ascend.kv_compress_epilog.assert_not_called()
        self.torch.ops._C_ascend.indexer_compress_epilog_v2.assert_not_called()

    def test_state_shape_mismatch_fails_before_dma(self):
        state = self._use_state_cache()
        state.shape = (100, 16, 1, 512)
        with patch("os.path.exists", return_value=False), self.assertRaisesRegex(RuntimeError, "state shape"):
            self.converter.transfer(self.req, self.peer)
        self.engine.batch_transfer_sync_read.assert_not_called()

    def test_state_dma_preserves_bytes_and_does_not_touch_neighbor_pages(self):
        self._use_state_cache()
        self.req["remote_block_ids"] = [[3]]
        self.req["local_block_ids"] = [[1, 2]]
        remote_page_bytes = 131072
        local_page_bytes = 81920
        row_bytes = 1024 * 4
        # Preserve special FP32 bit patterns too: score state can contain -inf.
        payload = b"".join(
            struct.pack("<4f", float(row), -float(row), float("-inf"), 0.125) * (row_bytes // 16) for row in range(32)
        )
        remote_memory = bytearray(4 * remote_page_bytes)
        remote_memory[3 * remote_page_bytes : 4 * remote_page_bytes] = payload
        local_memory = bytearray(b"\xa5" * (4 * local_page_bytes))
        expected = local_memory.copy()
        expected[local_page_bytes : local_page_bytes + 16 * row_bytes] = payload[: 16 * row_bytes]
        expected[2 * local_page_bytes : 2 * local_page_bytes + 16 * row_bytes] = payload[16 * row_bytes :]

        def dma(session, destinations, sources, lengths):
            for destination, source, length in zip(destinations, sources, lengths):
                local_offset = destination - 200000
                remote_offset = source - 100000
                local_memory[local_offset : local_offset + length] = remote_memory[
                    remote_offset : remote_offset + length
                ]
            return 0

        self.engine.batch_transfer_sync_read.side_effect = dma
        with patch("os.path.exists", return_value=False):
            self.converter.transfer(self.req, self.peer)
        self.assertEqual(local_memory, expected)

    def test_state_dma_failure_is_propagated(self):
        self._use_state_cache()
        self.engine.batch_transfer_sync_read.return_value = -22
        with patch("os.path.exists", return_value=False), self.assertRaisesRegex(RuntimeError, "state transfer failed"):
            self.converter.transfer(self.req, self.peer)
        self.assertFalse(self.converter._staging_lock.locked())

    def test_ambiguous_legacy_group_layout_is_rejected(self):
        self.peer.tensor_layouts[0].group_ids = [0, 4, 5]
        with self.assertRaisesRegex(RuntimeError, "unambiguous"):
            self.converter.transfer(self.req, self.peer)
        self.engine.batch_transfer_sync_read.assert_not_called()

    def test_conversion_holds_lock_and_releases_it_on_failure(self):
        def fail(request, peer):
            self.assertTrue(self.converter._staging_lock.locked())
            raise RuntimeError("kernel failed")

        self.converter._transfer_deepseek_v4_groups_locked = MagicMock(side_effect=fail)
        with self.assertRaisesRegex(RuntimeError, "kernel failed"):
            self.converter.transfer(self.req, self.peer)
        self.assertFalse(self.converter._staging_lock.locked())

    def _record_dma_events(self) -> list[str]:
        events: list[str] = []

        def record_dma(*args) -> int:
            events.append("dma")
            return 0

        self.engine.batch_transfer_sync_read.side_effect = record_dma
        return events

    def test_bf16_conversion_preserves_addresses_and_waits_before_reusing_staging(self):
        events = self._record_dma_events()
        self.torch.ops.cann_ops_transformer.kv_compress_epilog.side_effect = lambda **kwargs: events.append("convert")
        self.torch.npu.current_stream.return_value.synchronize.side_effect = lambda: events.append("sync")
        with patch("os.path.exists", return_value=False):
            self.converter.transfer(self.req, self.peer)
        self.assertEqual(events, ["dma", "convert", "sync", "dma", "convert", "sync"])
        calls = self.engine.batch_transfer_sync_read.call_args_list
        self.assertEqual(calls[0].args, ("host:6001", [1000], [100000 + 71 * 131072 + 64], [16 * 1024]))
        self.assertEqual(calls[1].args, ("host:6001", [1000], [100000 + 71 * 131072 + 64 + 16 * 1024], [16 * 1024]))
        self.assertEqual(self.torch.arange.call_args_list[0].args, (7 * 16, 8 * 16))
        self.assertEqual(self.torch.arange.call_args_list[1].args, (8 * 16, 9 * 16))

    def test_missing_target_cache_fails_before_conversion(self):
        self.converter.kv_caches = {}
        for indexer in (False, True):
            with self.subTest(indexer=indexer):
                name = "layer.indexer.k_cache" if indexer else "layer.k_cache"
                if indexer:
                    self.peer.tensor_layouts[:] = [
                        SimpleNamespace(name=name, region_index=0, group_ids=[0], dtype=dtype, offset=offset)
                        for dtype, offset in (("torch.int8", 64), ("torch.float16", 16384))
                    ]
                with self.assertRaisesRegex(RuntimeError, "no matching local cache"):
                    self.converter.transfer(self.req, self.peer)
                self.torch.ops.cann_ops_transformer.kv_compress_epilog.assert_not_called()
                self.torch.ops._C_ascend.indexer_compress_epilog_v2.assert_not_called()
                self.assertFalse(self.converter._staging_lock.locked())

    def test_bf16_conversion_has_no_file_gate_or_pre_quantization_clamp(self):
        with patch("os.path.exists", return_value=True) as exists:
            self.converter.transfer(self.req, self.peer)
        exists.assert_not_called()
        calls = self.torch.ops.cann_ops_transformer.kv_compress_epilog.call_args_list
        self.assertEqual(len(calls), 2)
        for call in calls:
            canonical = call.kwargs["x"]
            canonical.clamp_.assert_not_called()
        self.assertEqual(self.torch.npu.current_stream.return_value.synchronize.call_count, 2)

    def test_failed_dma_never_runs_conversion_kernel(self):
        self.engine.batch_transfer_sync_read.return_value = -22
        with patch("os.path.exists", return_value=False), self.assertRaisesRegex(RuntimeError, "ret=-22"):
            self.converter.transfer(self.req, self.peer)
        self.torch.ops.cann_ops_transformer.kv_compress_epilog.assert_not_called()
        self.assertFalse(self.converter._staging_lock.locked())

    @staticmethod
    def _packed_page_indexer_views():
        """Two strided views into one physical page: 128 int8 rows plus one fp16 scale."""
        page_bytes = 128 + 2
        storage = SimpleNamespace(data_ptr=lambda: 500000)
        key = MagicMock(shape=(100, 1, 128), dtype="torch.int8")
        key.element_size.return_value = 1
        key.stride.side_effect = lambda dim=None: (page_bytes, 128, 1)[dim] if dim is not None else (page_bytes, 128, 1)
        key.storage_offset.return_value = 0
        key.data_ptr.return_value = 500000
        key.untyped_storage.return_value = storage
        scale = MagicMock(shape=(100, 1, 1), dtype="torch.float16")
        scale.element_size.return_value = 2
        scale.stride.side_effect = lambda dim=None: (
            (page_bytes // 2, 1, 1)[dim] if dim is not None else (page_bytes // 2, 1, 1)
        )
        scale.storage_offset.return_value = 64
        scale.data_ptr.return_value = 500000 + 128
        scale.untyped_storage.return_value = storage
        return key, scale

    def test_indexer_dma_and_conversion_keep_separate_quant_and_scale_spans(self):
        self.converter.kv_caches = {"layer.indexer.k_cache": self._packed_page_indexer_views()}
        self.peer.tensor_layouts[:] = [
            SimpleNamespace(name="layer.indexer.k_cache", region_index=0, group_ids=[0], dtype=dtype, offset=offset)
            for dtype, offset in (("torch.int8", 64), ("torch.float16", 16384))
        ]
        events = self._record_dma_events()
        self.torch.ops._C_ascend.indexer_compress_epilog_v2.side_effect = lambda *args, **kwargs: events.append(
            "convert"
        )
        self.torch.npu.current_stream.return_value.synchronize.side_effect = lambda: events.append("sync")
        with patch("os.path.exists", return_value=False):
            self.converter.transfer(self.req, self.peer)
        self.assertEqual(events, ["dma", "convert", "sync", "dma", "convert", "sync"])
        first, second = self.engine.batch_transfer_sync_read.call_args_list
        block_addr = 100000 + 71 * 131072
        raw_addr = 1000 + 16 * 512 * 2
        self.assertEqual(
            first.args,
            ("host:6001", [raw_addr, raw_addr + 16 * 128], [block_addr + 64, block_addr + 16384], [16 * 128, 16 * 2]),
        )
        self.assertEqual(second.args[2], [block_addr + 64 + 16 * 128, block_addr + 16384 + 16 * 2])
        self.torch.ops._C_ascend.kv_compress_epilog.assert_not_called()

    def test_indexer_components_outside_packed_pages_are_rejected(self):
        key, scale = self._packed_page_indexer_views()
        # Two separately allocated tensors: the packed alias would read
        # unrelated memory, so the transfer must fail before any DMA.
        key.untyped_storage.return_value = SimpleNamespace(data_ptr=lambda: 500000)
        scale.untyped_storage.return_value = SimpleNamespace(data_ptr=lambda: 900000)
        self.converter.kv_caches = {"layer.indexer.k_cache": (key, scale)}
        self.peer.tensor_layouts[:] = [
            SimpleNamespace(name="layer.indexer.k_cache", region_index=0, group_ids=[0], dtype=dtype, offset=offset)
            for dtype, offset in (("torch.int8", 64), ("torch.float16", 16384))
        ]
        with patch("os.path.exists", return_value=False), self.assertRaisesRegex(RuntimeError, "not packed page views"):
            self.converter.transfer(self.req, self.peer)
        self.engine.batch_transfer_sync_read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
