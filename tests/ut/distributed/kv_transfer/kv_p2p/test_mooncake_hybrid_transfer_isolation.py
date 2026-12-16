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
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, Protocol
from unittest.mock import MagicMock, patch

import msgspec
import regex as re

ROOT = Path(__file__).resolve().parents[5]
KV_P2P = ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p"
CONNECTOR = KV_P2P / "mooncake_pd_heterogeneous_connector.py"
PD_HETEROGENEOUS = KV_P2P / "mooncake_pd_heterogeneous"
CONVERTER = PD_HETEROGENEOUS / "mooncake_heterogeneous.py"
ADAPTER = PD_HETEROGENEOUS / "mooncake_heterogeneous_adapter.py"


class HandshakeMetadata(msgspec.Struct):
    layout_kind: str
    heterogeneous_enabled: bool
    metadata_version: int
    engine_id: str


def load_transfer_definitions():
    namespace = {
        "__name__": __name__,
        "dataclass": dataclass,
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
    layout_path = PD_HETEROGENEOUS / "mooncake_layout.py"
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
    tree = ast.parse(CONVERTER.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign))]
    exec(compile(tree, str(CONVERTER), "exec"), namespace)

    adapter_tree = ast.parse(ADAPTER.read_text(encoding="utf-8"))
    adapter_tree.body = [
        node
        for node in adapter_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign, ast.AnnAssign))
    ]
    exec(compile(adapter_tree, str(ADAPTER), "exec"), namespace)

    tree = ast.parse(CONNECTOR.read_text(encoding="utf-8"))
    storage_size_helper = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_get_group_storage_block_size"
    )
    tensor_layout_helper = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_tensor_layout_component"
    )
    exec(
        compile(ast.Module(body=[storage_size_helper, tensor_layout_helper], type_ignores=[]), str(CONNECTOR), "exec"),
        namespace,
    )
    receiver = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PDHeterogeneousKVCacheRecvingThread"
    )
    receiver.bases = []
    receiver.body = [
        node
        for node in receiver.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "_transfer_kv_cache_all_groups",
            "_transfer_homogeneous_groups",
            "_get_transfer_route",
            "_validate_homogeneous_peer_layout",
            "_mark_request_task_done",
            "_handle_request",
            "get_block_ids_with_load_errors",
        }
    ]
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MooncakePDHeterogeneousConnectorWorker"
    )
    worker.body = [
        node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "_get_group_tensor_layouts"
    ]
    sender = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PDHeterogeneousKVCacheSendingThread"
    )
    sender.bases = []
    sender.body = [node for node in sender.body if isinstance(node, ast.FunctionDef) and node.name == "run_busy_loop"]
    tree.body = [receiver, sender, worker]
    exec(compile(tree, str(CONNECTOR), "exec"), namespace)
    return namespace


class TestHybridTransferIsolation(unittest.TestCase):
    def setUp(self):
        self.ns = load_transfer_definitions()
        self.receiver = self.ns["PDHeterogeneousKVCacheRecvingThread"]()
        self.receiver.remote_metadata_lock = threading.Lock()
        self.receiver.kv_caches_base_addr = {"remote": {6000: [100000]}, "local": {7000: [200000]}}
        self.receiver.remote_te_port = {"remote": {6000: 6001}}
        self.receiver.remote_block_strides = {"remote": {6000: [131072]}}
        self.receiver.remote_group_block_sizes = {"remote": {6000: [32]}}
        self.receiver.remote_tensor_layouts = {"remote": {6000: []}}
        self.receiver.remote_group_tensor_layouts = {"remote": {6000: []}}
        self.receiver.local_group_tensor_layouts = []
        self.receiver.remote_transfer_routes = {"remote": {6000: self.ns["KVTransferRoute"]("homogeneous", "", "")}}
        self.receiver.request_task_counts = defaultdict(int)
        self.receiver.finished_request_markers = set()
        self.receiver.request_task_counts_lock = threading.Lock()
        self.receiver.failed_request_block_ids = defaultdict(set)
        self.receiver.invalid_block_ids = set()
        self.receiver.invalid_block_ids_lock = threading.Lock()
        self.receiver._get_remote_metadata = MagicMock()
        self.receiver.heterogeneous_adapter = self.ns["HeterogeneousKVTransferAdapter"](MagicMock(), {}, [], None)
        self.converter = MagicMock()
        self.converter_key = self.ns["DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8"]
        self.receiver.heterogeneous_adapter._converters[self.converter_key] = self.converter
        self.req = {
            "remote_request_id": "request-1",
            "remote_engine_id": "remote",
            "remote_host": "host",
            "remote_handshake_port": 6000,
            "remote_block_ids": [[71]],
            "local_block_ids": [[7]],
        }

    def test_homogeneous_and_legacy_peers_never_enter_conversion(self):
        for staging, dtypes in (
            (None, ["torch.int8", "torch.bfloat16"]),  # A2/A2
            (object(), ["torch.float8_e4m3fn"]),  # A5/A5
            (object(), []),  # Legacy handshake
            (None, []),
        ):
            with self.subTest(staging=staging is not None, dtypes=dtypes):
                self.receiver.remote_tensor_layouts["remote"][6000] = [SimpleNamespace(dtype=d) for d in dtypes]
                self.receiver.remote_transfer_routes["remote"][6000] = self.ns["KVTransferRoute"](
                    "homogeneous", "same-layout", "same-layout"
                )
                self.receiver._transfer_homogeneous_groups = MagicMock()
                self.receiver._transfer_kv_cache_all_groups(self.req)
                self.receiver._transfer_homogeneous_groups.assert_called_once_with(self.req)
                self.converter.transfer.assert_not_called()

    def test_homogeneous_direct_path_checks_physical_layout_before_dma(self):
        self.receiver.block_len_per_addr = [128]
        self.receiver.block_stride_per_addr = [256]
        self.receiver.group_block_sizes = [16]
        self.receiver.group_tensor_layouts = [
            SimpleNamespace(name="layer.k_cache", dtype="torch.bfloat16", group_ids=[0], tensor_index=0)
        ]
        self.receiver.local_group_tensor_layouts = self.receiver.group_tensor_layouts
        valid_peer = SimpleNamespace(
            block_lens=[128],
            block_strides=[256],
            group_block_sizes=[16],
            group_tensor_layouts=[
                SimpleNamespace(name="layer.k_cache", dtype="torch.bfloat16", group_ids=[0], tensor_index=0)
            ],
        )
        self.receiver._validate_homogeneous_peer_layout(valid_peer)

        invalid_peer = SimpleNamespace(
            block_lens=[128],
            block_strides=[512],
            group_block_sizes=[16],
            group_tensor_layouts=valid_peer.group_tensor_layouts,
        )
        with self.assertRaisesRegex(RuntimeError, "physical block strides"):
            self.receiver._validate_homogeneous_peer_layout(invalid_peer)

    def test_heterogeneous_peer_is_delegated_with_its_metadata(self):
        self.receiver.remote_transfer_routes["remote"][6000] = self.ns["KVTransferRoute"](
            "heterogeneous", "source", "target", converter_key=self.converter_key
        )
        self.receiver.remote_tensor_layouts["remote"][6000] = [SimpleNamespace(dtype="torch.int8")]
        self.receiver.remote_group_tensor_layouts["remote"][6000] = [SimpleNamespace(dtype="torch.int8", group_ids=[0])]
        self.receiver.remote_block_strides = {"remote": {6000: [131072]}}
        self.receiver.remote_group_block_sizes = {"remote": {6000: [32]}}
        self.receiver.heterogeneous_adapter.register_peer(
            "remote",
            6000,
            base_addrs=[100000],
            block_strides=[131072],
            tensor_layouts=self.receiver.remote_group_tensor_layouts["remote"][6000],
            group_block_sizes=[32],
            transfer_port=6001,
        )
        self.receiver._transfer_homogeneous_groups = MagicMock()
        self.receiver._transfer_kv_cache_all_groups(self.req)
        self.receiver._transfer_homogeneous_groups.assert_not_called()
        self.converter.transfer.assert_called_once()
        request, peer = self.converter.transfer.call_args.args
        self.assertIs(request, self.req)
        self.assertEqual(peer.base_addrs, [100000])
        self.assertEqual(peer.block_strides, [131072])
        self.assertEqual(peer.group_block_sizes, [32])
        self.assertEqual(peer.transfer_port, 6001)
        self.assertIs(peer.tensor_layouts, self.receiver.remote_group_tensor_layouts["remote"][6000])

    def test_adapter_does_not_allocate_staging_for_producer(self):
        torch = self.ns["torch"]
        allocation = self.ns["HeterogeneousKVTransferAdapter"].create_staging_allocation(
            kv_role="kv_producer",
            heterogeneous_enabled=True,
            layout_kind=self.ns["DEEPSEEK_V4_FLASH_FP8_PACKED"],
            tensor_layouts=[SimpleNamespace(dtype="torch.float8_e4m3fn")],
            group_block_sizes=[16],
            kv_caches={"layer.k_cache": object()},
            use_compress=True,
        )
        self.assertIsNone(allocation)
        torch.empty.assert_not_called()

    def test_adapter_rejects_empty_kv_caches_with_a_named_error(self):
        torch = self.ns["torch"]
        with self.assertRaisesRegex(RuntimeError, "requires registered KV caches"):
            self.ns["HeterogeneousKVTransferAdapter"].create_staging_allocation(
                kv_role="kv_consumer",
                heterogeneous_enabled=True,
                layout_kind=self.ns["DEEPSEEK_V4_FLASH_FP8_PACKED"],
                tensor_layouts=[SimpleNamespace(dtype="torch.float8_e4m3fn")],
                group_block_sizes=[16],
                kv_caches={},
                use_compress=True,
            )
        torch.empty.assert_not_called()

    def test_adapter_preserves_aligned_staging_allocation(self):
        torch = self.ns["torch"]
        torch.bfloat16.itemsize = 2
        torch.float16.itemsize = 2
        backing_storage = MagicMock()
        backing_storage.data_ptr.return_value = 1
        aligned_view = MagicMock()
        aligned_view.data_ptr.return_value = 2 * 1024 * 1024
        aligned_view.numel.return_value = 123456
        backing_storage.__getitem__.return_value = aligned_view
        torch.empty.return_value = backing_storage

        allocation = self.ns["HeterogeneousKVTransferAdapter"].create_staging_allocation(
            kv_role="kv_consumer",
            heterogeneous_enabled=True,
            layout_kind=self.ns["DEEPSEEK_V4_FLASH_FP8_PACKED"],
            tensor_layouts=[SimpleNamespace(dtype="torch.float8_e4m3fn")],
            group_block_sizes=[16],
            kv_caches={"layer.k_cache": SimpleNamespace(device="npu")},
            use_compress=True,
        )

        self.assertIs(allocation.storage, backing_storage)
        self.assertEqual(len(allocation.buffers), self.ns["HETEROGENEOUS_STAGING_BUFFER_COUNT"])
        self.assertEqual(allocation.registered_base_addr, 2 * 1024 * 1024)
        self.assertEqual(allocation.registered_size_bytes, 123456)
        self.assertEqual(torch.empty.call_args.args[0], 11_550_720)
        self.assertEqual(torch.empty.call_args.kwargs["device"], "npu")

    def test_adapter_dispatches_using_peer_metadata(self):
        adapter = self.ns["HeterogeneousKVTransferAdapter"](MagicMock(), {}, [], None)
        converter = MagicMock()
        adapter._converters[self.converter_key] = converter
        req_meta = {"remote_request_id": "request-2"}
        adapter.register_peer(
            "remote",
            6000,
            base_addrs=[100000],
            block_strides=[131072],
            tensor_layouts=[SimpleNamespace(name="layer.k_cache", group_ids=[0])],
            group_block_sizes=[32],
            transfer_port=6001,
        )
        adapter.transfer(self.converter_key, req_meta, "remote", 6000)

        converter.transfer.assert_called_once()
        call_req, peer = converter.transfer.call_args.args
        self.assertIs(call_req, req_meta)
        self.assertEqual(peer.base_addrs, [100000])
        self.assertEqual(peer.block_strides, [131072])
        self.assertEqual(peer.group_block_sizes, [32])
        self.assertEqual(peer.transfer_port, 6001)

    def test_adapter_rejects_unregistered_converter(self):
        adapter = self.ns["HeterogeneousKVTransferAdapter"](MagicMock(), {}, [], None)
        with self.assertRaisesRegex(RuntimeError, "no registered converter instance"):
            adapter.transfer("unknown-converter", self.req, "remote", 6000)

    def test_adapter_requires_peer_metadata_from_handshake(self):
        adapter = self.ns["HeterogeneousKVTransferAdapter"](MagicMock(), {}, [], None)
        adapter._converters[self.converter_key] = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "per-group tensor metadata"):
            adapter.transfer(self.converter_key, self.req, "remote", 6000)

    def test_adapter_rejects_peer_metadata_without_group_layouts(self):
        adapter = self.ns["HeterogeneousKVTransferAdapter"](MagicMock(), {}, [], None)
        with self.assertRaisesRegex(RuntimeError, "per-group tensor metadata"):
            adapter.register_peer(
                "remote",
                6000,
                base_addrs=[],
                block_strides=[],
                tensor_layouts=[],
                group_block_sizes=[],
                transfer_port=0,
            )

    def test_legacy_heterogeneous_metadata_fails_before_any_dma(self):
        self.receiver.remote_transfer_routes["remote"][6000] = self.ns["KVTransferRoute"](
            "heterogeneous", "source", "target", converter_key=self.converter_key
        )
        self.receiver.remote_tensor_layouts["remote"][6000] = [SimpleNamespace(dtype="torch.int8")]
        self.receiver._transfer_homogeneous_groups = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "per-group tensor metadata"):
            self.receiver._transfer_kv_cache_all_groups(self.req)
        self.converter.transfer.assert_not_called()
        self.receiver._transfer_homogeneous_groups.assert_not_called()

    def test_metadata_is_loaded_before_selecting_transfer_path(self):
        self.receiver.kv_caches_base_addr.pop("remote")

        def load(host, port):
            self.assertEqual((host, port), ("host", 6000))
            self.receiver.remote_tensor_layouts["remote"][port] = [SimpleNamespace(dtype="torch.int8")]
            layouts = [SimpleNamespace(dtype="torch.int8", group_ids=[0])]
            self.receiver.remote_group_tensor_layouts["remote"][port] = layouts
            self.receiver.remote_transfer_routes["remote"][port] = self.ns["KVTransferRoute"](
                "heterogeneous", "source", "target", converter_key=self.converter_key
            )
            self.receiver.heterogeneous_adapter.register_peer(
                "remote",
                port,
                base_addrs=[100000],
                block_strides=[131072],
                tensor_layouts=layouts,
                group_block_sizes=[32],
                transfer_port=6001,
            )

        self.receiver._get_remote_metadata.side_effect = load
        self.converter.transfer = MagicMock()
        self.receiver._transfer_homogeneous_groups = MagicMock()
        self.receiver._transfer_kv_cache_all_groups(self.req)
        self.receiver._get_remote_metadata.assert_called_once_with("host", 6000)
        self.converter.transfer.assert_called_once()
        self.receiver._transfer_homogeneous_groups.assert_not_called()

    def test_peer_selection_does_not_leak_between_ports_or_requests(self):
        self.receiver.kv_caches_base_addr["remote"][6002] = [300000]
        self.receiver.remote_tensor_layouts["remote"] = {
            6000: [SimpleNamespace(dtype="torch.int8")],
            6002: [SimpleNamespace(dtype="torch.float8_e4m3fn")],
        }
        self.receiver.remote_transfer_routes["remote"] = {
            6000: self.ns["KVTransferRoute"]("heterogeneous", "source", "target", self.converter_key),
            6002: self.ns["KVTransferRoute"]("homogeneous", "same", "same"),
        }
        self.receiver.heterogeneous_adapter.register_peer(
            "remote",
            6000,
            base_addrs=[100000],
            block_strides=[131072],
            tensor_layouts=[SimpleNamespace(dtype="torch.int8", group_ids=[0])],
            group_block_sizes=[32],
            transfer_port=6001,
        )
        self.converter.transfer = MagicMock()
        self.receiver._transfer_homogeneous_groups = MagicMock()
        self.receiver._transfer_kv_cache_all_groups(self.req)
        homogeneous_req = dict(self.req, remote_handshake_port=6002)
        self.receiver._transfer_kv_cache_all_groups(homogeneous_req)
        self.converter.transfer.assert_called_once()
        self.receiver._transfer_homogeneous_groups.assert_called_once_with(homogeneous_req)

    def test_full_prefix_hit_skips_both_paths_and_handshake(self):
        self.req["local_block_ids"] = [[]]
        self.receiver._transfer_homogeneous_groups = MagicMock()
        self.receiver._transfer_kv_cache_all_groups(self.req)
        self.receiver._transfer_homogeneous_groups.assert_not_called()
        self.converter.transfer.assert_not_called()
        self.receiver._get_remote_metadata.assert_not_called()

    def test_conversion_failure_does_not_fall_back_to_homogeneous_dma(self):
        self.receiver.remote_transfer_routes["remote"][6000] = self.ns["KVTransferRoute"](
            "heterogeneous", "source", "target", converter_key=self.converter_key
        )
        self.receiver.remote_tensor_layouts["remote"][6000] = [SimpleNamespace(dtype="torch.int8")]
        self.converter.transfer.side_effect = RuntimeError("conversion failed")
        self.receiver.heterogeneous_adapter.register_peer(
            "remote",
            6000,
            base_addrs=[100000],
            block_strides=[131072],
            tensor_layouts=[SimpleNamespace(dtype="torch.int8", group_ids=[0])],
            group_block_sizes=[32],
            transfer_port=6001,
        )
        self.receiver._transfer_homogeneous_groups = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "conversion failed"):
            self.receiver._transfer_kv_cache_all_groups(self.req)
        self.receiver._transfer_homogeneous_groups.assert_not_called()

    def test_unsupported_layout_pair_fails_without_entering_either_transfer_path(self):
        self.receiver.remote_transfer_routes["remote"][6000] = self.ns["KVTransferRoute"](
            "unsupported", "glm5_next.kda.int8.v1", "glm5_next.kda.fp8.v1", reason="no converter"
        )
        self.receiver._transfer_homogeneous_groups = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "no converter"):
            self.receiver._transfer_kv_cache_all_groups(self.req)
        self.converter.transfer.assert_not_called()
        self.receiver._transfer_homogeneous_groups.assert_not_called()

    def test_producer_handshake_route_matches_independent_consumer_resolution(self):
        sender = self.ns["PDHeterogeneousKVCacheSendingThread"]()
        sender.metadata = HandshakeMetadata(
            layout_kind=self.ns["DEEPSEEK_V4_FLASH_INT8_BF16"],
            heterogeneous_enabled=True,
            metadata_version=3,
            engine_id="prefill-engine",
        )
        sock = MagicMock()
        encoder = msgspec.msgpack.Encoder()
        consumer_manifest = {
            "layout_kind": self.ns["DEEPSEEK_V4_FLASH_FP8_PACKED"],
            "heterogeneous_enabled": True,
            "metadata_version": 3,
        }
        sock.recv_multipart.side_effect = [
            [b"decode-peer", b"", encoder.encode((self.ns["GET_META_MSG"], consumer_manifest))],
            SystemExit,
        ]
        with self.assertRaises(SystemExit):
            sender.run_busy_loop(sock)

        reply = msgspec.msgpack.decode(sock.send_multipart.call_args.args[0][2])
        self.assertEqual(reply[0], self.ns["GET_META_REPLY_MSG"])
        self.assertEqual(msgspec.msgpack.decode(reply[1], type=HandshakeMetadata), sender.metadata)
        self.assertEqual(reply[2], "heterogeneous")
        self.assertEqual(reply[3], self.converter_key)

        consumer_route = self.ns["resolve_metadata_route"](
            sender.metadata.layout_kind,
            consumer_manifest["layout_kind"],
            source_heterogeneous_enabled=sender.metadata.heterogeneous_enabled,
            target_heterogeneous_enabled=consumer_manifest["heterogeneous_enabled"],
            source_metadata_version=sender.metadata.metadata_version,
            target_metadata_version=consumer_manifest["metadata_version"],
            registry=self.ns["BUILTIN_CACHE_LAYOUT_REGISTRY"],
        )
        self.assertEqual(
            (reply[2], reply[3], reply[4]), (consumer_route.mode, consumer_route.converter_key, consumer_route.reason)
        )

    def test_producer_rejects_peer_without_layout_negotiation(self):
        sender = self.ns["PDHeterogeneousKVCacheSendingThread"]()
        sender.metadata = HandshakeMetadata(
            layout_kind=self.ns["DEEPSEEK_V4_FLASH_INT8_BF16"],
            heterogeneous_enabled=False,
            metadata_version=3,
            engine_id="prefill-engine",
        )
        sock = MagicMock()
        encoder = msgspec.msgpack.Encoder()
        sock.recv_multipart.side_effect = [
            [b"legacy-decode-peer", b"", encoder.encode((self.ns["GET_META_MSG"], ""))],
            SystemExit,
        ]

        with self.assertRaises(SystemExit):
            sender.run_busy_loop(sock)

        reply = msgspec.msgpack.decode(sock.send_multipart.call_args.args[0][2])
        self.assertEqual(reply[0], self.ns["GET_META_REPLY_MSG"])
        self.assertEqual(reply[2], "unsupported")
        self.assertIn("requires peer layout negotiation", reply[4])

    def test_failed_pull_marks_destination_blocks_after_all_pulls_finish(self):
        receiver = self.receiver
        receiver.use_hybrid = True
        receiver.request_task_counts["local-request"] = 2
        receiver.finished_request_markers.add("local-request")
        receiver.failed_request_block_ids = defaultdict(set)
        receiver.invalid_block_ids = set()
        receiver.invalid_block_ids_lock = threading.Lock()
        receiver.task_tracker = MagicMock()
        receiver.request_queue = MagicMock()
        receiver.proc_not_transfer_request = {}
        receiver.proc_not_transfer_request_lock = threading.Lock()
        receiver._send_done_signal_to_free_remote_port = MagicMock()
        receiver._send_done_recv_signal = MagicMock()
        receiver._transfer_kv_cache_all_groups = MagicMock(side_effect=[RuntimeError("convert failed"), None])
        req = dict(
            self.req,
            request_id="local-request",
            remote_port_send_num={},
            all_task_done=True,
        )

        receiver._handle_request(req)
        self.assertEqual(receiver.get_block_ids_with_load_errors(), set())

        receiver._handle_request(req)
        self.assertEqual(receiver.get_block_ids_with_load_errors(), {7})
        receiver.task_tracker.update_done_task_count.assert_called_once_with("local-request")
        self.assertEqual(receiver.task_tracker.update_done_task_count.call_count, 1)

    def test_homogeneous_dma_preserves_tail_alignment_and_physical_stride(self):
        receiver = self.receiver
        receiver.local_engine_id = "local"
        receiver.local_handshake_port = 7000
        receiver.hma_group_size = 1
        receiver.kv_cache_specs = [object()]
        receiver.addr_group_idx = [[0]]
        receiver.block_len_per_addr = [1024]
        receiver.block_stride_per_addr = [2048]
        receiver.tp_rank = 0
        receiver._prefill_pp_size = 1
        receiver.engine = MagicMock()
        receiver.engine.batch_transfer_sync_read.return_value = 0
        self.req["remote_block_ids"] = [[70, 71]]
        self.ns["group_concurrent_contiguous"].return_value = ([[71]], [[7]])
        with patch("os.path.exists", return_value=False):
            receiver._transfer_kv_cache_all_groups(self.req)
        self.ns["group_concurrent_contiguous"].assert_called_once_with([71], [7])
        receiver.engine.batch_transfer_sync_read.assert_called_once_with(
            "host:6001", [200000 + 7 * 2048], [100000 + 71 * 2048], [1024]
        )
        self.converter.transfer.assert_not_called()
        receiver.engine.batch_transfer_sync_read.return_value = -22
        with patch("os.path.exists", return_value=False), self.assertRaisesRegex(RuntimeError, "ret: -22"):
            receiver._transfer_kv_cache_all_groups(self.req)


class TestHeterogeneousTransfer(unittest.TestCase):
    def setUp(self):
        self.ns = load_transfer_definitions()
        self.torch = self.ns["torch"]
        self.torch.bfloat16.itemsize = 2
        self.torch.float16.itemsize = 2
        self.engine = MagicMock()
        self.engine.batch_transfer_sync_read.return_value = 0
        self.staging = MagicMock()
        self.staging.__getitem__.side_effect = lambda span: MagicMock(
            **{"data_ptr.return_value": 1000 + (span.start or 0)}
        )
        self.cache = MagicMock(shape=(100, 16, 1, 608), dtype="torch.float8_e4m3fn")
        self.converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], self.staging
        )
        self.peer = self.ns["HeterogeneousPeerMetadata"](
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

        ready_buffer = MagicMock()
        busy_buffer = MagicMock()
        converter = self.ns["HeterogeneousKVCacheTransfer"](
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
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
        )

        first = converter._staging_free.pop(0)
        second = converter._staging_free.pop(0)

        self.assertIs(first.stream, streams[0])
        self.assertIs(second.stream, streams[1])
        self.assertEqual(converter._batch_blocks, self.ns["HETEROGENEOUS_STAGING_BATCH_BLOCKS"])

        converter._release_staging_buffer(first, writeback_submitted=True)
        self.torch.npu.Event.return_value.record.assert_called_once_with(streams[0])
        self.assertEqual(converter._staging_free, [first])

    def test_multi_buffer_writeback_streams_wait_for_shared_slots(self):
        streams = [MagicMock(name="stream-0"), MagicMock(name="stream-1")]
        self.torch.npu.Stream.side_effect = streams
        second_cache = MagicMock(shape=(100, 16, 1, 608), dtype="torch.float8_e4m3fn")
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine,
            {"layer.k_cache": self.cache, "layer2.k_cache": second_cache},
            [16],
            [MagicMock(), MagicMock()],
        )
        peer = self.ns["HeterogeneousPeerMetadata"](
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

        converter._transfer_heterogeneous_groups_locked(self.req, peer, batch_blocks=1)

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

        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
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
        buffers = [MagicMock(name=f"buffer-{index}") for index in range(8)]
        converter = self.ns["HeterogeneousKVCacheTransfer"](self.engine, {"layer.k_cache": self.cache}, [16], buffers)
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
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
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
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
        )
        state = converter._staging_free.pop(0)
        remaining = list(converter._staging_free)
        self.torch.npu.Event.side_effect = RuntimeError("event unsupported")

        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            converter._release_staging_buffer(state, writeback_submitted=True)
        self.assertEqual(converter._staging_free, remaining)

    def test_event_query_separates_unsupported_from_pending(self):
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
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
        converter = self.ns["HeterogeneousKVCacheTransfer"](
            self.engine, {"layer.k_cache": self.cache}, [16], [MagicMock(), MagicMock()]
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

    def test_group_metadata_keeps_fp32_state_alias_at_same_base_pointer(self):
        worker = self.ns["MooncakePDHeterogeneousConnectorWorker"]()
        attention = MagicMock(shape=(100, 128, 1, 512), dtype="torch.bfloat16")
        attention.data_ptr.return_value = 100000
        attention.stride.return_value = (65536, 512, 512, 1)
        state = MagicMock(shape=(100, 32, 1, 1024), dtype="torch.float32")
        state.data_ptr.return_value = 100000
        state.stride.return_value = (32768, 1024, 1024, 1)
        worker.kv_caches = {"layer.attn": (attention,), "layer.compressor.state_cache": (state,)}
        layouts = worker._get_group_tensor_layouts(
            list(worker.kv_caches), {"layer.attn": 0, "layer.compressor.state_cache": 5}, 1, 100000
        )
        self.assertEqual([layout.group_ids for layout in layouts], [[0], [5]])
        self.assertEqual([layout.dtype for layout in layouts], ["torch.bfloat16", "torch.float32"])
        self.assertEqual([layout.offset for layout in layouts], [0, 0])
        self.assertEqual(layouts[1].stride, [32768, 1024, 1024, 1])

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

        self.converter._transfer_heterogeneous_groups_locked = MagicMock(side_effect=fail)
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
        scale.stride.side_effect = (
            lambda dim=None: (page_bytes // 2, 1, 1)[dim] if dim is not None else (page_bytes // 2, 1, 1)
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
