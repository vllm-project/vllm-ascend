#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import os
import sys
import types
import unittest
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# isort: off
from zmq.error import ZMQError
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyClient
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
import torch
from vllm.distributed.kv_events import BlockStored
from tests.ut.distributed.ascend_store import test_request_lifecycle as lifecycle
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector,
    AscendStoreKVEvents,
    LookupKeyServer,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    StoreLookupResult,
)

# isort: on


# Reuse the byte-copy lifecycle fixtures for connector-level integration.
byte_pooling_session = lifecycle.byte_pooling_session
devices_and_store = lifecycle.devices_and_store


class TestKVPoolWorkerConstruction(unittest.TestCase):
    def test_factory_passes_only_current_constructor_arguments(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as connector

        config, cache = MagicMock(), MagicMock()
        for layerwise, name in ((False, "KVPoolWorker"), (True, "LayerwiseKVPoolWorker")):
            with self.subTest(layerwise=layerwise), patch.object(connector, name, autospec=True) as worker:
                self.assertIs(connector.create_kv_pool_worker(config, layerwise, cache), worker.return_value)
                worker.assert_called_once_with(config, layerwise, cache)

    def test_layerwise_constructor_matches_base_signature(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

        config, cache = MagicMock(), MagicMock()
        with (
            patch.object(LayerwiseKVPoolWorker, "enable_kv_events", False, create=True),
            patch.object(BaseKVPoolWorker, "__init__", autospec=True, return_value=None) as initialize,
            patch.object(LayerwiseKVPoolWorker, "_init_layerwise_config") as configure,
        ):
            worker = LayerwiseKVPoolWorker(config, True, cache)
            initialize.assert_called_once_with(worker, config, True, cache)
            configure.assert_called_once_with()


def _cpu_event(block_hash: bytes, group_idx: int | None = 0) -> BlockStored:
    return BlockStored(
        block_hashes=[block_hash],
        parent_block_hash=None,
        token_ids=[1, 2],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=group_idx,
    )


def _merged_worker_events(
    batches: list[list[BlockStored]],
    factors: tuple[int, ...] = (1,),
) -> AscendStoreKVEvents:
    """Combine worker batches the way KVOutputAggregator does."""
    combined: AscendStoreKVEvents | None = None
    for batch in batches:
        events = AscendStoreKVEvents(num_workers=1, group_tp_replication_factors=factors)
        events.add_events(batch)
        if combined is None:
            combined = events
        else:
            combined.add_events(events.get_all_events())
            combined.increment_workers(1)
    assert combined is not None
    return combined


class TestAscendStoreKVEvents(unittest.TestCase):
    def test_event_lifecycle(self):
        event = _cpu_event(b"h")
        ev = AscendStoreKVEvents(num_workers=1, group_tp_replication_factors=(2,))
        ev.add_events([event, event])
        self.assertEqual(ev.get_all_events(), [event, event])
        self.assertEqual(ev.get_number_of_workers(), 1)
        self.assertIn("AscendStoreKVEvents", repr(ev))
        self.assertIs(ev.aggregate(), ev)
        self.assertEqual(ev.get_all_events(), [event, event])

        ev.clear_events()
        self.assertEqual(ev.get_all_events(), [])
        self.assertEqual(ev.get_number_of_workers(), 1)

    def test_worker_count_and_quorum(self):
        ev = AscendStoreKVEvents(num_workers=1, group_tp_replication_factors=(2, 1))
        ev.increment_workers(3)
        self.assertEqual(ev.get_number_of_workers(), 4)
        with self.assertRaises(ValueError):
            ev.increment_workers(0)

        # TP=4, put_step=2: two head writers complete one block. The other block
        # still needs its second writer. A fully replicated group waits for all four.
        owned = _cpu_event(b"owned", group_idx=0)
        partial = _cpu_event(b"partial", group_idx=0)
        replicated = _cpu_event(b"replicated", group_idx=1)
        ev.add_events([owned, owned, partial, replicated])
        self.assertEqual(ev.pop_common_events(), [owned])
        self.assertEqual(ev.get_all_events(), [partial, replicated])

        ev.add_events([partial])
        self.assertEqual(ev.pop_common_events(), [partial])
        self.assertEqual(set(ev.get_all_events()), {replicated})

    def test_group_replication_factors(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

        worker = types.SimpleNamespace(
            dcp_size=1,
            use_kvpp=False,
            sharded_mamba_group_ids={2},
            group_uses_align_state=[False, True],
            put_step=2,
            tp_rank=0,
            tp_size=2,
            pcp_rank=0,
            pcp_size=2,
            num_kv_cache_groups=3,
        )
        factor = BaseKVPoolWorker._group_tp_replication_factor
        self.assertEqual(tuple(factor(worker, group_id) for group_id in range(3)), (4, 2, 1))

        # DCP with replicated KV (put_step == tp_size, MLA): ownership rotates
        # across the tp*pcp/dcp replica groups, so the factor is the group
        # count and the quorum closes when the duty group has reported.
        worker.dcp_size = 2
        worker.sharded_mamba_group_ids = set()
        worker.group_uses_align_state = [False]
        self.assertEqual(factor(worker, 0), 2)

        # dcp == pcp * tp: a single group covering all ranks, no replicas.
        worker.dcp_size = 4
        self.assertEqual(factor(worker, 0), 1)

        # Multi-head KV (put_step < tp_size): per-rank-unique keys, full
        # write, factor 1.
        worker.dcp_size = 2
        worker.put_step = 1
        self.assertEqual(factor(worker, 0), 1)

        # Align-state under DCP stays full-write (factor 1) until the model
        # owner confirms rotation semantics.
        worker.put_step = 2
        worker.group_uses_align_state = [True]
        self.assertEqual(factor(worker, 0), 1)

        worker.use_kvpp = True
        worker.group_uses_align_state = [False]
        self.assertEqual(factor(worker, 0), 1)

    def test_dcp_block_stored_publishes_once_after_all_shards(self):
        # TP2/PCP4/DCP4 with MLA replicas: G = 2 replica groups, so the block
        # completes exactly when the duty group's dcp_size = 4 members have
        # each reported once (count * factor >= num_workers, 4*2 >= 8).
        event = _cpu_event(b"block", group_idx=0)
        combined = AscendStoreKVEvents(num_workers=8, group_tp_replication_factors=(2,))
        # Three of the four duty-group shards reported: not ready yet.
        combined.add_events([event, event, event])
        self.assertEqual(combined.pop_common_events(), [])
        # The fourth shard lands: ready, and published exactly once.
        combined.add_events([event])
        self.assertEqual(combined.pop_common_events(), [event])
        self.assertEqual(combined.pop_common_events(), [])


# Exercise actual IPC, message codecs, the server thread, and resource cleanup.
@pytest.mark.parametrize("scenario", ["lookup", "empty-hashes", "reset", "reset-error", "unknown", "malformed"])
def test_lookup_server_protocol_results_and_cleanup(scenario, monkeypatch):
    queries, resets = [], []

    def lookup(token_len, hashes, groups, *, use_layerwise, hbm_hit_tokens):
        queries.append((token_len, hashes, groups, use_layerwise, hbm_hit_tokens))
        return StoreLookupResult(32)

    def reset():
        resets.append(True)
        if scenario == "reset-error":
            raise RuntimeError("reset failed")

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}),
    )
    # Keep IPC paths short; pytest's tmp_path can exceed the Unix path limit.
    with TemporaryDirectory(dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        server = LookupKeyServer(SimpleNamespace(lookup_scheduler=lookup, reset_store=reset), config)
        client = LookupKeyClient(config)
        try:
            if scenario in ("lookup", "empty-hashes"):
                hashes = [] if scenario == "empty-hashes" else [bytes.fromhex("00ff")]
                assert client.lookup(64, hashes, [0, 2], hbm_hit_tokens=16) == StoreLookupResult(32)
                assert queries == [(64, [h.hex() for h in hashes], [0, 2], False, 16)]
                assert resets == []
            elif scenario.startswith("reset"):
                assert client.reset() is (scenario == "reset")
                assert resets == [True]
                assert queries == []
            else:
                client.socket.send_multipart([b"lookup"] if scenario == "malformed" else [b"unknown"])
                assert client.socket.recv() == b"\x00"
                assert queries == [] and resets == []
        finally:
            client.close()
            server.close()
        assert not server.thread.is_alive()
        assert server.socket.closed and server.ctx.closed
        assert client.socket.closed and client.ctx.closed


@pytest.mark.parametrize("layout,prefix_blocks", [("contiguous", 1), ("strided", 2), ("segmented", 1), ("strided", 1)])
def test_layerwise_kv_both_roundtrip_preserves_bytes(byte_pooling_session, layout, prefix_blocks):
    session = byte_pooling_session(layout=layout, use_layerwise=True)
    prefix_tokens = prefix_blocks * 128
    producer = session.new_request("layer-producer", list(range(prefix_tokens)))
    session.run(producer)
    assert session.backend.payloads
    session.clear_local_cache()
    consumer = session.new_request("layer-consumer", list(range(prefix_tokens + 1)))
    restored_chunks: set[int] = set()

    def verify_loaded(output):
        for meta in output.kv_connector_metadata.requests:
            if meta.load_spec is not None and meta.load_spec.can_load:
                session.assert_loaded(consumer, prefix_tokens)
                restored_chunks.update(range(meta.load_spec.kvpool_cached_tokens // 128))

    session.run(consumer, verify_loaded)
    assert restored_chunks == set(range(prefix_blocks))
    assert session.backend.loads
    assert [start for req_id, start, _ in session.computed if req_id == consumer.request_id] == [prefix_tokens]


class TestLookupKeyServer(unittest.TestCase):
    def test_structured_response_and_reset(self):
        from msgspec import ValidationError
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyClient
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary

        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key"
        for result in (StoreLookupResult(0), StoreLookupResult(32, (TailKeyBoundary(0, 36), TailKeyBoundary(1, 32)))):
            with (
                self.subTest(result=result),
                patch(module + ".threading.Thread") as thread,
                patch(module + ".zmq.Poller") as poller,
                patch(module + ".make_zmq_socket") as make_socket,
                patch(module + ".zmq.Context"),
            ):
                config = MagicMock()
                config.kv_transfer_config.kv_connector_extra_config = {}
                worker = MagicMock()
                worker.lookup_scheduler.return_value = result
                socket = make_socket.return_value
                encoder = MsgpackEncoder()
                socket.recv_multipart.side_effect = [
                    [b"lookup", (48).to_bytes(4, "big"), *encoder.encode([0, 1]), bytes(4), *encoder.encode(["hash"])],
                    [b"reset"],
                    ZMQError("receive failed"),
                ]
                poller.return_value.poll.return_value = [(socket, 1)]
                LookupKeyServer(worker, config)
                thread.call_args.kwargs["target"]()
                response = socket.send_multipart.call_args_list[0].args[0]
                self.assertEqual(
                    MsgpackDecoder().decode(response),
                    [result.hit_length, [list(b) for b in result.tail_key_boundaries]],
                )
                socket.send_multipart.assert_called_with([b"\x01"])
                worker.reset_store.assert_called_once_with()
                client = LookupKeyClient(config)
                socket.recv_multipart.side_effect = None
                socket.recv_multipart.return_value = response
                self.assertEqual(client.lookup(48, [b"hash"], [0, 1]), result)
                # Feed the actual client-generated multipart frame back through the server.
                self.assertEqual(client.lookup(48, [b"hash"], [0, 1], draft_suffixes=[17]), result)
                frames = socket.send_multipart.call_args.args[0]
                socket.recv_multipart.side_effect = [frames, ZMQError("receive failed")]
                thread.call_args.kwargs["target"]()
                worker.lookup_scheduler.assert_called_with(
                    48, [b"hash".hex()], [0, 1], use_layerwise=False, hbm_hit_tokens=0, draft_suffixes=[17]
                )
                socket.recv_multipart.side_effect = None
                socket.recv_multipart.return_value = encoder.encode((32,))  # Missing tail-key boundaries.
                with self.assertRaises(ValidationError):
                    client.lookup(48, [b"hash"])
                client.close()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.threading.Thread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Poller")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    def test_handler_error_returns_zero_and_receive_error_does_not_send(
        self, mock_context_cls, mock_make_socket, mock_poller_cls, mock_thread_cls
    ):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.kv_transfer_config.kv_connector_extra_config = {}

        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket
        mock_poller = MagicMock()
        mock_poller.poll.side_effect = [[(mock_socket, 1)], [(mock_socket, 1)]]
        mock_poller_cls.return_value = mock_poller
        mock_thread_cls.return_value = MagicMock()
        server_holder: dict[str, LookupKeyServer] = {}
        calls = {"count": 0}

        def receive(*_args, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return [
                    b"lookup",
                    (64).to_bytes(4, "big"),
                    b"groups",
                    (0).to_bytes(4, "big"),
                    b"hashes",
                ]
            server_holder["server"].running = False
            raise ZMQError("receive failed")

        mock_socket.recv_multipart.side_effect = receive
        pool_worker = MagicMock()
        pool_worker.lookup_scheduler.side_effect = RuntimeError("handler failed")
        server = LookupKeyServer(pool_worker, config)
        server_holder["server"] = server
        server.decoder = MagicMock()
        server.decoder.decode.side_effect = [[0], ["hash"]]
        target = mock_thread_cls.call_args.kwargs["target"]

        target()

        mock_socket.send_multipart.assert_called_once_with([b"\x00"])
        mock_socket.close.assert_called_once_with(linger=0)
        mock_context_cls.return_value.term.assert_called_once_with()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.threading.Thread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    def test_close_stops_and_joins_thread(self, mock_context_cls, mock_make_socket, mock_thread_cls):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.kv_transfer_config.kv_connector_extra_config = {}
        mock_make_socket.return_value = MagicMock()
        thread = MagicMock()
        thread.is_alive.return_value = False
        mock_thread_cls.return_value = thread

        server = LookupKeyServer(MagicMock(), config)
        server.close()
        server.close()

        self.assertFalse(server.running)
        thread.join.assert_called_once_with()


@pytest.mark.parametrize("backend", ["memcache", "mooncake"])
@pytest.mark.parametrize("load_async", [False, True])
def test_decode_capacity_store_skips_request_kv(backend, load_async, monkeypatch):
    from vllm.config import KVTransferConfig
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole

    from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request, create_vllm_config
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map

    config = create_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "backend": backend,
            "load_async": load_async,
            "enable_lookup": False,
            "save_decode_cache": False,
        },
    )
    config.attention_config.hisparse_config = HiSparseConfig(eager_host_mirror=False)
    config.cache_config.enable_prefix_caching = False
    # Use a nonzero TP rank to avoid opening the rank-zero lookup socket.
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.rank = 1
    source = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    indexer = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    groups = [
        KVCacheGroup.from_layers({"layers.0.attn": FullAttentionManager.layer_config(source)}, host_resident=True),
        KVCacheGroup.from_layers(
            {"layers.0.indexer": FullAttentionManager.layer_config(indexer)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        ),
    ]
    cache = KVCacheConfig(4, [], groups, hash_block_size=128, hisparse_host_num_blocks=8)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    target = backend_map[backend]
    backend_cls = MagicMock()
    monkeypatch.setitem(sys.modules, target["path"], SimpleNamespace(**{target["name"]: backend_cls}))
    with (
        ExitStack() as cleanup,
        patch.object(pool_worker, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(pool_worker, "get_tensor_model_parallel_world_size", return_value=2),
        patch.object(pool_worker, "get_pcp_group", return_value=group),
        patch.object(pool_worker, "get_dcp_group", return_value=group),
    ):
        scheduler = AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)
        cleanup.callback(scheduler.shutdown)
        assert not scheduler.can_put
        assert scheduler.backend_name == backend
        assert not scheduler.has_pending_bulk_save()
        assert not scheduler.requires_mamba_state_copy_after_load
        worker = AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
        cleanup.callback(worker.shutdown)

        worker.register_kv_caches({"layers.0.attn": torch.empty(1), "layers.0.indexer": torch.empty(1)})
        assert worker.connector_worker.load_async is load_async
        assert worker.connector_worker._transfer_layout is None
        request = create_request(1, num_tokens=128, block_size=128, do_remote_prefill=True)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([], [])), 0)
        output = SchedulerOutput.make_empty()
        output.preempted_req_ids = set()
        output.scheduled_new_reqs = [NewRequestData.from_request(request, ([1], [1]), list(request.all_token_ids))]
        output.num_scheduled_tokens = {request.request_id: 128}
        output.total_num_scheduled_tokens = 128
        metadata = scheduler.build_connector_meta(output)
        assert not metadata.requests
        worker.bind_connector_metadata(metadata)
        worker.start_load_kv(SimpleNamespace())
        worker.wait_for_save()
        assert worker.get_finished({request.request_id}) == (set(), set())
        # The Store still initializes its capacity, but never registers or transfers request KV.
        client = backend_cls.return_value
        client.ensure_initialized.assert_called_once_with()
        client.register_buffer.assert_not_called()
        client.batch_is_readable.assert_not_called()
        client.exists.assert_not_called()
        client.get.assert_not_called()
        client.put.assert_not_called()


class TestAscendStoreConnector(unittest.TestCase):
    def test_a3_memcache_worker_requires_zero_pool_capacity(self):
        from vllm_ascend.device.hardware import AscendDeviceType
        from vllm_ascend.device.hardware_profile import get_hardware_profile
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as module

        profile = get_hardware_profile(AscendDeviceType.A3)
        config = self._make_vllm_config(extra_config={"backend": "memcache"})
        config.parallel_config.rank = 1
        cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])
        zero_dram = "ock.mmc.local_service.dram.size = 0GB\n"
        with (
            TemporaryDirectory() as tmp_path,
            patch.object(module, "create_kv_pool_worker") as worker,
            patch.object(module, "get_current_hardware_profile", return_value=profile),
        ):
            local_config = Path(tmp_path) / "mmc-local.conf"
            with patch.dict(
                "os.environ",
                {"MMC_LOCAL_CONFIG_PATH": str(local_config), "MMC_LOCAL_SERVICE_DRAM_SIZE": ""},
            ):
                for contents, message in (
                    ("", r"Missing required field ock\.mmc\.local_service\.dram\.size"),
                    ("ock.mmc.local_service.dram.size = 1GB\n", "dram.size"),
                    (zero_dram + "ock.mmc.local_service.hbm.size = 1GB\n", "hbm.size"),
                    (zero_dram + "ock.mmc.local_service.storage.enabled = true\n", "storage.enabled"),
                ):
                    local_config.write_text(contents, encoding="utf-8")
                    with (
                        self.subTest(message=message),
                        self.assertRaisesRegex(
                            ValueError, f"standalone LocalService provides the KV pool capacity.*{message}"
                        ),
                    ):
                        AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
                worker.assert_not_called()
                local_config.write_text(zero_dram, encoding="utf-8")
                AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
                worker.assert_called_once()

                shared_dram = "ock.mmc.local_service.dram.size = 600GB\n"
                for env_dram, contents, message in (
                    ("0", shared_dram + "ock.mmc.local_service.hbm.size = 1GB\n", "hbm.size"),
                    ("1GB", zero_dram, "MMC_LOCAL_SERVICE_DRAM_SIZE"),
                ):
                    local_config.write_text(contents, encoding="utf-8")
                    with (
                        self.subTest(env_dram=env_dram, message=message),
                        patch.dict("os.environ", {"MMC_LOCAL_SERVICE_DRAM_SIZE": env_dram}),
                        self.assertRaisesRegex(
                            ValueError, f"standalone LocalService provides the KV pool capacity.*{message}"
                        ),
                    ):
                        AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
                local_config.write_text(
                    shared_dram + "ock.mmc.local_service.storage.enabled = true\n",
                    encoding="utf-8",
                )
                with patch.dict("os.environ", {"MMC_LOCAL_SERVICE_DRAM_SIZE": "0"}):
                    AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
                self.assertEqual(worker.call_count, 2)

    def test_a2_memcache_worker_allows_embedded_pool_capacity(self):
        from vllm_ascend.device.hardware import AscendDeviceType
        from vllm_ascend.device.hardware_profile import get_hardware_profile
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as module

        profile = get_hardware_profile(AscendDeviceType.A2)
        config = self._make_vllm_config(extra_config={"backend": "memcache"})
        config.parallel_config.rank = 1
        cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])
        embedded = (
            "ock.mmc.local_service.dram.size = 25GB\n"
            "ock.mmc.local_service.hbm.size = 1GB\n"
            "ock.mmc.local_service.storage.enabled = true\n"
        )
        with (
            TemporaryDirectory() as tmp_path,
            patch.object(module, "create_kv_pool_worker") as worker,
            patch.object(module, "validate_standalone_memcache_worker_config") as validate,
            patch.object(module, "get_current_hardware_profile", return_value=profile),
        ):
            local_config = Path(tmp_path) / "mmc-local.conf"
            local_config.write_text(embedded, encoding="utf-8")
            with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": str(local_config)}):
                AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
            worker.assert_called_once()
            validate.assert_not_called()

            # A2 embedded mode also skips the A3 standalone-config requirement
            # when MMC_LOCAL_CONFIG_PATH is unset.
            worker.reset_mock()
            with patch.dict(os.environ):
                os.environ.pop("MMC_LOCAL_CONFIG_PATH", None)
                AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
            worker.assert_called_once()
            validate.assert_not_called()

    def test_sleep_wake_reaches_worker_store(self):
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.connector_worker = MagicMock()
        store = connector.connector_worker.m_store

        connector.unregister_kv_caches()
        store.unregister_kv_caches.assert_called_once_with()
        store.restore_kv_caches.assert_not_called()
        connector.restore_kv_caches()
        store.restore_kv_caches.assert_called_once_with()

    def test_hybrid_failures_use_request_results(self):
        for layerwise in (False, True):
            with self.subTest(layerwise=layerwise):
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.use_layerwise = layerwise
                connector.connector_worker = MagicMock(load_async=True)
                connector.connector_worker.get_failed_requests.return_value = {"r1"}
                connector.get_finished = MagicMock(return_value=(set(), set()))
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVConnectorTransferResults"
                ) as results:
                    connector.get_transfer_results(set())
                results.assert_called_once_with(
                    finished_sending=set(),
                    finished_recving=set(),
                    failed_recving={"r1"},
                )

    def test_bind_metadata_prepares_only_layerwise_workers(self):
        for use_layerwise in (False, True):
            with self.subTest(use_layerwise=use_layerwise):
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.use_layerwise = use_layerwise
                connector.connector_worker = MagicMock()
                metadata = types.SimpleNamespace(requests=[])

                connector.bind_connector_metadata(metadata)

                self.assertIs(connector._get_connector_metadata(), metadata)
                if use_layerwise:
                    connector.connector_worker.prepare_layerwise_step.assert_called_once_with(metadata)
                else:
                    connector.connector_worker.prepare_layerwise_step.assert_not_called()

                connector.start_load_kv(types.SimpleNamespace())
                self.assertTrue(connector._current_step_has_real_forward)
                connector.connector_worker.start_load_kv.assert_called_once_with(metadata)

                connector.bind_connector_metadata(metadata)
                connector.start_load_kv(None)
                self.assertFalse(connector._current_step_has_real_forward)

    def _make_vllm_config(self, kv_role="kv_producer", extra_config=None):
        config = MagicMock()
        config.kv_transfer_config.kv_role = kv_role
        config.kv_transfer_config.kv_connector = "AscendStoreConnector"
        config.kv_transfer_config.kv_connector_extra_config = extra_config or {}
        config.parallel_config.rank = 0
        config.parallel_config.tensor_parallel_size = 1
        return config

    def test_mooncake_composite_callbacks_require_shared_source_layerwise(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
        for use_layerwise, sources, expected in (
            (True, [2, 8, 14, 20], True),
            (False, [2, 8, 14, 20], False),
            (True, list(range(40)), False),
        ):
            with self.subTest(use_layerwise=use_layerwise, sources=sources):
                config = self._make_vllm_config(extra_config={"backend": "mooncake", "use_layerwise": use_layerwise})
                config.model_config.hf_text_config = types.SimpleNamespace(
                    num_hidden_layers=40, kv_source_layer_ids=sources
                )
                with patch(f"{module}.create_kv_pool_worker"), patch(f"{module}.LookupKeyServer"):
                    connector = AscendStoreConnector(
                        config,
                        KVConnectorRole.WORKER,
                        KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
                    )
                self.assertEqual(connector.supports_composite_kv_loads, expected)
                self.assertEqual(connector.supports_composite_kv_saves, expected)

    def test_parallel_validation_allows_replicas_and_state_shards(self):
        attention = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        sharded = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,))
        replicated = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,), tp_replicated=True)
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
        for spec, tp_size, pcp_size in (
            (attention, 2, 2),
            (replicated, 2, 2),
            (sharded, 2, 1),
            (sharded, 1, 2),
            (sharded, 2, 2),
        ):
            with self.subTest(spec=spec, tp_size=tp_size, pcp_size=pcp_size):
                config = self._make_vllm_config()
                config.parallel_config.tensor_parallel_size = tp_size
                config.parallel_config.prefill_context_parallel_size = pcp_size
                cache = types.SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
                with patch(f"{module}.create_kv_pool_scheduler") as scheduler:
                    connector = AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)
                    scheduler.assert_called_once_with(config, False, cache)
                    self.assertIs(connector.connector_scheduler, scheduler.return_value)

    def test_pp_handshake_metadata_is_ignored(self):
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        metadata = {
            (0, 0): MagicMock(),
            (1, 0): MagicMock(),
        }
        original_metadata = metadata.copy()

        result = connector.set_xfer_handshake_metadata_pp_aware(metadata)

        self.assertIsNone(result)
        self.assertEqual(metadata, original_metadata)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_init_scheduler_role(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=MagicMock(),
        )
        mock_scheduler_cls.assert_called_once()
        self.assertIsNone(connector.get_kv_connector_stats())
        mock_scheduler_cls.return_value.get_stats.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LayerwiseKVPoolWorker")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_init_worker_role(self, mock_worker_cls, mock_layerwise_cls, mock_lookup_cls):
        for role, hybrid, layerwise, capacity_only in (
            ("kv_producer", True, False, False),
            ("kv_consumer", False, False, True),
            ("kv_consumer", False, True, True),
            ("kv_consumer", True, False, True),
            ("kv_consumer", True, True, True),
        ):
            with self.subTest(role=role, hybrid=hybrid, layerwise=layerwise):
                mock_worker_cls.reset_mock()
                mock_layerwise_cls.reset_mock()
                mock_lookup_cls.reset_mock()
                config = self._make_vllm_config(role, {"use_layerwise": layerwise})
                config.model_config.is_hybrid = hybrid
                config.cache_config.enable_prefix_caching = False
                cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])
                connector = AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
                worker_cls = mock_layerwise_cls if layerwise else mock_worker_cls
                worker_cls.assert_called_once_with(config, layerwise, cache)
                self.assertEqual(connector.use_layerwise, layerwise)
                self.assertFalse(connector.requires_mamba_state_copy_after_layer_load)
                self.assertEqual(connector.requires_mamba_state_copy_after_load, not capacity_only)
                self.assertEqual(mock_lookup_cls.call_count, int(not layerwise))
                self.assertIs(connector.get_kv_connector_stats(), worker_cls.return_value.get_stats.return_value)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_scheduler_methods_delegate(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=MagicMock(),
        )
        mock_sched = mock_scheduler_cls.return_value

        # get_num_new_matched_tokens
        mock_sched.get_num_new_matched_tokens.return_value = (10, False)
        result = connector.get_num_new_matched_tokens(MagicMock(), 5)
        self.assertEqual(result, (10, False))

        # update_state_after_alloc
        connector.update_state_after_alloc(MagicMock(), MagicMock(), 10)
        mock_sched.update_state_after_alloc.assert_called_once()

        # build_connector_meta
        connector.build_connector_meta(MagicMock())
        mock_sched.build_connector_meta.assert_called_once()

        # request_finished
        mock_sched.request_finished.return_value = (True, None)
        result = connector.request_finished(MagicMock(), [1, 2])
        self.assertEqual(result, (True, None))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_update_connector_output_accumulates_events(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=MagicMock(),
        )
        output = MagicMock()
        output.kv_cache_events = None
        connector.update_connector_output(output)
        self.assertIsNone(connector._kv_cache_events)

        event = _cpu_event(b"h")
        events = AscendStoreKVEvents(num_workers=1)
        events.add_events([event])
        output.kv_cache_events = events
        connector.update_connector_output(output)
        self.assertEqual(connector._kv_cache_events.get_all_events(), [event])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_take_events(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=MagicMock(),
        )
        # No events
        result = list(connector.take_events())
        self.assertEqual(result, [])

        # One writer is enough when that rank is the only worker.
        event = _cpu_event(b"h")
        events = AscendStoreKVEvents(num_workers=1)
        events.add_events([event])
        output = MagicMock()
        output.kv_cache_events = events
        connector.update_connector_output(output)
        result = list(connector.take_events())
        self.assertEqual(result, [event])
        self.assertIsNone(connector._kv_cache_events)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_take_events_waits_for_the_ranks_that_write_each_block(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        config.parallel_config.tensor_parallel_size = 4
        connector = AscendStoreConnector(config, KVConnectorRole.SCHEDULER, MagicMock())
        # put_step=2, PCP=1: two of four workers write each block.
        owned = _cpu_event(b"owned", group_idx=0)
        pending = _cpu_event(b"pending", group_idx=0)
        connector.update_connector_output(
            types.SimpleNamespace(
                kv_cache_events=_merged_worker_events([[owned], [owned], [pending], []], factors=(2,))
            )
        )
        self.assertEqual(list(connector.take_events()), [owned])
        self.assertEqual(connector._kv_cache_events.get_number_of_workers(), 4)

        # The remaining writer arrives on a later step without raising the quorum.
        connector.update_connector_output(
            types.SimpleNamespace(kv_cache_events=_merged_worker_events([[], [], [], [pending]], factors=(2,)))
        )
        self.assertEqual(connector._kv_cache_events.get_number_of_workers(), 4)
        self.assertEqual(list(connector.take_events()), [pending])
        self.assertEqual(list(connector.take_events()), [])
        self.assertIsNone(connector._kv_cache_events)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_take_events_holds_a_block_until_every_key_writer_reports(self, mock_scheduler_cls):
        config = self._make_vllm_config()
        connector = AscendStoreConnector(config, KVConnectorRole.SCHEDULER, MagicMock())
        block = _cpu_event(b"all-heads", group_idx=None)
        connector.update_connector_output(
            types.SimpleNamespace(kv_cache_events=_merged_worker_events([[block], []], factors=(1,)))
        )
        self.assertEqual(list(connector.take_events()), [])

        connector.update_connector_output(
            types.SimpleNamespace(kv_cache_events=_merged_worker_events([[], [block]], factors=(1,)))
        )
        self.assertEqual(list(connector.take_events()), [block])
        self.assertEqual(list(connector.take_events()), [])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_worker_methods(self, mock_worker_cls, mock_lookup_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        mock_worker = mock_worker_cls.return_value

        # register_kv_caches
        connector.register_kv_caches({"layer1": MagicMock()})
        mock_worker.register_kv_caches.assert_called_once()

        # start_load_kv
        connector._get_connector_metadata = MagicMock(return_value=MagicMock())
        connector.start_load_kv(MagicMock())
        mock_worker.start_load_kv.assert_called_once()

        # wait_for_save (non-consumer)
        connector.kv_role = "kv_producer"
        connector.use_layerwise = False
        connector.wait_for_save()
        mock_worker.wait_for_save.assert_called_once()

        # get_finished
        mock_worker.get_finished.return_value = ({"r1"}, {"r2"})
        done_s, done_r = connector.get_finished({"r1"})
        self.assertEqual(done_s, {"r1"})

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.create_kv_pool_worker")
    def test_layerwise_methods_return_early(self, mock_worker_cls, mock_lookup_cls):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        cases = [
            ("wait_for_layer_load", "kv_both", False),
            ("save_kv_layer", "kv_both", False),
            ("save_kv_layer", "kv_consumer", True),
            ("wait_for_save", "kv_consumer", False),
        ]
        for method_name, kv_role, use_layerwise in cases:
            with self.subTest(method=method_name, kv_role=kv_role, use_layerwise=use_layerwise):
                worker = mock_worker_cls.return_value
                worker.reset_mock()
                config = self._make_vllm_config(
                    kv_role=kv_role,
                    extra_config={"use_layerwise": use_layerwise},
                )
                connector = AscendStoreConnector(
                    vllm_config=config,
                    role=KVConnectorRole.WORKER,
                    kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
                )
                if method_name == "wait_for_layer_load":
                    connector.wait_for_layer_load("layer_0")
                elif method_name == "save_kv_layer":
                    connector.save_kv_layer("layer_0", MagicMock(), MagicMock())
                else:
                    connector.wait_for_save()
                getattr(worker, method_name).assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.create_kv_pool_worker")
    def test_set_external_slot_release_waiter_worker_gates(self, mock_worker_cls, mock_lookup_cls):
        """Regression guard for the #14465 / #15291 connector flag.

        The connector must stay a pure forwarder: it no longer derives
        the layerwise gate itself (#14465 dropped the copy that this method
        read, crashing MultiConnector init; #15291 restored it). The gate
        now lives in KVPoolWorker.set_external_slot_release_waiter, so
        this test also pins that the connector keeps no flag of its own.
        """
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        config = self._make_vllm_config(
            extra_config={"use_layerwise": True, "backend": "mooncake"},
        )
        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        worker = mock_worker_cls.return_value

        # Non-GVA backend: the worker gate rejects, the connector relays False.
        worker.set_external_slot_release_waiter.return_value = False
        self.assertFalse(connector.set_external_slot_release_waiter(lambda _l: None))
        worker.set_external_slot_release_waiter.assert_called_once()

        # GVA backend: the worker gate accepts, the connector relays True and
        # passes the waiter through unchanged.
        waiter = MagicMock()
        worker.set_external_slot_release_waiter.reset_mock()
        worker.set_external_slot_release_waiter.return_value = True
        self.assertTrue(connector.set_external_slot_release_waiter(waiter))
        worker.set_external_slot_release_waiter.assert_called_once_with(waiter)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolScheduler")
    def test_set_external_slot_release_waiter_scheduler_role(self, mock_scheduler_cls):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        config = self._make_vllm_config()
        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=MagicMock(),
        )
        self.assertFalse(connector.set_external_slot_release_waiter(lambda _l: None))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.create_kv_pool_worker")
    def test_save_kv_layer_consumer(self, mock_worker_cls, mock_lookup_cls):
        """Consumer saves layers only when save_decode_cache is enabled."""
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        for save_decode_cache, expect_save in ((False, False), (True, True)):
            with self.subTest(save_decode_cache=save_decode_cache):
                # call-count asserts are per case; reset the shared mock
                mock_worker_cls.reset_mock()
                extra_config = {"use_layerwise": True}
                if save_decode_cache:
                    extra_config["save_decode_cache"] = True
                config = self._make_vllm_config(kv_role="kv_consumer", extra_config=extra_config)

                connector = AscendStoreConnector(
                    vllm_config=config,
                    role=KVConnectorRole.WORKER,
                    kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
                )
                connector._get_connector_metadata = MagicMock(return_value=MagicMock())

                connector.save_kv_layer("layer_0", MagicMock(), MagicMock())

                if expect_save:
                    mock_worker_cls.return_value.save_kv_layer.assert_called_once()
                else:
                    mock_worker_cls.return_value.save_kv_layer.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_consumer_save_decode_cache_enables_store_path(self, mock_worker_cls, mock_lookup_cls):
        config = self._make_vllm_config(
            kv_role="kv_consumer",
            extra_config={
                "use_layerwise": False,
                "save_decode_cache": True,
            },
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        metadata = MagicMock()
        connector._get_connector_metadata = MagicMock(return_value=metadata)

        connector.wait_for_save()

        self.assertTrue(connector.can_put)
        mock_worker_cls.return_value.wait_for_save.assert_called_once_with(metadata)

    def test_replaced_consumer_options_report_new_names(self):
        for old_option, new_option in (
            ("consumer_is_to_put", "save_decode_cache"),
            ("consumer_is_to_load", "enable_lookup"),
        ):
            with self.subTest(option=old_option):
                config = self._make_vllm_config(kv_role="kv_consumer", extra_config={old_option: True})
                with self.assertRaisesRegex(ValueError, new_option):
                    AscendStoreConnector(
                        vllm_config=config,
                        role=KVConnectorRole.WORKER,
                        kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
                    )

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_wait_for_save_consumer(self, mock_worker_cls, mock_lookup_cls):
        config = self._make_vllm_config(kv_role="kv_consumer")
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        connector.wait_for_save()
        mock_worker_cls.return_value.wait_for_save.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_get_kv_connector_kv_cache_events_empty(self, mock_worker_cls, mock_lookup_cls):
        config = self._make_vllm_config()
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        worker = mock_worker_cls.return_value
        worker.enable_kv_events = False
        worker.kv_send_thread = object()
        self.assertIsNone(connector.get_kv_connector_kv_cache_events())

        worker.enable_kv_events = True
        worker.kv_send_thread = None
        self.assertIsNone(connector.get_kv_connector_kv_cache_events())

        worker.kv_send_thread = object()
        worker.group_tp_replication_factors = (2,)
        worker.get_kv_events.return_value = []
        empty = connector.get_kv_connector_kv_cache_events()
        self.assertIsInstance(empty, AscendStoreKVEvents)
        self.assertEqual(empty.get_all_events(), [])
        self.assertEqual(empty.get_number_of_workers(), 1)
        self.assertEqual(empty._group_tp_replication_factors, (2,))

        stored = _cpu_event(b"h")
        worker.get_kv_events.return_value = [stored]
        result = connector.get_kv_connector_kv_cache_events()
        self.assertEqual(result.get_all_events(), [stored])

    def test_shutdown_closes_scheduler_backend_even_when_lookup_close_fails(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

        for layerwise, fail in product((False, True), (False, True)):
            with self.subTest(layerwise=layerwise, fail=fail), patch.object(KVConnectorBase_V1, "shutdown"):
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.use_layerwise = layerwise
                connector.connector_scheduler = MagicMock()
                connector.connector_worker = None
                scheduler = connector.connector_scheduler
                if fail:
                    scheduler.client.close.side_effect = RuntimeError("lookup close failed")
                    with self.assertRaisesRegex(RuntimeError, "lookup close failed"):
                        connector.shutdown()
                else:
                    connector.shutdown()
                scheduler.store_scheduler.close.assert_called_once_with()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.LookupKeyServer")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector.KVPoolWorker")
    def test_shutdown_closes_lookup_server(self, mock_worker_cls, mock_lookup_cls):
        config = self._make_vllm_config(extra_config={"use_layerwise": False})
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector(
            vllm_config=config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
        )
        connector.shutdown()
        mock_lookup_cls.return_value.close.assert_called_once_with()
        mock_worker_cls.return_value.shutdown.assert_called_once_with()


class TestAscendStoreConnectorLayerwise(unittest.TestCase):
    """Test connector methods that are specific to layerwise mode."""

    connector_mod: types.ModuleType

    @classmethod
    def setUpClass(cls):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector

        cls.connector_mod = ascend_store_connector

    def test_requires_piecewise_for_cudagraph(self):
        cases = [
            ({"use_layerwise": True}, True),
            ({"use_layerwise": False}, False),
            ({}, False),
        ]
        for config, expected in cases:
            with self.subTest(config=config):
                self.assertEqual(
                    self.connector_mod.AscendStoreConnector.requires_piecewise_for_cudagraph(config),
                    expected,
                )

    def test_layerwise_worker_paths(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        with (
            patch.object(self.connector_mod, "create_kv_pool_worker") as mock_worker_cls,
            patch.object(self.connector_mod, "LookupKeyServer") as _mock_lookup_cls,
        ):
            config = MagicMock()
            config.kv_transfer_config.kv_role = "kv_producer"
            config.kv_transfer_config.kv_connector = "AscendStoreConnector"
            config.kv_transfer_config.kv_connector_extra_config = {"use_layerwise": True}
            config.parallel_config.rank = 0

            connector = self.connector_mod.AscendStoreConnector(
                vllm_config=config,
                role=KVConnectorRole.WORKER,
                kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
            )
            connector.wait_for_save()
            mock_worker_cls.return_value.wait_for_save.assert_not_called()
            connector._get_connector_metadata = MagicMock(return_value=MagicMock())
            connector.save_kv_layer("layer_0", MagicMock(), MagicMock())
            mock_worker_cls.return_value.save_kv_layer.assert_called_once()

            config.kv_transfer_config.kv_role = "kv_consumer"
            connector = self.connector_mod.AscendStoreConnector(
                vllm_config=config,
                role=KVConnectorRole.WORKER,
                kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
            )
            connector.wait_for_layer_load("layer_0")
            mock_worker_cls.return_value.wait_for_layer_load.assert_called_once()

    def test_v2_mamba_state_copy_runs_after_layer_load(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        call_order = []
        with (
            patch.object(self.connector_mod, "create_kv_pool_worker") as mock_worker_cls,
            patch.object(self.connector_mod, "LookupKeyServer"),
        ):
            config = MagicMock()
            config.kv_transfer_config.kv_role = "kv_consumer"
            config.kv_transfer_config.kv_connector = "AscendStoreConnector"
            config.kv_transfer_config.kv_connector_extra_config = {"use_layerwise": True}
            config.parallel_config.rank = 0
            mock_worker_cls.return_value.wait_for_layer_load.side_effect = lambda: call_order.append("load")

            connector = self.connector_mod.AscendStoreConnector(
                vllm_config=config,
                role=KVConnectorRole.WORKER,
                kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
            )
            mamba_state = MagicMock()
            mamba_state.do_mamba_copy_for_layer.side_effect = lambda layer: call_order.append("copy:" + layer)
            self.assertTrue(connector.prepare_mamba_state_copy(mamba_state))

            connector.wait_for_layer_load("layers.0.linear_attn")
            connector.finish_mamba_state_copy()

            self.assertEqual(call_order, ["load", "copy:layers.0.linear_attn"])
            self.assertIsNone(connector._mamba_state)

    def test_mamba_state_copy_rejects_non_model_state(self):
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.requires_mamba_state_copy_after_layer_load = True

        with self.assertRaisesRegex(TypeError, "expects a mamba hybrid model state"):
            connector.prepare_mamba_state_copy(object())

    def _make_shared_layer_connector(self, mamba_state=True):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
            get_physical_layer_index,
        )

        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.use_layerwise = True
        connector._mamba_state = MagicMock()
        connector._loaded_layer = None
        connector.connector_worker = MagicMock()
        connector.connector_worker._extract_physical_layer_index.side_effect = lambda name: get_physical_layer_index(
            name, 4
        )
        if not mamba_state:
            connector._mamba_state = None
        return connector

    def test_ple_and_attention_share_one_load_but_copy_each_owner(self):
        connector = self._make_shared_layer_connector()
        worker = connector.connector_worker
        order = []
        worker.wait_for_layer_load.side_effect = lambda: order.append("load")
        connector._mamba_state.do_mamba_copy_for_layer.side_effect = lambda name: order.append(name)
        connector.wait_for_layer_load("layers.1.ple")
        connector.wait_for_layer_load("layers.1.linear_attn")
        self.assertEqual(order, ["load", "layers.1.ple", "layers.1.linear_attn"])
        self.assertEqual(worker.wait_for_layer_load.call_count, 1)
        connector.wait_for_layer_load("layers.2.linear_attn")
        self.assertEqual(worker.wait_for_layer_load.call_count, 2)
        connector.bind_connector_metadata(AscendConnectorMetadata(set()))
        connector.wait_for_layer_load("layers.2.linear_attn")
        self.assertEqual(worker.wait_for_layer_load.call_count, 3)

    def test_layer_index_fallback_is_reused_for_deduplication(self):
        connector = self._make_shared_layer_connector()
        worker = connector.connector_worker
        for name in ("model.layers.0.ple", "attention", "model.layers.0.linear_attn"):
            connector.wait_for_layer_load(name)
        self.assertEqual(worker.wait_for_layer_load.call_count, 1)
        self.assertEqual(connector._mamba_state.do_mamba_copy_for_layer.call_count, 3)
        self.assertEqual(connector._loaded_layer, 0)

    def test_single_owner_layers_each_wait_once(self):
        connector = self._make_shared_layer_connector(mamba_state=False)
        worker = connector.connector_worker
        for layer in range(3):
            connector.wait_for_layer_load(f"model.layers.{layer}.self_attn")
        self.assertEqual(worker.wait_for_layer_load.call_count, 3)

    def test_mamba_state_copy_not_deferred_after_finish(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        with (
            patch.object(self.connector_mod, "create_kv_pool_worker") as mock_worker_cls,
            patch.object(self.connector_mod, "LookupKeyServer"),
        ):
            config = MagicMock()
            config.kv_transfer_config.kv_role = "kv_consumer"
            config.kv_transfer_config.kv_connector = "AscendStoreConnector"
            config.kv_transfer_config.kv_connector_extra_config = {"use_layerwise": True}
            config.parallel_config.rank = 0

            connector = self.connector_mod.AscendStoreConnector(
                vllm_config=config,
                role=KVConnectorRole.WORKER,
                kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
            )
            self.assertTrue(connector.prepare_mamba_state_copy(MagicMock()))
            connector.finish_mamba_state_copy()

            # After finish, a stray wait must not touch the released state.
            connector.wait_for_layer_load("layers.0.linear_attn")
            mock_worker_cls.return_value.wait_for_layer_load.assert_called()

    def test_non_layerwise_connector_keeps_batched_mamba_copy(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        with (
            patch.object(self.connector_mod, "KVPoolWorker"),
            patch.object(self.connector_mod, "LookupKeyServer"),
        ):
            config = MagicMock()
            config.kv_transfer_config.kv_role = "kv_consumer"
            config.kv_transfer_config.kv_connector = "AscendStoreConnector"
            config.kv_transfer_config.kv_connector_extra_config = {"use_layerwise": False}
            config.parallel_config.rank = 0
            connector = self.connector_mod.AscendStoreConnector(
                vllm_config=config,
                role=KVConnectorRole.WORKER,
                kv_cache_config=KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]),
            )

            self.assertFalse(connector.prepare_mamba_state_copy(MagicMock()))


def _scheduler_connector(backend="mooncake", use_layerwise=False):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector._role = KVConnectorRole.SCHEDULER
    connector.backend_name = backend
    connector.use_layerwise = use_layerwise
    scheduler = MagicMock()
    scheduler.load_specs = {"req-a": object()}
    scheduler.sending_events = {}
    scheduler.sending_blocks = {}
    scheduler._loading_req_ids = set()
    scheduler.reset_store.return_value = True
    connector.connector_scheduler = scheduler
    connector._kv_cache_events = MagicMock()
    return connector


class TestAscendStoreResetCache(unittest.TestCase):
    def test_scheduler_mooncake_clears_refs_and_resets_store(self):
        connector = _scheduler_connector()
        self.assertTrue(connector.reset_cache())
        self.assertEqual(connector.connector_scheduler.load_specs, {})
        self.assertIsNone(connector._kv_cache_events)
        connector.connector_scheduler.reset_store.assert_called_once_with()

    def test_worker_role_returns_none(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector._role = KVConnectorRole.WORKER
        connector.backend_name = "mooncake"
        connector.use_layerwise = False
        self.assertIsNone(connector.reset_cache())

    def test_mooncake_layerwise_returns_false(self):
        connector = _scheduler_connector(use_layerwise=True)
        self.assertFalse(connector.reset_cache())
        connector.connector_scheduler.reset_store.assert_not_called()
        self.assertIn("req-a", connector.connector_scheduler.load_specs)

    def test_other_backend_returns_none(self):
        connector = _scheduler_connector(backend="memcache")
        self.assertIsNone(connector.reset_cache())
        connector.connector_scheduler.reset_store.assert_not_called()


if __name__ == "__main__":
    unittest.main()
