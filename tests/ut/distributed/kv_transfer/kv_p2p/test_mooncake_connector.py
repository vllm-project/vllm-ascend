import ctypes
import inspect
import math
import os
import queue
import sys
import threading
import time
import types
import unittest
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, cast
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch
import zmq
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec
from vllm.v1.request import Request, RequestStatus
from zmq.constants import ROUTER
from zmq.error import Again, ContextTerminated, ZMQError
from zmq.sugar.socket import Socket

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    is_kv_cache_spec_uniform,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    MAX_REQUESTS_PER_PEER_HANDLER,
    GroupPull,
    GroupTransferInfo,
    KVCacheRecvingThread,
    KVCacheSendingThread,
    KVCacheTaskTracker,
    KVConnectorRole,
    MooncakeAgentMetadata,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeConnectorWorker,
    RemotePortInfo,
    ReqMeta,
    ensure_zmq_recv,
    ensure_zmq_send,
    group_concurrent_contiguous,
    resolve_remote_layer_idx,
    split_if_not_byte_contiguous,
    string_to_int64_hash,
    transfer_groups_need_independent_block_ids,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import reformat as pull_reformat
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.transfer_plan import plan_mamba_group_pulls
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is
from vllm_ascend.worker.sentinel.mooncake_recovery import clear_cancelled_transfer_requests, get_connector_workers

GET_META_MSG = b"get_meta_msg"
DONE_RECVING_MSG = b"done_recving_msg"
MOONCAKE_STORAGE_REGISTRATION_FIX = pytest.mark.skip(
    reason="Requires the physical-storage registration fix tracked by https://github.com/vllm-project/vllm-ascend/issues/16632"
)


@pytest.fixture(autouse=True)
def _parallel_groups(monkeypatch):
    """Scope fake distributed topology to each case; never patch at collection."""
    # KVCacheTaskTracker moved to mooncake_v1/common/tracker.py, which has no
    # parallel-group symbols; patch the module that still implements the
    # pull connector instead.
    # The worker reads its parallel groups from pull.worker while the receiving
    # thread reads them from pull.threads; patch each consumer module separately.
    worker_module = sys.modules[MooncakeConnectorWorker.__module__]
    thread_module = sys.modules[KVCacheRecvingThread.__module__]
    # Worker construction writes this environment variable. Track its original
    # state even in legacy constructor tests, not only in the wire fixture.
    monkeypatch.setenv("ASCEND_TRANSFER_TIMEOUT", os.environ.get("ASCEND_TRANSFER_TIMEOUT", "30"))
    with (
        patch.object(worker_module, "get_pp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=1)),
        patch.object(worker_module, "get_tp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=4)),
        patch.object(thread_module, "get_tensor_model_parallel_world_size", return_value=4),
        patch.object(worker_module, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(thread_module, "get_pp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=1)),
        patch.object(thread_module, "get_pcp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=1)),
        patch.object(worker_module, "get_pcp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=1)),
        patch("vllm.distributed.parallel_state._DCP", types.SimpleNamespace(rank_in_group=0, world_size=1)),
    ):
        yield


def make_mock_kv_caches() -> dict[str, Any]:
    kv_cache = MagicMock(device=torch.device("npu:0"))
    return {"layer_0": (kv_cache, kv_cache)}


def make_mock_kv_cache_tensor(size: int, layer_names: list[str]) -> types.SimpleNamespace:
    """Build the descriptor renamed by vLLM #51718 for the active lane."""
    layer_field = "layers"
    return types.SimpleNamespace(size=size, **{layer_field: layer_names})


def make_agent_metadata(**overrides: Any) -> MooncakeAgentMetadata:
    metadata: dict[str, Any] = {
        "engine_id": "engine1",
        "te_rpc_port": 9090,
        "kv_group2layeridx": {0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0])},
        "block_size": 16,
        "kv_caches_base_addr": [[12345678]],
        "block_size_scale": [[1]],
        "num_blocks": 2,
        "block_lens": [[1024]],
        "block_strides": [[1024]],
    }
    metadata.update(overrides)
    return MooncakeAgentMetadata(**metadata)


def make_exact_aligned_cpu_buffer(size):
    """Real CPU storage with an exact extent, independent of allocator alignment.

    frombuffer retains the bytearray owner. Unlike slicing a tensor, it makes
    storage.nbytes() equal to size, so a one-byte registration overrun is real.
    """
    alignment = 2 * 1024 * 1024
    backing = bytearray(size + alignment)
    start = (-torch.frombuffer(backing, dtype=torch.uint8).data_ptr()) % alignment
    return torch.frombuffer(backing, dtype=torch.uint8, offset=start, count=size)


@pytest.mark.parametrize("offset", [0, 1, 2 * 1024 * 1024 - 1, 2 * 1024 * 1024, 2 * 1024 * 1024 + 1])
@MOONCAKE_STORAGE_REGISTRATION_FIX
def test_k3_registration_recovers_storage_across_alignment_boundary(offset):
    """Padding/view alignment must not change the registered allocation."""
    size = 4 * 1024 * 1024
    allocation = make_exact_aligned_cpu_buffer(size)
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    assert allocation.untyped_storage().nbytes() == size
    assert allocation.data_ptr() % (2 * 1024 * 1024) == 0
    assert worker._get_registered_kv_tensor_buffers(
        {"target": allocation[offset:], "state": (allocation[128:], allocation[512:])}
    ) == ([allocation.data_ptr()], [size])


@MOONCAKE_STORAGE_REGISTRATION_FIX
def test_k3_registration_keeps_separate_allocations_separate():
    size = 4 * 1024 * 1024
    target = make_exact_aligned_cpu_buffer(size)
    draft = make_exact_aligned_cpu_buffer(size)
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

    assert worker._get_registered_kv_tensor_buffers({"target": target[128:], "draft": draft[256:]}) == (
        [target.data_ptr(), draft.data_ptr()],
        [size, size],
    )


@MOONCAKE_STORAGE_REGISTRATION_FIX
def test_k3_registration_rejects_view_before_aligned_base():
    size = 4 * 1024 * 1024
    allocation = make_exact_aligned_cpu_buffer(size)
    # This creates storage one byte after an aligned address. Rounding that
    # storage up would omit live bytes at the beginning of the tensor.
    view = torch.frombuffer(allocation.numpy(), dtype=torch.uint8, offset=1)
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

    with pytest.raises(RuntimeError, match="Unable to recover an aligned KV cache allocation"):
        worker._get_registered_kv_tensor_buffers({"target": view})


@MOONCAKE_STORAGE_REGISTRATION_FIX
def test_registration_uses_runtime_storage_once_without_descriptors():
    """Two logical views of one allocation produce one registration range."""
    alignment = 2 * 1024 * 1024
    size = 2 * alignment
    storage = torch.empty(size + alignment, dtype=torch.uint8)
    start = (-storage.data_ptr()) % alignment
    allocation = storage[start : start + size]
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    regions = worker._get_registered_kv_tensor_buffers({"attention": allocation[128:], "indexer": allocation[512:]})
    assert regions == ([allocation.data_ptr()], [size])


@pytest.mark.parametrize("pp_rank,pcp_rank,tp_rank,port", [(0, 0, 0, 5555), (0, 1, 1, 5560), (1, 0, 1, 5564)])
def test_sender_endpoint_includes_pipeline_and_prefill_context_ranks(pp_rank, pcp_rank, tp_rank, port):
    """HIST-002 boundary: rank-local endpoint and readiness before receiving."""
    module = sys.modules[KVCacheSendingThread.__module__]
    ready = threading.Event()
    config = MockVllmConfig()
    config.parallel_config.pipeline_parallel_size = 2
    with (
        patch.object(module, "get_pp_group", return_value=types.SimpleNamespace(rank_in_group=pp_rank, world_size=2)),
        patch.object(module, "get_pcp_group", return_value=types.SimpleNamespace(rank_in_group=pcp_rank, world_size=2)),
        patch.object(module, "zmq_ctx") as transport,
    ):
        sender = KVCacheSendingThread(
            vllm_config=config,
            tp_rank=tp_rank,
            prefill_tp_size=4,
            local_engine_id="prefill",
            side_channel_host="127.0.0.1",
            side_channel_port=5555,
            metadata=make_agent_metadata(),
            ready_event=ready,
            kv_caches={},
            pcp_rank=pcp_rank,
        )

        def receive(socket):
            assert ready.is_set()
            assert socket is transport.return_value.__enter__.return_value

        # This case tests run's endpoint/readiness contract. The real wire
        # handler is exercised separately, without starting an unbounded loop.
        with patch.object(sender, "run_busy_loop", side_effect=receive) as receive_loop:
            sender.run()
        transport.assert_called_once_with(ROUTER, f"tcp://127.0.0.1:{port}")
        receive_loop.assert_called_once()
        transport.return_value.__exit__.assert_called_once()
        assert not sender.is_alive()


def make_pull_sender():
    return KVCacheSendingThread(
        vllm_config=MockVllmConfig(),
        tp_rank=0,
        prefill_tp_size=1,
        local_engine_id="prefill",
        side_channel_host="127.0.0.1",
        side_channel_port=5555,
        metadata=make_agent_metadata(),
        ready_event=threading.Event(),
        kv_caches={},
        pcp_rank=0,
    )


@pytest.fixture
def pull_listener(monkeypatch):
    sender = make_pull_sender()
    context = MagicMock()
    monkeypatch.setattr(sys.modules[KVCacheSendingThread.__module__], "zmq_ctx", context)
    socket = context.return_value.__enter__.return_value
    socket.poll.return_value = 1
    return sender, socket


def test_pull_timeout_clears_only_expired_partial_counts():
    sender = make_pull_sender()
    ports: dict[int, RemotePortInfo] = {5555: {"num": 2, "host": "127.0.0.1"}}
    for request_id in ("reused", "pending"):
        sender.task_tracker.add_req_to_process(request_id)
        sender._record_completion(request_id, ports)
    sender.add_delayed_request("reused", 0)
    assert sender.get_and_clear_finished_requests() == {"reused"}

    sender._record_completion("reused", ports)  # Late DONE before reuse.
    sender.task_tracker.add_req_to_process("reused")
    sender._record_completion("reused", ports)
    sender._record_completion("pending", ports)
    assert sender.get_and_clear_finished_requests() == {"pending"}
    sender._record_completion("reused", ports)
    assert sender.get_and_clear_finished_requests() == {"reused"}
    assert not sender.port_send_num


@pytest.mark.parametrize("stage", ["poll", "recv_multipart", "send_multipart"])
def test_pull_listener_permanent_transport_failure_reaches_worker(pull_listener, stage):
    sender, socket = pull_listener
    socket.recv_multipart.return_value = [b"peer", b"", msgspec.msgpack.encode((GET_META_MSG,))]
    error = ContextTerminated()

    def fail(*args, **kwargs):
        sender.stop()  # Bound the test even if the listener swallows the error.
        raise error

    getattr(socket, stage).side_effect = fail
    sender.run()
    assert sender.fatal_error is error
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.kv_recv_thread = None
    worker.kv_send_thread = sender
    with pytest.raises(RuntimeError, match="transfer thread failed") as exc:
        worker.get_transfer_results()
    assert exc.value.__cause__ is error


def test_pull_recovery_publishes_new_endpoint_and_ignores_late_done(pull_listener):
    sender, socket = pull_listener
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.kv_send_thread = sender
    facade = types.SimpleNamespace(connector_worker=worker)
    workers = get_connector_workers(types.SimpleNamespace(kv_connector=types.SimpleNamespace(kv_connector=facade)))
    sender.task_tracker.add_req_to_process("old")
    sender.task_tracker.add_delayed_request("old", 0)
    sender.port_send_num["old"] = 1
    query = [b"peer", b"", msgspec.msgpack.encode((GET_META_MSG,))]
    late = [b"peer", b"", msgspec.msgpack.encode((DONE_RECVING_MSG, "old", {5555: {"num": 2}}))]
    socket.recv_multipart.side_effect = [query, late, query]
    replies = []

    def reply(frames, flags):
        replies.append(frames[-1])
        if len(replies) == 1:
            clear_cancelled_transfer_requests(workers)
            sender.metadata.te_rpc_port = 9091
        elif len(replies) == 3:
            sender.stop()

    socket.send_multipart.side_effect = reply
    sender.run()
    assert sender.fatal_error is None
    assert [msgspec.msgpack.decode(replies[i])["te_rpc_port"] for i in (0, 2)] == [9090, 9091]
    assert replies[1] == b"ACK"
    assert not sender.task_tracker.finished_requests and not sender.task_tracker.reqs_to_process
    assert not sender.task_tracker.delayed_free_requests and not sender.port_send_num


def test_pull_listener_bad_frames_and_transient_errors_do_not_count_twice(pull_listener):
    sender, socket = pull_listener
    sender.task_tracker.add_req_to_process("r")

    def done(count):
        return [b"peer", b"", msgspec.msgpack.encode((DONE_RECVING_MSG, "r", {5555: {"num": count}}))]

    socket.poll.side_effect = [Again(), 1, 1, 1, 1, 1]
    socket.recv_multipart.side_effect = [
        Again(),
        [b"peer", b"", b"\xc1"],
        done("bad"),
        done(2),
        done(2),
    ]
    observed = []

    def ack(response, flags):
        observed.append(sender.get_and_clear_finished_requests())
        if len(observed) == 1:
            raise Again()
        if len(observed) == 3:
            sender.stop()

    socket.send_multipart.side_effect = ack
    sender.run()
    assert sender.fatal_error is None
    assert observed == [set(), set(), {"r"}]
    assert sender.port_send_num == {}


def test_pull_listener_backpressure_does_not_block_other_peers(pull_listener):
    sender, socket = pull_listener
    payload = msgspec.msgpack.encode((GET_META_MSG,))
    socket.recv_multipart.side_effect = [[b"busy", b"", payload], [b"ready", b"", payload]]
    replies = []

    def reply(response, flags):
        peer = response[0]
        if peer == b"busy":
            if socket.send_multipart.call_count == 10:
                sender.stop()  # Guard against unbounded retry.
            raise Again()
        replies.append(peer)
        sender.stop()

    socket.send_multipart.side_effect = reply
    sender.run()
    assert sender.fatal_error is None
    assert replies == [b"ready"]


def test_pull_listener_shutdown_interrupts_ack_retries(pull_listener):
    sender, socket = pull_listener
    sender.task_tracker.add_req_to_process("r")
    socket.recv_multipart.return_value = [b"peer", b"", msgspec.msgpack.encode((DONE_RECVING_MSG, "r", {}))]

    def stop_during_send(*args, **kwargs):
        sender.stop()
        if socket.send_multipart.call_count == 1:
            raise Again()

    socket.send_multipart.side_effect = stop_during_send
    sender.run()
    assert sender.fatal_error is None
    assert socket.send_multipart.call_count == 1
    assert sender.get_and_clear_finished_requests() == {"r"}


class TestKVCacheSendingThread(unittest.TestCase):
    def test_multiple_done_messages_complete_only_after_all_pulls(self):
        """UT-IT: real sender counter gates completion; peers may finish in either order.

        The current wire contract counts pull completions, not unique identities.
        This checks normal delivery and terminal idempotence, not pre-terminal
        deduplication of retransmitted completion messages.
        """
        for peers in ((b"decode-a", b"decode-b"), (b"decode-b", b"decode-a")):
            with self.subTest(peers=peers):
                sender = KVCacheSendingThread(
                    vllm_config=MockVllmConfig(),
                    tp_rank=0,
                    prefill_tp_size=1,
                    local_engine_id="prefill-engine",
                    side_channel_host="127.0.0.1",
                    side_channel_port=5555,
                    metadata=make_agent_metadata(engine_id="prefill-engine"),
                    ready_event=threading.Event(),
                    kv_caches={},
                    pcp_rank=0,
                )
                sender.task_tracker.add_req_to_process("request-a")
                expected_pulls = {5555: {"num": 2, "host": "127.0.0.1"}}
                socket = MagicMock(spec=Socket)
                payload = msgspec.msgpack.encode((DONE_RECVING_MSG, "request-a", expected_pulls))
                for peer, expected_finished in (
                    (peers[0], set()),
                    (peers[1], {"request-a"}),
                    (peers[1], set()),
                ):
                    socket.recv_multipart.side_effect = [[peer, b"", payload], SystemExit]
                    with self.assertRaises(SystemExit):
                        sender.run_busy_loop(socket)
                    self.assertEqual(sender.get_and_clear_finished_requests(), expected_finished)
                    self.assertEqual(sender.get_and_clear_finished_requests(), set())
                self.assertEqual(
                    [call.args[0] for call in socket.send_multipart.call_args_list],
                    [(peers[0], b"", b"ACK"), (peers[1], b"", b"ACK"), (peers[1], b"", b"ACK")],
                )
                self.assertFalse(sender.is_alive())

    def test_metadata_and_completion_protocol_without_network(self):
        """Real wire codec -> sender handler -> tracker; fake only the socket."""
        ready_event = threading.Event()
        metadata = make_agent_metadata(
            engine_id="engine1",
            kv_caches_base_addr=[[12345678]],
            num_blocks=2,
        )
        vllm_config = MockVllmConfig()
        host = "127.0.0.1"
        thread = KVCacheSendingThread(
            tp_rank=0,
            prefill_tp_size=1,
            local_engine_id="engine1",
            side_channel_host=host,
            side_channel_port=5555,
            metadata=metadata,
            vllm_config=vllm_config,
            ready_event=ready_event,
            kv_caches={},
            pcp_rank=0,
        )
        sock = MagicMock(spec=Socket)
        encoder = msgspec.msgpack.Encoder()
        decoder: msgspec.msgpack.Decoder[MooncakeAgentMetadata] = msgspec.msgpack.Decoder(type=MooncakeAgentMetadata)
        req_id = "request_42"
        thread.task_tracker.add_req_to_process(req_id)
        sock.recv_multipart.side_effect = [
            [b"peer", b"", encoder.encode((GET_META_MSG,))],
            [b"peer", b"", encoder.encode((DONE_RECVING_MSG, req_id, 0))],
            SystemExit,
        ]
        with self.assertRaises(SystemExit):
            thread.run_busy_loop(sock)
        replies = [call.args[0] for call in sock.send_multipart.call_args_list]
        self.assertEqual(len(replies), 2)
        self.assertEqual(replies[0][:2], (b"peer", b""))
        meta = decoder.decode(replies[0][2])
        self.assertEqual(meta.engine_id, "engine1")
        self.assertEqual(meta.kv_caches_base_addr, [[12345678]])
        self.assertEqual(meta.num_blocks, 2)

        self.assertEqual(replies[1], (b"peer", b"", b"ACK"))
        self.assertEqual(thread.get_and_clear_finished_requests(), {req_id})
        self.assertEqual(thread.get_and_clear_finished_requests(), set())
        self.assertFalse(thread.is_alive())

    def test_reformat_kv_cache_hybrid_linear_uses_cache_block_size(self):
        block_size = 4
        num_blocks = 2
        tp_num_need_pulls = 2
        feature_size = 3

        transferred = torch.arange(
            num_blocks * tp_num_need_pulls * block_size * feature_size,
            dtype=torch.float32,
        ).reshape(num_blocks, tp_num_need_pulls, block_size, feature_size)
        cache = transferred.reshape(num_blocks, block_size, tp_num_need_pulls * feature_size).clone()
        expected = transferred.transpose(1, 2).contiguous().reshape_as(cache)

        thread = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
        thread.kv_caches = {"layer.0": (cache, cache.clone())}
        group_kv_caches = {"layer.0": (cache.clone(), cache.clone())}

        thread.reformat_kv_cache_hybrid_linear_torch(
            [[0, 1]],
            tp_num_need_pulls,
            group_kv_caches,
        )

        reformatted_k_cache, reformatted_v_cache = group_kv_caches["layer.0"]
        torch.testing.assert_close(reformatted_k_cache, expected)
        torch.testing.assert_close(reformatted_v_cache, expected)


class TestMooncakeTransferGroups(unittest.TestCase):
    def test_glm_sfa_indexer_uses_independent_metadata_layer(self):
        mla_layer = "model.layers.3.self_attn.attn"
        sfa_layer = "model.layers.3.self_attn.indexer.k_cache"
        mtp_layer = "model.layers.60.mtp.attn"
        mla_spec = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
        )
        sfa_spec = AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            sfa_dcp_replicated_indexer_size=8,
        )
        layer_specs = {
            sfa_layer: sfa_spec,
            mla_layer: mla_spec,
            mtp_layer: mla_spec,
        }
        uniform_spec = UniformTypeKVCacheSpecs(
            block_size=128,
            kv_cache_specs=layer_specs,
        )
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.total_layers = 60
        worker.kv_cache_config = MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    layer_names=list(layer_specs),
                    kv_cache_spec=uniform_spec,
                )
            ]
        )
        worker._layer_specs = dict(layer_specs)

        kv_group2layeridx = worker._build_kv_group2layeridx()

        self.assertEqual(len(kv_group2layeridx), 2)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_spec_type"], "AscendSFAIndexerCacheSpec")
        self.assertEqual(kv_group2layeridx[0][1], [123])
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_spec_type"], "MLAAttentionSpec")
        self.assertEqual(kv_group2layeridx[1][1], [3, 60])

    def test_m3_index_spec_is_preserved_and_splits_transfer_group(self):
        main_layer = "model.layers.3.attn"
        index_layer = f"{main_layer}.index_cache"
        main_spec = FullAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            head_size_v=128,
            dtype=torch.bfloat16,
        )
        index_spec = AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
        )
        layer_specs = {
            main_layer: main_spec,
            index_layer: index_spec,
        }
        self.assertFalse(is_kv_cache_spec_uniform(layer_specs))
        uniform_spec = UniformTypeKVCacheSpecs(block_size=128, kv_cache_specs=layer_specs)
        if vllm_version_is("0.34.0"):
            groups = [KVCacheGroupSpec(layer_names=list(layer_specs), kv_cache_spec=uniform_spec)]
        else:
            from vllm.v1.kv_cache_interface import KVCacheGroup

            groups = [KVCacheGroup.from_layers(make_layer_cache_configs(layer_specs))]
        vllm_config = MockVllmConfig()
        vllm_config.cache_config.num_gpu_blocks_override = None
        num_blocks = 10
        allocated_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config,
            groups,
            num_blocks,
        )
        placements = {
            layer: tensor
            for tensor in allocated_config.kv_cache_tensors
            for layer in get_kv_cache_tensor_layers(tensor)
        }
        self.assertEqual(allocated_config.num_blocks, num_blocks)
        # vLLM #51718: on main every layer tensor in a KV cache group shares
        # one allocation sized by the group's total bytes-per-block
        # (UniformTypeKVCacheSpecs sums the per-layer page sizes), so each
        # tensor.size is the sum of the two page sizes times num_blocks.
        group_bytes_per_block = main_spec.page_size_bytes + index_spec.page_size_bytes
        self.assertEqual(set(placements), {main_layer, index_layer})
        self.assertEqual(placements[main_layer].size, group_bytes_per_block * num_blocks)
        self.assertEqual(placements[index_layer].size, group_bytes_per_block * num_blocks)

        kv_cache_config = MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    layer_names=list(layer_specs),
                    kv_cache_spec=uniform_spec,
                )
            ]
        )

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.hf_text_config.model_type = "minimax_m3"
        worker.vllm_config.model_config.hf_text_config.num_key_value_heads = 4
        worker.vllm_config.model_config.get_total_num_kv_heads = MagicMock(return_value=4)
        worker.total_layers = 60
        worker.kv_cache_config = kv_cache_config
        worker._layer_specs = worker._build_layer_specs_from_kv_cache_config(kv_cache_config)

        self.assertIsInstance(index_spec, MLAAttentionSpec)
        self.assertIs(worker._layer_specs[index_layer], index_spec)

        kv_group2layeridx = worker._build_kv_group2layeridx()

        self.assertEqual(len(kv_group2layeridx), 2)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_group_id"], 0)
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_group_id"], 0)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_spec_type"], "FullAttentionSpec")
        self.assertEqual(kv_group2layeridx[0][1], [3])
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_spec_type"], "AscendSFAIndexerCacheSpec")
        self.assertEqual(kv_group2layeridx[1][1], [123])

    def test_m3_index_uses_its_own_block_scale_and_non_mla_routing(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.is_deepseek_mla = False
        worker.num_key_value_heads = 4
        worker.block_size_scale = [[] for _ in range(124)]
        worker.block_size_scale[3] = [2]
        worker.block_size_scale[123] = [1]
        index_group = {
            "kv_cache_spec_type": "AscendSFAIndexerCacheSpec",
            "kv_cache_group_id": 0,
            "kv_cache_spec": {"num_kv_heads": 1, "total_num_kv_heads": 1},
            "layer_names": ["model.layers.3.attn.index_cache"],
        }
        main_group = {
            "kv_cache_spec_type": "FullAttentionSpec",
            "kv_cache_group_id": 0,
            "kv_cache_spec": {"num_kv_heads": 1, "total_num_kv_heads": 4},
            "layer_names": ["model.layers.3.attn"],
        }

        self.assertEqual(worker._get_kernel_block_scale([123]), 1)
        self.assertFalse(worker._group_use_mla_rank_routing(index_group))
        self.assertTrue(worker._group_skip_kv_reformat(index_group))
        self.assertEqual(worker._get_attention_group_num_key_value_heads(index_group), 4)
        self.assertTrue(
            transfer_groups_need_independent_block_ids(
                {0: (main_group, [3]), 1: (index_group, [123])},
                worker.block_size_scale,
            )
        )

    def test_attention_group_uses_explicit_total_heads_for_unequal_pd_tp(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.num_key_value_heads = 16
        mla_group = {
            "kv_cache_spec_type": "AscendMLAAttentionSpec",
            "kv_cache_spec": {"num_kv_heads": 1, "total_num_kv_heads": 1},
        }
        full_attention_decode_group = {
            "kv_cache_spec_type": "FullAttentionSpec",
            "kv_cache_spec": {"num_kv_heads": 4, "total_num_kv_heads": 8},
        }
        replicated_prefill_group = {
            "kv_cache_spec_type": "FullAttentionSpec",
            "kv_cache_spec": {"num_kv_heads": 1, "total_num_kv_heads": 8},
        }

        self.assertEqual(worker._get_attention_group_num_key_value_heads(mla_group), 1)
        self.assertEqual(
            worker._get_attention_group_num_key_value_heads(full_attention_decode_group),
            8,
        )
        self.assertEqual(
            worker._get_attention_group_num_key_value_heads(replicated_prefill_group),
            8,
        )
        self.assertEqual(
            worker._get_attention_group_num_need_pulls_for_decode_tp(full_attention_decode_group, 8, 2),
            4,
        )

    def test_build_kv_group2layeridx_splits_uniform_group_by_kv_heads(self):
        mla_spec = MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
        )
        qga_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        layer_specs = {
            "language_model.model.layers.0.self_attn": mla_spec,
            "model.layers.32.self_attn": qga_spec,
        }
        uniform_spec = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs=layer_specs)

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.hf_text_config.num_key_value_heads = 128
        worker.vllm_config.model_config.get_total_num_kv_heads = MagicMock(return_value=128)
        worker.vllm_config.speculative_config = types.SimpleNamespace(
            draft_model_config=types.SimpleNamespace(
                hf_text_config=types.SimpleNamespace(num_key_value_heads=8),
                get_total_num_kv_heads=MagicMock(return_value=8),
            ),
        )
        worker.total_layers = 32
        worker.kv_cache_config = MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    layer_names=list(layer_specs),
                    kv_cache_spec=uniform_spec,
                )
            ]
        )
        worker._layer_specs = dict(layer_specs)

        kv_group2layeridx = worker._build_kv_group2layeridx()

        self.assertEqual(len(kv_group2layeridx), 2)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_group_id"], 0)
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_group_id"], 0)
        self.assertEqual(worker._get_attention_group_num_key_value_heads(kv_group2layeridx[0][0]), 1)
        self.assertEqual(worker._get_attention_group_num_key_value_heads(kv_group2layeridx[1][0]), 8)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_spec"]["num_kv_heads"], 1)
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_spec"]["num_kv_heads"], 1)

    def test_build_kv_group2layeridx_splits_equal_local_heads_by_total_heads(self):
        shared_local_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        layer_names = [
            "model.layers.0.self_attn",
            "eagle.model.layers.0.self_attn",
        ]
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.hf_text_config.num_key_value_heads = 16
        worker.vllm_config.model_config.get_total_num_kv_heads = MagicMock(return_value=16)
        # __init__ caches this from the text config; __new__ bypasses __init__.
        worker.num_key_value_heads = 16
        worker.vllm_config.speculative_config = types.SimpleNamespace(
            draft_model_config=types.SimpleNamespace(
                hf_text_config=types.SimpleNamespace(num_key_value_heads=8),
                get_total_num_kv_heads=MagicMock(return_value=8),
            ),
        )
        worker.total_layers = 32
        worker.kv_cache_config = MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    layer_names=layer_names,
                    kv_cache_spec=shared_local_spec,
                )
            ]
        )
        worker._layer_specs = {layer_name: shared_local_spec for layer_name in layer_names}

        kv_group2layeridx = worker._build_kv_group2layeridx()

        self.assertEqual(len(kv_group2layeridx), 2)
        self.assertEqual(kv_group2layeridx[0][1], [0])
        self.assertEqual(kv_group2layeridx[1][1], [32])
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_spec"]["total_num_kv_heads"], 16)
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_spec"]["total_num_kv_heads"], 8)
        self.assertEqual(kv_group2layeridx[0][0]["kv_cache_spec"]["num_kv_heads"], 1)
        self.assertEqual(kv_group2layeridx[1][0]["kv_cache_spec"]["num_kv_heads"], 1)
        worker.kv_group2layeridx = kv_group2layeridx
        self.assertTrue(worker._requires_group_aware_attention_transfer())

        worker.tp_rank = 0
        worker.tp_size = 8
        worker._decode_tp_size = 8
        worker._prefill_tp_size = 16
        worker._prefill_pp_size = 1
        worker.use_sparse = False
        _, rank_group_pulls = worker._get_hybrid_remote_rank_group_pulls("req-1", prefill_tp_size=16)
        pulls = [pull for group_pulls in rank_group_pulls.values() for pull in group_pulls]
        target_pulls = [pull for pull in pulls if pull.group_id == 0]
        draft_pulls = [pull for pull in pulls if pull.group_id == 1]
        self.assertEqual(len(target_pulls), 2)
        self.assertTrue(all(pull.num_group_pulls == 2 for pull in target_pulls))
        self.assertEqual(len(draft_pulls), 1)
        self.assertEqual(draft_pulls[0].num_group_pulls, 1)

    def test_resolve_remote_layer_idx_uses_layer_name(self):
        group_spec = {"layer_names": ["model.layers.3.self_attn"]}
        self.assertEqual(
            resolve_remote_layer_idx(
                3,
                group_spec,
                [3],
                {"model.layers.3.self_attn": 17},
            ),
            17,
        )
        with self.assertRaisesRegex(RuntimeError, "does not contain layer"):
            resolve_remote_layer_idx(3, group_spec, [3], {})

    def test_hybrid_rank_pulls_use_transfer_group_kv_heads(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.is_deepseek_mla = True
        worker.tp_rank = 0
        worker.tp_size = 4
        worker._decode_tp_size = 4
        worker._prefill_tp_size = 8
        worker._prefill_pp_size = 1
        worker.num_key_value_heads = 128
        worker.use_sparse = False
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {
                        "total_num_kv_heads": 1,
                        "model.layers.0.self_attn": {"num_kv_heads": 1},
                    },
                },
                [0],
            ),
            1: (
                {
                    "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {
                        "total_num_kv_heads": 8,
                        "model.layers.1.self_attn": {"num_kv_heads": 8},
                    },
                },
                [1],
            ),
        }

        _, rank_group_pulls = worker._get_hybrid_remote_rank_group_pulls("req-1", prefill_tp_size=8)
        pulls = [pull for group_pulls in rank_group_pulls.values() for pull in group_pulls]
        mla_pulls = [pull for pull in pulls if pull.group_id == 0]
        qga_pulls = [pull for pull in pulls if pull.group_id == 1]

        self.assertEqual(len(mla_pulls), 1)
        self.assertEqual(mla_pulls[0].num_group_pulls, 1)
        self.assertEqual(len(qga_pulls), 2)
        self.assertTrue(all(pull.num_group_pulls == 2 for pull in qga_pulls))

    def test_hybrid_mla_rank_stays_with_mamba_owner_for_unequal_tp(self):
        request_id = "cmpl-ab51f3aa-8754-4ceb-93cd-e7bfee331f2d-0-9edb7c3a"
        consumers_by_prefill_rank: defaultdict[int, set[int]] = defaultdict(set)

        for decode_tp_rank in range(8):
            worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
            worker.tp_rank = decode_tp_rank
            worker.tp_size = 8
            worker._decode_tp_size = 8
            worker._prefill_tp_size = 16
            worker._prefill_pp_size = 1
            worker.num_key_value_heads = 1
            worker.use_sparse = False
            worker.kv_group2layeridx = {
                0: (
                    {
                        "kv_cache_spec_type": "AscendMLAAttentionSpec",
                        "kv_cache_group_id": 0,
                        "kv_cache_spec": {"total_num_kv_heads": 1},
                    },
                    [3],
                ),
                1: (
                    {
                        "kv_cache_spec_type": "MambaSpec",
                        "kv_cache_group_id": 1,
                        "kv_cache_spec": {},
                    },
                    [0, 1, 2, 4],
                ),
            }

            chosen_ranks, rank_group_pulls = worker._get_hybrid_remote_rank_group_pulls(
                request_id,
                prefill_tp_size=16,
            )
            owned_mamba_ranks = {decode_tp_rank * 2, decode_tp_rank * 2 + 1}
            mla_ranks = {
                rank
                for rank, group_pulls in rank_group_pulls.items()
                if any(group_pull.group_id == 0 for group_pull in group_pulls)
            }

            self.assertEqual(set(chosen_ranks), owned_mamba_ranks)
            self.assertEqual(len(mla_ranks), 1)
            self.assertTrue(mla_ranks.issubset(owned_mamba_ranks))
            for rank in chosen_ranks:
                consumers_by_prefill_rank[rank].add(decode_tp_rank)

        self.assertEqual(set(consumers_by_prefill_rank), set(range(16)))
        self.assertTrue(all(len(consumers) == 1 for consumers in consumers_by_prefill_rank.values()))

    def test_hybrid_group_pulls_metadata_filters_groups_per_remote_card(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = MockVllmConfig()
        worker.vllm_config.model_config.is_deepseek_mla = True
        worker._is_hma_required = True
        worker.tp_rank = 0
        worker.tp_size = 4
        worker._decode_tp_size = 4
        worker._prefill_tp_size = 8
        worker._prefill_pp_size = 1
        worker.num_key_value_heads = 128
        worker.use_sparse = False
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "FullAttentionSpec",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {"num_kv_heads": 1},
                },
                [0],
            ),
            1: (
                {
                    "kv_cache_spec_type": "FullAttentionSpec",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {"num_kv_heads": 8},
                },
                [1],
            ),
        }
        worker.pcp_size = 1
        worker.dcp_size = 1
        req_id = "req-1"
        remote_base_port = 30000

        chosen_rank_list, expected_rank_group_pulls = worker._get_hybrid_remote_rank_group_pulls(
            req_id, prefill_tp_size=8
        )
        remote_handshake_port_list = [[remote_base_port + rank for rank in chosen_rank_list]]

        group_pulls_list = worker._get_group_pulls_metadata(
            req_id,
            remote_handshake_port_list,
            prefill_tp_size=8,
            remote_base_port=remote_base_port,
            remote_pcp_size=1,
            remote_dcp_size=1,
        )
        self.assertEqual(len(group_pulls_list), 1)
        self.assertEqual(len(group_pulls_list[0]), len(chosen_rank_list))
        group_ids_by_port = [[group_pull.group_id for group_pull in port_pulls] for port_pulls in group_pulls_list[0]]
        expected_group_ids_by_port = [
            [group_pull.group_id for group_pull in expected_rank_group_pulls[rank]] for rank in chosen_rank_list
        ]

        self.assertEqual(group_ids_by_port, expected_group_ids_by_port)
        self.assertTrue(any(set(group_ids) != {0, 1} for group_ids in group_ids_by_port))
        self.assertFalse(all(set(group_ids) == {0, 1} for group_ids in group_ids_by_port))


class TestKVCacheRecvingThreadBasic(unittest.TestCase):
    def setUp(self):
        set_device_patch = patch.object(torch.npu, "set_device")
        self.set_device = set_device_patch.start()
        self.addCleanup(set_device_patch.stop)
        self.engine = MagicMock()
        self.ready_event = threading.Event()
        self.vllm_config = MockVllmConfig()
        self.kv_caches = make_mock_kv_caches()
        self.thread = KVCacheRecvingThread(
            tp_rank=0,
            tp_size=4,
            _prefill_pp_size=1,
            engine=self.engine,
            local_engine_id="local_engine",
            local_handshake_port=5555,
            side_channel_port=30000,
            local_kv_caches_base_addr=[[0x1000], [0x2000]],
            block_len_per_addr=[[1024], [2048]],
            block_stride_per_addr=[[1024], [2048]],
            ready_event=self.ready_event,
            vllm_config=self.vllm_config,
            kv_caches=self.kv_caches,
            prefill_pp_layer_partition=None,
        )

    def test_add_request(self):
        test_req: dict[str, Any] = {
            "request_id": "req1",
            "local_block_ids": [1, 2],
            "remote_block_ids": [3, 4],
            "remote_engine_id": "remote_engine",
            "remote_host": "localhost",
            "remote_handshake_port": 6666,
            "offset": 0,
            "tp_num_need_pulls": 2,
            "all_task_done": False,
        }
        self.thread.add_request(
            request_id=test_req["request_id"],
            remote_request_id=test_req["request_id"],
            local_block_ids=test_req["local_block_ids"],
            remote_block_ids=test_req["remote_block_ids"],
            group_pulls=[GroupPull(group_id=0, remote_tp_offset=0, num_group_pulls=1)],
            remote_engine_id=test_req["remote_engine_id"],
            remote_host=test_req["remote_host"],
            remote_handshake_port=test_req["remote_handshake_port"],
            all_task_done=test_req["all_task_done"],
        )
        queued = self.thread.request_queue.get_nowait()
        self.assertEqual(queued["request_id"], "req1")
        self.assertEqual(queued["remote_host"], "localhost")
        self.assertEqual(queued["num_computed_tokens"], 0)

    def test_mark_and_is_failed(self):
        for request_level in (False, True):
            with self.subTest(request_level=request_level):
                self.thread.use_request_level_recv_errors = request_level
                self.thread._mark_failed_recv_request("req1", [[10, 20]])
                self.assertTrue(self.thread._is_failed_recv_request("req1"))
                self.assertEqual(self.thread.get_and_clear_invalid_block_ids(), set() if request_level else {10, 20})

    def test_get_and_clear_failed_recv_requests(self):
        for request_level in (False, True):
            with self.subTest(request_level=request_level):
                self.thread.use_request_level_recv_errors = request_level
                self.thread._mark_failed_recv_request("req2", [[30]])
                self.assertEqual(self.thread.get_and_clear_failed_recv_requests(set()), set())
                self.assertTrue(self.thread._is_failed_recv_request("req2"))
                self.assertEqual(
                    self.thread.get_and_clear_failed_recv_requests({"req2"}), {"req2"} if request_level else set()
                )
                self.assertFalse(self.thread._is_failed_recv_request("req2"))
                self.assertEqual(self.thread.get_and_clear_failed_recv_requests({"req2"}), set())

    def test_get_and_clear_invalid_block_ids(self):
        self.thread.invalid_block_ids = {1, 2, 3}
        result = self.thread.get_and_clear_invalid_block_ids()
        self.assertSetEqual(result, {1, 2, 3})
        self.assertEqual(self.thread.invalid_block_ids, set())

    @patch.object(KVCacheTaskTracker, "get_and_clear_finished_requests")
    def test_get_finished_requests(self, mock_tracker):
        mock_tracker.return_value = {"req1", "req2"}
        result = self.thread.get_and_clear_finished_requests()
        self.assertEqual(result, {"req1", "req2"})

    def test_executor_workers_bind_kv_cache_device_before_handling_requests(self):
        expected_device_index = 5
        # Prefer an int device index so CPU UTs do not depend on torch.device("npu:N").
        kv_cache = MagicMock(device=expected_device_index)
        worker_events: defaultdict[int, list[tuple[str, int | str]]] = defaultdict(list)
        events_lock = threading.Lock()
        both_workers_started = threading.Event()
        release_workers = threading.Event()

        def record_set_device(device):
            device_index = device if isinstance(device, int) else torch.device(device).index
            with events_lock:
                worker_events[threading.get_ident()].append(("set_device", cast(int, device_index)))

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.torch.npu.set_device",
            side_effect=record_set_device,
        ):
            thread = KVCacheRecvingThread(
                tp_rank=1,
                tp_size=4,
                _prefill_pp_size=1,
                engine=self.engine,
                local_engine_id="local_engine",
                local_handshake_port=5555,
                side_channel_port=30000,
                local_kv_caches_base_addr=[[0x1000]],
                block_len_per_addr=[[1024]],
                block_stride_per_addr=[[1024]],
                ready_event=self.ready_event,
                vllm_config=self.vllm_config,
                kv_caches={"layer.0": (kv_cache, kv_cache)},
                prefill_pp_layer_partition=None,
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

    def test_executor_initializer_failure_reaches_worker_poll(self):
        self.set_device.side_effect = RuntimeError("mock device setup failure")
        self.thread._handle_request = MagicMock()
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.kv_send_thread = None
        worker.kv_recv_thread = self.thread
        self.thread.task_tracker.add_req_to_process("pending")
        self.thread.add_request("pending", "remote", ([1],), ([2],), [], "peer", "host", 6000, all_task_done=True)
        self.thread.start()
        try:
            self.thread.join(timeout=2)
            self.assertFalse(self.thread.is_alive())
            with self.assertRaisesRegex(RuntimeError, "transfer thread failed") as exc:
                worker.get_transfer_results()
            self.assertIs(exc.exception.__cause__, self.thread.fatal_error)
            self.thread._handle_request.assert_not_called()
            self.assertEqual(self.thread.get_and_clear_finished_requests(), set())
        finally:
            self.thread.stop()
            self.thread.join(timeout=2)
            self.thread.executor.shutdown(wait=True)

    def test_unexpected_handler_failure_stops_dispatch(self):
        error = RuntimeError("peer handler failed")
        self.thread._handle_request = MagicMock(side_effect=error)
        self.thread.add_request("pending", "remote", ([1],), ([2],), [], "peer", "host", 6000, all_task_done=True)
        self.thread._submit_request(self.thread.request_queue.get_nowait())
        self.thread.executor.shutdown(wait=True)
        self.assertIs(self.thread.fatal_error, error)
        self.assertTrue(self.thread._stop_event.is_set())
        self.assertEqual(self.thread.get_and_clear_finished_requests(), set())

    def test_submit_request_serializes_same_peer_fifo(self):
        # Control executor scheduling, not the production peer queue/handler.
        # This proves a fixed interleaving without relying on OS scheduling.
        scheduled: deque[tuple[Any, tuple[Any, ...]]] = deque()
        events = []
        concurrent_jobs = []
        self.thread.executor.shutdown(wait=True)
        self.thread.executor = MagicMock()

        def submit(fn, *args):
            scheduled.append((fn, args))
            return Future()

        self.thread.executor.submit.side_effect = submit

        def request(request_id, host, port):
            return {
                "request_id": request_id,
                "remote_host": host,
                "remote_handshake_port": port,
                "all_task_done": True,
            }

        first = request("same-peer-1", "host-a", 6000)
        second = request("same-peer-2", "host-a", 6000)
        other = request("other-peer-1", "host-b", 6001)

        def handle_request(req_meta):
            request_id = req_meta["request_id"]
            events.append(("start", request_id))
            if request_id == "same-peer-1":
                self.thread._submit_request(second)
                self.thread._submit_request(other)
                # Only the other peer may start while the first is active.
                concurrent_jobs.append(len(scheduled))
                fn, args = scheduled.popleft()
                fn(*args)
            events.append(("finish", request_id))

        self.thread._handle_request = handle_request
        self.thread._submit_request(first)
        self.assertEqual(len(scheduled), 1)
        fn, args = scheduled.popleft()
        fn(*args)

        self.assertEqual(concurrent_jobs, [1])
        self.assertEqual(
            events,
            [
                ("start", "same-peer-1"),
                ("start", "other-peer-1"),
                ("finish", "other-peer-1"),
                ("finish", "same-peer-1"),
                ("start", "same-peer-2"),
                ("finish", "same-peer-2"),
            ],
        )
        self.assertFalse(scheduled)

    def test_peer_handler_yields_after_batch_limit(self):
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
        self.thread.peer_request_queues[peer_key].extend(requests)
        self.thread.active_peer_request_handlers.add(peer_key)
        self.thread.executor = MagicMock()

        def handle_request(req_meta: dict[str, Any]):
            handled_requests.append(req_meta["request_id"])

        self.thread._handle_request = handle_request  # type: ignore[method-assign]

        self.thread._handle_peer_requests(peer_key)

        self.assertEqual(handled_requests, [f"req-{idx}" for idx in range(MAX_REQUESTS_PER_PEER_HANDLER)])
        self.assertEqual(
            [req["request_id"] for req in self.thread.peer_request_queues[peer_key]],
            [f"req-{MAX_REQUESTS_PER_PEER_HANDLER}"],
        )
        self.assertIn(peer_key, self.thread.active_peer_request_handlers)
        self.thread.executor.submit.assert_called_once_with(self.thread._handle_peer_requests, peer_key)


class TestSocketManagement(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock()
        self.ready_event = threading.Event()
        self.vllm_config = MockVllmConfig()
        self.kv_caches = make_mock_kv_caches()
        self.thread = KVCacheRecvingThread(
            tp_rank=0,
            tp_size=4,
            _prefill_pp_size=1,
            engine=self.engine,
            local_engine_id="local_engine",
            local_handshake_port=5555,
            side_channel_port=30000,
            local_kv_caches_base_addr=[[0x1000], [0x2000]],
            block_len_per_addr=[[1024], [2048]],
            block_stride_per_addr=[[1024], [2048]],
            ready_event=self.ready_event,
            vllm_config=self.vllm_config,
            kv_caches=self.kv_caches,
            prefill_pp_layer_partition=None,
        )
        self.thread.remote_socket_pool.sockets = defaultdict(deque)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.zmq.Context")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.make_zmq_socket")
    def test_get_remote_socket(self, mock_make_socket, mock_context):
        mock_sock = MagicMock()
        mock_make_socket.return_value = mock_sock
        test_host = "test_host"
        test_port = 12345

        sock = self.thread._get_remote_socket(test_host, test_port)

        self.assertEqual(sock, mock_sock)
        mock_make_socket.assert_called_once()
        args, kwargs = mock_make_socket.call_args
        self.assertEqual(kwargs.get("path"), "tcp://test_host:12345")
        self.assertEqual(kwargs.get("socket_type"), zmq.REQ)  # type: ignore
        self.assertFalse(kwargs.get("bind", True))
        mock_sock.setsockopt.assert_any_call(zmq.SNDTIMEO, int(self.thread.remote_socket_pool.timeout * 1000))  # type: ignore
        mock_sock.setsockopt.assert_any_call(zmq.RCVTIMEO, int(self.thread.remote_socket_pool.timeout * 1000))  # type: ignore

    def test_return_socket_to_pool(self):
        mock_sock = MagicMock()
        test_host = "test_host"
        test_port = 12345
        test_path = make_zmq_path("tcp", test_host, test_port)

        self.thread._return_remote_socket(mock_sock, test_host, test_port)

        self.assertEqual(len(self.thread.remote_socket_pool.sockets[test_path]), 1)
        self.assertEqual(self.thread.remote_socket_pool.sockets[test_path][0], mock_sock)


class TestCoreFunctionality(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock()
        self.ready_event = threading.Event()
        self.mock_queue = MagicMock()
        self.vllm_config = MockVllmConfig()
        self.kv_caches = make_mock_kv_caches()
        self.thread = KVCacheRecvingThread(
            tp_rank=0,
            tp_size=4,
            _prefill_pp_size=1,
            engine=self.engine,
            local_engine_id="local_engine",
            local_handshake_port=5555,
            side_channel_port=30000,
            local_kv_caches_base_addr=[[0x1000], [0x2000]],
            block_len_per_addr=[[1024], [2048]],
            block_stride_per_addr=[[1024], [2048]],
            ready_event=self.ready_event,
            vllm_config=self.vllm_config,
            kv_caches=self.kv_caches,
            prefill_pp_layer_partition=None,
        )
        self.thread.request_queue = self.mock_queue
        self.test_req = {
            "request_id": "req1",
            "remote_request_id": "req1",
            "local_block_ids": [[1, 2]],
            "remote_block_ids": [[3, 4]],
            "group_pulls": [GroupPull(group_id=0, remote_tp_offset=0, num_group_pulls=1, is_group_transfer_end=True)],
            "remote_engine_id": "remote_engine",
            "remote_host": "localhost",
            "remote_handshake_port": 6666,
            "remote_port_send_num": {6666: 1},
            "all_task_done": True,
            "remote_block_size": 16,
        }
        self.thread.kv_group2layeridx = {0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0])}
        self.thread.group_compress_ratios = {0: 1}
        self.thread.block_size_scale = [[1]]
        self.thread.task_tracker = MagicMock()
        self.engine.batch_transfer_sync_read.return_value = 0
        self.thread.remote_te_port = {"remote_engine": {6666: 7777}}
        self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [[1024]]

    def _configure_mock_mamba_transfer(self):
        self.thread.kv_group2layeridx = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
        self.thread.kv_caches_base_addr["local_engine"][5555] = [[0x1000, 0x2000]]
        self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000, 0x4000]]}
        self.thread.block_len_per_addr = [[100, 200]]
        self.thread.block_stride_per_addr = [[128, 256]]
        self.thread.remote_block_size_scale["remote_engine"] = {6666: [[1, 1]]}
        self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [[160, 512]]

    def _plan_mamba_transfer(self, req, *, mamba_cache_mode, num_speculative_tokens=0):
        req["group_pulls"] = plan_mamba_group_pulls(
            req["group_pulls"],
            self.thread.kv_group2layeridx,
            req["local_block_ids"],
            req["remote_block_ids"],
            block_size_scale=self.thread.block_size_scale,
            mamba_cache_mode=mamba_cache_mode,
            num_speculative_tokens=num_speculative_tokens,
        )

    @patch.object(KVCacheRecvingThread, "_transfer_kv_cache_all_groups")
    @patch.object(KVCacheRecvingThread, "_send_done_recv_signal")
    def test_handle_request(self, mock_send, mock_transfer):
        for transfer_error in (None, RuntimeError("transfer failed")):
            with self.subTest(transfer_error=transfer_error):
                mock_send.reset_mock()
                mock_transfer.reset_mock()
                mock_transfer.side_effect = transfer_error
                self.thread.task_tracker.reset_mock()
                self.mock_queue.reset_mock()

                self.thread._handle_request(self.test_req)

                mock_transfer.assert_called_once_with(self.test_req)
                mock_send.assert_called_once_with("req1", "localhost", 6666, {6666: 1})
                self.thread.task_tracker.update_done_task_count.assert_called_once_with("req1")
                self.mock_queue.task_done.assert_called_once()
                expected_errors = {1, 2} if transfer_error else set()
                self.assertEqual(self.thread.get_and_clear_invalid_block_ids(), expected_errors)

    @patch.object(KVCacheRecvingThread, "_send_done_signal_to_free_remote_port")
    @patch.object(KVCacheRecvingThread, "_send_done_recv_signal")
    def test_handle_empty_transfer_sends_done(self, mock_send_done, mock_free_remote_port):
        req = dict(self.test_req)
        req["local_block_ids"] = ([],)
        req["remote_block_ids"] = ([3, 4],)

        self.thread._handle_request(req)

        self.engine.batch_transfer_sync_read.assert_not_called()
        mock_free_remote_port.assert_called_once_with("req1", "localhost", {6666: 1})
        mock_send_done.assert_called_once_with("req1", "localhost", 6666, {6666: 1})
        cast(Any, self.thread.task_tracker).update_done_task_count.assert_called_once_with("req1")
        self.mock_queue.task_done.assert_called_once()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_sfa_metadata_plane_uses_cache_spec_type(self, mock_get_meta):
        metadata_layer_idx = self.thread.index_cache_plane_base + 3
        metadata_size = metadata_layer_idx + 1
        local_base_addrs: list[list[int]] = [[] for _ in range(metadata_size)]
        remote_base_addrs: list[list[int]] = [[] for _ in range(metadata_size)]
        block_lens: list[list[int]] = [[] for _ in range(metadata_size)]
        block_strides: list[list[int]] = [[] for _ in range(metadata_size)]
        remote_block_strides: list[list[int]] = [[] for _ in range(metadata_size)]
        block_size_scale: list[list[int]] = [[] for _ in range(metadata_size)]
        local_base_addrs[metadata_layer_idx] = [0x2000]
        remote_base_addrs[metadata_layer_idx] = [0x4000]
        block_lens[metadata_layer_idx] = [2048]
        block_strides[metadata_layer_idx] = [2048]
        remote_block_strides[metadata_layer_idx] = [2048]
        block_size_scale[metadata_layer_idx] = [1]

        self.thread.kv_caches_base_addr["local_engine"][5555] = local_base_addrs
        self.thread.kv_caches_base_addr["remote_engine"] = {6666: remote_base_addrs}
        self.thread.block_len_per_addr = block_lens
        self.thread.block_stride_per_addr = block_strides
        self.thread.remote_block_stride_per_addr["remote_engine"][6666] = remote_block_strides
        self.thread.block_size_scale = block_size_scale

        for layer_name in (
            "model.layers.3.attn.index_cache",
            "model.layers.3.self_attn.indexer.k_cache",
        ):
            with self.subTest(layer_name=layer_name):
                self.thread.kv_group2layeridx = {
                    0: (
                        {
                            "kv_cache_spec_type": "AscendSFAIndexerCacheSpec",
                            "layer_names": [layer_name],
                        },
                        [metadata_layer_idx],
                    )
                }
                self.thread._transfer_kv_cache_all_groups(self.test_req)

                self.engine.batch_transfer_sync_read.assert_called_once_with(
                    "localhost:7777",
                    [0x2000 + 2048],
                    [0x4000 + 3 * 2048],
                    [2 * 2048],
                )
                self.engine.batch_transfer_sync_read.reset_mock()

        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_mamba_uses_normalized_prompt_state_block(self, mock_get_meta):
        # Pure metadata/address arithmetic: no NPU tensor or torch.npu call.
        self._configure_mock_mamba_transfer()
        req = dict(self.test_req)
        # The aligned allocator returns the running-state destination first,
        # followed by speculative blocks. The transfer must target block 2.
        req["local_block_ids"] = [[2, 20, 21, 22, 23, 24, 25, 26]]
        req["remote_block_ids"] = [[3]]
        req["group_pulls"] = [
            GroupPull(
                group_id=0,
                remote_tp_offset=0,
                num_group_pulls=1,
                is_group_transfer_end=True,
            )
        ]

        self._plan_mamba_transfer(req, mamba_cache_mode="align", num_speculative_tokens=7)
        self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 2 * 128, 0x2000 + 2 * 256])
        self.assertEqual(call_args[2], [0x3000 + 3 * 160, 0x4000 + 3 * 512])
        self.assertEqual(call_args[3], [100, 200])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_mamba_rejects_unnormalized_remote_blocks(self, mock_get_meta):
        self._configure_mock_mamba_transfer()
        req = dict(self.test_req)
        # The old token-count based selector crashed for one to three blocks
        # and silently wrapped for four to seven blocks. Reject both forms.
        req["local_block_ids"] = [[2]]
        req["remote_block_ids"] = [[3, 4, 5]]
        req["group_pulls"] = [
            GroupPull(
                group_id=0,
                remote_tp_offset=0,
                num_group_pulls=1,
                is_group_transfer_end=True,
            )
        ]

        with self.assertRaisesRegex(RuntimeError, "exactly one normalized remote state block"):
            self._plan_mamba_transfer(req, mamba_cache_mode="align")
        self.engine.batch_transfer_sync_read.assert_not_called()
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_mamba_non_aligned_selects_prompt_state_before_draft_blocks(self, mock_get_meta):
        # Pure metadata/address arithmetic: no NPU tensor or torch.npu call.
        self._configure_mock_mamba_transfer()
        req = dict(self.test_req)
        req["local_block_ids"] = [[2, 20, 21, 22, 23, 24, 25, 26]]
        req["remote_block_ids"] = [[3, 30, 31, 32, 33, 34, 35, 36]]
        req["group_pulls"] = [
            GroupPull(
                group_id=0,
                remote_tp_offset=0,
                num_group_pulls=1,
                is_group_transfer_end=True,
            )
        ]

        self._plan_mamba_transfer(req, mamba_cache_mode="none", num_speculative_tokens=7)
        self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 2 * 128, 0x2000 + 2 * 256])
        self.assertEqual(call_args[2], [0x3000 + 3 * 160, 0x4000 + 3 * 512])
        self.assertEqual(call_args[3], [100, 200])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_groups_contiguous_kernel_blocks(self, mock_get_meta):
        # Kernel-level ids now arrive pre-expanded from _get_kv_split_metadata; the
        # transfer stage only groups contiguous kernels and computes addresses.
        req = dict(self.test_req)
        req["local_block_ids"] = [[2, 3, 4]]
        req["remote_block_ids"] = [[7, 8, 9]]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
            self.thread.block_size_scale = [[2]]
            self.thread.remote_block_size_scale["remote_engine"] = {6666: [[2]]}
            self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 2 * 1024])
        self.assertEqual(call_args[2], [0x3000 + 7 * 1024])
        self.assertEqual(call_args[3], [3 * 1024])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_prefix_cache_offset_uses_compress_ratio(self, mock_get_meta):
        req = dict(self.test_req)
        req["local_block_ids"] = [[1, 2]]
        req["remote_block_ids"] = [[3, 4]]
        req["num_computed_tokens"] = 32
        self.thread.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
                    "kv_cache_spec": {"layer_0": {"compress_ratio": "4"}},
                },
                [0],
            )
        }
        self.thread.group_compress_ratios = {0: 4}

        req["remote_block_ids"] = [[6, 7]]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
            self.thread.block_size_scale = [[2]]
            self.thread.remote_block_size_scale["remote_engine"] = {6666: [[2]]}
            self.thread._transfer_kv_cache_all_groups(req)

        # compress_ratio / block_size_scale no longer affect the transfer stage:
        # kernel-block expansion happens upstream in _get_kv_split_metadata, so the
        # block ids [1, 2] / [6, 7] are consumed directly. The two contiguous kernel
        # blocks are grouped into a single transfer starting at the first block id.
        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 1 * 1024])
        self.assertEqual(call_args[2], [0x3000 + 6 * 1024])
        self.assertEqual(call_args[3], [2 * 1024])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_prefix_cache_trims_remote_kernel_blocks(self, mock_get_meta):
        # Kernel-block expansion/trimming now happens upstream in
        # _get_kv_split_metadata, so the remote block ids arrive pre-expanded and
        # the transfer stage consumes them directly. remote_block_size_scale is no
        # longer applied here; the remote address is base + block_id * remote_block_stride.
        req = dict(self.test_req)
        req["local_block_ids"] = [[1, 2]]
        req["remote_block_ids"] = [[3, 4]]
        req["num_computed_tokens"] = 0
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
            self.thread.block_size_scale = [[1]]
            self.thread.remote_block_size_scale["remote_engine"] = {6666: [[2]]}
            self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 1024])
        self.assertEqual(call_args[2], [0x3000 + 3 * 1024])
        self.assertEqual(call_args[3], [2 * 1024])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_kv_cache_uses_block_stride_for_block_offsets(self, mock_get_meta):
        req = dict(self.test_req)
        req["local_block_ids"] = [[1, 2]]
        req["remote_block_ids"] = [[3, 4]]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
            self.thread.remote_block_size_scale["remote_engine"] = {6666: [[1]]}
            self.thread.block_len_per_addr = [[1024]]
            self.thread.block_stride_per_addr = [[2048]]
            self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [[4096]]

            self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 1 * 2048, 0x1000 + 2 * 2048])
        self.assertEqual(call_args[2], [0x3000 + 3 * 4096, 0x3000 + 4 * 4096])
        self.assertEqual(call_args[3], [1024, 1024])
        mock_get_meta.assert_not_called()

    def test_transfer_combined_attention_views_preserves_unselected_blocks(self):
        # Match MRv1's block-major allocation, with different P/D block counts.
        remote = torch.arange(6 * 2 * 4, dtype=torch.float32, device="cpu").view(6, 2, 2, 1, 2).permute(1, 0, 2, 3, 4)
        local = torch.full((5, 2, 2, 1, 2), -1.0, dtype=torch.float32, device="cpu").permute(1, 0, 2, 3, 4)
        local_views = MooncakeConnectorWorker._as_kv_cache_tuple(local)
        remote_views = MooncakeConnectorWorker._as_kv_cache_tuple(remote)
        self.assertEqual(len(local_views), 2)
        self.assertEqual(len(remote_views), 2)
        self.thread.kv_caches_base_addr["local_engine"][5555] = [[view.data_ptr() for view in local_views]]
        self.thread.kv_caches_base_addr["remote_engine"][6666] = [[view.data_ptr() for view in remote_views]]
        self.thread.block_len_per_addr = [[view[0].numel() * view.element_size() for view in local_views]]
        self.thread.block_stride_per_addr = [[view.stride(0) * view.element_size() for view in local_views]]
        self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [
            [view.stride(0) * view.element_size() for view in remote_views]
        ]
        self.thread.block_size_scale = [[1, 1]]
        req = dict(self.test_req, local_block_ids=[[1, 2, 4]], remote_block_ids=[[2, 3, 5]])
        self.thread._transfer_kv_cache_all_groups(req)

        _, local_addrs, remote_addrs, lengths = self.engine.batch_transfer_sync_read.call_args.args
        self.assertEqual(local_addrs, [local[kv, block].data_ptr() for kv in range(2) for block in (1, 2, 4)])
        self.assertEqual(remote_addrs, [remote[kv, block].data_ptr() for kv in range(2) for block in (2, 3, 5)])
        self.assertEqual(lengths, [16] * 6)
        # Replay the actual transfer descriptors against CPU memory.
        for local_addr, remote_addr, length in zip(local_addrs, remote_addrs, lengths):
            ctypes.memmove(local_addr, remote_addr, length)
        torch.testing.assert_close(local[:, [1, 2, 4]], remote[:, [2, 3, 5]])
        self.assertTrue(torch.all(local[:, [0, 3]] == -1))

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_replicated_indexer_when_regular_kv_shard_is_empty(self, mock_get_meta):
        req = dict(self.test_req)
        req["local_block_ids"] = [[]]
        req["remote_block_ids"] = [[]]
        req["local_block_ids_replicate_k"] = ([4, 5],)
        req["remote_block_ids_replicate_k"] = ([7, 8],)

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.enable_sfa_dcp_replicated_indexer = False
            self.thread.kv_group2layeridx = {0: ({"kv_cache_spec_type": "AscendSFAIndexerCacheSpec"}, [0])}
            self.thread.kv_caches_base_addr["local_engine"][5555] = [[0x2000]]
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x4000]]}
            self.thread.block_size_scale = [[1]]
            self.thread.block_len_per_addr = [[2048]]
            self.thread.block_stride_per_addr = [[2048]]
            self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [[8192]]

            self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x2000 + 4 * 2048])
        self.assertEqual(call_args[2], [0x4000 + 7 * 8192])
        self.assertEqual(call_args[3], [2 * 2048])
        mock_get_meta.assert_not_called()

    @patch.object(KVCacheRecvingThread, "_get_remote_metadata")
    def test_transfer_regular_kv_does_not_use_replicated_indexer_blocks(self, mock_get_meta):
        req = dict(self.test_req)
        req["local_block_ids"] = [[1, 2]]
        req["remote_block_ids"] = [[3, 4]]
        req["local_block_ids_replicate_k"] = ([40, 41],)
        req["remote_block_ids_replicate_k"] = ([70, 71],)

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.get_ascend_config"
        ) as mock_config:
            mock_config.return_value.enable_kv_nz = False
            self.thread.enable_sfa_dcp_replicated_indexer = False
            self.thread.kv_group2layeridx = {0: ({"kv_cache_spec_type": "MLAAttentionSpec"}, [0])}
            self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
            self.thread.remote_block_stride_per_addr["remote_engine"][6666] = [[1024]]

            self.thread._transfer_kv_cache_all_groups(req)

        call_args, _ = self.engine.batch_transfer_sync_read.call_args
        self.assertEqual(call_args[1], [0x1000 + 1 * 1024])
        self.assertEqual(call_args[2], [0x3000 + 3 * 1024])
        self.assertEqual(call_args[3], [2 * 1024])
        mock_get_meta.assert_not_called()

    def test_append_mamba_transfer_meta_uses_block_stride_for_block_offsets(self):
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []

        self.thread._append_mamba_transfer_meta(
            src_list,
            dst_list,
            length_list,
            group_spec={"kv_cache_spec_type": "MambaSpec"},
            src_layer_base_addr=[0x1000, 0x2000],
            dst_layer_base_addr=[0x3000, 0x4000],
            block_len=[100, 200],
            block_stride=[128, 256],
            remote_block_stride=[160, 512],
            remote_block_id=3,
            local_block_id=2,
            tp_num_need_pulls=1,
            remote_tp_offset=0,
        )

        self.assertEqual(src_list, [0x1000 + 2 * 128, 0x2000 + 2 * 256])
        self.assertEqual(dst_list, [0x3000 + 3 * 160, 0x4000 + 3 * 512])
        self.assertEqual(length_list, [100, 200])

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.is_conv_state_dim_first",
        return_value=False,
    )
    def test_append_mamba_transfer_meta_kimi_k3_sd_unequal_tp(self, _mock_layout):
        """P16 -> D8 slices Q/K/V per state row and honors padded page strides."""
        self.thread.tp_size = 8
        self.thread.vllm_config.model_config.hf_text_config = types.SimpleNamespace(
            linear_attn_config={"num_heads": 96, "head_dim": 128}
        )
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []
        local_strides = [27648 + 4096, 786432 + 8192]
        remote_strides = [15000, 400000]

        self.thread._append_mamba_transfer_meta(
            src_list,
            dst_list,
            length_list,
            group_spec={
                "kv_cache_spec_type": "MambaSpec",
                "shapes": [[3, 4608], [12, 128, 128]],
                "dtype_sizes": [2, 4],
            },
            src_layer_base_addr=[0x100000, 0x300000],
            dst_layer_base_addr=[0x200000, 0x400000],
            block_len=[27648, 786432],
            block_stride=local_strides,
            remote_block_stride=remote_strides,
            local_block_id=2,
            remote_block_id=3,
            tp_num_need_pulls=2,
            remote_tp_offset=1,
        )

        # The second P shard occupies the upper 768 elements of each 1536-wide
        # Q/K/V segment in each D row. The remote rows have no inter-segment gaps.
        local_offsets = [1536, 4608, 7680, 10752, 13824, 16896, 19968, 23040, 26112]
        remote_offsets = [0, 1536, 3072, 4608, 6144, 7680, 9216, 10752, 12288]
        self.assertEqual(
            src_list,
            [0x100000 + 2 * local_strides[0] + offset for offset in local_offsets]
            + [0x300000 + 2 * local_strides[1] + 393216],
        )
        self.assertEqual(
            dst_list,
            [0x200000 + 3 * remote_strides[0] + offset for offset in remote_offsets]
            + [0x400000 + 3 * remote_strides[1]],
        )
        self.assertEqual(length_list, [1536] * 9 + [393216])

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.is_conv_state_dim_first",
        return_value=False,
    )
    def test_append_mamba_transfer_meta_legacy_qwen_layout(self, _mock_layout):
        self.thread.tp_size = 4
        self.thread.vllm_config.model_config.hf_text_config = types.SimpleNamespace(
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_num_value_heads=32,
            linear_value_head_dim=128,
        )
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []

        self.thread._append_mamba_transfer_meta(
            src_list,
            dst_list,
            length_list,
            group_spec={
                "kv_cache_spec_type": "MambaSpec",
                "shapes": [[3, 2048], [8, 128, 128]],
                "dtype_sizes": [2, 4],
            },
            src_layer_base_addr=[0x100000, 0x300000],
            dst_layer_base_addr=[0x200000, 0x400000],
            block_len=[12288, 524288],
            block_stride=[12288, 524288],
            remote_block_stride=[6144, 262144],
            remote_block_id=0,
            local_block_id=0,
            tp_num_need_pulls=2,
            remote_tp_offset=0,
        )

        self.assertEqual(len(src_list), 10)
        self.assertEqual(len(dst_list), 10)
        self.assertEqual(length_list, [512, 512, 1024] * 3 + [262144])

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat.is_conv_state_dim_first",
        return_value=True,
    )
    def test_append_mamba_transfer_meta_kimi_k3_ds_unequal_tp(self, _mock_layout):
        self.thread.tp_size = 8
        self.thread.vllm_config.model_config.hf_text_config = types.SimpleNamespace(
            linear_attn_config={"num_heads": 96, "head_dim": 128}
        )
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []

        self.thread._append_mamba_transfer_meta(
            src_list,
            dst_list,
            length_list,
            group_spec={
                "kv_cache_spec_type": "MambaSpec",
                "shapes": [[4608, 3], [12, 128, 128]],
                "dtype_sizes": [2, 4],
            },
            src_layer_base_addr=[0x100000, 0x300000],
            dst_layer_base_addr=[0x200000, 0x400000],
            block_len=[27648, 786432],
            block_stride=[27648, 786432],
            remote_block_stride=[13824, 393216],
            remote_block_id=0,
            local_block_id=0,
            tp_num_need_pulls=2,
            remote_tp_offset=1,
        )

        self.assertEqual(
            src_list,
            [
                0x100000 + 4608,
                0x100000 + 13824,
                0x100000 + 23040,
                0x300000 + 393216,
            ],
        )
        self.assertEqual(dst_list, [0x200000, 0x200000 + 4608, 0x200000 + 9216, 0x400000])
        self.assertEqual(length_list, [4608, 4608, 4608, 393216])

    def test_transfer_kv_cache_failure(self):
        self.engine.batch_transfer_sync_read.return_value = -1
        self.thread.kv_caches_base_addr["remote_engine"] = {6666: [[0x3000]]}
        self.thread.remote_block_size_scale["remote_engine"] = {6666: [[1]]}

        with self.assertRaises(RuntimeError):
            self.thread._transfer_kv_cache_all_groups(self.test_req)


class TestMetadataHandling(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock()
        self.ready_event = threading.Event()
        self.vllm_config = MockVllmConfig()
        self.kv_caches = make_mock_kv_caches()
        self.thread = KVCacheRecvingThread(
            tp_rank=0,
            tp_size=4,
            _prefill_pp_size=1,
            engine=self.engine,
            local_engine_id="local_engine",
            local_handshake_port=5555,
            side_channel_port=30000,
            local_kv_caches_base_addr=[[0x1000], [0x2000]],
            block_len_per_addr=[[1024], [2048]],
            block_stride_per_addr=[[1024], [2048]],
            ready_event=self.ready_event,
            vllm_config=self.vllm_config,
            kv_caches=self.kv_caches,
            prefill_pp_layer_partition=None,
        )
        self.test_metadata = make_agent_metadata(
            engine_id="remote_engine", te_rpc_port=9090, kv_caches_base_addr=[[0x3000], [0x4000]], num_blocks=2
        )

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_send")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_recv")
    def test_get_remote_metadata_success(self, mock_recv, mock_send):
        mock_recv.return_value = msgspec.msgpack.encode(self.test_metadata)

        with (
            patch.object(self.thread, "_get_remote_socket") as mock_get_socket,
            patch.object(self.thread, "_return_remote_socket") as mock_return_socket,
        ):
            mock_socket = MagicMock(spec=zmq.Socket)  # type: ignore[attr-defined]
            mock_get_socket.return_value = mock_socket

            self.thread._get_remote_metadata("host1", 5555)

            mock_get_socket.assert_called_once_with("host1", 5555)
            mock_return_socket.assert_called_once_with(mock_socket, "host1", 5555)
            mock_send.assert_called_once_with(mock_socket, self.thread.encoder.encode((GET_META_MSG, "")), "host1:5555")
            mock_recv.assert_called_once_with(mock_socket, "host1:5555")
            self.assertEqual(self.thread.kv_caches_base_addr["remote_engine"][5555], [[0x3000], [0x4000]])
            self.assertEqual(self.thread.remote_block_stride_per_addr["remote_engine"][5555], [[1024]])

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_send")
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_recv",
        side_effect=Exception("Network error"),
    )
    def test_get_remote_metadata_failure(self, mock_recv, mock_send):
        with (
            patch.object(self.thread, "_get_remote_socket") as mock_get_socket,
            patch.object(self.thread, "_return_remote_socket") as mock_return_socket,
        ):
            mock_socket = MagicMock(spec=zmq.Socket)  # type: ignore[attr-defined]
            mock_get_socket.return_value = mock_socket

            with self.assertRaises(Exception) as context:
                self.thread._get_remote_metadata("host1", 5555)

            self.assertEqual(str(context.exception), "Network error")
            mock_socket.close.assert_called_once()
            mock_return_socket.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.time.sleep")
    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_send")
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads.ensure_zmq_recv",
        side_effect=RuntimeError("timed out"),
    )
    def test_done_recv_closes_socket_without_retry(self, mock_recv, mock_send, mock_sleep):
        failed_socket = MagicMock(spec=zmq.Socket)  # type: ignore[attr-defined]
        with (
            patch.object(self.thread, "_get_remote_socket", return_value=failed_socket) as mock_get_socket,
            patch.object(self.thread, "_return_remote_socket") as mock_return_socket,
        ):
            self.thread._send_done_recv_signal("req1", "host1", 5555, {})

        mock_get_socket.assert_called_once_with("host1", 5555)
        mock_send.assert_called_once()
        mock_recv.assert_called_once()
        failed_socket.close.assert_called_once_with(linger=0)
        mock_return_socket.assert_not_called()
        mock_sleep.assert_not_called()


class TestMainThreadLoop(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock()
        self.ready_event = threading.Event()
        self.vllm_config = MockVllmConfig()
        self.kv_caches = make_mock_kv_caches()
        self.thread = KVCacheRecvingThread(
            tp_rank=0,
            tp_size=4,
            _prefill_pp_size=1,
            engine=self.engine,
            local_engine_id="local_engine",
            local_handshake_port=5555,
            side_channel_port=30000,
            local_kv_caches_base_addr=[[0x1000], [0x2000]],
            block_len_per_addr=[[1024], [2048]],
            block_stride_per_addr=[[1024], [2048]],
            ready_event=self.ready_event,
            vllm_config=self.vllm_config,
            kv_caches=self.kv_caches,
            prefill_pp_layer_partition=None,
        )
        self.thread.request_queue = queue.Queue()

    @patch.object(KVCacheRecvingThread, "_submit_request")
    def test_run_loop_normal(self, mock_submit):
        test_request = {
            "request_id": "req1",
            "remote_host": "localhost",
            "remote_handshake_port": 6666,
            "all_task_done": False,
        }

        self.thread.request_queue = MagicMock(spec=queue.Queue)
        self.thread.request_queue.get.side_effect = [test_request, None, SystemExit]
        # None is an ignored queue item, not a shutdown command. Drive the
        # loop synchronously and stop at a controlled boundary without a leak.
        with self.assertRaises(SystemExit):
            self.thread.run()
        self.assertTrue(self.thread.ready_event.is_set())
        mock_submit.assert_called_once_with(test_request)
        self.thread.request_queue.task_done.assert_called_once_with()


class MockVllmConfig:
    num_hash_lookahead_tokens = 0

    def __init__(self):
        self.model_config = MagicMock()
        # vLLM main reads attention_config.hisparse_config in the KV cache
        # config helpers; Ascend does not enable HiSparse.
        self.attention_config = types.SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None)
        self.parallel_config = MagicMock()
        self.cache_config = MagicMock()
        self.kv_transfer_config = MagicMock()
        self.scheduler_config = MagicMock(disable_hybrid_kv_cache_manager=True)
        self.speculative_config = None
        self.model_config.use_mla = False
        self.model_config.is_deepseek_mla = False
        self.model_config.hf_text_config = types.SimpleNamespace(
            num_key_value_heads=8,
            num_hidden_layers=32,
            head_dim=16,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            model_type="qwen2",
        )
        self.model_config.get_num_layers = MagicMock(return_value=32)
        self.parallel_config.tensor_parallel_size = 2
        self.parallel_config.data_parallel_rank = 0
        self.parallel_config.data_parallel_index = 0
        self.parallel_config.data_parallel_size = 1
        self.parallel_config.data_parallel_size_local = 1
        self.parallel_config.pipeline_parallel_size = 1
        self.parallel_config.data_parallel_rank_local = 0
        self.parallel_config.prefill_context_parallel_size = 1
        self.parallel_config.decode_context_parallel_size = 1
        self.model_config.get_num_layers_by_block_type = MagicMock(return_value=32)
        self.cache_config.block_size = 16
        self.kv_transfer_config.kv_port = 5000
        self.kv_transfer_config.kv_role = "kv_producer"
        self.kv_transfer_config.engine_id = "test_engine"
        self.kv_transfer_config.get_from_extra_config = MagicMock()
        self.kv_transfer_config.get_from_extra_config.side_effect = lambda k, d: {
            "prefill": {"tp_size": 2, "dp_size": 1, "pp_size": 1},
            "decode": {"tp_size": 2, "dp_size": 1, "pp_size": 1},
        }.get(k, d)
        self.additional_config = {}


class MockRequest:
    def __init__(self, request_id, prompt_token_ids=None, kv_transfer_params=None, status=None):
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids or [1, 2, 3, 4]
        self.kv_transfer_params = kv_transfer_params or {}
        self.status = status or "running"
        self.output_token_ids = [101, 102]
        self.num_prompt_tokens: int = len(self.prompt_token_ids)
        self._all_token_ids: list[int] = list(self.prompt_token_ids)
        self.max_tokens: int = 8
        self.prompt_embeds: torch.Tensor | None = None
        self.block_hashes: list = []

        self.truncate_block_hashes = MagicMock()


class MockKVCacheGroup:
    def __init__(self, layer_names=None, kv_cache_spec=None):
        self.layer_names = layer_names or ["model.layers.0.self_attn"]
        self.kv_cache_spec = kv_cache_spec or MagicMock()


class MockKVCacheConfig:
    hash_block_size = 16

    def __init__(self, kv_cache_groups=None, num_blocks=10):
        self.kv_cache_groups = kv_cache_groups or [MockKVCacheGroup()]
        self.num_blocks = num_blocks
        self.transfer_group_ids = tuple(range(len(self.kv_cache_groups)))


@pytest.fixture
def wire_transfer_contract(monkeypatch, request):
    """Real PD objects with a declared padded allocation and fake external I/O.

    Registration/thread startup is outside this contract. The fixture supplies
    its resolved allocation geometry; it does not replace routing, serialization,
    descriptor construction, completion tracking or error propagation.
    """
    module = sys.modules[MooncakeConnectorWorker.__module__]
    # The transfer threads live in pull/threads.py and read the TP world size there.
    thread_module = sys.modules[KVCacheSendingThread.__module__]
    config = MockVllmConfig()
    config.parallel_config.enable_fault_tolerance = False
    config.parallel_config.tensor_parallel_size = 1
    config.model_config.hf_text_config.num_key_value_heads = 1
    config.model_config.hf_text_config.num_hidden_layers = 1
    config.model_config.get_total_num_hidden_layers.return_value = 1
    config.model_config.get_total_num_kv_heads.return_value = 1
    config.kv_transfer_config.kv_role = "kv_consumer"
    config.kv_transfer_config.get_from_extra_config.side_effect = lambda key, default: {
        "prefill": {"tp_size": 1, "dp_size": 1},
        "decode": {"tp_size": 1, "dp_size": 1},
    }.get(key, default)
    engine = MagicMock()
    engine.get_rpc_port.return_value = 9090
    engine.batch_transfer_sync_read.return_value = 0
    monkeypatch.setattr(module.global_te, "get_transfer_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(module, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(module, "get_tp_group", lambda: types.SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(thread_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_decode_context_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_ascend_config", lambda: types.SimpleNamespace(enable_kv_nz=False))
    monkeypatch.setattr(
        pull_reformat,
        "get_ascend_config",
        lambda: types.SimpleNamespace(enable_kv_nz=False, enable_transpose_kv_cache_by_block=False),
    )
    # Constructor writes this setting; restore it after the case.
    monkeypatch.setenv("ASCEND_TRANSFER_TIMEOUT", "30")
    layer_name = "model.layers.0.self_attn"
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16)
    layer_names = [layer_name]
    local_addrs, remote_addrs = [[0x1000, 0x2000]], [[0x3000, 0x4000]]
    lengths, local_strides, remote_strides, scales = [[64, 64]], [[80, 80]], [[96, 96]], [[1, 1]]
    caches: dict[str, tuple[torch.Tensor, ...]] = {layer_name: (torch.empty(1), torch.empty(1))}
    if getattr(request, "param", None) == "split-kernels":
        # One manager group, two transfer groups, different kernel scales.
        # This is a fixed mixed-layout schema, not a real-model accuracy test.
        config.model_config.hf_text_config.num_hidden_layers = 2
        config.model_config.get_total_num_hidden_layers.return_value = 2
        second_layer = "model.layers.1.self_attn"
        layer_names.append(second_layer)
        spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={
                layer_name: spec,
                second_layer: MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16),
            },
        )
        local_addrs.append([0x5000])
        remote_addrs.append([0x6000])
        lengths.append([32])
        local_strides.append([48])
        remote_strides.append([64])
        scales.append([2])
        caches[second_layer] = (torch.empty(1),)
    cache_config = MockKVCacheConfig([KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)])
    worker = MooncakeConnectorWorker(config, "decode-engine", cache_config)
    worker.use_mla = worker.use_sparse = False
    worker.enable_sfa_dcp_replicated_indexer = module.enable_sfa_dcp_replicated_indexer(config)
    worker.kv_group2layeridx = worker._build_kv_group2layeridx()
    worker.block_size_scale = scales
    receiver = KVCacheRecvingThread(
        tp_rank=0,
        tp_size=1,
        _prefill_pp_size=1,
        engine=engine,
        local_engine_id="decode-engine",
        local_handshake_port=5000,
        side_channel_port=5000,
        local_kv_caches_base_addr=local_addrs,
        block_len_per_addr=lengths,
        block_stride_per_addr=local_strides,
        vllm_config=config,
        kv_caches=caches,
        kv_group2layeridx=worker.kv_group2layeridx,
        block_size_scale=worker.block_size_scale,
    )
    worker.kv_recv_thread = receiver
    peer = make_agent_metadata(
        engine_id="prefill-engine",
        kv_group2layeridx=worker.kv_group2layeridx,
        kv_caches_base_addr=remote_addrs,
        block_size_scale=scales,
        block_lens=lengths,
        block_strides=remote_strides,
        num_blocks=10,
    )
    socket = MagicMock()
    # Seed only the external socket pool: real acquisition, codec and ACK path
    # are retained without opening a port or starting the receiver/executor.
    receiver.remote_socket_pool.sockets[make_zmq_path("tcp", "127.0.0.1", 6000)].append(socket)
    try:
        yield worker, receiver, engine, socket, peer
    finally:
        receiver.executor.shutdown(wait=True)


@pytest.mark.parametrize("resubmit", [False, True])
@pytest.mark.parametrize("failure", ["submit", "future", "cancel"])
def test_receiver_dispatch_failure_keeps_pending_reads_pinned(wire_transfer_contract, monkeypatch, resubmit, failure):
    worker, receiver, _, _, _ = wire_transfer_contract
    error = RuntimeError("handler dispatch failed")
    pending: Future[None] = Future()
    first: Future[None] = Future()
    outcomes: list[Future[None] | RuntimeError] = [first] if resubmit else []
    outcomes.append(error if failure == "submit" else pending)
    submit = MagicMock(side_effect=outcomes)
    monkeypatch.setattr(receiver.executor, "submit", submit)
    monkeypatch.setattr(receiver, "_transfer_kv_cache_all_groups", MagicMock())
    notify = MagicMock()
    monkeypatch.setattr(receiver, "_send_done_recv_signal", notify)
    receiver.task_tracker.add_req_to_process("pending")

    # One request spans the fairness boundary. Only its last shard marks it
    # complete, and that is the shard whose peer handler cannot run.
    completed = MAX_REQUESTS_PER_PEER_HANDLER if resubmit else 0
    for index in range(completed + 1):
        receiver.add_request(
            "pending", "remote", ([1],), ([2],), [], "peer", "host", 6000, all_task_done=index == completed
        )
        receiver._submit_request(receiver.request_queue.get_nowait())
    if resubmit:
        receiver._handle_peer_requests(("host", 6000))
        first.set_result(None)
    if failure == "future":
        pending.set_exception(error)
    elif failure == "cancel":
        pending.cancel()

    assert submit.call_count == 1 + int(resubmit)
    assert notify.call_count == completed
    assert receiver.request_queue.unfinished_tasks == 1
    assert not receiver.get_and_clear_finished_requests()
    assert receiver._stop_event.is_set()
    with pytest.raises(RuntimeError, match="transfer thread failed") as exc:
        worker.get_transfer_results()
    assert exc.value.__cause__ is receiver.fatal_error
    if failure != "cancel":
        assert receiver.fatal_error is error


@pytest.mark.parametrize(
    "invalid_base", [False, True], ids=["valid-shared-target-and-draft", "reject-view-before-base"]
)
@MOONCAKE_STORAGE_REGISTRATION_FIX
def test_k3_registration_boundary_keeps_logical_metadata(wire_transfer_contract, monkeypatch, invalid_base):
    """UT integration: real group building and registration, only backend/startup faked.

    Fixed MLA + Mamba + draft schema captures K3 padding/aliasing mechanisms;
    this is not execution of the K3 model or the NPU allocator.
    """
    worker, _, _, _, _ = wire_transfer_contract
    module = sys.modules[MooncakeConnectorWorker.__module__]
    size = 4 * 1024 * 1024
    target, draft = make_exact_aligned_cpu_buffer(size), make_exact_aligned_cpu_buffer(size)
    if invalid_base:
        target = torch.frombuffer(target.numpy(), dtype=torch.uint8, offset=1)
    attention, state, mtp = "model.layers.0.self_attn", "model.layers.1.mamba", "model.mtp.0.self_attn"
    mla = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.uint8)
    mamba = MambaSpec(block_size=16, shapes=((16,), (16,)), dtypes=(torch.uint8, torch.uint8))
    worker.total_layers = 2
    worker.kv_cache_config.num_blocks = 2
    worker.kv_cache_config.kv_cache_groups = [
        KVCacheGroupSpec(layer_names=[attention], kv_cache_spec=mla),
        KVCacheGroupSpec(layer_names=[state], kv_cache_spec=mamba),
        KVCacheGroupSpec(layer_names=[mtp], kv_cache_spec=mla),
    ]
    worker._layer_specs = worker._build_layer_specs_from_kv_cache_config(worker.kv_cache_config)
    caches = {
        attention: target[128:160].view(2, 16),
        state: (target[256:288].view(2, 16), target[512:544].view(2, 16)),
        mtp: draft[2 * 1024 * 1024 + 64 : 2 * 1024 * 1024 + 96].view(2, 16),
    }
    backend = MagicMock()
    startup = MagicMock()

    def ready_receiver(*args, **kwargs):
        arguments = inspect.signature(KVCacheRecvingThread).bind(*args, **kwargs).arguments
        arguments["ready_event"].set()
        return startup

    monkeypatch.setattr(module.global_te, "register_buffer", backend)
    monkeypatch.setattr(module, "KVCacheRecvingThread", ready_receiver)
    if invalid_base:
        with pytest.raises(RuntimeError, match="Unable to recover an aligned KV cache allocation"):
            worker.register_kv_caches(caches)
        backend.assert_not_called()
        startup.start.assert_not_called()
        return

    worker.register_kv_caches(caches)
    backend.assert_called_once_with(
        [target.data_ptr(), draft.data_ptr()],
        [544, 2 * 1024 * 1024 + 96],
    )
    startup.start.assert_called_once()
    # Registration covers raw allocations; wire metadata must still address
    # each logical state/attention view rather than the rounded allocation base.
    assert worker.xfer_handshake_metadata.kv_caches_base_addr == [
        [target.data_ptr() + 128],
        [target.data_ptr() + 256, target.data_ptr() + 512],
        [draft.data_ptr() + 2 * 1024 * 1024 + 64],
    ]
    assert worker.xfer_handshake_metadata.block_strides == [[16], [16, 16], [16]]


@pytest.mark.parametrize("wire_transfer_contract", [None, "split-kernels"], indirect=True)
@pytest.mark.parametrize("local_blocks", [[], (), ([],)], ids=["empty-list", "empty-tuple", "empty-group"])
@pytest.mark.parametrize("tracked", [False, True], ids=["rejected", "admitted"])
def test_zero_token_receive_only_notifies_producer(wire_transfer_contract, local_blocks, tracked):
    """A discarded short remote hit must neither copy KV nor finish a receive."""
    worker, receiver, engine, socket, _ = wire_transfer_contract
    socket.recv.return_value = b"ACK"
    metadata = MooncakeConnectorMetadata()
    if tracked:
        metadata.reqs_in_batch.add("decode-request")
    metadata.add_new_req(
        "decode-request",
        local_blocks,
        0,
        {
            "remote_request_id": "prefill-request",
            "remote_engine_id": "prefill-engine",
            "remote_host": "127.0.0.1",
            "remote_port": 6000,
            "remote_block_ids": ([3],),
            "remote_block_size": worker.block_size,
            "num_prompt_blocks": 1,
        },
    )
    worker.start_load_kv(metadata)
    receive = receiver.request_queue.get_nowait()
    assert not receive["awaiting_kvs"]
    assert not any(receive["local_block_ids"])
    assert not any(receive["remote_block_ids"])
    receiver._handle_request(receive)

    engine.batch_transfer_sync_read.assert_not_called()
    messages = [msgspec.msgpack.decode(call.args[0]) for call in socket.send.call_args_list]
    assert messages == [[DONE_RECVING_MSG, "prefill-request", {}]]
    assert receiver.request_queue.unfinished_tasks == 0
    assert "decode-request" not in receiver.task_tracker.reqs_to_process
    assert worker.get_finished() == (set(), set())
    assert worker.get_block_ids_with_load_errors() == set()
    # Routing normalizes a copy; the scheduler's original metadata stays intact.
    assert metadata.requests["decode-request"].local_block_ids == local_blocks
    assert metadata.requests["decode-request"].remote_block_ids == ([3],)


def test_empty_local_shard_still_completes_an_awaited_receive(wire_transfer_contract):
    """An empty rank-local slice is distinct from a zero-token request."""
    worker, receiver, engine, socket, _ = wire_transfer_contract
    socket.recv.return_value = b"ACK"
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_in_batch.add("decode-request")
    metadata.add_new_req(
        "decode-request",
        ([],),
        worker.block_size,
        {
            "remote_request_id": "prefill-request",
            "remote_engine_id": "prefill-engine",
            "remote_host": "127.0.0.1",
            "remote_port": 6000,
            "remote_block_ids": ([3],),
            "remote_block_size": worker.block_size,
        },
    )
    worker.start_load_kv(metadata)
    receive = receiver.request_queue.get_nowait()
    assert receive["awaiting_kvs"]
    receiver._handle_request(receive)
    engine.batch_transfer_sync_read.assert_not_called()
    assert worker.get_finished() == (set(), {"decode-request"})


@pytest.mark.parametrize(
    "computed_tokens,local_blocks,remote_offsets",
    [(0, [1, 2], [288, 384]), (16, [1, 2], [384, 480])],
    ids=["no-prefix", "partial-prefix"],
)
def test_metadata_to_wire_descriptors_and_completion(
    wire_transfer_contract, computed_tokens, local_blocks, remote_offsets
):
    """UT-IT: prefix + padded P/D layout reaches the backend without bridging mocks."""
    worker, receiver, engine, socket, peer = wire_transfer_contract
    socket.recv.side_effect = [msgspec.msgpack.encode(peer), b"ACK"]
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_in_batch.add("decode-request")
    metadata.add_new_req(
        "decode-request",
        (local_blocks,),
        48 - computed_tokens,
        {
            "remote_request_id": "prefill-request",
            "remote_engine_id": "prefill-engine",
            "remote_host": "127.0.0.1",
            "remote_port": 6000,
            "remote_block_ids": ([3, 4, 5],),
            "remote_block_size": 16,
            "num_computed_tokens": computed_tokens,
        },
    )
    worker.start_load_kv(metadata)
    assert worker.get_finished() == (set(), set())
    receiver._handle_request(receiver.request_queue.get_nowait())
    assert receiver.request_queue.empty()
    # 64 bytes per K/V block, D stride 80, P stride 96. The padding
    # forbids coalescing even though the logical block ids are contiguous.
    engine.batch_transfer_sync_read.assert_called_once_with(
        "127.0.0.1:9090",
        [0x1000 + 80, 0x1000 + 160, 0x2000 + 80, 0x2000 + 160],
        [base + offset for base in (0x3000, 0x4000) for offset in remote_offsets],
        [64, 64, 64, 64],
    )
    messages = [msgspec.msgpack.decode(call.args[0]) for call in socket.send.call_args_list]
    assert messages == [[GET_META_MSG, ""], [DONE_RECVING_MSG, "prefill-request", {}]]
    assert worker.get_block_ids_with_load_errors() == set()
    assert worker.get_finished() == (set(), {"decode-request"})
    assert not receiver.task_tracker.reqs_to_process
    assert worker.get_finished() == (set(), set())


@pytest.mark.parametrize("failed_port", [6000, 6001], ids=["main", "idle"])
@pytest.mark.parametrize("failure", ["binary-ack", "connect", "invalid-path"])
def test_bad_done_notification_keeps_other_ports_and_requests_live(
    wire_transfer_contract, monkeypatch, failed_port, failure
):
    worker, receiver, engine, _, _ = wire_transfer_contract
    host = "127.0.0.1"
    ports = {port: {"host": host, "num": int(port == 6000)} for port in (6000, 6001, 6002)}
    attempted = []
    broken = MagicMock(spec=Socket)
    broken.recv.return_value = b"\xff"
    healthy = MagicMock(spec=Socket)
    healthy.recv.return_value = b"ACK"

    def connect(remote_host, port):
        attempted.append(port)
        if port == failed_port and attempted.count(port) == 1:
            if failure == "connect":
                raise ZMQError("connection failed")
            if failure == "invalid-path":
                raise ValueError("Invalid zmq path")
            return broken
        return healthy

    monkeypatch.setattr(receiver.remote_socket_pool, "get", connect)
    # Use the real future callback and peer queue without the device initializer.
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(receiver, "executor", executor)
        for req_id, awaiting in (("notify-only", False), ("next", True)):
            receiver.task_tracker.add_req_to_process(req_id)
            receiver.add_request(
                req_id,
                "p-" + req_id,
                ([],),
                ([],),
                [],
                "peer",
                host,
                6000,
                remote_port_send_num=ports if not awaiting else {},
                all_task_done=True,
                awaiting_kvs=awaiting,
            )
            receiver._submit_request(receiver.request_queue.get_nowait())

    assert receiver.fatal_error is None and not receiver._stop_event.is_set()
    assert attempted == [6001, 6002, 6000, 6000]
    assert receiver.request_queue.unfinished_tasks == 0
    assert not receiver.task_tracker.reqs_to_process
    assert worker.get_finished() == (set(), {"next"})
    engine.batch_transfer_sync_read.assert_not_called()
    if failure == "binary-ack":
        broken.close.assert_called_once_with(linger=0)
        assert broken not in receiver.remote_socket_pool.sockets[make_zmq_path("tcp", host, failed_port)]


@pytest.mark.parametrize(
    "done_ack,recover",
    [(b"ACK", False), (b"NOT-ACK", False), (b"ACK", True)],
    ids=["cleanup-succeeds", "cleanup-also-fails", "refresh-endpoint"],
)
def test_wire_transfer_failure_does_not_poison_next_request(wire_transfer_contract, monkeypatch, done_ack, recover):
    """UT-IT: retain first-failure evidence even if DONE cleanup also fails.

    D completion means local cleanup, not successful transfer or proven P-side
    release. A failed DONE is not allowed to erase the original transfer error.
    """
    worker, receiver, engine, _, peer = wire_transfer_contract
    module = sys.modules[MooncakeConnectorWorker.__module__]
    socket = MagicMock(spec=Socket)
    receiver.vllm_config.parallel_config.enable_fault_tolerance = recover
    responses = [msgspec.msgpack.encode(peer), done_ack]
    if recover:
        peer.te_rpc_port = 9091
        responses.append(msgspec.msgpack.encode(peer))
    socket.recv.side_effect = [*responses, b"ACK"]
    socket_pool = receiver.remote_socket_pool.sockets[make_zmq_path("tcp", "127.0.0.1", 6000)]
    socket_pool.clear()
    socket_pool.append(socket)
    used_sockets = [socket]
    failures: list[tuple[str, str | None, Exception, types.TracebackType | None]] = []

    def record_transfer_error(message, request_id, error):
        failures.append(("transfer", request_id, error, sys.exc_info()[2]))

    def record_cleanup_error(message, request_id, host, port, error):
        failures.append(("cleanup", request_id, error, sys.exc_info()[2]))

    # Observe logging at its output boundary, not the transfer/cleanup helpers.
    monkeypatch.setattr(module.logger, "exception", record_transfer_error)
    monkeypatch.setattr(module.logger, "warning", record_cleanup_error)
    engine.batch_transfer_sync_read.side_effect = [-1, 0]
    for request_id, block_id, expected_errors in [("a", 1, {1}), ("b", 2, set())]:
        if request_id == "b" and done_ack != b"ACK":
            socket.close.assert_called_once_with(linger=0)
            assert not socket_pool  # The failed connection must not be reused.
            replacement = MagicMock(spec=Socket)
            replacement.recv.return_value = b"ACK"
            socket_pool.append(replacement)
            used_sockets.append(replacement)
        metadata = MooncakeConnectorMetadata()
        metadata.reqs_in_batch.add(request_id)
        metadata.add_new_req(
            request_id,
            ([block_id],),
            16,
            {
                "remote_request_id": "prefill-" + request_id,
                "remote_engine_id": "prefill-engine",
                "remote_host": "127.0.0.1",
                "remote_port": 6000,
                "remote_block_ids": ([3],),
                "remote_block_size": 16,
            },
        )
        worker.start_load_kv(metadata)
        assert worker.get_finished() == (set(), set())
        receiver._handle_request(receiver.request_queue.get_nowait())
        # Completion permits cleanup; it does NOT mean the transfer succeeded.
        assert worker.get_block_ids_with_load_errors() == expected_errors
        assert worker.get_block_ids_with_load_errors() == set()
        assert worker.get_finished() == (set(), {request_id})
        assert worker.get_finished() == (set(), set())
        assert receiver.request_queue.unfinished_tasks == 0
    assert [call.args[0] for call in engine.batch_transfer_sync_read.call_args_list] == [
        "127.0.0.1:9090",
        "127.0.0.1:9091" if recover else "127.0.0.1:9090",
    ]
    expected = [[GET_META_MSG, ""], [DONE_RECVING_MSG, "prefill-a", {}]]
    if recover:
        expected.append([GET_META_MSG, ""])
    expected.append([DONE_RECVING_MSG, "prefill-b", {}])
    assert [
        msgspec.msgpack.decode(call.args[0]) for sock in used_sockets for call in sock.send.call_args_list
    ] == expected
    assert failures[0][:2] == ("transfer", "prefill-a")
    assert isinstance(failures[0][2], RuntimeError)
    assert str(failures[0][2]) == "Mooncake transfer failed, ret: -1"
    assert failures[0][3] is not None
    assert [failure[0] for failure in failures] == (["transfer"] if done_ack == b"ACK" else ["transfer", "cleanup"])
    if done_ack != b"ACK":
        assert failures[1][1] == "prefill-a"
        assert "NOT-ACK" in str(failures[1][2])
        assert failures[1][3] is not None
    else:
        socket.close.assert_not_called()


@pytest.mark.parametrize("wire_transfer_contract", ["split-kernels"], indirect=True)
@pytest.mark.parametrize(
    "computed_tokens,full_offsets,mla_offsets",
    [(0, [288, 384], [384, 448, 512, 576]), (16, [384, 480], [512, 576, 640, 704])],
    ids=["no-prefix", "partial-prefix"],
)
def test_one_cache_group_reaches_distinct_transfer_descriptors(
    wire_transfer_contract, computed_tokens, full_offsets, mla_offsets
):
    """UT-IT / HIST-003 mechanism: cache ids must not index transfer groups.

    Both layers consume manager group 0. Full attention uses scale 1; MLA
    uses scale 2. Retaining only the last group's block ids corrupts the first
    layer; indexing manager ids by transfer group fails on the second layer.
    """
    worker, receiver, engine, socket, peer = wire_transfer_contract
    socket.recv.side_effect = [msgspec.msgpack.encode(peer), b"ACK"]
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_in_batch.add("decode-request")
    metadata.add_new_req(
        "decode-request",
        ([1, 2],),
        32,
        {
            "remote_request_id": "prefill-request",
            "remote_engine_id": "prefill-engine",
            "remote_host": "127.0.0.1",
            "remote_port": 6000,
            "remote_block_ids": ([3, 4, 5],),
            "remote_block_size": 16,
            "num_computed_tokens": computed_tokens,
        },
    )
    worker.start_load_kv(metadata)
    assert worker.get_finished() == (set(), set())
    receiver._handle_request(receiver.request_queue.get_nowait())
    engine.batch_transfer_sync_read.assert_called_once_with(
        "127.0.0.1:9090",
        [0x1000 + 80, 0x1000 + 160, 0x2000 + 80, 0x2000 + 160]
        + [0x5000 + 96, 0x5000 + 144, 0x5000 + 192, 0x5000 + 240],
        [base + offset for base in (0x3000, 0x4000) for offset in full_offsets]
        + [0x6000 + offset for offset in mla_offsets],
        [64, 64, 64, 64, 32, 32, 32, 32],
    )
    assert worker.get_block_ids_with_load_errors() == set()
    assert worker.get_finished() == (set(), {"decode-request"})
    assert worker.get_finished() == (set(), set())


@pytest.mark.parametrize("invalid_peer", ["invalid-msgpack", "conflicting-engine"])
def test_invalid_wire_metadata_never_submits_a_transfer(wire_transfer_contract, invalid_peer):
    """UT-IT: handshake failure is reported before backend I/O, with P cleanup."""
    worker, receiver, engine, socket, peer = wire_transfer_contract
    if invalid_peer == "conflicting-engine":
        peer.engine_id = "decode-engine"
        payload = msgspec.msgpack.encode(peer)
    else:
        payload = b"\xc1"  # Reserved MessagePack byte, not a fabricated decoder exception.
    socket.recv.side_effect = [payload, b"ACK"]
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_in_batch.add("decode-request")
    metadata.add_new_req(
        "decode-request",
        ([1],),
        16,
        {
            "remote_request_id": "prefill-request",
            "remote_engine_id": "prefill-engine",
            "remote_host": "127.0.0.1",
            "remote_port": 6000,
            "remote_block_ids": ([3],),
            "remote_block_size": 16,
        },
    )
    worker.start_load_kv(metadata)
    receiver._handle_request(receiver.request_queue.get_nowait())
    engine.batch_transfer_sync_read.assert_not_called()
    assert worker.get_block_ids_with_load_errors() == {1}
    assert worker.get_finished() == (set(), {"decode-request"})
    assert worker.get_finished() == (set(), set())
    assert [msgspec.msgpack.decode(call.args[0]) for call in socket.send.call_args_list] == [
        [GET_META_MSG, ""],
        [DONE_RECVING_MSG, "prefill-request", {}],
    ]


@pytest.mark.parametrize("request_ids", [(), ("a",), ("a", "b", "c")], ids=["empty", "single", "multiple"])
def test_tracker_publishes_completed_requests_once(request_ids):
    """Completion is observed through the public drain API, never seeded state."""
    tracker = KVCacheTaskTracker()
    for req_id in request_ids:
        tracker.add_req_to_process(req_id)
    assert tracker.get_and_clear_finished_requests() == set()
    for req_id in request_ids:
        tracker.update_done_task_count(req_id)
        tracker.update_done_task_count(req_id)
    assert tracker.get_and_clear_finished_requests() == set(request_ids)
    for req_id in request_ids:
        tracker.update_done_task_count(req_id)
        tracker.add_delayed_request(req_id, 0)
    assert tracker.get_and_clear_finished_requests() == set()


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_worker_role_drains_only_its_completion_and_error_channel(role):
    """UT-F: route completion/errors by role, without draining the other side.

    This isolates the worker polling contract, not thread startup or transport.
    """
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.kv_role = role
    worker.tp_rank = 0
    sender = MagicMock(spec=KVCacheSendingThread)
    receiver = MagicMock(spec=KVCacheRecvingThread)
    worker.kv_send_thread = sender
    worker.kv_recv_thread = receiver
    sender.get_and_clear_finished_requests.side_effect = [{"sent"}, set()]
    receiver.get_and_clear_finished_requests.side_effect = [{"received"}, set()]
    receiver.get_and_clear_failed_recv_requests.side_effect = [{"received"}, set()]
    receiver.get_and_clear_invalid_block_ids.side_effect = [{7}, set()]

    results = worker.get_transfer_results()
    assert (results.finished_sending, results.finished_recving) == (
        ({"sent"}, set()) if role == "kv_producer" else (set(), {"received"})
    )
    assert results.failed_recving == (set() if role == "kv_producer" else {"received"})
    assert worker.get_finished() == (set(), set())
    assert worker.get_block_ids_with_load_errors() == (set() if role == "kv_producer" else {7})
    assert worker.get_block_ids_with_load_errors() == set()
    if role == "kv_producer":
        receiver.get_and_clear_finished_requests.assert_not_called()
        receiver.get_and_clear_failed_recv_requests.assert_not_called()
        receiver.get_and_clear_invalid_block_ids.assert_not_called()
    else:
        sender.get_and_clear_finished_requests.assert_not_called()
        assert [call.args[0] for call in receiver.get_and_clear_failed_recv_requests.call_args_list] == [
            {"received"},
            set(),
        ]


def test_tracker_completion_is_consumed_by_only_one_reader():
    """Keep the lock's concurrency contract without asserting its implementation."""
    from concurrent.futures import ThreadPoolExecutor

    tracker = KVCacheTaskTracker()
    for req_id in ("a", "b"):
        tracker.add_req_to_process(req_id)
        tracker.update_done_task_count(req_id)
    barrier = threading.Barrier(3)

    def drain():
        barrier.wait(timeout=5)
        return tracker.get_and_clear_finished_requests()

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(drain) for _ in range(3)]
        results = [future.result(timeout=5) for future in futures]
    assert [result for result in results if result] == [{"a", "b"}]
    assert tracker.get_and_clear_finished_requests() == set()


@pytest.mark.parametrize("elapsed,expired", [(9.999, False), (10.0, False), (10.001, True)])
def test_tracker_timeout_boundary(elapsed, expired):
    tracker = KVCacheTaskTracker()
    tracker.add_req_to_process("a")
    tracker.add_delayed_request("a", 100)
    module = sys.modules[KVCacheTaskTracker.__module__]
    with (
        patch.object(module.time, "time", return_value=100 + elapsed),
        patch.object(module.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 10),
    ):
        assert tracker.get_and_clear_finished_requests() == ({"a"} if expired else set())


def test_tracker_late_events_do_not_republish_or_pollute_next_request():
    """HIST-008/015/022: expire A, late A events, then finish B normally."""
    tracker = KVCacheTaskTracker()
    module = sys.modules[KVCacheTaskTracker.__module__]
    with (
        patch.object(module.time, "time", return_value=111) as clock,
        patch.object(module.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 10),
    ):
        tracker.add_req_to_process("a")
        tracker.add_delayed_request("a", 100)
        tracker.add_req_to_process("b")
        tracker.add_delayed_request("b", 110)
        assert tracker.get_and_clear_finished_requests() == {"a"}
        tracker.update_done_task_count("a")
        tracker.add_delayed_request("a", 111)
        tracker.update_done_task_count("unknown")
        tracker.add_delayed_request("unknown", 0)
        assert tracker.get_and_clear_finished_requests() == set()
        tracker.update_done_task_count("b")
        assert tracker.get_and_clear_finished_requests() == {"b"}
        clock.return_value = 200
        assert tracker.get_and_clear_finished_requests() == set()


def test_tracker_no_transfer_request_completes_without_peer_done():
    tracker = KVCacheTaskTracker()
    tracker.add_req_to_process("empty")
    tracker.add_not_transfer_request("empty")
    assert tracker.get_and_clear_finished_requests() == {"empty"}
    tracker.update_done_task_count("empty")
    assert tracker.get_and_clear_finished_requests() == set()


class TestMooncakeConnectorMetadata(unittest.TestCase):
    def test_missing_required_field_does_not_publish_partial_request(self):
        params = {
            "remote_block_ids": ([4, 5],),
            "remote_engine_id": "producer",
            "remote_request_id": "producer-request",
            "remote_host": "127.0.0.1",
            "remote_port": 5000,
        }
        for missing in params:
            with self.subTest(missing=missing):
                meta = MooncakeConnectorMetadata()
                meta.add_new_req("healthy", ([1, 2],), 32, params)
                invalid = {key: value for key, value in params.items() if key != missing}
                with self.assertRaises(KeyError) as error:
                    meta.add_new_req("invalid", ([3, 4],), 32, invalid)
                self.assertEqual(error.exception.args, (missing,))
                self.assertEqual(set(meta.requests), {"healthy"})
                self.assertEqual(meta.requests["healthy"].remote_request_id, "producer-request")

    def test_grouped_metadata_preserves_prefix_and_topology_contract(self):
        # Schema samples, not a Cartesian product of model names.
        for pcp, dcp, ptp, prefix in ((1, 1, 2, 0), (2, 1, 4, 16), (1, 2, 4, 32)):
            with self.subTest(pcp=pcp, dcp=dcp, ptp=ptp, prefix=prefix):
                meta = MooncakeConnectorMetadata()
                meta.add_new_req(
                    "decode-request",
                    ([11, 12], [21]),
                    32,
                    {
                        "remote_block_ids": ([1, 2, 3], [7]),
                        "remote_engine_id": "producer",
                        "remote_request_id": "prefill-request",
                        "remote_host": "127.0.0.1",
                        "remote_port": 5000,
                        "remote_pcp_size": pcp,
                        "remote_dcp_size": dcp,
                        "remote_ptp_size": ptp,
                        "num_computed_tokens": prefix,
                        "num_prompt_blocks": 3,
                        "remote_block_size": 16,
                    },
                    local_full_block_ids=([10, 11, 12], [21]),
                )
                request = meta.requests["decode-request"]
                self.assertEqual(request.local_block_ids, ([11, 12], [21]))
                self.assertEqual(request.remote_block_ids, ([1, 2, 3], [7]))
                self.assertEqual(request.local_full_block_ids, ([10, 11, 12], [21]))
                self.assertEqual(request.num_computed_tokens, prefix)
                self.assertEqual(request.num_external_tokens, 32)
                self.assertEqual(request.remote_request_id, "prefill-request")
                self.assertEqual(
                    (request.remote_pcp_size, request.remote_dcp_size, request.remote_ptp_size), (pcp, dcp, ptp)
                )
                self.assertEqual(request.remote_block_size, 16)

    def test_add_new_req(self):
        meta = MooncakeConnectorMetadata()
        self.assertEqual(len(meta.requests), 0)
        self.assertEqual(len(meta.requests_to_send), 0)

        meta.add_new_req(
            request_id="req1",
            local_block_ids=[1, 2, 3],
            local_full_block_ids=[0, 1, 2, 3],
            num_external_tokens=48,
            kv_transfer_params={
                "remote_block_ids": [4, 5, 6],
                "remote_engine_id": "remote_engine",
                "remote_request_id": "remote_req1",
                "remote_host": "localhost",
                "remote_port": 5000,
                "remote_pcp_size": 1,
                "remote_dcp_size": 1,
                "remote_ptp_size": 2,
            },
        )

        self.assertEqual(len(meta.requests), 1)
        req_meta = meta.requests["req1"]
        self.assertIsInstance(req_meta, ReqMeta)
        self.assertEqual(req_meta.local_block_ids, [1, 2, 3])
        self.assertEqual(req_meta.local_full_block_ids, [0, 1, 2, 3])
        self.assertEqual(req_meta.remote_block_ids, [4, 5, 6])
        self.assertEqual(req_meta.remote_engine_id, "remote_engine")
        self.assertEqual(req_meta.remote_host, "localhost")
        self.assertEqual(req_meta.remote_port, 5000)
        self.assertEqual(req_meta.remote_ptp_size, 2)


class TestMooncakeConnectorSchedulerMatchedTokens(unittest.TestCase):
    def setUp(self):
        config = MockVllmConfig()
        self.p1 = patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.init_ascend_config", new=MagicMock()
        )
        self.p2 = patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.get_ascend_config",
            new=MagicMock(return_value=MagicMock()),
        )
        self.p1.start()
        self.p2.start()
        self.addCleanup(self.p1.stop)
        self.addCleanup(self.p2.stop)
        self.scheduler = MooncakeConnectorScheduler(config, "test_engine", MockKVCacheConfig())

    def test_get_num_new_matched_tokens(self):
        request = MockRequest("req1")
        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(tokens, 0)
        self.assertFalse(async_flag)

        request.kv_transfer_params = {"do_remote_prefill": True}
        tokens, async_flag = self.scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(tokens, 4)
        self.assertTrue(async_flag)
        self.assertEqual(request.kv_transfer_params["num_computed_tokens"], 0)

    def make_prefix_request(self, num_tokens, params, use_embeds=False):
        request = MockRequest("prefill", prompt_token_ids=list(range(num_tokens)))
        request.kv_transfer_params = params
        request.num_prompt_tokens = num_tokens
        request._all_token_ids = list(range(num_tokens))
        request.max_tokens = 8
        if use_embeds:
            request.prompt_token_ids = None
            request.prompt_embeds = torch.zeros(num_tokens, 4)
        return request

    def test_truncation_precedes_prefix_lookup(self):
        self.scheduler.need_truncate = True
        connector = MooncakeConnector.__new__(MooncakeConnector)
        connector.connector_scheduler = self.scheduler
        for num_tokens in (512, 513, 514):
            for use_embeds in (False, True):
                with self.subTest(num_tokens=num_tokens, use_embeds=use_embeds):
                    request = self.make_prefix_request(num_tokens, {"do_remote_decode": True}, use_embeds)

                    # Scheduler.add_request calls this facade before prefix lookup.
                    connector.on_new_request(request)
                    self.assertEqual(request.num_prompt_tokens, num_tokens - 1)
                    self.assertEqual(len(request._all_token_ids), num_tokens - 1)
                    if use_embeds:
                        self.assertEqual(request.prompt_embeds.shape[0], num_tokens - 1)
                    else:
                        self.assertEqual(request.prompt_token_ids, list(range(num_tokens - 1)))
                    self.assertEqual(request.max_tokens, 1)
                    self.assertTrue(request.kv_transfer_params["_p_side_truncated"])

                    # Model a full-block cache hit before the final prompt token.
                    local_hit = ((request.num_prompt_tokens - 1) // 128) * 128
                    self.assertEqual(local_hit, {512: 384, 513: 384, 514: 512}[num_tokens])
                    self.assertEqual(connector.get_num_new_matched_tokens(request, local_hit), (0, False))
                    self.assertGreater(request.num_prompt_tokens - local_hit, 0)

                    # Reentry/preemption must not remove another token.
                    connector.on_new_request(request)
                    self.assertEqual(connector.get_num_new_matched_tokens(request, local_hit), (0, False))
                    self.assertEqual(request.num_prompt_tokens, num_tokens - 1)

    def test_non_producer_requests_are_not_truncated(self):
        self.scheduler.need_truncate = True
        for params in (None, {}, {"do_remote_prefill": True}, {"do_remote_decode": False}):
            with self.subTest(params=params):
                request = self.make_prefix_request(513, params)
                self.scheduler.on_new_request(request)
                self.assertEqual(request.num_prompt_tokens, 513)
                self.assertEqual(len(request._all_token_ids), 513)
                self.assertEqual(request.max_tokens, 8)
                if params and params.get("do_remote_prefill"):
                    self.assertEqual(self.scheduler.get_num_new_matched_tokens(request, 128), (384, True))
                    self.assertEqual(request.num_prompt_tokens, 513)

    def test_truncation_guards(self):
        for need_truncate, num_tokens in ((False, 513), (True, 1)):
            with self.subTest(need_truncate=need_truncate, num_tokens=num_tokens):
                self.scheduler.need_truncate = need_truncate
                request = self.make_prefix_request(num_tokens, {"do_remote_decode": True})
                self.scheduler.on_new_request(request)
                self.assertEqual(request.num_prompt_tokens, num_tokens)
                self.assertEqual(request.max_tokens, 8)
                self.assertNotIn("_p_side_truncated", request.kv_transfer_params)

    def test_matched_token_query_does_not_change_prompt_length(self):
        self.scheduler.need_truncate = True
        request = self.make_prefix_request(513, {"do_remote_decode": True})
        # Protect against reintroducing the late mutation, after a 512-token hit.
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(request, 512), (0, False))
        self.assertEqual(request.num_prompt_tokens, 513)
        self.assertEqual(len(request._all_token_ids), 513)

    def test_build_connector_meta(self):
        request = MockRequest("req1")
        self.scheduler._reqs_need_recv["req1"] = (request, [4, 5, 6], [0, 4, 5, 6], 48)
        request.kv_transfer_params = {
            "remote_block_ids": [1, 2, 3],
            "remote_engine_id": "remote",
            "remote_request_id": "remote_req1",
            "remote_host": "localhost",
            "remote_port": 5000,
            "remote_pcp_size": 1,
            "remote_dcp_size": 1,
            "num_computed_tokens": 16,
        }

        meta = self.scheduler.build_connector_meta(MagicMock())
        self.assertIsInstance(meta, MooncakeConnectorMetadata)
        self.assertEqual(len(meta.requests), 1)
        self.assertEqual(meta.requests["req1"].local_block_ids, [4, 5, 6])
        self.assertEqual(meta.requests["req1"].local_full_block_ids, [0, 4, 5, 6])
        self.assertEqual(meta.requests["req1"].remote_block_ids, [1, 2, 3])
        self.assertEqual(meta.requests["req1"].num_computed_tokens, 16)
        self.assertEqual(len(self.scheduler._reqs_need_recv), 0)


class TestHelperFunctions(unittest.TestCase):
    def test_kv_cache_normalization_keeps_existing_state_and_kv_layouts(self):
        # A leading size of two alone does not identify a combined K/V cache.
        single_caches = [torch.empty(2, 4, 1, 2), torch.empty(2, 3, 5), torch.empty(2, 8)]
        for cache in single_caches:
            views = MooncakeConnectorWorker._as_kv_cache_tuple(cache)
            self.assertEqual(len(views), 1)
            self.assertIs(views[0], cache)
        for caches in (single_caches[:2], tuple(single_caches[:2])):
            views = MooncakeConnectorWorker._as_kv_cache_tuple(caches)
            self.assertEqual(len(views), 2)
            for view, cache in zip(views, caches):
                self.assertIs(view, cache)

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

    def test_group_concurrent_contiguous_uses_stride_for_memory_contiguity(self):
        src: list[int] = [1, 2]
        dst: list[int] = [10, 11]

        src_groups, dst_groups = group_concurrent_contiguous(
            src,
            dst,
            src_block_stride=4096,
            dst_block_stride=2048,
            block_len=1024,
        )

        self.assertEqual(src_groups, [[1], [2]])
        self.assertEqual(dst_groups, [[10], [11]])

    def test_split_if_not_byte_contiguous_fast_path(self):
        src_groups = [[1, 2]]
        dst_groups = [[10, 11]]

        src_result, dst_result = split_if_not_byte_contiguous(
            src_groups,
            dst_groups,
            src_block_stride=1024,
            dst_block_stride=1024,
            block_len=1024,
        )

        self.assertIs(src_result, src_groups)
        self.assertIs(dst_result, dst_groups)

    def test_string_to_int64_hash(self):
        hash1 = string_to_int64_hash("test_string")
        hash2 = string_to_int64_hash("test_string")
        self.assertEqual(hash1, hash2)

        hash3 = string_to_int64_hash("different_string")
        self.assertNotEqual(hash1, hash3)


@pytest.mark.parametrize("role", [None, "invalid", "producer"])
def test_upstream_configuration_rejects_missing_or_invalid_role(role):
    with pytest.raises(ValueError, match="kv_role"):
        KVTransferConfig(kv_connector="MooncakeConnectorV1", kv_role=role)


class TestMooncakeConnectorForScheduler(unittest.TestCase):
    def test_scheduler_role(self):
        config = MockVllmConfig()
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.init_ascend_config"),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.get_ascend_config",
                return_value=MagicMock(),
            ),
        ):
            connector = MooncakeConnector(config, KVConnectorRole.SCHEDULER, MockKVCacheConfig())
        self.assertIsNotNone(connector.connector_scheduler)
        self.assertIsNone(connector.connector_worker)

    def test_scheduler_tracks_kv_cache_config_for_loaded_groups(self):
        config = MockVllmConfig()
        kv_cache_config = MockKVCacheConfig()
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.init_ascend_config"),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.get_ascend_config",
                return_value=MagicMock(),
            ),
        ):
            connector = MooncakeConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        # vLLM main's scheduler calls get_loaded_kv_cache_group_ids(request);
        # the base tracks _kv_cache_config only when super().__init__ runs.
        assert connector.get_loaded_kv_cache_group_ids(MockRequest("req1")) == kv_cache_config.transfer_group_ids


class MockKVCacheBlocks:
    def get_unhashed_block_ids(self):
        return [4, 5, 6]

    def get_unhashed_block_ids_all_groups(self):
        return ([4, 5, 6],)

    def get_block_ids(self):
        return ([1, 2, 4, 5, 6],)


class MockSchedulerOutput:
    pass


class MockForwardContext:
    pass


class TestMooncakeConnector(unittest.TestCase):
    def setUp(self):
        self.config = MockVllmConfig()
        visible_devices = patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0,1"})
        visible_devices.start()
        self.addCleanup(visible_devices.stop)

    @patch.object(MooncakeConnectorScheduler, "request_finished")
    def test_request_finished_normalizes_blocks_to_group_tuple(self, mock_method):
        """The facade hands the scheduler block IDs as a tuple of per-group tuples."""
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.init_ascend_config"),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.get_ascend_config",
                return_value=MagicMock(),
            ),
        ):
            connector = MooncakeConnector(self.config, KVConnectorRole.SCHEDULER, MockKVCacheConfig())
        request = MockRequest("req1")
        connector.request_finished(request, [1, 2, 3])
        mock_method.assert_called_once_with(request, ([1, 2, 3],))


class TestMooncakeConnectorScheduler(unittest.TestCase):
    def setUp(self):
        self.config = MockVllmConfig()
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.init_ascend_config"),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.scheduler.get_ascend_config",
                return_value=MagicMock(),
            ),
        ):
            self.scheduler = MooncakeConnectorScheduler(self.config, "test_engine", MockKVCacheConfig())

    def _make_remote_decode_request(self, prompt_len: int, request_id: str = "req1"):
        return MockRequest(
            request_id,
            prompt_token_ids=list(range(prompt_len)),
            kv_transfer_params={"do_remote_decode": True},
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
        )

    def test_update_state_after_alloc_no_remote_prefill(self):
        request = MockRequest("req1")
        blocks = MagicMock()
        self.scheduler.update_state_after_alloc(request, blocks, 0)
        self.assertEqual(len(self.scheduler._reqs_need_recv), 0)

    def test_update_state_after_alloc_with_remote_prefill(self):
        request = MockRequest(
            "req1",
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": [1, 2, 3],
                "remote_engine_id": "remote",
                "remote_request_id": "remote_req1",
                "remote_host": "localhost",
                "remote_port": 5000,
            },
        )
        blocks = MockKVCacheBlocks()
        self.scheduler.update_state_after_alloc(request, blocks, 3)
        self.assertEqual(len(self.scheduler._reqs_need_recv), 1)
        self.assertEqual(self.scheduler._reqs_need_recv["req1"][0], request)
        self.assertEqual(self.scheduler._reqs_need_recv["req1"][1], ([4, 5, 6],))
        self.assertEqual(self.scheduler._reqs_need_recv["req1"][2], ([1, 2, 4, 5, 6],))

    def test_request_finished_no_remote_decode(self):
        request = MockRequest("req1")
        delay_free, params = self.scheduler.request_finished(request, [1, 2, 3])
        self.assertFalse(delay_free)
        self.assertIsNone(params)

    @staticmethod
    def _make_producer_worker():
        sender = make_pull_sender()
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.kv_send_thread = sender
        worker.kv_recv_thread = None
        worker.kv_role = "kv_producer"
        worker.tp_rank = 0
        worker.dcp_size = 2
        return worker, sender.task_tracker

    def test_aborted_producer_is_retired_without_reporting_completion(self):
        for dispatched in (False, True):
            with self.subTest(dispatched=dispatched):
                worker, tracker = self._make_producer_worker()
                request = self._make_remote_decode_request(16)
                self.scheduler.update_state_after_alloc(request, MockKVCacheBlocks(), 0)
                if dispatched:
                    worker.start_load_kv(self.scheduler.build_connector_meta(MockSchedulerOutput()))
                    self.assertEqual(tracker.reqs_to_process, {request.request_id})
                    worker.kv_send_thread._record_completion(request.request_id, {5555: {"num": 2, "host": "prefill"}})

                request.status = RequestStatus.FINISHED_ABORTED
                self.assertEqual(self.scheduler.request_finished(request, ([10],)), (False, None))
                metadata = self.scheduler.build_connector_meta(MockSchedulerOutput())
                self.assertFalse(metadata.reqs_in_batch)
                worker.start_load_kv(metadata)
                self.assertFalse(tracker.reqs_to_process)
                self.assertFalse(tracker.delayed_free_requests)
                self.assertFalse(worker.kv_send_thread.port_send_num)
                self.assertEqual(worker.get_finished(), (set(), set()))
                self.assertFalse(self.scheduler.build_connector_meta(MockSchedulerOutput()).discarded_sends)

    def test_empty_producer_handoff_keeps_last_token_and_other_pending_transfers(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(tokens_per_block=16, blocks_per_window=2, is_state_group=False)
        ]
        worker, tracker = self._make_producer_worker()
        waiting = self._make_remote_decode_request(16, "waiting")
        completed = self._make_remote_decode_request(16, "completed")
        empty_cases = [(), ([],), ([0],)]
        empty_requests = [self._make_remote_decode_request(16, f"empty-{i}") for i in range(len(empty_cases))]
        for request in [waiting, completed, *empty_requests]:
            self.scheduler.update_state_after_alloc(request, MockKVCacheBlocks(), 0)
        worker.start_load_kv(self.scheduler.build_connector_meta(MockSchedulerOutput()))

        self.assertTrue(self.scheduler.request_finished(waiting, ([10],))[0])
        self.assertTrue(self.scheduler.request_finished(completed, ([11],))[0])
        worker.kv_send_thread._record_completion(completed.request_id, {})
        for request, block_ids in zip(empty_requests, empty_cases):
            delay_free, params = self.scheduler.request_finished(request, block_ids)
            self.assertFalse(delay_free)
            assert params is not None
            self.assertEqual(params["last_token_id"], request.output_token_ids[-1])
            self.assertFalse(any(params["remote_block_ids"]))
            # A rejected decode can send DONE before P gets the discard.
            worker.kv_send_thread._record_completion(request.request_id, {})
        worker.start_load_kv(self.scheduler.build_connector_meta(MockSchedulerOutput()))
        self.assertEqual(tracker.reqs_to_process, {"waiting"})
        self.assertEqual(set(tracker.delayed_free_requests), {"waiting"})
        self.assertEqual(worker.get_finished(), ({"completed"}, set()))
        tracker.update_done_task_count("waiting")
        self.assertEqual(worker.get_finished(), ({"waiting"}, set()))

    def test_request_finished_rejected_remote_prefill_enqueues_empty_recv(self):
        request = MockRequest(
            "req1",
            kv_transfer_params={
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_block_ids": ([1, 2, 3],),
                "remote_engine_id": "remote",
                "remote_request_id": "remote_req1",
                "remote_host": "localhost",
                "remote_port": 5000,
            },
            status=RequestStatus.FINISHED_ABORTED,
        )

        delay_free, params = self.scheduler.request_finished(request, ([],))

        self.assertFalse(delay_free)
        self.assertIsNone(params)
        self.assertFalse(request.kv_transfer_params["do_remote_prefill"])
        self.assertEqual(self.scheduler._reqs_need_recv["req1"], (request, ([],), ([],), 0))

        metadata = self.scheduler.build_connector_meta(MockSchedulerOutput())
        self.assertEqual(metadata.requests["req1"].local_block_ids, ([],))
        self.assertEqual(metadata.requests["req1"].num_external_tokens, 0)
        self.assertEqual(metadata.requests["req1"].remote_request_id, "remote_req1")

    def test_request_finished_aborted_after_alloc_replaces_pending_recv(self):
        request = MockRequest(
            "req1",
            kv_transfer_params={
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_block_ids": ([1, 2, 3],),
                "remote_engine_id": "remote",
                "remote_request_id": "remote_req1",
                "remote_host": "localhost",
                "remote_port": 5000,
            },
            status=RequestStatus.FINISHED_ABORTED,
        )
        self.scheduler.update_state_after_alloc(request, MockKVCacheBlocks(), 3)
        self.assertFalse(request.kv_transfer_params["do_remote_prefill"])

        delay_free, params = self.scheduler.request_finished(request, ([],))

        self.assertFalse(delay_free)
        self.assertIsNone(params)
        self.assertEqual(self.scheduler._reqs_need_recv["req1"], (request, ([],), ([],), 0))

        metadata = self.scheduler.build_connector_meta(MockSchedulerOutput())
        self.assertEqual(metadata.requests["req1"].local_block_ids, ([],))
        self.assertEqual(metadata.requests["req1"].num_external_tokens, 0)

    def test_get_transfer_block_ids_trims_attention_mtp_blocks(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=0,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([10, 11, 12, 13, 14],), prompt_len=33)

        self.assertEqual(block_ids, ([10, 11, 12],))

    def test_get_transfer_block_ids_selects_aligned_prompt_state_block(self):
        self.scheduler.vllm_config.cache_config.mamba_cache_mode = "align"
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=0,
                is_state_group=True,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([20, 21, 22, 23, 24],), prompt_len=33)

        self.assertEqual(block_ids, ([22],))

    def test_get_transfer_block_ids_keeps_non_aligned_state_group(self):
        self.scheduler.vllm_config.cache_config.mamba_cache_mode = "none"
        self.scheduler.vllm_config.cache_config.enable_prefix_caching = False
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=0,
                is_state_group=True,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([20, 21, 22, 23],), prompt_len=16)

        self.assertEqual(block_ids, ([20, 21, 22, 23],))

    def test_get_transfer_block_ids_rejects_short_aligned_state_metadata(self):
        self.scheduler.vllm_config.cache_config.mamba_cache_mode = "align"
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=0,
                is_state_group=True,
            )
        ]

        with self.assertRaisesRegex(RuntimeError, "Invalid aligned Mamba state block metadata"):
            self.scheduler._get_transfer_block_ids(([20, 21],), prompt_len=48)

    def test_get_transfer_block_ids_uses_compressed_prompt_len(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=32,
                blocks_per_window=0,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([30, 31, 32, 33],), prompt_len=64)

        self.assertEqual(block_ids, ([30, 31],))

    def test_get_transfer_block_ids_trims_sliding_window_mtp_blocks(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=3,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([40, 41, 42, 43, 44],), prompt_len=48)

        self.assertEqual(block_ids, ([40, 41, 42],))

    def test_get_swa_transfer_block_ids_clips_sliding_window_group(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=3,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_swa_transfer_block_ids(([40, 41, 42, 43, 44],))

        self.assertEqual(block_ids, ([42, 43, 44],))

    def test_get_swa_transfer_block_ids_drops_zero_from_sliding_window_tail(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=2,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_swa_transfer_block_ids(([0, 10],))

        self.assertEqual(block_ids, ([10],))

    def test_transfer_block_ids_trims_mtp_before_swa_zero_filter(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=3,
                is_state_group=False,
            )
        ]

        block_ids = self.scheduler._get_transfer_block_ids(([0, 10, 11, 12, 13],), prompt_len=32)
        block_ids = self.scheduler._get_swa_transfer_block_ids(block_ids)

        self.assertEqual(block_ids, ([10],))

    def test_embedding_prompt_advertises_and_pulls_the_same_suffix(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(tokens_per_block=16, blocks_per_window=0, is_state_group=False)
        ]
        request = self._make_remote_decode_request(prompt_len=33)
        request.prompt_token_ids = None
        request.prompt_embeds = torch.zeros(33, 4)
        delay_free, params = self.scheduler.request_finished(request, ([10, 11, 12, 13],))
        assert delay_free and params is not None
        assert params["num_prompt_blocks"] == 3
        assert params["remote_block_ids"] == ([10, 11, 12],)
        request.kv_transfer_params = params
        assert self.scheduler.get_num_new_matched_tokens(request, 16) == (17, True)

    def test_request_finished_trims_mtp_blocks_in_params(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=0,
                is_state_group=False,
            )
        ]
        request = self._make_remote_decode_request(prompt_len=33, request_id="req_mtp")

        delay_free, params = self.scheduler.request_finished(request, ([10, 11, 12, 13, 14],))

        self.assertTrue(delay_free)
        self.assertIsNotNone(params)
        assert params is not None
        self.assertEqual(params["remote_block_ids"], ([10, 11, 12],))
        self.assertEqual(params["num_prompt_blocks"], 3)
        self.assertIn("req_mtp", self.scheduler._reqs_need_send)

    def test_request_finished_clips_sliding_window_blocks_in_params(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=3,
                is_state_group=False,
            )
        ]
        request = self._make_remote_decode_request(prompt_len=80, request_id="req_swa")

        delay_free, params = self.scheduler.request_finished(request, ([10, 11, 12, 13, 14],))

        self.assertTrue(delay_free)
        self.assertIsNotNone(params)
        assert params is not None
        self.assertEqual(params["remote_block_ids"], ([12, 13, 14],))
        self.assertEqual(params["num_prompt_blocks"], 5)
        self.assertIn("req_swa", self.scheduler._reqs_need_send)

    def test_request_finished_trims_mtp_before_swa_tail_clip(self):
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(
                tokens_per_block=16,
                blocks_per_window=3,
                is_state_group=False,
            )
        ]
        request = self._make_remote_decode_request(prompt_len=64, request_id="req_mtp_swa")

        delay_free, params = self.scheduler.request_finished(request, ([0, 10, 11, 12, 13, 14],))

        self.assertTrue(delay_free)
        self.assertIsNotNone(params)
        assert params is not None
        self.assertEqual(params["remote_block_ids"], ([10, 11, 12],))
        self.assertEqual(params["num_prompt_blocks"], 4)
        self.assertIn("req_mtp_swa", self.scheduler._reqs_need_send)

    def test_request_finished_respects_kv_group_layout(self):
        self.scheduler.vllm_config.cache_config.mamba_cache_mode = "align"
        self.scheduler.group_transfer_info = [
            GroupTransferInfo(tokens_per_block=16, blocks_per_window=0, is_state_group=False),
            GroupTransferInfo(tokens_per_block=32, blocks_per_window=0, is_state_group=False),
            GroupTransferInfo(tokens_per_block=16, blocks_per_window=3, is_state_group=False),
            GroupTransferInfo(tokens_per_block=16, blocks_per_window=0, is_state_group=True),
        ]
        blocks = (
            [100, 101, 102, 103, 104, 105],
            [200, 201, 202, 203],
            [0, 300, 301, 302, 303, 304],
            [400, 401, 402, 403, 404, 405],
        )
        # PCP keeps complete replicas. Only DCP changes attention block counts;
        # compressed attention, sliding windows and aligned state retain their layouts.
        cases = [
            (1, 1, ([100, 101, 102, 103, 104], [200, 201, 202], [301, 302, 303], [404])),
            (4, 1, ([100, 101, 102, 103, 104], [200, 201, 202], [301, 302, 303], [404])),
            (1, 2, ([100, 101, 102], [200, 201], [300, 301], [404])),
            (1, 4, ([100, 101], [200], [300], [404])),
        ]
        for pcp_size, dcp_size, expected in cases:
            with self.subTest(pcp_size=pcp_size, dcp_size=dcp_size):
                self.scheduler.pcp_size = pcp_size
                self.scheduler.dcp_size = dcp_size
                request = self._make_remote_decode_request(prompt_len=65)

                delay_free, params = self.scheduler.request_finished(request, blocks)

                self.assertTrue(delay_free)
                assert params is not None
                self.assertEqual(params["remote_block_ids"], expected)
                self.assertEqual(params["remote_pcp_size"], pcp_size)
                self.assertEqual(params["remote_dcp_size"], dcp_size)
                self.assertEqual(params["num_prompt_blocks"], 5)
                self.assertIn(request.request_id, self.scheduler._reqs_need_send)


class TestUtils(unittest.TestCase):
    def test_string_to_int64_hash(self):
        h1 = string_to_int64_hash("hello")
        h2 = string_to_int64_hash("hello")
        h3 = string_to_int64_hash("world")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertIsInstance(h1, int)

    def test_group_concurrent_contiguous(self):
        src: list[int] = [1, 2, 3, 5, 6]
        dst: list[int] = [10, 11, 12, 20, 21]
        src_g, dst_g = group_concurrent_contiguous(src, dst)
        self.assertEqual(src_g, [[1, 2, 3], [5, 6]])
        self.assertEqual(dst_g, [[10, 11, 12], [20, 21]])

    def test_group_empty(self):
        src_g, dst_g = group_concurrent_contiguous([], [])
        self.assertEqual(src_g, [])
        self.assertEqual(dst_g, [])

    def test_zmq_ctx_invalid_type(self):
        with self.assertRaises(ValueError), zmq_ctx("INVALID", "tcp://127.0.0.1:5555"):
            pass

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.make_zmq_socket")
    def test_zmq_ctx_ok(self, mock_make_socket):
        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket
        with zmq_ctx(zmq.REQ, "tcp://localhost:1234") as s:  # type: ignore
            self.assertEqual(s, mock_socket)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.logger")
    def test_ensure_zmq_send_success(self, mock_logger):
        mock_socket = MagicMock()
        ensure_zmq_send(mock_socket, b"hello", "tcp://localhost:1234")
        mock_socket.send.assert_called_once_with(b"hello")

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.logger")
    def test_ensure_zmq_send_retry_and_fail(self, mock_logger):
        mock_socket = MagicMock()
        mock_socket.send.side_effect = zmq.ZMQError(  # type: ignore
            "send failed"
        )
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.time.sleep"),
            self.assertRaisesRegex(RuntimeError, "Failed to send data.*after 2 retries"),
        ):
            ensure_zmq_send(mock_socket, b"hello", "tcp://localhost:1234", max_retries=2)
        self.assertEqual(mock_socket.send.call_count, 2)

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.logger")
    def test_ensure_zmq_recv_success(self, mock_logger):
        mock_socket = MagicMock()
        mock_socket.recv.return_value = b"response"
        data = ensure_zmq_recv(mock_socket, "tcp://localhost:1234")
        self.assertEqual(data, b"response")

    @patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.logger")
    def test_ensure_zmq_recv_timeout_and_fail(self, mock_logger):
        mock_socket = MagicMock()
        mock_socket.recv.side_effect = zmq.ZMQError("Receive timeout")  # type: ignore
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport.time.sleep"),
            self.assertRaisesRegex(RuntimeError, "Failed to receive data after 2 retries"),
        ):
            ensure_zmq_recv(mock_socket, "tcp://localhost:1234", max_retries=2)
        self.assertEqual(mock_socket.recv.call_count, 2)


class MockMooncakeAgentMetadata:
    def __init__(self, **kwargs):
        pass


class MockMooncakeConnectorMetadata:
    def __init__(self):
        self.requests = {}


class MockKVCacheSendingThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.daemon = True
        self._finished_requests = set()

    def get_and_clear_finished_requests(self):
        return self._finished_requests

    def start(self):
        pass


class MockKVCacheRecvingThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.daemon = True
        self._finished_requests = set()
        self.add_request = MagicMock()

    def get_and_clear_finished_requests(self):
        return self._finished_requests

    def start(self):
        pass


class MockTensor:
    def __init__(self, *args, **kwargs):
        self.size = MagicMock(return_value=(10, 16, 8, 16))
        self.element_size = MagicMock(return_value=4)
        self.shape = (10, 16, 8, 16)
        self.data_ptr = MagicMock(return_value=0x1000)


mock_logger = MagicMock()


class MockTransferEngine:
    def initialize(self, *args, **kwargs):
        return 0

    def register_memory(self, *args, **kwargs):
        return 1


class MockEnvsAscend:
    MOONCAKE_CONNECTOR_PROTOCOL = "mock_protocol"


def mock_get_tensor_model_parallel_rank():
    return 0


def mock_get_tp_group():
    return MagicMock()


def mock_get_ip():
    return "127.0.0.1"


def make_cpu_kv_cache(kv_heads: int = 8, head_dim: int = 16):
    return (
        torch.empty((10, 16, kv_heads, head_dim), device="cpu"),
        torch.empty((10, 16, kv_heads, head_dim), device="cpu"),
    )


@pytest.mark.parametrize("prompt_len,prefix_len", [(128, 0), (640, 0), (641, 0), (640, 512)])
def test_non_cp_pull_indexes_the_live_sliding_window_tail(prompt_len, prefix_len):
    block_size = 128
    groups = [
        KVCacheGroupSpec(
            ["full"], FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16)
        ),
        KVCacheGroupSpec(
            ["swa"],
            SlidingWindowSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16, sliding_window=256),
        ),
    ]
    config = KVCacheConfig(128, [], groups, hash_block_size=block_size)
    prefill, decode = [KVCacheManager(config, 4096, block_size, block_size) for _ in range(2)]
    hashes = [bytes([i] * 32) for i in range(prompt_len // block_size)]
    req = Request("req", list(range(prompt_len)), SamplingParams(max_tokens=1), None, block_hashes=hashes)
    prefill.allocate_slots(req, prompt_len)
    prefill.remove_skipped_blocks(req.request_id, prompt_len, prompt_len)
    producer_blocks = prefill.get_block_ids_for_computed_tokens(req.request_id, prompt_len)
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.block_size = block_size
    scheduler.group_transfer_info = [scheduler._get_group_transfer_info(g) for g in groups]
    remote_ids = scheduler._get_swa_transfer_block_ids(producer_blocks)

    if prefix_len:
        decode.allocate_slots(req, prefix_len)
        decode.cache_blocks(req, prefix_len)
        decode.free(req)
        decode.new_step_starts()
    hits, hit_tokens, _ = decode.get_computed_blocks(req)
    assert hit_tokens == prefix_len
    decode.allocate_slots(
        req,
        0,
        new_computed_blocks=hits,
        num_new_computed_tokens=hit_tokens,
        num_external_computed_tokens=prompt_len - hit_tokens,
        delay_cache_blocks=True,
    )
    blocks = decode.get_blocks(req.request_id)
    meta = types.SimpleNamespace(
        local_full_block_ids=blocks.get_block_ids(),
        local_block_ids=blocks.get_unhashed_block_ids_all_groups(),
        remote_block_ids=remote_ids,
        remote_block_size=block_size,
        num_prompt_blocks=math.ceil(prompt_len / block_size),
        num_computed_tokens=hit_tokens,
        num_external_tokens=prompt_len - hit_tokens,
    )
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.block_size = block_size
    worker.block_size_scale = [[1], [1]]
    for i, group in enumerate(groups):
        spec = worker._serialize_kv_group_spec(group)
        local, remote = worker._get_kernel_block_ids([i], cast(ReqMeta, meta), i, spec)
        assert local == meta.local_block_ids[i] and 0 not in local
        assert remote == producer_blocks[i][-len(local) :] and 0 not in remote
        if len(local) > 1:
            # A missing live page must not wrap around to the tail via a negative index.
            remote_ids[i].pop(0)
            with pytest.raises(ValueError, match="Insufficient remote KV blocks"):
                worker._get_kernel_block_ids([i], cast(ReqMeta, meta), i, spec)


class TestMooncakeConnectorWorker(unittest.TestCase):
    def setUp(self):
        self.mock_transfer_engine = MagicMock()
        self.mock_transfer_engine.get_rpc_port.return_value = 9090
        self.mock_transfer_engine.initialize.return_value = 0
        self.mock_transfer_engine.register_memory.return_value = 0

        self.patches = [
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_tensor_model_parallel_rank",
                mock_get_tensor_model_parallel_rank,
            ),
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_tp_group", mock_get_tp_group),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_pp_group",
                return_value=types.SimpleNamespace(rank_in_group=0, world_size=1),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_pcp_group",
                return_value=types.SimpleNamespace(rank_in_group=0, world_size=1),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_decode_context_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_decode_context_model_parallel_rank",
                return_value=0,
            ),
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_ip", mock_get_ip),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.global_te.get_transfer_engine",
                return_value=self.mock_transfer_engine,
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.global_te.register_buffer",
                side_effect=lambda ptrs, sizes: list(zip(ptrs, sizes)),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.KVCacheSendingThread",
                MagicMock(return_value=MagicMock(fatal_error=None)),
            ),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.KVCacheRecvingThread",
                MagicMock(return_value=MagicMock(fatal_error=None)),
            ),
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.logger", MagicMock()),
            patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.threading.Event", MagicMock()),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_ascend_config",
                return_value=MagicMock(),
            ),
            patch.object(
                MooncakeConnectorWorker,
                "_build_kv_group2layeridx",
                return_value={
                    0: (
                        {
                            "kv_cache_spec_type": "FullAttentionSpec",
                            "layer_names": ["model.layers.0.self_attn"],
                        },
                        [0],
                    )
                },
            ),
        ]

        for p in self.patches:
            p.start()  # type: ignore

        self.vllm_config = MockVllmConfig()
        self.engine_id = "test_engine"
        self.kv_caches = {"model.layers.0.self_attn": make_cpu_kv_cache()}

    def tearDown(self):
        for p in self.patches:
            p.stop()  # type: ignore

    def test_dp_replica_handshake_ports_are_distinct_and_match_scheduler(self):
        scheduler_module = MooncakeConnectorScheduler.__module__
        worker_module = MooncakeConnectorWorker.__module__
        with (
            patch(f"{scheduler_module}.init_ascend_config"),
            patch(f"{scheduler_module}.get_ascend_config", return_value=MagicMock()),
            patch(f"{worker_module}.get_ascend_config", return_value=MagicMock()),
        ):
            for independent_dp in (True, False):
                with self.subTest(independent_dp=independent_dp):
                    ports = []
                    for dp_index in range(2):
                        config = MockVllmConfig()
                        config.parallel_config.data_parallel_size = 1 if independent_dp else 2
                        config.parallel_config.data_parallel_size_local = 1 if independent_dp else 2
                        config.parallel_config.data_parallel_rank = 0 if independent_dp else dp_index
                        config.parallel_config.data_parallel_index = dp_index
                        config.parallel_config.data_parallel_rank_local = dp_index
                        worker = MooncakeConnectorWorker(config, f"engine-{dp_index}", MockKVCacheConfig())
                        scheduler = MooncakeConnectorScheduler(config, f"engine-{dp_index}", MockKVCacheConfig())
                        self.assertEqual(worker.side_channel_port, scheduler.side_channel_port)
                        ports.append(worker.handshake_port)
                    self.assertEqual(len(set(ports)), 2)

    def test_validation_failure_releases_worker_cache_views(self):
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        with (
            patch(f"{worker.__module__}.validate_register_region_count", side_effect=ValueError("too many regions")),
            self.assertRaisesRegex(ValueError, "too many regions"),
        ):
            worker.register_kv_caches(self.kv_caches)
        self.assertFalse(worker.kv_caches)
        self.assertTrue(self.kv_caches)
        self.assertTrue(worker.shutdown_complete)

    def test_register_kv_caches_producer(self):
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.register_kv_caches(self.kv_caches)
        self.assertIsNot(worker.kv_caches, self.kv_caches)
        self.kv_caches.clear()
        self.assertEqual(len(worker.kv_caches), 1)
        self.assertIsNotNone(worker.kv_send_thread)
        self.assertIsNone(worker.kv_recv_thread)

    def test_register_combined_attention_cache_preserves_views_and_kernel_scale(self):
        for num_blocks in (2, 5):
            for scale in (1, 3):
                for block_major in (False, True):
                    with self.subTest(num_blocks=num_blocks, scale=scale, block_major=block_major):
                        kernel_blocks = num_blocks * scale
                        if block_major:
                            cache = torch.empty(kernel_blocks, 2, 16, 1, 2, dtype=torch.float32).permute(1, 0, 2, 3, 4)
                        else:
                            cache = torch.empty(2, kernel_blocks, 16, 1, 2, dtype=torch.float32)
                        worker = MooncakeConnectorWorker(
                            self.vllm_config, self.engine_id, MockKVCacheConfig(num_blocks=num_blocks)
                        )
                        worker.register_kv_caches({"model.layers.0.self_attn": cache})
                        metadata = worker.xfer_handshake_metadata
                        self.assertEqual(metadata.block_size_scale, [[scale, scale]])
                        self.assertEqual(metadata.block_lens, [[128, 128]])
                        self.assertEqual(metadata.block_strides, [[256, 256] if block_major else [128, 128]])
                        self.assertEqual(metadata.kv_caches_base_addr, [[cache[0].data_ptr(), cache[1].data_ptr()]])
                        views = worker._as_kv_cache_tuple(cache)
                        for index, view in enumerate(views):
                            self.assertEqual(view.stride(), cache[index].stride())
                            self.assertEqual(view.untyped_storage().data_ptr(), cache.untyped_storage().data_ptr())
                            self.assertEqual(view.is_contiguous(), not block_major)

    def test_missing_parallel_fields_reject_before_backend_creation(self):
        module = sys.modules[MooncakeConnectorWorker.__module__]
        for role, field in (
            ("prefill", "tp_size"),
            ("prefill", "dp_size"),
            ("decode", "tp_size"),
            ("decode", "dp_size"),
        ):
            with self.subTest(role=role, field=field):
                parallel = {"prefill": {"tp_size": 2, "dp_size": 1}, "decode": {"tp_size": 2, "dp_size": 1}}
                del parallel[role][field]
                self.vllm_config.kv_transfer_config.get_from_extra_config.side_effect = parallel.get
                with (
                    patch.object(module.global_te, "get_transfer_engine") as backend,
                    self.assertRaises(AssertionError),
                ):
                    MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
                backend.assert_not_called()

    def test_unsupported_parallel_combinations_reject_before_backend_creation(self):
        module = sys.modules[MooncakeConnectorWorker.__module__]
        # Existing V1 constraints, not new compatibility rules invented by UT.
        cases = (
            (2, 4, 1, 1, 1, ValueError, "prefill_tp_size"),
            (2, 2, 2, 1, 1, AssertionError, "decode pp size must be 1"),
            (2, 2, 1, 2, 2, AssertionError, "pp and pcp cannot open in same time"),
        )
        for prefill_tp, decode_tp, decode_pp, local_pp, local_pcp, error, message in cases:
            with self.subTest(
                prefill_tp=prefill_tp, decode_tp=decode_tp, decode_pp=decode_pp, pp=local_pp, pcp=local_pcp
            ):
                parallel = {
                    "prefill": {"tp_size": prefill_tp, "dp_size": 1},
                    "decode": {"tp_size": decode_tp, "dp_size": 1, "pp_size": decode_pp},
                }
                self.vllm_config.kv_transfer_config.get_from_extra_config.side_effect = parallel.get
                self.vllm_config.parallel_config.pipeline_parallel_size = local_pp
                with (
                    patch.object(module.global_te, "get_transfer_engine") as backend,
                    patch.object(
                        module,
                        "get_pcp_group",
                        return_value=types.SimpleNamespace(rank_in_group=0, world_size=local_pcp),
                    ),
                    self.assertRaisesRegex(error, message),
                ):
                    MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
                backend.assert_not_called()

    def test_supported_parallel_neighbors_create_backend(self):
        module = sys.modules[MooncakeConnectorWorker.__module__]
        for prefill_tp, decode_tp, local_pp, local_pcp in ((2, 2, 1, 1), (4, 2, 2, 1), (4, 2, 1, 2)):
            with self.subTest(prefill_tp=prefill_tp, decode_tp=decode_tp, pp=local_pp, pcp=local_pcp):
                parallel = {
                    "prefill": {"tp_size": prefill_tp, "dp_size": 1},
                    "decode": {"tp_size": decode_tp, "dp_size": 1},
                }
                self.vllm_config.kv_transfer_config.get_from_extra_config.side_effect = parallel.get
                self.vllm_config.parallel_config.pipeline_parallel_size = local_pp
                with (
                    patch.object(
                        module.global_te, "get_transfer_engine", return_value=self.mock_transfer_engine
                    ) as backend,
                    patch.object(
                        module,
                        "get_pcp_group",
                        return_value=types.SimpleNamespace(rank_in_group=0, world_size=local_pcp),
                    ),
                    patch.object(module.torch.npu, "current_device", return_value=5),
                ):
                    worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
                backend.assert_called_once_with("127.0.0.1", device_name="5")
                self.assertEqual((worker._prefill_tp_size, worker._decode_tp_size), (prefill_tp, decode_tp))
                self.assertEqual(worker.handshake_port, 5000)

    def test_register_kv_caches_consumer(self):
        self.vllm_config.kv_transfer_config.kv_role = "kv_consumer"
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.register_kv_caches(self.kv_caches)
        self.assertIsNone(worker.kv_send_thread)
        self.assertIsNotNone(worker.kv_recv_thread)

    def test_register_kv_caches_mla_case(self):
        self.vllm_config.model_config.is_deepseek_mla = True
        mla_caches = {"model.layers.0.self_attn": make_cpu_kv_cache(kv_heads=1)}

        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.register_kv_caches(mla_caches)
        self.assertTrue(worker.use_mla)
        self.assertEqual(len(worker.block_len_per_addr[0]), 2)

    @MOONCAKE_STORAGE_REGISTRATION_FIX
    def test_registered_hybrid_buffer_recovers_aligned_raw_base(self):
        alignment = 2 * 1024 * 1024
        tensor_size = 4 * alignment
        logical_view_offset = 0x17200
        raw_tensor = torch.empty(tensor_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        aligned_tensor = raw_tensor[aligned_offset : aligned_offset + tensor_size]
        logical_tensor = aligned_tensor[logical_view_offset:]
        layer_name = "model.layers.0.self_attn"

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

        self.assertEqual(aligned_tensor.data_ptr() % alignment, 0)
        self.assertNotEqual(logical_tensor.data_ptr() % alignment, 0)
        ptrs, lengths = worker._get_registered_kv_tensor_buffers({layer_name: logical_tensor})

        self.assertEqual(ptrs, [aligned_tensor.data_ptr()])
        self.assertEqual(lengths, [tensor_size])

    def test_registered_hybrid_buffers_deduplicate_shared_backing(self):
        alignment = 2 * 1024 * 1024
        tensor_size = 4 * alignment
        raw_tensor = torch.empty(tensor_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        backing = raw_tensor[aligned_offset : aligned_offset + tensor_size]
        layer_names = [
            "model.layers.3.self_attn",
            "model.layers.0.linear_attn",
            "model.layers.1.linear_attn",
            "model.layers.2.linear_attn",
        ]

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.kv_cache_config = types.SimpleNamespace(
            kv_cache_tensors=[make_mock_kv_cache_tensor(tensor_size, [layer_name]) for layer_name in layer_names]
        )

        ptrs, lengths = worker._get_registered_kv_tensor_buffers(
            {layer_name: backing[index * alignment :] for index, layer_name in enumerate(layer_names)}
        )

        self.assertEqual(ptrs, [backing.data_ptr()])
        self.assertEqual(lengths, [tensor_size])

    @MOONCAKE_STORAGE_REGISTRATION_FIX
    def test_registered_mtp_buffer_ignores_aligned_stale_group_padding(self):
        alignment = 2 * 1024 * 1024
        tensor_size = 4 * alignment
        raw_tensor = torch.empty(tensor_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        aligned_tensor = raw_tensor[aligned_offset : aligned_offset + tensor_size]
        logical_tensor = aligned_tensor[2 * alignment :]
        layer_name = "model.layers.0.mtp_attn"

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

        # Subtracting a stale one-group padding value from this view would
        # produce another aligned address one alignment after the real base.
        stale_padding_base = logical_tensor.data_ptr() - alignment
        self.assertEqual(stale_padding_base % alignment, 0)
        self.assertNotEqual(stale_padding_base, aligned_tensor.data_ptr())

        ptrs, lengths = worker._get_registered_kv_tensor_buffers({layer_name: logical_tensor})

        self.assertEqual(ptrs, [aligned_tensor.data_ptr()])
        self.assertEqual(lengths, [tensor_size])

    @MOONCAKE_STORAGE_REGISTRATION_FIX
    def test_registered_hybrid_buffer_supports_private_layer_storages(self):
        alignment = 2 * 1024 * 1024
        layer_size = 2 * alignment
        layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]

        leading_padding = 0x17200
        layer_tensors: list[torch.Tensor] = []
        kv_caches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_name in layer_names:
            raw_tensor = torch.empty(layer_size + alignment, dtype=torch.uint8)
            aligned_offset = (-raw_tensor.data_ptr()) % alignment
            layer_tensor = raw_tensor[aligned_offset : aligned_offset + layer_size]
            layer_tensors.append(layer_tensor)
            kv_caches[layer_name] = (
                layer_tensor[leading_padding:alignment],
                layer_tensor[alignment:],
            )

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

        ptrs, lengths = worker._get_registered_kv_tensor_buffers(kv_caches)

        self.assertTrue(all(tensor.data_ptr() % alignment == 0 for tensor in layer_tensors))
        self.assertTrue(all(cache[0].data_ptr() % alignment != 0 for cache in kv_caches.values()))
        # Registration regions are sorted by address (required for overlap
        # merging), which is independent of the layer allocation order.
        expected_regions = sorted((tensor.data_ptr(), layer_size) for tensor in layer_tensors)
        self.assertEqual(sorted(zip(ptrs, lengths)), expected_regions)

    @MOONCAKE_STORAGE_REGISTRATION_FIX
    def test_registered_hybrid_buffer_supports_single_private_storage(self):
        alignment = 2 * 1024 * 1024
        layer_size = 2 * alignment
        leading_padding = 0x17200
        layer_name = "model.layers.0.self_attn"

        raw_tensor = torch.empty(layer_size + alignment, dtype=torch.uint8)
        aligned_offset = (-raw_tensor.data_ptr()) % alignment
        layer_tensor = raw_tensor[aligned_offset : aligned_offset + layer_size]
        kv_caches = {
            layer_name: (
                layer_tensor[leading_padding:alignment],
                layer_tensor[alignment:],
            )
        }

        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

        ptrs, lengths = worker._get_registered_kv_tensor_buffers(kv_caches)

        self.assertEqual(layer_tensor.data_ptr() % alignment, 0)
        self.assertNotEqual(kv_caches[layer_name][0].data_ptr() % alignment, 0)
        self.assertEqual(ptrs, [layer_tensor.data_ptr()])
        self.assertEqual(lengths, [layer_size])

    def test_registered_hybrid_buffer_merges_overlapping_descriptors(self):
        alignment = 2 * 1024 * 1024

        ptrs, lengths = MooncakeConnectorWorker._merge_overlapping_register_regions(
            [4 * alignment, 2 * alignment, 10 * alignment],
            [2 * alignment, 4 * alignment, alignment],
        )

        self.assertEqual(ptrs, [2 * alignment, 10 * alignment])
        self.assertEqual(lengths, [4 * alignment, alignment])

    def test_device_id_selection_with_physical_devices(self):
        # Ascend ADXL needs explicit current-device binding with or without
        # PP. The device is neither the TP rank nor a hard-coded index.
        module = sys.modules[MooncakeConnectorWorker.__module__]
        for pp_size in (1, 2):
            with self.subTest(pp_size=pp_size):
                self.vllm_config.parallel_config.pipeline_parallel_size = pp_size
                with (
                    patch.object(
                        module.global_te, "get_transfer_engine", return_value=self.mock_transfer_engine
                    ) as get_te,
                    patch.object(module.torch.npu, "current_device", return_value=5) as current_device,
                ):
                    worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
                get_te.assert_called_once_with("127.0.0.1", device_name="5")
                current_device.assert_called_once_with()
                self.assertIs(worker.engine, self.mock_transfer_engine)
                self.assertEqual(worker.te_rpc_port, 9090)

    def test_get_remote_tp_rank(self):
        def get_tp_rank(
            prefill_tp_size: int,
            prefill_pp_size: int,
            decode_tp_size: int,
            num_kv_heads: int,
            tp_num_need_pulls: int,
            is_deepseek_mla: bool,
            remote_ptp_size: int | None = None,
        ):
            with (
                patch(
                    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_ascend_config",
                    return_value=MagicMock(),
                ),
                patch.object(
                    self.vllm_config.kv_transfer_config,
                    "get_from_extra_config",
                    side_effect=lambda k, d=None: {
                        "prefill": {"tp_size": prefill_tp_size, "dp_size": 1, "pp_size": prefill_pp_size},
                        "decode": {"tp_size": decode_tp_size, "dp_size": 1, "pp_size": 1},
                    }.get(k, d),
                ),
            ):
                self.vllm_config.model_config.hf_text_config.num_key_value_heads = num_kv_heads
                self.vllm_config.model_config.is_deepseek_mla = is_deepseek_mla
                worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
                worker.tp_num_need_pulls = tp_num_need_pulls
                worker.use_sparse = False
                return worker._get_remote_ranks_for_req("test", remote_ptp_size)

        self.assertIn(
            get_tp_rank(16, 1, 1, 4, 4, False)[0], [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]
        )
        self.assertIn(get_tp_rank(8, 1, 1, 4, 4, False)[0], [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertIn(get_tp_rank(4, 1, 1, 4, 4, False)[0], [[0, 1, 2, 3]])
        self.assertIn(
            get_tp_rank(16, 1, 4, 4, 1, False),
            [[[0], [4], [8], [12]], [[1], [5], [9], [13]], [[2], [6], [10], [14]], [[3], [7], [11], [15]]],
        )
        self.assertIn(get_tp_rank(8, 1, 4, 4, 1, False), [[[0], [2], [4], [6]], [[1], [3], [5], [7]]])
        self.assertIn(get_tp_rank(4, 2, 2, 4, 2, False), [[[0, 1, 4, 5], [2, 3, 6, 7]]])
        self.assertIn(get_tp_rank(4, 1, 4, 4, 1, False), [[[0], [1], [2], [3]]])
        self.assertIn(get_tp_rank(8, 2, 1, 4, 4, False)[0], [[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]])
        self.assertIn(get_tp_rank(4, 2, 2, 4, 2, False), [[[0, 1, 4, 5], [2, 3, 6, 7]]])
        self.assertIn(get_tp_rank(2, 2, 1, 4, 2, False), [[[0, 1, 2, 3]]])
        self.assertIn(get_tp_rank(4, 4, 2, 8, 2, False), [[[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]]])
        self.assertIn(get_tp_rank(4, 2, 1, 4, 4, False)[0], [[0, 1, 2, 3, 4, 5, 6, 7]])
        self.assertIn(get_tp_rank(4, 4, 1, 4, 4, False)[0], [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]])
        self.assertIn(
            get_tp_rank(8, 2, 4, 4, 1, False),
            [[[0, 8], [2, 10], [4, 12], [6, 14]], [[1, 9], [3, 11], [5, 13], [7, 15]]],
        )
        self.assertIn(get_tp_rank(4, 2, 4, 4, 4, False), [[[0, 4], [1, 5], [2, 6], [3, 7]]])
        self.assertIn(
            get_tp_rank(4, 4, 4, 4, 1, False), [[[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]]
        )
        self.assertIn(
            get_tp_rank(16, 1, 1, 1, 1, True)[0],
            [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11], [12], [13], [14], [15]],
        )
        self.assertIn(get_tp_rank(4, 1, 4, 1, 1, True), [[[0], [1], [2], [3]]])
        self.assertIn(
            get_tp_rank(8, 2, 1, 1, 1, True)[0], [[0, 8], [2, 10], [4, 12], [6, 14], [1, 9], [3, 11], [5, 13], [7, 15]]
        )
        self.assertIn(
            get_tp_rank(4, 4, 1, 1, 1, True)[0], [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]
        )
        self.assertIn(
            get_tp_rank(8, 2, 4, 1, 1, True)[0], [[0, 8], [2, 10], [4, 12], [6, 14], [1, 9], [3, 11], [5, 13], [7, 15]]
        )
        self.assertIn(
            get_tp_rank(4, 4, 4, 1, 1, True), [[[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]]
        )

        # check remote ptp size
        self.assertListEqual(get_tp_rank(16, 1, 2, 4, 2, False, 8), get_tp_rank(8, 1, 2, 4, 2, False))
        self.assertListEqual(get_tp_rank(8, 1, 2, 4, 2, False, 4), get_tp_rank(4, 1, 2, 4, 2, False))
        self.assertListEqual(get_tp_rank(4, 1, 2, 4, 1, False, 2), get_tp_rank(2, 1, 2, 4, 1, False))

    def test_get_kv_split_metadata(self):
        def get_kv_split_metadata(
            use_mla,
            pcp_size,
            dcp_size,
            tp_size,
            tp_rank,
            pcp_rank,
            _prefill_tp_size,
            remote_pcp_size,
            remote_dcp_size,
            remote_port,
            remote_block_ids,
            local_block_ids,
            remote_engine_id,
            remote_ptp_size=None,
            remote_block_size=0,
            dcp_rank=0,
        ):
            worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

            worker.use_mla = use_mla
            worker.pcp_size = pcp_size
            worker.dcp_size = dcp_size
            worker.tp_size = tp_size
            worker.tp_rank = tp_rank
            worker.pcp_rank = pcp_rank
            worker.dcp_rank = 0
            worker._prefill_tp_size = _prefill_tp_size
            worker.local_remote_block_port_mapping = {}
            worker.remote_port_send_num = {}
            worker.block_size = 16
            worker.num_key_value_heads = 1
            worker.use_sparse = False
            # scale 1 => kernel size == block size (kernel ids == logical ids for equal sizes)
            worker.block_size_scale = [[1]]
            worker.kv_group2layeridx = {
                0: (
                    {
                        "kv_cache_spec_type": "FullAttentionSpec",
                        "layer_names": ["model.layers.0.self_attn"],
                    },
                    [0],
                )
            }

            meta = types.SimpleNamespace()

            meta.remote_pcp_size = remote_pcp_size
            meta.remote_dcp_size = remote_dcp_size
            meta.remote_ptp_size = remote_ptp_size
            meta.remote_port = remote_port
            meta.remote_block_ids = (remote_block_ids,)
            meta.local_block_ids = (local_block_ids,)
            meta.num_external_tokens = dcp_size * len(local_block_ids) * worker.block_size
            meta.num_prompt_blocks = dcp_size * len(local_block_ids)
            meta.num_computed_tokens = 0
            meta.remote_engine_id = remote_engine_id
            meta.remote_host = "localhost"
            meta.remote_block_size = worker.block_size
            meta.remote_multi_nodes_meta_mapping = {}

            (
                remote_handshake_port_list,
                local_block_ids_list,
                remote_block_ids_list,
            ) = worker._get_kv_split_metadata("0", cast(ReqMeta, meta))
            return (
                remote_handshake_port_list,
                [block_ids[0] for block_ids in local_block_ids_list],
                [block_ids[0] for block_ids in remote_block_ids_list],
            )

        self.assertEqual(
            get_kv_split_metadata(True, 1, 1, 8, 1, 0, 8, 1, 8, 30000, [1], [1], 0, remote_block_size=32),
            (
                [[30001], [30002], [30003], [30004], [30005], [30006], [30007], [30000]],
                [[], [], [], [], [], [], [], [1]],
                [[], [], [], [], [], [], [], [1]],
            ),
        )

        # check remote ptp size
        self.assertEqual(
            get_kv_split_metadata(True, 1, 1, 8, 1, 0, 8, 1, 8, 30000, [1], [1], 0, 16),
            get_kv_split_metadata(True, 1, 1, 8, 1, 0, 16, 1, 8, 30000, [1], [1], 0),
        )
        self.assertEqual(
            get_kv_split_metadata(False, 1, 1, 8, 1, 0, 8, 1, 8, 30000, [1], [1], 0, 16),
            get_kv_split_metadata(False, 1, 1, 8, 1, 0, 16, 1, 8, 30000, [1], [1], 0),
        )

    def test_get_kv_split_metadata_unequal_block_size_with_decode_dcp(self):
        """Bd=2*Bp: P DCP ranks 0,1 map to D rank 0; ranks 2,3 map to D rank 1."""
        for dcp_rank in (0, 1):
            with self.subTest(dcp_rank=dcp_rank):
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker.get_decode_context_model_parallel_rank",
                    return_value=dcp_rank,
                ):
                    worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

                worker.use_mla = False
                worker.use_sparse = False
                worker.pcp_size = 1
                worker.dcp_size = 2
                worker.pcp_rank = 0
                worker.dcp_rank = dcp_rank
                worker.tp_size = 2
                worker.tp_rank = dcp_rank
                worker.block_size = 32
                worker.num_key_value_heads = 1
                worker._prefill_tp_size = 4
                worker.local_remote_block_port_mapping = {}
                worker.remote_port_send_num = {}
                worker.side_channel_port = 5000
                worker.handshake_port = worker.side_channel_port + worker.tp_rank
                # Bd=32 stored as 2 kernels of 16 (scale 2); Bp=16 == 1 kernel.
                worker.block_size_scale = [[2]]
                worker.kv_group2layeridx = {
                    0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0]),
                }

                meta = types.SimpleNamespace(
                    remote_pcp_size=1,
                    remote_dcp_size=4,
                    remote_ptp_size=4,
                    remote_port=30000,
                    remote_block_ids=([10, 11, 12, 13],),
                    local_block_ids=([100],),
                    num_external_tokens=64,
                    num_prompt_blocks=4,
                    num_computed_tokens=0,
                    remote_block_size=16,
                    remote_engine_id=f"remote_bs_{dcp_rank}",
                    remote_host="localhost",
                    remote_multi_nodes_meta_mapping={},
                )

                ports, local_ids, remote_ids = worker._get_kv_split_metadata("req_bs", cast(ReqMeta, meta))

                self.assertEqual(len(ports), 2)
                # local D block 100 (size 32) splits into kernels 200 (first half, start 0)
                # and 201 (second half, start 16); each remote block 10 is a single kernel.
                self.assertEqual(local_ids, [([200],), ([201],)])
                self.assertEqual(remote_ids, [([10],), ([10],)])
                if dcp_rank == 0:
                    self.assertEqual(ports, [[30000], [30001]])
                else:
                    self.assertEqual(ports, [[30002], [30003]])

    def test_get_kv_split_metadata_dcp_with_prefix_cache_skips_prefix(self):
        """DCP + prefix cache hit (P0>0): remote ids must start past the prefix
        blocks (remote_first), aligned with local_chunk_token_starts."""
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

        worker.use_mla = True
        worker.use_sparse = False
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker.pcp_rank = 0
        worker.dcp_rank = 0
        worker.tp_size = 8
        worker.tp_rank = 0
        worker.block_size = 16
        worker.num_key_value_heads = 1
        worker._prefill_tp_size = 8
        worker.local_remote_block_port_mapping = {}
        worker.remote_port_send_num = {}
        worker.side_channel_port = 5000
        worker.handshake_port = worker.side_channel_port + worker.tp_rank
        worker.block_size_scale = [[1]]
        worker.kv_group2layeridx = {
            0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0]),
        }

        # 6 prompt blocks, 4 external (P0 = 2 prefix-cached blocks), remote DCP=2.
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_ptp_size=8,
            remote_port=30000,
            remote_block_ids=([50, 51, 52],),
            local_block_ids=([100, 101, 102, 103],),
            num_external_tokens=4 * worker.block_size,
            num_prompt_blocks=6,
            num_computed_tokens=0,
            remote_block_size=16,
            remote_engine_id="remote_prefix_cp",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping={},
        )

        ports, local_ids, remote_ids = worker._get_kv_split_metadata("req_prefix_cp", cast(ReqMeta, meta))

        self.assertEqual(len(ports), 2)
        # remote starts at index remote_first=1 (skips the prefix block 50), NOT [:2].
        self.assertEqual(remote_ids, [([51, 52],), ([51, 52],)])
        # Expansion (scale 1) now selects per-shard kernels via the interleaved token
        # starts [[0,32],[16,48]]: shard0 -> blocks 100,102; shard1 -> blocks 101,103.
        self.assertEqual(local_ids, [([100, 102],), ([101, 103],)])

    def _build_non_cp_worker(self):
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.use_mla = False
        worker.use_sparse = False
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker.pcp_rank = 0
        worker.dcp_rank = 0
        worker.tp_size = 1
        worker.tp_rank = 0
        worker.block_size = 16
        worker.num_key_value_heads = 1
        worker._prefill_tp_size = 1
        worker._is_hma_required = False
        # No CP, so the remote rank choice is irrelevant to the expansion under test.
        worker._get_remote_rank = lambda *a, **k: [0]
        return worker

    def test_zero_token_receive_normalizes_all_cache_groups(self):
        local_blocks: list[int] | tuple[list[int], ...]
        for dcp_size in (1, 8):
            for local_blocks in ([], (), ([], [])):
                with self.subTest(dcp_size=dcp_size, local_blocks=local_blocks):
                    worker = self._build_non_cp_worker()
                    worker.dcp_size = dcp_size
                    worker.use_mla = True
                    worker.block_size_scale = [[1], [1]]
                    worker.kv_group2layeridx = {
                        0: ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]),
                        1: ({"kv_cache_spec_type": "MambaSpec", "kv_cache_group_id": 1}, [1]),
                    }
                    meta = types.SimpleNamespace(
                        remote_pcp_size=2,
                        remote_dcp_size=1,
                        remote_ptp_size=1,
                        remote_port=30000,
                        remote_block_ids=([3], [4]),
                        local_block_ids=local_blocks,
                        local_full_block_ids=tuple(),
                        num_external_tokens=0,
                        num_prompt_blocks=1,
                        num_computed_tokens=0,
                        remote_block_size=worker.block_size,
                        remote_engine_id="prefill",
                    )
                    worker._get_selected_pcp_rank = MagicMock(return_value=1)
                    ports, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))
                    self.assertEqual(ports, [[30001]])
                    self.assertEqual(local_ids, [([], [])])
                    self.assertEqual(remote_ids, [([], [])])
                    self.assertEqual(meta.local_block_ids, local_blocks)
                    self.assertEqual(meta.remote_block_ids, ([3], [4]))

    def test_zero_token_receive_keeps_remote_dcp_notification_ports(self):
        worker = self._build_non_cp_worker()
        worker.use_mla = True
        worker.handshake_port = 5000
        worker.block_size_scale = [[1], [1]]
        worker.kv_group2layeridx = {
            0: ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]),
            1: ({"kv_cache_spec_type": "MambaSpec", "kv_cache_group_id": 1}, [1]),
        }
        worker.local_remote_block_port_mapping = {"prefill": [[6000, 6001]]}
        worker.remote_port_send_num = {"prefill": {}}
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_ptp_size=2,
            remote_port=6000,
            remote_block_ids=([3], [4]),
            local_block_ids=[],
            num_external_tokens=0,
            num_prompt_blocks=1,
            num_computed_tokens=0,
            remote_block_size=worker.block_size,
            remote_engine_id="prefill",
        )
        ports, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))
        self.assertEqual({port for shard in ports for port in shard}, {6000, 6001})
        self.assertTrue(all(not any(groups) for groups in local_ids + remote_ids))

    def test_get_kv_split_metadata_non_cp_prefix_skip_and_trim(self):
        """No-CP: remote kernels are expanded, prefix-skipped by num_computed_tokens,
        and trimmed to the local count - all inside _get_kv_split_metadata now."""
        worker = self._build_non_cp_worker()
        worker.block_size_scale = [[1]]
        worker.kv_group2layeridx = {0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0])}

        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=1,
            remote_ptp_size=1,
            remote_port=30000,
            remote_block_ids=([3, 4, 5],),
            local_block_ids=([1, 2],),
            num_external_tokens=2 * worker.block_size,
            num_prompt_blocks=3,
            num_computed_tokens=worker.block_size,  # 1 prefix block -> skip first remote kernel
            remote_block_size=worker.block_size,
            remote_engine_id="e_non_cp",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping={},
        )

        ports, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))

        self.assertEqual(ports, [[30000]])
        # scale 1: remote kernels [3,4,5] -> skip 1 -> [4,5]; local [1,2]; min -> 2.
        self.assertEqual(local_ids, [([1, 2],)])
        self.assertEqual(remote_ids, [([4, 5],)])

    def test_serialized_cache_specs_preserve_transfer_geometry(self):
        specs = (
            AscendSlidingWindowMLASpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                sliding_window=128,
            ),
            *(
                AscendMLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=512,
                    dtype=torch.bfloat16,
                    tokens_per_state=ratio,
                )
                for ratio in (2, 128)
            ),
        )
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        for spec in specs:
            with self.subTest(spec=type(spec).__name__):
                group = types.SimpleNamespace(layer_names=["layer_0"], kv_cache_spec=spec)
                serialized = worker._serialize_kv_group_spec(group)
                # dtype must not collapse the entire dataclass into repr().
                self.assertEqual(serialized["kv_cache_spec"]["block_size"], 128)
                if isinstance(spec, AscendSlidingWindowMLASpec):
                    self.assertEqual(serialized["kv_cache_spec"]["sliding_window"], 128)
                else:
                    # Native block_size already counts original tokens;
                    # compression reduces rows within a page, not page count.
                    self.assertEqual(spec.num_states, 128 // spec.tokens_per_state)
                    self.assertEqual(worker._group_compress_ratio(serialized), 1)
                    meta = types.SimpleNamespace(
                        local_block_ids=([5, 6, 7],),
                        local_full_block_ids=([5, 6, 7],),
                        remote_block_ids=([36, 37, 38],),
                        num_computed_tokens=0,
                        num_external_tokens=290,
                        num_prompt_blocks=3,
                        remote_block_size=128,
                    )
                    self.assertEqual(
                        worker._get_kernel_block_ids([0], cast(ReqMeta, meta), 0, serialized),
                        ([5, 6, 7], [36, 37, 38]),
                    )

    def test_legacy_repr_spec_keeps_full_attention_mapping(self):
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        group_spec = {"kv_cache_spec_type": "FullAttentionSpec", "block_size": 128, "kv_cache_spec": "legacy repr"}
        meta = types.SimpleNamespace(
            local_block_ids=([5],),
            local_full_block_ids=([5],),
            remote_block_ids=([36],),
            num_computed_tokens=0,
            num_external_tokens=128,
            num_prompt_blocks=1,
            remote_block_size=128,
        )
        self.assertEqual(worker._get_kernel_block_ids([0], cast(ReqMeta, meta), 0, group_spec), ([5], [36]))

    def test_circular_state_pages_keep_their_physical_block_ids(self):
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        spec = CircularBufferSpec(block_size=32, num_kv_heads=1, head_size=512, dtype=torch.float32)
        group = types.SimpleNamespace(layer_names=["layer_0"], kv_cache_spec=spec)
        serialized = worker._serialize_kv_group_spec(group)
        meta = types.SimpleNamespace(
            local_block_ids=([1000],),
            local_full_block_ids=([1000],),
            remote_block_ids=([10000],),
            num_computed_tokens=0,
            num_external_tokens=290,
            num_prompt_blocks=3,
            remote_block_size=128,
        )
        self.assertEqual(
            worker._get_kernel_block_ids([0], cast(ReqMeta, meta), 0, serialized),
            ([1000], [10000]),
        )

    def test_non_cp_sliding_window_tail_uses_absolute_prompt_positions(self):
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        group_spec = {
            "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
            "block_size": 128,
            "kv_cache_spec": {"layer_0": {"sliding_window": 128}},
        }
        # The sender clips SWA tables to their non-null window tail. The
        # receiver retains the absolute positions in its full block table.
        for prompt_blocks, full_ids, local_ids, remote_ids, num_tokens in (
            (3, [0, 5, 6], [5, 6], [36, 37], 290),
            (3, [0, 5, 6], [5, 6], [35, 36, 37], 256),
            (8, [0] * 6 + [5, 6], [5, 6], [36, 37], 1000),
        ):
            with self.subTest(num_tokens=num_tokens):
                meta = types.SimpleNamespace(
                    local_block_ids=(local_ids,),
                    local_full_block_ids=(full_ids,),
                    remote_block_ids=(remote_ids,),
                    num_computed_tokens=0,
                    num_external_tokens=num_tokens,
                    num_prompt_blocks=prompt_blocks,
                    remote_block_size=128,
                )
                local, remote = worker._get_kernel_block_ids([0], cast(ReqMeta, meta), 0, group_spec)
                expected_local = local_ids if num_tokens != 256 else [5]
                expected_remote = [36, 37] if num_tokens != 256 else [36]
                self.assertEqual(local, expected_local)
                self.assertEqual(remote, expected_remote)

    def test_non_cp_rejects_insufficient_remote_pages(self):
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        for window, full_ids, remote_ids, num_tokens in (
            (0, [5, 6], [36], 256),
            (128, [0] * 6 + [5, 6], [37], 1000),
        ):
            with self.subTest(sliding_window=window):
                group_spec = {
                    "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
                    "block_size": 128,
                    "kv_cache_spec": {"layer_0": {"sliding_window": window}},
                }
                meta = types.SimpleNamespace(
                    local_block_ids=([5, 6],),
                    local_full_block_ids=(full_ids,),
                    remote_block_ids=(remote_ids,),
                    num_computed_tokens=0,
                    num_external_tokens=num_tokens,
                    num_prompt_blocks=len(full_ids),
                    remote_block_size=128,
                )
                with self.assertRaisesRegex(ValueError, "Insufficient remote KV blocks for PD transfer"):
                    worker._get_kernel_block_ids([0], cast(ReqMeta, meta), 0, group_spec)

    def test_small_swa_pages_preserve_producer_geometry_in_handoff(self):
        producer = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
        producer.vllm_config = MockVllmConfig()
        producer.block_size = 128
        producer.group_transfer_info = [
            GroupTransferInfo(128, 0, False),
            GroupTransferInfo(8, 2, False),
        ]
        producer.dcp_size = producer.pcp_size = producer.tp_size = 1
        producer.engine_id = "producer"
        producer.side_channel_host = "127.0.0.1"
        producer.side_channel_port = 9000
        producer.multi_nodes_meta_mapping = {}
        producer._reqs_need_send = {}
        producer._reqs_need_recv = {}
        request = types.SimpleNamespace(
            request_id="small-swa",
            prompt_token_ids=list(range(63)),
            output_token_ids=[1],
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            kv_transfer_params={"do_remote_decode": True},
        )
        delayed, params = producer.request_finished(request, ([9, 99], [0] * 6 + [36, 37, 999]))
        self.assertTrue(delayed)
        self.assertIsNotNone(params)
        assert params is not None
        self.assertEqual(params["remote_block_ids"], ([9], [36, 37]))
        self.assertEqual(params["remote_group_page_tokens"], [128, 8])
        self.assertEqual(params["remote_group_first_pages"], [0, 6])
        metadata = MooncakeConnectorMetadata()
        metadata.add_new_req(
            request.request_id,
            ([49], [5, 6]),
            63,
            params,
            local_full_block_ids=([49], [0] * 6 + [5, 6]),
        )
        worker = self._build_non_cp_worker()
        worker.block_size = 128
        worker.block_size_scale = [[1]]
        group_spec = {
            "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
            "kv_cache_group_id": 1,
            "block_size": 8,
            "kv_cache_spec": {"layer_0": {"sliding_window": 8}},
        }
        self.assertEqual(
            worker._get_kernel_block_ids([0], metadata.requests[request.request_id], 0, group_spec),
            ([5, 6], [36, 37]),
        )

    def test_get_kv_split_metadata_non_cp_uses_compress_ratio(self):
        """No-CP: the per-group compress_ratio scales the prefix-skip offset."""
        worker = self._build_non_cp_worker()
        # block 16 stored as 2 kernels of 8 (scale 2).
        worker.block_size_scale = [[2]]
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "UniformTypeKVCacheSpecs",
                    "kv_cache_spec": {"layer_0": {"compress_ratio": 4}},
                },
                [0],
            )
        }

        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=1,
            remote_ptp_size=1,
            remote_port=30000,
            remote_block_ids=([3, 4],),
            local_block_ids=([1, 2],),
            num_external_tokens=2 * worker.block_size,
            num_prompt_blocks=3,
            # kernel token size = kernel_size(8) * compress_ratio(4) = 32 -> skip 1 kernel.
            num_computed_tokens=32,
            remote_block_size=worker.block_size,
            remote_engine_id="e_compress",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping={},
        )

        ports, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))

        self.assertEqual(ports, [[30000]])
        # local [1,2] -> kernels [2,3,4,5]; remote [3,4] -> kernels [6,7,8,9] -> skip 1 -> [7,8,9];
        # min -> 3 kernels.
        self.assertEqual(local_ids, [([2, 3, 4],)])
        self.assertEqual(remote_ids, [([7, 8, 9],)])

    def _build_worker_for_pd_case(self, case, tp_rank, pcp_rank=0, dcp_rank=0):
        with (
            patch.object(self.vllm_config.parallel_config, "tensor_parallel_size", case["decode_tp_size"]),
            patch.object(
                self.vllm_config.kv_transfer_config,
                "get_from_extra_config",
                side_effect=lambda k, d=None, case=case: {
                    "prefill": {
                        "tp_size": case["prefill_tp_size"],
                        "dp_size": 1,
                        "pp_size": case["prefill_pp_size"],
                    },
                    "decode": {"tp_size": case["decode_tp_size"], "dp_size": 1, "pp_size": 1},
                }.get(k, d),
            ),
        ):
            self.vllm_config.model_config.is_deepseek_mla = case["use_mla"]
            self.vllm_config.model_config.hf_text_config.num_key_value_heads = case["num_key_value_heads"]
            worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

        worker.use_mla = case["use_mla"]
        worker.use_sparse = False
        worker.num_key_value_heads = case["num_key_value_heads"]
        worker.tp_size = case["decode_tp_size"]
        worker.tp_rank = tp_rank
        worker.pcp_size = case["pcp_size"]
        worker.dcp_size = case["dcp_size"]
        worker.pcp_rank = pcp_rank
        worker.dcp_rank = dcp_rank
        worker.pp_rank = 0
        worker._prefill_tp_size = case["prefill_tp_size"]
        worker._prefill_pp_size = case["prefill_pp_size"]
        worker._decode_tp_size = case["decode_tp_size"]
        worker.local_remote_block_port_mapping = {}
        worker.remote_port_send_num = {}
        worker.side_channel_port = 5000
        worker.handshake_port = worker.side_channel_port + (worker.pp_rank + pcp_rank) * worker.tp_size + tp_rank
        worker.block_size_scale = [[1], [1]]
        worker.kv_group2layeridx = {
            0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0]),
            1: ({"kv_cache_spec_type": "FullAttentionSpec"}, [1]),
        }
        return worker

    def _assert_group_pull_finish_flags(self, ports, group_pulls, expected_group_ids):
        self.assertEqual(len(group_pulls), len(ports))
        finish_count_by_group = {group_id: 0 for group_id in expected_group_ids}

        for shard_idx, (remote_ports, port_group_pulls) in enumerate(zip(ports, group_pulls)):
            self.assertEqual(len(port_group_pulls), len(remote_ports))
            for remote_port_idx, pulls in enumerate(port_group_pulls):
                self.assertEqual({pull.group_id for pull in pulls}, expected_group_ids)
                for pull in pulls:
                    self.assertEqual(
                        pull.is_group_transfer_end,
                        pull.remote_tp_offset == pull.num_group_pulls - 1,
                        f"port={remote_ports[remote_port_idx]}, group={pull.group_id}, "
                        f"offset={pull.remote_tp_offset}, num_pulls={pull.num_group_pulls}",
                    )
                    if pull.is_group_transfer_end:
                        finish_count_by_group[pull.group_id] += 1

                if len(remote_ports) == 1:
                    expected_offset = shard_idx % pulls[0].num_group_pulls
                else:
                    expected_offset = remote_port_idx % pulls[0].num_group_pulls
                self.assertTrue(all(pull.remote_tp_offset == expected_offset for pull in pulls))

        self.assertTrue(
            all(count > 0 for count in finish_count_by_group.values()),
            f"Each group should have at least one pull-finish marker: {finish_count_by_group}",
        )

    def _assert_hybrid_group_pull_finish_flags(self, ports, group_pulls, expected_group_ids, expected_finishes):
        self.assertEqual(len(group_pulls), len(ports))
        finish_count_by_group = {group_id: 0 for group_id in expected_group_ids}
        seen_group_ids = set()

        for remote_ports, port_group_pulls in zip(ports, group_pulls):
            self.assertEqual(len(port_group_pulls), len(remote_ports))
            for remote_port, pulls in zip(remote_ports, port_group_pulls):
                self.assertTrue(pulls, f"remote port {remote_port} should pull at least one group")
                for pull in pulls:
                    self.assertIn(pull.group_id, expected_group_ids)
                    seen_group_ids.add(pull.group_id)
                    self.assertEqual(
                        pull.is_group_transfer_end,
                        pull.remote_tp_offset == pull.num_group_pulls - 1,
                        f"port={remote_port}, group={pull.group_id}, offset={pull.remote_tp_offset}, "
                        f"num_pulls={pull.num_group_pulls}",
                    )
                    if pull.is_group_transfer_end:
                        finish_count_by_group[pull.group_id] += 1

        self.assertEqual(seen_group_ids, expected_group_ids)
        self.assertEqual(finish_count_by_group, expected_finishes)

    def test_pd_disaggregated_split_cross_covers_prefix_tp_cp_pp(self):
        cases: list[dict[str, Any]] = [
            {
                "name": "gqa_tp_unequal_remote_cp_pp_unequal",
                "use_mla": False,
                "num_key_value_heads": 2,
                "prefill_tp_size": 8,
                "decode_tp_size": 4,
                "prefill_pp_size": 2,
                "remote_pcp_size": 1,
                "remote_dcp_size": 4,
                "pcp_size": 1,
                "dcp_size": 2,
                "remote_block_ids": ([10, 11], [10, 11]),
                "local_block_ids": ([20, 21], [20, 21]),
                "num_prompt_blocks": 6,
                "num_external_blocks": 4,
            },
            {
                "name": "mla_tp_unequal_decode_cp_unequal",
                "use_mla": True,
                "num_key_value_heads": 1,
                "prefill_tp_size": 8,
                "decode_tp_size": 4,
                "prefill_pp_size": 1,
                "remote_pcp_size": 1,
                "remote_dcp_size": 4,
                "pcp_size": 1,
                "dcp_size": 2,
                "remote_block_ids": ([30, 31, 32], [30, 31, 32]),
                "local_block_ids": ([40, 41], [40, 41]),
                "num_prompt_blocks": 5,
                "num_external_blocks": 4,
            },
        ]

        for case in cases:
            for tp_rank in range(case["decode_tp_size"]):
                for pcp_rank in range(case["pcp_size"]):
                    for dcp_rank in range(case["dcp_size"]):
                        with self.subTest(
                            case=case["name"],
                            tp_rank=tp_rank,
                            pcp_rank=pcp_rank,
                            dcp_rank=dcp_rank,
                        ):
                            worker = self._build_worker_for_pd_case(case, tp_rank, pcp_rank, dcp_rank)
                            meta = types.SimpleNamespace(
                                remote_pcp_size=case["remote_pcp_size"],
                                remote_dcp_size=case["remote_dcp_size"],
                                remote_ptp_size=case["prefill_tp_size"],
                                remote_port=30000,
                                remote_block_ids=case["remote_block_ids"],
                                local_block_ids=case["local_block_ids"],
                                num_external_tokens=case["num_external_blocks"] * worker.block_size,
                                num_prompt_blocks=case["num_prompt_blocks"],
                                remote_block_size=worker.block_size,
                                remote_engine_id=f"remote_{case['name']}_{tp_rank}_{pcp_rank}_{dcp_rank}",
                                remote_host="localhost",
                                remote_multi_nodes_meta_mapping={},
                            )

                            ports, local_ids, remote_ids = worker._get_kv_split_metadata("req_pd", meta)
                            group_pulls = worker._get_group_pulls_metadata(
                                "req_pd",
                                ports,
                                case["prefill_tp_size"],
                                30000,
                                case["remote_pcp_size"],
                                case["remote_dcp_size"],
                            )

                            self.assertEqual(len(ports), len(local_ids))
                            self.assertEqual(len(local_ids), len(remote_ids))
                            # Expansion now happens in _get_kv_split_metadata (scale 1 =>
                            # kernel == block), so each shard carries only the kernels it
                            # writes. The rank's external blocks are partitioned across
                            # shards, so the per-shard local lengths sum to the per-rank
                            # external block count.
                            per_rank_external_blocks = case["num_external_blocks"] // (
                                case["pcp_size"] * case["dcp_size"]
                            )
                            self.assertEqual(sum(len(ids[0]) for ids in local_ids), per_rank_external_blocks)
                            self._assert_group_pull_finish_flags(ports, group_pulls, {0, 1})

    def test_pd_disaggregated_hybrid_dcp_shards_attention_and_final_state(self):
        case = dict(
            use_mla=False,
            num_key_value_heads=1,
            prefill_tp_size=4,
            decode_tp_size=2,
            prefill_pp_size=1,
            pcp_size=1,
            dcp_size=1,
        )
        for tp_rank in range(2):
            with self.subTest(tp_rank=tp_rank):
                worker = self._build_worker_for_pd_case(case, tp_rank)
                worker._is_hma_required = True
                worker.kv_group2layeridx[1] = ({"kv_cache_spec_type": "MambaSpec"}, [1])
                meta = types.SimpleNamespace(
                    remote_pcp_size=1,
                    remote_dcp_size=2,
                    remote_ptp_size=4,
                    remote_port=31000,
                    remote_block_ids=([10, 11, 12], [30]),
                    local_block_ids=([20, 21, 22, 23, 24], [40]),
                    num_external_tokens=80,
                    num_prompt_blocks=5,
                    num_computed_tokens=0,
                    remote_block_size=16,
                    remote_engine_id="prefill",
                    remote_host="localhost",
                    remote_multi_nodes_meta_mapping={},
                )

                ports, local_ids, remote_ids = worker._get_kv_split_metadata("req-dcp", cast(ReqMeta, meta))
                group_pulls = worker._get_group_pulls_metadata("req-dcp", ports, 4, 31000, 1, 2)

                self.assertEqual(sorted(block for ids in local_ids for block in ids[0]), [20, 21, 22, 23, 24])
                self.assertEqual([ids[1] for ids in local_ids], [[], [40]])
                self.assertEqual([ids[1] for ids in remote_ids], [[], [30]])
                self._assert_hybrid_group_pull_finish_flags(ports, group_pulls, {0, 1}, {0: 2, 1: 1})
                state_ports = {
                    port for port, pulls in zip(ports[-1], group_pulls[-1]) if any(pull.group_id == 1 for pull in pulls)
                }
                self.assertEqual(state_ports, {31000 + tp_rank * 2, 31001 + tp_rank * 2})

    def test_pd_disaggregated_hybrid_prefix_tp_and_pp_unequal(self):
        for tp_rank in range(2):
            with self.subTest(tp_rank=tp_rank):
                with patch.object(
                    self.vllm_config.kv_transfer_config,
                    "get_from_extra_config",
                    side_effect=lambda k, d=None: {
                        "prefill": {"tp_size": 4, "dp_size": 1, "pp_size": 2},
                        "decode": {"tp_size": 2, "dp_size": 1, "pp_size": 1},
                    }.get(k, d),
                ):
                    self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
                    self.vllm_config.model_config.is_deepseek_mla = False
                    self.vllm_config.model_config.hf_text_config.num_key_value_heads = 8
                    worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

                worker._is_hma_required = True
                worker.use_mla = False
                worker.use_sparse = False
                worker.num_key_value_heads = 8
                worker.tp_size = 2
                worker.tp_rank = tp_rank
                worker.pcp_size = 1
                worker.dcp_size = 1
                worker._decode_tp_size = 2
                worker._prefill_tp_size = 4
                worker._prefill_pp_size = 2
                worker.block_size_scale = [[1], [1], [1]]
                worker.kv_group2layeridx = {
                    0: (
                        {
                            "kv_cache_spec_type": "FullAttentionSpec",
                            "kv_cache_spec": {"num_kv_heads": 8},
                        },
                        [0, 1],
                    ),
                    1: ({"kv_cache_spec_type": "MambaSpec"}, [2]),
                }

                meta = types.SimpleNamespace(
                    remote_pcp_size=1,
                    remote_dcp_size=1,
                    remote_ptp_size=4,
                    remote_port=31000,
                    remote_block_ids=([50, 51, 52], [60, 61, 62]),
                    local_block_ids=([70, 71], [80, 81, 82]),
                    num_external_tokens=3 * worker.block_size,
                    num_prompt_blocks=4,
                    num_computed_tokens=0,
                    remote_block_size=worker.block_size,
                    remote_engine_id=f"remote_hybrid_{tp_rank}",
                    remote_host="localhost",
                    remote_multi_nodes_meta_mapping={},
                )

                ports, local_ids, remote_ids = worker._get_kv_split_metadata("req_hybrid", cast(ReqMeta, meta))
                group_pulls = worker._get_group_pulls_metadata(
                    "req_hybrid", ports, 4, 31000, meta.remote_pcp_size, meta.remote_dcp_size
                )

                # Attention (group 0) is now expanded + min-trimmed in metadata: D holds 2
                # external blocks [70,71], so the 3 remote blocks are trimmed to [50,51].
                # Mamba (group 1) keeps the full logical state.
                self.assertEqual(local_ids, [([70, 71], [80, 81, 82])])
                self.assertEqual(remote_ids, [([50, 51], [60, 61, 62])])
                self.assertGreater(len(ports[0]), 1)
                for port, pulls in zip(ports[0], group_pulls[0]):
                    self.assertTrue(all(pull.prefill_pp_rank == (port - 31000) // 4 for pull in pulls))
                self._assert_hybrid_group_pull_finish_flags(
                    ports,
                    group_pulls,
                    expected_group_ids={0, 1},
                    expected_finishes={0: worker._prefill_pp_size, 1: worker._prefill_pp_size},
                )

    def test_start_load_kv_replica_routing_and_completion(self):
        """D pulls and P completion tracking must agree across layouts and batches."""
        cases = [
            (1, 2, 2, "gqa"),
            (2, 2, 2, "gqa"),
            (2, 2, 1, "gqa"),
            (1, 4, 2, "mla"),
            (2, 4, 2, "mla"),
            (1, 4, 2, "hybrid"),
            (2, 4, 2, "hybrid"),
        ]
        for pcp_size, prefill_tp_size, decode_tp_size, layout in cases:
            with self.subTest(
                pcp_size=pcp_size, prefill_tp_size=prefill_tp_size, decode_tp_size=decode_tp_size, layout=layout
            ):
                case = dict(
                    use_mla=layout != "gqa",
                    num_key_value_heads=8 if layout == "gqa" else 1,
                    prefill_tp_size=prefill_tp_size,
                    decode_tp_size=decode_tp_size,
                    prefill_pp_size=1,
                    pcp_size=1,
                    dcp_size=1,
                )
                decoders = [self._build_worker_for_pd_case(case, rank) for rank in range(decode_tp_size)]
                senders = {}
                for pcp_rank in range(pcp_size):
                    for tp_rank in range(prefill_tp_size):
                        sender = self._build_worker_for_pd_case(
                            {**case, "decode_tp_size": prefill_tp_size, "pcp_size": pcp_size}, tp_rank, pcp_rank
                        )
                        sender._decode_tp_size = decode_tp_size
                        sender.kv_send_thread = KVCacheSendingThread.__new__(KVCacheSendingThread)
                        sender.kv_send_thread.task_tracker = KVCacheTaskTracker()
                        senders[31000 + pcp_rank * prefill_tp_size + tp_rank] = sender

                for worker in [*decoders, *senders.values()]:
                    worker._is_hma_required = layout == "hybrid"
                    worker.enable_sfa_dcp_replicated_indexer = False
                    worker.kv_group2layeridx[0][0]["kv_cache_spec"] = {"num_kv_heads": case["num_key_value_heads"]}
                    if layout == "hybrid":
                        worker.kv_group2layeridx[1] = ({"kv_cache_spec_type": "MambaSpec"}, [1])
                    worker.block_size_scale = [[2], [1]]
                for worker in decoders:
                    worker.kv_recv_thread = MagicMock()

                # Reuse workers across requests; D and P have different request IDs.
                for request_id in ("req-0", "req-1", "req-2", "req-3"):
                    with self.subTest(request_id=request_id):
                        metadata = MooncakeConnectorMetadata()
                        metadata.add_new_req(
                            request_id=f"decode-{request_id}",
                            local_block_ids=([20, 21], [40, 41, 42]),
                            num_external_tokens=32,
                            kv_transfer_params=dict(
                                remote_request_id=request_id,
                                remote_engine_id="prefill",
                                remote_host="prefill-host",
                                remote_port=31000,
                                remote_pcp_size=pcp_size,
                                remote_dcp_size=1,
                                remote_ptp_size=prefill_tp_size,
                                remote_block_ids=([10, 11, 12], [30, 31, 32]),
                                remote_block_size=16,
                                num_prompt_blocks=3,
                                num_computed_tokens=16,
                            ),
                        )
                        metadata.reqs_in_batch = {f"decode-{request_id}"}
                        source_ports = set()
                        for decoder in decoders:
                            decoder.kv_recv_thread.reset_mock()
                            decoder.start_load_kv(metadata)
                            pulls = [call.kwargs for call in decoder.kv_recv_thread.add_request.call_args_list]
                            self.assertTrue(pulls)
                            self.assertEqual(sum(pull["all_task_done"] for pull in pulls), 1)
                            group_pulls = [group for pull in pulls for group in pull["group_pulls"]]
                            for group_id in (0, 1):
                                group = [pull for pull in group_pulls if pull.group_id == group_id]
                                num_pulls = (
                                    prefill_tp_size // decode_tp_size
                                    if layout == "gqa" or (layout == "hybrid" and group_id == 1)
                                    else 1
                                )
                                self.assertEqual(
                                    sorted((pull.remote_tp_offset, pull.is_group_transfer_end) for pull in group),
                                    [(offset, offset == num_pulls - 1) for offset in range(num_pulls)],
                                )
                            for pull in pulls:
                                source_ports.add(pull["remote_handshake_port"])
                                self.assertEqual(pull["remote_request_id"], request_id)
                                self.assertEqual(
                                    pull["local_block_ids"],
                                    ([40, 41, 42, 43], [40, 41, 42] if layout == "hybrid" else [40, 41]),
                                )
                                self.assertEqual(
                                    pull["remote_block_ids"],
                                    ([22, 23, 24, 25], [30, 31, 32] if layout == "hybrid" else [31, 32]),
                                )
                                if layout == "hybrid" and pcp_size == 1:
                                    self.assertEqual(
                                        [
                                            pull["remote_port_send_num"][31000 + rank]["num"]
                                            for rank in range(prefill_tp_size)
                                        ],
                                        [1] * prefill_tp_size,
                                    )
                                else:
                                    self.assertIsNone(pull["remote_port_send_num"])
                                self.assertEqual(pull["shard_idx"], 0)

                        self.assertEqual(len({(port - 31000) // prefill_tp_size for port in source_ports}), 1)
                        self.assertTrue(source_ports.issubset(senders))
                        send_metadata = MooncakeConnectorMetadata()
                        send_metadata.reqs_in_batch = {request_id}
                        send_metadata.requests_to_send = {request_id: time.time()}
                        for port, sender in senders.items():
                            sender.start_load_kv(send_metadata)
                            tracker = sender.kv_send_thread.task_tracker
                            if port in source_ports:
                                self.assertEqual(tracker.get_and_clear_finished_requests(), set())
                                self.assertEqual(set(tracker.delayed_free_requests), {request_id})
                                # The selected source completes only after D's DONE message.
                                tracker.update_done_task_count(request_id)
                            self.assertEqual(tracker.get_and_clear_finished_requests(), {request_id})
                            self.assertEqual(tracker.get_and_clear_finished_requests(), set())
                            self.assertFalse(tracker.delayed_free_requests)
                            self.assertFalse(tracker.reqs_to_process)

    def test_hybrid_no_cp_uses_kv_cache_group_ids_for_split_transfer_groups(self):
        with patch.object(
            self.vllm_config.kv_transfer_config,
            "get_from_extra_config",
            side_effect=lambda k, d=None: {
                "prefill": {"tp_size": 4, "dp_size": 1, "pp_size": 1},
                "decode": {"tp_size": 2, "dp_size": 1, "pp_size": 1},
            }.get(k, d),
        ):
            self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
            self.vllm_config.model_config.is_deepseek_mla = False
            self.vllm_config.model_config.hf_text_config.num_key_value_heads = 8
            worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())

        worker._is_hma_required = True
        worker.use_mla = False
        worker.use_sparse = False
        worker.num_key_value_heads = 8
        worker.tp_size = 2
        worker.tp_rank = 0
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker.pcp_rank = 0
        worker.dcp_rank = 0
        worker._decode_tp_size = 2
        worker._prefill_tp_size = 4
        worker._prefill_pp_size = 1
        worker.side_channel_port = 5000
        worker.handshake_port = worker.side_channel_port + worker.tp_rank
        worker.local_remote_block_port_mapping = {}
        worker.remote_port_send_num = {}
        worker.block_size_scale = [[1], [1], [1]]
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "FullAttentionSpec",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {"num_kv_heads": 1},
                },
                [0],
            ),
            1: (
                {
                    "kv_cache_spec_type": "FullAttentionSpec",
                    "kv_cache_group_id": 0,
                    "kv_cache_spec": {"num_kv_heads": 8},
                },
                [1],
            ),
            2: (
                {
                    "kv_cache_spec_type": "MambaSpec",
                    "kv_cache_group_id": 1,
                },
                [2],
            ),
        }

        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=1,
            remote_ptp_size=4,
            remote_port=31000,
            remote_block_ids=([50, 51, 52, 53], [60, 61, 62, 63]),
            local_block_ids=([70, 71, 72, 73], [80, 81, 82, 83]),
            num_external_tokens=4 * worker.block_size,
            num_prompt_blocks=4,
            num_computed_tokens=0,
            remote_engine_id="remote_hybrid_split_transfer_groups",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping={},
            remote_block_size=16,
        )

        ports, local_ids, remote_ids = worker._get_kv_split_metadata("req_hybrid_split", cast(ReqMeta, meta))

        self.assertEqual(len(ports), 1)
        self.assertEqual(local_ids, [([70, 71, 72, 73], [80, 81, 82, 83])])
        self.assertEqual(remote_ids, [([50, 51, 52, 53], [60, 61, 62, 63])])

    def test_dcp_split_transfer_groups_use_kv_cache_group_id(self):
        """DCP metadata is cache-group indexed, not transfer-group indexed."""
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker._is_hma_required = True
        worker.use_mla = True
        worker.use_sparse = False
        worker.num_key_value_heads = 1
        worker.tp_size = 8
        worker.tp_rank = 5
        worker.pcp_size = 1
        worker.dcp_size = 8
        worker.pcp_rank = 0
        worker.dcp_rank = 5
        worker._decode_tp_size = 8
        worker._prefill_tp_size = 8
        worker._prefill_pp_size = 1
        worker.block_size = 128
        worker.side_channel_port = 5000
        worker.handshake_port = worker.side_channel_port + worker.tp_rank
        worker.local_remote_block_port_mapping = {}
        worker.remote_port_send_num = {}
        worker.block_size_scale = [[1], [], [8]]
        # GLM-5.2 exposes more than one Mooncake transfer group for one KV
        # cache manager group. SFA and MLA belong to transformer layer 0 but
        # use independent physical metadata layers with scales 8 and 1.
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "AscendSFAIndexerCacheSpec",
                    "kv_cache_group_id": 0,
                },
                [2],
            ),
            1: (
                {
                    "kv_cache_spec_type": "MLAAttentionSpec",
                    "kv_cache_group_id": 0,
                },
                [0],
            ),
        }

        remote_blocks = list(range(1, 27))
        local_blocks = list(range(101, 127))
        remote_mapping = {
            str(offset): {
                "host": f"host-{offset}",
                "engine_id": f"engine-{offset}",
                "handshake_port": 31000 + offset,
            }
            for offset in range(8)
        }
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=8,
            remote_ptp_size=8,
            remote_port=31000,
            remote_block_ids=(remote_blocks,),
            local_block_ids=(local_blocks,),
            num_external_tokens=26262,
            num_prompt_blocks=206,
            num_computed_tokens=0,
            remote_engine_id="issue-13934-prefill",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping=remote_mapping,
            remote_block_size=128,
        )

        ports, local_ids, remote_ids = worker._get_kv_split_metadata("issue-13934", cast(ReqMeta, meta))

        self.assertEqual(ports, [[31005]])
        expanded_local_blocks = [kernel for block in local_blocks for kernel in range(block * 8, block * 8 + 8)]
        expanded_remote_blocks = [kernel for block in remote_blocks for kernel in range(block * 8, block * 8 + 8)]
        self.assertEqual(local_ids, [(expanded_local_blocks, local_blocks)])
        self.assertEqual(remote_ids, [(expanded_remote_blocks, remote_blocks)])

    def test_get_tp_num_need_pulls(self):
        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.num_key_value_heads = 8

        worker.vllm_config.model_config.is_deepseek_mla = True
        tp_num_need_pulls = worker._get_tp_num_need_pulls(prefill_tp_size=4)
        self.assertEqual(tp_num_need_pulls, 1)

        worker.vllm_config.model_config.is_deepseek_mla = False
        tp_num_need_pulls = worker._get_tp_num_need_pulls(prefill_tp_size=4)
        self.assertEqual(tp_num_need_pulls, 2)

        tp_num_need_pulls = worker._get_tp_num_need_pulls(prefill_tp_size=None)
        self.assertEqual(tp_num_need_pulls, 1)

    def test_start_load_kv_puts_replicated_indexer_on_existing_transfer_port(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False),
            speculative_config=None,
        )
        worker.block_size_scale = [[1], [1]]
        worker.kv_send_thread = None
        worker.kv_recv_thread = MagicMock()
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker._prefill_tp_size = 4
        worker.kv_group2layeridx = {
            0: ({"kv_cache_spec_type": "AscendMLAAttentionSpec"}, [0]),
            1: ({"kv_cache_spec_type": "AscendSFAIndexerCacheSpec"}, [2]),
        }
        worker.remote_port_send_num = {"remote_engine": {31001: {"num": 1, "host": "localhost"}}}
        worker._get_sfa_replicate_k_block_ids = MagicMock(return_value=(([40],), ([20],)))
        worker._get_kv_split_metadata = MagicMock(
            return_value=(
                [[31001], [31003]],
                [([10],), ([11],)],
                [([30],), ([31],)],
            )
        )
        worker._get_group_pulls_metadata = MagicMock(
            return_value=[
                [[GroupPull(group_id=g, remote_tp_offset=0, num_group_pulls=1) for g in (0, 1)]],
                [[GroupPull(group_id=g, remote_tp_offset=0, num_group_pulls=1) for g in (0, 1)]],
            ]
        )
        worker._get_remote_host_info_by_port = MagicMock(return_value=("localhost", "remote_engine"))
        meta = types.SimpleNamespace(
            remote_request_id="remote_req",
            remote_engine_id="remote_engine",
            remote_host="localhost",
            remote_port=31000,
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_ptp_size=4,
            remote_multi_nodes_meta_mapping={},
            remote_block_size=16,
            local_block_ids=([10],),
            remote_block_ids=([30],),
            num_computed_tokens=0,
            num_external_tokens=16,
            do_virtual=False,
        )
        metadata = types.SimpleNamespace(reqs_in_batch=["req"], requests={"req": meta})

        worker.start_load_kv(cast(MooncakeConnectorMetadata, metadata))

        add_request_calls = worker.kv_recv_thread.add_request.call_args_list
        self.assertEqual(len(add_request_calls), 2)
        for request_call in add_request_calls:
            self.assertIsNone(request_call.kwargs["planning_error"])
        self.assertEqual(add_request_calls[0].kwargs["remote_handshake_port"], 31001)
        self.assertEqual(add_request_calls[0].kwargs["local_block_ids_replicate_k"], ([40],))
        self.assertEqual(add_request_calls[0].kwargs["remote_block_ids_replicate_k"], ([20],))
        self.assertEqual(add_request_calls[1].kwargs["remote_handshake_port"], 31003)
        self.assertIsNone(add_request_calls[1].kwargs["local_block_ids_replicate_k"])
        self.assertIsNone(add_request_calls[1].kwargs["remote_block_ids_replicate_k"])
        self.assertEqual([pull.group_id for pull in add_request_calls[0].kwargs["group_pulls"]], [0, 1])
        self.assertEqual([pull.group_id for pull in add_request_calls[1].kwargs["group_pulls"]], [0])

    def test_start_load_kv_passes_send_counts_for_hybrid_non_cp(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.vllm_config = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False),
            speculative_config=None,
        )
        worker.block_size_scale = [[1], [1]]
        worker.kv_group2layeridx = {
            0: ({"kv_cache_spec_type": "FullAttentionSpec"}, [0]),
            1: ({"kv_cache_spec_type": "MambaSpec"}, [1]),
        }
        worker.kv_send_thread = None
        worker.kv_recv_thread = MagicMock()
        worker._prefill_tp_size = 8
        worker._is_hma_required = True
        send_counts = {31001: {"num": 2, "host": "localhost"}}
        worker.remote_port_send_num = {}
        worker._get_hybrid_remote_port_send_num = MagicMock(return_value=send_counts)
        worker._get_sfa_replicate_k_block_ids = MagicMock(return_value=(tuple(), tuple()))
        worker._get_kv_split_metadata = MagicMock(return_value=([[31001]], [([10], [20])], [([30], [40])]))
        worker._get_group_pulls_metadata = MagicMock(
            return_value=[[[GroupPull(group_id=0, remote_tp_offset=0, num_group_pulls=1)]]]
        )
        worker._get_remote_host_info_by_port = MagicMock(return_value=("localhost", "remote_engine"))
        meta = types.SimpleNamespace(
            remote_request_id="remote_req",
            remote_engine_id="remote_engine",
            remote_host="localhost",
            remote_port=31000,
            remote_pcp_size=1,
            remote_dcp_size=1,
            remote_ptp_size=8,
            remote_multi_nodes_meta_mapping={},
            remote_block_size=16,
            local_block_ids=([10], [20]),
            remote_block_ids=([30], [40]),
            num_computed_tokens=0,
            num_external_tokens=16,
            do_virtual=False,
        )
        metadata = types.SimpleNamespace(reqs_in_batch=["req"], requests={"req": meta})

        worker.start_load_kv(cast(MooncakeConnectorMetadata, metadata))

        worker.kv_recv_thread.add_request.assert_called_once()
        self.assertIsNone(worker.kv_recv_thread.add_request.call_args.kwargs["planning_error"])
        worker._get_hybrid_remote_port_send_num.assert_called_once_with("remote_req", meta, 8)
        self.assertIs(
            worker.kv_recv_thread.add_request.call_args.kwargs["remote_port_send_num"],
            send_counts,
        )

    def test_hybrid_remote_port_send_num_counts_all_decode_senders(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.tp_size = 4
        worker._prefill_pp_size = 1
        worker.vllm_config = self.vllm_config
        ranks_by_decode_tp = {
            0: [0, 1],
            1: [2, 3, 5],
            2: [2, 4, 5],
            3: [6, 7],
        }
        worker._get_hybrid_remote_rank_group_pulls = MagicMock(
            side_effect=lambda _req_id, _prefill_tp_size, decode_tp_rank: (
                ranks_by_decode_tp[decode_tp_rank],
                {},
            )
        )
        worker._get_remote_host_info_by_port = MagicMock(
            side_effect=lambda _base, port, host, engine_id, _mapping: (f"{host}-{port}", engine_id)
        )
        meta = types.SimpleNamespace(
            remote_port=30000,
            remote_host="127.0.0.1",
            remote_engine_id="remote_engine",
            remote_multi_nodes_meta_mapping={},
        )

        send_num = worker._get_hybrid_remote_port_send_num("test", cast(ReqMeta, meta), 8)

        self.assertEqual(
            [send_num[30000 + rank]["num"] for rank in range(8)],
            [1, 1, 2, 1, 1, 2, 1, 1],
        )
        self.assertEqual(send_num[30007]["host"], "127.0.0.1-30007")

    def test_get_kv_split_metadata_dp1_remote_port_send_num_uses_absolute_ports(self):
        self.vllm_config.kv_transfer_config.kv_port = 30000
        self.vllm_config.model_config.is_deepseek_mla = True
        self.vllm_config.kv_transfer_config.get_from_extra_config.side_effect = lambda k, d: {
            "prefill": {"tp_size": 8, "dp_size": 2, "pp_size": 1},
            "decode": {"tp_size": 4, "dp_size": 4, "pp_size": 1},
        }.get(k, d)

        worker = MooncakeConnectorWorker(self.vllm_config, self.engine_id, MockKVCacheConfig())
        worker.use_mla = True
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker.tp_size = 4
        worker.tp_rank = 0
        worker.pcp_rank = 0
        worker.dcp_rank = 0
        worker.side_channel_port = 40000
        worker.handshake_port = 40000
        worker.local_remote_block_port_mapping = {}
        worker.remote_port_send_num = {}
        worker.block_size = 16
        worker.num_key_value_heads = 1
        worker.use_sparse = False
        worker.block_size_scale = [[1]]
        worker.kv_group2layeridx = {
            0: (
                {
                    "kv_cache_spec_type": "FullAttentionSpec",
                    "layer_names": ["model.layers.0.self_attn"],
                },
                [0],
            )
        }

        remote_mapping = {
            str(offset): {
                "host": f"host-{offset}",
                "engine_id": f"engine-{offset}",
                "handshake_port": 30000 + offset,
            }
            for offset in range(8, 16)
        }
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=8,
            remote_ptp_size=8,
            remote_port=30008,
            remote_block_ids=(list(range(100, 103)),),
            local_block_ids=(list(range(200, 224)),),
            num_external_tokens=24 * worker.block_size,
            num_prompt_blocks=24,
            num_computed_tokens=0,
            remote_engine_id="remote_engine",
            remote_host="localhost",
            remote_multi_nodes_meta_mapping=remote_mapping,
            remote_block_size=16,
        )

        ports, _, _ = worker._get_kv_split_metadata("req_dp1", cast(ReqMeta, meta))
        remote_port_send_num = worker.remote_port_send_num[meta.remote_engine_id]

        self.assertEqual([port for shard in ports for port in shard], list(range(30008, 30016)))
        self.assertEqual(set(remote_port_send_num), set(range(30008, 30016)))
        self.assertNotIn(30016, remote_port_send_num)
        self.assertEqual(remote_port_send_num[30008]["host"], "host-8")
        self.assertEqual(remote_port_send_num[30015]["host"], "host-15")
        self.assertEqual(
            worker._get_remote_host_info_by_port(30008, 30015, "localhost", "remote_engine", remote_mapping),
            ("host-15", "engine-15"),
        )

    def test_get_sfa_replicated_indexer_block_ids_uses_full_blocks_for_prefix(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.enable_sfa_dcp_replicated_indexer = True
        worker.use_sfa_sparse = True
        worker.pcp_size = 1
        worker.dcp_size = 2
        worker.block_size = 16
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_block_ids=([10, 11],),
            local_block_ids=([20],),
            local_full_block_ids=([19, 20],),
            num_external_tokens=32,
            num_prompt_blocks=3,
            num_computed_tokens=16,
        )

        local_ids, remote_ids = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))

        self.assertEqual(local_ids, ([39, 40],))
        self.assertEqual(remote_ids, ([21, 22],))

    def test_get_sfa_replicated_indexer_block_ids_ignores_empty_regular_kv_shard(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.enable_sfa_dcp_replicated_indexer = True
        worker.use_sfa_sparse = True
        worker.pcp_size = 1
        worker.dcp_size = 2
        worker.block_size = 16
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_block_ids=([10],),
            local_block_ids=([],),
            local_full_block_ids=([20],),
            num_external_tokens=16,
            num_prompt_blocks=1,
            num_computed_tokens=0,
        )

        local_ids, remote_ids = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))

        self.assertEqual(local_ids, ([40],))
        self.assertEqual(remote_ids, ([20],))

    def test_get_sfa_replicated_indexer_block_ids_when_only_remote_enables_dcp(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.enable_sfa_dcp_replicated_indexer = False
        worker.use_sfa_sparse = True
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker.block_size = 16
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_block_ids=([10],),
            local_block_ids=([20, 21],),
            local_full_block_ids=([20, 21],),
            num_external_tokens=32,
            num_prompt_blocks=2,
            num_computed_tokens=0,
        )

        local_ids, remote_ids = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))

        self.assertEqual(local_ids, ([20, 21],))
        self.assertEqual(remote_ids, ([20, 21],))

    def test_mrv2_pcp_dcp_transfers_follow_global_block_ownership(self):
        for remote_dcp in (2, 16):
            for local_dcp in (1, 8):
                for rank in range(local_dcp):
                    with self.subTest(remote_dcp=remote_dcp, local_dcp=local_dcp, rank=rank):
                        worker = self._build_non_cp_worker()
                        worker.use_mla = True
                        worker.use_sfa_sparse = True
                        worker.enable_sfa_dcp_replicated_indexer = True
                        worker.tp_size = worker._prefill_tp_size = 8
                        worker.tp_rank = worker.dcp_rank = rank
                        worker.dcp_size = local_dcp
                        worker.pcp_size = 1
                        worker.pcp_rank = 0
                        worker.handshake_port = worker.side_channel_port + rank
                        worker.local_remote_block_port_mapping = {}
                        worker.remote_port_send_num = {}
                        worker.block_size_scale = [[1]]
                        worker.kv_group2layeridx = {0: ({"kv_cache_spec_type": "MLAAttentionSpec"}, [0])}
                        meta = types.SimpleNamespace(
                            remote_pcp_size=2,
                            remote_dcp_size=remote_dcp,
                            remote_ptp_size=8,
                            remote_port=30000,
                            remote_block_ids=(list(range(100, 100 + math.ceil(33 / remote_dcp))),),
                            local_block_ids=(list(range(200, 200 + math.ceil(33 / local_dcp))),),
                            local_full_block_ids=(list(range(200, 200 + math.ceil(33 / local_dcp))),),
                            num_external_tokens=33 * worker.block_size,
                            num_prompt_blocks=33,
                            num_computed_tokens=0,
                            remote_block_size=worker.block_size,
                            remote_engine_id="pcp_test",
                            remote_host="localhost",
                            remote_multi_nodes_meta_mapping={},
                        )
                        ports, local_ids, remote_ids = worker._get_kv_split_metadata("pcp", cast(ReqMeta, meta))
                        seen = []
                        for shard_ports, dst, src in zip(ports, local_ids, remote_ids):
                            self.assertEqual(len(shard_ports), 1)
                            offset = shard_ports[0] - meta.remote_port
                            source_cp_rank = ((offset % 8) * 2 + offset // 8) % remote_dcp
                            for local_block, remote_block in zip(dst[0], src[0]):
                                global_block = (remote_block - 100) * remote_dcp + source_cp_rank
                                self.assertEqual(global_block % local_dcp, rank)
                                self.assertEqual(local_block, 200 + global_block // local_dcp)
                                seen.append(global_block)
                        self.assertEqual(sorted(seen), list(range(rank, 33, local_dcp)))
                        local_index, remote_index = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))
                        self.assertEqual(local_index, (list(range(200 * local_dcp, 200 * local_dcp + 33)),))
                        self.assertEqual(remote_index, (list(range(100 * remote_dcp, 100 * remote_dcp + 33)),))
                        pulls = worker._get_dcp_shard_pulls(ports, 8, 30000, remote_pcp_size=2)
                        self.assertTrue(
                            all(p.prefill_pp_rank == 0 for shard in pulls for group in shard for p in group)
                        )

    def test_sfa_replicated_indexer_cp_ratio(self):
        for remote_cp, local_cp in ((8, 2), (2, 8), (4, 4), (6, 4), (0, 4), (4, 0)):
            with self.subTest(remote_cp=remote_cp, local_cp=local_cp):
                worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
                worker.enable_sfa_dcp_replicated_indexer = True
                worker.use_sfa_sparse = True
                worker.pcp_size = 1
                worker.dcp_size = local_cp
                worker.block_size = 16
                meta = types.SimpleNamespace(
                    remote_pcp_size=1,
                    remote_dcp_size=remote_cp,
                    remote_block_ids=([10, 11, 12, 13],),
                    local_block_ids=([20, 21, 22, 23],),
                    local_full_block_ids=([20, 21, 22, 23],),
                    num_external_tokens=128,
                    num_prompt_blocks=8,
                    num_computed_tokens=0,
                )
                if (remote_cp, local_cp) in ((6, 4), (0, 4), (4, 0)):
                    with self.assertRaisesRegex(AssertionError, "one divisible by the other"):
                        worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))
                else:
                    local_ids, remote_ids = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))
                    self.assertEqual(local_ids, (list(range(20 * local_cp, 20 * local_cp + 8)),))
                    self.assertEqual(remote_ids, (list(range(10 * remote_cp, 10 * remote_cp + 8)),))

    def test_decode_only_dcp_checks_each_cache_group_type(self):
        for spec_type in ("MLAAttentionSpec", "AscendMLAAttentionSpec", "FullAttentionSpec"):
            with self.subTest(spec_type=spec_type):
                worker = self._build_non_cp_worker()
                worker.dcp_size = 2
                worker.dcp_rank = 0
                worker.block_size_scale = [[1], [1]]
                worker.kv_group2layeridx = {
                    0: ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]),
                    1: ({"kv_cache_spec_type": spec_type, "kv_cache_group_id": 1}, [1]),
                }
                meta = types.SimpleNamespace(
                    remote_pcp_size=1,
                    remote_dcp_size=1,
                    remote_ptp_size=1,
                    remote_port=30000,
                    remote_block_size=16,
                    local_block_ids=([20], [30]),
                    local_full_block_ids=([20], [30]),
                    remote_block_ids=([100, 101], [200, 201]),
                    num_external_tokens=32,
                    num_prompt_blocks=2,
                    num_computed_tokens=0,
                )
                if spec_type in ("MLAAttentionSpec", "AscendMLAAttentionSpec"):
                    _, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))
                    self.assertEqual(local_ids, [([20], [30])])
                    self.assertEqual(remote_ids, [([100], [200])])
                else:
                    with self.assertRaisesRegex(NotImplementedError, f"{spec_type} in transfer group 1"):
                        worker._get_kv_split_metadata("r", cast(ReqMeta, meta))

    def test_decode_only_dcp_keeps_kda_state_and_tp_owners(self):
        for state_first in (False, True):
            for prefill_tp in (2, 4):
                for rank in range(2):
                    for prompt_blocks in (1, 5):
                        with self.subTest(
                            state_first=state_first, prefill_tp=prefill_tp, rank=rank, prompt_blocks=prompt_blocks
                        ):
                            worker = self._build_non_cp_worker()
                            worker._is_hma_required = True
                            worker.use_mla = True
                            worker.dcp_size = worker.tp_size = 2
                            worker.dcp_rank = worker.tp_rank = rank
                            worker._prefill_tp_size = prefill_tp
                            worker._prefill_pp_size = 1
                            worker.block_size_scale = [[2], [1]]
                            mla = (0, ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]))
                            state = (1, ({"kv_cache_spec_type": "MambaSpec", "kv_cache_group_id": 1}, [1]))
                            worker.kv_group2layeridx = dict([state, mla] if state_first else [mla, state])
                            meta = types.SimpleNamespace(
                                remote_pcp_size=1,
                                remote_dcp_size=1,
                                remote_ptp_size=prefill_tp,
                                remote_port=30000,
                                remote_block_size=16,
                                num_computed_tokens=0,
                                num_prompt_blocks=prompt_blocks,
                                remote_block_ids=(list(range(100, 100 + prompt_blocks)), [200]),
                                local_block_ids=([20, 21, 22], [30]),
                                num_external_tokens=prompt_blocks * worker.block_size,
                                # State uses its transfer IDs, not the attention prefix-cache view.
                                local_full_block_ids=([20, 21, 22], [99]),
                            )
                            ports, local_ids, remote_ids = worker._get_kv_split_metadata("k3", cast(ReqMeta, meta))
                            selected = range(rank, prompt_blocks, 2)
                            self.assertEqual(
                                local_ids[0][0], [2 * (20 + g // 2) + k for g in selected for k in range(2)]
                            )
                            self.assertEqual(remote_ids[0][0], [2 * (100 + g) + k for g in selected for k in range(2)])
                            self.assertEqual(local_ids[0][1], [30])
                            self.assertEqual(remote_ids[0][1], [200])
                            _, owners = worker._get_hybrid_remote_rank_group_pulls("k3", prefill_tp)
                            pulls = worker._get_group_pulls_metadata("k3", ports, prefill_tp, 30000, 1, 1)
                            self.assertEqual(pulls, [[owners[port - 30000] for port in ports[0]]])
                            state_ports = {
                                port
                                for port, groups in zip(ports[0], pulls[0])
                                if any(group.group_id == 1 for group in groups)
                            }
                            self.assertEqual(
                                state_ports,
                                {30000 + rank * (prefill_tp // 2) + offset for offset in range(prefill_tp // 2)},
                            )

    def test_decode_only_dcp_empty_receive_preserves_completion(self):
        for sparse in (False, True):
            for remote_pcp_size in (1, 2):
                for rank in range(8):
                    with self.subTest(sparse=sparse, pcp=remote_pcp_size, rank=rank):
                        worker = self._build_non_cp_worker()
                        worker.use_mla = True
                        worker.use_sfa_sparse = sparse
                        worker.enable_sfa_dcp_replicated_indexer = sparse
                        worker.dcp_size = 8
                        worker.dcp_rank = rank
                        worker.kv_send_thread = None
                        worker.kv_recv_thread = MagicMock()
                        worker._get_selected_pcp_rank = MagicMock(return_value=remote_pcp_size - 1)
                        worker.block_size_scale = [[2], [8]]
                        worker.kv_group2layeridx = {
                            0: ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]),
                        }
                        if sparse:
                            worker.kv_group2layeridx[1] = (
                                {"kv_cache_spec_type": "AscendSFAIndexerCacheSpec", "kv_cache_group_id": 0},
                                [1],
                            )
                        metadata = MooncakeConnectorMetadata()
                        metadata.add_new_req(
                            request_id="rejected",
                            local_block_ids=([],),
                            local_full_block_ids=([],),
                            num_external_tokens=0,
                            kv_transfer_params=dict(
                                remote_request_id="prefill-request",
                                remote_engine_id="prefill",
                                remote_host="localhost",
                                remote_port=30000,
                                remote_pcp_size=remote_pcp_size,
                                remote_dcp_size=1,
                                remote_ptp_size=1,
                                remote_block_ids=([1],),
                                remote_block_size=worker.block_size,
                                num_prompt_blocks=1,
                            ),
                        )

                        worker.start_load_kv(metadata)

                        worker.kv_recv_thread.add_request.assert_called_once()
                        receive = worker.kv_recv_thread.add_request.call_args.kwargs
                        empty_ids: tuple[list[int], ...] = ([], []) if sparse else ([],)
                        self.assertEqual(receive["local_block_ids"], empty_ids)
                        self.assertEqual(receive["remote_block_ids"], empty_ids)
                        self.assertEqual(receive["remote_handshake_port"], 30000 + remote_pcp_size - 1)
                        self.assertEqual(receive["remote_request_id"], "prefill-request")
                        self.assertTrue(receive["all_task_done"])
                        self.assertIsNone(receive["local_block_ids_replicate_k"])
                        self.assertIsNone(receive["remote_block_ids_replicate_k"])

    def test_sfa_decode_only_dcp_maps_global_blocks_to_each_rank(self):
        for rank, remote_pcp_size in ((rank, pcp) for rank in range(8) for pcp in (1, 2)):
            for prompt_blocks, prefix_blocks in ((1, 0), (17, 0), (17, 9)):
                with self.subTest(rank=rank, pcp=remote_pcp_size, prompt=prompt_blocks, prefix=prefix_blocks):
                    worker = self._build_non_cp_worker()
                    worker.use_sfa_sparse = True
                    worker.enable_sfa_dcp_replicated_indexer = True
                    worker.dcp_size = 8
                    worker.dcp_rank = rank
                    worker._get_selected_pcp_rank = MagicMock(return_value=remote_pcp_size - 1)
                    worker.block_size_scale = [[2], [8]]
                    worker.kv_group2layeridx = {
                        0: ({"kv_cache_spec_type": "MLAAttentionSpec", "kv_cache_group_id": 0}, [0]),
                        1: ({"kv_cache_spec_type": "AscendSFAIndexerCacheSpec", "kv_cache_group_id": 0}, [1]),
                    }
                    meta = types.SimpleNamespace(
                        remote_pcp_size=remote_pcp_size,
                        remote_dcp_size=1,
                        remote_ptp_size=1,
                        remote_port=30000,
                        remote_block_ids=(list(range(100, 100 + prompt_blocks)),),
                        local_block_ids=([20, 21, 22],),
                        local_full_block_ids=([20, 21, 22],),
                        num_external_tokens=(prompt_blocks - prefix_blocks) * 16,
                        num_prompt_blocks=prompt_blocks,
                        num_computed_tokens=prefix_blocks * 16,
                        remote_block_size=16,
                        remote_engine_id="sfa_p1_d8",
                        remote_host="localhost",
                        remote_multi_nodes_meta_mapping={},
                    )
                    ports, local_ids, remote_ids = worker._get_kv_split_metadata("r", cast(ReqMeta, meta))
                    selected = [g for g in range(prefix_blocks, prompt_blocks) if g % 8 == rank]
                    self.assertEqual(ports, [[30000 + remote_pcp_size - 1]])
                    self.assertEqual(local_ids, [([2 * (20 + g // 8) + k for g in selected for k in range(2)], [])])
                    self.assertEqual(remote_ids, [([2 * (100 + g) + k for g in selected for k in range(2)], [])])
                    local_index, remote_index = worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))
                    self.assertEqual(local_index, ([160 + g for g in range(prefix_blocks, prompt_blocks)],))
                    self.assertEqual(remote_index, ([100 + g for g in range(prefix_blocks, prompt_blocks)],))

    def test_get_sfa_replicated_indexer_block_ids_requires_full_blocks_for_prefix(self):
        worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
        worker.enable_sfa_dcp_replicated_indexer = True
        worker.use_sfa_sparse = True
        worker.pcp_size = 1
        worker.dcp_size = 2
        worker.block_size = 16
        meta = types.SimpleNamespace(
            remote_pcp_size=1,
            remote_dcp_size=2,
            remote_block_ids=([10, 11],),
            local_block_ids=([20],),
            local_full_block_ids=tuple(),
            num_external_tokens=32,
            num_prompt_blocks=3,
            num_computed_tokens=16,
        )

        with self.assertRaises(AssertionError):
            worker._get_sfa_replicate_k_block_ids(cast(ReqMeta, meta))


@pytest.mark.parametrize("payload", ["tokens", "embeds", "missing"])
@pytest.mark.parametrize("guard", ["normal", "already-truncated", "single-token", "no-params"])
def test_prefill_truncation_preserves_payload_and_is_idempotent(payload, guard):
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.kv_cache_config = types.SimpleNamespace(hash_block_size=2)
    scheduler.vllm_config = types.SimpleNamespace(num_hash_lookahead_tokens=1)
    count = 1 if guard == "single-token" else 3
    tokens = list(range(count))
    embeds = torch.arange(count * 2).reshape(count, 2)
    params = None if guard == "no-params" else {"_p_side_truncated": guard == "already-truncated"}
    request = types.SimpleNamespace(
        kv_transfer_params=params,
        prompt_token_ids=tokens.copy() if payload == "tokens" else None,
        prompt_embeds=embeds.clone() if payload == "embeds" else None,
        _all_token_ids=tokens.copy(),
        num_prompt_tokens=count,
        max_tokens=16,
        truncate_block_hashes=MagicMock(),
    )

    should_truncate = guard == "normal" and payload != "missing"
    for _ in range(2):  # Preemption/reschedule must not drop a second token.
        scheduler._truncate_request_for_prefill(request)
        expected = tokens[:-1] if should_truncate else tokens
        assert request._all_token_ids == expected
        assert request.num_prompt_tokens == len(expected)
        assert request.max_tokens == (1 if should_truncate else 16)
        if should_truncate:
            request.truncate_block_hashes.assert_called_once_with(2, 1)
        else:
            request.truncate_block_hashes.assert_not_called()
        if payload == "tokens":
            assert request.prompt_token_ids == expected
        if payload == "embeds":
            assert torch.equal(request.prompt_embeds, embeds[: len(expected)])
        assert request.kv_transfer_params == (
            None if params is None else {"_p_side_truncated": should_truncate or guard == "already-truncated"}
        )


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("tokens", [0, 1, 2, 32])
def test_state_prefill_token_count_boundary(truncate, tokens):
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.need_truncate = truncate
    assert scheduler._state_prefill_token_count(tokens) == (tokens - 1 if truncate and tokens > 1 else tokens)


@pytest.mark.parametrize("mode", ["empty", "legacy", "pp-key", "invalid-pp-key"])
def test_worker_handshake_mapping_preserves_previous_entries_and_updates_atomically(mode):
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.vllm_config = types.SimpleNamespace(kv_transfer_config=types.SimpleNamespace(kv_port=6000))
    original = {"9": {"host": "old-host", "engine_id": "old-engine", "handshake_port": 6009}}
    scheduler.multi_nodes_meta_mapping = original.copy()
    metadata = {}
    if mode != "empty":
        key = 2 if mode == "legacy" else (0, 1, 2)
        metadata[key] = make_agent_metadata(
            local_ip="new-host", engine_id="new-engine", handshake_port=6002 if mode == "pp-key" else 0
        )
    if mode == "invalid-pp-key":
        # Even if an earlier entry is valid, a later invalid entry must not
        # publish a partial mapping to the next request.
        metadata = {1: make_agent_metadata(local_ip="other-host"), **metadata}
        with pytest.raises(ValueError, match="missing handshake_port"):
            scheduler.set_xfer_handshake_metadata(metadata)
        assert scheduler.multi_nodes_meta_mapping == original
    else:
        scheduler.set_xfer_handshake_metadata(metadata)
        expected = original.copy()
        if mode != "empty":
            expected["2"] = {"host": "new-host", "engine_id": "new-engine", "handshake_port": 6002}
        assert scheduler.multi_nodes_meta_mapping == expected


@pytest.mark.parametrize("finish_order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_recv_completion_waits_for_all_submitted_pulls(finish_order):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.request_task_counts_lock = threading.Lock()
    receiver.request_task_counts = defaultdict(int)
    receiver.finished_request_markers = set()
    for index in range(3):
        receiver._mark_request_task_submitted({"request_id": "r", "all_task_done": index == 2})
    completions = [receiver._mark_request_task_done("r", index == 2) for index in finish_order]
    assert completions == [False, False, True]
    assert not receiver.request_task_counts
    assert not receiver.finished_request_markers
    # A subsequent request must not inherit the preceding completion marker.
    receiver._mark_request_task_submitted({"request_id": "next", "all_task_done": False})
    assert receiver._mark_request_task_done("next", False) is False
    receiver._mark_request_task_submitted({"request_id": "next", "all_task_done": True})
    assert receiver._mark_request_task_done("next", True) is True


@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("has_ports", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_unused_remote_ports_are_notified_once_by_primary_receiver(primary, has_ports, reverse):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.side_channel_port = 6000 if primary else 6001
    receiver.local_handshake_port = 6000
    receiver.request_task_counts_lock = threading.Lock()
    receiver.request_task_counts = defaultdict(int)
    receiver.finished_request_markers = set()
    receiver.request_queue = MagicMock()
    receiver.task_tracker = MagicMock()
    receiver._is_failed_recv_request = MagicMock(return_value=False)
    receiver._transfer_kv_cache_all_groups = MagicMock()
    receiver._reformat_pending_kv_caches = MagicMock()
    sent = []
    receiver._send_done_recv_signal = lambda *args: sent.append(args)
    ports = {7000: {"num": 0, "host": "idle-peer"}, 7001: {"num": 2, "host": "busy-peer"}} if has_ports else {}
    shards = [
        dict(
            request_id="local",
            remote_request_id="r",
            remote_host="busy-peer",
            remote_handshake_port=7001,
            remote_port_send_num=ports,
            all_task_done=last,
        )
        for last in (False, True)
    ]
    for shard in shards:
        receiver._mark_request_task_submitted(shard)
    for shard in reversed(shards) if reverse else shards:
        receiver._handle_request(shard)
    assert sent.count(("r", "idle-peer", 7000, ports)) == int(primary and has_ports)
    assert sent.count(("r", "busy-peer", 7001, ports)) == 2
    assert not receiver.request_task_counts and not receiver.finished_request_markers
    receiver.task_tracker.update_done_task_count.assert_called_once_with("local")


@pytest.mark.parametrize("awaiting_kvs", [False, True])
@pytest.mark.parametrize("transfer_failed", [False, True])
def test_receive_completion_contract_is_preserved(awaiting_kvs, transfer_failed):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver._is_failed_recv_request = MagicMock(side_effect=[False, transfer_failed])
    receiver._transfer_kv_cache_all_groups = MagicMock()
    receiver._mark_request_task_done = MagicMock(return_value=True)
    receiver.pending_reformat_lock = threading.Lock()
    receiver.pending_reformat = {"r": object()}
    receiver._reformat_pending_kv_caches = MagicMock()
    receiver._clear_failed_recv_request = MagicMock()
    receiver.task_tracker = MagicMock()
    receiver.request_queue = MagicMock()
    receiver._send_done_signal_to_free_remote_port = MagicMock()
    receiver._send_done_recv_signal = MagicMock()
    meta = {
        "request_id": "r",
        "remote_request_id": "remote-r",
        "remote_host": "host",
        "remote_handshake_port": 1,
        "remote_port_send_num": {},
        "all_task_done": True,
        "awaiting_kvs": awaiting_kvs,
    }
    receiver._handle_request(meta)
    if transfer_failed:
        receiver._reformat_pending_kv_caches.assert_not_called()
    else:
        receiver._reformat_pending_kv_caches.assert_called_once_with("r")
    if awaiting_kvs:
        receiver.task_tracker.update_done_task_count.assert_called_once_with("r")
    else:
        receiver.task_tracker.update_done_task_count.assert_called_once_with("r", report_completion=False)
    receiver.request_queue.task_done.assert_called_once()
    receiver._send_done_recv_signal.assert_called_once()


@pytest.mark.parametrize("hybrid", [False, True])
def test_key_only_indexer_skips_kv_reformat(hybrid):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.is_hma_required = hybrid
    receiver.kv_group2layeridx = {
        0: ({"kv_cache_spec_type": "AscendSFAIndexerCacheSpec"}, [0]),
        1: ({"kv_cache_spec_type": "FullAttentionSpec"}, [1]),
    }
    config = types.SimpleNamespace(enable_kv_nz=False, enable_transpose_kv_cache_by_block=False)
    with (
        patch.object(pull_reformat, "get_ascend_config", return_value=config),
        patch.object(receiver, "_get_group_kv_caches", return_value=[]) as lookup,
    ):
        receiver._apply_kv_cache_reformat([(0, [[1]], 2, [0]), (1, [[2]], 2, [1])])
    lookup.assert_called_once_with(1, [1])


@pytest.mark.parametrize("pulls", [1, 2, 4])
def test_head_reformat_preserves_token_head_order_at_scatter_boundary(monkeypatch, pulls):
    """Validate PD's CPU reshape arithmetic, not the external NPU scatter op."""
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.block_size = 2
    blocks, heads, dim = 2, 4, 2
    source = torch.arange(blocks * 2 * heads * dim).reshape(blocks * 2, heads, dim)
    slots = torch.tensor([6, 7, 2, 3], dtype=torch.int32)
    k_cache, v_cache = torch.zeros(1), torch.zeros(1)
    captured = []
    monkeypatch.setattr(pull_reformat.torch_npu, "npu_scatter_pa_kv_cache", lambda **kwargs: captured.append(kwargs))
    receiver._cat_kv_cache(k_cache, v_cache, source, source + 1000, pulls, blocks, blocks * 2, slots, heads)
    # Scalar indexing oracle independent of the implementation's view/transpose.
    expected = torch.empty_like(source)
    width = heads * dim // pulls
    flat = source.flatten()
    for block in range(blocks):
        for token in range(2):
            for pull in range(pulls):
                offset = ((block * pulls + pull) * 2 + token) * width
                expected[block * 2 + token].flatten()[pull * width : (pull + 1) * width] = flat[offset : offset + width]
    assert len(captured) == 1
    assert torch.equal(captured[0]["key"], expected)
    assert torch.equal(captured[0]["value"], expected + 1000)
    assert captured[0]["key_cache"] is k_cache
    assert captured[0]["value_cache"] is v_cache
    assert captured[0]["slot_mapping"] is slots
    assert captured[0]["cache_mode"] == "Norm"


if __name__ == "__main__":
    unittest.main()
