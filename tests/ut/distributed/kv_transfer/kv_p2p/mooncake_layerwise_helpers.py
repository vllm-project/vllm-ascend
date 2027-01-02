# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for Mooncake V1 layerwise scheduler and transfer tests."""

import queue
import threading
from concurrent.futures import Future
from contextlib import closing, contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import httpx
import torch
from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    LayerMetadata,
    LayerwiseAgentMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import MetaserverClient
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.scheduler import (
    MooncakeLayerwiseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import (
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


def make_worker(request_blocks=None, *, consumer=True):
    request_blocks = request_blocks or {}
    with patch.object(layerwise_threads, "get_ip", return_value="127.0.0.1"):
        receiver = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=30000,
            tp_size=1,
            pd_head_ratio=1,
            local_engine_id="decoder",
            metadata=LayerwiseAgentMetadata(te_rpc_port=30001, layer_metadata={}),
            ready_event=threading.Event(),
        )

    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=consumer, is_kv_producer=not consumer)
    )
    worker.kv_send_layer_thread = None
    worker.total_layers = 1
    worker.num_kv_cache_groups = len(next(iter(request_blocks.values()))) if request_blocks else 1
    worker.kv_recv_layer_thread = receiver
    worker.request_map = {request_id: request_id + "-12345678" for request_id in request_blocks}
    worker._recving_metadata = {
        worker.request_map[request_id]: cast(ReqMeta, SimpleNamespace(local_block_ids=blocks))
        for request_id, blocks in request_blocks.items()
    }
    worker.virtual_request = set()
    worker._invalid_block_ids = set()
    worker._request_by_generation = {}
    worker._pending_generation_results = {}
    worker._metaserver_no_dispatch_failures = set()
    return worker, receiver


def assert_receive_result(worker, request_id, *, failed=False):
    """Poll once. A pending receive must report neither completion nor failure."""
    result = worker.get_transfer_results()
    assert result.finished_recving == ({request_id} if request_id is not None else set())
    assert result.failed_recving == ({request_id} if failed else set())
    return result


def run_receiver(receiver, frames, on_reply):
    """Exercise the real msgpack/ROUTER handler without opening a socket."""
    with patch.object(layerwise_threads, "zmq_ctx") as context:
        sock = context.return_value.__enter__.return_value

        def poll(_timeout):
            if sock.recv_multipart.call_count < len(frames):
                return 1
            receiver.stop()
            return 0

        sock.poll.side_effect = poll
        sock.recv_multipart.side_effect = frames
        sock.send_multipart.side_effect = on_reply
        receiver.run()
    assert receiver.ready_event.is_set()
    assert receiver.fatal_error is None


def tensor_metadata(tensors):
    return LayerMetadata(
        tensor_group_idx=[0] * len(tensors),
        kv_caches_base_addr=[t.data_ptr() for t in tensors],
        block_len=[t[0].nbytes for t in tensors],
        block_size_scale=[1] * len(tensors),
        block_stride=[t.stride(0) * t.element_size() for t in tensors],
    )


def copy_transfer_bytes(descriptors, sources, destinations):
    """Copy only within known CPU allocations, even for malformed descriptors."""

    def region(tensors, address, size):
        for tensor in tensors:
            storage = tensor.untyped_storage()
            offset = address - storage.data_ptr()
            if 0 <= offset < offset + size <= storage.nbytes():
                return torch.as_tensor(storage, dtype=torch.uint8)[offset : offset + size]
        raise AssertionError(f"Transfer outside backing storage at {address:#x} for {size} bytes")

    for src, dst, size in zip(*descriptors, strict=True):
        region(destinations, dst, size).copy_(region(sources, src, size))


def make_sender(layer_metadata):
    sender = object.__new__(KVCacheSendingLayerThread)
    sender.pd_head_ratio = 1
    sender.total_layers = len(layer_metadata)
    sender.layer_metadata = layer_metadata
    sender.failed_reqs = set()
    sender.send_queue = queue.Queue()
    sender.reuse_completion_callback = None
    sender.callback_func = MagicMock()
    return sender


@contextmanager
def capture_notifications(producer=None):
    """Capture actual wire messages and ACK each one without opening a socket."""
    if producer is None:
        producer = object.__new__(MooncakeLayerwiseConnectorWorker)
        producer.side_channel_host = "prefill"
        producer.handshake_port = 30000
        producer.timeout = 0.01
    with patch.object(worker_module, "zmq_ctx") as context, patch.object(worker_module, "ensure_zmq_send") as send:
        sock = context.return_value.__enter__.return_value
        sock.poll.return_value = True
        sock.recv.return_value = b"ACK"
        yield producer, send


def make_facade(worker=None, *, scheduler=None):
    connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    connector.connector_worker = worker
    connector.connector_scheduler = scheduler
    return connector


def make_scheduler(request_ids, *, aborted=False):
    scheduler: Any = Scheduler.__new__(Scheduler)
    scheduler.requests = {
        request_id: SimpleNamespace(
            request_id=request_id,
            status=RequestStatus.FINISHED_ABORTED if aborted else RequestStatus.WAITING_FOR_REMOTE_KVS,
            num_computed_tokens=16,
            num_tokens=32,
            num_preemptions=0,
        )
        for request_id in request_ids
    }
    scheduler.connector = MagicMock()
    scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    scheduler.kv_cache_manager = MagicMock()
    scheduler.recompute_kv_load_failures = True
    scheduler._kv_transfer_req_ids = set(scheduler.requests)
    scheduler.queued_workload_tally = None
    scheduler.failed_recving_kv_req_ids = set()
    scheduler.finished_recving_kv_req_ids = set()
    scheduler._aborted_kv_loads = set(scheduler.requests) if aborted else set()
    scheduler.prefix_replay_tokens = 0
    scheduler._set_kv_fetch_stage = MagicMock()
    scheduler._reserve_parked = MagicMock()
    scheduler._load_restores_replay_window = MagicMock(return_value=True)
    scheduler._free_blocks = MagicMock()
    return scheduler


def make_producer(rank, *, tp=1, pcp=1, dcp=1, heads=1, layers=None, drafts=None):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts) if drafts is not None else None,
    )
    worker.attn_resharding_group_idx = set()
    worker.enable_kv_quant = worker.enable_c8_quant = False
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
    worker.current_layer = 0
    worker._cache_write_events = [None] * worker.total_layers
    worker.kv_send_layer_thread = None
    worker.resharding_stream = None
    worker.index_to_name = {i: [name] for i, name in enumerate(layers)}
    worker.layer_metadata = {name: LayerMetadata([i], [1000], [128], [1]) for i, name in enumerate(layers)}
    worker.sparse_sfa_c8_layers = set()
    worker.update_decoder_info = lambda req_id, req_meta: req_meta
    worker._pending_reuse_layers = set()
    worker._storage_send_errors = {}
    worker._init_layerwise_reuse_state()
    return worker


def make_metaserver_client(service=None):
    if service is None:
        return MetaserverClient(SimpleNamespace(kv_transfer_config=KVTransferConfig()))
    client = MetaserverClient.__new__(MetaserverClient)
    client._closed = False
    client._client = httpx.Client(transport=httpx.MockTransport(service))
    return client


class ControlledExecutor:
    """Run the real submitted callable at a deterministic point in the test."""

    def __init__(self):
        self.messages: list[dict] = []

    def submit(self, function, **kwargs):
        self.messages.append(kwargs["message"])
        self.future: Future[None] = Future()
        self.function = function
        self.kwargs = kwargs
        return self.future

    def run(self):
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            self.future.set_result(self.function(**self.kwargs))
        except Exception as error:
            self.future.set_exception(error)


def make_decoder_scheduler(block_size=128):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler.vllm_config = config
    scheduler.block_size = [block_size]
    scheduler.need_truncate = False
    scheduler.engine_id = "decoder"
    scheduler.side_channel_host = "127.0.0.1"
    scheduler.side_channel_port = 30000
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_send_layerwise = {}
    scheduler._cancelled_sends = []
    scheduler._metaserver_futures = {}
    scheduler.executor = cast(Any, ControlledExecutor())
    return scheduler


def make_receive_request(request_id="cmpl-user-aaaaaaaa", tokens=128, url="http://metaserver/v1/metaserver"):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=[0] * tokens,
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_prefill": True, "metaserver": url},
    )


def make_blocks(*groups):
    return KVCacheBlocks(tuple([KVCacheBlock(i) for i in ids] for ids in groups))


@contextmanager
def scheduler_worker(service, *, url="http://metaserver/v1/metaserver", allocate=True):
    scheduler = make_decoder_scheduler()
    worker, receiver = make_worker()
    worker.vllm_config = scheduler.vllm_config
    request = make_receive_request(url=url)
    with closing(make_metaserver_client(service)) as client:
        scheduler.metaserver_client = client
        if allocate:
            scheduler.update_state_after_alloc(request, make_blocks([7]), 128)
        yield scheduler, worker, receiver, request


def deliver_metadata(scheduler, worker):
    metadata = scheduler.build_connector_meta(SimpleNamespace())
    worker.prepare_layerwise_step(metadata)
    worker.start_load_kv(metadata)
    return metadata


def update_upstream(scheduler, request, results):
    upstream = make_scheduler([request.request_id], aborted=request.status == RequestStatus.FINISHED_ABORTED)
    upstream.connector = make_facade(scheduler=scheduler)
    upstream.requests[request.request_id] = request
    output = KVConnectorOutput(finished_recving=results.finished_recving, failed_recving=results.failed_recving)
    upstream._update_from_kv_xfer_finished(output)
    return upstream


def upstream_consume(scheduler, request, results, *, aborted):
    request.status = RequestStatus.FINISHED_ABORTED if aborted else RequestStatus.WAITING_FOR_REMOTE_KVS
    upstream = update_upstream(scheduler, request, results)
    if aborted:
        upstream._free_blocks.assert_called_once_with(request)
        assert not upstream._aborted_kv_loads
    else:
        assert upstream.finished_recving_kv_req_ids == {request.request_id}
    assert not scheduler._metaserver_futures
