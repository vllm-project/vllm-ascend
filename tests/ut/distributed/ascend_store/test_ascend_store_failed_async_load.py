# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A store hit whose asynchronous load failed is not offered to the same request again.

End to end on CPU, with kv_load_failure_policy='recompute'. One engine step here is
the real chain: Core `Scheduler.schedule()` with the real `AscendStoreConnector` in
both roles, the real `KVPoolWorker`, the real `KVCacheStoreRecvingThread` (a live
thread), the worker-side drain Core's `ActiveKVConnector.post_forward` performs, the
real `KVOutputAggregator`, and `Scheduler.update_from_output()`. Only the store is
fake: it copies real bytes between CPU tensors and its GET is scripted per call. The
model compute writes deterministic bytes into the blocks a step completes.

Core reschedules a request with zero computed tokens after its load failed. A key
stays visible to lookup while its GET fails, so the scheduler-side connector must
refuse the repeat lookup; otherwise the request is offered the same hit again on
every step, one GET per step, and never reaches a local recompute.
"""

from __future__ import annotations

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: on
import ctypes
import os
from collections.abc import Callable, Sequence
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.model_executor.models import ModelRegistry
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import _fake_opt_model_info
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import Backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str

BLOCK = 128
NUM_BLOCKS = 64
NUM_LAYERS = 4
PREFIX_A = list(range(4 * BLOCK))
PREFIX_B = list(range(1000, 1000 + 4 * BLOCK))
SAMPLED_TOKEN = 7
RC_FILE_READ_FAIL = -1102


def aligned_buffer(size):
    alignment = 2 * 1024 * 1024
    data = np.zeros(size + alignment, dtype=np.uint8)
    offset = -data.ctypes.data % alignment
    return torch.from_numpy(data[offset : offset + size])


class ScriptedStore(Backend):
    """The Store leaf API with real byte copies and a scripted GET.

    `behaviour` is called with the key list of every GET and returns the
    per-key codes (a negative code leaves that object unwritten), or None for
    a batch that failed as a whole, or raises.
    """

    payloads: dict[str, list[bytes]] = {}

    def __init__(self, parallel_config, **kwargs):
        self.regions = []
        self.get_calls: list[list[str]] = []
        self.behaviour: Callable[[list[str]], list[int] | None] = lambda keys: [0] * len(keys)

    def set_device(self):
        pass

    def register_buffer(self, buffers):
        self.regions.extend((buffer.address, buffer.size_bytes) for buffer in buffers)

    def check_address(self, addr, size):
        assert any(start <= addr and addr + size <= start + length for start, length in self.regions)

    def exists(self, keys):
        return [int(key in self.payloads) for key in keys]

    def put(self, keys, addrs, sizes, session_ids=None, *, memory_location=None):
        for key, row, lengths in zip(keys, addrs, sizes, strict=True):
            for addr, size in zip(row, lengths, strict=True):
                self.check_address(addr, size)
            self.payloads[key] = [ctypes.string_at(addr, size) for addr, size in zip(row, lengths, strict=True)]
        return [True] * len(keys)

    def get(self, keys, addrs, sizes, *, memory_location=None):
        self.get_calls.append(list(keys))
        codes = self.behaviour(keys)
        if codes is None:
            return None
        for index, (key, row, lengths) in enumerate(zip(keys, addrs, sizes, strict=True)):
            if codes[index] < 0:
                continue
            for addr, size, data in zip(row, lengths, self.payloads[key], strict=True):
                self.check_address(addr, size)
                assert len(data) == size
                ctypes.memmove(addr, data, size)
        return [int(code > 0) or code for code in codes]


def payload_value(tokens, end, name, plane):
    """What the model writes into the block ending at token `end`."""
    return (sum(tokens[:end]) + sum(name.encode()) + plane * 11) % 101 + 1


def make_vllm_config(policy: str, load_async: bool = True, layout: str = "single") -> VllmConfig:
    fake_weight_path = os.path.join(os.path.dirname(__file__), "..", "..", "_fake_weight")
    model_info = _fake_opt_model_info()
    with patch.object(ModelRegistry, "inspect_model_cls", return_value=(model_info, model_info.architecture)):
        model_config = ModelConfig(
            model=fake_weight_path,
            skip_tokenizer_init=True,
            hf_overrides={"num_hidden_layers": NUM_LAYERS},
        )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        max_model_len=1024,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    scheduler_config.async_scheduling = False
    scheduler_config.disable_hybrid_kv_cache_manager = False
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    if layout == "attention_mamba":
        cache_config.mamba_cache_mode = "align"
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        parallel_config=ParallelConfig(),
        speculative_config=None,
        cache_config=cache_config,
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_both",
            kv_connector_module_path="vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
            kv_connector_extra_config={"backend": "cpu", "load_async": load_async},
            kv_load_failure_policy=policy,
        ),
        device_config=DeviceConfig("cpu"),
    )


class Engine:
    """One scheduler, one worker process role, one scripted store."""

    def __init__(self, policy: str = "recompute", load_async: bool = True, layout: str = "single"):
        self.config = make_vllm_config(policy, load_async, layout)
        attention = lambda block_size=BLOCK: FullAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
        )
        layer_names = [f"model.layers.{index}.attn" for index in range(NUM_LAYERS)]
        if layout == "single":
            groups = [KVCacheGroupSpec(layer_names, attention())]
        elif layout == "two_attention":
            middle = len(layer_names) // 2
            groups = [
                KVCacheGroupSpec(layer_names[:middle], attention()),
                KVCacheGroupSpec(layer_names[middle:], attention(block_size=BLOCK // 2)),
            ]
        elif layout == "attention_mamba":
            attention_layers = [layer_names[index] for index in (0, 2)]
            mamba_layers = [layer_names[index] for index in (1, 3)]
            groups = [
                KVCacheGroupSpec(attention_layers, attention()),
                KVCacheGroupSpec(
                    mamba_layers,
                    LegacyMambaSpec(
                        block_size=BLOCK // 4,
                        shapes=((8,),),
                        dtypes=(torch.float32,),
                        mamba_cache_mode="align",
                    ),
                ),
            ]
        else:
            raise AssertionError(layout)
        self.layout = layout
        self.group_layer_names = [list(group.layer_names) for group in groups]
        self.group_block_sizes = [group.kv_cache_spec.block_size for group in groups]
        self.num_groups = len(groups)
        plan = KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
        )
        self.config.cache_config.num_gpu_blocks = NUM_BLOCKS
        plan.kv_transfer_config = self.config.kv_transfer_config
        self.block_size, self.hash_size = resolve_kv_cache_block_sizes(plan, self.config)
        plan = make_resolved_cache_config(self.config, plan)
        self.plan = plan

        self.caches = {}
        for group in groups:
            spec = group.kv_cache_spec
            for name in group.layer_names:
                if isinstance(spec, MambaSpec):
                    self.caches[name] = tuple(
                        aligned_buffer(int(np.prod((NUM_BLOCKS, *shape))) * torch.empty((), dtype=dtype).element_size())
                        .view(dtype)
                        .view(NUM_BLOCKS, *shape)
                        for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
                    )
                else:
                    shape = (NUM_BLOCKS, spec.block_size, 1, spec.head_size)
                    elements = 2 * int(np.prod(shape))
                    raw = aligned_buffer(elements * torch.empty((), dtype=spec.dtype).element_size())
                    self.caches[name] = tuple(raw.view(spec.dtype).view(2, *shape))

        self.worker = KVConnectorFactory.create_connector(self.config, KVConnectorRole.WORKER, plan)
        self.worker.register_kv_caches(self.caches)
        self.pool = self.worker.connector_worker
        self.store = self.pool.m_store
        self.scheduler = Scheduler(
            self.config,
            plan,
            StructuredOutputManager(self.config),
            block_size=self.block_size,
            hash_block_size=self.hash_size,
        )
        self.aggregator = KVOutputAggregator(expected_finished_count=1)
        self.step_no = 0
        self.timeline: list[dict] = []
        self.last_connector_output: KVConnectorOutput | None = None
        self._closed = False

    # -- requests ---------------------------------------------------------

    def request(self, req_id: str, tokens: list[int], max_tokens: int = 8) -> Request:
        request = Request(
            request_id=req_id,
            prompt_token_ids=list(tokens),
            sampling_params=SamplingParams(max_tokens=max_tokens),
            pooling_params=None,
            block_hasher=get_request_block_hasher(self.hash_size, sha256),
        )
        self.scheduler.add_request(request)
        return request

    def block_ids(self, request: Request) -> list[int]:
        return self.scheduler.kv_cache_manager.get_block_ids(request.request_id)[0]

    def free_blocks(self) -> int:
        return self.scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks

    # -- one engine step ---------------------------------------------------

    def step(self, track: Sequence[Request] = ()) -> SimpleNamespace:
        out = self.scheduler.schedule()
        meta = out.kv_connector_metadata
        self.worker.handle_preemptions(meta)
        self.worker.bind_connector_metadata(meta)
        # The model forward: every block the scheduled tokens complete is written.
        tables = {req_id: self.scheduler.requests[req_id] for req_id in out.num_scheduled_tokens}
        for req_id, num in out.num_scheduled_tokens.items():
            request = tables[req_id]
            self.compute(request, request.num_computed_tokens - num, request.num_computed_tokens)
        # post_forward: start the async loads, let the receive thread run, drain.
        self.worker.start_load_kv(SimpleNamespace() if out.total_num_scheduled_tokens else None)
        self.wait_recv_idle()
        self.worker.wait_for_save()
        self.pool.wait_for_previous_save()
        output = self.drain(out, tables)
        self.scheduler.update_from_output(out, output)
        self.worker.clear_connector_metadata()
        self.step_no += 1
        self.record(out, track)
        return out

    def compute(self, request: Request, start: int, end: int):
        tokens = list(request.all_token_ids) + list(request.spec_token_ids)
        table = self.scheduler.kv_cache_manager.get_block_ids(request.request_id)
        for group_id, group_layers in enumerate(self.group_layer_names):
            group_table = table[group_id]
            group_block_size = self.group_block_sizes[group_id]
            for name in group_layers:
                for plane, tensor in enumerate(self.caches[name]):
                    for index, block_id in enumerate(group_table):
                        if block_id and start < (index + 1) * group_block_size <= end:
                            tensor[block_id].fill_(payload_value(tokens, (index + 1) * group_block_size, name, plane))

    def wait_recv_idle(self):
        thread = self.pool.kv_recv_thread
        if thread is None or not thread.is_alive():
            return
        thread.request_queue.join()
        if thread._fatal_error is not None:
            # A crashed handler acknowledges its item before run() publishes
            # the failure; a poll racing that gap sees it one step later.
            thread.join(timeout=10)
            assert not thread.is_alive()

    def drain(self, out, tables) -> ModelRunnerOutput:
        """Core ActiveKVConnector.post_forward (vllm/v1/worker/gpu/kv_connector.py)."""
        transfer = self.worker.get_transfer_results(out.finished_req_ids)
        connector_output = KVConnectorOutput(
            finished_sending=transfer.finished_sending or None,
            finished_recving=transfer.finished_recving or None,
            failed_recving=transfer.failed_recving,
            invalid_block_ids=self.worker.get_block_ids_with_load_errors(),
            kv_connector_worker_meta=self.worker.build_connector_worker_meta(),
        )
        self.last_connector_output = connector_output
        reqs = [tables[req_id] for req_id in out.num_scheduled_tokens]
        sampled = [[] if req.num_computed_tokens < len(req.prompt_token_ids) else [SAMPLED_TOKEN] for req in reqs]
        output = ModelRunnerOutput(
            req_ids=[req.request_id for req in reqs],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=connector_output,
        )
        # A step without tokens is Core's no_forward: EMPTY when nothing was drained.
        if not reqs and connector_output.is_empty():
            return EMPTY_MODEL_RUNNER_OUTPUT
        return self.aggregator.aggregate([output])

    def record(self, out, track: Sequence[Request]):
        conn = self.last_connector_output
        assert conn is not None
        row = {
            "step": self.step_no,
            "tokens": out.total_num_scheduled_tokens,
            "gets": len(self.store.get_calls),
            "recv": sorted(conn.finished_recving or ()),
            "failed": sorted(conn.failed_recving or ()),
            "invalid": sorted(conn.invalid_block_ids or ()),
            "free": self.free_blocks(),
        }
        for request in track:
            if request.request_id in self.scheduler.requests:
                row[request.request_id] = (
                    request.status.name,
                    request.num_computed_tokens,
                    out.num_scheduled_tokens.get(request.request_id, 0),
                )
            else:
                row[request.request_id] = (request.status.name, None, 0)
        self.timeline.append(row)

    def print_timeline(self, title: str):
        print(f"--- {title}")
        for row in self.timeline:
            print(f"step {row['step']:>3}: {row}")
        self.timeline.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        server = self.worker.lookup_server
        server.running = False
        client = self.scheduler.connector.connector_scheduler.client
        try:
            if client is not None:
                client.lookup(0, [], list(range(len(self.plan.kv_cache_groups))))
                server.thread.join(timeout=5)
                client.close()
                client.ctx.term()
            server.close()
            server.ctx.term()
        finally:
            self.pool.shutdown()


@pytest.fixture
def engine_factory(monkeypatch):
    monkeypatch.setattr(ScriptedStore, "payloads", {})
    monkeypatch.setitem(backend_map, "cpu", {"path": __name__, "name": "ScriptedStore"})
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_world_size", lambda: 1)
    for name in ("get_pcp_group", "get_dcp_group"):
        monkeypatch.setattr(pool_worker, name, lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    engines = []
    with TemporaryDirectory(dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)

        def make(policy="recompute", **kwargs):
            engine = Engine(policy, **kwargs)
            engines.append(engine)
            return engine

        # The engine's lookup server creates its ZMQ ipc socket under
        # VLLM_RPC_BASE_PATH, so the temporary directory must outlive every
        # test that calls this factory, not just the setup of the fixture.
        try:
            yield make
        finally:
            close_errors = []
            for engine in reversed(engines):
                try:
                    engine.close()
                except Exception as exc:
                    close_errors.append(exc)
            if close_errors:
                raise close_errors[0]


def finish(engine: Engine, request: Request, max_steps: int = 64) -> None:
    """Drive until `request` left the scheduler."""
    for _ in range(max_steps):
        engine.step(track=[request])
        if request.request_id not in engine.scheduler.requests:
            engine.step()
            return
    raise AssertionError(f"{request.request_id} did not finish in {max_steps} steps")


def seed_store(engine: Engine) -> None:
    """Run two producers so the store holds two unrelated four-block prefixes,
    then drop the local prefix cache: the next consumer of either prefix must
    load it from the store."""
    for name, tokens in (("producer-a", PREFIX_A), ("producer-b", PREFIX_B)):
        finish(engine, engine.request(name, tokens, max_tokens=2))
    if engine.layout == "attention_mamba":
        assert engine.store.payloads
    else:
        assert len(engine.store.payloads) == 2 * sum(len(PREFIX_A) // size for size in engine.group_block_sizes)
    assert engine.scheduler.reset_prefix_cache()
    engine.timeline.clear()


def consumer_tokens(prefix: list[int], last: int) -> list[int]:
    # One token past the stored prefix: the hit is the whole four-block prefix.
    return prefix + [last]


def seed_store_sequences(engine: Engine, sequences: Sequence[list[int]]) -> None:
    for index, tokens in enumerate(sequences):
        finish(engine, engine.request(f"producer-{index}", tokens, max_tokens=2))
    assert engine.store.payloads
    assert engine.scheduler.reset_prefix_cache()
    engine.timeline.clear()


def codes_leaving_unwritten(request: Request, *blocks: int) -> Callable:
    """A GET behaviour returning an EIO-class code for the named logical
    blocks of `request`; those objects stay unwritten."""
    suffixes = [block_hash_to_str(request.block_hashes[block]) for block in blocks]

    def behaviour(keys):
        return [RC_FILE_READ_FAIL if any(key.endswith(suffix) for suffix in suffixes) else 0 for key in keys]

    return behaviour


def batch_failure(keys):
    """The backend caught a transport exception: no per-key result at all."""
    return None


def exception(keys):
    raise RuntimeError("exception inside the receive handler")


def run(engine: Engine, count: int, track: Sequence[Request] = ()) -> list[dict]:
    """Run `count` steps and return their timeline rows."""
    start = len(engine.timeline)
    for _ in range(count):
        engine.step(track=track)
    return engine.timeline[start:]


def assert_recomputed_locally(engine: Engine, *requests: Request):
    """The requests finish on local compute: no further GET reached the store."""
    gets = len(engine.store.get_calls)
    for request in requests:
        finish(engine, request)
    assert len(engine.store.get_calls) == gets
    assert all(request.status == RequestStatus.FINISHED_LENGTH_CAPPED for request in requests)


def recv_thread(engine: Engine) -> KVCacheStoreRecvingThread:
    thread = engine.pool.kv_recv_thread
    assert isinstance(thread, KVCacheStoreRecvingThread)
    return thread


class TestFailedAsyncLoadIsNotOfferedAgain:
    """kv_load_failure_policy='recompute': a failed load ends in one local
    recompute, not in a reload that fails again on every step."""

    def test_whole_batch_failure_recomputes_locally(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure
        (failed,) = run(engine, 1, track=[x])
        # Every block of the claim is invalid.
        assert len(failed["invalid"]) == 4
        # The only GET is the one that failed whole.
        assert len(engine.store.get_calls) == 1

        assert_recomputed_locally(engine, x)
        engine.print_timeline("whole-batch failure")

    def test_two_full_attention_groups_failed_recving_recomputes_locally(self, engine_factory):
        engine = engine_factory(layout="two_attention")
        assert engine.num_groups == 2
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure
        (failed,) = run(engine, 1, track=[x])
        assert failed["failed"] == ["X"]
        assert failed["invalid"] == []
        assert len(engine.store.get_calls) == 1

        assert_recomputed_locally(engine, x)
        engine.print_timeline("two FullAttention groups: failed_recving")

    def test_attention_mamba_failed_recving_recomputes_locally(self, engine_factory):
        engine = engine_factory(layout="attention_mamba")
        assert engine.num_groups == 2
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure
        (failed,) = run(engine, 1, track=[x])
        assert failed["failed"] == ["X"]
        assert failed["invalid"] == []
        assert len(engine.store.get_calls) == 1

        assert_recomputed_locally(engine, x)
        engine.print_timeline("attention + Mamba: failed_recving")

    def test_healthy_external_hit_reuses_store_without_fault(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        (loaded,) = run(engine, 1, track=[x])
        assert loaded["recv"] == ["X"]
        assert loaded["failed"] == []
        assert loaded["invalid"] == []
        assert len(engine.store.get_calls) == 1
        finish(engine, x)
        assert x.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert len(engine.store.get_calls) == 1

    def test_lookup_miss_does_not_issue_get(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        x = engine.request("X", [9001] * 64)
        run(engine, 1, track=[x])
        assert engine.store.get_calls == []
        finish(engine, x)
        assert x.status == RequestStatus.FINISHED_LENGTH_CAPPED

    def test_fail_policy_keeps_terminal_failure(self, engine_factory):
        engine = engine_factory(policy="fail")
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure
        run(engine, 1, track=[x])
        assert len(engine.store.get_calls) == 1
        assert x.status == RequestStatus.FINISHED_ERROR

    def test_shared_local_prefix_peer_load_succeeds_when_one_target_fails(self, engine_factory):
        engine = engine_factory()
        shared = list(range(5000, 5000 + BLOCK))
        prefix_x = shared + list(range(6000, 6000 + 3 * BLOCK))
        prefix_y = shared + list(range(7000, 7000 + 3 * BLOCK))
        seed_store_sequences(engine, [prefix_x, prefix_y])
        scheduler = engine.scheduler.connector.connector_scheduler
        scheduler.enable_lookup = False
        finish(engine, engine.request("local-prefix", shared, max_tokens=2))
        scheduler.enable_lookup = True
        engine.timeline.clear()

        x = engine.request("X", prefix_x + [9001])
        y = engine.request("Y", prefix_y + [9002])
        engine.store.behaviour = codes_leaving_unwritten(x, 1)
        gets0 = len(engine.store.get_calls)
        lookup_calls = []
        original_lookup = scheduler.client.lookup

        def recording_lookup(*args, **kwargs):
            lookup_calls.append((args, kwargs))
            return original_lookup(*args, **kwargs)

        scheduler.client.lookup = recording_lookup
        (step,) = run(engine, 1, track=[x, y])
        assert len(engine.store.get_calls) == gets0 + 2
        assert len(lookup_calls) == 2
        assert step["invalid"]
        assert step["failed"] == []
        assert step["X"] == ("WAITING_FOR_REMOTE_KVS", BLOCK, 0)
        assert engine.block_ids(x)[0] == engine.block_ids(y)[0]
        gets = len(engine.store.get_calls)
        lookups = len(lookup_calls)
        for _ in range(64):
            engine.step(track=[x, y])
            if y.request_id not in engine.scheduler.requests:
                break
        else:
            raise AssertionError("Y did not finish")
        assert y.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert len(engine.store.get_calls) == gets
        assert len(lookup_calls) == lookups
        assert_recomputed_locally(engine, x)
        assert len(engine.store.get_calls) == gets
        assert len(lookup_calls) == lookups
        x_rows = [row["X"] for row in engine.timeline if "X" in row and row["X"][1] is not None]
        assert any(computed > BLOCK for _status, computed, _scheduled in x_rows)
        engine.print_timeline("shared local prefix, one target failed")

    def test_first_block_failure_recomputes_locally(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        # The object of the first block stays unreadable while its key stays indexed.
        engine.store.behaviour = codes_leaving_unwritten(x, 0)
        (failed,) = run(engine, 1, track=[x])
        assert len(failed["invalid"]) == 1
        # The only GET is the one that failed on the first block.
        assert len(engine.store.get_calls) == 1

        assert_recomputed_locally(engine, x)
        engine.print_timeline("first-block failure")

    def test_failed_block_after_a_valid_prefix_keeps_the_prefix(self, engine_factory):
        """A failure that leaves a valid prefix is unaffected: the request keeps
        its blocks and never returns to a lookup."""
        engine = engine_factory()
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = codes_leaving_unwritten(x, 2)
        (failed,) = run(engine, 1, track=[x])
        assert len(failed["invalid"]) == 1

        gets = len(engine.store.get_calls)
        finish(engine, x)
        assert len(engine.store.get_calls) == gets
        assert x.status == RequestStatus.FINISHED_LENGTH_CAPPED
        # The request resumed from its valid prefix: 256 tokens kept, 257 scheduled.
        scheduled = [row["X"][2] for row in engine.timeline if "X" in row and row["X"][1] is not None]
        assert scheduled[1] == len(PREFIX_A) + 1 - 2 * BLOCK
        engine.print_timeline("failed block after a valid prefix")

    def test_synchronous_load_failure_is_not_affected(self, engine_factory):
        """Control: with load_async=false a failed load leaves its blocks as the
        request's own blocks and Core recomputes them in place, so the request
        never returns to a lookup."""
        engine = engine_factory(load_async=False)
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure
        (failed,) = run(engine, 1, track=[x])
        assert len(failed["invalid"]) == 4

        gets = len(engine.store.get_calls)
        finish(engine, x)
        assert len(engine.store.get_calls) == gets
        assert x.status == RequestStatus.FINISHED_LENGTH_CAPPED
        engine.print_timeline("synchronous whole-batch failure")

    def test_crashed_handler_recomputes_locally(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        free0 = engine.free_blocks()
        x1 = engine.request("X1", consumer_tokens(PREFIX_A, 9001))
        x2 = engine.request("X2", consumer_tokens(PREFIX_A, 9002))
        engine.store.behaviour = exception

        # Both loads are admitted and queued; X1's GET raises in the handler,
        # the thread dies, and the step's drain already carries the verdict
        # for both (X2 never ran).
        (drained,) = run(engine, 1, track=[x1, x2])
        assert drained["recv"] == ["X1", "X2"]
        assert not recv_thread(engine).is_alive()
        # The only GET is the one that crashed the thread.
        assert len(engine.store.get_calls) == 1

        assert_recomputed_locally(engine, x1, x2)
        assert engine.free_blocks() == free0
        engine.print_timeline("crashed handler")

    def test_load_offered_to_a_dead_thread_recomputes_locally(self, engine_factory):
        engine = engine_factory()
        seed_store(engine)
        free0 = engine.free_blocks()
        x0 = engine.request("X0", consumer_tokens(PREFIX_A, 9000))
        engine.store.behaviour = exception
        run(engine, 3, track=[x0])
        assert not recv_thread(engine).is_alive()
        gets = len(engine.store.get_calls)
        # The other stored prefix: not in the local cache X0's recompute filled.
        x3 = engine.request("X3", consumer_tokens(PREFIX_B, 9003))

        assert_recomputed_locally(engine, x0, x3)
        # The dead thread refused the later submission unseen: no further GET.
        assert len(engine.store.get_calls) == gets
        assert engine.free_blocks() == free0
        engine.print_timeline("load offered to a dead thread")


def test_close_stops_engine_owned_transfer_threads(engine_factory):
    engines = [
        engine_factory(),
        engine_factory(layout="two_attention"),
        engine_factory(layout="attention_mamba"),
    ]
    owned_threads = []
    for engine in engines:
        send_thread = engine.pool.kv_send_thread
        recv_thread = engine.pool.kv_recv_thread
        assert send_thread is not None
        assert recv_thread is not None
        for thread in (send_thread, recv_thread):
            assert thread.is_alive()
            owned_threads.append(thread)

    for engine in engines:
        engine.close()
    for thread in owned_threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    # Repeating close is safe and does not raise or restart transfer threads.
    for engine in engines:
        engine.close()
    assert all(not thread.is_alive() for thread in owned_threads)


def test_closing_one_engine_keeps_sibling_threads_and_allows_new_engine(engine_factory):
    a = engine_factory()
    b = engine_factory(layout="two_attention")
    threads_a = [a.pool.kv_send_thread, a.pool.kv_recv_thread]
    threads_b = [b.pool.kv_send_thread, b.pool.kv_recv_thread]
    assert all(thread is not None and thread.is_alive() for thread in threads_a + threads_b)
    a.close()
    for thread in threads_a:
        thread.join(timeout=5)
        assert not thread.is_alive()
    # Closing one engine must not stop a sibling engine's transfer threads.
    assert all(thread.is_alive() for thread in threads_b)
    # Repeated close is safe and does not restart threads.
    a.close()
    assert all(not thread.is_alive() for thread in threads_a)
    # A new engine after close gets fresh working threads of its own.
    c = engine_factory()
    threads_c = [c.pool.kv_send_thread, c.pool.kv_recv_thread]
    assert all(thread is not None and thread.is_alive() for thread in threads_c)
    b.close()
    c.close()
    for thread in threads_b + threads_c:
        thread.join(timeout=5)
        assert not thread.is_alive()
