# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Liveness of asynchronous AscendStore loads, end to end on CPU.

One engine step here is the real chain: Core `Scheduler.schedule()` with the
real `AscendStoreConnector` in both roles, the real `KVPoolWorker`, the real
`KVCacheStoreRecvingThread` (a live thread), the worker-side drain Core's
`ActiveKVConnector.post_forward` performs, the real `KVOutputAggregator`, and
`Scheduler.update_from_output()`. Only the store is fake: it copies real
bytes between CPU tensors and its GET is scripted per call (healthy, one
failed key, a failed whole batch, a blocked call, an exception). The model
compute writes deterministic bytes into the blocks a step completes; a
repair-only step is answered with a worker-shaped verdict instead of a replay.

What the tests pin, with step numbers relative to the step that admitted the
load:
  * a whole hit is completed and attested in the admission step and promoted in
    the next one;
  * one failed key, or a batch that failed as a whole, reaches the scheduler as
    one verdict under each failure policy, and never through `failed_recving`
    (one KV cache group: failures travel as block ids, or as the attestation
    plus report of the evidence path);
  * a receive thread that dies fails closed every load it held and refuses
    every later one unseen;
  * a receive thread that stays inside its GET is silent: no bound releases the
    request, it holds its blocks, later loads queue behind it in the same
    thread, and under --max-num-inflight-kv-loads the whole waiting queue
    stops.
Under the recompute policy a store hit whose asynchronous load failed is not
offered again: the scheduler-side connector refuses the repeat lookup, so the
request recomputes locally instead of reloading and failing every step.
"""

from __future__ import annotations

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: on
import ctypes
import os
import threading
from collections.abc import Callable, Sequence
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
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
from vllm.v1 import outputs as _vllm_outputs
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import _fake_opt_model_info
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, register_all_kvcache_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import Backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    evidence_contract_available,
    load_attestations_field_available,
    terminal_identity_contract_available,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str

# Core contract symbols: present only on a Core that ships the selective-
# recovery evidence and terminal receive attempt-identity contracts. The
# module is skipped on the supported pins, which keep their legacy behavior
# (pinned by test_ascend_store_supported_pin_compat.py).
RepairResultReport: Any = getattr(_vllm_outputs, "RepairResultReport", None)

pytestmark = pytest.mark.skipif(
    not (evidence_contract_available() and terminal_identity_contract_available()),
    reason="requires the vLLM v1 evidence and terminal-identity contracts",
)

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


def expected_block_values(engine: Engine, tokens: list[int], block: int) -> list[list[int]]:
    return [[payload_value(tokens, (block + 1) * BLOCK, name, plane)] for name in engine.caches for plane in (0, 1)]


def make_vllm_config(policy: str) -> VllmConfig:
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
    # The published repair policy refuses async scheduling (batch queue).
    scheduler_config.async_scheduling = False
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        parallel_config=ParallelConfig(),
        speculative_config=None,
        cache_config=CacheConfig(
            block_size=BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_both",
            kv_connector_module_path="vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
            kv_connector_extra_config={"backend": "cpu", "load_async": True},
            kv_load_failure_policy=policy,
        ),
        device_config=DeviceConfig("cpu"),
    )


class Engine:
    """One scheduler, one worker process role, one scripted store."""

    def __init__(self, policy: str, max_num_inflight_kv_loads: int | None = None):
        self.config = make_vllm_config(policy)
        self.config.scheduler_config.max_num_inflight_kv_loads = max_num_inflight_kv_loads
        spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
        layer_names = [f"model.layers.{index}.attn" for index in range(NUM_LAYERS)]
        plan = KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(layer_names, spec)],
        )
        self.config.cache_config.num_gpu_blocks = NUM_BLOCKS
        plan.kv_transfer_config = self.config.kv_transfer_config
        self.block_size, self.hash_size = resolve_kv_cache_block_sizes(plan, self.config)
        plan = make_resolved_cache_config(self.config, plan)
        self.plan = plan

        shape = (NUM_BLOCKS, BLOCK, 1, spec.head_size)
        self.caches = {}
        for name in layer_names:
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
        self.last_reports: list = []
        self.last_attestations: list = []
        self.repair_aborted = False
        self.step_no = 0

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

    def block_values(self, request: Request, block: int) -> list[list[int]]:
        """K and V of every layer for logical block `block`, one number each:
        enough to tell whose bytes the block holds."""
        block_id = self.block_ids(request)[block]
        return [torch.unique(tensor[block_id]).tolist() for tensors in self.caches.values() for tensor in tensors]

    def free_blocks(self) -> int:
        return self.scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks

    # -- one engine step ---------------------------------------------------

    def step(self, *, recv_progress: bool = True, track: Sequence[Request] = ()) -> SimpleNamespace:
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
        if recv_progress:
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
        for name, tensors in self.caches.items():
            for plane, tensor in enumerate(tensors):
                for index, block_id in enumerate(table[0]):
                    if block_id and start < (index + 1) * BLOCK <= end:
                        tensor[block_id].fill_(payload_value(tokens, (index + 1) * BLOCK, name, plane))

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
        output_kwargs: dict = dict(
            finished_sending=transfer.finished_sending or None,
            finished_recving=transfer.finished_recving or None,
            failed_recving=transfer.failed_recving,
            invalid_block_ids=self.worker.get_block_ids_with_load_errors(),
        )
        if terminal_identity_contract_available():
            output_kwargs["finished_recving_generations"] = transfer.finished_recving_generations or None
        if load_attestations_field_available():
            output_kwargs["load_failure_reports"] = self.worker.get_load_failure_reports()
            output_kwargs["load_attestations"] = self.worker.get_load_attestations()
        connector_output = KVConnectorOutput(**output_kwargs)
        self.last_connector_output = connector_output
        self.last_reports = list(getattr(connector_output, "load_failure_reports", None) or [])
        self.last_attestations = list(getattr(connector_output, "load_attestations", None) or [])
        repair_works = getattr(out, "repair_works", None)
        if repair_works is not None:
            # The repair-only step: no sampling, one verdict per admitted work.
            verdicts = []
            for req_id, work in repair_works.items():
                verdicts.append(
                    RepairResultReport(
                        request_id=req_id,
                        plan_id=work.plan_id,
                        epoch=work.epoch,
                        structural_check=not self.repair_aborted,
                        executed_layers=0 if self.repair_aborted else work.layer_end,
                        span=work.repair_span,
                        aborted=self.repair_aborted,
                    )
                )
            connector_output.repair_results = verdicts
            return ModelRunnerOutput(
                req_ids=list(repair_works),
                sampled_token_ids=None,
                logprobs=None,
                prompt_logprobs_dict={},
                prompt_token_id_logprobs_dict={},
                pooler_output=None,
                kv_connector_output=connector_output,
            )
        reqs = [tables[req_id] for req_id in out.num_scheduled_tokens]
        sampled = [[] if req.num_computed_tokens < len(req.prompt_token_ids) else [SAMPLED_TOKEN] for req in reqs]
        output = ModelRunnerOutput(
            req_ids=[req.request_id for req in reqs],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=connector_output,
        )
        # A step without tokens is Core's no_forward: EMPTY when nothing was drained.
        if not reqs and connector_output.is_empty():
            return EMPTY_MODEL_RUNNER_OUTPUT
        return self.aggregator.aggregate([output])

    def record(self, out, track: Sequence[Request]):
        conn = self.last_connector_output
        assert conn is not None, "record() runs after a step that produced a connector output"
        repair_works = getattr(out, "repair_works", None)
        row = {
            "step": self.step_no,
            "tokens": out.total_num_scheduled_tokens,
            "repair": sorted(repair_works) if repair_works is not None else [],
            "recv": sorted(conn.finished_recving or ()),
            "failed": sorted(conn.failed_recving or ()),
            "invalid": sorted(conn.invalid_block_ids or ()),
            "reports": len(getattr(conn, "load_failure_reports", None) or ()),
            "attest": len(getattr(conn, "load_attestations", None) or ()),
            "free": self.free_blocks(),
        }
        for request in track:
            if request.request_id in self.scheduler.requests:
                row[request.request_id] = (
                    request.status.name,
                    request.num_computed_tokens,
                    out.num_scheduled_tokens.get(request.request_id, 0),
                    len(self.block_ids(request)),
                )
            else:
                row[request.request_id] = (request.status.name, None, 0, 0)
        self.timeline.append(row)

    def print_timeline(self, title: str):
        print(f"--- {title}")
        for row in self.timeline:
            rest = {key: value for key, value in row.items() if key not in ("step",)}
            print(f"step {row['step']:>3}: {rest}")
        self.timeline.clear()

    def run_until_gone(self, request: Request, max_steps: int = 64):
        for _ in range(max_steps):
            self.step(track=[request])
            if request.request_id not in self.scheduler.requests:
                self.step()
                return
        raise AssertionError(f"{request.request_id} did not finish in {max_steps} steps")

    def close(self):
        server = self.worker.lookup_server
        server.running = False
        client = self.scheduler.connector.connector_scheduler.client
        if client is not None:
            client.lookup(0, [], list(range(len(self.plan.kv_cache_groups))))
            server.thread.join(timeout=5)
            client.close()
            client.ctx.term()
        server.close()
        server.ctx.term()


@pytest.fixture
def engine_factory(monkeypatch):
    monkeypatch.setattr(ScriptedStore, "payloads", {})
    monkeypatch.setitem(backend_map, "cpu", {"path": __name__, "name": "ScriptedStore"})
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pool_worker, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(pool_worker, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(pool_worker, "get_dcp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    engines = []
    with TemporaryDirectory(dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)

        def factory(policy, **kwargs):
            engine = Engine(policy, **kwargs)
            engines.append(engine)
            return engine

        yield factory
    for engine in engines:
        engine.close()


def seed_store(engine: Engine) -> None:
    """Run two producers so the store holds two unrelated four-block prefixes,
    then drop the local prefix cache: the next consumer of either prefix must
    load it from the store."""
    for name, tokens in (("producer-a", PREFIX_A), ("producer-b", PREFIX_B)):
        engine.run_until_gone(engine.request(name, tokens, max_tokens=2))
    assert len(engine.store.payloads) == 2 * len(PREFIX_A) // BLOCK
    assert engine.scheduler.reset_prefix_cache()
    engine.timeline.clear()


def consumer_tokens(prefix: list[int], last: int) -> list[int]:
    # One token past the stored prefix: the hit is the whole four-block prefix.
    return prefix + [last]


def codes_leaving_unwritten(request: Request, *blocks: int) -> Callable:
    """A GET behaviour returning an EIO-class code for the named logical
    blocks of `request`; those objects stay unwritten."""
    suffixes = [block_hash_to_str(request.block_hashes[block]) for block in blocks]

    def behaviour(keys):
        return [RC_FILE_READ_FAIL if any(key.endswith(suffix) for suffix in suffixes) else 0 for key in keys]

    return behaviour


def healthy_get(keys):
    return [0] * len(keys)


def batch_failure(keys):
    """The backend caught a transport exception: no per-key result at all."""
    return None


def exception(keys):
    raise RuntimeError("exception inside the receive handler")


def blocked_get(gate: threading.Event, entered: threading.Event) -> Callable:
    """A GET that stays inside the transport until `gate` opens."""

    def behaviour(keys):
        entered.set()
        gate.wait(timeout=60)
        return [0] * len(keys)

    return behaviour


def run(engine: Engine, count: int, track: Sequence[Request] = (), **step_kwargs) -> list[dict]:
    """Run `count` steps and return their timeline rows."""
    start = len(engine.timeline)
    for _ in range(count):
        engine.step(track=track, **step_kwargs)
    return engine.timeline[start:]


def finish(engine: Engine, request: Request, max_steps: int = 64, **step_kwargs) -> None:
    """Drive until `request` left the scheduler."""
    for _ in range(max_steps):
        engine.step(track=[request], **step_kwargs)
        if request.request_id not in engine.scheduler.requests:
            engine.step(**step_kwargs)
            return
    raise AssertionError(f"{request.request_id} did not finish in {max_steps} steps")


def show(engine: Engine, title: str):
    print(f"--- {title}")
    for row in engine.timeline:
        loads = " ".join(
            f"{name}={value}"
            for name, value in (
                ("repair", row["repair"]),
                ("recv", row["recv"]),
                ("failed", row["failed"]),
                ("invalid", row["invalid"]),
                ("reports", row["reports"]),
                ("attest", row["attest"]),
            )
            if value
        )
        states = " ".join(
            f"{key}={value[0]}"
            + (f"/nct={value[1]}/sched={value[2]}/blocks={value[3]}" if value[1] is not None else "")
            for key, value in row.items()
            if isinstance(value, tuple)
        )
        print(f"step {row['step']:>3}: free={row['free']:>2} {loads} | {states}")
    engine.timeline.clear()


def recv_thread(engine: Engine) -> KVCacheStoreRecvingThread:
    thread = engine.pool.kv_recv_thread
    assert isinstance(thread, KVCacheStoreRecvingThread)
    return thread


def assert_recomputed_locally(engine: Engine, *requests: Request):
    """The requests finish on local compute: no further GET reached the store."""
    gets = len(engine.store.get_calls)
    for request in requests:
        finish(engine, request)
    assert len(engine.store.get_calls) == gets
    assert all(request.status == RequestStatus.FINISHED_LENGTH_CAPPED for request in requests)


BOUND = getattr(Scheduler, "ASYNC_REPORT_MAX_DEFERRAL_STEPS", 0)
REMOTE = RequestStatus.WAITING_FOR_REMOTE_KVS.name
WAITING = RequestStatus.WAITING.name
RUNNING = RequestStatus.RUNNING.name
ERR = RequestStatus.FINISHED_ERROR.name


def cells(blocks: int) -> int:
    """(block, layer) cells: the unit the attestations count in."""
    return blocks * NUM_LAYERS


class TestVerdictOfATerminalAttempt:
    """One KV cache group. Every attempt the receive thread completes, or
    refuses because it is dead, reaches the scheduler as a verdict through the
    single-group channels: `failed_recving` stays empty; a failure travels as
    `invalid_block_ids` (flat path) or as the attestation plus report
    (evidence path)."""

    def test_whole_hit_is_promoted_the_step_after_completion(self, engine_factory):
        engine = engine_factory("repair")
        seed_store(engine)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))

        (load,) = run(engine, 1, track=[x])
        assert load["recv"] == ["X"] and load["failed"] == []
        assert load["reports"] == 0 and load["invalid"] == []
        assert load["X"] == (REMOTE, len(PREFIX_A), 0, 4)
        (attestation,) = engine.last_attestations
        assert (attestation.expected_objects, attestation.loaded_objects, attestation.failed_objects) == (
            cells(4),
            cells(4),
            0,
        )
        assert attestation.terminal and attestation.certifies_content()
        # The store really delivered the producer's bytes into X's blocks.
        for block in range(4):
            assert engine.block_values(x, block) == expected_block_values(engine, PREFIX_A, block)

        (promoted,) = run(engine, 1, track=[x])

        # The 512 loaded tokens never ran through the model: only token 513 did.
        assert promoted["X"][:3] == (RUNNING, len(PREFIX_A) + 1, 1)
        show(engine, "whole hit, policy=repair")

    @pytest.mark.parametrize("policy", ["repair", "recompute", "fail"])
    def test_one_failed_key(self, engine_factory, policy):
        engine = engine_factory(policy)
        seed_store(engine)
        free0 = engine.free_blocks()
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = codes_leaving_unwritten(x, 2)

        engine.step(track=[x])
        load = engine.timeline[-1]
        # The single-group channel: completed, never `failed_recving`.
        assert load["recv"] == ["X"] and load["failed"] == []
        if policy == "fail":
            assert engine.last_reports == [] and engine.last_attestations == []
            assert len(load["invalid"]) == 1
            assert x.status == RequestStatus.FINISHED_ERROR
            assert engine.free_blocks() == free0
            show(engine, "one failed key, policy=fail")
            return
        hole_block = engine.block_ids(x)[2]
        assert load["X"] == (REMOTE, 2 * BLOCK, 0, 4)
        if policy == "repair":
            (report,) = engine.last_reports
            (attestation,) = engine.last_attestations
            assert report.failed_block_ids == [hole_block]
            assert report.token_span == (2 * BLOCK, 3 * BLOCK)
            assert report.rollback_boundary == 2 * BLOCK
            assert (attestation.expected_objects, attestation.loaded_objects, attestation.failed_objects) == (
                cells(4),
                cells(3),
                cells(1),
            )
            assert load["invalid"] == []
            # The repair-only step rewrites the hole and the extent is restored.
            (repair_step,) = run(engine, 1, track=[x])
            assert repair_step["repair"] == ["X"]
            assert repair_step["X"][:3] == (RUNNING, len(PREFIX_A), BLOCK)
        else:
            assert engine.last_reports == [] and engine.last_attestations == []
            assert load["invalid"] == [hole_block]
            (recompute_step,) = run(engine, 1, track=[x])
            assert recompute_step["X"][:3] == (RUNNING, len(PREFIX_A) + 1, 2 * BLOCK + 1)
        finish(engine, x)
        assert x.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert len(engine.store.get_calls) == 1
        assert engine.free_blocks() == free0
        show(engine, f"one failed key, policy={policy}")

    @pytest.mark.parametrize("policy", ["repair", "fail"])
    def test_whole_batch_failure(self, engine_factory, policy):
        engine = engine_factory(policy)
        seed_store(engine)
        free0 = engine.free_blocks()
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.store.behaviour = batch_failure

        engine.step(track=[x])
        load = engine.timeline[-1]
        assert load["recv"] == ["X"] and load["failed"] == []
        if policy == "fail":
            assert engine.last_reports == [] and engine.last_attestations == []
            assert len(load["invalid"]) == 4
            assert x.status == RequestStatus.FINISHED_ERROR
            assert engine.free_blocks() == free0
            show(engine, "whole-batch failure, policy=fail")
            return
        # Every block failed, so no single-region report exists; the truthful
        # attestation alone fails the delivery closed in this very update.
        assert engine.last_reports == []
        (attestation,) = engine.last_attestations
        assert (attestation.expected_objects, attestation.loaded_objects, attestation.failed_objects) == (
            cells(4),
            0,
            cells(4),
        )
        assert attestation.terminal
        assert load["X"] == (REMOTE, 0, 0, 4)
        assert x.request_id in engine.scheduler._untrusted_external_reqs
        # The claim keeps its blocks until the promotion releases it.
        assert load["free"] == free0 - 4
        (recompute_step,) = run(engine, 1, track=[x])
        assert recompute_step["X"][:3] == (RUNNING, len(PREFIX_A) + 1, len(PREFIX_A) + 1)
        finish(engine, x)
        assert len(engine.store.get_calls) == 1
        assert engine.free_blocks() == free0
        show(engine, "whole-batch failure, policy=repair")

    @pytest.mark.parametrize("policy", ["repair", "fail"])
    def test_crashed_handler_fails_every_load_it_held_closed(self, engine_factory, policy):
        engine = engine_factory(policy)
        seed_store(engine)
        free0 = engine.free_blocks()
        x1 = engine.request("X1", consumer_tokens(PREFIX_A, 9001))
        x2 = engine.request("X2", consumer_tokens(PREFIX_A, 9002))
        engine.store.behaviour = exception

        # Both loads are admitted and queued; X1's GET raises in the handler,
        # the thread dies, and the step's drain already carries the verdict
        # for both (X2 never ran).
        engine.step(track=[x1, x2])
        drained = engine.timeline[-1]
        thread = recv_thread(engine)
        assert not thread.is_alive() and thread._fatal_error is not None
        assert drained["recv"] == ["X1", "X2"] and drained["failed"] == []
        assert engine.last_reports == [] and engine.last_attestations == []
        assert len(drained["invalid"]) == 8
        if policy == "fail":
            assert drained["X1"][0] == drained["X2"][0] == ERR
            assert drained["free"] == free0
        else:
            assert drained["X1"][:2] == drained["X2"][:2] == (REMOTE, 0)
            # Every block of both claims, local prefix included, is invalid.
            assert sorted(drained["invalid"]) == sorted(engine.block_ids(x1) + engine.block_ids(x2))
            assert drained["free"] == free0 - 8
            # The promotion releases both claims; the local recompute runs.
            (promoted,) = run(engine, 1, track=[x1, x2])
            assert promoted["X1"][0] == promoted["X2"][0] == RUNNING
            assert_recomputed_locally(engine, x1, x2)
        assert engine.free_blocks() == free0
        show(engine, f"crashed handler, policy={policy}")

    @pytest.mark.parametrize("policy", ["repair", "fail"])
    def test_load_offered_to_a_dead_thread(self, engine_factory, policy):
        engine = engine_factory(policy)
        seed_store(engine)
        free0 = engine.free_blocks()
        x0 = engine.request("X0", consumer_tokens(PREFIX_A, 9000))
        engine.store.behaviour = exception
        run(engine, 3, track=[x0])
        assert not recv_thread(engine).is_alive()
        gets = len(engine.store.get_calls)
        engine.store.behaviour = healthy_get
        # The other stored prefix: not in the local cache X0's recompute filled.
        x3 = engine.request("X3", consumer_tokens(PREFIX_B, 9003))

        # The submission is refused the moment it is made, and the step that
        # admitted the load already drains the refusal.
        engine.step(track=[x3, x0])
        refused = engine.timeline[-1]
        assert refused["recv"] == ["X3"] and refused["failed"] == []
        assert len(refused["invalid"]) == 4
        assert engine.last_reports == [] and engine.last_attestations == []
        assert len(engine.store.get_calls) == gets
        if policy == "fail":
            assert x3.status == RequestStatus.FINISHED_ERROR
            finish(engine, x0)
        else:
            assert refused["X3"][:2] == (REMOTE, 0)
            assert_recomputed_locally(engine, x0, x3)
        assert engine.free_blocks() == free0
        show(engine, f"load offered to a dead thread, policy={policy}")


class TestSilentReceiveThread:
    """The receive thread stays inside its GET: no evidence, no completion."""

    @pytest.mark.parametrize("policy", ["repair", "recompute"])
    def test_blocked_get_is_bounded_by_nothing_and_holds_the_claim(self, engine_factory, policy):
        engine = engine_factory(policy)
        seed_store(engine)
        free0 = engine.free_blocks()
        gate, entered = threading.Event(), threading.Event()
        engine.store.behaviour = blocked_get(gate, entered)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        z = engine.request("Z", consumer_tokens(PREFIX_B, 9002))
        y = engine.request("Y", list(range(20000, 20300)), max_tokens=40)
        # The transport blocks inside X's GET; Z's load queues behind it.
        engine.step(recv_progress=False, track=[x, z, y])
        assert entered.wait(timeout=10)
        thread = recv_thread(engine)
        held = (engine.block_ids(x), engine.block_ids(z))
        assert len(held[0]) == len(held[1]) == 4

        rows = run(engine, 4 * BOUND, track=[x, z, y], recv_progress=False)

        assert thread.is_alive() and thread._fatal_error is None
        assert {row["X"] for row in rows} == {(REMOTE, len(PREFIX_A), 0, 4)}
        assert {row["Z"] for row in rows} == {(REMOTE, len(PREFIX_B), 0, 4)}
        assert (engine.block_ids(x), engine.block_ids(z)) == held
        # Nothing counts the silence: no report was deferred, so nothing ages.
        assert engine.scheduler._req_pending_async_reports == {}
        assert engine.scheduler._req_async_report_deferrals == {}
        assert len(engine.store.get_calls) == 1
        # A request that needs nothing from the store is served meanwhile.
        assert y.request_id not in engine.scheduler.requests
        assert y.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert engine.free_blocks() == free0 - 8

        # Only the transport returning ends the wait, for X and then for Z.
        gate.set()
        done, promoted = run(engine, 2, track=[x, z])
        assert done["recv"] == ["X", "Z"]
        assert promoted["X"][:3] == promoted["Z"][:3] == (RUNNING, len(PREFIX_A) + 1, 1)
        show(engine, f"blocked GET, policy={policy}")

    def test_with_the_inflight_load_limit_a_blocked_get_holds_the_whole_waiting_queue(self, engine_factory):
        engine = engine_factory("recompute", max_num_inflight_kv_loads=1)
        seed_store(engine)
        gate, entered = threading.Event(), threading.Event()
        engine.store.behaviour = blocked_get(gate, entered)
        x = engine.request("X", consumer_tokens(PREFIX_A, 9001))
        engine.step(recv_progress=False, track=[x])
        assert entered.wait(timeout=10)
        engine.store.behaviour = healthy_get
        z = engine.request("Z", consumer_tokens(PREFIX_B, 9002))
        y = engine.request("Y", list(range(20000, 20300)), max_tokens=4)

        rows = run(engine, 20, track=[x, z, y], recv_progress=False)

        # AscendStore does not implement may_load_async, so Z waits in the
        # ordinary queue; at the limit Core stops that queue's whole scan.
        assert all(row["tokens"] == 0 for row in rows)
        assert {row["Z"] for row in rows} == {(WAITING, 0, 0, 0)}
        assert {row["Y"] for row in rows} == {(WAITING, 0, 0, 0)}
        show(engine, "blocked GET under max_num_inflight_kv_loads=1")

        gate.set()
        finish(engine, x)
        finish(engine, z)
        finish(engine, y)
