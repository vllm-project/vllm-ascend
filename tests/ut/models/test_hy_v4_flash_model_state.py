# SPDX-License-Identifier: Apache-2.0
"""Production graph replay, metadata, device guards and Engram task lifetimes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config import CUDAGraphMode as MODE
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.hy_v4_flash import attention_metadata as metadata
from vllm_ascend.models.hy_v4_flash import config as flash_config
from vllm_ascend.models.hy_v4_flash import model_state as runtime
from vllm_ascend.models.hy_v4_flash.model_state import FlashAclGraphManager as Manager
from vllm_ascend.models.hy_v4_flash.model_state import FlashModelState as State
from vllm_ascend.models.hy_v4_flash.prefill import FlashInputPreparer
from vllm_ascend.target_prep_masks import _enabled, mask_write_host_scope
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def make_state(**fields):
    state = cast(Any, State.__new__(State))
    state.__dict__.update(fields)
    return state


def Graph(tasks=(), providers=None):
    return Mock(spec=UpdatableGraph, tasks=list(tasks), provider_sizes=providers or {})


@pytest.fixture(autouse=True)
def replay_boundary(monkeypatch):
    def replay(manager, desc):
        manager.selected = manager.graphs[desc]
        if getattr(manager, "fail", False):
            raise RuntimeError("replay failed")
        return manager.selected

    monkeypatch.setattr(ModelAclGraphManager, "run_fullgraph", replay)
    monkeypatch.setattr(AscendModelState, "prepare_attn", lambda self, batch, *a, **kw: batch)


def setup():
    state = make_state()
    state._decode_optimizations = True
    state.kvpp_is_dummy_run = False
    state._flash_model = NS(uses_dfly=True)
    state._skip_decode_cpu_length_wait = False
    manager = cast(Any, Manager.__new__(Manager))
    manager.graphs = {"full": Graph()}
    manager._short_limit = 2048
    manager._short_limits = {"layer": 2048}
    batch = NS(
        req_ids=["a", "b"],
        has_prefill=False,
        num_scheduled_tokens=np.array([6, 6]),
        idx_mapping_np=np.array([1, 0]),
        prefill_len_np=np.array([131072, 131072]),
        num_computed_prefill_tokens_np=np.array([131072, 131072]),
    )

    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=12, num_reqs=2)
    manager.graphs[desc] = manager.graphs.pop("full")
    runner = cast(Any, Runner.__new__(Runner))
    runner.speculative_config = NS(method="draft_model", custom_method="dfly")
    runner.speculator = object()
    runner.sync_spec_pp_cpu_counts = False
    runner.use_pp = False
    runner.pcp_manager = None
    runner.dcp_size = 1
    runner.adaptive_verification = None
    runner.ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
    runner.model_state = state
    runner.cudagraph_manager = manager
    runner.req_states = NS(num_computed_tokens_np=np.array([131091, 131092]), req_id_to_index={"a": 1, "b": 0})
    runner.req_states.num_computed_tokens_cpu = NS(numpy=lambda: runner.req_states.num_computed_tokens_np)
    runner.input_buffers = NS(seq_lens_cpu=np.zeros(2, dtype=np.int32))
    runner.input_buffers.seq_lens_np = runner.input_buffers.seq_lens_cpu
    runner._can_skip_spec_cpu_length_sync = lambda: False
    runner._batch_preparer = FlashInputPreparer(runner)
    return runner, state, manager, batch, desc


def test_accepts_only_captured_device_length_graph():
    r, _, m, b, d = setup()
    assert r._batch_preparer.can_skip_cpu_length_wait(b, d)
    m.graphs[d].tasks.append(object())
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
    m.graphs[d] = Graph(providers={"cpu_length": 1})
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
    m.graphs[d] = object()
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
    m.graphs.clear()
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)


def test_custom_method_normalization_and_legacy_dfly():
    r, _, _, b, d = setup()
    assert r._batch_preparer.can_skip_cpu_length_wait(b, d)
    r.speculative_config = NS(method="dfly")
    assert r._batch_preparer.can_skip_cpu_length_wait(b, d)
    r.speculative_config = NS(method="draft_model", custom_method="other")
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_pp", True),
        ("sync_spec_pp_cpu_counts", True),
        ("pcp_manager", object()),
        ("dcp_size", 2),
        ("adaptive_verification", object()),
        ("speculator", None),
    ],
)
def test_runner_fallbacks(field, value):
    r, _, _, b, d = setup()
    setattr(r, field, value)
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)


def test_phase_and_short_prompt_fallbacks():
    r, s, _, b, d = setup()
    for field, value in [
        ("has_prefill", True),
        ("prefill_len_np", np.array([2048, 131072])),
        ("num_computed_prefill_tokens_np", np.array([131071, 131072])),
    ]:
        old = getattr(b, field)
        setattr(b, field, value)
        assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
        setattr(b, field, old)
    d = replace(d, cg_mode=CUDAGraphMode.NONE)
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
    d = replace(d, cg_mode=CUDAGraphMode.FULL)
    s.kvpp_is_dummy_run = True
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)


def test_short_prompt_uses_only_confirmed_history_to_select_device_lengths():
    runner, _, manager, batch, desc = setup()
    batch.prefill_len_np = np.array([256, 256])
    batch.num_computed_prefill_tokens_np = batch.prefill_len_np.copy()
    runner.req_states.num_computed_tokens_np[:] = 20000
    preparer = runner._batch_preparer
    # The optimistic scheduler counts must not promote a short request.
    assert not preparer.can_skip_cpu_length_wait(batch, desc)
    exact = np.array([2048, 2049])
    runner.req_states.num_computed_tokens_cpu = NS(numpy=lambda: exact)
    preparer.observe_cpu_lengths(batch, batch.req_ids)
    assert not preparer.can_skip_cpu_length_wait(batch, desc)
    exact[:] = [2049, 2050]
    preparer.observe_cpu_lengths(batch, batch.req_ids)
    assert preparer.can_skip_cpu_length_wait(batch, desc)
    # A later host-update provider still forces synchronization.
    manager.graphs[desc].provider_sizes = {"cpu_length": 1}
    assert not preparer.can_skip_cpu_length_wait(batch, desc)


def test_non_cached_rows_and_rollback_do_not_reuse_confirmed_history():
    runner, _, _, batch, desc = setup()
    batch.prefill_len_np = np.array([256, 256])
    batch.num_computed_prefill_tokens_np = batch.prefill_len_np.copy()
    preparer = runner._batch_preparer
    preparer.observe_cpu_lengths(batch, ["a"])
    assert set(preparer.known_lengths) == {"a"}
    assert not preparer.can_skip_cpu_length_wait(batch, desc)
    preparer.observe_cpu_lengths(batch, batch.req_ids)
    assert preparer.can_skip_cpu_length_wait(batch, desc)
    runner.req_states.num_computed_tokens_np[1] = 256
    assert not preparer.can_skip_cpu_length_wait(batch, desc)
    assert "a" not in preparer.known_lengths


@pytest.mark.parametrize("lifecycle", ["add", "remove"])
def test_request_lifecycle_discards_confirmed_length(lifecycle, monkeypatch):
    runner, state, _, batch, desc = setup()
    batch.prefill_len_np = np.array([256, 256])
    batch.num_computed_prefill_tokens_np = batch.prefill_len_np.copy()
    preparer = runner._batch_preparer
    state._input_preparer = preparer
    preparer.known_lengths.update(a=4096, b=4096)
    assert preparer.can_skip_cpu_length_wait(batch, desc)
    if lifecycle == "add":
        monkeypatch.setattr(AscendModelState, "add_request", lambda *args: None)
        state.add_request(1, NS(req_id="a"))
    else:
        monkeypatch.setattr(AscendModelState, "remove_request", lambda *args: None)
        state.remove_request("a")
    assert "a" not in preparer.known_lengths
    assert not preparer.can_skip_cpu_length_wait(batch, desc)


def test_prefill_preparer_never_skips_cpu_lengths():
    runner, _, _, batch, desc = setup()
    runner._batch_preparer.prefill = object()
    assert not runner._batch_preparer.can_skip_cpu_length_wait(batch, desc)


@pytest.mark.parametrize("rejected", [0, 1, 3, 5])
def test_skip_then_eager_consumes_latest_snapshot_with_reordered_requests(rejected):
    r, _, _, b, d = setup()
    ready, waits, copies = [False], [], []

    class Snapshot:
        def numpy(self):
            assert ready[0], "reading an in-flight D2H snapshot"
            return self

        def __getitem__(self, i):
            assert ready[0], "reading an in-flight D2H snapshot"
            copies.extend(i.tolist())
            return np.array([131091 - rejected, 131092 - rejected])[i]

    def synchronize():
        waits.append(True)
        ready[0] = True

    r.num_computed_tokens_cpu = Snapshot()
    r.num_computed_tokens_event = NS(synchronize=synchronize)
    scheduler = NS(num_scheduled_tokens={"a": 6, "b": 6}, scheduled_cached_reqs=NS(req_ids=["a", "b"]))
    assert r._batch_preparer.can_skip_cpu_length_wait(b, d)
    r._update_seq_lens_cpu(scheduler, b, skip_wait=True)
    assert not waits and not copies
    np.testing.assert_array_equal(r.input_buffers.seq_lens_cpu, [131098, 131097])
    # Return to eager/mixed with a newer rejection-corrected snapshot. The
    # retained producer/event must be consumed before any exact CPU length.
    d = replace(d, cg_mode=CUDAGraphMode.NONE)
    assert not r._batch_preparer.can_skip_cpu_length_wait(b, d)
    b.req_ids = ["b", "a"]
    b.idx_mapping_np = np.array([0, 1])
    r._update_seq_lens_cpu(scheduler, b)
    assert len(waits) == 1 and copies == [1, 0]
    np.testing.assert_array_equal(r.input_buffers.seq_lens_cpu, [131097 - rejected, 131098 - rejected])


@pytest.mark.parametrize("fail", [False, True])
def test_forces_long_capture_and_restores_graph_after_failure(fail):
    _, state, manager, _, desc = setup()
    long_graph, short_graph = manager.graphs[desc], Graph()
    manager._short_graphs = {desc: short_graph}
    manager.model_runner = NS(model_state=state)
    state.attn_metadata = {"layer": NS(seq_lens=(1, 2))}
    state._skip_decode_cpu_length_wait = True
    manager.fail = fail
    if fail:
        with pytest.raises(RuntimeError):
            manager.run_fullgraph(desc)
    else:
        assert manager.run_fullgraph(desc) is long_graph
    assert manager.selected is long_graph and manager.graphs[desc] is long_graph
    manager.fail = False
    state._skip_decode_cpu_length_wait = False
    assert manager.run_fullgraph(desc) is short_graph
    assert manager.graphs[desc] is long_graph


def test_eager_clears_previous_batch_flag():
    _, s, _, _, _ = setup()
    s._decode_optimizations = False
    s._skip_decode_cpu_length_wait = True
    s.prepare_attn(NS(), CUDAGraphMode.NONE)
    assert s._skip_decode_cpu_length_wait is False


@pytest.mark.parametrize("has_requests", [False, True])
def test_prepare_attn_forwards_current_batch_state(has_requests):
    state = make_state()
    callback = Mock(return_value="prepared")
    current = object()
    batch = NS()
    state._input_preparer = NS(model_runner=NS(req_states=current)) if has_requests else None
    expected: tuple[object, ...]
    if has_requests:
        state.prepare_attn_with_engram = callback
        expected = (batch, current, CUDAGraphMode.FULL)
    else:
        state._prepare_attn_metadata = callback
        expected = (batch, CUDAGraphMode.FULL)
    assert state.prepare_attn(batch, CUDAGraphMode.FULL) == "prepared"
    callback.assert_called_once_with(*expected)


method = runtime.FlashModelState.prepare_attn_with_engram


lookup = runtime._lookup_engram_rows


def fixture_state(monkeypatch, metadata_error=False, lookup_error=False, eligible=True):
    entered, release = Event(), Event()
    events: list[str] = []
    pool = ThreadPoolExecutor(max_workers=1)
    state = make_state(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
            )
        ),
        _can_fuse_rope_hash=lambda batch: eligible,
        _reuse_eager_embeddings=False,
        _flash_model=SimpleNamespace(uses_dfly=True),
        prompt_embeds_state=None,
        mm_pruner=None,
        rope_state=object(),
        _engram_lookup_executor=pool,
    )

    workspace = NS(
        row_host=torch.ones(4),
        row_device=torch.zeros(4),
        consumed=Mock(),
        pending=False,
    )
    rows = tuple(torch.empty(1, 1) for _ in range(4))

    def scatter(source, targets):
        for value, target in zip(source, targets):
            target.copy_(value)
        events.append("upload_scatter")
        return True

    monkeypatch.setattr(runtime, "scatter_engram_rows", scatter)
    monkeypatch.setattr(torch.npu, "current_stream", lambda *a: object())

    def prepare(batch, req_states, rope_state=None):
        assert req_states is REQUESTS

        def native():
            events.append("lookup_begin")
            entered.set()
            assert release.wait(3)
            events.append("lookup_end")
            if lookup_error:
                raise RuntimeError("native failure")

        state._engram_pending_rows = runtime._PendingEngramRows(pool.submit(native), workspace, rows, 4, (1, 1))
        return {"prepared_engram": "same_graph_buffers"}

    def metadata(*args, **kwargs):
        if eligible:
            assert entered.wait(3)
            assert not state._engram_pending_rows.future.done()
            events.append("metadata")
            release.set()
        if metadata_error:
            raise ValueError("metadata failure")
        return "metadata_result"

    state.prepare_engram_inputs = prepare
    state._prepare_attn_metadata = metadata
    return state, pool, events


REQUESTS = object()


def test_real_method_overlaps_and_joins_before_publication(monkeypatch):
    state, pool, events = fixture_state(monkeypatch)
    batch = SimpleNamespace(has_prefill=False)
    try:
        assert method(state, batch, REQUESTS, MODE.FULL) == "metadata_result"
        assert events == ["lookup_begin", "metadata", "lookup_end", "upload_scatter"]
        assert batch.hy4_prepared_engram_inputs == {"prepared_engram": "same_graph_buffers"}
        assert state._engram_pending_rows is None and state._engram_defer_lookup is False
    finally:
        pool.shutdown()


@pytest.mark.parametrize("metadata_error,lookup_error", [(True, False), (False, True)])
def test_failure_drains_cpu_task_without_publishing(monkeypatch, metadata_error, lookup_error):
    state, pool, events = fixture_state(monkeypatch, metadata_error, lookup_error)
    batch = SimpleNamespace(has_prefill=False)
    try:
        with pytest.raises((ValueError, RuntimeError)):
            method(state, batch, REQUESTS, MODE.FULL)
        assert "lookup_end" in events and "upload_scatter" not in events
        assert not hasattr(batch, "hy4_prepared_engram_inputs")
        assert state._engram_pending_rows is None and not state._engram_defer_lookup
    finally:
        pool.shutdown()


def test_unsupported_path_retains_original_metadata_call(monkeypatch):
    state, pool, events = fixture_state(monkeypatch, eligible=False)
    try:
        assert method(state, SimpleNamespace(), REQUESTS, MODE.FULL) == "metadata_result"
        assert not events and not hasattr(state, "_engram_pending_rows")
    finally:
        pool.shutdown()


def test_native_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="contract failed: -2"):
        lookup(lambda *args: -2, (1, 2))


def test_batch_result_is_consumed_once_with_original_positions():
    prepare = runtime.FlashModelState.prepare_inputs
    positions = object()
    state = SimpleNamespace(rope_state=SimpleNamespace(get_positions=lambda n: positions))
    prepared = {"prepared_engram": object()}
    batch = SimpleNamespace(hy4_prepared_engram_inputs=prepared, num_tokens_after_padding=48)
    assert prepare(state, batch, REQUESTS) is prepared
    assert prepared["positions"] is positions
    assert not hasattr(batch, "hy4_prepared_engram_inputs")


@pytest.mark.parametrize(
    "mapped,tp,fusable,route",
    [(4, 1, True, "fused"), (4, 2, True, "layer"), (4, 1, False, "layer"), (3, 1, True, "cpu"), (0, 1, True, "cpu")],
)
def test_decode_lookup_uses_one_route_for_hash_storage_and_gather(monkeypatch, mapped, tp, fusable, route):
    torch = MagicMock()
    fused = Mock(return_value=fusable)
    cpu = Mock(return_value=True)
    hash_kernel = Mock()
    monkeypatch.setattr(runtime, "torch", torch)
    monkeypatch.setattr(runtime, "try_prepare_engram_rows", cpu)
    monkeypatch.setattr(runtime, "try_gather_decode_engram_rows", fused)
    monkeypatch.setattr(runtime, "fused_engram_hashes", hash_kernel)
    prepare = runtime.FlashModelState.prepare_engram_inputs
    gather = runtime.FlashModelState._prepare_engram_rows
    hashes = MagicMock(shape=(4, 48, 16))
    hashes.__iter__.return_value = range(4)
    rows = tuple(SimpleNamespace(shape=(48, 16 // tp, 96)) for _ in range(4))
    weight = SimpleNamespace(device=SimpleNamespace(type="cpu"), dtype=torch.bfloat16)
    embeddings = tuple(
        SimpleNamespace(
            has_decode_bf16_mapping=i < mapped,
            tp_size=tp,
            head_start=0,
            head_end=16 // tp,
            vocab_start=0,
            vocab_end=100 + i,
            _host_weight_ptrs=i,
            fp8=False,
            embedding=SimpleNamespace(weight=weight),
            prefetch_rows=Mock(),
        )
        for i in range(4)
    )
    state = SimpleNamespace(
        model=SimpleNamespace(token_lookback_depth=2),
        _graph_decode=True,
        _decode_optimizations=True,
        _engram_embeddings=embeddings,
        _flash_model=Mock(),
        _graph_hashes=hashes,
        prepare_engram_dummy_inputs=lambda *_: {"prepared_engram": (hashes, rows)},
    )
    state._prepare_engram_rows = gather.__get__(state)
    batch = Mock(prepared_prefill=None, is_dummy=False)
    prepare(state, batch, Mock(), rope_state=object())
    packed = hash_kernel.call_args.kwargs["packed_output"]
    assert (packed is not None) == (route == "cpu")
    assert hasattr(state, "_engram_packed_hash_storage") == (route == "cpu")
    assert cpu.call_count == (route == "cpu")
    if route == "cpu":
        assert cpu.call_args.args[3] is packed
    if mapped == 4 and tp == 1:
        fused.assert_called_once_with(hashes, (0, 1, 2, 3), (100, 101, 102, 103), rows)
    else:
        fused.assert_not_called()
    for i, embedding in enumerate(embeddings):
        if route == "layer":
            embedding.prefetch_rows.assert_called_once_with(i, out=rows[i])
        else:
            embedding.prefetch_rows.assert_not_called()


@pytest.mark.parametrize("n", [0, 1, 8, 32])
@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("mask", ["none", "decode", "mixed"])
def test_fields_match_original_and_groups_remain_independent(n, precise, mask):
    meta = SimpleNamespace(
        num_reqs=n,
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32) * 6,
        seq_lens_cpu=torch.arange(n, dtype=torch.int32) + 131072,
        is_prefilling=None
        if mask == "none"
        else torch.tensor([mask == "mixed" and i % 2 == 0 for i in range(n)], dtype=torch.bool),
    )
    prefill = () if meta.is_prefilling is None else tuple(meta.is_prefilling[:n].tolist())
    expected = (
        tuple(meta.query_start_loc_cpu[: n + 1].tolist()),
        tuple(meta.seq_lens_cpu[:n].tolist()),
        tuple(not x for x in prefill) if precise else (),
        prefill,
    )
    with metadata.flash_metadata_batch():
        results = [metadata.flash_request_fields(meta, precise) for _ in range(7)]
        assert all(x == expected and x is results[0] for x in results)
        groups = [
            metadata.FlashAttentionMetadata(
                results[i][0],
                results[i][1],
                torch.tensor([i]),
                torch.tensor([i + 1]),
                results[i][2],
                prefill_reqs=results[i][3],
            )
            for i in range(7)
        ]
        assert len({id(x) for x in groups}) == 7
        assert [x.block_table.item() for x in groups] == list(range(7))
        assert [x.slot_mapping.item() for x in groups] == list(range(1, 8))
    assert metadata._metadata_batch_fields.get() is None
    # Same buffers contain the next batch: old values must never survive the scope.
    meta.seq_lens_cpu.add_(1)
    with metadata.flash_metadata_batch():
        assert metadata.flash_request_fields(meta, precise)[1] == tuple(meta.seq_lens_cpu.tolist())


def test_distinct_sources_and_request_counts_do_not_alias():
    a = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 6, 12]),
        seq_lens_cpu=torch.tensor([10, 20]),
        is_prefilling=None,
    )
    b = SimpleNamespace(**vars(a))
    b.seq_lens_cpu = torch.tensor([30, 40])
    with metadata.flash_metadata_batch():
        assert metadata.flash_request_fields(a, True)[1] == (10, 20)
        assert metadata.flash_request_fields(b, True)[1] == (30, 40)
        b.num_reqs = 1
        assert metadata.flash_request_fields(b, True)[1] == (30,)


def test_nested_and_failed_scopes_reset():
    with metadata.flash_metadata_batch():
        outer = metadata._metadata_batch_fields.get()
        with pytest.raises(RuntimeError), metadata.flash_metadata_batch():
            assert metadata._metadata_batch_fields.get() is not outer
            raise RuntimeError("metadata failure")
        assert metadata._metadata_batch_fields.get() is outer
    assert metadata._metadata_batch_fields.get() is None


def test_download_dependency_runs_off_caller_and_precedes_lookup(monkeypatch):
    entered, release = Event(), Event()
    calls: list[object] = []

    class Download:
        def synchronize(self):
            entered.set()
            assert release.wait(3)
            calls.append("download_complete")

    monkeypatch.setattr(runtime, "_lookup_engram_rows", lambda fn, args: calls.append(("lookup", args)))
    worker = runtime._lookup_engram_rows_after_download
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker, Download(), None, ("this_batch",))
        assert entered.wait(3)
        assert not future.done() and calls == []
        calls.append("caller_metadata")
        release.set()
        future.result(timeout=3)
    assert calls == ["caller_metadata", "download_complete", ("lookup", ("this_batch",))]


def test_download_failure_does_not_read_host_hashes(monkeypatch):
    class Download:
        def synchronize(self):
            raise RuntimeError("D2H failed")

    monkeypatch.setattr(runtime, "_lookup_engram_rows", lambda *a: pytest.fail("read before successful download"))
    worker = runtime._lookup_engram_rows_after_download
    with pytest.raises(RuntimeError, match="D2H failed"):
        worker(Download(), None, ())


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("graph_manager", [False, True])
def test_mask_fusion_is_scoped_to_hy4_decode(enabled, graph_manager):
    runner = SimpleNamespace(model_state=SimpleNamespace(_decode_optimizations=enabled))
    owner = SimpleNamespace(model_runner=runner) if graph_manager else runner

    @mask_write_host_scope
    def call(owner):
        assert _enabled() is enabled
        assert not _enabled(capturing=True)

    assert not _enabled()
    call(owner)
    assert not _enabled()


def test_mask_scope_restores_after_failure_and_excludes_other_models():
    @mask_write_host_scope
    def unrelated(owner):
        assert not _enabled()

    @mask_write_host_scope
    def call(owner):
        assert _enabled()
        unrelated(SimpleNamespace(model_state=object()))
        assert _enabled()
        raise RuntimeError("scope failure")

    owner = SimpleNamespace(model_state=SimpleNamespace(_decode_optimizations=True))
    with pytest.raises(RuntimeError, match="scope failure"):
        call(owner)
    assert not _enabled()


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize("ascend_950", [True, False])
def test_decode_policy_distinguishes_mixed_service_from_kv_consumer(monkeypatch, role, ascend_950):
    config = SimpleNamespace(kv_transfer_config=None if role is None else SimpleNamespace(kv_role=role))
    monkeypatch.setattr(flash_config, "is_950", lambda: ascend_950)
    assert flash_config.is_decode_consumer(config) == (role == "kv_consumer")
    assert flash_config.uses_decode_fusions(config) == (ascend_950 and role != "kv_producer")
