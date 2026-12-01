# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.worker.v2.kv_connector import MambaCopyKVConnector


@pytest.mark.parametrize("sync_load", [True, False])
@pytest.mark.parametrize("non_aggregating_parent", [True, False])
def test_bulk_copy_reads_state_after_pre_forward(monkeypatch, sync_load, non_aggregating_parent):
    """A remote load must update the source before it is copied for forward."""
    from vllm_ascend.worker.v2.model_states import mamba_hybrid
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    memory = {"source": 7, "running": 0}
    events = []

    class DecisionKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: events.append("decision")

    def copy(*args):
        events.append("copy")
        memory["running"] = memory["source"]

    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.__dict__.update(
        _align_mode=True,
        _pending_bulk_copy=None,
        _mamba_state_idx_gpu=None,
        _mamba_src_col_gpu=None,
        _mamba_src_off_gpu=None,
        num_accepted_tokens_gpu=None,
        _finish_previous_layerwise_mamba_copy=lambda: None,
        _get_mamba_group_info=lambda cfg: (None, SimpleNamespace(block_size=384)),
        _ensure_align_ctx=lambda *args: SimpleNamespace(run_fused_precopy=copy),
        _prepare_layerwise_mamba_copy=lambda *args: False,
    )
    monkeypatch.setattr(mamba_hybrid, "preprocess_mamba_align_fused_kernel", DecisionKernel())
    monkeypatch.setattr(mamba_hybrid, "has_kv_transfer_group", lambda: True)
    child = SimpleNamespace(requires_mamba_state_copy_after_load=True)
    connector_group = SimpleNamespace(sub_connectors=[child]) if non_aggregating_parent else child
    monkeypatch.setattr(mamba_hybrid, "get_kv_transfer_group", lambda: connector_group)
    batch = SimpleNamespace(num_reqs=1, idx_mapping=None, query_start_loc=None)
    AscendMambaHybridModelState.preprocess_state(state, batch, (), None, None)
    assert events == ["decision"]
    assert state._pending_bulk_copy is not None

    def load(scheduler_output, **kwargs):
        events.append("pre_forward")
        if sync_load:
            memory["source"] = 42

    inner = SimpleNamespace(pre_forward=load)
    wrapped = MambaCopyKVConnector(inner, lambda: AscendMambaHybridModelState.copy_state_after_kv_load(state))
    wrapped.pre_forward(object(), attn_metadata=object())
    assert events == ["decision", "pre_forward", "copy"]
    assert memory["running"] == (42 if sync_load else 7)
    # The normal forward can now consume the state; a second hook is a no-op.
    AscendMambaHybridModelState.copy_state_after_kv_load(state)
    assert events.count("copy") == 1
    assert state._pending_bulk_copy is None


def test_load_failure_does_not_copy_state():
    inner = SimpleNamespace(pre_forward=Mock(side_effect=ValueError("load failed")))
    copy = Mock()
    wrapped = MambaCopyKVConnector(inner, copy)
    with pytest.raises(ValueError, match="load failed"):
        wrapped.pre_forward(object())
    copy.assert_not_called()


def test_pre_forward_passes_input_batch_and_metadata():
    inner = SimpleNamespace(pre_forward=Mock())
    copy = Mock()
    wrapped = MambaCopyKVConnector(inner, copy)
    scheduler_output, input_batch = object(), object()
    attn_metadata: dict[str, object] = {}
    wrapped.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
    inner.pre_forward.assert_called_once_with(scheduler_output, input_batch, attn_metadata=attn_metadata)
    copy.assert_called_once_with()


def test_post_forward_does_not_inject_removed_arguments():
    output = object()

    class Inner:
        def post_forward(self, finished_req_ids):
            assert finished_req_ids == {"done"}
            return output

    wrapped = MambaCopyKVConnector(Inner(), Mock())
    assert wrapped.post_forward({"done"}) is output


def test_connector_lifecycle_is_forwarded():
    output = object()
    inner = SimpleNamespace(
        pre_forward=Mock(),
        finish_forward=Mock(),
        finalize_step=Mock(),
        post_forward=Mock(return_value=output),
        no_forward=Mock(return_value=output),
        set_disabled=Mock(),
        reset_capture_state=Mock(),
    )
    copy = Mock()
    wrapped = MambaCopyKVConnector(inner, copy)
    wrapped.finish_forward()
    wrapped.finalize_step()
    assert wrapped.post_forward({"done"}, wait_for_save=False) is output
    tokenless_step = object()
    assert wrapped.no_forward(tokenless_step) is output
    wrapped.set_disabled(True)
    wrapped.reset_capture_state()
    inner.finish_forward.assert_called_once_with()
    inner.finalize_step.assert_called_once_with()
    inner.post_forward.assert_called_once_with({"done"}, wait_for_save=False)
    inner.no_forward.assert_called_once_with(tokenless_step)
    inner.set_disabled.assert_called_once_with(True)
    inner.reset_capture_state.assert_called_once_with()
    copy.assert_not_called()


def test_mtp_deferred_finalize_saves_after_draft():
    events = []
    output = object()

    class Inner:
        def post_forward(self, finished_req_ids, defer_finalize=False):
            assert finished_req_ids == {"done"}
            assert defer_finalize
            events.append("collect_results")
            return output

        def finalize_step(self):
            events.append("save_and_clear_metadata")

    copy = Mock()
    wrapped = MambaCopyKVConnector(Inner(), copy)
    assert wrapped.post_forward({"done"}, defer_finalize=True) is output
    assert events == ["collect_results"]
    events.append("draft")
    wrapped.finalize_step()
    assert events == ["collect_results", "draft", "save_and_clear_metadata"]
    copy.assert_not_called()


def test_finalize_step_propagates_save_failure():
    inner = SimpleNamespace(finalize_step=Mock(side_effect=RuntimeError("save failed")))
    wrapped = MambaCopyKVConnector(inner, Mock())
    with pytest.raises(RuntimeError, match="save failed"):
        wrapped.finalize_step()
    inner.finalize_step.assert_called_once_with()


def test_wrappers_keep_runner_state_independent():
    copy_a, copy_b = Mock(), Mock()
    inner = SimpleNamespace(pre_forward=Mock())
    first = MambaCopyKVConnector(inner, copy_a)
    second = MambaCopyKVConnector(inner, copy_b)
    first.pre_forward(None)
    copy_a.assert_called_once_with()
    copy_b.assert_not_called()
    second.pre_forward(None)
    assert copy_a.call_count == 1
    copy_b.assert_called_once_with()


@pytest.mark.parametrize("failed", [True, False])
def test_finish_execution_cleans_failed_copy_and_finishes_metadata(failed):
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    ctx = Mock()
    pending = (ctx, 1, Mock())
    state._pending_bulk_copy = pending
    state.device_metadata = Mock()

    state.finish_execution(failed=failed)

    assert state._pending_bulk_copy is (None if failed else pending)
    state.device_metadata.finish.assert_called_once_with()
    if failed:
        # A failed load must not leave stale state to copy on a later hook.
        state.copy_state_after_kv_load()
        ctx.run_fused_precopy.assert_not_called()


def _make_layerwise_metadata_lifecycle(monkeypatch, non_aggregating_parent=False):
    """Use the real pre_forward binder and Store hooks with observable state."""
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.worker.v2.model_states import mamba_hybrid
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    memory = {"source": 7, "running": 0}
    events = []
    current = {"load": False}

    class DecisionKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: events.append("decision")

    def bulk_copy(*args):
        events.append("bulk_copy")
        memory["running"] = memory["source"]

    def prepare_step(metadata):
        events.append("bind")
        current["load"] = any(r.load_spec is not None and r.load_spec.can_load for r in metadata.requests)

    def layer_load():
        if current["load"]:
            events.append("layer_load")
            memory["source"] = 42

    worker = SimpleNamespace(
        prepare_layerwise_step=prepare_step,
        _extract_physical_layer_index=lambda name: 0,
        wait_for_layer_load=layer_load,
        dflash_draft_layer_names=(),
    )
    store = AscendStoreConnector.__new__(AscendStoreConnector)
    store.__dict__.update(
        use_layerwise=True,
        backend_name="memcache",
        requires_mamba_state_copy_after_layer_load=True,
        requires_mamba_state_copy_after_load=False,
        _connector_metadata=None,
        _mamba_state=None,
        _loaded_layer=None,
        connector_worker=worker,
        handle_preemptions=lambda metadata: None,
    )
    group = store
    if non_aggregating_parent:
        group = SimpleNamespace(
            sub_connectors=[store],
            prepare_mamba_state_copy=store.prepare_mamba_state_copy,
            finish_mamba_state_copy=store.finish_mamba_state_copy,
        )
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.__dict__.update(
        _align_mode=True,
        _pending_bulk_copy=None,
        _layerwise_mamba_copy=None,
        _mamba_state_idx_gpu=None,
        _mamba_src_col_gpu=None,
        _mamba_src_off_gpu=None,
        num_accepted_tokens_gpu=None,
        device_metadata=Mock(),
        _get_mamba_group_info=lambda cfg: (None, SimpleNamespace(block_size=384)),
        _ensure_align_ctx=lambda *args: SimpleNamespace(run_fused_precopy=bulk_copy),
        _get_layer_state_ranges=lambda cfg: {"linear_attn": (0, 1)},
    )

    def layer_copy(name):
        events.append("layer_copy")
        memory["running"] = memory["source"]
        state._layerwise_mamba_copy.pending_layers.remove(name)

    state.do_mamba_copy_for_layer = layer_copy
    monkeypatch.setattr(mamba_hybrid, "preprocess_mamba_align_fused_kernel", DecisionKernel())
    monkeypatch.setattr(mamba_hybrid, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(mamba_hybrid, "get_kv_transfer_group", lambda: group)
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.__dict__.update(
        kv_connector=store,
        _disabled=False,
        _build_load_kwargs=lambda *args: {},
        # Layerwise start_load_kv prepares no payload; the layer hook loads it.
        _start_load_kv=lambda: None,
    )
    wrapped = MambaCopyKVConnector(active, state.copy_state_after_kv_load)
    batch = SimpleNamespace(num_reqs=1, idx_mapping=None, query_start_loc=None)

    def step(has_load, full_replay=False, stale_load=None):
        metadata = SimpleNamespace(
            requests=[SimpleNamespace(load_spec=SimpleNamespace(can_load=True) if has_load else None)]
        )
        scheduler = SimpleNamespace(kv_connector_metadata=metadata, has_sync_kv_loads=has_load)
        if stale_load is None:
            assert not store.has_connector_metadata()
        else:
            # Async/deferred finalization can leave the preceding step bound.
            store._connector_metadata = SimpleNamespace(
                requests=[SimpleNamespace(load_spec=SimpleNamespace(can_load=stale_load))]
            )
        state.preprocess_state(batch, (), object(), None)
        # Do not stop before the load: the regression must demonstrate that
        # the checkpoint becomes 42 while a premature running copy stays 7.
        running_before_bind = memory["running"]
        wrapped.pre_forward(scheduler, batch, attn_metadata={} if full_replay else None)
        if has_load:
            deferred = state._layerwise_mamba_copy is not None
            running_before_layer_load = memory["running"]
            store.wait_for_layer_load("linear_attn")
            assert memory == {"source": 42, "running": 42}
            assert deferred
            assert running_before_layer_load == 0
        else:
            # FULL no-load replay never calls Python attention layer hooks.
            assert state._layerwise_mamba_copy is None
            assert memory["running"] == memory["source"]
        assert running_before_bind == 0
        assert state._pending_bulk_copy is None
        store.clear_connector_metadata()

    return SimpleNamespace(
        state=state, store=store, group=group, wrapped=wrapped, memory=memory, events=events, step=step
    )


@pytest.mark.parametrize("non_aggregating_parent", [False, True])
def test_layerwise_copy_waits_for_current_step_metadata(monkeypatch, non_aggregating_parent):
    # Both eager and piecewise execute the same real Python load/copy hooks.
    case = _make_layerwise_metadata_lifecycle(monkeypatch, non_aggregating_parent)
    case.step(True)
    assert case.events == ["decision", "bind", "layer_load", "layer_copy"]
    assert case.memory == {"source": 42, "running": 42}


def test_full_no_load_copies_without_python_layer_hooks(monkeypatch):
    case = _make_layerwise_metadata_lifecycle(monkeypatch)
    case.step(False, full_replay=True)
    assert case.events == ["decision", "bind", "bulk_copy"]
    assert case.memory == {"source": 7, "running": 7}


def test_layerwise_metadata_load_no_load_transitions(monkeypatch):
    case = _make_layerwise_metadata_lifecycle(monkeypatch)
    for index, has_load in enumerate((True, False, False, True)):
        case.memory.update(source=7 + index, running=0)
        start = len(case.events)
        case.step(has_load, full_replay=not has_load)
        assert case.events[start:] == (
            ["decision", "bind", "layer_load", "layer_copy"] if has_load else ["decision", "bind", "bulk_copy"]
        )


def test_failed_layerwise_bind_drops_pending_copy(monkeypatch):
    case = _make_layerwise_metadata_lifecycle(monkeypatch)
    batch = SimpleNamespace(num_reqs=1, idx_mapping=None, query_start_loc=None)
    case.state.preprocess_state(batch, (), object(), None)
    assert case.state._pending_bulk_copy is not None
    case.wrapped._connector.pre_forward = Mock(side_effect=RuntimeError("bind failed"))
    with pytest.raises(RuntimeError, match="bind failed"):
        case.wrapped.pre_forward(object())
    case.state.finish_execution(failed=True)
    case.state.copy_state_after_kv_load()
    assert case.state._pending_bulk_copy is None
    assert case.memory["running"] == 0


def test_no_connector_keeps_immediate_mamba_copy(monkeypatch):
    from vllm_ascend.worker.v2.model_states import mamba_hybrid

    case = _make_layerwise_metadata_lifecycle(monkeypatch)
    monkeypatch.setattr(mamba_hybrid, "has_kv_transfer_group", lambda: False)
    batch = SimpleNamespace(num_reqs=1, idx_mapping=None, query_start_loc=None)
    case.state.preprocess_state(batch, (), object(), None)
    assert case.events == ["decision", "bulk_copy"]
    assert case.memory["running"] == 7
    assert case.state._pending_bulk_copy is None


@pytest.mark.parametrize("previous_load,current_load", [(False, True), (True, False)])
def test_stale_metadata_does_not_choose_current_copy_path(monkeypatch, previous_load, current_load):
    case = _make_layerwise_metadata_lifecycle(monkeypatch)
    case.step(current_load, full_replay=not current_load, stale_load=previous_load)
    assert case.events == (
        ["decision", "bind", "layer_load", "layer_copy"] if current_load else ["decision", "bind", "bulk_copy"]
    )
    assert case.memory["running"] == (42 if current_load else 7)
