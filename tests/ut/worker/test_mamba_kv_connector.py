# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_ascend.worker.v2.kv_connector import (
    C8VScaleKVConnector,
    MambaCopyKVConnector,
    _ForwardingKVConnector,
)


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
        prefix_caching=True,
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


def test_forwarding_wrapper_covers_all_base_kv_connector_methods():
    """Ensure no public method on vLLM's KVConnector is silently swallowed."""
    base_methods = {
        name
        for name, attr in KVConnector.__dict__.items()
        if not name.startswith("_") and callable(attr)
    }
    forwarded_methods = {
        name
        for name, attr in _ForwardingKVConnector.__dict__.items()
        if not name.startswith("_") and callable(attr)
    }
    missing = base_methods - forwarded_methods
    assert not missing, f"Unforwarded KVConnector methods: {sorted(missing)}"


@pytest.mark.parametrize("wrapper_kind", ["mamba", "c8"])
def test_kv_wrappers_forward_mrope_preemption_checksum_and_poll_hooks(wrapper_kind):
    output = object()
    taker = Mock()
    sched_out = object()
    inner = SimpleNamespace(
        requires_step_completion=True,
        handle_preemptions=Mock(),
        record_mrope_position_delta=Mock(),
        add_kv_checksums=Mock(return_value=output),
        next_poll_time=Mock(return_value=12.5),
        poll=Mock(),
        transfer_results_taker=Mock(return_value=taker),
    )
    if wrapper_kind == "mamba":
        wrapped = MambaCopyKVConnector(inner, Mock())
    else:
        cfg = SimpleNamespace(num_blocks=1, kv_cache_groups=[])
        wrapped = C8VScaleKVConnector(inner, cfg, {})

    assert wrapped.requires_step_completion is True
    inner.requires_step_completion = False
    assert wrapped.requires_step_completion is False
    wrapped.requires_step_completion = True
    assert inner.requires_step_completion is True
    wrapped.handle_preemptions(sched_out)
    wrapped.record_mrope_position_delta("req-1", -42)
    assert wrapped.add_kv_checksums(output) is output
    assert wrapped.next_poll_time() == 12.5
    wrapped.poll()
    assert wrapped.transfer_results_taker() is taker

    inner.handle_preemptions.assert_called_once_with(sched_out)
    inner.record_mrope_position_delta.assert_called_once_with("req-1", -42)
    inner.add_kv_checksums.assert_called_once_with(output)
    inner.next_poll_time.assert_called_once_with()
    inner.poll.assert_called_once_with()
    inner.transfer_results_taker.assert_called_once_with()
