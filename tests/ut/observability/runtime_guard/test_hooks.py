# mypy: ignore-errors
"""Decorator-level tests for runtime_guard step / sample-phase / idle hooks."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.observability.runtime_guard.hooks import (
    get_postprocess_sampled,
    runtime_guard_idle_step,
    runtime_guard_sample_tokens,
    runtime_guard_step,
)

_WORKER_ROOT = Path(__file__).resolve().parents[4] / "vllm_ascend" / "worker"
_PENDING_SO_ATTR = "_pending_scheduler_output"


def _decorator_names(fn_node: ast.FunctionDef) -> list[str]:
    names = []
    for dec in fn_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        names.append(target.attr if isinstance(target, ast.Attribute) else target.id)
    return names


def test_guard_step_sits_below_inference_mode():
    """runtime_guard_step must be INNER: the wave sync runs in inference mode."""
    tree = ast.parse((_WORKER_ROOT / "v2" / "model_runner.py").read_text(encoding="utf-8"))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "execute_model"]
    assert len(fns) == 1
    assert _decorator_names(fns[0]) == ["inference_mode", "runtime_guard_step"]


class _StepRunner:
    """Minimal stand-in exercising runtime_guard_step on a plain class."""

    def __init__(self, guard):
        self.runtime_guard = guard
        self.execute_model_state = None
        self.seen_inference_mode = None
        self.body_ran = False

    @torch.inference_mode()
    @runtime_guard_step
    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False):
        self.body_ran = True
        self.seen_inference_mode = torch.is_inference_mode_enabled()
        return "output"


class _RaisingStepRunner:
    def __init__(self, guard):
        self.runtime_guard = guard
        self.execute_model_state = None

    @torch.inference_mode()
    @runtime_guard_step
    def execute_model(self, scheduler_output):
        raise RuntimeError("boom")


def _scheduler_output(total: int = 4) -> SimpleNamespace:
    return SimpleNamespace(total_num_scheduled_tokens=total)


def _active_guard() -> MagicMock:
    """Guard mock that is not fully off (full sync / sample shells)."""
    guard = MagicMock()
    guard.is_fully_off.return_value = False
    # Avoid MagicMock auto-truthy rare_chars_enabled() opening the pre-sample wrap.
    guard.detectors.rare_chars_enabled.return_value = False
    guard.runtime_config.detector_get.return_value = False
    guard.action_executor.is_action_leader.return_value = False
    return guard


def test_step_runs_sync_inside_inference_mode():
    guard = _active_guard()
    runner = _StepRunner(guard)
    so = _scheduler_output()

    assert runner.execute_model(so) == "output"
    assert runner.body_ran
    # Inner placement: the wave sync executes inside the inference-mode context.
    assert runner.seen_inference_mode is True
    assert getattr(runner, _PENDING_SO_ATTR) is so
    guard.begin_wave.assert_called_once_with(scheduler_output=so, has_scheduled_tokens=True)
    # No-sample step (execute_model_state stays None) flushes end-of-wave.
    guard.end_of_wave.assert_called_once_with(has_scheduled_tokens=False)


def test_step_idle_scheduler_never_arms():
    guard = _active_guard()
    runner = _StepRunner(guard)
    so = _scheduler_output(total=0)

    runner.execute_model(so)
    guard.begin_wave.assert_called_once_with(scheduler_output=so, has_scheduled_tokens=False)


def test_step_skips_flush_when_sample_phase_will_run():
    guard = _active_guard()
    runner = _StepRunner(guard)
    runner.execute_model_state = object()  # sample_tokens will pop it

    runner.execute_model(_scheduler_output())
    guard.end_of_wave.assert_not_called()


def test_step_flushes_dummy_wave_even_with_state():
    guard = _active_guard()
    runner = _StepRunner(guard)
    runner.execute_model_state = object()  # dummy waves never reach sample_tokens

    runner.execute_model(_scheduler_output(), dummy_run=True)
    guard.end_of_wave.assert_called_once_with(has_scheduled_tokens=False)


def test_step_reads_positional_dummy_run():
    guard = _active_guard()
    runner = _StepRunner(guard)
    runner.execute_model_state = object()

    # MRV2 signature: (scheduler_output, intermediate_tensors, dummy_run, ...)
    runner.execute_model(_scheduler_output(), None, True)
    guard.end_of_wave.assert_called_once_with(has_scheduled_tokens=False)


def test_step_flushes_on_body_exception():
    guard = _active_guard()
    runner = _RaisingStepRunner(guard)

    with pytest.raises(RuntimeError):
        runner.execute_model(_scheduler_output())
    guard.end_of_wave.assert_called_once_with(has_scheduled_tokens=False)


def test_step_guardless_keeps_bare_path():
    """UT shells built with ``__new__`` omit ``runtime_guard`` — run bare body."""

    class _Bare:
        def __init__(self):
            self.body_ran = False
            self.execute_model_state = None

        @torch.inference_mode()
        @runtime_guard_step
        def execute_model(self, scheduler_output, *args, **kwargs):
            self.body_ran = True
            return "ok"

    runner = _Bare()
    assert runner.execute_model(_scheduler_output()) == "ok"
    assert runner.body_ran


class _IdleWorker:
    """Minimal stand-in exercising runtime_guard_idle_step on the worker."""

    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.body_ran = False

    @runtime_guard_idle_step
    def execute_dummy_batch(self):
        self.body_ran = True
        return "done"


def test_idle_step_syncs_without_arming():
    guard = _active_guard()
    worker = _IdleWorker(SimpleNamespace(runtime_guard=guard))

    assert worker.execute_dummy_batch() == "done"
    assert worker.body_ran
    # Dummy waves never burn manual_dump and carry no scheduler_output.
    guard.begin_wave.assert_called_once_with(has_scheduled_tokens=False)


def test_idle_step_propagates_sync_failure():
    """Idle sync is a lockstep gate — do not soft-fail (matches busy path)."""
    guard = _active_guard()
    guard.begin_wave.side_effect = RuntimeError("boom")
    worker = _IdleWorker(SimpleNamespace(runtime_guard=guard))

    with pytest.raises(RuntimeError, match="boom"):
        worker.execute_dummy_batch()
    assert not worker.body_ran


def test_idle_step_guardless_keeps_bare_path():
    worker = _IdleWorker(SimpleNamespace())  # no runtime_guard attr

    assert worker.execute_dummy_batch() == "done"
    assert worker.body_ran


def test_worker_dummy_batch_uses_idle_decorator():
    """NPUWorker must route the idle wave sync through the decorator."""
    src = (_WORKER_ROOT / "worker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "execute_dummy_batch"]
    assert len(fns) == 1
    assert _decorator_names(fns[0]) == ["runtime_guard_idle_step", "fault_barrier_wrapper"]
    # The lockstep sync itself lives in the hook, not in the worker body.
    assert "rg.begin_wave" not in src


class _SampleRunner:
    """Minimal stand-in exercising runtime_guard_sample_tokens."""

    def __init__(self, guard):
        self.runtime_guard = guard
        self.order: list[str] = []
        self.speculative_config = None
        self.use_async_scheduling = False
        self.execute_model_state = SimpleNamespace(
            input_batch=SimpleNamespace(req_ids=["r1"]),
            finished_req_ids=["r1"],
        )
        self.run_phase_kwargs = None

    @runtime_guard_sample_tokens
    def sample_tokens(self, grammar_output):
        # Mirrors the runner: original functional body — the decorator only
        # adds guard orchestration around it. The parent chain calls
        # postprocess_sampled (the decorator wraps it to stash spec stats).
        self.order.append("body")
        self.postprocess_sampled("idx", [[7]], [1], 0)
        return SimpleNamespace(sampled_token_ids=[[7]])

    def postprocess_sampled(self, idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc=None):
        # Parent-chain method; the decorator's wrap stashes (sampled, num).
        self.order.append("postprocess")


def test_step_fully_off_skips_sync_shells():
    """Default-off guard: execute_model body only (no sync / eow)."""
    guard = MagicMock()
    guard.is_fully_off.return_value = True
    runner = _StepRunner(guard)

    assert runner.execute_model(_scheduler_output()) == "output"
    assert runner.body_ran
    guard.begin_wave.assert_not_called()
    guard.end_of_wave.assert_not_called()


def test_idle_step_fully_off_skips_sync():
    guard = MagicMock()
    guard.is_fully_off.return_value = True
    worker = _IdleWorker(SimpleNamespace(runtime_guard=guard))

    assert worker.execute_dummy_batch() == "done"
    guard.begin_wave.assert_not_called()


def test_sample_tokens_orchestrates_guard_around_body():
    guard = _active_guard()
    guard.runtime_config.detector_get.return_value = False  # need_pre_sample_hook -> False
    guard.needs_sample_phase_hooks.return_value = False
    runner = _SampleRunner(guard)

    def _run(sample_fn, **kwargs):
        runner.run_phase_kwargs = kwargs
        return sample_fn()

    guard.run_sample_phase.side_effect = _run

    out = runner.sample_tokens("grammar")
    assert out.sampled_token_ids == [[7]]
    # Body ran exactly once inside the guard's sample_fn (the parent chain's
    # postprocess included); result assembled in hooks, not on the runner.
    assert runner.order == ["body", "postprocess"]
    assert runner.run_phase_kwargs == {
        "speculative_config": None,
        "use_async": False,
        "accepted_token_nums_fn": None,
    }


def test_sample_tokens_without_execute_state_ignores_previous_pcp_batch():
    guard = _active_guard()
    guard.runtime_config.detector_get.return_value = False
    guard.needs_sample_phase_hooks.return_value = False
    runner = _SampleRunner(guard)
    runner.execute_model_state = None
    runner.pcp_manager = SimpleNamespace(_sampling_global_batch=SimpleNamespace(req_ids=["previous"]))
    results = []

    def run_phase(sample_fn, **kwargs):
        result = sample_fn()
        results.append(result)
        return result

    guard.run_sample_phase.side_effect = run_phase
    # The parent sample_tokens returns None immediately when there is no execute state.
    sample = runtime_guard_sample_tokens(lambda self, grammar_output: None)
    assert sample(runner, None) is None
    assert results[0].req_ids_output_copy == []
    assert results[0].input_batch is None


def test_resolve_sampling_input_batch_prefers_pcp_sampling_global():
    """Last-PP PCP: use restored sampling batch, not the peeked local partition."""
    from vllm_ascend.observability.runtime_guard.hooks import _resolve_sampling_input_batch

    local = SimpleNamespace(req_ids=["local_only"])
    global_batch = SimpleNamespace(req_ids=["g0", "g1"])
    # Fake PCP with SimpleNamespace (not MagicMock) so the real resolve path is exercised.
    runner = SimpleNamespace(
        pcp_manager=SimpleNamespace(_sampling_global_batch=global_batch, global_batch=global_batch)
    )
    assert _resolve_sampling_input_batch(runner, local) is global_batch
    assert _resolve_sampling_input_batch(SimpleNamespace(pcp_manager=None), local) is local


def test_resolve_sampling_input_batch_refuses_pcp_local_fallback():
    """PCP without sampling/global view must not silently use peeked local ids."""
    from vllm_ascend.observability.runtime_guard.hooks import _resolve_sampling_input_batch

    local = SimpleNamespace(req_ids=["local_only"])
    runner = SimpleNamespace(
        pcp_manager=SimpleNamespace(_sampling_global_batch=None, global_batch=None),
        input_batch=SimpleNamespace(req_ids=["runner_local"]),
    )
    assert _resolve_sampling_input_batch(runner, local) is None
    # No PCP: peeked is the real sampling batch.
    assert _resolve_sampling_input_batch(SimpleNamespace(pcp_manager=None), local) is local
    # No PCP and no peek: fall back to runner.input_batch.
    runner_only = SimpleNamespace(pcp_manager=None, input_batch=SimpleNamespace(req_ids=["from_runner"]))
    assert _resolve_sampling_input_batch(runner_only, None) is runner_only.input_batch


def test_sample_tokens_guardless_keeps_bare_path():
    class _Bare:
        def __init__(self):
            self.order: list[str] = []

        @runtime_guard_sample_tokens
        def sample_tokens(self, grammar_output):
            self.order.append("body")
            return SimpleNamespace(sampled_token_ids=[[1]])

    runner = _Bare()
    out = runner.sample_tokens("grammar")
    assert out.sampled_token_ids == [[1]]
    assert runner.order == ["body"]


def test_sample_tokens_fully_off_bypasses_orchestration():
    guard = MagicMock()
    guard.is_fully_off.return_value = True
    runner = _SampleRunner(guard)

    out = runner.sample_tokens("grammar")
    assert out.sampled_token_ids == [[7]]
    assert runner.order == ["body", "postprocess"]
    guard.run_sample_phase.assert_not_called()


def test_sample_tokens_passes_accepted_token_nums_fn_for_spec():
    guard = _active_guard()
    guard.runtime_config.detector_get.return_value = False  # need_pre_sample_hook -> False
    guard.needs_sample_phase_hooks.return_value = False
    runner = _SampleRunner(guard)
    runner.speculative_config = object()

    def _run(sample_fn, **kwargs):
        result = sample_fn()
        # The wrap stashed the stats from the body's postprocess_sampled call.
        assert get_postprocess_sampled(runner) == ([[7]], [1])
        nums_fn = kwargs["accepted_token_nums_fn"]
        assert nums_fn is not None
        assert nums_fn(result) == [1]
        return result

    guard.run_sample_phase.side_effect = _run
    runner.sample_tokens(None)
    # Full data flow: body postprocess -> wrap stash -> nums_fn.
    assert get_postprocess_sampled(runner) == ([[7]], [1])
