# mypy: ignore-errors
"""Unified v1/v2 pre-sample wrap + v2 output proxy + sample-phase wiring tests."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.observability.runtime_guard.hooks import (
    check_before_sample_from_batch,
    stash_pre_sample_logits,
    take_pre_sample_logits,
    wrap_compute_logits_for_pre_sample,
)
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor, SamplePhaseResult

from ._helpers import bare_processor


class _FakeDfx:
    def __init__(self, runner=None, *, logits_finite: bool = True, rare_chars: bool = False):
        self.runner = runner
        self.calls = []
        # Match production: wrap only invokes check_before_sample when a
        # pre-sample detector is enabled.
        self.runtime_config = SimpleNamespace(
            detector_get=lambda sec, key, default=None: {
                ("logits_finite", "enabled"): logits_finite,
                ("rare_chars", "enabled"): rare_chars,
            }.get((sec, key), default)
        )

    def check_before_sample(self, **kwargs):
        self.calls.append(kwargs)

    def feed_rare_logprobs(self, output, batch=None):
        return None


class _FakeModel:
    def __init__(self, logits):
        self.logits = logits
        self.calls = 0

    def compute_logits(self, hidden_states):
        self.calls += 1
        return self.logits


def _make_runner(logits, dfx):
    model = _FakeModel(logits)
    return SimpleNamespace(model=model, runtime_guard=dfx), model


def test_wrap_fires_once_for_two_compute_logits_calls():
    dfx = _FakeDfx()
    runner, model = _make_runner("logits-tensor", dfx)
    with wrap_compute_logits_for_pre_sample(runner, "batch"):
        assert model.compute_logits("h") == "logits-tensor"
        assert model.compute_logits("h") == "logits-tensor"
    assert model.calls == 2
    assert len(dfx.calls) == 1  # once-fire: v2 samples + prompt logprobs both call it
    assert dfx.calls[0]["logits"] == "logits-tensor"
    assert "scheduler_output" not in dfx.calls[0]


def test_wrap_retries_when_pcp_batch_missing_then_available():
    """Do not set fired until a usable batch exists (restore may land mid-context)."""
    dfx = _FakeDfx()
    runner, model = _make_runner("logits-tensor", dfx)
    global_batch = SimpleNamespace(req_ids=["g0"], logits_indices=[0])
    pcp = SimpleNamespace(_sampling_global_batch=None, global_batch=None)
    runner.pcp_manager = pcp
    with wrap_compute_logits_for_pre_sample(runner, SimpleNamespace(req_ids=["local"])):
        assert model.compute_logits("h") == "logits-tensor"
        assert len(dfx.calls) == 0
        pcp._sampling_global_batch = global_batch
        assert model.compute_logits("h") == "logits-tensor"
    assert len(dfx.calls) == 1
    assert dfx.calls[0]["logits"] == "logits-tensor"
    assert dfx.calls[0]["input_batch"] is global_batch


def test_stash_clones_tensor_before_grammar_rewrite():
    runner = SimpleNamespace()
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    stash_pre_sample_logits(runner, logits)
    logits.fill_(0.0)
    stashed = take_pre_sample_logits(runner)
    assert stashed is not None
    assert not torch.equal(stashed, logits)
    assert stashed.tolist() == [[1.0, 2.0, 3.0]]


def test_wrap_fires_once_on_batch_sharded_all_to_all_path():
    """batch-sharded sample uses compute_logits_local + all_to_all, not compute_logits."""
    sample_globals = getattr(GPUModelRunner.sample, "__globals__", None)
    patch_name = None
    if isinstance(sample_globals, dict):
        for name in ("all_to_all_vocab_shards", "all_to_all_logits"):
            if name in sample_globals:
                patch_name = name
                break
    if patch_name is None:
        import pytest

        pytest.skip(
            "installed vLLM GPUModelRunner.sample has no batch-sharded all_to_all_vocab_shards / all_to_all_logits"
        )

    dfx = _FakeDfx()
    runner = SimpleNamespace(model=_FakeModel("unused"), runtime_guard=dfx, vocab_size=2, input_batch="batch")
    orig = sample_globals[patch_name]

    def fake_all_to_all(*_args, **_kwargs):
        # Wider than vocab_size — sample trims after all-to-all.
        return torch.tensor([[1.0, 2.0, 9.0], [3.0, 4.0, 9.0]])

    sample_globals[patch_name] = fake_all_to_all
    try:
        with wrap_compute_logits_for_pre_sample(runner, "batch"):
            out = sample_globals[patch_name](torch.zeros(1, 1), None)
            out2 = sample_globals[patch_name](torch.zeros(1, 1), None)
    finally:
        sample_globals[patch_name] = orig

    assert out.shape[-1] == 3
    assert out2.shape[-1] == 3
    assert len(dfx.calls) == 1
    assert dfx.calls[0]["logits"].shape == (2, 2)  # trimmed to vocab_size
    assert dfx.calls[0]["logits"].tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_wrap_restores_compute_logits():
    dfx = _FakeDfx()
    runner, model = _make_runner("L", dfx)
    original = model.compute_logits
    with wrap_compute_logits_for_pre_sample(runner, "batch"):
        pass
    assert model.compute_logits == original
    assert (
        not hasattr(model, "__dict__")
        or "compute_logits" not in model.__dict__
        or (model.__dict__["compute_logits"] is original)
    )


def test_from_batch_falls_back_to_runner_logits_indices():
    runner = SimpleNamespace(logits_indices=[1, 2])
    dfx = _FakeDfx(runner=runner)
    check_before_sample_from_batch(dfx, "L", SimpleNamespace())
    call = dfx.calls[0]
    assert call["logits_indices"] == [1, 2]
    assert "positions" not in call
    assert "scheduler_output" not in call


def test_from_batch_prefers_input_batch_logits_indices():
    runner = SimpleNamespace(logits_indices=[9])
    dfx = _FakeDfx(runner=runner)
    batch = SimpleNamespace(logits_indices=[7], num_tokens=5)
    check_before_sample_from_batch(dfx, "L", batch)
    call = dfx.calls[0]
    assert call["logits_indices"] == [7]


def test_run_sample_phase_invokes_spec_hooks():
    """Production golden path: check_after_spec runs via orchestrator."""
    RuntimeGuardProcessor.reset_for_tests()
    p = bare_processor()
    calls: list[str] = []

    def after_spec(*_a, **_k):
        calls.append("check_after_spec")

    p.check_after_spec = after_spec  # type: ignore[method-assign]
    p.should_check_after_spec = lambda: True  # type: ignore[method-assign]
    p.mark_finished = lambda *a, **k: calls.append("mark_finished")  # type: ignore[method-assign]
    p.record_sample_waves = lambda *a, **k: calls.append("waves")  # type: ignore[method-assign]
    p.check_after_sample = lambda *a, **k: calls.append("after_sample")  # type: ignore[method-assign]

    def sample_fn():
        calls.append("sample")
        return SamplePhaseResult(
            scheduler_output=None,
            input_batch=None,
            model_runner_output=None,
            sampler_output=SimpleNamespace(sampled_token_ids=[1]),
            valid_sampled_token_ids=[1],
            req_ids_output_copy=["r1"],
            finished_req_ids=None,
        )

    p.run_sample_phase(
        sample_fn=sample_fn,
        speculative_config=object(),
        use_async=False,
        accepted_token_nums_fn=lambda _r: [1],
    )
    assert calls[0] == "sample"
    assert "sample" in calls
    assert "check_after_spec" in calls
    assert "after_sample" in calls
    # Spec check runs before wave stamp / after_sample in the orchestrator.
    assert calls.index("check_after_spec") < calls.index("after_sample")


def test_runners_call_run_sample_phase():
    """Source contract: v2 sample_tokens must invoke the orchestrator via hooks."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "vllm_ascend"
    v2 = (root / "worker" / "v2" / "model_runner.py").read_text(encoding="utf-8")
    hooks = (root / "observability" / "runtime_guard" / "hooks.py").read_text(encoding="utf-8")
    # v2 routes it through the shared decorator; the method body is the
    # original functional logic (no _rg_* / guard hook split / runner-side
    # stash — the postprocess stash lives in the decorator's wrap).
    assert "run_sample_phase(" in hooks
    assert "@runtime_guard_sample_tokens" in v2
    assert "note_postprocess_sampled" not in v2
    assert "_prepare_sample_tokens" not in v2
    assert "_finalize_sample_tokens" not in v2
    assert "_rg_sample_phase_result" not in v2
    assert "_rg_before_sample_phase" not in v2
    assert "_rg_after_sample_phase" not in v2


def test_d11_async_model_runner_output_defers_after_sample():
    """W2-3/D-11: sync scheduling + AsyncModelRunnerOutput must not after-sample early.

    v2 always returns AsyncOutput; padded sampled_token_ids inflate IO until
    get_output trims with num_sampled.
    """
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

    from vllm_ascend.observability.runtime_guard.processor import SamplePhaseResult

    class _FakeAsync(AsyncModelRunnerOutput):
        def get_output(self) -> ModelRunnerOutput:
            raise AssertionError("run_sample_phase must not call get_output")

        def get_kv_connector_output(self) -> None:
            return None

    RuntimeGuardProcessor.reset_for_tests()
    p = bare_processor()
    calls: list[str] = []
    p.mark_finished = lambda *a, **k: calls.append("mark_finished")  # type: ignore[method-assign]
    p.record_sample_waves = lambda *a, **k: calls.append("waves")  # type: ignore[method-assign]
    p.check_after_sample = lambda *a, **k: calls.append("after_sample")  # type: ignore[method-assign]
    p.should_check_after_spec = lambda: False  # type: ignore[method-assign]
    p.needs_sample_phase_hooks = lambda: True  # type: ignore[method-assign]

    padded = [[7, 0, 0, 0]]  # would over-append if checked here

    def sample_fn():
        return SamplePhaseResult(
            scheduler_output=None,
            input_batch=None,
            model_runner_output=_FakeAsync(),
            sampler_output=SimpleNamespace(sampled_token_ids=padded),
            valid_sampled_token_ids=padded,
            req_ids_output_copy=["r1"],
            finished_req_ids=None,
        )

    p.run_sample_phase(
        sample_fn=sample_fn,
        speculative_config=None,
        use_async=False,
    )
    assert "waves" in calls
    assert "after_sample" not in calls


def test_d11_ascend_async_output_appends_trimmed_once():
    """AscendAsyncOutput.get_output is the sole after-sample append for v2."""
    from vllm_ascend.observability.runtime_guard.hooks import AscendAsyncOutput
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()

    out = SimpleNamespace(sampled_token_ids=[[42]], req_ids=["poem"])
    inner = MagicMock()
    inner.get_output.return_value = out

    appended: list[tuple] = []

    class _Guard:
        def check_after_sample(self, sampled_token_ids, req_ids=None):
            RequestIoSnapshotManager.get().append_batch(req_ids, sampled_token_ids)
            appended.append((list(sampled_token_ids), list(req_ids or [])))

        def feed_rare_logprobs(self, output, batch=None):
            return None

        def take_step_rare_batch(self):
            return None

    runner = SimpleNamespace(runtime_guard=_Guard())
    assert AscendAsyncOutput(inner, runner).get_output() is out
    assert appended == [([[42]], ["poem"])]
    st = RequestGuardStore.get().get_state("poem")
    assert st is not None
    assert st.output_token_ids == [42]


class _FakeUvaBuf:
    def __init__(self, host):
        self.np = host


class _FakeStaged:
    """Staged-tensor stand-in: host mirror via ``_uva_buf.np`` + device view."""

    def __init__(self, host, gpu):
        self._uva_buf = _FakeUvaBuf(host)
        self.gpu = gpu


def _fake_req_states(rows):
    """MRV2-like ``req_states`` from ``(prompt_ids, output_ids)`` pairs.

    Mirrors the NPU reality: decode appends land only on ``.gpu``; the host
    mirror inside ``_uva_buf.np`` stays zero forever.
    """
    import numpy as np
    import torch

    n = len(rows)
    max_len = max(len(p) + len(o) for p, o in rows)
    host_all = np.zeros((n, max_len), dtype=np.int64)
    gpu_all = torch.zeros((n, max_len), dtype=torch.int64)
    for i, (p, o) in enumerate(rows):
        seq = list(p) + list(o)
        gpu_all[i, : len(seq)] = torch.tensor(seq, dtype=torch.int64)
    return SimpleNamespace(
        req_id_to_index={f"req-{i}": i for i in range(n)},
        prompt_len=SimpleNamespace(np=np.array([len(p) for p, _ in rows], dtype=np.int64)),
        # 1-D, shape [max_num_reqs] — matches vllm gpu states.py total_len.
        total_len=_FakeStaged(np.zeros(n, dtype=np.int64), torch.tensor([len(p) + len(o) for p, o in rows])),
        all_token_ids=_FakeStaged(host_all, gpu_all),
    )


def test_read_staged_row_prefers_fresh_host_mirror():
    import numpy as np

    from vllm_ascend.observability.runtime_guard.io import _read_staged_row

    staged = _FakeStaged(np.array([[5, 6, 7, 0]], dtype=np.int64), gpu=None)
    assert _read_staged_row(staged, 0, 3) == [5, 6, 7]
    assert _read_staged_row(staged, 0, 0) == []


def test_read_staged_row_falls_to_gpu_when_host_mirror_stale():
    import numpy as np
    import torch

    from vllm_ascend.observability.runtime_guard.io import _read_staged_row

    staged = _FakeStaged(np.zeros((1, 4), dtype=np.int64), torch.tensor([[1, 2, 3, 4]]))
    assert _read_staged_row(staged, 0, 4) == [1, 2, 3, 4]


def test_output_preserves_real_zero_ids_when_host_contains_a_prior_request():
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    states = _fake_req_states([([0], [0, 0])])
    states.all_token_ids._uva_buf.np[0] = [9, 8, 7]
    snap = RequestIoSnapshotManager.get().snapshot(
        SimpleNamespace(req_states=states), "req-0", include_token_ids=True, use_cache=False
    )
    assert snap.prompt_token_ids == [0]
    assert snap.output_token_ids == [0, 0]


def test_req_state_index_follows_request_id_after_batch_reordering():
    from vllm_ascend.observability.runtime_guard.state import request_state_index

    states = _fake_req_states([([1], [2]), ([3], [4])])
    assert request_state_index(states, "req-1") == 1
    assert request_state_index(states, "req-0") == 0
    states.req_ids = ["missing", "req-1"]  # Stale list after slot 0 was recycled.
    assert request_state_index(states, "missing") is None


def test_batch_output_falls_back_to_matching_id_when_batch_map_is_incomplete():
    from vllm_ascend.observability.runtime_guard.io import output_token_count_for_request
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    batch = SimpleNamespace(req_ids=["B", "A"], req_id_to_index={"B": 0}, req_output_token_ids=[[7], [8, 9]])
    assert output_token_count_for_request(SimpleNamespace(input_batch=batch), "A", req_idx=0) == 2


def test_spec_acceptance_reads_device_length_only_on_alert(monkeypatch):
    from vllm_ascend.observability.runtime_guard import io
    from vllm_ascend.observability.runtime_guard.detector import spec_acceptance
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    runner = SimpleNamespace(tp_rank=0, req_states=_fake_req_states([([1], [2, 3, 4])]))
    monkeypatch.setattr(spec_acceptance, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    read_row = MagicMock(wraps=io._read_staged_row)
    monkeypatch.setattr(io, "_read_staged_row", read_row)
    detector = spec_acceptance.SpecAcceptanceDetector(runner=runner)
    request = SimpleNamespace(prev_num_draft_len=4, prompt_token_ids=[1])
    window = detector.schema.defaults_dict()["window"]
    for _ in range(window + 1):
        assert detector.check_one(0, "req-0", request, 3, [1, 2, 3, 4]) is None
    read_row.assert_not_called()

    for _ in range(window):
        alert = detector.check_one(0, "req-0", request, 1, [1, 2, 3, 4])
        if alert is not None:
            break
    assert alert is not None and alert.log_context["output_token_count"] == 3
    read_row.assert_called_once_with(runner.req_states.total_len, 0, 1)


def test_output_from_req_states_reads_device_side_appends():
    from vllm_ascend.observability.runtime_guard.io import _output_from_req_states

    runner = SimpleNamespace(req_states=_fake_req_states([([10, 11, 12, 13], [90, 91, 92])]))
    assert _output_from_req_states(runner, "req-0") == (3, [90, 91, 92])


def test_output_token_count_uses_v2_staged_tensors_when_v1_paths_empty():
    from vllm_ascend.observability.runtime_guard.io import output_token_count_for_request
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    runner = SimpleNamespace(req_states=_fake_req_states([([10, 11], [42, 43, 44])]))
    assert output_token_count_for_request(runner, "req-0", 0) == 3


def test_snapshot_reports_prompt_and_output_for_v2_runner():
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()

    runner = SimpleNamespace(req_states=_fake_req_states([([10, 11], [42, 43])]))
    snap = RequestIoSnapshotManager.get().snapshot(runner, "req-0", 0, include_token_ids=True)
    assert snap.prompt_token_ids == [10, 11]
    assert snap.prompt_token_count == 2
    assert snap.output_token_ids == [42, 43]
    assert snap.output_token_count == 2
