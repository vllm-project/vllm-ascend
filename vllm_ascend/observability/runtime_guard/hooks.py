#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

"""Decorators that wire runtime_guard into the engine loop.

Goal: keep ModelRunner/Worker free of runtime_guard types and ``_rg_*``
protocol methods where practical, and keep every decorator pure
observability — the decorated methods keep their original functional bodies,
and the decorators only add wave sync / sample-phase orchestration around them.

v2 uses :func:`runtime_guard_step` on ``execute_model`` and
:func:`runtime_guard_sample_tokens` on ``sample_tokens`` (pre-sample logits
wrap + SamplePhaseResult assembly + async after-sample wrap). ModelRunner
v1 is **not** wired — runtime_guard is v2-only. Decorated v2 runners always
have ``runtime_guard`` from ``RuntimeGuardProcessor.bind``.

Decorator placement: guard step decorators must sit INSIDE
``@torch.inference_mode()`` so wave sync stays in that context. The worker
idle decorator has no inference-mode wrapper — ``_dummy_run`` owns it.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorOutput
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.processor import SamplePhaseResult

logger = init_logger_ascend(__name__)

# Stashed by ``runtime_guard_step`` for the same-wave sample phase.
_SCHEDULER_OUTPUT_ATTR = "_pending_scheduler_output"


def runtime_guard_step(execute_model_fn):
    """Wave-level runtime_guard sync for ``execute_model`` (v2).

    - before the step body: ``begin_wave`` (config bus, wave arm, reap;
      no-op on non-last PP)
    - ``finally``: ``end_of_wave(has_scheduled_tokens=False)`` on no-sample paths
      (early return / exception / dummy wave) so last-PP lockstep collectives
      can never be skipped.

    Must be listed BELOW ``@torch.inference_mode()``.
    Production runners always ``bind``; UT shells built with ``__new__`` may
    omit the attribute — skip the guard and run the bare body.
    """

    @functools.wraps(execute_model_fn)
    def wrapper(self, scheduler_output, *args, **kwargs):
        guard = getattr(self, "runtime_guard", None)
        if guard is None:
            return execute_model_fn(self, scheduler_output, *args, **kwargs)
        if guard.is_fully_off():
            return execute_model_fn(self, scheduler_output, *args, **kwargs)
        setattr(self, _SCHEDULER_OUTPUT_ATTR, scheduler_output)
        dummy_run = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        has_scheduled_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0) > 0
        guard.begin_wave(scheduler_output=scheduler_output, has_scheduled_tokens=has_scheduled_tokens)
        try:
            return execute_model_fn(self, scheduler_output, *args, **kwargs)
        finally:
            # Collectives must stay lockstep — do not soft-fail this gate.
            if dummy_run or self.execute_model_state is None:
                guard.end_of_wave(has_scheduled_tokens=False)

    return wrapper


def runtime_guard_idle_step(dummy_batch_fn):
    """Worker-level wave sync for idle DP ranks (``execute_dummy_batch``).

    Same last-PP lockstep gate as ``runtime_guard_step`` — do not soft-fail
    ``begin_wave`` (busy last-PP TP ranks take the same collectives). Guard
    lives on ``self.model_runner`` when v2 is bound; v1 runners have no guard yet.
    """

    @functools.wraps(dummy_batch_fn)
    def wrapper(self, *args, **kwargs):
        # Worker may still construct unwired v1 runners — skip when unbound.
        guard = getattr(self.model_runner, "runtime_guard", None)
        if guard is not None and not guard.is_fully_off():
            guard.begin_wave(has_scheduled_tokens=False)
        return dummy_batch_fn(self, *args, **kwargs)

    return wrapper


def _peek_sample_pre_state(runner: Any) -> tuple[Any, Any]:
    """Peek ephemeral execute_model_state before parent ``sample_tokens`` pops it.

    Keep ``finished_req_ids`` from this pre-pop state — it is what
    :meth:`RuntimeGuardProcessor.mark_finished` needs and disappears after the
    pop. The peeked ``input_batch`` may still be the PCP **local** partition;
    do **not** treat it as the sampling attribution table under PCP (see
    :func:`_resolve_sampling_input_batch`).
    """
    state = getattr(runner, "execute_model_state", None)
    input_batch = getattr(state, "input_batch", None) if state is not None else None
    finished_req_ids = getattr(state, "finished_req_ids", None) if state is not None else None
    return input_batch, finished_req_ids


def _resolve_sampling_input_batch(runner: Any, peeked_batch: Any) -> Any:
    """Return the batch that matches sample / logits row order, or ``None``.

    On last-PP with PCP, ``restore_for_sampling`` runs *after*
    ``execute_model_state`` is cleared and stashes the sampling view on
    ``pcp_manager`` (``_sampling_global_batch`` / ``global_batch``). Prefer that
    over the pre-pop local partition so detectors attribute the correct req rows.

    When PCP is active but neither global view is available, return ``None``
    (with a warning) instead of the peeked local batch — silent fallback would
    write the wrong ``req_id``. Without PCP, peeked / ``runner.input_batch`` is
    the only batch and is safe.
    """
    pcp = getattr(runner, "pcp_manager", None)
    if pcp is None:
        if peeked_batch is not None:
            return peeked_batch
        fallback = getattr(runner, "input_batch", None)
        if fallback is None:
            logger.warning_once(
                "[runtime_guard] no sampling input_batch available for attribution; "
                "skipping req_id binding for this sample phase"
            )
        return fallback
    sampling = getattr(pcp, "_sampling_global_batch", None)
    if sampling is not None:
        return sampling
    try:
        global_batch = getattr(pcp, "global_batch", None)
    except Exception:
        global_batch = None
    if global_batch is not None:
        return global_batch
    logger.warning_once(
        "[runtime_guard] PCP active but sampling/global batch missing after "
        "restore; refusing peeked local batch to avoid wrong req_id attribution"
    )
    return None


def _build_sample_phase_result(runner: Any, output: Any, input_batch: Any, finished_req_ids: Any) -> SamplePhaseResult:
    """Assemble SamplePhaseResult inside the guard layer (not on the runner)."""
    req_ids = list(getattr(input_batch, "req_ids", None) or [])
    sampled, num_sampled = get_postprocess_sampled(runner)
    # AsyncOutput.sampled_token_ids is padded until get_output() trims; defer
    # after-sample for AsyncModelRunnerOutput (W2-3 / D-11).
    return SamplePhaseResult(
        scheduler_output=getattr(runner, _SCHEDULER_OUTPUT_ATTR, None),
        input_batch=input_batch,
        model_runner_output=output,
        sampler_output=SimpleNamespace(sampled_token_ids=sampled),
        valid_sampled_token_ids=getattr(output, "sampled_token_ids", None),
        req_ids_output_copy=req_ids,
        finished_req_ids=finished_req_ids,
        num_sampled=num_sampled,
    )


def runtime_guard_sample_tokens(sample_tokens_fn):
    """Guard orchestration for v2 ``sample_tokens`` — pure observability.

    The decorated method keeps its original functional body (PCP swap, spec-PP
    draft broadcast). This wrapper adds ``run_sample_phase`` around it, reading
    the ``postprocess_sampled`` stash and the pre-pop ``execute_model_state`` peek.

    Fully off (default-off: no hot-reload / detectors / dump) returns the
    bare ``sample_tokens`` body — no stash wrap, SamplePhaseResult, or eow.
    """

    @functools.wraps(sample_tokens_fn)
    def wrapper(self, grammar_output):
        guard = getattr(self, "runtime_guard", None)
        if guard is None:
            # UT shells / unbound runners: keep the bare sample path.
            return sample_tokens_fn(self, grammar_output)
        if guard.is_fully_off():
            return sample_tokens_fn(self, grammar_output)
        note_postprocess_sampled(self, None, None)  # clear prior-step stash
        # Peek finished_req_ids before parent pops execute_model_state (original
        # mark_finished interface). Do **not** freeze peeked local PCP batch for
        # detection — resolve the post-restore sampling batch instead.
        peeked_batch, finished_req_ids = _peek_sample_pre_state(self)

        def sample_fn() -> SamplePhaseResult:
            logits_ctx = (
                wrap_compute_logits_for_pre_sample(self, peeked_batch) if need_pre_sample_hook(guard) else nullcontext()
            )
            with logits_ctx, wrap_postprocess_sampled(self):
                output = sample_tokens_fn(self, grammar_output)
            # With no execute state the parent returns before PCP restores a
            # batch. Its manager can still hold the previous wave's requests.
            sampling_batch = _resolve_sampling_input_batch(self, peeked_batch) if peeked_batch is not None else None
            # None → empty req_ids in SamplePhaseResult (no wrong local ids).
            return _build_sample_phase_result(self, output, sampling_batch, finished_req_ids)

        speculative_config = getattr(self, "speculative_config", None)
        result = guard.run_sample_phase(
            sample_fn=sample_fn,
            speculative_config=speculative_config,
            use_async=bool(getattr(self, "use_async_scheduling", False)),
            accepted_token_nums_fn=(
                (lambda _result: get_postprocess_sampled(self)[1]) if speculative_config is not None else None
            ),
        )
        output = result.model_runner_output
        if guard.needs_sample_phase_hooks():
            output = maybe_wrap_v2_async_output(output, self)
            # Non-AsyncOutput path: feed this step's rare batch immediately.
            # Async path attaches the batch onto AscendAsyncOutput instead.
            take = getattr(guard, "take_step_rare_batch", None)
            feed = getattr(guard, "feed_rare_logprobs", None)
            if callable(take) and callable(feed) and not isinstance(output, AscendAsyncOutput):
                batch = take()
                if batch is not None:
                    feed(output, batch=batch)
        return output

    return wrapper


# ---- runner bind / sample hooks ----

# Written from ModelRunner.postprocess_sampled; read only by sample-phase hooks.
_POSTPROCESS_SAMPLED_ATTR = "_obs_postprocess_sampled_tokens"
_POSTPROCESS_NUM_ATTR = "_obs_postprocess_num_sampled"


def note_postprocess_sampled(runner: Any, sampled_tokens: Any, num_sampled: Any) -> None:
    """Stash spec-sample stats for the current sample phase (clears with None)."""
    setattr(runner, _POSTPROCESS_SAMPLED_ATTR, sampled_tokens)
    setattr(runner, _POSTPROCESS_NUM_ATTR, num_sampled)


def get_postprocess_sampled(runner: Any) -> tuple[Any, Any]:
    """Return ``(sampled_tokens, num_sampled)`` stashed by :func:`note_postprocess_sampled`."""
    return (
        getattr(runner, _POSTPROCESS_SAMPLED_ATTR, None),
        getattr(runner, _POSTPROCESS_NUM_ATTR, None),
    )


# Stashed pre-sample logits for Guard-side rare_chars (top1, chosen) collect.
# Detection-only: never attached to the OpenAI / SamplingParams.logprobs path.
_PRE_SAMPLE_LOGITS_ATTR = "_rg_pre_sample_logits"


def stash_pre_sample_logits(runner: Any, logits: Any) -> None:
    """Snapshot this step's logits for ``rare_chars`` (cleared after use).

    Clone tensors so a later in-place grammar bitmask cannot zero out the
    (top1, chosen) signal before collect runs.
    """
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().clone()
    setattr(runner, _PRE_SAMPLE_LOGITS_ATTR, logits)


def take_pre_sample_logits(runner: Any) -> Any:
    """Pop stashed pre-sample logits (or ``None``)."""
    logits = getattr(runner, _PRE_SAMPLE_LOGITS_ATTR, None)
    if hasattr(runner, _PRE_SAMPLE_LOGITS_ATTR):
        try:
            delattr(runner, _PRE_SAMPLE_LOGITS_ATTR)
        except Exception:
            setattr(runner, _PRE_SAMPLE_LOGITS_ATTR, None)
    return logits


def _rare_chars_active(guard: Any) -> bool:
    """Config enable and not latched off after warmup/native failure."""
    detectors = getattr(guard, "detectors", None)
    if detectors is not None and hasattr(detectors, "rare_chars_enabled"):
        return bool(detectors.rare_chars_enabled())
    cfg = getattr(guard, "runtime_config", None)
    if cfg is None:
        return False
    return bool(cfg.detector_get("rare_chars", "enabled", False))


def need_pre_sample_hook(guard: Any) -> bool:
    """True when wrapping ``compute_logits`` is useful (detector on + gate open)."""
    cfg = guard.runtime_config
    need_logits = bool(cfg.detector_get("logits_finite", "enabled", False)) or _rare_chars_active(guard)
    if not need_logits:
        return False
    return bool(guard.action_executor.is_action_leader())


def check_before_sample_from_batch(
    guard: Any,
    logits: Any,
    input_batch: Any,
) -> None:
    """Pack batch fields and call :meth:`RuntimeGuardProcessor.check_before_sample`.

    Also stashes logits for ``rare_chars`` so Guard-side (top1, chosen) logprobs
    can be computed after sample without ``SamplingParams.logprobs``.
    """
    cfg = guard.runtime_config
    if _rare_chars_active(guard):
        stash_pre_sample_logits(guard.runner, logits)
    logits_indices = getattr(input_batch, "logits_indices", None)
    if logits_indices is None:
        logits_indices = getattr(guard.runner, "logits_indices", None)
    # logits_finite path is a no-op when that detector is off.
    if bool(cfg.detector_get("logits_finite", "enabled", False)):
        guard.check_before_sample(
            logits=logits,
            logits_indices=logits_indices,
            input_batch=input_batch,
        )


def _restore_bound_override(obj: Any, name: str, orig: Any, *, had_instance_attr: bool) -> None:
    """Undo a temporary instance override installed by a wrap contextmanager."""
    if had_instance_attr:
        setattr(obj, name, orig)
    elif name in getattr(obj, "__dict__", {}):
        delattr(obj, name)


def _safe_check_after_sample(runner: Any, output: Any) -> None:
    """Run after-sample detect; never raise into the async copy / output path."""
    try:
        runner.runtime_guard.check_after_sample(
            sampled_token_ids=output.sampled_token_ids,
            req_ids=output.req_ids,
        )
    except Exception:
        logger.exception("[runtime_guard soft-fail] async check_after_sample raised")


def _trim_vocab_logits(runner: Any, logits: Any) -> Any:
    """Match ``GPUModelRunner.sample`` truncating all-to-all width to ``vocab_size``."""
    if not isinstance(logits, torch.Tensor):
        return logits
    vocab = getattr(runner, "vocab_size", None)
    if vocab is None or logits.size(-1) <= int(vocab):
        return logits
    return logits[:, : int(vocab)]


@contextmanager
def wrap_compute_logits_for_pre_sample(runner: Any, peeked_batch: Any) -> Iterator[None]:
    """Run ``check_before_sample`` once on full pre-grammar logits.

    Covers both sample paths:
    - Normal: wrap ``model.compute_logits`` (parent has no mid-hook before grammar).
    - Batch-sharded: patch ``all_to_all_vocab_shards`` (or legacy
      ``all_to_all_logits``) in ``GPUModelRunner.sample``'s globals so we see
      request-mapped full-vocab logits (wrapping ``compute_logits_local`` alone
      would stash a vocab shard).

    Fires once per context (v2 may call ``compute_logits`` twice per step).
    Restored in ``finally``.

    ``peeked_batch`` is the pre-pop batch (may be PCP-local). At fire time —
    after ``restore_for_sampling`` on last-PP — resolve the sampling batch so
    row→req attribution matches logits. If resolve returns ``None`` (PCP
    without a global view), skip the detector rather than bind wrong local ids.
    """
    model = runner.model
    # Prefer deleting the instance override so the class method is restored.
    had_instance_attr = "compute_logits" in getattr(model, "__dict__", {})
    orig = model.compute_logits
    guard = runner.runtime_guard
    fired = False

    # Patch the name ``GPUModelRunner.sample`` closes over (import-bound global).
    # Pinned vLLM uses ``all_to_all_vocab_shards``; older trees used ``all_to_all_logits``.
    sample_globals = getattr(GPUModelRunner.sample, "__globals__", None)
    all_to_all_names = ("all_to_all_vocab_shards", "all_to_all_logits")
    patch_targets: list[tuple[str, Any]] = []
    if isinstance(sample_globals, dict):
        for name in all_to_all_names:
            if name in sample_globals and callable(sample_globals[name]):
                patch_targets.append((name, sample_globals[name]))

    def _fire(logits: Any) -> None:
        nonlocal fired
        if fired:
            return
        batch = _resolve_sampling_input_batch(runner, peeked_batch)
        if batch is None:
            # Leave fired unset so a later compute_logits / all_to_all in this
            # context can retry after restore_for_sampling has stashed the batch.
            return
        fired = True
        check_before_sample_from_batch(guard, _trim_vocab_logits(runner, logits), batch)

    def wrapped(hidden_states, *args, **kwargs):
        logits = orig(hidden_states, *args, **kwargs)
        _fire(logits)
        return logits

    def _make_wrapped_all_to_all(orig_fn: Any):
        def wrapped_all_to_all(*args: Any, **kwargs: Any):
            logits = orig_fn(*args, **kwargs)
            _fire(logits)
            return logits

        return wrapped_all_to_all

    model.compute_logits = wrapped
    for name, orig_fn in patch_targets:
        sample_globals[name] = _make_wrapped_all_to_all(orig_fn)
    try:
        yield
    finally:
        for name, orig_fn in patch_targets:
            sample_globals[name] = orig_fn
        _restore_bound_override(model, "compute_logits", orig, had_instance_attr=had_instance_attr)


@contextmanager
def wrap_postprocess_sampled(runner: Any) -> Iterator[None]:
    """Stash spec-sample stats from parent ``postprocess_sampled`` (v2).

    ``sampled_tokens`` / ``num_sampled`` are local intermediates of the
    parent ``sample_tokens`` chain, unreachable from the decorator. Wrap the
    bound method for the duration of the sample phase so the runner body
    keeps zero guard footprint (worker pattern). Restored in ``finally``.
    """
    orig = runner.postprocess_sampled
    # Prefer deleting the instance override so the class method is restored.
    had_instance_attr = "postprocess_sampled" in getattr(runner, "__dict__", {})

    def wrapped(*args: Any, **kwargs: Any):
        # Positional: (idx_mapping, sampled_tokens, num_sampled, ...)
        sampled = args[1] if len(args) > 1 else kwargs.get("sampled_tokens")
        num = args[2] if len(args) > 2 else kwargs.get("num_sampled")
        note_postprocess_sampled(runner, sampled, num)
        return orig(*args, **kwargs)

    runner.postprocess_sampled = wrapped
    try:
        yield
    finally:
        _restore_bound_override(runner, "postprocess_sampled", orig, had_instance_attr=had_instance_attr)


def is_async_output_rank() -> bool:
    """True on the TP rank that materializes async model-runner output (TP0)."""
    try:
        return get_tp_group().rank_in_group == 0
    except Exception:
        return True


def maybe_wrap_v2_async_output(output: Any, runner: Any) -> Any:
    """Wrap v2 ``AsyncOutput`` so ``check_after_sample`` runs after D2H trim.

    Non-output ranks keep the bare ``AsyncOutput`` (unique_reply_rank already
    forwards only TP0 into ``get_output``).

    Attaches this step's rare_chars :class:`RareLogprobBatch` onto the wrapper
    so async scheduling cannot overwrite a single runner-level slot before
    ``get_output``.
    """
    if not isinstance(output, AsyncOutput):
        return output
    if not is_async_output_rank():
        return output
    rare_batch = None
    guard = getattr(runner, "runtime_guard", None)
    take = getattr(guard, "take_step_rare_batch", None) if guard is not None else None
    if callable(take):
        rare_batch = take()
    return AscendAsyncOutput(output, runner, rare_batch=rare_batch)


class AscendAsyncOutput(AsyncModelRunnerOutput):
    """v2 async output: run ``check_after_sample`` after inner ``AsyncOutput`` D2H.

    Must be the only after-sample IO append for v2: ``AsyncOutput.sampled_token_ids``
    is padded until ``get_output`` trims with ``num_sampled`` (W2-3 / D-11).

    ``rare_batch`` is the per-step :class:`RareLogprobBatch` for rare_chars;
    owned by this output object so overlapping async steps cannot cross-feed.
    """

    def __init__(self, inner: AsyncOutput, runner: Any, *, rare_batch: Any = None):
        self._inner = inner
        self._runner = runner
        self._rare_batch = rare_batch

    def get_output(self) -> ModelRunnerOutput:
        output = self._inner.get_output()
        guard = getattr(self._runner, "runtime_guard", None)
        if guard is not None:
            batch = self._rare_batch
            self._rare_batch = None
            try:
                guard.feed_rare_logprobs(output, batch=batch)
            except Exception:
                logger.exception("[runtime_guard soft-fail] async feed_rare_logprobs raised")
        _safe_check_after_sample(self._runner, output)
        return output

    # Both supported versions require get_kv_connector_output on async outputs.
    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._inner.get_kv_connector_output()
