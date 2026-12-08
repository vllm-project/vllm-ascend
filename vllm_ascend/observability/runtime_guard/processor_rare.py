#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""rare_chars collect / feed mixin for RuntimeGuardProcessor."""

from __future__ import annotations

import contextlib
import threading
from typing import Any

from vllm.distributed.parallel_state import get_pp_group

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

logger = init_logger_ascend(__name__)


class _RareFeedEntry:
    """One buffered wave of collected (top1, chosen) pairs (P11)."""

    __slots__ = (
        "batch",
        "req_ids",
        "n_req",
        "sampled",
        "pinned_ids",
        "slots_per_req",
        "cu_num_logits",
    )

    def __init__(self, *, batch, req_ids, n_req, sampled, pinned_ids, slots_per_req, cu_num_logits):
        self.batch = batch
        self.req_ids = req_ids
        self.n_req = n_req
        self.sampled = sampled
        self.pinned_ids = pinned_ids
        self.slots_per_req = slots_per_req
        self.cu_num_logits = cu_num_logits


class _RareFeedBuffer:
    """Host-side coalescing state (lock + buffered waves + their req ids)."""

    __slots__ = ("lock", "entries", "req_ids")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: list[_RareFeedEntry] = []
        self.req_ids: set[str] = set()


# object.__new__ test harnesses skip RuntimeGuardProcessor.__init__; the
# buffer is created lazily so both real and bare instances share one code
# path.
_RARE_FEED_BUF_INIT_LOCK = threading.Lock()


# ---- Review Major 7: pooled pinned host staging for the D2H --------------
#
# A pinned allocation (cudaHostAlloc / aclrtMallocHost family) is an OS-level
# page-lock operation — tens of µs to ms — and page-locked pages cannot be
# moved, so size churn on a long-running server fragments host memory. The
# pool hands out exact-shape views of power-of-two bucketed base buffers
# (LIFO reuse) bounded by a total-bytes cap; over-cap acquires and hosts
# where pinning raises fall back to one-shot allocation, so correctness never
# depends on the pool. Reuse is safe by construction: _copy_rare_batch_to_host
# synchronizes the copy event before the values are read, and buffers are
# only given back after the owning feed job has consumed them synchronously
# (the native feed copies what it needs during the call).
_RARE_PIN_POOL_MAX_BYTES = 64 << 20
_RARE_PIN_POOL_MIN_BUCKET = 8
_RARE_PIN_POOL_INIT_LOCK = threading.Lock()


def _rare_bucket(rows: int) -> int:
    b = _RARE_PIN_POOL_MIN_BUCKET
    while b < rows:
        b <<= 1
    return b


class _RarePinnedPool:
    """Pinned-host buffer pool keyed by (bucket rows, cols, dtype).

    ``cols=0`` marks a 1-D buffer. ``take`` returns an exact-shape view;
    ``give`` returns the underlying base to the free list. Bases checked out
    are exclusive (popped from the free list), and views are registered so
    ``give`` can recover the base. Counters ``reused`` / ``allocated`` /
    ``bytes_live`` observe the pool for tests and logs.
    """

    def __init__(self, max_bytes: int = _RARE_PIN_POOL_MAX_BYTES) -> None:
        self._lock = threading.Lock()
        self._free: dict[tuple, list] = {}
        self._out: dict[int, Any] = {}
        self._live = 0
        self.max_bytes = int(max_bytes)
        self.reused = 0
        self.allocated = 0

    @property
    def bytes_live(self) -> int:
        with self._lock:
            return int(self._live)

    def _alloc(self, bucket: int, cols: int, dtype) -> Any | None:
        import torch

        nbytes = bucket * max(1, cols) * torch.empty((), dtype=dtype).element_size()
        if self._live + nbytes > self.max_bytes:
            return None  # over cap: caller falls back to one-shot
        try:
            shape = (bucket,) if cols <= 0 else (bucket, cols)
            base = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except Exception:
            # Hosts without a usable pinning path (e.g. CPU-only UT hosts with
            # unregistered accelerator hooks): one-shot unpinned staging.
            return None
        with self._lock:
            self._live += nbytes
            self.allocated += 1
        return base

    def take(self, rows: int, cols: int, dtype) -> Any:
        """An exact-shape (rows, cols[cols=0 → 1-D]) staging tensor view."""
        import torch

        rows = int(rows)
        bucket = _rare_bucket(rows)
        key = (bucket, int(cols), dtype)
        base = None
        with self._lock:
            free = self._free.get(key)
            if free:
                base = free.pop()
                self.reused += 1
        if base is None:
            base = self._alloc(bucket, int(cols), dtype)
        if base is None:
            shape = (rows,) if cols <= 0 else (rows, int(cols))
            return torch.empty(shape, dtype=dtype, device="cpu")
        view = base[:rows]
        with self._lock:
            self._out[id(view)] = base
        return view

    def give(self, view: Any) -> None:
        """Return a ``take``-issued view's base to the free list."""
        if view is None:
            return
        with self._lock:
            base = self._out.pop(id(view), None)
        if base is None:
            return  # one-shot fallback buffer: let refcount free it
        bucket = _rare_bucket(int(view.shape[0]))
        key = (bucket, int(view.shape[1]) if view.dim() == 2 else 0, view.dtype)
        with self._lock:
            self._free.setdefault(key, []).append(base)


class RuntimeGuardRareMixin:
    """Guard-side rare_chars stash → Triton collect → async D2H feed."""

    def warmup_detectors(self) -> None:
        """Build detector artifacts that must exist before the first real step.

        Called from ModelRunner warmup / post-``load_model``. Currently builds
        the rare_chars per-tokenizer table when that detector is enabled.
        """
        try:
            tok = self._get_detector_tokenizer()
        except Exception:
            tok = None
        try:
            self.detectors.warmup_rare_chars(tok)
        except Exception:
            logger.exception("[runtime_guard] rare_chars warmup failed")

    def _finish_rare_chars_on_reap(self, reapable: list[str]) -> None:
        """Look-ahead flush for finished reqs whose rare feed pins have drained."""
        if not self.detectors.rare_chars_enabled():
            return
        store = RequestGuardStore.get()
        finishable, incomplete = store.partition_rare_finish_reapable(reapable)
        if incomplete:
            logger.warning(
                "[runtime_guard: rare_chars] skip finish after force-clear (incomplete feed) req_ids=%s",
                incomplete,
            )
        if finishable:
            for alert in self.detectors.finish_rare_chars(finishable):
                self._handle_alert(alert, detector=self.detectors.get(alert.incident_type))

    def check_rare_chars_from_stash(
        self,
        *,
        sampled_token_ids: Any,
        num_sampled: Any = None,
    ) -> None:
        """After-sample rare_chars collect from stashed pre-sample logits."""
        from vllm_ascend.observability.runtime_guard.hooks_rare import take_pre_sample_logits

        if not self.detectors.rare_chars_enabled():
            take_pre_sample_logits(self.runner)
            return

        logits = take_pre_sample_logits(self.runner)
        if logits is None:
            return
        self._schedule_rare_collect(logits, sampled_token_ids, num_sampled=num_sampled)

    @staticmethod
    def _mask_chunked_prefill_tokens(sampled_token_ids: Any, num_sampled: Any) -> Any:
        """Force ``-1`` on rows with ``num_sampled==0`` (chunked-prefill phantoms)."""
        import torch

        if num_sampled is None or not isinstance(sampled_token_ids, torch.Tensor):
            return sampled_token_ids
        if isinstance(num_sampled, torch.Tensor):
            ns = num_sampled.detach().reshape(-1)
        else:
            try:
                ns = torch.as_tensor(num_sampled, device=sampled_token_ids.device).reshape(-1)
            except Exception:
                return sampled_token_ids
        if ns.numel() != sampled_token_ids.shape[0]:
            # G2: a shape mismatch used to pass rows through unmasked, letting
            # phantom rows (num_sampled views / layout switches) feed detector
            # state with prefill logits. Fail closed: mask all rows this step.
            logger.warning_once(
                "[runtime_guard: rare_chars] num_sampled rows (%d) != sampled rows (%d); "
                "masking all rows this step (fail-closed)",
                ns.numel(),
                sampled_token_ids.shape[0],
            )
            return torch.full_like(sampled_token_ids, -1)
        dead = ns <= 0
        # P3c: torch.where keeps the mask fully on device. The old
        # ``dead.any().item()`` early-check synchronized the sample path once
        # per step just to skip a clone; where() always allocates but never
        # syncs, which is the better trade on the hot path.
        if sampled_token_ids.dim() == 2:
            where_mask = dead.unsqueeze(-1).expand_as(sampled_token_ids)
        else:
            where_mask = dead
        return torch.where(where_mask, torch.full_like(sampled_token_ids, -1), sampled_token_ids)

    def _note_rare_stream_gap(self, req_ids: list[str] | None = None) -> None:
        """Reset rare_chars UTF-8 decoder state after a skipped feed step."""
        detector = self.detectors.get("rare_chars")
        note = getattr(detector, "note_stream_gap", None) if detector is not None else None
        if not callable(note):
            return
        ids = req_ids
        if not ids:
            batch = getattr(self, "_last_input_batch", None)
            ids = list(getattr(batch, "req_ids", None) or []) if batch is not None else []
        if ids:
            note(ids)

    def _schedule_rare_collect(
        self,
        logits: Any,
        sampled_token_ids: Any,
        *,
        num_sampled: Any = None,
    ) -> None:
        """Launch (top1, sampled) on main; D2H+feed deferred to RareLogprobFeedQueue."""
        from vllm_ascend.observability.runtime_guard.hooks import is_async_output_rank

        if not is_async_output_rank():
            return
        try:
            if not get_pp_group().is_last_rank:
                return
        except Exception:
            pass
        import torch

        from vllm_ascend.observability.runtime_guard.detector.rare.narrow_collect import (
            compute_top1_and_chosen_logprobs,
        )
        from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
            align_sampled_token_ids_to_logits,
        )

        if not isinstance(logits, torch.Tensor) or not isinstance(sampled_token_ids, torch.Tensor):
            return
        if logits.numel() == 0 or logits.dim() != 2:
            return
        try:
            sampled_token_ids = self._mask_chunked_prefill_tokens(sampled_token_ids, num_sampled)
            cu_num_logits = self._rare_cu_num_logits(num_logit_rows=int(logits.shape[0]))
            num_logit_rows = int(logits.shape[0])
            aligned = align_sampled_token_ids_to_logits(
                sampled_token_ids,
                num_logit_rows,
                cu_num_logits=cu_num_logits,
            )
            if aligned is None:
                # Layout miss: skip this step's collect (fail closed). Rate-limited
                # so MTP/adaptive shape bugs are visible without per-step spam.
                samp_shape = tuple(sampled_token_ids.shape)
                cu_tail = None
                if cu_num_logits is not None:
                    try:
                        cu_list = list(cu_num_logits)
                        cu_tail = (len(cu_list), cu_list[-1] if cu_list else None)
                    except TypeError:
                        cu_tail = type(cu_num_logits).__name__
                logger.warning_once(
                    "[runtime_guard: rare_chars] align miss; skip collect this step "
                    "(enabled but no detection for mismatched layouts). "
                    "logit_rows=%s sampled_shape=%s cu_num_logits=%s",
                    num_logit_rows,
                    samp_shape,
                    cu_tail,
                )
                # Skipped feed creates a UTF-8 stream hole; reset decoder state.
                self._note_rare_stream_gap()
                return
            token_ids, slots_per_req, cu_aligned = aligned
            packed = compute_top1_and_chosen_logprobs(logits, token_ids, packed=True)
            if slots_per_req > 1:
                logger.info_once("[runtime_guard: rare_chars] MTP-aligned collect enabled (slots_per_req>1)")
            elif cu_aligned is not None:
                logger.info_once("[runtime_guard: rare_chars] adaptive/cu_num_logits collect enabled")
            self._stash_rare_batch(
                packed,
                token_ids=token_ids,
                slots_per_req=slots_per_req,
                cu_num_logits=cu_aligned,
            )
        except Exception:
            logger.exception("[runtime_guard: rare_chars] collect failed")
            # A collect failure after a successful align also skips this step's
            # feed: reset decoder state for the same stream-hole reason.
            self._note_rare_stream_gap()

    def submit_rare_feed_sync(self, result: Any) -> None:
        """G8: sync (non-AsyncOutput) paths submit the rare feed immediately.

        Runs as hook 2c inside ``run_sample_phase`` — after the collect stash
        (hook 2b) and BEFORE ``mark_finished`` (hook 3) — so a request that
        finishes this step already carries its rare pin when the inline
        hook-6 reap decides. Async paths keep ``AscendAsyncOutput.get_output``
        as the submit point; ``maybe_feed_rare_sync_output`` stays idempotent
        (a second take returns None and no-ops).
        """
        from vllm_ascend.observability.runtime_guard.hooks_rare import (
            take_rare_batch_for_async,
        )

        batch = take_rare_batch_for_async(self.runner)
        if batch is None:
            return
        output = getattr(result, "model_runner_output", None)
        if output is None:
            if batch.ready_event is not None:
                batch.ready_event.synchronize()
            self._note_rare_stream_gap()
            return
        self.feed_rare_logprobs(output, batch=batch)

    def _rare_cu_num_logits(self, *, num_logit_rows: int | None = None) -> Any | None:
        """Best-effort ``cu_num_logits`` from the current sample-phase batch.

        Prefer the device tensor when the host ``cu_num_logits_np`` is stale
        (adaptive verification keeps true boundaries on device only).
        """
        batch = getattr(self, "_last_input_batch", None)
        if batch is None:
            batch = getattr(self.runner, "input_batch", None)
        if batch is None:
            return None
        cu_np = getattr(batch, "cu_num_logits_np", None)
        cu_dev = getattr(batch, "cu_num_logits", None)
        if cu_np is not None and num_logit_rows is not None:
            try:
                tail = int(cu_np[-1]) if len(cu_np) else -1
            except Exception:
                tail = -1
            if tail != int(num_logit_rows):
                # Stale host mirror under adaptive verification — use device.
                if cu_dev is not None:
                    return cu_dev
                return None
            return cu_np
        if cu_np is not None:
            return cu_np
        return cu_dev

    def _stash_rare_batch(
        self,
        packed: Any,
        *,
        token_ids: Any | None = None,
        slots_per_req: int = 1,
        cu_num_logits: list[int] | None = None,
    ) -> None:
        """Stash this step's :class:`RareLogprobBatch` for AsyncOutput."""
        import torch

        from vllm_ascend.observability.runtime_guard.rare_logprob_feed import RareLogprobBatch

        leaked = getattr(self, "_step_rare_batch", None)
        if leaked is not None:
            if leaked.ready_event is not None:
                leaked.ready_event.synchronize()
            del leaked
            logger.warning("[runtime_guard: rare_chars] dropped unconsumed step rare batch")
            # The dropped step leaves a UTF-8 stream hole: reset decoder state
            # so a pending partial sequence cannot false-alert bad_utf8 later.
            self._note_rare_stream_gap()
        main_stream = getattr(self.runner, "main_stream", None)
        ready_event = torch.cuda.Event(blocking=True)
        if main_stream is not None:
            ready_event.record(main_stream)
        else:
            ready_event.record()
        tok = None
        if isinstance(token_ids, torch.Tensor):
            tok = token_ids.detach()
        self._step_rare_batch = RareLogprobBatch(
            device_logprobs=packed,
            ready_event=ready_event,
            device_token_ids=tok,
            slots_per_req=int(slots_per_req),
            cu_num_logits=list(cu_num_logits) if cu_num_logits is not None else None,
        )

    def take_step_rare_batch(self) -> Any | None:
        """Detach this step's :class:`RareLogprobBatch` for AsyncOutput."""
        pending = getattr(self, "_step_rare_batch", None)
        self._step_rare_batch = None
        return pending

    def _copy_rare_batch_to_host(self, batch: Any) -> tuple[Any, Any] | None:
        """Wait for collect, then D2H pairs (+ optional aligned token ids).

        Review Major 7: the two pinned staging buffers come from the pool
        instead of a fresh pin per step. Review Major 5: a device-tensor
        ``cu_num_logits`` is converted to a host list HERE — after
        ``ready_event.synchronize()``, off the engine thread — rather than
        synchronizing the stream on the after-sample path.
        """
        import torch
        from vllm.v1.worker.gpu.async_utils import stream as copy_stream_ctx

        packed = batch.device_logprobs
        token_ids = getattr(batch, "device_token_ids", None)
        ready_event = batch.ready_event
        if ready_event is not None:
            ready_event.synchronize()
        # Major 5: worker-side cu conversion (the engine stashed the device
        # tensor; the producing kernels are complete once the event is set).
        cu = getattr(batch, "cu_num_logits", None)
        if isinstance(cu, torch.Tensor):
            try:
                cu_h = cu.detach()
                if cu_h.device.type != "cpu":
                    cu_h = cu_h.cpu()
                batch.cu_num_logits = [int(x) for x in cu_h.reshape(-1).tolist()]
            except Exception:
                logger.exception("[runtime_guard: rare_chars] cu_num_logits D2H failed")
                batch.cu_num_logits = None
        if packed is None:
            return None
        runner = self.runner
        copy_stream = getattr(runner, "output_copy_stream", None)
        main_stream = getattr(runner, "main_stream", None)
        pool = self._rare_pin_pool()
        shape = tuple(packed.shape)
        if len(shape) == 2 and int(shape[1]) > 0:
            cpu = pool.take(int(shape[0]), int(shape[1]), torch.float32)
        else:  # pragma: no cover - contract is [rows, 2]
            cpu = torch.empty(shape, dtype=torch.float32, device="cpu")
        cpu_tok = None
        if isinstance(token_ids, torch.Tensor):
            tok_shape = tuple(token_ids.shape)
            if len(tok_shape) == 1:
                cpu_tok = pool.take(int(tok_shape[0]), 0, torch.int64)
            else:  # pragma: no cover - stash keeps the aligned 1-D ids
                cpu_tok = torch.empty(tok_shape, dtype=torch.int64, device="cpu")
        if copy_stream is None or main_stream is None:
            cpu.copy_(packed)
            if cpu_tok is not None:
                cpu_tok.copy_(token_ids)
            return cpu, cpu_tok
        copy_ev = torch.cuda.Event(blocking=True)
        with copy_stream_ctx(copy_stream, main_stream):
            cpu.copy_(packed, non_blocking=True)
            if cpu_tok is not None:
                cpu_tok.copy_(token_ids, non_blocking=True)
            copy_ev.record(copy_stream)
        copy_ev.synchronize()
        return cpu, cpu_tok

    def feed_rare_logprobs(self, output: Any, *, batch: Any | None = None) -> None:
        """Submit rare logprob D2H + detector feed onto RareLogprobFeedQueue.

        P11: ``detector.rare_chars.feed_interval = N`` (default 1) buffers N
        waves of collected (top1, chosen) pairs and hands them to the feed
        queue as ONE job — one worker wakeup, one detector-lock acquisition,
        and one GIL-releasing native call for all N waves' tokens. The
        detector's row map already accepts repeated req_ids (MTP layout), so
        concatenated wave-order tokens are exact. Feed pins are taken at
        buffer time and released by the flush job; request finishes are
        bounded by the reap-triggered early flush (``_reap_finished_requests``).
        ``feed_interval == 1`` keeps the original per-wave path verbatim.
        """
        if batch is None:
            return
        req_ids = [str(rid) for rid in (getattr(output, "req_ids", None) or []) if rid]
        n_req = len(req_ids)
        sampled = getattr(output, "sampled_token_ids", None)
        slots_per_req = int(getattr(batch, "slots_per_req", 1) or 0)
        cu_num_logits = getattr(batch, "cu_num_logits", None)

        if n_req <= 0:
            if batch.ready_event is not None:
                batch.ready_event.synchronize()
            del batch
            return

        if self._rare_feed_interval() > 1:
            self._rare_feed_buffer_wave(
                batch=batch,
                req_ids=req_ids,
                n_req=n_req,
                sampled=sampled,
                slots_per_req=slots_per_req,
                cu_num_logits=cu_num_logits,
            )
            return

        pinned = tuple(rid for rid in req_ids[:n_req] if rid)
        store = RequestGuardStore.get()
        pinned_live = False
        try:
            if pinned:
                store.add_rare_feed_jobs(pinned)
                pinned_live = True

            def _finish_feed(
                rare_batch=batch,
                req_ids=req_ids,
                n_req=n_req,
                sampled=sampled,
                pinned_ids=pinned,
                slots_per_req=slots_per_req,
                cu_num_logits=cu_num_logits,
            ) -> None:
                # Major 7: pooled staging views to give back in the finally.
                host_bufs: list = []
                try:
                    copied = self._copy_rare_batch_to_host(rare_batch)
                    # Major 5: a device-tensor cu was converted in place on
                    # the batch (worker side); prefer the converted value.
                    cu_num_logits = getattr(rare_batch, "cu_num_logits", cu_num_logits)
                    del rare_batch
                    if copied is not None and n_req > 0:
                        cpu, cpu_tok = copied
                        if cpu is not None:
                            host_bufs.append(cpu)
                        if cpu_tok is not None:
                            host_bufs.append(cpu_tok)
                        self._pack_and_feed_rare(
                            cpu,
                            sampled,
                            req_ids,
                            n_req,
                            host_token_ids=cpu_tok,
                            slots_per_req=slots_per_req,
                            cu_num_logits=cu_num_logits,
                        )
                except Exception:
                    logger.exception("[runtime_guard: rare_chars] async feed finish failed")
                finally:
                    self._rare_release_host_bufs(host_bufs)
                    if pinned_ids:
                        RequestGuardStore.get().finish_rare_feed_jobs(pinned_ids)
                    # Idle servers: last pin drop must still flush finish/look-ahead.
                    with contextlib.suppress(Exception):
                        self._reap_finished_requests()

            # Review Major 8: if stop() drains this job before the worker runs
            # it, its finally never executes — the pins would sit until the
            # max_deferred_waves force-clear backstop. The drop callback
            # finishes the pins and notes the stream gap instead.
            def _drop_late_feed(pinned_ids=pinned, req_ids=req_ids) -> None:
                if pinned_ids:
                    with contextlib.suppress(Exception):
                        RequestGuardStore.get().finish_rare_feed_jobs(pinned_ids)
                with contextlib.suppress(Exception):
                    self._note_rare_stream_gap(req_ids)

            _finish_feed.rare_drop = _drop_late_feed  # type: ignore[attr-defined]

            from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
                get_rare_logprob_feed_queue,
            )

            ok = bool(get_rare_logprob_feed_queue().submit(_finish_feed))
            if not ok:
                if pinned_live:
                    store.finish_rare_feed_jobs(pinned)
                    pinned_live = False
                if batch.ready_event is not None:
                    batch.ready_event.synchronize()
                del batch
                self._note_rare_stream_gap(req_ids)
                logger.warning(
                    "[runtime_guard: rare_chars] feed queue full; dropped sync+feed req_ids=%s",
                    req_ids,
                )
                return
            pinned_live = False  # ownership transferred to the feed job
        except Exception:
            if pinned_live:
                with contextlib.suppress(Exception):
                    store.finish_rare_feed_jobs(pinned)
            if batch.ready_event is not None:
                with contextlib.suppress(Exception):
                    batch.ready_event.synchronize()
            del batch
            self._note_rare_stream_gap(req_ids)
            logger.exception("[runtime_guard: rare_chars] feed submit failed")

    # ---- P11: feed coalescing (rare.json feed_interval via the detector) --

    def _rare_feed_interval(self) -> int:
        """Packaged rare.json ``feed_interval`` via the detector, clamped >= 1.

        Review Major 3 (option B): the knob moved out of runtime_config —
        read it from the detector's engine-bind snapshot instead. Absent,
        unparseable, or detector-less states all fall back to 1 (per-step
        feed), the previous default.
        """
        try:
            detector = (self.detectors or {}).get("rare_chars")
            if detector is None:
                return 1
            return max(1, int(getattr(detector, "feed_interval", 1)))
        except Exception:
            return 1

    def _rare_feed_buf(self) -> _RareFeedBuffer:
        """Per-instance buffer, created lazily (bare ``__new__`` harnesses)."""
        state = getattr(self, "_rare_feed_buffer", None)
        if state is None:
            with _RARE_FEED_BUF_INIT_LOCK:
                state = getattr(self, "_rare_feed_buffer", None)
                if state is None:
                    state = _RareFeedBuffer()
                    self._rare_feed_buffer = state
        return state

    def _rare_feed_buf_take(self) -> list[_RareFeedEntry]:
        """Atomically detach the buffered waves for a flush/drop."""
        state = self._rare_feed_buf()
        with state.lock:
            entries = state.entries
            state.entries = []
            state.req_ids = set()
            return entries

    def _rare_pin_pool(self) -> _RarePinnedPool:
        """Per-instance pinned staging pool, created lazily (bare harnesses)."""
        pool = getattr(self, "_rare_pinned_pool", None)
        if pool is None:
            with _RARE_PIN_POOL_INIT_LOCK:
                pool = getattr(self, "_rare_pinned_pool", None)
                if pool is None:
                    pool = _RarePinnedPool()
                    self._rare_pinned_pool = pool  # type: ignore[attr-defined]
        return pool

    def _rare_release_host_bufs(self, bufs: list) -> None:
        """Return pooled staging views; never raises into a job's finally."""
        pool = None
        with contextlib.suppress(Exception):
            pool = self._rare_pin_pool()
        for buf in bufs:
            if buf is not None:
                with contextlib.suppress(Exception):
                    pool.give(buf)

    def _rare_feed_buffer_wave(
        self,
        *,
        batch,
        req_ids: list[str],
        n_req: int,
        sampled,
        slots_per_req: int,
        cu_num_logits,
    ) -> None:
        """Pin this wave's reqs and buffer its batch until the next flush."""
        pinned = tuple(rid for rid in req_ids[:n_req] if rid)
        store = RequestGuardStore.get()
        if pinned:
            try:
                store.add_rare_feed_jobs(pinned)
            except Exception:
                if batch.ready_event is not None:
                    with contextlib.suppress(Exception):
                        batch.ready_event.synchronize()
                self._note_rare_stream_gap(req_ids)
                logger.warning(
                    "[runtime_guard: rare_chars] feed pin failed; dropped req_ids=%s",
                    req_ids,
                )
                return
            # Async-output tail: ``get_output`` may submit AFTER
            # ``mark_finished`` — a wave whose reqs already finished must not
            # wait for N more waves (its pins block the finish reap), so it
            # flushes immediately as a single-entry job.
            try:
                already_finished = any(store.is_request_finished(rid) for rid in pinned)
            except Exception:
                already_finished = False
        else:
            already_finished = False
        entry = _RareFeedEntry(
            batch=batch,
            req_ids=req_ids,
            n_req=n_req,
            sampled=sampled,
            pinned_ids=pinned,
            slots_per_req=slots_per_req,
            cu_num_logits=cu_num_logits,
        )
        interval = self._rare_feed_interval()
        buf = self._rare_feed_buf()
        with buf.lock:
            buf.entries.append(entry)
            buf.req_ids.update(pinned)
            flush_now = already_finished or len(buf.entries) >= interval
        if flush_now:
            self._flush_rare_feed_buf()

    def _flush_rare_feed_buf(self) -> None:
        """Submit ONE coalesced feed job for every buffered wave (P11)."""
        entries = self._rare_feed_buf_take()
        if not entries:
            return
        try:
            job = self._make_coalesced_feed_job(entries)
            from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
                get_rare_logprob_feed_queue,
            )

            ok = bool(get_rare_logprob_feed_queue().submit(job))
        except Exception:
            logger.exception("[runtime_guard: rare_chars] coalesced feed submit failed")
            ok = False
        if not ok:
            self._drop_rare_feed_entries(entries, reason="queue full")

    def _make_coalesced_feed_job(self, entries: list[_RareFeedEntry]):
        """Job body: D2H + array-build per wave, then ONE detector feed."""

        def _finish_feed_coalesced(entries=entries) -> None:
            arrays = []
            # Major 7: pooled staging views to give back in the finally.
            host_bufs: list = []
            try:
                for entry in entries:
                    try:
                        copied = self._copy_rare_batch_to_host(entry.batch)
                    except Exception:
                        logger.exception("[runtime_guard: rare_chars] coalesced D2H failed")
                        copied = None
                    # Major 5: a device-tensor cu was converted in place on
                    # the batch (worker side); refresh the entry's value.
                    entry.cu_num_logits = getattr(entry.batch, "cu_num_logits", entry.cu_num_logits)
                    entry.batch = None
                    if copied is None or entry.n_req <= 0:
                        continue
                    cpu, cpu_tok = copied
                    if cpu is not None:
                        host_bufs.append(cpu)
                    if cpu_tok is not None:
                        host_bufs.append(cpu_tok)
                    try:
                        arrays.append(
                            self._build_rare_feed_arrays(
                                cpu,
                                entry.sampled,
                                entry.req_ids,
                                entry.n_req,
                                host_token_ids=cpu_tok,
                                slots_per_req=entry.slots_per_req,
                                cu_num_logits=entry.cu_num_logits,
                            )
                        )
                    except Exception:
                        logger.exception("[runtime_guard: rare_chars] feed array materialize failed")
                self._feed_coalesced_arrays(arrays)
            except Exception:
                logger.exception("[runtime_guard: rare_chars] coalesced feed failed")
            finally:
                self._rare_release_host_bufs(host_bufs)
                store = RequestGuardStore.get()
                for entry in entries:
                    if entry.pinned_ids:
                        with contextlib.suppress(Exception):
                            store.finish_rare_feed_jobs(entry.pinned_ids)
                    entry.sampled = None
                # Idle servers: last pin drop must still flush finish/look-ahead.
                with contextlib.suppress(Exception):
                    self._reap_finished_requests()

        # Review Major 8: stop() may drain this job before the worker runs it;
        # the drop callback releases the pins and notes the stream gaps.
        def _drop_coalesced(entries=entries) -> None:
            store = RequestGuardStore.get()
            for entry in entries:
                if entry.pinned_ids:
                    with contextlib.suppress(Exception):
                        store.finish_rare_feed_jobs(entry.pinned_ids)
                with contextlib.suppress(Exception):
                    self._note_rare_stream_gap(entry.req_ids)
                entry.batch = None
                entry.sampled = None

        _finish_feed_coalesced.rare_drop = _drop_coalesced  # type: ignore[attr-defined]

        return _finish_feed_coalesced

    def _build_rare_feed_arrays(
        self,
        cpu: Any,
        sampled: Any,
        req_ids: list[str],
        n_req: int,
        *,
        host_token_ids: Any | None = None,
        slots_per_req: int = 1,
        cu_num_logits: list[int] | None = None,
    ) -> tuple[Any, Any, Any, list[str]]:
        """Materialize one wave's feed arrays with the req list resolved.

        Raises on layout failure (callers log and skip that wave). The
        returned req list is always length ``token_ids.shape[0]`` so waves
        concatenate cleanly.
        """
        from vllm_ascend.observability.runtime_guard.detector.rare_chars import build_rare_feed_arrays

        token_ids, top1, chosen, expanded_req_ids = build_rare_feed_arrays(
            cpu,
            sampled,
            n_req,
            host_token_ids=host_token_ids,
            slots_per_req=slots_per_req,
            req_ids=req_ids,
            cu_num_logits=cu_num_logits,
        )
        n = int(token_ids.shape[0])
        feed_req_ids = expanded_req_ids if expanded_req_ids is not None else req_ids[:n]
        return token_ids, top1, chosen, list(feed_req_ids)

    def _feed_coalesced_arrays(self, arrays: list[tuple[Any, Any, Any, list[str]]]) -> None:
        """Feed N waves' arrays to the detector as ONE call (wave order)."""
        if not arrays:
            return
        if len(arrays) == 1:
            token_ids, top1, chosen, feed_req_ids = arrays[0]
        else:
            import numpy as np

            token_ids = np.concatenate([a[0] for a in arrays])
            top1 = np.concatenate([a[1] for a in arrays])
            chosen = np.concatenate([a[2] for a in arrays])
            feed_req_ids = [rid for a in arrays for rid in a[3]]
        n = int(token_ids.shape[0])
        if n <= 0:
            return
        detector = self.detectors.get("rare_chars")
        if detector is None:
            return
        for alert in detector.feed_precomputed(
            req_ids=list(feed_req_ids[:n]),
            token_ids=token_ids,
            top1_logprobs=top1,
            chosen_logprobs=chosen,
        ):
            self._handle_alert(alert, detector=detector)

    def _drop_rare_feed_entries(self, entries: list[_RareFeedEntry], *, reason: str) -> None:
        """Drop buffered waves without feeding: refund pins + note stream gaps."""
        store = RequestGuardStore.get()
        for entry in entries:
            if entry.batch is not None and entry.batch.ready_event is not None:
                with contextlib.suppress(Exception):
                    entry.batch.ready_event.synchronize()
            entry.batch = None
            if entry.pinned_ids:
                with contextlib.suppress(Exception):
                    store.finish_rare_feed_jobs(entry.pinned_ids)
            self._note_rare_stream_gap(entry.req_ids)
        logger.warning(
            "[runtime_guard: rare_chars] coalesced feed dropped (%s): waves=%d reqs=%d",
            reason,
            len(entries),
            sum(entry.n_req for entry in entries),
        )

    def _pack_and_feed_rare(
        self,
        cpu: Any,
        sampled: Any,
        req_ids: list[str],
        n_req: int,
        *,
        host_token_ids: Any | None = None,
        slots_per_req: int = 1,
        cu_num_logits: list[int] | None = None,
    ) -> None:
        try:
            from vllm_ascend.observability.runtime_guard.detector.rare_chars import build_rare_feed_arrays

            token_ids, top1, chosen, expanded_req_ids = build_rare_feed_arrays(
                cpu,
                sampled,
                n_req,
                host_token_ids=host_token_ids,
                slots_per_req=slots_per_req,
                req_ids=req_ids,
                cu_num_logits=cu_num_logits,
            )
        except Exception:
            logger.exception("[runtime_guard: rare_chars] feed array materialize failed")
            return
        n = int(token_ids.shape[0])
        if n <= 0:
            return
        feed_req_ids = expanded_req_ids if expanded_req_ids is not None else req_ids[:n]
        detector = self.detectors.get("rare_chars")
        if detector is None:
            return
        try:
            for alert in detector.feed_precomputed(
                req_ids=feed_req_ids[:n],
                token_ids=token_ids,
                top1_logprobs=top1,
                chosen_logprobs=chosen,
            ):
                self._handle_alert(alert, detector=detector)
        except Exception:
            logger.exception("[runtime_guard: rare_chars] feed_precomputed failed")
