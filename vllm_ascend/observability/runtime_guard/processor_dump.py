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

"""KV dump queue / local stash / D2H orchestration mixin for RuntimeGuardProcessor."""

from __future__ import annotations

import os
import stat
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.dump import (
    REQUEST_FINISHED_AT_DUMP_KEY,
    KvCacheReader,
    group0_pages,
    parse_dump_arm_wave,
    request_manager_blocks,
    write_kv_dump_request_info,
    write_kv_dump_skipped,
)
from vllm_ascend.observability.runtime_guard.paths import (
    ensure_contained_dir,
    kv_dump_wave_parts,
    resolve_contained_path,
)
from vllm_ascend.observability.runtime_guard.rank_gate import (
    dump_rank_tag,
    runner_tp_rank,
    should_dump_kv_on_rank,
    should_run_wave_sync_on_rank,
)
from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, RequestGuardStore

logger = init_logger_ascend(__name__)

# Cross-drain memory for dump arms (bounded; eviction only loses protection
# for very old arms — refunds land in the same drain or the next one).
_SETTLED_DUMP_ARMS_MAX = 1024
# Heavy-save fallback: when the ActionQueue stays full, split a batch into
# chunks of this many shards so at most one chunk is lost, not the whole batch.
_DUMP_SAVE_CHUNK_SHARDS = 32


def _settle_dump_arm(proc: Any, arm_id: str) -> None:
    """Record that ``arm_id`` resolved in a drain (snapshots produced or refunded).

    ``_run_kv_dumps`` bookkeeping is per-call; jobs of one arm may split across
    two drains (deferred / manual paths). Without a cross-drain record the
    refund loop would refund the same consumed unit twice, or refund an arm
    whose earlier batch already produced snapshots. Best-effort for plain test
    doubles without the attributes: single-drain semantics.
    """
    settled = getattr(proc, "_settled_dump_arms", None)
    order = getattr(proc, "_settled_dump_arms_order", None)
    if settled is None or order is None:
        return
    if arm_id in settled:
        return
    while len(order) >= _SETTLED_DUMP_ARMS_MAX:
        settled.discard(order.popleft())
    settled.add(arm_id)
    order.append(arm_id)


def _dump_arm_already_settled(proc: Any, arm_id: str) -> bool:
    settled = getattr(proc, "_settled_dump_arms", None)
    return bool(settled is not None and arm_id in settled)


class RuntimeGuardDumpMixin:
    """Mixin: queue / claim / run KV dump jobs (wave-deferred D2H)."""

    # Attributes provided by RuntimeGuardProcessor (mixin composition).
    runner: Any
    runtime_config: Any
    quota: Any
    wave_tracker: Any
    action_executor: Any
    _deferred_kv_dump_jobs: list[dict[str, Any]]
    _kv_dump_jobs: list[dict[str, Any]]
    # Cross-drain dump-arm settlement (see ``_settle_dump_arm``).
    _settled_dump_arms: set[str]
    _settled_dump_arms_order: deque[str]

    # Defined on RuntimeGuardReportMixin / RuntimeGuardProcessor.
    _maybe_fire_manual_local: Any
    # Defined on RuntimeGuardBusMixin / RuntimeGuardProcessor.
    _drain_merged_bus: Any

    def queue_kv_dump(self, job: dict[str, Any]) -> bool:
        """TP0: record a dump job for last-PP all TP.

        Delivered at the *next* wave-head dump lane (detector dump is +1 wave),
        then D2H at that wave's end after prepare. Dedupes by ``(wave, req_id)``
        while still pending (same req may arm again on a later wave).
        Pins the req via ``dump_jobs`` until drain/drop.
        """
        if not job or not job.get("req_id"):
            return False
        rid = str(job["req_id"])
        wave = job.get("wave")
        pending = self._kv_dump_jobs
        for j in pending:
            if str(j.get("req_id") or "") != rid:
                continue
            if j.get("wave") == wave:
                logger.info(
                    "[runtime_guard dump_kv] skip enqueue: already pending req_id=%s wave=%s (same-wave dedupe)",
                    rid,
                    wave,
                )
                return False
        pending.append(dict(job))
        from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

        RequestGuardStore.get().add_dump_jobs([rid])
        return True

    def _refund_dropped_dump_arms(self, jobs: list[dict[str, Any]]) -> None:
        """TP0: give back one quota unit per arm dropped before a dump tree exists.

        One arm = one ``try_consume`` at ``DumpKvAction.prepare`` time (all jobs
        of an arm share ``arm_id``). Used when jobs are discarded before drain
        (hot-disable / bus failure) so no dump directory was created. Once a
        drain produces at least one KV snapshot (or a partial D2H),
        ``_run_kv_dumps`` keeps the consume; a drain that only creates the dump
        tree or a skip marker (``produced == 0``) refunds the unit. Quota lives
        on the arming rank (action leader = last-PP TP0), so other ranks must
        not refund. Also releases ``dump_jobs`` pins for dropped reqs.
        """
        from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

        if jobs:
            RequestGuardStore.get().finish_dump_jobs([str(rid) for j in jobs if (rid := j.get("req_id"))])
        if not jobs:
            return
        try:
            is_tp0 = runner_tp_rank(self.runner) == 0
        except Exception:
            is_tp0 = True
        if not is_tp0:
            return
        arms = {str(j.get("arm_id") or f"job-{id(j)}") for j in jobs if j.get("consume_quota")}
        for _arm in arms:
            self.quota.refund(consume_quota=True)
        if arms:
            logger.info(
                "[runtime_guard dump_kv] refunded %d dropped dump arm(s) (no D2H)",
                len(arms),
            )

    def _drop_pending_dump_jobs(self) -> None:
        """Drop local pending dump jobs, refunding their quota arms.

        Used when the jobs can never D2H anymore: dump hot-disabled between
        arm and the next wave-head, or a wave-head bus failure after the
        queue was handed off.
        """
        jobs = list(self._kv_dump_jobs)
        self._kv_dump_jobs.clear()
        self._refund_dropped_dump_arms(jobs)

    def end_of_wave(self, *, has_scheduled_tokens: bool = True) -> None:
        """End-of-wave: drain async merged bus (if needed), then deferred D2H.

        Async last-PP TP path: wave-head submitted the due broadcast to overlap
        forward. Sampled waves usually already drained in
        :meth:`RuntimeGuardProcessor.run_sample_phase` (before connector
        ``post_forward`` / SFA TP Gloo). This call is then a no-op for the bus
        and only runs deferred D2H + manual dump. No-sample / early-return
        waves still drain here. Non-last PP returns immediately.
        ``has_scheduled_tokens``: False on dummy / no-sample (do not burn manual_dump).
        """
        if not should_run_wave_sync_on_rank():
            return
        try:
            self._drain_merged_bus(warn_if_pending=True)
        except Exception as exc:
            # Soft-fail apply/collectives here would desync ranks on the
            # next wave's AR — re-raise after refund already done in drain.
            logger.error(
                "[runtime_guard sync] end-of-wave merged bus drain failed error=%s",
                exc,
            )
            raise
        deferred = list(self._deferred_kv_dump_jobs)
        self._deferred_kv_dump_jobs.clear()
        if deferred and should_dump_kv_on_rank():
            self._run_kv_dumps(deferred)
        self._maybe_fire_manual_local(has_scheduled_tokens=has_scheduled_tokens)

    def _stash_local_dump_jobs_to_deferred(self) -> None:
        """Move local ``_kv_dump_jobs`` into deferred D2H (no TP collective).

        last-PP × TP>1 delivers jobs on the merged due bus dump lane. This
        path is only for ``tp_size<=1`` / missing TP group wave-heads: take
        the local queue and stash it for ``end_of_wave``. When dump is
        inactive, stray local jobs are dropped with a per-arm refund.
        """
        if not should_dump_kv_on_rank() or not self.runtime_config.dump_enabled():
            self._drop_pending_dump_jobs()
            return
        payload = list(self._kv_dump_jobs)
        self._kv_dump_jobs.clear()
        if payload:
            self._deferred_kv_dump_jobs.extend(payload)

    def _run_kv_dumps(self, jobs: list[dict[str, Any]]) -> None:
        reader = self.action_executor._kv_reader
        submit = self.action_executor.submit_heavy
        rank_tag = dump_rank_tag(self.runner)
        store = RequestGuardStore.get()
        quota = self.quota
        try:
            is_tp0 = runner_tp_rank(self.runner) == 0
        except Exception:
            is_tp0 = True
        # One prepare may queue N jobs after a single try_consume (arm_id).
        # ``ok`` means at least one KV snapshot was produced (keep quota). Empty
        # outcomes (no_tensors / empty_block_ids / unverified pages) refund so
        # auto_max_times is not burned without a usable dump. Partial D2H
        # (produced>0 then failure) keeps the unit. Later async torch.save
        # failure also does not refund (see ops docs).
        arms: dict[str, dict[str, bool]] = defaultdict(lambda: {"debited": False, "ok": False})
        seen: set[tuple[str, int | None]] = set()
        drained_ids: list[str] = []
        try:
            try:
                dump_root = Path(self.runtime_config.dump_root())
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("[runtime_guard dump_kv] invalid dump root: %s", exc)
                dump_root = None
            for job in jobs:
                arm_id = str(job.get("arm_id") or f"job-{id(job)}")
                if job.get("consume_quota"):
                    arms[arm_id]["debited"] = True
                req_id = str(job.get("req_id") or "")
                if not req_id:
                    continue
                # One finish per queued pin (dedupe only skips duplicate D2H).
                drained_ids.append(req_id)
                if dump_root is None:
                    continue
                wave_i = parse_dump_arm_wave(job.get("wave"))
                dump_key = (req_id, wave_i)
                if dump_key in seen:
                    continue
                seen.add(dump_key)
                incident_type = str(job.get("incident_type") or "unknown")
                wave_parts = kv_dump_wave_parts(incident_type=incident_type, req_id=req_id, wave=wave_i)
                rank_parts = kv_dump_wave_parts(
                    incident_type=incident_type, req_id=req_id, wave=wave_i, rank_tag=rank_tag
                )
                try:
                    wave_out_dir = resolve_contained_path(dump_root, *wave_parts, expect_dir=True)
                    out_dir = resolve_contained_path(dump_root, *rank_parts, expect_dir=True)
                except (OSError, ValueError) as exc:
                    logger.warning("[runtime_guard dump_kv] invalid dump path req_id=%s: %s", req_id, exc)
                    continue

                def _skip(
                    reason: str,
                    *,
                    detail: dict[str, Any] | None = None,
                    _req_id: str = req_id,
                    _incident_type: str = incident_type,
                    _wave_i: int | None = wave_i,
                ) -> None:
                    # Evidence marker only — does not keep auto dump quota.
                    write_kv_dump_skipped(
                        dump_root,
                        req_id=_req_id,
                        incident_type=_incident_type,
                        reason=reason,
                        stage="drain",
                        rank_tag=rank_tag,
                        wave=_wave_i,
                        detail=detail,
                    )

                # Copy the armed pages only while this rank can still associate
                # them with the same logical blocks of the same request.
                finished_at = bool(job.get(REQUEST_FINISHED_AT_DUMP_KEY)) or store.is_request_finished(req_id)
                rows = job.get("manager_block_ids_by_group") or []
                table_wave = job.get("dump_block_table_wave")
                table_end_wave = job.get("dump_block_table_end_wave")
                live_rows = request_manager_blocks(self.runner, req_id)
                # Manual dumps can run locally or arm before prefill allocates pages.
                if incident_type == MANUAL_TRIGGER_TYPE and not any(rows):
                    rows = live_rows
                    # The runner thread reads these rows at the end of this wave.
                    table_wave = self.wave_tracker.current_wave()
                    table_end_wave = None
                if not any(rows):
                    logger.warning(
                        "[runtime_guard dump_kv] skip empty local block_ids req_id=%s rank=%s",
                        req_id,
                        rank_tag,
                    )
                    _skip("empty_block_ids")
                    continue
                # Copy-time verification (#23802): saved rows must still be a
                # prefix of the request's live rows, else the pages belong to
                # another request. Empty outcome -> refund (arms policy above).
                if any(
                    saved and (gid >= len(live_rows) or live_rows[gid][: len(saved)] != saved)
                    for gid, saved in enumerate(rows)
                ):
                    _skip("request_blocks_unverified")
                    continue
                try:
                    ensure_contained_dir(dump_root, *rank_parts)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "[runtime_guard dump_kv] mkdir failed req_id=%s dir=%s: %s",
                        req_id,
                        out_dir,
                        exc,
                    )
                    _skip("mkdir_failed", detail={"error": f"{type(exc).__name__}: {exc}"})
                    continue
                produced = 0
                # Batch this drain's snapshots into ONE heavy save job (plus
                # produced-vs-written reconciliation). One heavy submit per
                # shard (188 per rank) overflowed the bounded ActionQueue
                # (maxsize 64) and the overflow was silently dropped, losing
                # .pt shards while the rank log still claimed tensors=188.
                batch: list = []

                # Bind the loop variables as defaults (B023): the closures
                # can run later via the async submit queue, when the loop has
                # already moved on to another request. The lambdas also bind
                # this iteration's _flush instance so deferred calls cannot
                # resolve a later job's closure.
                def _flush(shards: list, *, _req_id: str = req_id, _rank_tag: str = rank_tag) -> None:
                    if not shards:
                        return
                    written = KvCacheReader.write_snapshots(shards)
                    if len(written) != len(shards):
                        logger.error(
                            "[runtime_guard dump_kv] shard loss req_id=%s rank=%s: produced=%d written=%d",
                            _req_id,
                            _rank_tag,
                            len(shards),
                            len(written),
                        )

                def _enqueue(shards: list, *, _req_id: str = req_id, _rank_tag: str = rank_tag) -> bool:
                    if not shards:
                        return True
                    if submit is None:
                        _flush(shards)
                        return True
                    if submit(lambda s=shards, f=_flush: f(s)):
                        return True
                    # Queue full: degrade to bounded chunks so at most a chunk
                    # is lost instead of the whole batch.
                    queued_any = False
                    for i in range(0, len(shards), _DUMP_SAVE_CHUNK_SHARDS):
                        chunk = shards[i : i + _DUMP_SAVE_CHUNK_SHARDS]
                        if submit(lambda c=chunk, f=_flush: f(c)):
                            queued_any = True
                        else:
                            logger.error(
                                "[runtime_guard dump_kv] batch enqueue failed req_id=%s rank=%s: %d shards lost",
                                _req_id,
                                _rank_tag,
                                len(chunk),
                            )
                    return queued_any

                try:
                    for snap in reader.iter_request_snapshots(
                        req_id=req_id,
                        manager_block_ids_by_group=rows,
                        out_dir=out_dir,
                        containment_root=dump_root,
                        relative_dir_parts=rank_parts,
                    ):
                        produced += 1
                        # Stamp incident meta for async save failure markers.
                        snap.payload.setdefault("incident_type", incident_type)
                        snap.payload["dump_copy_wave"] = self.wave_tracker.current_wave()
                        snap.payload["dump_block_table_wave"] = table_wave
                        if table_end_wave is not None:
                            snap.payload["dump_block_table_end_wave"] = table_end_wave
                        if wave_i is not None:
                            snap.payload.setdefault("dump_arm_wave", wave_i)
                        snap.payload.setdefault("dump_root", str(dump_root))
                        snap.payload[REQUEST_FINISHED_AT_DUMP_KEY] = finished_at
                        job_detail = job.get("detail")
                        if isinstance(job_detail, dict):
                            for key in (
                                "manual_dump_count",
                                "manual_dump_target",
                                "manual_dump_continuous",
                                "source",
                            ):
                                if key in job_detail:
                                    snap.payload.setdefault(key, job_detail[key])
                        batch.append(snap)
                except Exception as exc:
                    # Partial capture: persist whatever the drain produced.
                    try:
                        _enqueue(batch)
                    except Exception:
                        logger.exception(
                            "[runtime_guard dump_kv] partial batch enqueue failed req_id=%s rank=%s",
                            req_id,
                            rank_tag,
                        )
                    logger.exception(
                        "[runtime_guard dump_kv] dump failed req_id=%s rank=%s",
                        req_id,
                        rank_tag,
                    )
                    if produced > 0:
                        # Partial capture — keep the auto_max_times unit.
                        arms[arm_id]["ok"] = True
                        _settle_dump_arm(self, arm_id)
                    _skip("d2h_failed", detail={"error": f"{type(exc).__name__}: {exc}"})
                    continue
                _enqueue(batch)
                if produced == 0:
                    logger.warning(
                        "[runtime_guard dump_kv] no tensors req_id=%s rank=%s",
                        req_id,
                        rank_tag,
                    )
                    _skip("no_tensors")
                    continue
                arms[arm_id]["ok"] = True
                _settle_dump_arm(self, arm_id)
                if is_tp0:
                    # Drain-side request_info write: the local manual fire path
                    # (_maybe_fire_manual_local) bypasses dump_kv action commit,
                    # so manual dumps never produced request_info.json. Write it
                    # from the copy-time-verified rows the shards were actually
                    # dumped from (TP0 only, synchronous like the skip markers).
                    # Skip when the arm-time commit already produced its richer
                    # copy (queue/bcast paths) so it is not clobbered.
                    try:
                        try:
                            request_info_exists = stat.S_ISREG(os.lstat(wave_out_dir / "request_info.json").st_mode)
                        except FileNotFoundError:
                            request_info_exists = False
                        if not request_info_exists:
                            rc = self.runtime_config
                            save_sensitive = bool(rc.report_save_sensitive_info())
                            decode_ids = bool(rc.report_decode_token_ids())
                            max_prompt_ids = int(rc.report_max_prompt_token_ids())
                            max_output_ids = int(rc.report_max_output_token_ids())
                            # Match the arm-time writer and the .pt shards:
                            # block_ids are group-0 kernel pages (the manager
                            # row expanded by blocks_per_kv_block), not
                            # scheduler ids, or offline alignment mixes the
                            # two id spaces when R > 1.
                            pages = group0_pages(self.runner, rows)
                            write_kv_dump_request_info(
                                dump_root,
                                req_id=req_id,
                                incident_type=incident_type,
                                detail={
                                    **(job.get("detail") or {}),
                                    "block_ids": pages,
                                },
                                rank_tag=rank_tag,
                                wave=wave_i,
                                block_ids=(pages if rows else None),
                                manager_block_ids_by_group=rows,
                                dump_block_table_wave=table_wave,
                                dump_block_table_end_wave=table_end_wave,
                                save_sensitive_info=save_sensitive,
                                decode_token_ids=decode_ids,
                                max_prompt_token_ids=max_prompt_ids,
                                max_output_token_ids=max_output_ids,
                                request_finished_at_dump=finished_at,
                            )
                    except Exception:
                        logger.exception(
                            "[runtime_guard dump_kv] request_info write failed req_id=%s wave=%s",
                            req_id,
                            wave_i,
                        )
                logger.info(
                    "[runtime_guard dump_kv] dumped req_id=%s wave=%s rank=%s tensors=%d "
                    "dir=%s request_finished_at_dump=%s",
                    req_id,
                    wave_out_dir.name,
                    rank_tag,
                    produced,
                    out_dir,
                    finished_at,
                )
            if is_tp0:
                refunded = 0
                for arm_id, meta in arms.items():
                    if not meta["debited"] or meta["ok"]:
                        continue
                    # Split batches: an earlier drain already dumped or
                    # refunded this arm — never refund one unit twice.
                    if _dump_arm_already_settled(self, arm_id):
                        continue
                    quota.refund(consume_quota=True)
                    _settle_dump_arm(self, arm_id)
                    refunded += 1
                if refunded:
                    logger.info(
                        "[runtime_guard dump_kv] refunded %d dump arm(s) with no KV snapshots",
                        refunded,
                    )
        finally:
            # Unpin even when D2H skipped/failed (pins were taken on TP0 queue;
            # non-TP0 ranks that never queued are no-ops — dump_jobs stays 0).
            store.finish_dump_jobs(drained_ids)
