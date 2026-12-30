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

"""Configurable incident actions.

Hot path: :meth:`Action.prepare` sync-snapshots live tensors. Cold path:
:meth:`Action.commit` writes files on the action worker thread.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS, DUMP_FREE_HEADROOM_BYTES
from vllm_ascend.observability.runtime_config.config import RuntimeConfig
from vllm_ascend.observability.runtime_guard.action.queue import ActionQueue
from vllm_ascend.observability.runtime_guard.dump import (
    REQUEST_FINISHED_AT_DUMP_KEY,
    KvCacheReader,
    free_bytes_at,
    group0_pages,
    manager_ids_from_pages,
    request_manager_blocks,
    write_kv_dump_request_info,
    write_kv_dump_skipped,
)
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.paths import kv_dump_type_dir
from vllm_ascend.observability.runtime_guard.rank_gate import (
    anomaly_check_rank_skip_reason,
    dump_rank_tag,
    runner_tp_rank,
    runner_tp_world_size,
    should_run_anomaly_check_on_rank,
)
from vllm_ascend.observability.runtime_guard.report import ReportWriter
from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, DumpQuota, Incident, WaveTracker

logger = init_logger_ascend(__name__)


@dataclass
class ActionContext:
    incident: Incident
    runner: Any
    runtime_config: RuntimeConfig
    report_writer: ReportWriter
    kv_reader: KvCacheReader
    quota: DumpQuota
    rank_tag: str
    tokenizer: Any | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    action_overrides: dict[str, Any] = field(default_factory=dict)
    wave_tracker: WaveTracker | None = None
    # Arm-time dump root, filled by ``_frozen_dump_root`` on its first call.
    dump_root: Path | None = None


def _frozen_dump_root(ctx: ActionContext) -> Path:
    """The arm-time ``dump_root``: the live config is read once per incident.

    ``dump.dump_dir`` is hot-reloadable, ``dump_kv`` prepares before ``report``
    and the commits / drain run later on other threads. The dump job, the
    arm-time ``request_info.json`` and skip markers and the report's
    ``dump_dir`` therefore all take the root from here: a second read could
    already return a reloaded value and split one dump across two trees.
    """
    if ctx.dump_root is None:
        ctx.dump_root = Path(ctx.runtime_config.dump_root())
    return ctx.dump_root


class Action(ABC):
    name: str
    sync_only: bool = False  # run entirely on the inference thread
    heavy: bool = False  # full queue drops commit (never inline)

    def prepare(self, ctx: ActionContext) -> Any | None:
        """Sync phase: capture CPU-side payloads. Return None to skip commit."""
        return None

    def commit(self, prepared: Any) -> None:
        """Async phase: persist prepared payloads."""
        return None

    def run(self, ctx: ActionContext) -> None:
        prepared = self.prepare(ctx)
        if prepared is not None:
            self.commit(prepared)


@dataclass
class ReportPrepared:
    report_writer: Any
    kwargs: dict[str, Any]


class ReportAction(Action):
    name = "report"

    def prepare(self, ctx: ActionContext) -> ReportPrepared | None:
        # last-PP TP0 only (same gate as detectors); ReportWriter uses shared report_dir.
        from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

        dump_count, dump_max_times = ctx.quota.snapshot()
        actions = ctx.action_overrides.get("_actions", [])
        dump_attempted = "dump_kv" in actions
        # Manual per-req reports often run with action_override=["report"] while
        # D2H happens in ``_run_kv_dumps`` / a separate handle — still attempted.
        if ctx.incident.incident_type == MANUAL_TRIGGER_TYPE:
            dump_attempted = True
        finished_at_dump = False
        if dump_attempted and ctx.incident.req_id:
            finished_at_dump = RequestGuardStore.get().is_request_finished(str(ctx.incident.req_id))
        # Pop, not get: dump_skip_reason is surfaced at the record top level
        # only — keeping it in detail would write the same value twice.
        detail = dict(ctx.detail)
        dump_skip_reason = detail.pop("dump_skip_reason", None)
        return ReportPrepared(
            report_writer=ctx.report_writer,
            kwargs={
                "incident_type": ctx.incident.incident_type,
                "req_id": ctx.incident.req_id,
                "detail": detail,
                "rank_tag": ctx.rank_tag,
                "tokenizer": ctx.tokenizer,
                "dump_attempted": dump_attempted,
                # When dump_kv is ordered before report, this is post-arm.
                "dump_count": dump_count,
                "dump_max_times": dump_max_times,
                "dump_skip_reason": str(dump_skip_reason) if dump_skip_reason else None,
                # Arm-time root of the same chain that queued the dump job.
                "dump_root": _frozen_dump_root(ctx),
                "dump_arm_wave": ctx.incident.wave,
                REQUEST_FINISHED_AT_DUMP_KEY: finished_at_dump,
            },
        )

    def commit(self, prepared: ReportPrepared) -> None:
        prepared.report_writer.write(**prepared.kwargs)


@dataclass
class DumpKvPrepared:
    """Arm-time file payloads; ``commit`` writes them off the inference thread.

    ``persist_skip_marker``: False for pre-arm rejects (quota/cooldown etc.) —
    report the reason via log + report JSON only, never mkdir a dump tree.
    """

    skip: dict[str, Any] | None = None
    persist_skip_marker: bool = True
    request_infos: list[dict[str, Any]] = field(default_factory=list)


class DumpKvAction(Action):
    """Arm a KV dump: record jobs on TP0; last-PP all TP dump at sample end.

    Default ``scope=request`` freezes the request's block rows across KV groups.
    Manual triggers always use ``all_requests``.

    Detection stays last-PP TP0. This action does **not** D2H; it queues
    ``{req_id, ...}``. Drain is +1 wave (detector) or end-of-wave (manual).
    Reaped ids are refused at arm; finished-but-not-reaped may still arm
    (``mark_finished`` can precede ``check_after_sample``) and stamp
    ``request_finished_at_dump``. D2H rechecks ownership of the armed pages. Other PP
    stages are not dumped.

    Two-phase like every async action: ``prepare`` (inference thread) gates,
    estimates, consumes quota and queues jobs; ``commit`` (action worker)
    writes the arm-time metadata files (``request_info.json`` /
    ``dump_skipped.json``), so no dump-path file I/O runs on the hot path.
    """

    name = "dump_kv"

    def prepare(self, ctx: ActionContext) -> DumpKvPrepared | None:
        cfg = ctx.action_overrides.get("dump_kv") or {}
        if isinstance(cfg, bool):
            cfg = {}
        # One read of ``dump_root()`` for this whole arm chain (job, arm-time
        # request_info / skip markers, report), whatever hot reload does next.
        dump_root = _frozen_dump_root(ctx)
        incident = ctx.incident
        is_manual = incident.incident_type == MANUAL_TRIGGER_TYPE
        # Manual dump always enumerates the live batch; ``scope`` is ignored.
        scope = "all_requests" if is_manual else str(cfg.get("scope", "request"))
        from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

        # Synthetic ``__manual_trigger__`` is never a Store/KV owner — skip the
        # per-incident reaped gate; ``all_requests`` filters real reqs below.
        if not is_manual and not RequestGuardStore.get().kv_dump_allowed(str(incident.req_id or "")):
            return _pre_arm_skip(ctx, reason="reaped")
        base = kv_dump_type_dir(dump_root, incident_type=ctx.incident.incident_type)

        targets = _resolve_dump_targets(ctx, scope)
        if not targets:
            logger.warning(
                "[runtime_guard dump_kv] skip: no dump targets req_id=%s type=%s scope=%s",
                ctx.incident.req_id,
                ctx.incident.incident_type,
                scope,
            )
            return _pre_arm_skip(ctx, reason="no_dump_targets", detail={"scope": scope})
        if not any(any(target.rows) for target in targets):
            # Manual arm runs in begin_wave *before* prepare_inputs, so the
            # first prefill wave often has req ids but empty block tables.
            # Still queue; drain at sample-end flush resolves block_ids. Auto
            # paths usually arm after sample with known blocks — keep the hard skip.
            if not is_manual:
                logger.warning(
                    "[runtime_guard dump_kv] skip: empty block_ids req_id=%s type=%s",
                    ctx.incident.req_id,
                    ctx.incident.incident_type,
                )
                return _pre_arm_skip(
                    ctx,
                    reason="empty_block_ids",
                    detail={"n_targets": len(targets)},
                )
            logger.info(
                "[runtime_guard dump_kv] arm with empty block_ids "
                "(resolve at sample-end drain) req_id=%s type=%s n_targets=%d",
                ctx.incident.req_id,
                ctx.incident.incident_type,
                len(targets),
            )

        estimated = 0
        for target in targets:
            rows = target.rows
            if not any(rows):
                continue
            try:
                piece = ctx.kv_reader.estimate_dump_bytes(manager_block_ids_by_group=rows)
                estimated += int(piece)
            except (TypeError, ValueError):
                continue
        # last-PP dumps every TP shard; scale single-rank estimate by tp_size.
        tp_size = runner_tp_world_size(ctx.runner)
        estimated *= tp_size
        headroom = DUMP_FREE_HEADROOM_BYTES
        # Skip free-space gate when estimate is unknown (deferred block_ids).
        if estimated > 0:
            needed = estimated + max(0, headroom)
            free = free_bytes_at(base)
            if isinstance(free, int) and free < needed:
                logger.warning(
                    "[runtime_guard dump_kv] skip: free=%d needed=%d "
                    "(payload=%d tp_size=%d headroom=%d) dir=%s req_id=%s",
                    free,
                    needed,
                    estimated,
                    tp_size,
                    headroom,
                    base,
                    ctx.incident.req_id,
                )
                return _pre_arm_skip(
                    ctx,
                    reason="insufficient_free_space",
                    detail={
                        "free_bytes": free,
                        "needed_bytes": needed,
                        "estimated_payload_bytes": estimated,
                        "tp_size": tp_size,
                        "headroom_bytes": headroom,
                    },
                )

        consume = bool(ctx.incident.consume_quota)
        # Atomic consume + reason: a separate reject_reason() call could race
        # a refund / hot reload between the two locks and log the wrong cause.
        consumed, reject_reason = ctx.quota.try_consume_reason(consume_quota=consume)
        if not consumed:
            reason = reject_reason or "quota_exceeded"
            logger.warning(
                "[runtime_guard dump_kv] %s req_id=%s type=%s",
                reason,
                ctx.incident.req_id,
                ctx.incident.incident_type,
            )
            return _pre_arm_skip(ctx, reason=reason)

        # Refund on any exception after a successful consume so soft-fail in
        # ActionExecutor does not leave auto quota / cooldown stuck.
        try:
            queued_ids = _queue_kv_dumps(ctx, targets, dump_root=dump_root)
            if not queued_ids:
                ctx.quota.refund(consume_quota=ctx.incident.consume_quota)
                logger.warning(
                    "[runtime_guard dump_kv] queue failed; refunded quota req_id=%s type=%s",
                    ctx.incident.req_id,
                    ctx.incident.incident_type,
                )
                # Consumed then refunded — still no dump tree (avoid chatcmpl clutter).
                return _pre_arm_skip(
                    ctx,
                    reason="queue_failed",
                    detail={"n_targets": len(targets)},
                )
            infos = _build_request_infos_for_targets(
                ctx,
                [target for target in targets if target.req_id in queued_ids],
                dump_root=dump_root,
            )
            if not infos:
                return None
            # manual_dump watermark is always bumped in ``_handle_manual_trigger``
            # / ``_maybe_fire_manual_local`` after an armed wave (success or dump_skipped).
            return DumpKvPrepared(request_infos=infos)
        except Exception:
            ctx.quota.refund(consume_quota=ctx.incident.consume_quota)
            logger.exception(
                "[runtime_guard dump_kv] prepare failed after consume; refunded quota req_id=%s type=%s",
                ctx.incident.req_id,
                ctx.incident.incident_type,
            )
            raise

    def commit(self, prepared: DumpKvPrepared) -> None:
        if prepared.skip is not None:
            # Pre-arm skips (persist_skip_marker=False) must not mkdir dump trees.
            if prepared.persist_skip_marker:
                write_kv_dump_skipped(**prepared.skip)
        for info in prepared.request_infos:
            write_kv_dump_request_info(**info)


def _dump_skip_kwargs(
    ctx: ActionContext,
    *,
    reason: str,
    detail: dict[str, Any] | None = None,
    stage: str = "arm",
) -> dict[str, Any]:
    """``write_kv_dump_skipped`` kwargs built at arm time (commit writes them)."""
    return {
        "dump_root": _frozen_dump_root(ctx),
        "req_id": str(ctx.incident.req_id or "unknown"),
        "incident_type": str(ctx.incident.incident_type or "unknown"),
        "reason": reason,
        "stage": stage,
        "rank_tag": dump_rank_tag(ctx.runner) if ctx.runner is not None else ctx.rank_tag,
        "wave": ctx.incident.wave,
        "detail": detail,
    }


@dataclass
class _DumpTarget:
    req_id: str
    rows: list[list[int]]
    table_wave: int | None
    table_end_wave: int | None

    def wave_fields(self) -> dict[str, int | None]:
        fields = {"dump_block_table_wave": self.table_wave}
        if self.table_end_wave != self.table_wave:
            fields["dump_block_table_end_wave"] = self.table_end_wave
        return fields


def _pre_arm_skip(
    ctx: ActionContext,
    *,
    reason: str,
    detail: dict[str, Any] | None = None,
) -> DumpKvPrepared:
    """Arm-time skip: log + report detail only; do not create dump directories."""
    ctx.detail["dump_skip_reason"] = reason
    return DumpKvPrepared(
        skip=_dump_skip_kwargs(ctx, reason=reason, detail=detail),
        persist_skip_marker=False,
    )


def _resolve_dump_targets(
    ctx: ActionContext,
    scope: str,
) -> list[_DumpTarget]:
    """Capture the manager block rows once for the estimate, metadata and queued copy."""
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore, iter_local_request_rows

    incident = ctx.incident
    requests: list[tuple[str, int | None]]
    if scope == "all_requests":
        store = RequestGuardStore.get()
        requests = [
            (rid, idx) for rid, idx in iter_local_request_rows(ctx.runner) if rid and store.kv_dump_allowed(rid)
        ]
    else:
        requests = [(str(incident.req_id or "unknown"), None)]
    targets = []
    for rid, idx in requests:
        start = ctx.wave_tracker.current_wave() if ctx.wave_tracker is not None else None
        rows = request_manager_blocks(ctx.runner, rid, idx)
        end = ctx.wave_tracker.current_wave() if ctx.wave_tracker is not None else None
        if not any(rows) and rid == incident.req_id and incident.block_ids:
            # A finishing request may have only the row retained by the alert.
            # Keep its original read time. Drain still verifies ownership.
            rows[0] = manager_ids_from_pages(ctx.runner, incident.block_ids, 0)
            start, end = incident.block_ids_read_waves or (None, None)
        targets.append(_DumpTarget(rid, rows, start, end))
    return targets


def _detail_for_dump_req(ctx: ActionContext, req_id: str) -> dict[str, Any]:
    """Per-req detail for ``request_info.json`` (manual batch uses ``detail.requests``)."""
    detail = dict(ctx.detail or {})
    requests = detail.get("requests")
    if isinstance(requests, list):
        for entry in requests:
            if isinstance(entry, dict) and str(entry.get("req_id") or "") == str(req_id):
                return dict(entry)
    if req_id == ctx.incident.req_id:
        return detail
    snap = RequestIoSnapshotManager.get().snapshot(
        ctx.runner, req_id, include_token_ids=ctx.runtime_config.report_save_sensitive_info(), use_cache=False
    )
    return {"trigger_req_id": ctx.incident.req_id, **snap.as_detail_fields()}


def _build_request_infos_for_targets(
    ctx: ActionContext,
    targets: list[_DumpTarget],
    *,
    dump_root: Path,
) -> list[dict[str, Any]]:
    """Arm-time TP0: per-target ``write_kv_dump_request_info`` kwargs (commit writes).

    ``dump_root`` is the arm-time root the dump jobs were queued with, so the
    commit writes ``request_info.json`` beside the shards even when
    ``dump.dump_dir`` is reloaded before the commit runs.
    """
    if runner_tp_rank(ctx.runner) != 0:
        return []
    rc = ctx.runtime_config
    save_sensitive = bool(rc.report_save_sensitive_info())
    decode_ids = bool(rc.report_decode_token_ids())
    max_prompt = int(rc.report_max_prompt_token_ids())
    max_output = int(rc.report_max_output_token_ids())
    incident_type = str(ctx.incident.incident_type or "unknown")
    wave = ctx.incident.wave
    rank_tag = dump_rank_tag(ctx.runner) if ctx.runner is not None else ctx.rank_tag
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    store = RequestGuardStore.get()
    infos: list[dict[str, Any]] = []
    for target in targets:
        rid, rows = target.req_id, target.rows
        pages = group0_pages(ctx.runner, rows)
        detail = _detail_for_dump_req(ctx, rid)
        detail["block_ids"] = pages
        infos.append(
            {
                "dump_root": dump_root,
                "req_id": rid,
                "incident_type": incident_type,
                "detail": detail,
                "rank_tag": rank_tag,
                "wave": wave,
                "block_ids": pages,
                "manager_block_ids_by_group": rows,
                **target.wave_fields(),
                "tokenizer": ctx.tokenizer,
                "save_sensitive_info": save_sensitive,
                "decode_token_ids": decode_ids,
                "max_prompt_token_ids": max_prompt,
                "max_output_token_ids": max_output,
                REQUEST_FINISHED_AT_DUMP_KEY: store.is_request_finished(rid),
            }
        )
    return infos


def _queue_kv_dumps(
    ctx: ActionContext,
    targets: list[_DumpTarget],
    *,
    dump_root: Path,
) -> set[str]:
    """TP0 records dump jobs; last-PP all TP (incl. TP0) drain at sample end.

    Each job carries the arm-time ``dump_root`` as a ``str``, so drain, the
    arm-time ``request_info.json`` and the skip markers stay under one tree
    even if ``dump.dump_dir`` is hot-reloaded mid-window and the pickled job
    payload stays primitive. TP0 builds these jobs and the merged due-bus
    broadcasts them to the other TP ranks (``broadcast_when_due`` ->
    ``broadcast_object``), so peers write under the *leader's* root. That
    requires ``dump.dump_dir`` to be identical on all TP ranks of the group,
    which hot-reload provides by applying the leader's config on every rank; a
    reload that lands while a dump is in flight still leaves that dump under
    the leader's root. Per-node dump dirs that differ across the group are not
    supported.

    Returns the set of ``req_id`` newly queued. Pending list dedupes by
    ``(wave, req_id)`` (at most one dump job per request per arm wave).
    Records each group's arm-time manager blocks and ``request_finished_at_dump``.
    """
    if runner_tp_rank(ctx.runner) != 0:
        return set()
    queue = ctx.runner.runtime_guard.queue_kv_dump
    import uuid

    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    store = RequestGuardStore.get()
    arm_id = uuid.uuid4().hex
    consume = bool(ctx.incident.consume_quota)
    wave = ctx.incident.wave
    job_root = str(dump_root)
    queued: set[str] = set()
    for target in targets:
        rid = target.req_id
        added = queue(
            {
                "req_id": rid,
                "incident_type": str(ctx.incident.incident_type or "unknown"),
                "consume_quota": consume,
                "arm_id": arm_id,
                "wave": int(wave) if wave is not None else None,
                "dump_root": job_root,
                "manager_block_ids_by_group": target.rows,
                **target.wave_fields(),
                REQUEST_FINISHED_AT_DUMP_KEY: store.is_request_finished(rid),
            }
        )
        if added:
            queued.add(rid)
    return queued


_ACTIONS: dict[str, Action] = {
    ReportAction.name: ReportAction(),
    DumpKvAction.name: DumpKvAction(),
}


def get_action(name: str) -> Action | None:
    return _ACTIONS.get(name)


# ---- action executor ----

# Same fallback as ``_DEFAULTS["actions"]["defaults"]["on_trigger"]``.
_DEFAULT_ACTIONS: list[str] = list(_DEFAULTS["actions"]["defaults"]["on_trigger"])


def order_incident_actions(names: list[str]) -> list[str]:
    """Dedup then order: sync_only → dump_kv → report → other async actions.

    ``dump_kv`` prepare runs before ``report`` so report can record post-arm
    ``dump_count`` and any ``dump_skip_reason``.
    """
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    if "report" not in ordered or "dump_kv" not in ordered:
        return ordered
    rest = [n for n in ordered if n not in ("report", "dump_kv")]

    def _is_sync_only(n: str) -> bool:
        act = get_action(n)
        return bool(act is not None and act.sync_only)

    head = [n for n in rest if _is_sync_only(n)]
    tail = [n for n in rest if n not in head]
    return head + ["dump_kv", "report"] + tail


class ActionExecutor:
    def __init__(
        self,
        runner: Any,
        *,
        runtime_config: RuntimeConfig,
        report_writer: ReportWriter,
        quota: DumpQuota,
        action_queue: ActionQueue | None = None,
        wave_tracker: WaveTracker | None = None,
    ) -> None:
        self._runner = runner
        self._runtime_config = runtime_config
        self._report_writer = report_writer
        self._quota = quota
        self._wave_tracker = wave_tracker
        self._kv_reader = KvCacheReader(runner)
        self._queue = (
            action_queue if action_queue is not None else ActionQueue(maxsize=runtime_config.action_queue_max_size())
        )

    @property
    def action_queue(self) -> ActionQueue:
        return self._queue

    def rebind_runner(self, runner: Any, *, runtime_config: RuntimeConfig | None = None) -> None:
        self._runner = runner
        if runtime_config is not None:
            self._runtime_config = runtime_config
        self._kv_reader = KvCacheReader(runner)

    def start(self) -> None:
        self._queue.start()

    def stop(self) -> None:
        self._queue.stop()

    def is_action_leader(self) -> bool:
        return should_run_anomaly_check_on_rank(self._runner)

    def anomaly_check_skip_reason(self) -> str | None:
        return anomaly_check_rank_skip_reason(self._runner)

    def submit_heavy(self, job: Any) -> bool:
        """Queue a torch.save-scale job; drop (never inline) when the queue is full.

        Returns whether the job was queued so callers can degrade (chunked
        retry) or account for the loss instead of silently missing shards.
        """
        ok = self._queue.submit(job, heavy=True)
        if not ok:
            logger.warning(
                "[runtime_guard action] skip heavy enqueue (queue full or stopping); KV .pt save may be missing"
            )
        return ok

    def resolve_actions(
        self,
        incident_type: str,
        *,
        override: list[str] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        if override is not None:
            names = list(override)
            return names, dict(self._runtime_config.detector_section(incident_type))

        defaults = self._runtime_config.actions_default_on_trigger()
        det = self._runtime_config.detector_section(incident_type)
        raw = det.get("on_trigger")
        if raw is None:
            names = list(defaults or _DEFAULT_ACTIONS)
        elif isinstance(raw, str):
            names = [raw]
        elif isinstance(raw, list):
            names = [str(x) for x in raw]
        else:
            names = list(defaults or _DEFAULT_ACTIONS)
        return names, dict(det)

    def handle(
        self,
        incident: Incident,
        *,
        detail: dict[str, Any],
        tokenizer: Any | None = None,
        action_override: list[str] | None = None,
        write_report: bool = True,
        inject_manual_dump_kv: bool = True,
        dump_root: str | Path | None = None,
    ) -> None:
        """Run the incident's actions: prepare here, commit on the action worker.

        ``dump_root``: a root the caller already froze for this incident (the
        local manual dump builds its jobs next to these reports); the live
        config is read once when omitted. See ``_frozen_dump_root``.
        """
        if not self.is_action_leader():
            return
        names, det_cfg = self.resolve_actions(incident.incident_type, override=action_override)
        if not write_report:
            names = [n for n in names if n != "report"]
        # Manual dump: default inject dump_kv (queue+bcast path). End-of-wave
        # local fire passes inject_manual_dump_kv=False — each rank D2H itself.
        if inject_manual_dump_kv and incident.incident_type == MANUAL_TRIGGER_TYPE and "dump_kv" not in names:
            names.append("dump_kv")
        overrides = dict(det_cfg)
        if incident.incident_type == MANUAL_TRIGGER_TYPE and inject_manual_dump_kv:
            dump_cfg = overrides.get("dump_kv")
            if isinstance(dump_cfg, dict):
                overrides["dump_kv"] = {**dump_cfg, "scope": "all_requests"}
            else:
                overrides["dump_kv"] = {"scope": "all_requests"}
        overrides["_actions"] = names
        ctx = ActionContext(
            incident=incident,
            runner=self._runner,
            runtime_config=self._runtime_config,
            report_writer=self._report_writer,
            kv_reader=self._kv_reader,
            quota=self._quota,
            rank_tag=dump_rank_tag(self._runner),
            tokenizer=tokenizer,
            detail=detail,
            action_overrides=overrides,
            wave_tracker=self._wave_tracker,
            dump_root=Path(dump_root) if dump_root is not None else None,
        )

        # sync_only → prepare → queue commit; dump_kv before report (post-arm quota).
        ordered = order_incident_actions(names)

        for name in ordered:
            action = get_action(name)
            if action is None:
                logger.warning("[runtime_guard action] unknown action=%s incident=%s", name, incident.incident_type)
                continue
            try:
                if action.sync_only:
                    action.run(ctx)
                    continue
                prepared = action.prepare(ctx)
                if prepared is None:
                    continue

                act_bound: Action = action
                prep_bound: Any = prepared

                def _commit(
                    act: Action = act_bound,
                    prep: Any = prep_bound,
                ) -> None:
                    try:
                        act.commit(prep)
                    except Exception:
                        logger.exception(
                            "[runtime_guard action] %s commit failed incident=%s req_id=%s",
                            act.name,
                            incident.incident_type,
                            incident.req_id,
                        )

                dedupe_key = None
                if action.name == "report":
                    # One pending report commit per (wave, req_id).
                    dedupe_key = (
                        "report",
                        incident.wave,
                        str(incident.req_id or ""),
                    )
                ok = self._queue.submit(_commit, heavy=action.heavy, dedupe_key=dedupe_key)
                if not ok and dedupe_key is not None:
                    # Light report: queue-full runs inline (submit still True).
                    # False means same-key dedupe or queue stopping.
                    logger.info(
                        "[runtime_guard action] skip report enqueue (dedupe or stopping) type=%s req_id=%s wave=%s",
                        incident.incident_type,
                        incident.req_id,
                        incident.wave,
                    )
            except Exception as exc:
                logger.exception(
                    "[runtime_guard action] %s prepare failed incident=%s req_id=%s: %s",
                    name,
                    incident.incident_type,
                    incident.req_id,
                    exc,
                )

    def apply_runtime_config(self) -> None:
        self._quota.sync_from_config()
