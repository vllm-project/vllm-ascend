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

"""Rank gating for detection and incident actions."""

from __future__ import annotations

from typing import Any

from vllm.distributed.parallel_state import get_pp_group, get_tp_group

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)


def anomaly_check_rank_skip_reason(runner: Any) -> str | None:
    """None if this rank may run detectors; otherwise a short skip reason.

    Detection is last-PP TP0 only. Async scheduling's ``unique_reply_rank``
    forwards only the output-rank (TP0) return into ``enqueue_output`` /
    ``get_output``, so other TP ranks never materialize sampled ids on the
    executor path. Forcing ``get_output()`` on those ranks to spread detectors
    stalls the next ``execute_model`` TP collective.
    """
    try:
        if not get_pp_group().is_last_rank:
            return "not last PP rank"
    except Exception:
        return "PP group unavailable"
    try:
        tp_size = int(get_tp_group().world_size)
    except Exception:
        tp_size = int(getattr(runner, "tp_size", 1) or 1)
    if tp_size > 1 and runner_tp_rank(runner) != 0:
        return "not TP0"
    return None


def should_run_anomaly_check_on_rank(runner: Any) -> bool:
    return anomaly_check_rank_skip_reason(runner) is None


def runner_tp_rank(runner: Any) -> int:
    """TP rank within this worker's TP group.

    Process-group truth first: v1 model runners do NOT carry a ``tp_rank``
    attribute (vllm GPUModelRunner has none), so attribute fallbacks silently
    resolve 0 on every worker. ``get_tp_group().rank_in_group`` is set up by
    the time any hook fires.
    """
    try:
        return int(get_tp_group().rank_in_group)
    except Exception:
        return int(getattr(runner, "tp_rank", 0) or 0)


def runner_tp_world_size(runner: Any) -> int:
    """TP group size (``>= 1``) for this worker."""
    try:
        size = int(get_tp_group().world_size)
    except Exception:
        size = int(getattr(runner, "tp_size", 1) or 1)
    return max(1, size)


def runner_dp_rank(runner: Any) -> int:
    """Global data-parallel replica id for dump paths / ``rank_tag``.

    ``parallel_config.data_parallel_index`` is the field upstream defines
    as the global replica id: ``vllm/v1/engine/core.py`` sets it to
    ``dp_rank`` for every engine process before the MoE/dense split, and
    ``ParallelConfig.reconfigure_for_independent_dp_rank()``
    (``vllm/config/parallel.py``) -- which forces ``data_parallel_rank``
    (and thus ``runner.dp_rank``) to ``0`` on every dense replica -- only
    touches ``data_parallel_size`` / ``data_parallel_size_local`` /
    ``data_parallel_rank``, leaving the index alone. So when the index is
    present it wins unconditionally, including ``0`` for replica 0: a
    non-zero fallback must never outrank it, or replica 0 would be tagged
    ``dp1_…`` and collide with the second replica. The
    ``data_parallel_rank`` / ``runner.dp_rank`` fallbacks are only for a
    runner that does not carry the attribute at all, and the DP group
    (whose ``rank_in_group`` is ``0`` inside each independent world) is
    the last resort. Both ``runner.parallel_config`` and
    ``runner.vllm_config.parallel_config`` are consulted so the index is
    not missed when the runner carries a different config object.
    """
    sources: list[Any] = []
    try:
        vllm_config = getattr(runner, "vllm_config", None)
        for source in (
            getattr(runner, "parallel_config", None),
            getattr(vllm_config, "parallel_config", None),
        ):
            if source is not None:
                sources.append(source)
    except AttributeError:
        pass
    for source in sources:
        index = getattr(source, "data_parallel_index", None)
        if index is not None:
            try:
                return int(index)
            except (TypeError, ValueError):
                continue
    candidates: list[Any] = [getattr(source, "data_parallel_rank", None) for source in sources]
    candidates.append(getattr(runner, "dp_rank", None))
    for val in candidates:
        try:
            if val is not None and int(val) != 0:
                return int(val)
        except (TypeError, ValueError):
            continue
    if any(val is not None for val in candidates):
        return 0
    try:
        from vllm.distributed.parallel_state import get_dp_group

        return int(get_dp_group().rank_in_group)
    except Exception:
        return 0


def runner_pp_rank(runner: Any) -> int | str:
    try:
        return int(get_pp_group().rank_in_group)
    except Exception:
        return "?"


def runner_pcp_rank(runner: Any) -> int:
    """PCP rank for dump path tags.

    Ascend / upstream runners usually keep ``pcp_rank`` on ``pcp_manager``, not
    on the runner itself. Reading only ``runner.pcp_rank`` collapses every PCP
    row to ``0`` and collides dump dirs (``…_pcp0_…``).

    Soft-fail still returns ``0`` when nothing usable is found, but if a
    ``pcp_manager`` is bound and still yields no rank we ``warning_once`` so
    the collision is visible (do not warn on a legitimate PCP rank of 0).
    """
    manager_present = False
    try:
        pcp_manager = getattr(runner, "pcp_manager", None)
        if pcp_manager is not None:
            manager_present = True
            val = getattr(pcp_manager, "pcp_rank", None)
            if val is not None:
                return int(val)
    except Exception:
        manager_present = True
    try:
        rank = int(getattr(runner, "pcp_rank", 0) or 0)
    except Exception:
        rank = 0
    if manager_present:
        # Manager was the expected source but did not yield a rank; falling
        # back to runner.pcp_rank (often 0) recreates the dir collision.
        logger.warning_once(
            "[runtime_guard] pcp_manager present but pcp_rank unresolved; "
            "dump path falling back to pcp_rank=%s (may collide across PCP ranks)",
            rank,
        )
    return rank


def runner_dcp_rank(runner: Any) -> int:
    """DCP rank for dump path tags (0 when DCP is off)."""
    try:
        return int(getattr(runner, "dcp_rank", 0) or 0)
    except Exception:
        return 0


def dump_rank_tag(runner: Any) -> str:
    """Directory / report tag for this worker's KV shard (dp/tp/pp/pcp/dcp).

    PCP and DCP are separate fields so dump paths stay unique without folding
    them into a single ``cp`` index (``pcp_rank * dcp_size + dcp_rank``).
    """
    return (
        f"dp{runner_dp_rank(runner)}_tp{runner_tp_rank(runner)}_"
        f"pp{runner_pp_rank(runner)}_pcp{runner_pcp_rank(runner)}_"
        f"dcp{runner_dcp_rank(runner)}"
    )


def should_dump_kv_on_rank() -> bool:
    """Dump last-PP KV shards on every TP rank of that stage (not other PP)."""
    try:
        return bool(get_pp_group().is_last_rank)
    except Exception:
        return False


def should_run_wave_sync_on_rank() -> bool:
    """True when this rank should run ``begin_wave`` / ``end_of_wave``.

    Config bus + KV dump live on last PP only. Early PP stages already no-op
    detect/dump via other gates; skipping the wave entry avoids empty local
    poll / wave advance. If the PP group is unavailable, keep sync (fail-open)
    so single-process / pre-init paths behave as before.
    """
    try:
        return bool(get_pp_group().is_last_rank)
    except Exception:
        return True


def is_action_leader_rank(runner: Any) -> bool:
    """Rank that writes reports and arms dump (last-PP TP0).

    Same eligibility as anomaly detection — single gate so TP-group failures
    cannot mark a rank as leader while detectors are skipped (or the reverse).
    """
    return anomaly_check_rank_skip_reason(runner) is None
