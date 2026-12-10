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

"""KV dump path: block ids, D2H reader, on-disk skipped/request_info writers."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, overload

import torch

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.rank_gate import (
    dump_rank_tag,
    runner_dcp_rank,
    runner_pcp_rank,
    runner_pp_rank,
    runner_tp_rank,
)
from vllm_ascend.observability.runtime_guard.state import request_row_index, request_state_index

logger = init_logger_ascend(__name__)

# When True on request_info / .pt / report: req was already finished at arm or
# drain time. Blocks may have been freed or reused — treat tensors as suspect.
REQUEST_FINISHED_AT_DUMP_KEY = "request_finished_at_dump"

# ---- dump path / free space ----

# Cap how far we walk toward an existing ancestor when probing free space for
# a path that does not exist yet (mkdir happens later).
_FREE_BYTES_MAX_PARENT_WALK = 16


def kv_dump_wave_dirname(wave: int | None) -> str:
    """Subdir under ``{type}/{req_id}/`` separating dumps across steps."""
    if wave is None:
        return "wave_unknown"
    return f"wave_{int(wave)}"


def parse_dump_arm_wave(wave: Any) -> int | None:
    """Coerce ``dump_arm_wave`` / job ``wave`` fields to ``int`` (else ``None``)."""
    try:
        return int(wave) if wave is not None else None
    except (TypeError, ValueError):
        return None


def free_bytes_at(path: Path) -> int | None:
    """Available bytes on the filesystem that contains ``path``.

    Walks up to an existing ancestor (at most ``_FREE_BYTES_MAX_PARENT_WALK``
    levels). Returns ``None`` if the volume cannot be queried (caller should
    not skip the dump solely for that).
    """
    probe = path
    try:
        for _ in range(_FREE_BYTES_MAX_PARENT_WALK):
            if probe.exists():
                break
            parent = probe.parent
            if parent == probe:
                break
            probe = parent
        if not probe.exists():
            return None
        st = os.statvfs(probe)
        return int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return None


def write_kv_dump_skipped(
    dump_root: str | Path,
    *,
    req_id: str,
    incident_type: str,
    reason: str,
    stage: str = "arm",
    rank_tag: str = "",
    wave: int | None = None,
    detail: dict[str, Any] | None = None,
) -> Path | None:
    """Record why KV dump did not fully succeed on this rank.

    Layout (same tree as ``.pt`` when ``rank_tag`` is set)::

      {dump_root}/{incident_type}/{req_id}/wave_<N>/[rank_tag/]dump_skipped.json

    Arm skips (leader) and drain skips (each last-PP TP) all use this helper.
    ``dump_skipped`` means incomplete / failed — ``request_info`` or some
    ``.pt`` files may already exist beside it.
    """
    if not req_id:
        return None
    out_dir = Path(dump_root) / str(incident_type or "unknown") / str(req_id) / kv_dump_wave_dirname(wave)
    if rank_tag:
        out_dir = out_dir / str(rank_tag)
    path = out_dir / "dump_skipped.json"
    payload: dict[str, Any] = {
        "reason": str(reason or "unknown"),
        "req_id": str(req_id),
        "incident_type": str(incident_type or "unknown"),
        "stage": str(stage or "arm"),
        "rank_tag": str(rank_tag or ""),
        "dump_arm_wave": int(wave) if wave is not None else None,
        "ts": time.time(),
    }
    if detail:
        payload["detail"] = dict(detail)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.warning(
            "[runtime_guard dump_kv] skipped reason=%s stage=%s req_id=%s type=%s rank=%s marker=%s",
            reason,
            stage,
            req_id,
            incident_type,
            rank_tag or "-",
            path,
        )
        return path
    except OSError as exc:
        logger.warning(
            "[runtime_guard dump_kv] failed to write skip marker req_id=%s path=%s: %s",
            req_id,
            path,
            exc,
        )
        return None


def write_kv_dump_request_info(
    dump_root: str | Path,
    *,
    req_id: str,
    incident_type: str,
    detail: dict[str, Any] | None,
    rank_tag: str = "",
    wave: int | None = None,
    block_ids: list[int] | None = None,
    manager_block_ids_by_group: list[list[int]] | None = None,
    dump_block_table_wave: int | None = None,
    dump_block_table_end_wave: int | None = None,
    tokenizer: Any | None = None,
    save_sensitive_info: bool = False,
    decode_token_ids: bool = True,
    max_prompt_token_ids: int = 100000,
    max_output_token_ids: int = 100000,
    request_finished_at_dump: bool = False,
) -> Path | None:
    """Last-PP TP0: write report-like request metadata next to KV ``.pt`` shards.

    Path: ``{dump_root}/{incident_type}/{req_id}/{wave_N}/request_info.json``

    ``request_finished_at_dump``: req was already finished when dump armed;
    KV may already be freed/reused — treat ``.pt`` as suspect.
    """
    if not req_id:
        return None
    from vllm_ascend.observability.runtime_guard.report import dumps_report_json, sanitize_report_detail

    out_dir = Path(dump_root) / str(incident_type or "unknown") / str(req_id) / kv_dump_wave_dirname(wave)
    path = out_dir / "request_info.json"
    safe_detail = sanitize_report_detail(
        detail,
        save_sensitive_info=save_sensitive_info,
        max_prompt_token_ids=max_prompt_token_ids,
        max_output_token_ids=max_output_token_ids,
        decode_token_ids=decode_token_ids and save_sensitive_info,
        tokenizer=tokenizer if (decode_token_ids and save_sensitive_info) else None,
    )
    payload = {
        "ts": time.time(),
        "incident_type": str(incident_type or "unknown"),
        "req_id": str(req_id),
        "rank": str(rank_tag or ""),
        "dump_arm_wave": int(wave) if wave is not None else None,
        "block_ids": list(block_ids) if block_ids is not None else safe_detail.get("block_ids"),
        REQUEST_FINISHED_AT_DUMP_KEY: bool(request_finished_at_dump),
        "decode_token_ids": bool(decode_token_ids and save_sensitive_info),
        "max_prompt_token_ids": int(max_prompt_token_ids),
        "max_output_token_ids": int(max_output_token_ids),
        "detail": safe_detail,
    }
    if manager_block_ids_by_group is not None:
        payload["manager_block_ids_by_group"] = manager_block_ids_by_group
        payload["dump_block_table_wave"] = dump_block_table_wave
        if dump_block_table_end_wave is not None:
            payload["dump_block_table_end_wave"] = dump_block_table_end_wave
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps_report_json(payload, indent=2) + "\n", encoding="utf-8")
        logger.info(
            "[runtime_guard dump_kv] request_info req_id=%s type=%s path=%s",
            req_id,
            incident_type,
            path,
        )
        return path
    except OSError as exc:
        logger.warning(
            "[runtime_guard dump_kv] failed to write request_info req_id=%s path=%s: %s",
            req_id,
            path,
            exc,
        )
        return None


# ---- KV block metadata ----


def block_ids_for_request(
    runner: Any,
    req_id: str,
    req_idx: int | None = None,
    *,
    kv_cache_group: int = 0,
    input_batch: Any = None,
    manager_ids: bool = False,
) -> list[int]:
    """Return kernel-page block ids for ``req_id`` (group 0 by default).

    With ``manager_ids=True``, keep scheduler IDs for later per-layer expansion.

    Id space contract (Ascend / Runtime Guard dump is MRV2-oriented):

    - ``requests[].block_ids`` (mainly ``_310p``; absent on pinned main MRV2)
      are scheduler/manager ids and are expanded by ``blocks_per_kv_block``
      before return.
    - ``runner.block_tables``: kernel ids when the table exposes
      ``blocks_per_kv_block`` (_310p); otherwise manager ids expanded here
      (current main keeps public tables at manager granularity).

    The MRV1 ``input_batch`` host-mirror table path is intentionally omitted so
    callers never silently receive manager-granularity ids.

    MRV2 clears ``execute_model_state`` at the start of ``sample_tokens``, so
    end-of-wave dump often has no live ``input_batch``. Resolve the owner
    through persistent ``req_states`` when available.
    """
    if not req_id:
        return []

    requests = getattr(runner, "requests", None)
    if requests is not None:
        state = requests.get(req_id)
        if state is not None:
            raw = getattr(state, "block_ids", None)
            parsed = _normalize_block_ids(raw, kv_cache_group=kv_cache_group)
            if parsed:
                if manager_ids:
                    return parsed
                # ``requests[].block_ids`` are scheduler/manager ids. Ascend
                # kernel-paged caches use dim0 = manager_id * R + k; expand here.
                # ``runner.block_tables`` path expands only when tables are
                # still manager-granularity (no ``blocks_per_kv_block`` attr).
                ratio, _unknown = _blocks_per_kv_block_for_group(runner, kv_cache_group)
                return expand_manager_block_ids(parsed, ratio)

    # The block table is indexed by the current persistent state slot. An old
    # batch can still name a finished request after its slot has been reused.
    req_states = getattr(runner, "req_states", None)
    if isinstance(getattr(req_states, "req_id_to_index", None), dict):
        state_idx = request_state_index(req_states, req_id)
    else:
        if input_batch is None:
            input_batch = _runner_input_batch(runner)
        idx = request_row_index(input_batch, req_id, req_idx)
        state_idx = _state_idx_from_batch(input_batch, idx) if idx is not None else None
    return _block_ids_from_v2_block_tables(
        runner,
        state_idx=state_idx,
        manager_ids=manager_ids,
        kv_cache_group=kv_cache_group,
    )


def _runner_input_batch(runner: Any) -> Any | None:
    batch = getattr(runner, "input_batch", None)
    if batch is not None:
        return batch
    state = getattr(runner, "execute_model_state", None)
    return getattr(state, "input_batch", None) if state is not None else None


def _state_idx_from_batch(input_batch: Any, batch_idx: int) -> int | None:
    idx_mapping = getattr(input_batch, "idx_mapping_np", None)
    if idx_mapping is None:
        return None
    try:
        return int(idx_mapping[int(batch_idx)])
    except Exception:
        return None


def _block_ids_from_v2_block_tables(
    runner: Any,
    *,
    state_idx: int | None,
    kv_cache_group: int,
    manager_ids: bool = False,
) -> list[int]:
    """Read one request's block row from MRV2 ``runner.block_tables``.

    ``_310p`` tables store already-expanded kernel ids (and expose
    ``blocks_per_kv_block``). Current main keeps manager-granularity rows, so
    expand with the same R used for ``requests[].block_ids``.
    """
    if state_idx is None or state_idx < 0:
        return []
    block_tables = getattr(runner, "block_tables", None)
    if block_tables is None:
        return []
    try:
        # 310P owns expanded rows on CPU. Other MRV2 tables may only expose a device row.
        cpu_tables = getattr(block_tables, "block_tables_cpu", None)
        if cpu_tables is not None:
            count = int(block_tables.num_blocks_np[kv_cache_group, state_idx])
            row = cpu_tables[kv_cache_group][state_idx, :count]
        else:
            count = int(block_tables.num_blocks.np[kv_cache_group, state_idx])
            if count <= 0:
                return []
            entry = block_tables.block_tables[kv_cache_group]
            host = getattr(entry, "np", None)
            row = host[state_idx, :count] if host is not None else entry.gpu[state_idx, :count].cpu()
        ids = [int(x) for x in row.tolist()]
    except Exception:
        return []
    # Attribute present ⇒ table already kernel-expanded (_310p / older paths).
    if getattr(block_tables, "blocks_per_kv_block", None) is not None:
        return manager_ids_from_pages(runner, ids, kv_cache_group) if manager_ids else ids
    if manager_ids:
        return ids
    ratio, _unknown = _blocks_per_kv_block_for_group(runner, kv_cache_group)
    return expand_manager_block_ids(ids, ratio)


def manager_ids_from_pages(runner: Any, pages: list[int], gid: int) -> list[int]:
    ratio, _ = _blocks_per_kv_block_for_group(runner, gid)
    return [page // ratio for page in pages[::ratio]] if ratio > 1 else list(pages)


def group0_pages(runner: Any, rows: list[list[int]]) -> list[int]:
    """Keep the existing group-0 kernel-page field for reports and legacy readers."""
    if not rows or not rows[0]:
        return []
    ratio, _ = _blocks_per_kv_block_for_group(runner, 0)
    return expand_manager_block_ids(rows[0], ratio)


def request_manager_blocks(
    runner: Any, req_id: str, req_idx: int | None = None, *, group0_pages: list[int] | None = None
) -> list[list[int]]:
    """Freeze one manager row per group. A supplied group-0 row is already in kernel pages."""
    groups = getattr(getattr(runner, "kv_cache_config", None), "kv_cache_groups", None)
    group0 = (
        manager_ids_from_pages(runner, group0_pages, 0)
        if group0_pages
        else block_ids_for_request(runner, req_id, req_idx, manager_ids=True)
    )
    return [group0] + [
        block_ids_for_request(runner, req_id, req_idx, kv_cache_group=gid, manager_ids=True)
        for gid in range(1, len(groups or ()))
    ]


def request_computed_tokens(runner: Any, req_id: str) -> int | None:
    """KV-written token count at the dump boundary (runner-side authority).

    Reads ``num_computed_tokens_cpu`` from the runner's persistent request
    states — the engine-maintained count of tokens whose KV pages are
    actually written at the moment of the call. Under chunked prefill the
    scheduler caches the whole prompt up front, so this is the only value
    that distinguishes "prompt fully cached" from "prompt fully written".

    Known caveats (documented for offline consumers):

    - **Timing skew vs saved rows (≤1 wave).** Dump jobs freeze their block
      rows at trigger time, and the drain records the arm-time snapshot
      (``computed_tokens_at_arm`` on the job, read while the request is
      guaranteed present) so trigger and drain share one basis. Only jobs
      armed without a snapshot fall back to a live drain-time read; there a
      request growing between trigger and drain can make the count exceed
      what the frozen rows can prove, so consumers should compare
      ``min(expected_written_states, states_dumped)`` against
      ``pages_nonzero`` rather than ``expected_written_states`` alone.
    - **Speculative decoding is a conservative lower bound.** Draft/retract
      accounting may over- or under-count relative to physical KV; treat the
      value as approximate under MTP until verified live.
    - ``None`` means "unknown" (layout drift, hot reload, request slot
      already freed) — never interpret it as "nothing written". Finish-wave
      dumps free the slot after ``mark_finished``, which is precisely why
      the snapshot is taken at arm time rather than at drain time.
    """
    req_states = getattr(runner, "req_states", None)
    if not isinstance(getattr(req_states, "req_id_to_index", None), dict):
        return None
    idx = request_state_index(req_states, req_id)
    if idx is None:
        return None
    cpu = getattr(req_states, "num_computed_tokens_cpu", None)
    if cpu is None:
        return None
    try:
        return max(0, int(cpu[idx]))
    except Exception:
        return None


def _normalize_block_ids(raw: Any, *, kv_cache_group: int) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, tuple):
        if not raw or kv_cache_group >= len(raw):
            return []
        return [int(x) for x in raw[kv_cache_group]]
    if isinstance(raw, list):
        if not raw:
            return []
        if isinstance(raw[0], (list, tuple)):
            if kv_cache_group >= len(raw):
                return []
            return [int(x) for x in raw[kv_cache_group]]
        return [int(x) for x in raw] if kv_cache_group == 0 else []
    return []


# ---- KV cache reader ----


def _pp_start_layer(runner: Any) -> int:
    """First global transformer layer index on this PP rank (0 if unknown)."""
    roots: list[Any] = [getattr(runner, "model", None)]
    getter = getattr(runner, "get_model", None)
    if callable(getter):
        with contextlib.suppress(Exception):
            roots.append(getter())
    for root in roots:
        for obj in (root, getattr(root, "model", None) if root is not None else None):
            try:
                return int(obj.start_layer)  # type: ignore[union-attr]
            except (AttributeError, TypeError, ValueError):
                continue
    return 0


def _kv_cache_config_layer_names(runner: Any) -> list[str]:
    """Layer names in the same order ``bind_kv_cache`` appends to the list.

    Last-PP only holds a suffix of the model; these names are already global
    (e.g. ``model.layers.14.self_attn``), unlike list-index ``layer_0``.
    """
    cfg = getattr(runner, "kv_cache_config", None)
    groups = getattr(cfg, "kv_cache_groups", None) if cfg is not None else None
    if not groups:
        return []
    names: list[str] = []
    for group in groups:
        for name in getattr(group, "layer_names", None) or []:
            names.append(str(name))
    if not names:
        return []
    try:
        from vllm.v1.worker.utils import extract_layer_index

        names.sort(key=lambda n: (extract_layer_index(n), n))
    except Exception:
        names.sort()
    return names


def _layer_name_to_kv_cache_group(runner: Any) -> dict[str, int]:
    """Map logical layer name → ``kv_cache_groups`` index.

    A layer name listed in multiple groups is a config smell; the last group
    wins (previous behavior) but now warns once instead of silently dropping
    the earlier mapping.
    """
    cfg = getattr(runner, "kv_cache_config", None)
    groups = getattr(cfg, "kv_cache_groups", None) if cfg is not None else None
    if not groups:
        return {}
    out: dict[str, int] = {}
    dupes: set[str] = set()
    for gi, group in enumerate(groups):
        for name in getattr(group, "layer_names", None) or []:
            key = str(name)
            if key in out and out[key] != gi:
                dupes.add(key)
            out[key] = int(gi)
    if dupes:
        sample = ", ".join(sorted(dupes)[:3])
        logger.warning_once(
            "[runtime_guard dump_kv] layer names listed in multiple kv_cache_groups "
            "(%s%s): last group wins — check kv_cache_groups config",
            sample,
            "…" if len(dupes) > 3 else "",
        )
    return out


def _logical_layer_name(layer_name: str) -> str:
    """Strip dump part suffix ``name[i]`` back to the config layer name."""
    if layer_name.endswith("]") and "[" in layer_name:
        return layer_name[: layer_name.rfind("[")]
    return layer_name


def _layer_name_aliases(layer_name: str) -> tuple[str, ...]:
    """Aliases for multimodal / Attention wrapper naming skew.

    ``static_forward_context`` often keys ``…self_attn.attn`` while
    ``kv_cache_groups[].layer_names`` lists ``…self_attn`` (and the reverse).
    """
    logical = _logical_layer_name(layer_name)
    aliases = [logical]
    if logical.endswith(".attn"):
        aliases.append(logical[: -len(".attn")])
    else:
        aliases.append(f"{logical}.attn")
    # Preserve order, drop dupes.
    out: list[str] = []
    for name in aliases:
        if name and name not in out:
            out.append(name)
    return tuple(out)


def _names_compatible(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` refer to the same attention module path.

    Only exact and ``.attn``-wrapper alias equality counts. Free-form suffix
    matching is deliberately rejected: a draft/speculator layer such as
    ``model.layers.0.self_attn`` is a strict suffix of a target key like
    ``language_model.model.layers.0.self_attn`` and must stay distinct —
    suffix matching silently expands the wrong ``kv_cache_group``'s pages.
    """
    for x in _layer_name_aliases(a):
        for y in _layer_name_aliases(b):
            if x == y:
                return True
    return False


def _group_for_layer(layer_name: str, layer_to_group: dict[str, int]) -> int | None:
    """Return the layer's ``kv_cache_group`` index, or ``None`` if unknown.

    Distinguishes ``group 0`` from ``not in map`` so dump never silently
    reuses group-0 page lists for unresolved layers.

    Matching order: exact → ``.attn`` strip/add (covers
    ``language_model.model.layers.N.self_attn.attn`` ↔ config ``…self_attn``,
    and MTP ``mtp.N.self_attn.attn``). No suffix fallback: a draft layer that
    is a strict suffix of a target-layer key stays unresolved (surfaced by the
    aggregated unresolved warning) instead of silently mapping to the target
    group's page list.
    """
    logical = _logical_layer_name(layer_name)
    for cand in _layer_name_aliases(logical):
        if cand in layer_to_group:
            return int(layer_to_group[cand])
    return None


def _warn_underivable_blocks_per_kv(kv_cache_group: int, *, reason: str) -> None:
    logger.warning_once(
        "[runtime_guard dump_kv] group=%s blocks_per_kv_block underivable (%s); "
        "falling back to R=1 — dump pages may be wrong for compressed/C8 layouts",
        kv_cache_group,
        reason,
    )


def _derive_blocks_per_kv_block(runner: Any, kv_cache_group: int, layer_name: str | None = None) -> tuple[int, bool]:
    """Match the physical rows per manager block to the rows in a kernel page.

    Public ``AscendBlockTables`` on main no longer carries
    ``blocks_per_kv_block``; dump tensors are allocated with the *storage*
    ratio in ``attn_utils``, which differs from logical
    ``block_size // kernel_block_size`` for compressed MLA / C8 groups.

    Returns ``(ratio, expansion_unknown)``. ``expansion_unknown`` is True when
    we fall back to ``R=1`` despite evidence that expansion may be required
    (silent R=1 would reintroduce wrong-page dumps).
    """
    cfg = getattr(runner, "kv_cache_config", None)
    groups = getattr(cfg, "kv_cache_groups", None) if cfg is not None else None
    if not groups or kv_cache_group < 0 or kv_cache_group >= len(groups):
        return 1, False
    group = groups[kv_cache_group]
    spec = getattr(group, "kv_cache_spec", None)
    if layer_name is None:
        layer_name = next(iter(getattr(group, "layer_names", ()) or ()), None)
    if layer_name is not None:
        per_layer = getattr(spec, "kv_cache_specs", None)
        if per_layer:
            # Forward-context layer names may carry an ``.attn`` wrapper or a
            # dump part suffix while the spec keys use config layer names;
            # mirror ``_names_compatible`` before falling back to the group
            # spec (a heterogeneous group spec cannot answer ``num_states``).
            for cand in (layer_name, *_layer_name_aliases(layer_name)):
                if cand in per_layer:
                    spec = per_layer[cand]
                    break
    if spec is None:
        _warn_underivable_blocks_per_kv(kv_cache_group, reason="missing kv_cache_spec")
        return 1, True
    try:
        storage = int(spec.num_states)
    except Exception:
        _warn_underivable_blocks_per_kv(kv_cache_group, reason="num_states unavailable")
        return 1, True
    kbs: int | None = None
    sizes = getattr(runner, "kernel_block_sizes", None)
    if sizes is not None:
        try:
            kbs = int(sizes[kv_cache_group])
        except (IndexError, TypeError, ValueError):
            kbs = None
    # The bound attention backend may override the group's default kernel size.
    target_groups = getattr(runner, "attn_groups", None) or ()
    draft_groups = getattr(getattr(runner, "speculator", None), "attn_groups", None) or ()
    for groups in (*target_groups, *draft_groups):
        for ag in groups:
            ag_gid = getattr(ag, "kv_cache_group_id", -1)
            # Some backends leave the id explicitly None instead of absent.
            if ag_gid is None or int(ag_gid) != kv_cache_group:
                continue
            ag_names = getattr(ag, "layer_names", None) or ()
            if layer_name is not None and ag_names:
                if not any(_names_compatible(layer_name, str(n)) for n in ag_names):
                    continue
            kbs = getattr(ag, "kernel_block_size", None) or kbs
            break
        else:
            continue
        break
    if not kbs or kbs <= 0:
        # Compressed specs often have storage != logical block_size; missing
        # kernel size then makes R underivable.
        block_size = int(getattr(spec, "block_size", 0) or 0)
        if storage > 0 and block_size > 0 and storage != block_size:
            _warn_underivable_blocks_per_kv(
                kv_cache_group,
                reason="missing kernel_block_size for compressed spec",
            )
            return 1, True
        return 1, False

    def _physical_kernel_rows(raw_kbs: int) -> int | None:
        """Map a logical kernel block size to physical KV rows when available."""
        kernel_states = getattr(spec, "get_num_kernel_states", None)
        if not callable(kernel_states):
            return None
        try:
            phys = int(kernel_states(raw_kbs))
        except Exception:
            return None
        return phys if phys > 0 else None

    phys_applied = False
    if getattr(spec, "indexes_kv_by_block_stride", False):
        # Both sizes must count physical rows (compressed keys or a complete tail ring).
        phys = _physical_kernel_rows(kbs)
        if phys is None:
            _warn_underivable_blocks_per_kv(kv_cache_group, reason="missing kernel-state layout")
            return 1, True
        kbs = phys
        phys_applied = True
    if kbs <= 0 or storage <= 0:
        _warn_underivable_blocks_per_kv(
            kv_cache_group,
            reason=f"storage={storage} not divisible by kernel={kbs}",
        )
        return 1, True
    if storage % kbs:
        # Logical kernel_block_size (e.g. 128) may exceed physical num_states
        # (e.g. 64) when the stride flag is unset; still prefer physical rows.
        # Apply the mapping at most once: after the stride branch kbs is
        # already physical rows, and get_num_kernel_states is not guaranteed
        # idempotent (a 128→64→32 style layout would double-shrink R).
        if not phys_applied:
            phys = _physical_kernel_rows(kbs)
            if phys is not None and storage % phys == 0:
                return max(1, storage // phys), False
        _warn_underivable_blocks_per_kv(
            kv_cache_group,
            reason=f"storage={storage} not divisible by kernel={kbs}",
        )
        return 1, True
    return max(1, storage // kbs), False


def _blocks_per_kv_block_for_group(runner: Any, kv_cache_group: int, layer_name: str | None = None) -> tuple[int, bool]:
    """Kernel pages per manager block for ``kv_cache_group``.

    Returns ``(ratio, expansion_unknown)``.

    Prefer ``runner.block_tables.blocks_per_kv_block`` when present (_310p /
    tests):

    - **Scalar** (Python ``int``/``float`` or numpy/tensor scalar): one R
      **shared by all groups**.
    - **Sequence**: per-group ``ratios[kv_cache_group]``.
    - A scalar must not be treated as ``R=1`` via a failed subscript.

    When the attribute is missing (current main ``AscendBlockTables``), derive
    R from storage block size so dump indexing matches tensor dim0 for
    compressed / C8 groups. Underivable paths warn once and set
    ``expansion_unknown``.
    """
    block_tables = getattr(runner, "block_tables", None)
    ratios = getattr(block_tables, "blocks_per_kv_block", None) if block_tables is not None else None
    if ratios is None:
        return _derive_blocks_per_kv_block(runner, kv_cache_group, layer_name)
    # Scalar ratio shared by all groups (Python int/float; not bool).
    if isinstance(ratios, (int, float)) and not isinstance(ratios, bool):
        return max(1, int(ratios)), False
    # Numpy / tensor 0-d scalars are subscriptable but must share one R
    # (do not treat ratios[group] IndexError as missing expansion).
    if getattr(ratios, "ndim", None) == 0:
        try:
            return max(1, int(ratios)), False
        except (TypeError, ValueError):
            _warn_underivable_blocks_per_kv(
                kv_cache_group,
                reason="0-d blocks_per_kv_block not convertible to int",
            )
            return 1, True
    try:
        return max(1, int(ratios[kv_cache_group])), False
    except IndexError:
        _warn_underivable_blocks_per_kv(
            kv_cache_group,
            reason="blocks_per_kv_block index out of range",
        )
        return 1, True
    except (TypeError, ValueError):
        try:
            return max(1, int(ratios)), False
        except (TypeError, ValueError):
            _warn_underivable_blocks_per_kv(
                kv_cache_group,
                reason="blocks_per_kv_block not convertible to int",
            )
            return 1, True


def expand_manager_block_ids(block_ids: list[int], blocks_per_kv_block: int) -> list[int]:
    """Expand scheduler/manager block ids to kernel dim0 indices."""
    ratio = max(1, int(blocks_per_kv_block))
    if ratio == 1:
        return [int(b) for b in block_ids]
    out: list[int] = []
    for bid in block_ids:
        base = int(bid) * ratio
        out.extend(range(base, base + ratio))
    return out


def _list_layer_name(i: int, *, names: list[str], start_layer: int) -> str:
    if 0 <= i < len(names):
        return names[i]
    return f"layer_{start_layer + i}"


def _append_tensor_or_parts(out: list[tuple[str, torch.Tensor]], base_name: str, val: Any) -> None:
    """Append a tensor, or expand list/tuple parts as ``base_name[i]``."""
    if isinstance(val, torch.Tensor):
        out.append((base_name, val))
    elif isinstance(val, (list, tuple)):
        for i, t in enumerate(val):
            if isinstance(t, torch.Tensor):
                out.append((f"{base_name}[{i}]", t))


def _iter_kv_tensors(
    kv_caches: Any,
    *,
    list_names: list[str] | None = None,
    start_layer: int = 0,
) -> list[tuple[str, torch.Tensor]]:
    out: list[tuple[str, torch.Tensor]] = []
    if kv_caches is None:
        return out
    names = list_names or []
    if isinstance(kv_caches, dict):
        for name, val in kv_caches.items():
            _append_tensor_or_parts(out, str(name), val)
    elif isinstance(kv_caches, list):
        for i, val in enumerate(kv_caches):
            layer_name = _list_layer_name(i, names=names, start_layer=start_layer)
            _append_tensor_or_parts(out, layer_name, val)
    return out


def _block_zero_stats(block: torch.Tensor) -> tuple[int, int]:
    """``(pages_total, pages_nonzero)`` for one already-copied host block.

    Same row grouping as :func:`_page_zero_stats` so the per-block sums equal
    the full-payload counts: a block from a ``>=3``-D pool contributes
    ``block.shape[0]`` rows (one per state / token slot), a 1-D block from a
    2-D pool a single row.
    """
    if block.dim() >= 2:
        row_view = block.reshape(block.shape[0], -1)
    else:
        row_view = block.reshape(1, -1)
    zero_rows = (row_view == 0).all(dim=-1)
    return int(zero_rows.numel()), int((~zero_rows).sum())


@overload
def _slice_blocks(
    tensor: torch.Tensor,
    block_ids: list[int],
    *,
    collect_zero_stats: Literal[False] = ...,
) -> tuple[torch.Tensor, list[int]] | None: ...


@overload
def _slice_blocks(
    tensor: torch.Tensor,
    block_ids: list[int],
    *,
    collect_zero_stats: Literal[True],
) -> tuple[torch.Tensor, list[int], tuple[int, int] | None] | None: ...


def _slice_blocks(
    tensor: torch.Tensor,
    block_ids: list[int],
    *,
    collect_zero_stats: bool = False,
) -> tuple[torch.Tensor, list[int]] | tuple[torch.Tensor, list[int], tuple[int, int] | None] | None:
    """Select blocks along dim0, keeping ``[n_sel_blocks, block_size, ...]``.

    Copies each selected block to host with scalar indexing so dump never
    materializes a device-side gather via advanced indexing (``tensor[list]``).
    That gather can OOM when free HBM is tight even though the source pages
    already live in the KV pool.

    Returns ``None`` when ``block_ids`` is empty so callers refuse a full-cache
    copy (empty ids must not mean "dump everything"). Returns the payload
    together with the block ids actually used: out-of-range ids are dropped so
    metadata matches what was copied (not the caller's full request list).

    With ``collect_zero_stats=True`` the result gains a third element
    ``(pages_total, pages_nonzero)`` — exactly what :func:`_page_zero_stats`
    computes over the returned payload — counted per block as the copy
    completes so the caller never scans the whole payload a second time.
    The third element is ``None`` only when every scan attempt failed; the
    copied payload itself is unaffected.
    """
    if not block_ids:
        return None
    if tensor.ndim < 2:
        payload = tensor.detach().cpu()
        if collect_zero_stats:
            return payload, list(block_ids), _page_zero_stats(payload)
        return payload, list(block_ids)
    # Common paged layout: [num_blocks, block_size, ...]
    max_block = int(tensor.shape[0]) - 1
    valid = [int(b) for b in block_ids if 0 <= int(b) <= max_block]
    if not valid:
        return None
    # Per-block D2H into a CPU buffer. ``tensor[b]`` is a view into the existing
    # page; stacking / allocation happens on host only (avoids device gather OOM).
    # Prefer pinned + non_blocking copies then one device sync so the dump path
    # does not force a host sync per block on the inference thread.
    prototype = tensor[valid[0]]
    device_type = tensor.device.type
    on_accel = device_type in ("npu", "cuda")
    pin_memory = False
    if on_accel:
        try:
            out = torch.empty(
                (len(valid),) + tuple(prototype.shape),
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=True,
            )
            pin_memory = True
        except RuntimeError:
            out = torch.empty(
                (len(valid),) + tuple(prototype.shape),
                dtype=tensor.dtype,
                device="cpu",
            )
    else:
        out = torch.empty(
            (len(valid),) + tuple(prototype.shape),
            dtype=tensor.dtype,
            device="cpu",
        )
    pages_total = 0
    pages_nonzero = 0
    stats_failed = False
    for i, block_id in enumerate(valid):
        out[i].copy_(tensor[block_id], non_blocking=pin_memory)
        if collect_zero_stats and not pin_memory:
            # Synchronous copy: the block is on the host now — count it while
            # it is cache-hot instead of re-reading the payload afterwards.
            try:
                total, nonzero = _block_zero_stats(out[i])
            except Exception:
                stats_failed = True
            else:
                pages_total += total
                pages_nonzero += nonzero
    if pin_memory:
        # Sync the source tensor's device (not the process current device):
        # copies run on ``tensor.device``; argument-free synchronize waits on
        # whatever is current and can return before the D2H finishes.
        if device_type == "npu":
            torch.npu.synchronize(tensor.device)
        else:
            torch.cuda.synchronize(tensor.device)
        if collect_zero_stats:
            # non_blocking D2H is only readable after the sync above, so count
            # per block right here (single read pass, block-sized temporaries)
            # instead of leaving the caller a second full-payload scan.
            try:
                for i in range(len(valid)):
                    total, nonzero = _block_zero_stats(out[i])
                    pages_total += total
                    pages_nonzero += nonzero
            except Exception:
                stats_failed = True
    if collect_zero_stats:
        stats: tuple[int, int] | None = (pages_total, pages_nonzero)
        if stats_failed:
            # Degrade exactly like the up-front full-payload count; a second
            # failure surfaces as ``None`` so the caller records it instead
            # of claiming zero pages for a shard that was copied anyway.
            stats = _page_zero_stats(out)
        return out, valid, stats
    return out, valid


def _block_payload_bytes(tensor: torch.Tensor, block_ids: list[int]) -> int:
    nbytes = int(tensor.nbytes)
    if tensor.ndim < 2:
        return nbytes
    nblocks = int(tensor.shape[0])
    if nblocks <= 0:
        return 0
    valid = sum(1 for b in block_ids if 0 <= int(b) < nblocks)
    return (nbytes // nblocks) * valid


def _page_zero_stats(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Count (pages_total, pages_nonzero) for a sliced CPU payload tensor.

    ``_slice_blocks`` returns ``[n_blocks, block_size, ...]``; one *page* here
    is one row of ``block_size`` (one KV state / token slot), so the counts
    line up with the state indices used by :func:`_pool_tokens_per_state`.
    Degrades to a single page for exotic 0/1/2-D pools.

    Returns ``None`` when the content cannot be scanned at all. Callers must
    record that as a ``content_check`` error: answering ``(0, 0)`` would
    claim "nothing written" about a shard that was saved regardless.
    """
    try:
        if tensor.dim() >= 3:
            row_view = tensor.reshape(tensor.shape[0] * tensor.shape[1], -1)
        elif tensor.dim() == 2:
            row_view = tensor
        else:
            row_view = tensor.reshape(1, -1)
        zero_rows = (row_view == 0).all(dim=-1)
        return int(zero_rows.numel()), int((~zero_rows).sum())
    except Exception:
        try:
            all_zero = bool((tensor == 0).all())
            return 1, 0 if all_zero else 1
        except Exception:
            return None


def _payload_state_count(tensor: torch.Tensor) -> int:
    """States (rows) in a sliced payload, from shape alone.

    Mirrors the row grouping of :func:`_page_zero_stats` without reading the
    content, so ``write_plan.states_dumped`` stays truthful even when the
    zero scan fails — the shard was still written to disk.
    """
    if tensor.dim() >= 3:
        return int(tensor.shape[0]) * int(tensor.shape[1])
    if tensor.dim() == 2:
        return int(tensor.shape[0])
    return 1


def _pool_tokens_per_state(runner: Any, kv_cache_group: int, layer_name: str | None = None) -> int | None:
    """Tokens one state (row) of this pool covers, from the kv cache spec.

    Dense pools answer 1; compressed pools answer their compression ratio
    (e.g. 128 for DeepSeek-V4 heavily-compressed ``…self_attn.attn``).
    ``None`` when no token→state boundary can be established — callers must
    treat the write-plan as unknown then, never as "written".

    Follows upstream ``KVCacheSpec.tokens_per_state`` semantics:

    - Positive ``int``: tokens sharing one state — the compression ratio.
    - ``Fraction`` with denominator 1: an integral ratio (``Fraction(2, 1)``
      is 2). A real fraction (denominator > 1, e.g. Whisper block pooling
      ``Fraction(1, N)``) means several states per token:
      ``computed_tokens // tokens_per_state`` has no integral meaning, so
      the plan is unknown instead of ``int()``-truncated to a wrong value.
    - Non-positive (upstream base-class default ``-1``): "the states do
      not follow the tokens of a block" (e.g. Mamba). Unknown — deriving
      ``block_size // num_states`` would mislabel such pools as dense.
    - Attribute missing (specs predating the field): fall back to block
      geometry, ``block_size`` tokens / ``num_states`` rows per block.
    """
    cfg = getattr(runner, "kv_cache_config", None)
    groups = getattr(cfg, "kv_cache_groups", None) if cfg is not None else None
    if not groups or kv_cache_group < 0 or kv_cache_group >= len(groups):
        return None
    group = groups[kv_cache_group]
    spec = getattr(group, "kv_cache_spec", None)
    if layer_name is not None:
        spec = getattr(spec, "kv_cache_specs", {}).get(layer_name, spec)
    if spec is None:
        return None
    tokens_per_state = getattr(spec, "tokens_per_state", None)
    if tokens_per_state is None:
        # Spec without an explicit ratio: derive block tokens / rows per block.
        try:
            block_size = int(getattr(spec, "block_size", 0) or 0)
            num_states = int(getattr(spec, "num_states", 0) or 0)
        except (TypeError, ValueError):
            return None
        if block_size > 0 and num_states > 0 and block_size % num_states == 0:
            return max(1, block_size // num_states)
        return None
    if isinstance(tokens_per_state, Fraction):
        if tokens_per_state.denominator != 1 or tokens_per_state <= 0:
            return None
        return tokens_per_state.numerator
    try:
        val = int(tokens_per_state)
    except (TypeError, ValueError):
        return None
    # Explicit non-positive ratio: states do not follow block tokens.
    return val if val > 0 else None


@dataclass
class KvDumpSnapshot:
    """CPU-side KV payload ready for async ``torch.save``."""

    path: Path
    payload: dict[str, Any]


class KvCacheReader:
    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def _kv_sources(self) -> list[tuple[str, Any]]:
        """Use bound layer caches and fill missing layers from the runner's named caches."""
        runner = self._runner
        ctx = None
        try:
            cfg = getattr(runner, "compilation_config", None)
            ctx = getattr(cfg, "static_forward_context", None) if cfg is not None else None
        except Exception:
            ctx = None
        rebuilt: dict[str, Any] = {}
        if isinstance(ctx, dict) and ctx:
            for layer_name, module in ctx.items():
                kv = getattr(module, "kv_cache", None)
                if kv is None:
                    continue
                # Some bindings store a list of virtual-engine caches; take [0].
                if isinstance(kv, list) and kv and not isinstance(kv[0], torch.Tensor):
                    # list of tuples / tensors per VE
                    kv = kv[0]
                elif isinstance(kv, list) and kv and isinstance(kv[0], torch.Tensor):
                    kv = tuple(kv) if len(kv) > 1 else kv[0]
                parts = kv if isinstance(kv, (list, tuple)) else (kv,)
                if any(isinstance(t, torch.Tensor) and t.numel() for t in parts):
                    rebuilt[str(layer_name)] = kv
        kv = getattr(runner, "kv_caches", None)
        by_layer = getattr(runner, "kv_caches_by_layer", None)
        sources = [("static_forward_context", rebuilt)] if rebuilt else []
        seen = set(rebuilt)
        for source, registry in (("kv_caches_by_layer", by_layer), ("kv_caches", kv)):
            if isinstance(registry, dict):
                missing = {name: cache for name, cache in registry.items() if name not in seen and cache is not None}
                if missing:
                    sources.append((source, missing))
                    seen.update(missing)
        if sources:
            if rebuilt and not isinstance(by_layer, dict) and isinstance(kv, list) and kv and len(kv) != len(seen):
                # Flattening can produce several entries per layer. Their positions
                # cannot safely identify any additional draft layers.
                logger.warning_once(
                    "[runtime_guard dump_kv] static_forward_context has %s layers with kv_cache; "
                    "%s named layers in total, runner.kv_caches has %s flat entries; using named layers",
                    len(rebuilt),
                    len(seen),
                    len(kv),
                )
            return sources
        if isinstance(kv, list) and kv:
            return [("kv_caches", kv)]
        return []

    def _list_layer_meta(self) -> tuple[list[str], int]:
        return (
            _kv_cache_config_layer_names(self._runner),
            _pp_start_layer(self._runner),
        )

    def _request_tensors(self, rows: list[list[int]]) -> Iterator[tuple[str, str, torch.Tensor, int, list[int], bool]]:
        """Resolve physical pages for each bound tensor from the frozen manager rows."""
        names, start = self._list_layer_meta()
        layer_to_group = _layer_name_to_kv_cache_group(self._runner)
        pages: dict[tuple[int, int], list[int]] = {}
        unresolved_sample: str | None = None
        unresolved_count = 0
        for source, caches in self._kv_sources():
            for layer, tensor in _iter_kv_tensors(caches, list_names=names, start_layer=start):
                gid = _group_for_layer(layer, layer_to_group)
                if gid is None:
                    unresolved_count += 1
                    if unresolved_sample is None:
                        unresolved_sample = layer
                    continue
                if gid >= len(rows) or not rows[gid]:
                    logger.warning_once(
                        "[runtime_guard dump_kv] skip layer=%s: no saved blocks for group %s", layer, gid
                    )
                    continue
                ratio, unknown = _blocks_per_kv_block_for_group(self._runner, gid, _logical_layer_name(layer))
                key = (gid, ratio)
                if key not in pages:
                    pages[key] = expand_manager_block_ids(rows[gid], ratio)
                yield source, layer, tensor, gid, pages[key], unknown
        if unresolved_sample is not None:
            logger.warning_once(
                "[runtime_guard dump_kv] kv_cache_group unresolved for %s layer(s) "
                "(sample=%s; layer→group map size=%s) — check multimodal/MTP name skew",
                unresolved_count,
                unresolved_sample,
                len(layer_to_group),
            )

    def estimate_dump_bytes(self, *, manager_block_ids_by_group: list[list[int]]) -> int:
        """Count the same tensor pages that the reader will copy, without D2H."""
        return sum(
            _block_payload_bytes(tensor, ids)
            for _, _, tensor, _, ids, _ in self._request_tensors(manager_block_ids_by_group)
        )

    def iter_request_snapshots(
        self,
        *,
        req_id: str,
        manager_block_ids_by_group: list[list[int]],
        out_dir: Path,
        computed_tokens_at_dump: int | None = None,
    ) -> Iterator[KvDumpSnapshot]:
        """Copy this request's frozen manager blocks using each layer's physical layout.

        The dump slice is exactly the caller-supplied
        ``manager_block_ids_by_group`` (the job's trigger-time frozen rows, or
        their validated prefix); ``states_dumped`` records the sliced extent
        so offline consumers can compare
        ``min(expected_written_states, states_dumped)`` with ``pages_nonzero``.

        Each shard payload additionally records write provenance so offline
        consumers can classify zero pages:

        - ``content_check``: ``pages_total`` / ``pages_nonzero`` over the
          dumped states (heuristic — non-zero pages may also hold stale data
          from earlier users of a recycled block). If the scan itself fails,
          both counts are ``None`` and ``error`` records the failure — the
          shard is still saved, so the counts must never degrade to 0.
        - ``write_plan``: pool geometry (``tokens_per_state``) plus
          ``computed_tokens_at_dump`` — the runner-side KV-written token
          count, preferably the arm-time snapshot (``computed_tokens_at_arm``
          on the job; see ``request_computed_tokens`` for the fallback and
          spec-decode caveats) — and the resulting
          ``expected_written_states`` (authoritative — derived from the kv
          cache spec, not from tensor content). ``states_dumped`` is derived
          from the payload shape, independent of the content scan.
          Compressed pools only gain a
          state every ``tokens_per_state`` tokens, so a dump early in a
          request's life legitimately reads all-zero pages (issue #24607:
          DeepSeek-V4 C128 ``…self_attn.attn`` with a 128-token ratio).
          Under chunked prefill the prompt is fully cached long before it is
          fully written, so this boundary count — not the prompt length — is
          the right basis. Pages beyond the first
          ``expected_written_states`` are allocated-but-not-yet-written;
          zero pages *within* that prefix are the anomaly worth
          investigating. ``None`` (progress unavailable) keeps the plan
          unknown rather than guessing.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        produced = False
        # Record which shard produced the dump so cross-rank comparisons can
        # stitch TP heads / PP layers / CP token interleaves.
        try:
            tp_rank = runner_tp_rank(self._runner)
        except Exception:
            tp_rank = 0
        rank_tag = dump_rank_tag(self._runner)
        pp_rank = runner_pp_rank(self._runner)
        pcp_rank = runner_pcp_rank(self._runner)
        dcp_rank = runner_dcp_rank(self._runner)
        for src_name, layer_name, tensor, gid, ids, expansion_unknown in self._request_tensors(
            manager_block_ids_by_group
        ):
            num_kv_heads = int(tensor.shape[-2]) if tensor.dim() >= 3 else None
            sliced = _slice_blocks(tensor, ids, collect_zero_stats=True)
            if sliced is None:
                logger.warning(
                    "[runtime_guard dump_kv] skip layer=%s req_id=%s: no valid blocks in %s",
                    layer_name,
                    req_id,
                    ids,
                )
                continue
            payload_tensor, used_ids, stats = sliced
            safe_layer = layer_name.replace("/", "_")
            path = out_dir / f"{req_id}_{safe_layer}_req.pt"
            produced = True
            tokens_per_state = _pool_tokens_per_state(self._runner, gid, _logical_layer_name(layer_name))
            expected_written_states: int | None
            if tokens_per_state is not None and computed_tokens_at_dump is not None:
                expected_written_states = computed_tokens_at_dump // tokens_per_state
            else:
                expected_written_states = None
            if stats is None:
                # The shard below is saved regardless; only its content scan
                # failed. Record the failure instead of ``(0, 0)``, which an
                # offline consumer would misread as "nothing written".
                content_check: dict[str, Any] = {
                    "pages_total": None,
                    "pages_nonzero": None,
                    "error": "zero_scan_failed",
                }
            else:
                content_check = {"pages_total": stats[0], "pages_nonzero": stats[1]}
            payload: dict[str, Any] = {
                "req_id": req_id,
                "block_ids": used_ids,
                "layer": layer_name,
                "kv_cache_group": int(gid),
                "source": src_name,
                "rank_tag": rank_tag,
                "tp_rank": tp_rank,
                "pp_rank": pp_rank,
                "pcp_rank": pcp_rank,
                "dcp_rank": dcp_rank,
                "num_kv_heads": num_kv_heads,
                "tensor": payload_tensor,
                "content_check": content_check,
                "write_plan": {
                    "tokens_per_state": tokens_per_state,
                    "computed_tokens_at_dump": computed_tokens_at_dump,
                    "expected_written_states": expected_written_states,
                    # Shape-derived, independent of the content scan: the
                    # sliced extent is a fact about the saved shard even
                    # when the zero scan failed.
                    "states_dumped": _payload_state_count(payload_tensor),
                },
            }
            if expansion_unknown:
                payload["expansion"] = "unknown"
            yield KvDumpSnapshot(
                path=path,
                payload=payload,
            )
        if not produced:
            logger.warning("[runtime_guard dump_kv] no matching KV pages for req_id=%s", req_id)

    def snapshot_request_blocks(
        self,
        *,
        req_id: str,
        block_ids: list[int],
        out_dir: Path,
    ) -> list[KvDumpSnapshot]:
        """Sync D2H of KV for one request. Does not write files."""
        return list(
            self.iter_request_snapshots(
                req_id=req_id,
                manager_block_ids_by_group=request_manager_blocks(self._runner, req_id, group0_pages=block_ids),
                out_dir=out_dir,
            )
        )

    @staticmethod
    def write_snapshots(snapshots: list[KvDumpSnapshot]) -> list[str]:
        """Async-safe: write previously snapshotted CPU tensors to disk."""
        written: list[str] = []
        for snap in snapshots:
            try:
                snap.path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(snap.payload, snap.path)
                written.append(str(snap.path))
            except Exception as exc:
                logger.exception(
                    "[runtime_guard dump_kv] torch.save failed path=%s",
                    snap.path,
                )
                payload = snap.payload if isinstance(snap.payload, dict) else {}
                dump_root = payload.get("dump_root")
                req_id = str(payload.get("req_id") or "")
                if dump_root and req_id:
                    write_kv_dump_skipped(
                        dump_root,
                        req_id=req_id,
                        incident_type=str(payload.get("incident_type") or "unknown"),
                        reason="torch_save_failed",
                        stage="drain",
                        rank_tag=str(payload.get("rank_tag") or ""),
                        wave=parse_dump_arm_wave(payload.get("dump_arm_wave")),
                        detail={
                            "error": f"{type(exc).__name__}: {exc}",
                            "path": str(snap.path),
                            "layer": payload.get("layer"),
                        },
                    )
        if written:
            req_id = str(snapshots[0].payload.get("req_id") or "")
            logger.info(
                "[runtime_guard dump_kv] wrote req_id=%s pt_files=%d dir=%s",
                req_id,
                len(written),
                snapshots[0].path.parent,
            )
        return written
