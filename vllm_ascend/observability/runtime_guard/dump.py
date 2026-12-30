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
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.paths import kv_dump_snapshot_filename, kv_dump_wave_dir
from vllm_ascend.observability.runtime_guard.paths import kv_dump_wave_dirname as kv_dump_wave_dirname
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


def kv_dump_skipped_path(
    dump_root: str | Path,
    *,
    incident_type: str | None,
    req_id: str | None,
    wave: int | None = None,
    rank_tag: str = "",
) -> Path:
    """Path of the ``dump_skipped.json`` that ``write_kv_dump_skipped`` writes."""
    return (
        kv_dump_wave_dir(dump_root, incident_type=incident_type, req_id=req_id, wave=wave, rank_tag=rank_tag)
        / "dump_skipped.json"
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    """Best-effort read of a JSON object file; ``{}`` when it is missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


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
    ``dump_skipped`` means incomplete / failed — ``request_info`` or earlier
    successful ``.pt`` shards may already exist beside it. A mid-write
    ``torch.save`` failure never leaves a truncated final ``.pt`` (writes go
    through a sibling ``.pt.part`` then ``os.replace``). This helper rewrites
    the whole file, so a marker that accumulates over several writes
    (``torch_save_failed``) merges the content already on disk before calling.
    """
    if not req_id:
        return None
    path = kv_dump_skipped_path(dump_root, incident_type=incident_type, req_id=req_id, wave=wave, rank_tag=rank_tag)
    out_dir = path.parent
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

    out_dir = kv_dump_wave_dir(dump_root, incident_type=incident_type, req_id=req_id, wave=wave)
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


def _slice_blocks(tensor: torch.Tensor, block_ids: list[int]) -> tuple[torch.Tensor, list[int]] | None:
    """Select blocks along dim0, keeping ``[n_sel_blocks, block_size, ...]``.

    Copies each selected block to host with scalar indexing so dump never
    materializes a device-side gather via advanced indexing (``tensor[list]``).
    That gather can OOM when free HBM is tight even though the source pages
    already live in the KV pool.

    Returns ``None`` when ``block_ids`` is empty so callers refuse a full-cache
    copy (empty ids must not mean "dump everything"). Returns the payload
    together with the block ids actually used: out-of-range ids are dropped so
    metadata matches what was copied (not the caller's full request list).
    """
    if not block_ids:
        return None
    if tensor.ndim < 2:
        return tensor.detach().cpu(), list(block_ids)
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
    for i, block_id in enumerate(valid):
        out[i].copy_(tensor[block_id], non_blocking=pin_memory)
    if pin_memory:
        # Sync the source tensor's device (not the process current device):
        # copies run on ``tensor.device``; argument-free synchronize waits on
        # whatever is current and can return before the D2H finishes.
        if device_type == "npu":
            torch.npu.synchronize(tensor.device)
        else:
            torch.cuda.synchronize(tensor.device)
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


@dataclass
class KvDumpSnapshot:
    """CPU-side KV payload ready for async ``torch.save``."""

    path: Path
    payload: dict[str, Any]


@dataclass
class _ShardSaveFailure:
    """One shard whose ``torch.save`` failed in ``KvCacheReader.write_snapshots``."""

    # Final ``.pt`` that was not produced.
    path: Path
    error: str
    layer: Any
    # A ``.pt.part`` had been written before the save failed.
    partial_existed: bool
    # ``.pt.part`` that is still on disk, or ``None`` when nothing is left.
    leftover: Path | None
    remove_error: str | None
    # ``write_kv_dump_skipped`` arguments that address the dump's skip marker.
    marker: tuple[str, str, str, str, int | None]


def _remove_partial(part_path: Path) -> tuple[bool, Path | None, str | None]:
    """Remove the ``.pt.part`` a failed save leaves behind.

    Returns ``(partial_existed, leftover, remove_error)``. The removal exists
    for the disk-full case: it gives back the space of the failed write, so the
    skip marker written next (same filesystem; the default dump root is under
    the report directory) and later reports still fit.

    It only ever names the ``.pt.part`` of this very save: ``torch.save`` opens
    that path with truncation and every save of a process runs on its single
    action worker, so the file holds nothing but this save's bytes.

    ``FileNotFoundError`` means the save failed before the temp file was
    created, which keeps "nothing was written" apart from "a partial file was
    removed" in the marker.
    """
    try:
        part_path.unlink()
    except FileNotFoundError:
        return False, None, None
    except OSError as exc:
        logger.warning("[runtime_guard dump_kv] could not remove partial shard path=%s: %s", part_path, exc)
        return True, part_path, f"{type(exc).__name__}: {exc}"
    return True, None, None


def _torch_save_failed_detail(failed: list[_ShardSaveFailure]) -> dict[str, Any]:
    """``detail`` of a ``torch_save_failed`` marker: the aggregate of ``failed``."""
    first, last = failed[0], failed[-1]
    # Name every leftover so an operator knows what to delete.
    leftover_paths: list[str] = []
    remove_error: str | None = None
    for failure in failed:
        if failure.leftover is not None:
            leftover_paths.append(str(failure.leftover))
            remove_error = remove_error or failure.remove_error
    detail: dict[str, Any] = {
        # The first failure stays the headline, with the keys a single-shard
        # reader expects; ``last_error`` is the newest.
        "error": first.error,
        "path": str(first.path),
        "layer": first.layer,
        "last_error": last.error,
        "failed_shards": len(failed),
        "failed_paths": [str(failure.path) for failure in failed],
        # Distinguishes "a half-written file was removed" from "the save
        # failed before a temp file existed".
        "partial_existed": any(failure.partial_existed for failure in failed),
        # True when no partial file is left, including when none was written.
        "partial_removed": not leftover_paths,
    }
    if leftover_paths:
        detail["partial_paths"] = leftover_paths
        detail["partial_remove_error"] = remove_error
    return detail


def _merge_torch_save_failed_detail(earlier: dict[str, Any], later: dict[str, Any]) -> dict[str, Any]:
    """Fold the failures of a later flush into the marker an earlier flush wrote.

    Shards are keyed by their final ``.pt`` path. A later flush that saved the
    same shard again replaces what was recorded for it (that attempt
    overwrote its ``.pt.part``, so an earlier leftover may be gone), while
    shards of other flushes keep their record.
    """
    merged = dict(later)
    for key in ("error", "path", "layer"):
        merged[key] = earlier[key]
    saved_again = set(later["failed_paths"])
    merged["failed_paths"] = [*[p for p in earlier["failed_paths"] if p not in saved_again], *later["failed_paths"]]
    merged["failed_shards"] = len(merged["failed_paths"])
    merged["partial_existed"] = bool(earlier["partial_existed"]) or bool(later["partial_existed"])
    kept_leftovers = [p for p in earlier.get("partial_paths", []) if str(Path(p).with_suffix("")) not in saved_again]
    # Clean only when no shard left a partial file behind.
    merged["partial_removed"] = not kept_leftovers and bool(later["partial_removed"])
    leftovers = [*kept_leftovers, *later.get("partial_paths", [])]
    for key in ("partial_paths", "partial_remove_error"):
        merged.pop(key, None)
    if leftovers:
        merged["partial_paths"] = leftovers
        # Why the first leftover that is still reported could not be removed.
        merged["partial_remove_error"] = (
            earlier.get("partial_remove_error") if kept_leftovers else later.get("partial_remove_error")
        )
    return merged


def _record_torch_save_failures(failed: list[_ShardSaveFailure]) -> None:
    """Write one ``torch_save_failed`` skip marker per dump for all of ``failed``.

    A dump whose shard batch was split into several flushes (full action queue)
    gets here once per flush. Each flush folds its failures into the marker the
    earlier flushes left on disk, so the last flush can neither hide a leftover
    nor shrink the failure count.
    """
    markers: dict[tuple[str, str, str, str, int | None], list[_ShardSaveFailure]] = {}
    for failure in failed:
        markers.setdefault(failure.marker, []).append(failure)
    for (dump_root, req_id, incident_type, rank_tag, wave), group in markers.items():
        detail = _torch_save_failed_detail(group)
        earlier = _read_json_object(
            kv_dump_skipped_path(dump_root, incident_type=incident_type, req_id=req_id, wave=wave, rank_tag=rank_tag)
        )
        earlier_detail = earlier.get("detail")
        if (
            # An earlier flush of this dump left an aggregated marker behind.
            earlier.get("reason") == "torch_save_failed"
            and isinstance(earlier_detail, dict)
            and isinstance(earlier_detail.get("failed_shards"), int)
        ):
            detail = _merge_torch_save_failed_detail(earlier_detail, detail)
        write_kv_dump_skipped(
            dump_root,
            req_id=req_id,
            incident_type=incident_type,
            reason="torch_save_failed",
            stage="drain",
            rank_tag=rank_tag,
            wave=wave,
            detail=detail,
        )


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
    ) -> Iterator[KvDumpSnapshot]:
        """Copy this request's frozen manager blocks using each layer's physical layout."""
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
            sliced = _slice_blocks(tensor, ids)
            if sliced is None:
                logger.warning(
                    "[runtime_guard dump_kv] skip layer=%s req_id=%s: no valid blocks in %s",
                    layer_name,
                    req_id,
                    ids,
                )
                continue
            payload_tensor, used_ids = sliced
            path = out_dir / kv_dump_snapshot_filename(req_id=req_id, layer_name=layer_name)
            produced = True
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
        """Async-safe: write previously snapshotted CPU tensors to disk.

        Each shard is written to a sibling ``*.pt.part`` and then ``os.replace``-d
        onto the final ``.pt`` path. The rename stays inside the shard directory,
        so a reader sees the final ``.pt`` appear in one step and never
        half-written. "Atomic" here means visibility only: nothing is ``fsync``-ed,
        so a power loss can still lose the shard, and a process that dies between
        ``torch.save`` and the rename leaves a ``*.pt.part`` behind. ``*.pt``
        globs never match it; a ``*`` glob must skip the suffix.

        A mid-write failure (ENOSPC, I/O error) therefore never leaves a
        truncated final ``.pt`` next to ``dump_skipped.json`` for offline globs
        to pick up. The ``.pt.part`` of a failed save is removed again, and
        one ``torch_save_failed`` skip marker per dump reports every failed
        shard and any partial file that could not be removed.
        """
        written: list[str] = []
        failed: list[_ShardSaveFailure] = []
        for snap in snapshots:
            # ``.pt.part`` keeps the original suffix visible to operators.
            part_path = snap.path.with_suffix(snap.path.suffix + ".part")
            try:
                snap.path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(snap.payload, part_path)
                os.replace(part_path, snap.path)
                written.append(str(snap.path))
            except Exception as exc:
                logger.exception(
                    "[runtime_guard dump_kv] torch.save failed path=%s",
                    snap.path,
                )
                partial_existed, leftover, remove_error = _remove_partial(part_path)
                payload = snap.payload if isinstance(snap.payload, dict) else {}
                dump_root = payload.get("dump_root")
                req_id = str(payload.get("req_id") or "")
                if dump_root and req_id:
                    failed.append(
                        _ShardSaveFailure(
                            path=snap.path,
                            error=f"{type(exc).__name__}: {exc}",
                            layer=payload.get("layer"),
                            partial_existed=partial_existed,
                            leftover=leftover,
                            remove_error=remove_error,
                            marker=(
                                str(dump_root),
                                req_id,
                                str(payload.get("incident_type") or "unknown"),
                                str(payload.get("rank_tag") or ""),
                                parse_dump_arm_wave(payload.get("dump_arm_wave")),
                            ),
                        )
                    )
        if failed:
            # One marker per dump after the loop, merged with earlier flushes.
            _record_torch_save_failures(failed)
        if written:
            req_id = str(snapshots[0].payload.get("req_id") or "")
            logger.info(
                "[runtime_guard dump_kv] wrote req_id=%s pt_files=%d dir=%s",
                req_id,
                len(written),
                snapshots[0].path.parent,
            )
        return written
