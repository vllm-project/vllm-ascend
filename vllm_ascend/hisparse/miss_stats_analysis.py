# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline-only sums and ratios for raw Hy4 HiSparse swap snapshots.

No accelerator imports. The denominator requires Hy4's full valid TopK prefix
contract. Private DFly query KV never enters the residency resolver.
Short/partial TopK yields counts with an unavailable ratio, never a fabricated 0.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _references(info: dict[str, Any], tail: list[int], ordinal: int) -> int | None:
    if not tail or len(tail) != info["tail_stop"] - info["tail_start"]:
        raise ValueError("Missing TopK boundary metadata")
    if info.get("history_only", False):
        if info["role"] != "draft" or len(tail) != 2 or tail[1] != -1:
            raise ValueError("Unexpected private DFly history boundary")
        return info["reference_prefix"] if tail[0] >= 0 else None
    if tail[0] < 0:
        return None
    if info["role"] == "main":
        return info["reference_prefix"]
    # Legacy captures included local KV. The recorded window covers
    # its last history entry, every possible causal query KV, and a sentinel.
    width = info["tail_stop"] - info["reference_prefix"] - 1
    if width < 1 or tail[-1] != -1:
        raise ValueError("Invalid DFly padding boundary")
    extra = tail[1:-1]
    if any((value >= 0) != (i <= ordinal) for i, value in enumerate(extra)) or ordinal >= width:
        raise ValueError("Unexpected DFly causal suffix")
    return info["reference_prefix"] + ordinal + 1


def summarize_rank(
    manifest: dict[str, Any], records: list[dict[str, Any]], decode_requests: int | None
) -> dict[str, Any]:
    """Validate raw records, then select actual Decode concurrency and aggregate.

    Native request-union misses can be distributed across query rows, so swap
    count bounds are checked at request/call scope rather than against each
    row's smaller DFly suffix. A group is counted once per real native call.
    """
    if manifest["schema_version"] != 1 or manifest["capture_mode"] != "raw_native_copies_eager":
        raise ValueError("Unsupported miss snapshot schema")
    if manifest["problems"] or manifest["dropped_calls"]:
        raise ValueError("Collection contains failed steps, changed bindings or dropped calls")
    if len(records) != manifest["raw_records"]:
        raise ValueError("Raw record count does not match manifest")
    groups = {g["name"]: g for g in manifest["groups"]}
    if len(groups) != len(manifest["groups"]) or not groups or not any(g["role"] == "main" for g in groups.values()):
        raise ValueError("Missing or duplicate resolver groups")
    if any(g["role"] not in ("main", "draft") for g in groups.values()):
        raise ValueError("Unknown group role")
    steps = {step["step"]: step for step in manifest["steps"]}
    if len(steps) != len(manifest["steps"]) or sorted(steps) != list(range(len(steps))):
        raise ValueError("Missing or duplicate step metadata")
    selected = {}
    for step_id, step in steps.items():
        ids, tokens, prefill = step["request_ids"], step["scheduled_tokens"], step["is_prefill"]
        if not len(ids) == len(tokens) == len(prefill) or len(set(ids)) != len(ids) or not step["complete"]:
            raise ValueError("Invalid or incomplete batch metadata")
        decode_ids = {req for req, count, is_prefill in zip(ids, tokens, prefill) if count > 0 and not is_prefill}
        if decode_ids and (decode_requests is None or len(decode_ids) == decode_requests):
            selected[step_id] = decode_ids
    coverage: dict[tuple[int, str], set[str]] = defaultdict(set)
    next_call: Counter[str] = Counter()
    by_role: dict[str, dict[str, Any]] = {
        role: {"swap_count": 0, "topk_references": 0, "query_rows": 0, "partial_topk_query_rows": 0}
        for role in ("main", "draft")
    }
    partial_rows = 0
    for record in records:
        name, step_id = record["group"], record["step"]
        if name not in groups or step_id not in steps or record["call"] != next_call[name]:
            raise ValueError("Unknown group/step or noncontiguous native call sequence")
        next_call[name] += 1
        info, step = groups[name], steps[step_id]
        if info["role"] == "draft" and not step["draft_expected"]:
            raise ValueError("Draft resolver call on a step marked as skipped draft")
        rows = record["row_count"]
        columns = ("swap_counts", "request_slots", "native_errors", "topk_tail")
        if (
            not 0 <= rows <= info["rows_capacity"]
            or record["num_valid_rows"] < 0
            or any(len(record[key]) != rows for key in columns)
        ):
            raise ValueError("Invalid raw row geometry")
        per_request: dict[int, dict[str, Any]] = defaultdict(lambda: {"swaps": 0, "refs": 0, "rows": 0, "partial": 0})
        for row in range(min(rows, record["num_valid_rows"])):
            slot = record["request_slots"][row]
            if not 0 <= slot < len(step["request_ids"]):
                raise ValueError("Raw query maps outside the actual batch")
            if step["is_prefill"][slot] or step["scheduled_tokens"][slot] <= 0:
                continue
            # The native resolver writes diagnostics on union leaders only.
            leader = row == 0 or record["request_slots"][row - 1] != slot
            if leader and record["native_errors"][row] != 0:
                raise ValueError("Native resolver reported an error")
            swaps = record["swap_counts"][row]
            if not 0 <= swaps <= info["topk_width"]:
                raise ValueError("Invalid native swap count")
            item = per_request[slot]
            references = _references(info, record["topk_tail"][row], item["rows"])
            item["swaps"] += swaps
            item["refs"] += references or 0
            item["partial"] += references is None
            item["rows"] += 1
        for slot, item in per_request.items():
            if not item["partial"] and item["swaps"] > item["refs"]:
                raise ValueError("Native union swaps exceed request TopK references")
            if step_id not in selected:
                continue
            req = step["request_ids"][slot]
            coverage[step_id, req].add(name)
            dest = by_role[info["role"]]
            dest["swap_count"] += item["swaps"]
            dest["topk_references"] += item["refs"]
            dest["query_rows"] += item["rows"]
            dest["partial_topk_query_rows"] += item["partial"]
            partial_rows += item["partial"]
    for step_id, ids in selected.items():
        expected = {name for name, info in groups.items() if info["role"] == "main" or steps[step_id]["draft_expected"]}
        for req in ids:
            if coverage[step_id, req] != expected:
                raise ValueError("Selected Decode request has incomplete resolver-group coverage")
    swaps = sum(x["swap_count"] for x in by_role.values())
    refs = sum(x["topk_references"] for x in by_role.values())
    available = bool(selected) and partial_rows == 0 and refs > 0
    for item in by_role.values():
        if item["partial_topk_query_rows"]:
            item["topk_references"] = None
    return {
        "status": "complete" if available else "partial_topk" if partial_rows else "no_samples",
        "selected_steps": len(selected),
        "swap_count": swaps,
        "topk_references": refs if partial_rows == 0 else None,
        "host_swap_in_ratio": swaps / refs if available else None,
        "partial_topk_query_rows": partial_rows,
        "by_role": by_role,
    }


def analyze(paths: list[Path], decode_requests: int | None = None, tp_rank: int | None = 0) -> dict[str, Any]:
    if decode_requests is not None and decode_requests <= 0:
        raise ValueError("decode_requests must be positive")
    manifests = []
    summaries = []
    for path in paths:
        manifest = json.loads(path.read_text())
        raw_name = manifest["raw_file"]
        if Path(raw_name).name != raw_name:
            raise ValueError("Raw file must be in the manifest directory")
        records = [json.loads(line) for line in path.with_name(raw_name).read_text().splitlines() if line]
        summaries.append(summarize_rank(manifest, records, decode_requests))
        manifests.append(manifest)
    if not manifests:
        raise ValueError("No miss manifests supplied")
    first = manifests[0]
    ranks = {m["tp_rank"] for m in manifests}
    if len(ranks) != len(manifests) or ranks != set(range(first["tp_size"])):
        raise ValueError("Supply exactly one export for every TP rank")
    for manifest in manifests:
        if manifest["dp_rank"] != 0 or manifest["rank"] != manifest["tp_rank"]:
            raise ValueError("Unexpected DP/TP worker identity")
        for key in ("collection_id", "tp_size", "dp_rank", "model", "load_format", "steps", "groups"):
            if manifest[key] != first[key]:
                raise ValueError(f"TP exports disagree on {key}")
    if tp_rank is not None and tp_rank not in ranks:
        raise ValueError("Selected TP rank is missing")
    chosen = [s for m, s in zip(manifests, summaries) if tp_rank is None or m["tp_rank"] == tp_rank]
    swaps = sum(s["swap_count"] for s in chosen)
    refs = None if any(s["topk_references"] is None for s in chosen) else sum(s["topk_references"] for s in chosen)
    available = all(s["status"] == "complete" for s in chosen)
    return {
        "collection_id": first["collection_id"],
        "load_format": first["load_format"],
        "scope": "representative_tp_rank" if tp_rank is not None else "all_tp_physical",
        "tp_rank": tp_rank,
        "decode_requests": decode_requests,
        "status": "complete" if available else "unavailable_ratio",
        "swap_count": swaps,
        "topk_references": refs,
        "host_swap_in_ratio": swaps / refs if available and refs else None,
        "note": "Host KV swap rows / query KV references; not an independent Hot-cache miss probability",
        "ranks": [{"tp_rank": m["tp_rank"], **s} for m, s in zip(manifests, summaries)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--decode-requests", type=int, default=None)
    rank = parser.add_mutually_exclusive_group()
    rank.add_argument("--tp-rank", type=int, default=0)
    rank.add_argument("--all-tp-ranks", action="store_true")
    args = parser.parse_args()
    try:
        result = analyze(args.manifests, args.decode_requests, None if args.all_tp_ranks else args.tp_rank)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Invalid miss export: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
