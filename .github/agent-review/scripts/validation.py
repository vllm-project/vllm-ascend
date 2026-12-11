"""Unified soft + hard deliverable validators shared by agents (`cli.py validate`) and the runner."""

from __future__ import annotations

import json
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from config import SEVERITIES, ReviewConfig, diff_anchors


def validator_command() -> str:
    """Return the shell command agents invoke for soft self-checking."""
    cli = Path(__file__).resolve().with_name("cli.py")
    return shlex.join([sys.executable, str(cli), "validate"])


def index_rules(manifest: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Map checklist paths -> rule IDs and rule ID -> checklist path from manifest.knowledge_base.rule_index."""
    path_to_rules = {e["path"]: list(e["rules"]) for e in manifest["knowledge_base"]["rule_index"]}
    rule_to_path = {rid: rel for rel, rules in path_to_rules.items() for rid in rules}
    return path_to_rules, rule_to_path


def group_rules_by_file(
    raw_rules: list[str], path_to_rules: dict[str, list[str]], rule_to_path: dict[str, str]
) -> dict[str, list[str] | None]:
    """Validate and group mixed checklist paths / rule IDs into {rel_path: None (whole file) | [rule_ids]}."""
    by_file: dict[str, list[str] | None] = {}
    for item in raw_rules:
        if item in path_to_rules:
            by_file[item] = None
        elif item in rule_to_path:
            rel = rule_to_path[item]
            if by_file.get(rel) is not None or rel not in by_file:
                bucket = by_file.setdefault(rel, [])
                assert bucket is not None
                if item not in bucket:
                    bucket.append(item)
        else:
            raise ValueError(f"Unknown rule entry (expected checklist path or rule ID from rule_index): {item}")
    return by_file


def check_coverage(label: str, actual: Any, expected: Any) -> None:
    """Show the missing or repeated IDs so the agent can correct its file."""
    actual_counts, expected_counts = Counter(actual), Counter(expected)
    if actual_counts != expected_counts:
        raise ValueError(
            f"{label}: missing {list((expected_counts - actual_counts).elements())}, "
            f"extra {list((actual_counts - expected_counts).elements())}"
        )


def required_finding_ids(manifest: dict[str, Any], interactions: dict[str, Any], covered_paths: set[str]) -> set[str]:
    """Collect finding IDs that must be rechecked this round."""
    pr_files = manifest["code"]["pr"]["changed_files"]
    round_files = (manifest["code"]["round"] or {}).get("changed_files") or []
    touched = covered_paths.union(entry["path"] for entry in round_files)
    if manifest["comparison"]["strategy"] == "baseline_changed":
        touched.update(manifest["code"]["baseline"]["dropped_paths"])

    for entry in [*pr_files, *round_files]:
        if entry["path"] in touched and entry["status"].startswith("R"):
            touched.add(entry["old_path"])

    required = set(interactions["required_finding_ids"])
    required.update(f["id"] for f in interactions["findings"] if f["status"] == "open" and f["path"] in touched)
    return required


def check_plan(plan: dict[str, Any], manifest: dict[str, Any], interactions: dict[str, Any], cfg: ReviewConfig) -> None:
    """Validate plan.json: dispatch-required fields, group cap, known rules, PR-scoped paths, and coverage."""
    for field in ("pr_intent", "round_context"):
        if not isinstance(plan.get(field), str) or not plan[field].strip():
            raise ValueError(f"Plan missing non-empty string field: {field}")

    groups = plan.get("groups")
    if not isinstance(groups, list):
        raise ValueError("Plan groups must be a list")
    if len(groups) > cfg.max_reviewers:
        raise ValueError(f"Too many groups ({len(groups)} > {cfg.max_reviewers}); merge related groups")
    if interactions.get("operator_note") and (
        not isinstance(plan.get("focus_reply"), str) or not plan["focus_reply"].strip()
    ):
        raise ValueError("Answer the focus note in focus_reply")

    path_to_rules, rule_to_path = index_rules(manifest)
    pr_paths = {entry["path"] for entry in manifest["code"]["pr"]["changed_files"]}
    covered_paths: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each group must be an object")
        for field in ("scope", "reason"):
            if not isinstance(group.get(field), str) or not group[field].strip():
                raise ValueError(f"Group {group.get('scope', '?')}: missing non-empty string field '{field}'")
        if not isinstance(group.get("open_ended"), bool):
            raise ValueError(f"Group {group['scope']}: open_ended must be a boolean")
        for field in ("paths", "rules", "finding_ids", "comment_keys"):
            if not isinstance(group.get(field), list):
                raise ValueError(f"Group {group['scope']}: {field} must be a list")

        group_rules_by_file(group["rules"], path_to_rules, rule_to_path)
        if unknown := set(group["paths"]) - pr_paths:
            raise ValueError(f"Paths outside the current PR diff: {sorted(unknown)}")
        covered_paths.update(group["paths"])

    if missing_paths := sorted(set(manifest["required_paths"]) - covered_paths):
        raise ValueError(f"Required paths not covered by any group: {missing_paths}")

    check_coverage(
        "comment_keys", [k for g in groups for k in g["comment_keys"]], manifest["interaction"]["pending_comment_keys"]
    )

    required = required_finding_ids(manifest, interactions, covered_paths)
    known = {f["id"] for f in interactions["findings"]}
    selected = [fid for g in groups for fid in g["finding_ids"]]
    if unknown := set(selected) - known:
        raise ValueError(f"Unknown finding IDs: {sorted(unknown)}")
    check_coverage("Historical finding assignments", selected, required.union(selected))


def check_anchor(item: dict[str, Any], anchors: dict[str, dict[int, int]]) -> None:
    """New findings and reviewer candidates share the same public anchor contract."""
    path, line = item["path"], item["line"]
    if path not in anchors:
        raise ValueError(f"{path} is outside the current PR. Anchor the issue on the change that caused it.")
    if line is not None and (type(line) is not int or line not in anchors[path]):
        raise ValueError(f"{path}:{line} is not a changed RIGHT line. Choose a changed line or use null for the file.")


def check_replacement(item: dict[str, Any], label: str) -> None:
    if (edit := item.get("replacement")) is None:
        return
    line, start = item["line"], edit["start_line"]
    if line is None or type(start) is not int or not 1 <= start <= line or not isinstance(edit["code"], str):
        raise ValueError(f"Invalid replacement range or code on {label}")


def check_note(note: dict[str, Any], group: dict[str, Any], anchors: dict[str, dict[int, int]]) -> None:
    """Validate a reviewer's JSON note against its assigned findings, comments, and PR anchors."""
    if note["group_id"] != group["id"]:
        raise ValueError(f"Expected group {group['id']}, got {note['group_id']}")

    for field, assigned in (("rechecks", "finding_ids"), ("feedback", "comment_keys")):
        check_coverage(field, [entry["id"] for entry in note[field]], group[assigned])

    for field in ("candidates", "handoffs", "rechecks", "feedback"):
        for entry in note[field]:
            if not entry["id"].strip() or not entry["evidence"].strip():
                raise ValueError(f"Missing evidence in {field} for {entry['id']}")

    for item in [*note["candidates"], *note["handoffs"]]:
        check_anchor(item, anchors)
        check_replacement(item, item["id"])

    for entry in note["rechecks"]:
        if entry["status"] not in ("open", "resolved", "waived"):
            raise ValueError(f"{entry['id']}: expected open, resolved or waived, got {entry['status']}")


def check_review_result(
    result: dict[str, Any],
    notes: list[dict[str, Any]],
    interactions: dict[str, Any],
    anchors: dict[str, dict[int, int]],
) -> None:
    """Validate reporter decisions against reviewer notes, interactions, and PR diff anchors."""
    evidence = {f"{n['group_id']}/{c['id']}" for n in notes for field in ("candidates", "handoffs") for c in n[field]}
    for finding in result["findings"]:
        if finding["source"] not in evidence:
            raise ValueError(f"New finding {finding['title']} needs a reviewer candidate or handoff")
        for field in ("path", "title", "rule", "body", "suggestion", "severity"):
            if not finding[field].strip():
                raise ValueError(f"Missing {field} on {finding['source']}")
        check_anchor(finding, anchors)
        check_replacement(finding, finding["source"])

    for item in [*result["findings"], *result["updates"]]:
        if "severity" in item and item["severity"] not in SEVERITIES:
            raise ValueError(f"Unknown severity {item['severity']}")
    if not result["summary"].strip():
        raise ValueError("Provide a non-empty summary")

    waived = {f["id"] for f in interactions["findings"] if f["status"] == "waived"}
    reviewed = {r["id"] for n in notes for r in n["rechecks"]} - waived
    check_coverage("Finding dispositions", [u["id"] for u in result["updates"]], reviewed)
    for update in result["updates"]:
        if update["status"] not in ("open", "resolved") or not update["evidence"].strip():
            raise ValueError(f"Provide the status and supporting evidence for {update['id']}")

    pending = [(f["id"], c["key"]) for f in interactions["findings"] for c in f["pending_comments"]]
    check_coverage("Developer replies", [(r["finding_id"], r["comment_key"]) for r in result["responses"]], pending)
    for reply in result["responses"]:
        if not reply["body"].strip():
            raise ValueError(f"Missing answer to {reply['comment_key']}")


def validate_file(path: Path, cfg: ReviewConfig | None = None) -> dict[str, Any]:
    """Read and validate any stage deliverable by path (shared by agent soft-check and runner hard-check)."""
    path = path.resolve()
    output = path.parents[2]
    data = output / "data"
    payload = json.loads(path.read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    interactions = json.loads((data / "interactions.json").read_text())

    if path.name == "plan.json":
        run_config = data / "config.yaml"
        resolved_cfg = cfg or ReviewConfig.load(run_config if run_config.is_file() else None)
        check_plan(payload, manifest, interactions, resolved_cfg)
        return payload

    lead_dir = output / "agents/lead"
    assignments = json.loads((lead_dir / "lead.json").read_text())["reviewers"]
    anchors = diff_anchors(manifest["code"]["pr"], data)

    if path.parent.name == "lead":
        check_note(payload, assignments[path.stem], anchors)
    elif path.name == "result.json":
        notes = [json.loads((lead_dir / f"{name}.json").read_text()) for name in assignments]
        check_review_result(payload, notes, interactions, anchors)
    else:
        raise ValueError(f"Unknown stage output: {path}")

    return payload
