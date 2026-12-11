"""Role-isolated review stage agents: Preprocessor, DirectReviewer, LeadReviewer, Reporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import AGENT_REVIEW_DIR, RunContext, dump_json
from runtime import build_base_patch, run_dsh, setup_serena
from validation import group_rules_by_file, index_rules, validate_file, validator_command


def _prompts_dir(ctx: RunContext) -> Path:
    return ctx.prompts_dir if ctx.prompts_dir.is_dir() else ctx.workspace / AGENT_REVIEW_DIR / "prompts"


# ============================================================================
# Stage 1: Preprocessor
# ============================================================================


def format_pr_stats_table(manifest: dict[str, Any]) -> str:
    """Render compact pre-computed file stats and rule catalog for Preprocessor."""
    pr = manifest["code"]["pr"]
    s = pr["stats"]
    lines = [
        f"Stats: {s['total_files']} files (+{s['added_lines']}/-{s['deleted_lines']}, "
        f"{s['total_lines']} +/- lines) | upstream_pin_changed: {s['upstream_pin_changed']}",
        "",
        "| Status | +/- | Domains | Path |",
        "| --- | ---: | --- | --- |",
    ]
    for f in pr["changed_files"]:
        doms = ", ".join(f.get("domains") or [])
        lines.append(f"| {f['status']} | +{f['added']}/-{f['deleted']} | {doms} | `{f['path']}` |")

    lines.extend(["", "Available trusted `rule_index` (use checklist path for whole file, or exact rule ID):"])
    for entry in manifest["knowledge_base"]["rule_index"]:
        rids = ", ".join(f"`{r}`" for r in entry["rules"]) if entry["rules"] else "(no itemized IDs; cite by path)"
        lines.append(f"- `{entry['path']}`: {rids}")

    return "\n".join(lines)


class Preprocessor:
    """Owns Preprocessor DSH configuration, prompt assembly, execution, and `plan.json` hard check."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def start(self) -> dict[str, Any]:
        ctx = self.ctx
        manifest = json.loads(ctx.manifest_path.read_text())
        interactions = json.loads(ctx.interactions_path.read_text())
        kb = Path(manifest["knowledge_base"]["path"])
        head_root = Path(manifest["repository"]["head_root"]).resolve()
        prompts = _prompts_dir(ctx)

        system_prefix = (
            (prompts / "common_rules.md").read_text() + "\n\n" + (prompts / "preprocessor_system.md").read_text()
        )
        system_suffix = (
            f"Workspace root (`cwd`): `{head_root}` (`vllm-ascend/`, `vllm/`, `../base/`, `../last/` when present).\n"
            f"Trusted knowledge base: `{kb}`\n"
            f"Self-check command (append output path): `{validator_command()}`\n"
        )

        review_meta, inter, op_note = manifest["review"], manifest["interaction"], interactions.get("operator_note")
        user_prompt = (
            (prompts / "preprocessor_user.md")
            .read_text()
            .format(
                pr_number=review_meta["pr_number"],
                round=review_meta["round"],
                title=review_meta["title"],
                strategy=manifest["comparison"]["strategy"],
                matched_domains=manifest["knowledge_base"]["matched_domains"],
                max_reviewers=ctx.cfg.max_reviewers,
                required_paths_count=len(manifest["required_paths"]),
                required_paths=manifest["required_paths"],
                required_finding_ids=inter["required_finding_ids"],
                pending_comment_keys=inter["pending_comment_keys"],
                operator_note=json.dumps(op_note, ensure_ascii=False) if op_note else "none",
                stats_table=format_pr_stats_table(manifest),
                manifest_path=ctx.manifest_path,
                data_dir=ctx.data_dir,
                raw_diff=ctx.data_dir / "pr/raw.diff",
                structural_diff=ctx.data_dir / "pr/structural.diff",
                symbols_path=ctx.data_dir / "pr/symbols.json",
                interactions_path=ctx.interactions_path,
                plan_path=ctx.plan_path,
            )
        )

        patch = [
            *build_base_patch(ctx.preprocessor_dir, ctx.cfg.dsh["efforts"]["preprocessor"], ctx.cfg),
            {"id": "tool-subagent", "disabled": True},
            {"id": "system-prompt", "config": {"personaPrefix": system_prefix, "personaSuffix": system_suffix}},
        ]

        run_dsh(
            ctx.preprocessor_dir,
            patch,
            user_prompt,
            ctx.cfg,
            cwd=head_root,
            add_dirs=[ctx.preprocessor_dir],
            log_root=ctx.output,
        )
        return validate_file(ctx.plan_path, ctx.cfg)


# ============================================================================
# Stage 2: DirectReviewer, LeadReviewer & ReviewStage
# ============================================================================


def _reviewer_system_prompts(prompts: Path, head_root: Path) -> tuple[str, str]:
    prefix = (prompts / "common_rules.md").read_text() + "\n\n" + (prompts / "reviewer_system.md").read_text()
    suffix = (
        f"Workspace root (`cwd`): `{head_root}` (`vllm-ascend/`, `vllm/`, `../base/`, `../last/` when present).\n"
        f"Self-check command (append output path): `{validator_command()}`\n"
    )
    return prefix, suffix


def _summarize_group_rules(
    raw_rules: list[str], path_to_rules: dict[str, list[str]], rule_to_path: dict[str, str]
) -> str:
    other_rules_by_file = group_rules_by_file(raw_rules, path_to_rules, rule_to_path)
    items: list[str] = []
    for rel_path, rule_ids in other_rules_by_file.items():
        if rule_ids is None:
            items.extend(path_to_rules[rel_path] or [rel_path])
        else:
            items.extend(rule_ids)
    return ", ".join(f"`{rule}`" for rule in items) or "(history/comments only)"


def render_reviewer_prompt(
    group: dict[str, Any],
    all_groups: list[dict[str, Any]],
    manifest: dict[str, Any],
    plan: dict[str, Any],
    data_dir: Path,
    prompts_dir: Path,
    note_path: Path,
) -> str:
    """Render one Reviewer's user prompt from reviewer_user.md with explicit own-vs-other rule boundaries."""
    kb = Path(manifest["knowledge_base"]["path"])
    path_to_rules, rule_to_path = index_rules(manifest)
    by_file = group_rules_by_file(group["rules"], path_to_rules, rule_to_path)
    assigned_rules = (
        "\n".join(
            f"- `{kb / rel}` — entire checklist"
            if ids is None
            else f"- `{kb / rel}` — focus on: {', '.join(f'`{r}`' for r in ids)}"
            for rel, ids in by_file.items()
        )
        or "- (none)"
    )

    others = []
    for other in all_groups:
        if other["id"] == group["id"]:
            continue
        summary_rules = _summarize_group_rules(other["rules"], path_to_rules, rule_to_path)
        others.append(
            f"- **{other['id']}** ({other['scope']}; `open_ended={other['open_ended']}`; "
            f"paths={other['paths']}): {summary_rules}"
        )

    open_note = (
        "`true` — You own open-ended general defect discovery on your assigned `paths` "
        "(excluding items owned by other groups below)."
        if group["open_ended"]
        else "`false` — Stay strictly within your Assigned rules and assigned findings/comments; "
        "do NOT repeat open-ended sweeps owned by another group."
    )

    return (
        (prompts_dir / "reviewer_user.md")
        .read_text()
        .format(
            group_id=group["id"],
            scope=group["scope"],
            pr_number=manifest["review"]["pr_number"],
            round=manifest["review"]["round"],
            title=manifest["review"]["title"],
            pr_intent=plan["pr_intent"],
            round_context=plan["round_context"],
            reason=group["reason"],
            paths=group["paths"],
            open_note=open_note,
            finding_ids=group["finding_ids"],
            comment_keys=group["comment_keys"],
            assigned_rules=assigned_rules,
            other_groups="\n".join(others) if others else "- (none — single-group full review)",
            head_root=manifest["repository"]["head_root"],
            last_snapshot_note=" | Previous review: `../last/`" if manifest["repository"].get("last_worktree") else "",
            raw_diff=data_dir / "pr/raw.diff",
            structural_diff=data_dir / "pr/structural.diff",
            symbols_path=data_dir / "pr/symbols.json",
            manifest_path=data_dir / "manifest.json",
            interactions_path=data_dir / "interactions.json",
            architecture_path=kb / "context/architecture.md",
            note_path=note_path,
        )
    )


class DirectReviewer:
    """Runs a single Reviewer directly (PTC + Serena) and hard-validates its note."""

    def __init__(self, ctx: RunContext, assignment: dict[str, Any]):
        self.ctx = ctx
        self.assignment = assignment

    def start(self) -> dict[str, Any]:
        ctx = self.ctx
        manifest = json.loads(ctx.manifest_path.read_text())
        head_root = Path(manifest["repository"]["head_root"]).resolve()
        prefix, suffix = _reviewer_system_prompts(_prompts_dir(ctx), head_root)
        serena = setup_serena(head_root, ctx.lead_dir, ctx.cfg)

        patch = [
            *build_base_patch(ctx.lead_dir, ctx.cfg.dsh["efforts"]["reviewer"], ctx.cfg),
            {"id": "tool-subagent", "disabled": True},
            {"id": "system-prompt", "config": {"personaPrefix": prefix, "personaSuffix": suffix}},
            {"id": "tool-executor-native", "disabled": True},
            {"id": "tool-executor-ptc", "disabled": False},
            {"insert": [serena]},
        ]

        run_dsh(
            ctx.lead_dir,
            patch,
            self.assignment["prompt"],
            ctx.cfg,
            cwd=head_root,
            add_dirs=[ctx.lead_dir],
            log_root=ctx.output,
        )
        return validate_file(ctx.lead_dir / f"{self.assignment['name']}.json", ctx.cfg)


class LeadReviewer:
    """Runs a Lead agent that dispatches parallel Reviewer subagents (PTC + Serena) and validates all notes."""

    def __init__(self, ctx: RunContext, assignments: dict[str, dict[str, Any]]):
        self.ctx = ctx
        self.assignments = assignments

    def start(self) -> list[dict[str, Any]]:
        ctx = self.ctx
        manifest = json.loads(ctx.manifest_path.read_text())
        head_root = Path(manifest["repository"]["head_root"]).resolve()
        prompts = _prompts_dir(ctx)

        reviewer_prefix, reviewer_suffix = _reviewer_system_prompts(prompts, head_root)
        serena = setup_serena(head_root, ctx.lead_dir, ctx.cfg)
        preset_plugins = [
            {
                "id": "review-persona",
                "name": "@deepseek-ai/dsh-persona",
                "config": {"prefix": reviewer_prefix, "suffix": reviewer_suffix},
            },
            {"id": "tool-executor-ptc", "name": "@deepseek-ai/dsh-tool-executor-ptc"},
            serena,
        ]

        lead_prefix = (prompts / "common_rules.md").read_text() + "\n\n" + (prompts / "lead_system.md").read_text()
        lead_suffix = (
            f"Active reviewer concurrency limit: {ctx.cfg.max_reviewers}.\n"
            "Each reviewer preset already carries the full Reviewer system instructions; "
            "pass `entry['prompt']` verbatim.\n"
        )
        lead_prompt = (
            (prompts / "lead_user.md")
            .read_text()
            .format(
                limit=ctx.cfg.max_reviewers,
                lead_json=ctx.lead_dispatch_path,
                lead_dir=ctx.lead_dir,
                reviewer_names=list(self.assignments.keys()),
            )
        )

        patch = [
            *build_base_patch(ctx.lead_dir, ctx.cfg.dsh["efforts"]["lead"], ctx.cfg),
            {"id": "system-prompt", "config": {"personaPrefix": lead_prefix, "personaSuffix": lead_suffix}},
            {"id": "subagent", "config": {"maxActiveSubagents": ctx.cfg.max_reviewers, "maxDepth": 1}},
            {
                "insert": [
                    {
                        "id": "agent-preset-registry",
                        "name": "@deepseek-ai/dsh-agent-preset-registry",
                        "config": {"default": "review-native"},
                    },
                    {
                        "id": "preset-review-native",
                        "name": "@deepseek-ai/dsh-agent-preset",
                        "config": {"id": "review-native", "plugins": []},
                    },
                    {
                        "id": "preset-review-ptc-serena",
                        "name": "@deepseek-ai/dsh-agent-preset",
                        "config": {"id": "review-ptc-serena", "plugins": preset_plugins},
                    },
                ]
            },
            {
                "id": "tool-subagent",
                "disabled": False,
                "inject": ["agentPresets"],
                "config": {
                    "provider": "spawn",
                    "toolName": "subagent",
                    "agentPreset": "review-ptc-serena",
                    "agentOptions": {"reasoningEffort": ctx.cfg.dsh["efforts"]["reviewer"]},
                },
            },
        ]

        run_dsh(
            ctx.lead_dir,
            patch,
            lead_prompt,
            ctx.cfg,
            cwd=head_root,
            add_dirs=[ctx.lead_dir],
            log_root=ctx.output,
            track_subagents=True,
        )
        return [validate_file(ctx.lead_dir / f"{name}.json", ctx.cfg) for name in self.assignments]


class ReviewStage:
    """Prepare reviewer assignments from `plan.json` and dispatch 0 / direct / coordinated execution."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def start(self) -> tuple[str, list[dict[str, Any]]]:
        ctx = self.ctx
        manifest = json.loads(ctx.manifest_path.read_text())
        plan = json.loads(ctx.plan_path.read_text())
        ctx.lead_dir.mkdir(parents=True, exist_ok=True)

        prompts = _prompts_dir(ctx)
        enriched = [dict(group, id=f"G{i}", name=f"reviewer-{i}") for i, group in enumerate(plan["groups"], 1)]
        assignments: dict[str, dict[str, Any]] = {}
        for entry in enriched:
            entry["prompt"] = render_reviewer_prompt(
                entry, enriched, manifest, plan, ctx.data_dir, prompts, ctx.lead_dir / f"{entry['name']}.json"
            )
            assignments[entry["name"]] = entry

        count = len(assignments)
        mode = {0: "empty", 1: "direct"}.get(count, "coordinated")
        dump_json(
            ctx.lead_dispatch_path,
            {"mode": mode, "tools": {"mode": "ptc", "search": "serena"}, "reviewers": assignments},
        )
        ctx.mode = mode
        ctx.groups_count = count

        if count == 0:
            return mode, []
        if count == 1:
            return mode, [DirectReviewer(ctx, assignments["reviewer-1"]).start()]
        return mode, LeadReviewer(ctx, assignments).start()


# ============================================================================
# Stage 3: Reporter
# ============================================================================


class Reporter:
    """Reconciles reviewer notes from disk into `agents/reporter/result.json`."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def start(self) -> dict[str, Any]:
        ctx = self.ctx
        manifest = json.loads(ctx.manifest_path.read_text())
        plan = json.loads(ctx.plan_path.read_text())
        interactions = json.loads(ctx.interactions_path.read_text())
        dispatch = json.loads(ctx.lead_dispatch_path.read_text())
        notes = [json.loads((ctx.lead_dir / f"{name}.json").read_text()) for name in dispatch["reviewers"]]

        if not notes:
            previous = interactions["last_published_review"]
            result = {
                "summary": previous.get("summary") or plan["round_context"],
                "findings": [],
                "updates": [],
                "responses": [],
            }
            dump_json(ctx.result_path, result)
            return result

        ctx.reporter_dir.mkdir(parents=True, exist_ok=True)
        dump_json(ctx.handoff_path, {"plan": plan, "reviewer_notes": notes, "interactions": interactions})

        kb = Path(manifest["knowledge_base"]["path"])
        prompts = _prompts_dir(ctx)
        system_prefix = (
            (prompts / "common_rules.md").read_text() + "\n\n" + (prompts / "reporter_system.md").read_text()
        )
        system_suffix = (
            f"Trusted knowledge base: `{kb}`\n"
            f"Frozen manifest (contradiction verification only): `{ctx.manifest_path}`\n"
            f"Self-check command (append output path): `{validator_command()}`\n"
        )
        user_prompt = (
            (prompts / "reporter_user.md")
            .read_text()
            .format(result_path=ctx.result_path, handoff_path=ctx.handoff_path)
        )

        patch = [
            *build_base_patch(ctx.reporter_dir, ctx.cfg.dsh["efforts"]["reporter"], ctx.cfg),
            {"id": "tool-subagent", "disabled": True},
            {"id": "system-prompt", "config": {"personaPrefix": system_prefix, "personaSuffix": system_suffix}},
        ]

        run_dsh(
            ctx.reporter_dir,
            patch,
            user_prompt,
            ctx.cfg,
            cwd=ctx.reporter_dir,
            log_root=ctx.output,
        )
        return validate_file(ctx.result_path, ctx.cfg)
