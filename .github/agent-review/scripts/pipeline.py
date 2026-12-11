"""Review data preparation and linear pipeline orchestration."""

from __future__ import annotations

import base64
import fnmatch
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re
import yaml
from agents import Preprocessor, Reporter, ReviewStage
from config import (
    AGENT_REVIEW_DIR,
    AI_REVIEW_LABEL,
    AI_REVIEW_PASSED_LABEL,
    DIFF_OPTIONS,
    AuthRequest,
    ReviewConfig,
    ReviewState,
    RunContext,
    dump_json,
    git,
)
from github_client import GitHubClient
from publish import load_state, publish_round, update_feedback

# ============================================================================
# Data Preparation
# ============================================================================


@dataclass(frozen=True)
class SnapshotResult:
    """Frozen worktree paths and resolved commit SHAs for one review round."""

    repo_info: dict[str, Any]
    pr_base: str
    upstream_sha: str
    upstream_pin_changed: bool


def matching_domains(registry: list[dict[str, Any]], paths: list[str]) -> list[str]:
    """Select the checklists whose path patterns apply to these files."""
    return [
        domain["name"]
        for domain in registry
        if any(fnmatch.fnmatchcase(path, pattern) for path in paths for pattern in domain["paths"])
    ]


def changed_files(repo: Path | str, old: str, new: str, *paths: str, with_stats: bool = False) -> list[dict[str, Any]]:
    """Read file status and renames from Git, optionally attaching +/- line counts."""
    base_cmd = ["git", "-C", str(repo), "--literal-pathspecs", "diff", "--no-ext-diff", *DIFF_OPTIONS]
    fields = iter(
        os.fsdecode(subprocess.check_output([*base_cmd, "--name-status", "-z", old, new, "--", *paths])).split("\0")[
            :-1
        ]
    )

    numstat: dict[str, tuple[int, int]] = {}
    if with_stats:
        raw = os.fsdecode(subprocess.check_output([*base_cmd, "--numstat", "-z", old, new, "--", *paths])).split("\0")[
            :-1
        ]
        idx = 0
        while idx < len(raw):
            added_s, deleted_s, rest = raw[idx].split("\t", 2)
            idx += 1
            npath = rest if rest else raw[idx + 1]
            if not rest:
                idx += 2
            numstat[npath] = (int(added_s) if added_s.isdigit() else 0, int(deleted_s) if deleted_s.isdigit() else 0)

    files: list[dict[str, Any]] = []
    for status in fields:
        path = next(fields)
        entry: dict[str, Any] = (
            {"status": status, "old_path": path, "path": next(fields)}
            if status.startswith(("R", "C"))
            else {"status": status, "path": path}
        )
        if with_stats:
            added, deleted = numstat.get(entry["path"], (0, 0))
            entry.update(added=added, deleted=deleted)
        files.append(entry)

    return files


def _pr_stats(files: list[dict[str, Any]]) -> dict[str, Any]:
    added = sum(f["added"] for f in files)
    deleted = sum(f["deleted"] for f in files)
    return {
        "total_files": len(files),
        "added_lines": added,
        "deleted_lines": deleted,
        "total_lines": added + deleted,
        "upstream_pin_changed": False,
    }


def _python_symbols(
    repo: Path | str, parser: Any, entry: dict[str, Any], old: str, new: str, gaps: list[str]
) -> dict[str, Any]:
    """Locate changed Python definitions on the old and new sides of this file's patch."""
    path, old_path, status = entry["path"], entry.get("old_path", entry["path"]), entry["status"]
    revisions = (
        ["--no-renames", old, new, "--", path] if status in ("A", "D") else [f"{old}:{old_path}", f"{new}:{path}"]
    )
    cmd = ["git", "-C", str(repo), "--literal-pathspecs"]
    patch = subprocess.check_output([*cmd, "diff", "--no-textconv", "--no-ext-diff", "-U0", *revisions])
    hunks = re.findall(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", patch, re.M)
    scopes: dict[str, list[tuple[dict[str, Any], bool]]] = {"old": [], "new": []}

    def visit(node: Any, parents: tuple[str, ...], spans: list[tuple[int, int]], found: list[Any]) -> None:
        start, end = node.start_point.row + 1, node.end_point.row + 1
        matching = [(line, count) for line, count in spans if line <= end and line + max(1, count) > start]
        if not matching:
            return
        definition = node.child_by_field_name("definition") if node.type == "decorated_definition" else node
        if definition is None:
            return
        if definition.type in ("class_definition", "function_definition"):
            name = definition.child_by_field_name("name")
            if name and not name.is_missing:
                parents = (*parents, name.text.decode(errors="replace"))
                found.append(
                    ({"name": ".".join(parents), "start": start, "end": end}, all(c == 0 for _, c in matching))
                )
        for child in definition.named_children:
            visit(child, parents, spans, found)

    for side, ref, name, offset in (("old", old, old_path, 0), ("new", new, path, 2)):
        if not name.endswith(".py") or (side == "old" and status == "A") or (side == "new" and status == "D"):
            continue
        root = parser.parse(subprocess.check_output([*cmd, "cat-file", "blob", f"{ref}:{name}"])).root_node
        if root.has_error:
            gaps.append(f"Incomplete Python syntax tree at {ref}:{name}")
        visit(root, (), [(int(h[offset]), int(h[offset + 1] or b"1")) for h in hunks], scopes[side])

    result: dict[str, Any] = {"path": path}
    for side, other in (("old", "new"), ("new", "old")):
        touched = {s["name"] for s, anchor_only in scopes[other] if not anchor_only}
        result[side + "_symbols"] = [s for s, anchor_only in scopes[side] if not anchor_only or s["name"] in touched]
    return result


def extract_python_symbols(
    repo: Path | str, files: list[dict[str, Any]], old: str, new: str, gaps: list[str]
) -> list[dict[str, Any]]:
    py_entries = [e for e in files if any(e[k].endswith(".py") for k in ("path", "old_path") if k in e)]
    if not py_entries:
        return []
    import tree_sitter_python
    from tree_sitter import Language, Parser

    parser = Parser(Language(tree_sitter_python.language()))
    return [_python_symbols(repo, parser, entry, old, new, gaps) for entry in py_entries]


def write_structural_diff(repo: Path | str, old: str, new: str, destination: Path) -> None:
    """Write the Difftastic structural view for this revision pair."""
    difft_cmd = ["git", "-C", str(repo), "-c", "diff.external=difft --color=never --display=inline --"]
    with destination.open("wb") as stream:
        subprocess.run([*difft_cmd, "diff", "--ext-diff", *DIFF_OPTIONS, old, new], stdout=stream, check=True)


def write_diff_bundle(
    repo: Path | str,
    data_dir: Path,
    name: str,
    old: str,
    new: str,
    registry: list[dict[str, Any]],
    gaps: list[str],
) -> dict[str, Any]:
    """Write raw.diff, structural.diff, and symbols.json for a revision pair."""
    directory = data_dir / name
    directory.mkdir(parents=True, exist_ok=True)

    with (directory / "raw.diff").open("wb") as stream:
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "core.quotePath=false",
                "diff",
                "--dst-prefix=b/",
                "--no-ext-diff",
                *DIFF_OPTIONS,
                old,
                new,
            ],
            stdout=stream,
            check=True,
        )
    write_structural_diff(repo, old, new, directory / "structural.diff")

    files = changed_files(repo, old, new, with_stats=True)
    for entry in files:
        entry["domains"] = matching_domains(registry, [entry[k] for k in ("path", "old_path") if k in entry]) or [
            "general"
        ]
    dump_json(directory / "symbols.json", extract_python_symbols(repo, files, old, new, gaps))

    return {
        "raw_diff": f"{name}/raw.diff",
        "structural_diff": f"{name}/structural.diff",
        "symbols": f"{name}/symbols.json",
        "changed_files": files,
        "stats": _pr_stats(files),
    }


def _ensure_commit_available(repo: Path | str, sha: str) -> bool:
    """Verify a commit exists locally, fetching it from origin if missing."""
    cmd = ["git", "-C", str(repo)]
    if subprocess.run([*cmd, "cat-file", "-e", f"{sha}^{{commit}}"], stderr=subprocess.DEVNULL).returncode == 0:
        return True
    return subprocess.run([*cmd, "fetch", "--no-tags", "origin", sha]).returncode == 0


def _read_upstream_pin(repo: Path, commit: str, pin_file: str) -> str | None:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:.github/{pin_file}"], text=True, capture_output=True
    )
    return res.stdout.strip() if res.returncode == 0 else None


def _resolve_upstream_sha(pin_value: str, resolve_sha: Callable[[str], str]) -> str:
    if re.fullmatch("[0-9a-f]{40}", pin_value):
        return pin_value
    return resolve_sha(pin_value)


def _checkout_upstream(
    sources: Path,
    target: Path,
    sha: str,
    *,
    reuse_from: Path | None = None,
    reuse_sha: str | None = None,
    gaps: list[str] | None = None,
) -> bool:
    if reuse_from is not None and sha == reuse_sha:
        os.symlink(os.path.relpath(reuse_from, target.parent), target)
        return True

    try:
        git(sources, "init", "-q", str(target))
        git(target, "fetch", "--depth=1", "https://github.com/vllm-project/vllm.git", sha)
        git(target, "checkout", "--detach", "FETCH_HEAD")
        return True
    except subprocess.CalledProcessError:
        if gaps is None:
            raise
        shutil.rmtree(target, ignore_errors=True)
        gaps.append(f"Upstream vLLM snapshot {sha[:12]} could not be fetched for {target.parent.name}/vllm.")
        return False


def prepare_interactions(ctx: RunContext) -> dict[str, Any]:
    """Collect each finding's thread history and pending human replies -> `data/interactions.json`."""
    note = (
        {"actor": ctx.request.actor, "body": ctx.request.argument, "url": ctx.request.comment_url}
        if ctx.request.command in ("/ai-review", "/ai-review-restart") and ctx.request.argument
        else None
    )

    findings = {f["id"]: {**f, "thread": [], "pending_comments": []} for f in ctx.state.findings}
    if findings:
        roots = {f["comment_id"]: f["id"] for f in findings.values() if f.get("comment_id")}
        by_finding: dict[str, list[dict[str, Any]]] = {fid: [] for fid in findings}

        for comment in sorted(ctx.gh.review_comments(), key=lambda c: c["id"]):
            user = comment["user"]
            fid = roots.get(comment.get("in_reply_to_id"))
            if not fid or not user or (user["type"] == "Bot" and user["id"] != ctx.gh.bot_id):
                continue
            by_finding[fid].append(
                {
                    "key": f"review:{comment['id']}",
                    "id": comment["id"],
                    "role": "bot" if user["id"] == ctx.gh.bot_id else "human",
                    "author": user["login"],
                    "body": comment["body"],
                    "url": comment["html_url"],
                    "created_at": comment["created_at"],
                }
            )

        for fid, thread in by_finding.items():
            findings[fid]["thread"] = thread
            last_bot = max((i for i, item in enumerate(thread) if item["role"] == "bot"), default=-1)
            findings[fid]["pending_comments"] = [item for item in thread[last_bot + 1 :] if item["role"] == "human"]

    interactions = {
        "round": ctx.state.round_total + 1,
        "operator_note": note,
        "last_published_review": ctx.state.last_review or {},
        "findings": list(findings.values()),
        "required_finding_ids": [f["id"] for f in findings.values() if f["pending_comments"]],
    }
    dump_json(ctx.interactions_path, interactions)
    return interactions


def prepare_snapshots(ctx: RunContext, previous: dict[str, Any] | None, gaps: list[str]) -> SnapshotResult:
    """Freeze head/base/(last) vllm-ascend worktrees and matched upstream vLLM checkouts."""
    repo, sources, pull = ctx.workspace.resolve(), ctx.sources, ctx.pull
    repo_base, pr_head = pull["base"]["sha"], pull["head"]["sha"]
    git(repo, "fetch", "--no-tags", "origin", repo_base, pr_head)
    pr_base = git(repo, "merge-base", repo_base, pr_head).strip()

    head_root, base_root = sources / "head", sources / "base"
    head_root.mkdir(parents=True)
    base_root.mkdir(parents=True)
    git(repo, "worktree", "add", "--detach", str(head_root / "vllm-ascend"), pr_head)
    git(repo, "worktree", "add", "--detach", str(base_root / "vllm-ascend"), pr_base)

    def resolve_sha(ref: str) -> str:
        return ctx.gh.resolve_commit_sha("vllm-project/vllm", ref)

    pin_file = "vllm-release-tag.commit" if pull["base"]["ref"].startswith("releases/") else "vllm-main-verified.commit"
    head_pin = _read_upstream_pin(repo, pr_head, pin_file) or ""
    upstream_sha = _resolve_upstream_sha(head_pin, resolve_sha)
    _checkout_upstream(sources, head_root / "vllm", upstream_sha)

    base_pin = _read_upstream_pin(repo, pr_base, pin_file)
    base_upstream_sha = (
        upstream_sha
        if base_pin == head_pin
        else (_resolve_upstream_sha(base_pin, resolve_sha) if base_pin else upstream_sha)
    )
    base_vllm_ready = _checkout_upstream(
        sources, base_root / "vllm", base_upstream_sha, reuse_from=head_root / "vllm", reuse_sha=upstream_sha, gaps=gaps
    )

    last_root = None
    last_vllm_ready = False
    if previous and _ensure_commit_available(repo, previous["pr_head"]):
        last_root = sources / "last"
        last_root.mkdir(parents=True)
        git(repo, "worktree", "add", "--detach", str(last_root / "vllm-ascend"), previous["pr_head"])
        last_vllm_ready = _checkout_upstream(
            sources,
            last_root / "vllm",
            previous["upstream"],
            reuse_from=head_root / "vllm",
            reuse_sha=upstream_sha,
            gaps=gaps,
        )

    repo_info = {
        "head_root": str(head_root),
        "head_worktree": str(head_root / "vllm-ascend"),
        "upstream_path": str(head_root / "vllm"),
        "base_worktree": str(base_root / "vllm-ascend"),
        "base_upstream_path": str(base_root / "vllm") if base_vllm_ready else None,
        "last_worktree": str(last_root / "vllm-ascend") if last_root else None,
        "last_upstream_path": str(last_root / "vllm") if (last_root and last_vllm_ready) else None,
    }
    return SnapshotResult(
        repo_info=repo_info,
        pr_base=pr_base,
        upstream_sha=upstream_sha,
        upstream_pin_changed=base_upstream_sha != upstream_sha,
    )


def prepare_knowledge_base(ctx: RunContext) -> list[dict[str, Any]]:
    """Copy trusted knowledge base, prompts, config, and AGENTS.md into `data/` and return the domain registry."""
    repo, agent_dir, kb = ctx.workspace.resolve(), ctx.workspace.resolve() / AGENT_REVIEW_DIR, ctx.kb_dir
    shutil.copytree(agent_dir / "knowledge", kb)
    if (agent_dir / "prompts").is_dir():
        shutil.copytree(agent_dir / "prompts", ctx.prompts_dir)
    if (agent_dir / "config.yaml").is_file():
        shutil.copy2(agent_dir / "config.yaml", ctx.data_dir / "config.yaml")
    (kb / "context/AGENTS.md").write_text(git(repo, "show", "HEAD:AGENTS.md"))
    return yaml.safe_load((kb / "domains.yaml").read_text())["domains"]


def fetch_doc_rules(sources: Path, kb: Path, cfg: ReviewConfig) -> None:
    """Fetch upstream doc-quality skill checklists from GitCode into the frozen KB."""
    doc_repo = sources / "doc-quality"
    git(sources, "init", "-q", "--bare", str(doc_repo))
    auth = (
        "Authorization: Basic "
        + base64.b64encode(f"{os.environ['DOC_QUALITY_USERNAME']}:{os.environ['DOC_QUALITY_TOKEN']}".encode()).decode()
    )

    subprocess.run(
        [
            "git",
            "-C",
            str(doc_repo),
            "--config-env=http.extraHeader=GITCODE_AUTH",
            "fetch",
            "--depth=1",
            cfg.doc_rules_repo,
            cfg.doc_rules_revision,
        ],
        env={**os.environ, "GITCODE_AUTH": auth},
        check=True,
    )

    for domain, source in cfg.doc_rules_dirs.items():
        destination = kb / "L2" / domain / "upstream"
        destination.mkdir(parents=True, exist_ok=True)
        git(doc_repo, f"--work-tree={destination}", "checkout", f"FETCH_HEAD:{source}", "--", ".")


def _build_round_comparison(
    repo: Path,
    data_dir: Path,
    pr: dict[str, Any],
    current: dict[str, Any],
    previous: dict[str, Any] | None,
    has_last: bool,
    registry: list[dict[str, Any]],
    gaps: list[str],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]:
    comparison: dict[str, Any] = {"strategy": "initial", "exact_round_delta_available": False}
    code: dict[str, Any] = {"pr": pr, "round": None, "baseline": None}
    round_files: list[dict[str, Any]] | None = None
    if not previous:
        return comparison, code, round_files

    for key in ("repo_base", "pr_base", "pr_head", "head_tree", "upstream"):
        comparison[key + "_changed"] = previous[key] != current[key]
    if not has_last:
        comparison["strategy"] = "unavailable"
        gaps.append("Previous Git history or snapshot unavailable; use the complete PR diff.")
        return comparison, code, round_files

    old_head, old_base = previous["pr_head"], previous["pr_base"]
    if old_base == current["pr_base"]:
        comparison["strategy"] = "direct" if comparison["head_tree_changed"] else "unchanged"
        comparison["exact_round_delta_available"] = True
        code["round"] = write_diff_bundle(repo, data_dir, "round", old_head, current["pr_head"], registry, gaps)
        return comparison, code, code["round"]["changed_files"]

    comparison["strategy"] = "baseline_changed"
    baseline = data_dir / "baseline"
    baseline.mkdir()

    previous_files = changed_files(repo, old_base, old_head)
    current_paths = {e["path"] for e in pr["changed_files"]}
    dropped = {e["path"] for e in previous_files if e["path"] not in current_paths} | {
        e["old_path"] for e in previous_files if e["status"].startswith("R") and e["old_path"] not in current_paths
    }
    pr_paths = sorted({f[k] for f in [*pr["changed_files"], *previous_files] for k in ("old_path", "path") if k in f})

    diff = ["git", "-C", str(repo), "--literal-pathspecs", "diff", "--no-ext-diff", *DIFF_OPTIONS]
    for name, left, right in (
        ("previous_pr.diff", old_base, old_head),
        ("base.diff", old_base, current["pr_base"]),
        ("heads.diff", old_head, current["pr_head"]),
    ):
        with (baseline / name).open("wb") as stream:
            if pr_paths:
                subprocess.run([*diff, left, right, "--", *pr_paths], stdout=stream, check=True)

    base_files = changed_files(repo, old_base, current["pr_base"])
    round_files = list(base_files) + (changed_files(repo, old_head, current["pr_head"], *pr_paths) if pr_paths else [])
    dump_json(baseline / "changed_files.json", base_files)

    code["baseline"] = {
        "previous_pr_diff": "baseline/previous_pr.diff",
        "base_diff": "baseline/base.diff",
        "head_diff": "baseline/heads.diff",
        "changed_files": "baseline/changed_files.json",
        "dropped_paths": sorted(dropped),
    }
    return comparison, code, round_files


def required_review_paths(pr_files: list[dict[str, Any]], round_files: list[dict[str, Any]] | None) -> list[str]:
    if round_files is None:
        return sorted(entry["path"] for entry in pr_files)
    touched = {entry["path"] for entry in round_files}
    touched.update(entry["old_path"] for entry in round_files if entry["status"].startswith("R"))
    return sorted(e["path"] for e in pr_files if e["path"] in touched or e.get("old_path") in touched)


def prepare_all(ctx: RunContext) -> None:
    """Run all data preparation steps and write `data/interactions.json` + `data/manifest.json`."""
    ctx.data_dir.mkdir(parents=True, exist_ok=True)
    interactions = prepare_interactions(ctx)

    gaps: list[str] = []
    last_review = ctx.state.last_review or {}
    previous = last_review.get("snapshot")
    snap = prepare_snapshots(ctx, previous, gaps)
    registry = prepare_knowledge_base(ctx)

    repo = ctx.workspace.resolve()
    pr = write_diff_bundle(repo, ctx.data_dir, "pr", snap.pr_base, ctx.pr_head, registry, gaps)
    pr["stats"]["upstream_pin_changed"] = snap.upstream_pin_changed

    current = {
        "repo_base": ctx.pull["base"]["sha"],
        "pr_base": snap.pr_base,
        "pr_head": ctx.pr_head,
        "head_tree": git(repo, "rev-parse", f"{ctx.pr_head}^{{tree}}").strip(),
        "upstream": snap.upstream_sha,
        "knowledge_base_revision": git(repo, "rev-parse", "HEAD").strip(),
    }
    comparison, code, round_files = _build_round_comparison(
        repo, ctx.data_dir, pr, current, previous, snap.repo_info["last_worktree"] is not None, registry, gaps
    )
    if not previous and last_review:
        comparison["strategy"] = "unavailable"
        gaps.append("Previous Git history or snapshot unavailable; use the complete PR diff.")

    domains = {name for entry in pr["changed_files"] for name in entry["domains"]}
    history_paths = [f["path"] for f in interactions["findings"] if f["status"] != "waived" or f["pending_comments"]]
    if domains.union(matching_domains(registry, history_paths)).intersection(ctx.cfg.doc_rules_dirs):
        fetch_doc_rules(ctx.sources, ctx.kb_dir, ctx.cfg)

    rule_index = [
        {
            "path": p.relative_to(ctx.kb_dir).as_posix(),
            "rules": re.findall(r"^-\s+`([\w-]+#\w[\w-]*)`", p.read_text(), re.M),
        }
        for pat in ("L0/*.md", "L1/*.md", "L2/*/checklist.md", "L2/*/lessons/*.md")
        for p in sorted(ctx.kb_dir.glob(pat))
    ]

    manifest = {
        "review": {
            "pr_number": ctx.pull["number"],
            "title": ctx.pull["title"],
            "description": ctx.pull["body"] or "",
            "round": ctx.state.round_total + 1,
        },
        "repository": snap.repo_info,
        "snapshots": {"current": current, "previous": previous},
        "comparison": comparison,
        "code": code,
        "required_paths": required_review_paths(pr["changed_files"], round_files),
        "knowledge_base": {"path": str(ctx.kb_dir), "matched_domains": sorted(domains), "rule_index": rule_index},
        "interaction": {
            "path": "interactions.json",
            "required_finding_ids": interactions["required_finding_ids"],
            "pending_comment_keys": [c["key"] for f in interactions["findings"] for c in f["pending_comments"]],
        },
        "context_gaps": gaps,
    }
    dump_json(ctx.manifest_path, manifest)


# ============================================================================
# Pipeline Orchestration
# ============================================================================


def _pr_changed_during_review(ctx: RunContext) -> bool:
    latest = ctx.gh.get_pull()
    return (
        latest["state"] != "open"
        or AI_REVIEW_LABEL not in {label["name"] for label in latest["labels"]}
        or (latest["base"]["ref"], latest["head"]["sha"]) != (ctx.base_ref, ctx.pr_head)
    )


def _cleanup_worktrees(ctx: RunContext) -> None:
    for snap in ("head", "base", "last"):
        wt = ctx.sources / snap / "vllm-ascend"
        if (wt / ".git").is_file():
            git(ctx.workspace, "worktree", "remove", "--force", str(wt))
    shutil.rmtree(ctx.sources, ignore_errors=True)


def run_review(
    repo: str,
    raw_request: AuthRequest | dict[str, Any],
    event: dict[str, Any],
    workspace: Path,
    output: Path,
    cfg: ReviewConfig | None = None,
    *,
    client: GitHubClient | None = None,
) -> None:
    """Run one AI review round linearly with file-based stage handoff."""
    output = output.resolve()
    request = raw_request if isinstance(raw_request, AuthRequest) else AuthRequest.from_dict(raw_request)
    cfg = cfg or ReviewConfig.load(workspace / AGENT_REVIEW_DIR / "config.yaml")
    gh = client or GitHubClient(repo, request.pr)

    dump_json(output / "authorization.json", request.to_dict())
    dump_json(output / "event.json", event)
    pull = gh.get_pull()
    dump_json(output / "pull.json", pull)

    summary_id, state = (None, ReviewState()) if request.command == "/ai-review-restart" else load_state(gh)
    dump_json(output / "previous-state.json", state.to_dict())
    if request.command == "labeled":
        state.guide_id = request.guide_id

    # The runner synchronizes RUNNER_TEMP between steps. Keep source checkouts local to this container.
    sources = Path(tempfile.mkdtemp(prefix="ai-review-sources-", dir="/tmp"))
    ctx = RunContext(
        repo=repo,
        request=request,
        cfg=cfg,
        gh=gh,
        workspace=workspace,
        output=output,
        sources=sources,
        pull=pull,
        state=state,
        summary_id=summary_id,
    )
    run_link = f"[View run]({ctx.run_url})"

    if state.budget_used >= cfg.max_rounds:
        update_feedback(
            gh,
            ctx.feedback_comment_id,
            "CAUTION",
            "Round limit reached",
            f"Remove and reapply `{AI_REVIEW_LABEL}` to reset the quota, or view the "
            f"[summary]({ctx.pr_url}#issuecomment-{summary_id}).",
        )
        shutil.rmtree(sources, ignore_errors=True)
        return

    try:
        state.head = ctx.pr_head
        gh.remove_labels({label["name"] for label in pull["labels"]}, AI_REVIEW_PASSED_LABEL)
        gh.set_commit_status(ctx.pr_head, "pending", ctx.run_url)

        prepare_all(ctx)

        t0 = time.monotonic()
        plan = Preprocessor(ctx).start()
        if request.command in ("/ai-review", "/ai-review-restart") and request.argument and plan.get("focus_reply"):
            update_feedback(
                gh,
                ctx.feedback_comment_id,
                "NOTE",
                "Review scope planned",
                f"Current head `{ctx.pr_head[:12]}` · {run_link}",
                focus=plan["focus_reply"],
            )

        t1 = time.monotonic()
        ReviewStage(ctx).start()

        t2 = time.monotonic()
        result = Reporter(ctx).start()
        t3 = time.monotonic()

        result["elapsed"] = round(t3 - ctx.started)
        dump_json(output / "result.json", result)
        dump_json(
            output / "metrics.json",
            {
                "mode": ctx.mode,
                "tool_mode": "ptc",
                "code_search": "serena",
                "groups": ctx.groups_count,
                "duration_seconds": {
                    "preprocessor": round(t1 - t0, 1),
                    "lead_and_reviewers": round(t2 - t1, 1),
                    "reporter": round(t3 - t2, 1),
                },
            },
        )

        if _pr_changed_during_review(ctx):
            gh.set_commit_status(ctx.pr_head, "error", ctx.run_url)
            update_feedback(
                gh,
                ctx.feedback_comment_id,
                "WARNING",
                "Round discarded · the PR changed during review",
                f"Commit `{ctx.pr_head[:12]}` · {run_link}",
            )
            return

        publish_round(ctx, result)
    except Exception:
        gh.set_commit_status(ctx.pr_head, "error", ctx.run_url)
        update_feedback(gh, ctx.feedback_comment_id, "CAUTION", "Run failed", run_link)
        raise
    finally:
        _cleanup_worktrees(ctx)
