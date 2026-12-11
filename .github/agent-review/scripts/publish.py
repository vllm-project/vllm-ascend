"""Markdown rendering, hierarchical state persistence, and round publication."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import regex as re
from config import (
    AI_REVIEW_PASSED_LABEL,
    FINDING_DATA_MARKER,
    FINDING_MARKER,
    FOCUS_MARKER,
    GUIDE_MARKER,
    RECEIPT_MARKER,
    SEVERITIES,
    STATE_DATA_MARKER,
    SUMMARY_MARKER,
    ReviewConfig,
    ReviewState,
    RunContext,
    actions_run_url,
    decode_hidden_json,
    diff_anchors,
    dump_json,
    encode_hidden_json,
    project_url,
)
from github_client import GitHubClient

# ============================================================================
# Markdown Rendering
# ============================================================================

FINDING_STATE_FIELDS = (
    "id",
    "status",
    "severity",
    "path",
    "line",
    "anchor_kind",
    "title",
    "rule",
    "head",
    "created_round",
    "waived_by",
    "evidence",
    "last_verified_head",
)


def badge(severity: str) -> str:
    url = f"{project_url()}/raw/{os.environ['GITHUB_SHA']}/.github/agent-review/badges/{severity.lower()}.svg"
    return f"![{severity}]({url})"


def finding_state_payload(finding: dict[str, Any]) -> dict[str, Any]:
    """Extract the compact persisted state stored inside a single Finding comment."""
    return {k: finding[k] for k in FINDING_STATE_FIELDS if k in finding and finding[k] is not None}


def render_feedback_body(
    existing_body: str,
    level: str,
    title: str,
    detail: str,
    *,
    focus: str | None = None,
    summary_title: str | None = None,
    summary: str | None = None,
) -> str:
    """Pure renderer for updating a trigger comment's receipt, preserving original text and focus reply."""
    original, _, receipt = existing_body.partition(RECEIPT_MARKER)
    focus_block = (
        receipt.partition(FOCUS_MARKER)[2]
        if focus is None
        else f"<details>\n<summary>Review focus</summary>\n\n{focus}\n</details>"
    )

    if summary is not None:
        sections = [f"---\n**AI Review · {title}** · {detail}"]
        if focus_block:
            sections.append(focus_block)
        sections.append(f"<details>\n<summary>{summary_title}</summary>\n\n{summary}\n</details>")
        return original + RECEIPT_MARKER + "\n\n".join(sections)

    alert = f"---\n> [!{level}]\n> **AI Review · {title}**\n>\n> {detail}"
    return original + RECEIPT_MARKER + alert + (FOCUS_MARKER + focus_block if focus_block else "")


def update_feedback(
    client: GitHubClient,
    comment_id: int,
    level: str,
    title: str,
    detail: str,
    *,
    focus: str | None = None,
    summary_title: str | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    """Fetch, re-render, and PATCH the receipt section on a trigger comment."""
    existing_body = client.get_issue_comment(comment_id)["body"]
    body = render_feedback_body(
        existing_body, level, title, detail, focus=focus, summary_title=summary_title, summary=summary
    )
    return client.update_issue_comment(comment_id, body)


def replacement_view(
    path: str, line: int, replacement: dict[str, Any] | None, head_worktree: str, anchors: dict[str, dict[int, int]]
) -> tuple[str, bool]:
    """Compute the diff preview and whether GitHub's native suggestion block can apply cleanly."""
    if replacement is None:
        return "", False
    start = replacement["start_line"]
    lines = (Path(head_worktree) / path).read_text().splitlines()
    preview = "\n".join(
        ["-" + orig for orig in lines[start - 1 : line]] + ["+" + new for new in replacement["code"].splitlines()]
    )
    return preview, start >= anchors[path][line]


def render_finding_body(
    finding: dict[str, Any],
    summary_url: str,
    rule_url: str | None,
    inline: bool,
    *,
    replacement: dict[str, Any] | None = None,
    preview: str = "",
    suggestion_mode: bool = False,
) -> str:
    """Render one Finding root comment linking to Summary + Rule, with its own embedded state."""
    location = f"{finding['path']}:{finding['line']}" if inline else finding["path"]
    rule = f"[`{finding['rule']}`]({rule_url})" if rule_url else f"`{finding['rule']}`"
    body = (
        f"{FINDING_MARKER}\n{badge(finding['severity'])} **{finding['id']} · {finding['title']}**\n\n"
        f"{finding['body']}\n\n"
        f"**Suggested fix**\n\n{finding['suggestion']}\n\n"
        f"[Summary]({summary_url}) · Rule: {rule} · `{location}` at `{finding['head'][:12]}`"
    )

    if preview:
        language, code = ("suggestion", replacement["code"]) if inline and suggestion_mode else ("diff", preview)
        fence = "`" * max(3, max((len(run) for run in re.findall(r"`+", code)), default=0) + 1)
        body += f"\n\n{fence}{language}\n{code}{'' if not code or code.endswith(chr(10)) else chr(10)}{fence}"

    return body + encode_hidden_json(FINDING_DATA_MARKER, finding_state_payload(finding))


def disposition_label(old_status: str, old_severity: str, new_status: str, new_severity: str) -> str:
    if new_status == "resolved":
        return "Resolved"
    if old_status == "resolved":
        return f"Reopened · {new_severity}"
    if new_severity != old_severity:
        return f"Severity updated · {old_severity} → {new_severity}"
    return f"Kept open · {new_severity}"


def render_round_reply(
    label: str,
    head: str,
    previous_status_severity: tuple[str, str],
    finding: dict[str, Any],
    update: dict[str, Any] | None,
    responses: list[str],
    cfg: ReviewConfig,
) -> str:
    """Render one follow-up thread reply, folding long bodies into `<details>`."""
    header_parts = [f"**{label}**", f"`{head[:12]}`"]
    sections: list[str] = []
    if update is not None:
        header_parts.append(disposition_label(*previous_status_severity, finding["status"], finding["severity"]))
        if not responses:
            sections.append(update["evidence"])
    sections.extend(responses)

    header, detail = " · ".join(header_parts), "\n\n".join(sections)
    if len(detail) > cfg.reply_fold_chars or detail.count("\n") >= cfg.reply_fold_lines:
        return f"{header}\n\n<details>\n<summary>Details</summary>\n\n{detail}\n</details>"
    return f"{header}\n\n{detail}"


def render_summary_body(state: ReviewState, pr_url: str, cfg: ReviewConfig) -> str:
    """Render the Summary board (linking to findings, trigger comments, and guide) with compact PR state."""
    by_id = {f["id"]: f for f in state.findings}

    def link(fid: str) -> str:
        entry = by_id.get(fid)
        url = entry.get("url") if entry else None
        return f"[{fid}]({url})" if url else fid

    status = "Review passed" if state.passed else "Changes needed"
    last = state.last_review or {}
    elapsed = f" · {last['elapsed']}s" if "elapsed" in last else ""
    lines = [
        f"## 🤖 AI review · {status}",
        "",
        f"Round {state.round_total} (quota {state.budget_used}/{cfg.max_rounds}) · Head `{state.head[:12]}`{elapsed}",
        "",
        "| Severity | Open | Resolved | Waived |",
        "| --- | ---: | ---: | ---: |",
    ]
    for severity in SEVERITIES:
        counts = Counter(f["status"] for f in by_id.values() if f["severity"] == severity)
        lines.append(f"| {badge(severity)} | {counts['open']} | {counts['resolved']} | {counts['waived']} |")

    for kind in ("open", "resolved", "waived"):
        group = [f for f in by_id.values() if f["status"] == kind]
        if not group:
            continue
        heading = f"{kind.title()} Findings ({len(group)})"
        lines.extend(
            ["", f"### {heading}", ""] if kind == "open" else ["", "<details>", f"<summary>{heading}</summary>", ""]
        )
        columns = ["ID", "Severity", "Title", "Location"]
        if kind != "open":
            columns.append("Round" if kind == "resolved" else "Waived by")
        lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"])
        for f in group:
            location = f["path"] + (f":{f['line']}" if f.get("line") and f.get("anchor_kind") != "file" else "")
            cells = [link(f["id"]), badge(f["severity"]), f.get("title") or f["rule"], f"`{location}`"]
            if kind == "resolved":
                cells.append(next((r["label"] for r in reversed(state.round_history) if f["id"] in r["resolved"]), "—"))
            elif kind == "waived":
                cells.append(f"`{f.get('waived_by', '')}`")
            lines.append("| " + " | ".join(c.replace("|", r"\|").replace("\n", " ") for c in cells) + " |")
        if kind != "open":
            lines.extend(["", "</details>"])

    if history := state.round_history:
        lines.extend(
            [
                "",
                "<details>",
                f"<summary>Round History ({len(history)})</summary>",
                "",
                "| Round | New | Resolved | Waived | Reopened | Open |",
                "| --- | --- | --- | --- | --- | ---: |",
            ]
        )
        for row in history:
            cells = [f"[{row['label']}]({row['comment_url']})"]
            cells.extend(
                ", ".join(link(fid) for fid in row[k]) or "—" for k in ("new", "resolved", "waived", "reopened")
            )
            lines.append("| " + " | ".join([*cells, str(row["open"])]) + " |")
        lines.extend(["", "</details>"])

    if state.guide_id:
        lines.extend(["", f"<sub>[AI Review guide]({pr_url}#issuecomment-{state.guide_id})</sub>"])

    return f"{SUMMARY_MARKER}\n\n" + "\n".join(lines) + encode_hidden_json(STATE_DATA_MARKER, state.to_summary_dict())


# ============================================================================
# Hierarchical State Persistence
# ============================================================================


def load_state(client: GitHubClient) -> tuple[int | None, ReviewState]:
    """Load PR state from Summary and hydrate each finding from its own review comment."""
    state = ReviewState()
    guide_id = summary_id = None

    for comment in client.issue_comments():
        if (comment["user"] or {}).get("id") != client.bot_id:
            continue
        body = comment["body"]
        if body.startswith(GUIDE_MARKER):
            guide_id = comment["id"]
        elif body.startswith(SUMMARY_MARKER):
            data = decode_hidden_json(body, STATE_DATA_MARKER)
            if data is not None:
                state = ReviewState.from_summary_dict(data)
                summary_id = comment["id"]

    if guide_id is not None:
        state.guide_id = guide_id

    if state.finding_refs and not state.findings:
        by_cid = {c["id"]: c for c in client.review_comments()}
        hydrated: list[dict[str, Any]] = []
        for fid, ref in state.finding_refs.items():
            comment = by_cid.get(ref["comment_id"])
            if not comment:
                continue
            meta = decode_hidden_json(comment["body"], FINDING_DATA_MARKER) or {}
            visible = comment["body"].rsplit(FINDING_DATA_MARKER, 1)[0]
            hydrated.append(
                {
                    **meta,
                    "id": meta.get("id", fid),
                    "comment_id": ref["comment_id"],
                    "thread_id": ref.get("thread_id") or meta.get("thread_id", ""),
                    "url": comment.get("html_url", ""),
                    "_visible_body": visible,
                }
            )
        state.findings = hydrated

    return summary_id, state


def update_finding_state(client: GitHubClient, finding: dict[str, Any]) -> None:
    """Update the embedded JSON state on a single Finding comment while preserving its visible Markdown."""
    cid = int(finding["comment_id"])
    visible = finding.get("_visible_body")
    if visible is None:
        comment = client.get_review_comment(cid)
        visible = comment["body"].rsplit(FINDING_DATA_MARKER, 1)[0]
        finding["_visible_body"] = visible
    body = visible + encode_hidden_json(FINDING_DATA_MARKER, finding_state_payload(finding))
    client.update_review_comment(cid, body)


def ensure_summary(client: GitHubClient, state: ReviewState, summary_id: int | None, cfg: ReviewConfig) -> int:
    """Ensure a Summary comment exists before posting findings so every finding can link back to Summary."""
    if summary_id is not None:
        return summary_id
    placeholder = f"{SUMMARY_MARKER}\n\n## 🤖 AI review · Publishing results...\n" + encode_hidden_json(
        STATE_DATA_MARKER, state.to_summary_dict()
    )
    return int(client.create_issue_comment(placeholder)["id"])


def save_summary(
    client: GitHubClient,
    state: ReviewState,
    summary_id: int | None,
    cfg: ReviewConfig,
    *,
    artifact: Path | None = None,
) -> int:
    """Render and persist the Summary board comment."""
    pr_url = f"{project_url()}/pull/{client.pr}"
    body = render_summary_body(state, pr_url, cfg)
    comment = client.create_issue_comment(body) if summary_id is None else client.update_issue_comment(summary_id, body)
    if artifact:
        dump_json(artifact, comment)
    return int(comment["id"])


def publish_gate(client: GitHubClient, state: ReviewState) -> None:
    """Apply the pass label and commit status for the reviewed head."""
    if state.passed:
        client.add_labels(AI_REVIEW_PASSED_LABEL)
        client.set_commit_status(state.head, "success", actions_run_url())
    else:
        client.set_commit_status(state.head, "failure", actions_run_url())


def record_round_changes(state: ReviewState, before: dict[str, str], label: str, comment_url: str) -> None:
    """Append one row to the round history table."""
    row: dict[str, Any] = {
        "label": label,
        "comment_url": comment_url,
        "new": [],
        "resolved": [],
        "waived": [],
        "reopened": [],
        "open": 0,
    }
    for f in state.findings:
        fid, status = f["id"], f["status"]
        if fid not in before:
            row["new"].append(fid)
        elif status != before[fid]:
            row["reopened" if status == "open" else status].append(fid)
        row["open"] += status == "open"
    state.round_history.append(row)


# ============================================================================
# Round Publication
# ============================================================================


@dataclass
class _RoundDelta:
    """Prepared in-memory state transitions for one round before posting to GitHub."""

    label: str
    existing: dict[str, dict[str, Any]]
    previous: dict[str, tuple[str, str]]
    new_findings: list[tuple[dict[str, Any], dict[str, Any] | None]]
    updates_by_id: dict[str, dict[str, Any]]
    responses_by_id: dict[str, list[str]]


def apply_round_result(
    ctx: RunContext, result: dict[str, Any], manifest: dict[str, Any], interactions: dict[str, Any]
) -> _RoundDelta:
    """Apply reporter output onto `ctx.state` and return the structured delta to publish."""
    state = ctx.state
    existing = {f["id"]: f for f in state.findings}
    previous = {fid: (f["status"], f["severity"]) for fid, f in existing.items()}
    state.round_total += 1
    state.budget_used += 1
    label = f"R{state.round_total}"

    new_findings: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for item in result["findings"]:
        finding = {
            **{k: v for k, v in item.items() if k != "replacement"},
            "id": f"F{len(state.findings) + 1:03d}",
            "status": "open",
            "head": state.head,
            "created_round": state.round_total,
        }
        state.findings.append(finding)
        new_findings.append((finding, item.get("replacement")))

    updates_by_id: dict[str, dict[str, Any]] = {}
    for update in result["updates"]:
        finding = existing[update["id"]]
        finding.update(
            status=update["status"],
            severity=update.get("severity", finding["severity"]),
            evidence=update["evidence"],
            last_verified_head=state.head,
        )
        updates_by_id[finding["id"]] = update

    responses_by_id: dict[str, list[str]] = {}
    comments_by_key = {c["key"]: c for f in interactions["findings"] for c in f["pending_comments"]}
    for response in result["responses"]:
        c = comments_by_key[response["comment_key"]]
        responses_by_id.setdefault(response["finding_id"], []).append(
            f"> Re: [`@{c['author']}`]({c['url']})\n\n{response['body']}"
        )

    state.last_review = {
        "snapshot": manifest["snapshots"]["current"],
        "summary": result["summary"],
        "run_url": ctx.run_url,
        "elapsed": result["elapsed"],
    }
    record_round_changes(state, {fid: status for fid, (status, _) in previous.items()}, label, ctx.trigger_comment_url)
    return _RoundDelta(label, existing, previous, new_findings, updates_by_id, responses_by_id)


def post_batch_review(
    client: GitHubClient,
    pull_id: str,
    head: str,
    summary_url: str,
    findings: list[tuple[dict[str, Any], dict[str, Any] | None]],
    rule_links: dict[str, str],
    head_worktree: str,
    anchors: dict[str, dict[int, int]],
    out: Path,
) -> None:
    """Build the round on one pending review. Only submit after every thread is attached."""
    review_id = client.graphql(
        "addPullRequestReview", "pullRequestReview { id }", pullRequestId=pull_id, commitOID=head
    )["pullRequestReview"]["id"]
    fields = "thread { id comments(first: 1) { nodes { fullDatabaseId url body } } }"

    try:
        for f, replacement in findings:
            rule_url = rule_links.get(f["rule"])
            preview, suggestion_mode = replacement_view(f["path"], f["line"], replacement, head_worktree, anchors)

            anchor: dict[str, Any] = {"subjectType": "FILE"}
            if f["line"] is not None:
                anchor = {"subjectType": "LINE", "side": "RIGHT", "line": f["line"]}
                if suggestion_mode and replacement is not None and replacement["start_line"] < f["line"]:
                    anchor.update(startSide="RIGHT", startLine=replacement["start_line"])
            f["anchor_kind"] = anchor["subjectType"].lower()
            values = {"pullRequestReviewId": review_id, "path": f["path"]}

            try:
                body = render_finding_body(
                    f,
                    summary_url,
                    rule_url,
                    anchor["subjectType"] == "LINE",
                    replacement=replacement,
                    preview=preview,
                    suggestion_mode=suggestion_mode,
                )
                thread = client.graphql("addPullRequestReviewThread", fields, **values, **anchor, body=body)["thread"]
            except subprocess.CalledProcessError as exc:
                if anchor["subjectType"] != "LINE":
                    raise
                print(
                    f"[publish] LINE anchor rejected for {f['id']} ({f['path']}:{f['line']}), retrying FILE: {exc}",
                    file=sys.stderr,
                )
                anchor = {"subjectType": "FILE"}
                f["anchor_kind"] = "file"
                body = render_finding_body(f, summary_url, rule_url, False, replacement=replacement, preview=preview)
                thread = client.graphql("addPullRequestReviewThread", fields, **values, **anchor, body=body)["thread"]

            root = thread["comments"]["nodes"][0]
            f.update(
                thread_id=thread["id"],
                comment_id=int(root["fullDatabaseId"]),
                url=root["url"],
                anchor_kind=anchor["subjectType"].lower(),
            )
            dump_json(out / f"{f['id']}-root.json", thread)

        submitted = client.graphql(
            "submitPullRequestReview",
            "pullRequestReview { id url state }",
            pullRequestReviewId=review_id,
            event="COMMENT",
        )
    except Exception:
        client.graphql("deletePullRequestReview", "clientMutationId", pullRequestReviewId=review_id)
        raise

    dump_json(out / "submitted-review.json", submitted)


def _rule_links(manifest: dict[str, Any]) -> dict[str, str]:
    rev = manifest["snapshots"]["current"]["knowledge_base_revision"]
    kb = f"{project_url()}/blob/{rev}/.github/agent-review/knowledge"
    return {
        "general": f"{kb}/L0/general.md",
        **{r: f"{kb}/{quote(e['path'])}" for e in manifest["knowledge_base"]["rule_index"] for r in e["rules"]},
    }


def publish_round(ctx: RunContext, result: dict[str, Any]) -> int:
    """Orchestrate publication: ensure summary -> apply delta -> findings -> replies -> summary -> gate -> receipt."""
    out = ctx.publication_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(ctx.manifest_path.read_text())
    interactions = json.loads(ctx.interactions_path.read_text())

    ctx.summary_id = ensure_summary(ctx.gh, ctx.state, ctx.summary_id, ctx.cfg)
    delta = apply_round_result(ctx, result, manifest, interactions)

    if delta.new_findings:
        anchors = (
            diff_anchors(manifest["code"]["pr"], ctx.data_dir)
            if any(rep is not None for _, rep in delta.new_findings)
            else {}
        )
        post_batch_review(
            ctx.gh,
            ctx.pull["node_id"],
            ctx.state.head,
            ctx.summary_url,
            delta.new_findings,
            _rule_links(manifest),
            manifest["repository"].get("head_worktree", ""),
            anchors,
            out,
        )

    for fid in dict.fromkeys([*delta.updates_by_id, *delta.responses_by_id]):
        finding = delta.existing[fid]
        body = render_round_reply(
            delta.label,
            ctx.state.head,
            delta.previous[fid],
            finding,
            delta.updates_by_id.get(fid),
            delta.responses_by_id.get(fid, []),
            ctx.cfg,
        )
        dump_json(out / f"{fid}-reply.json", ctx.gh.reply_review_comment(finding["comment_id"], body))
        if fid in delta.updates_by_id:
            update_finding_state(ctx.gh, finding)
        if finding["status"] == "resolved" and delta.previous[fid][0] != "resolved":
            ctx.gh.resolve_thread(finding["thread_id"])

    ctx.summary_id = save_summary(ctx.gh, ctx.state, ctx.summary_id, ctx.cfg, artifact=out / "summary.json")
    publish_gate(ctx.gh, ctx.state)
    dump_json(ctx.output / "state.json", ctx.state.to_dict())

    update_feedback(
        ctx.gh,
        ctx.feedback_comment_id,
        "TIP",
        f"Round {ctx.state.round_total} completed ({result['elapsed']}s)",
        f"Commit `{ctx.pr_head[:12]}` · [View summary]({ctx.summary_url}) · [View run]({ctx.run_url})",
        summary_title=f"Round {ctx.state.round_total} summary",
        summary=result["summary"],
    )
    return ctx.summary_id
