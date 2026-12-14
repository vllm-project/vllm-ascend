#!/usr/bin/env python3
"""Run the three-stage AI review on a GitHub pull request."""

from __future__ import annotations

import argparse
import base64
import fnmatch
import json
import os
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import regex as re
import yaml

AI_REVIEW_LABEL = "ai-review"
AI_REVIEW_PASSED_LABEL = "ai-review-passed"
MARKER_PREFIX = "<!-- ai-review-"
GUIDE_MARKER = "<!-- ai-review-guide -->"
SUMMARY_MARKER = "<!-- ai-review-summary -->"
NOTICE_MARKER = "<!-- ai-review-notice -->"
FINDING_MARKER = "<!-- ai-review-finding -->"
STATE_DATA_MARKER = "\n<!-- ai-review-state\n"
SEVERITIES = ("MUST-FIX", "SHOULD-FIX", "NIT")
MAX_ROUNDS = 15
REPLY_FOLD_CHARS = 300
REPLY_FOLD_LINES = 4
SUBAGENT_POLL_INTERVAL = 5
SUBAGENT_REPORT_INTERVAL = 30
DIFF_OPTIONS = ("--no-color", "--no-textconv", "--find-renames")
DOC_RULE_REVISION = "28a3d1d12245106ac0cba261c1c9700fb11e94ff"
DOC_RULE_DIRS = {
    "doc-quality": "skills/01.评估标准",
    "model-tutorial": "skills/模型教程",
    "feature-guide": "skills/特性指南（推理）",
}


# --- 1. Basic GitHub, Git and formatting helpers ---


def gh(endpoint, *args, payload=None):
    """Return the JSON response from the authenticated GitHub CLI."""
    command = ["gh", "api", endpoint, *args]
    if payload is not None:
        command.extend(["--input", "-"])
    response = subprocess.run(
        command, input=json.dumps(payload) if payload is not None else None, text=True, capture_output=True
    )
    if response.returncode:
        print(response.stderr, file=sys.stderr, end="")
        response.check_returncode()
    return json.loads(response.stdout) if response.stdout.strip() else None


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True)


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def project_url():
    return f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"


def actions_run_url():
    return f"{project_url()}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def parse_allowlist(text: str) -> set[str]:
    return {name for line in text.splitlines() if (name := line.partition("#")[0].strip())}


def remove_labels(repo, pr, labels, *names):
    for name in names:
        if name in labels:
            gh(f"{repo}/issues/{pr}/labels/{name}", "--method", "DELETE")


def commit_status(repo, head, status):
    gh(f"{repo}/statuses/{head}", payload={"state": status, "context": "ai-review", "target_url": actions_run_url()})


def comments(repo, resource, pr):
    """Read all comments in the issue timeline or in review threads."""
    pages = gh(f"{repo}/{resource}/{pr}/comments?per_page=100", "--paginate", "--slurp")
    return [comment for page in pages for comment in page]


def review_mutation(name, fields, **values):
    input_type = name[0].upper() + name[1:] + "Input"
    query = f"mutation($input: {input_type}!) {{ {name}(input: $input) {{ {fields} }} }}"
    return gh("graphql", payload={"query": query, "variables": {"input": values}})["data"][name]


def command_feedback(repo, comment_id, level, title, detail, *, focus=None, summary_title=None, summary=None):
    """Update the receipt on a command comment, retaining the command and planning reply."""
    marker = "\n\n<!-- ai-review-receipt -->\n"
    focus_marker = "\n\n<!-- ai-review-focus -->\n"
    endpoint = f"{repo}/issues/comments/{comment_id}"
    original, _, receipt = gh(endpoint)["body"].partition(marker)
    focus_block = (
        receipt.partition(focus_marker)[2]
        if focus is None
        else f"<details>\n<summary>Review focus</summary>\n\n{focus}\n</details>"
    )
    if summary is not None:
        sections = [f"---\n**AI Review · {title}** · {detail}"]
        if focus_block:
            sections.append(focus_block)
        sections.append(f"<details>\n<summary>{summary_title}</summary>\n\n{summary}\n</details>")
        body = original + marker + "\n\n".join(sections)
    else:
        alert = f"---\n> [!{level}]\n> **AI Review · {title}**\n>\n> {detail}"
        body = original + marker + alert + (focus_marker + focus_block if focus_block else "")
    return gh(endpoint, "--method", "PATCH", payload={"body": body})


def reply_to_finding(repo, pr, finding, body):
    return gh(f"{repo}/pulls/{pr}/comments/{finding['comment_id']}/replies", payload={"body": body})


# --- 2. State, summary board and gate ---


def empty_state():
    return {
        "head": "",
        "round_total": 0,
        "budget_used": 0,
        "findings": [],
        "round_history": [],
        "last_review": None,
    }


def review_passed(state):
    return not any(f["severity"] == "MUST-FIX" and f["status"] == "open" for f in state["findings"])


def badge(severity):
    url = f"{project_url()}/raw/{os.environ['GITHUB_SHA']}/.github/agent-review/badges/{severity.lower()}.svg"
    return f"![{severity}]({url})"


def load_state(repo, pr, bot_id):
    """Read the latest summary board and startup guide for this PR."""
    state = empty_state()
    guide_id = None
    summary_id = None
    for comment in comments(repo, "issues", pr):
        if (comment["user"] or {}).get("id") != bot_id:
            continue
        body = comment["body"]
        if body.startswith(GUIDE_MARKER):
            guide_id = comment["id"]
        elif body.startswith(SUMMARY_MARKER):
            data = body.rsplit(STATE_DATA_MARKER, 1)[1].removesuffix("\n-->")
            state = empty_state() | json.loads(data)
            summary_id = comment["id"]
    if guide_id is not None:
        state["guide_id"] = guide_id
    return summary_id, state


def summary_banner(repo, summary_id, level, message):
    """Change the banner above the existing board, preserving its published state."""
    endpoint = f"{repo}/issues/comments/{summary_id}"
    _, heading, content = gh(endpoint)["body"].partition("## 🤖 AI review")
    body = f"{SUMMARY_MARKER}\n\n> [!{level}]\n> {message}\n\n{heading}{content}"
    gh(endpoint, "--method", "PATCH", payload={"body": body})


def save_summary(repo, pr, state, summary_id, *, artifact=None):
    """Render all finding states on one board with the persisted state block."""
    by_id = {f["id"]: f for f in state["findings"]}
    pr_url = f"{project_url()}/pull/{pr}"

    def link(fid):
        url = by_id[fid].get("url")
        return f"[{fid}]({url})" if url else fid

    status = "Review passed" if review_passed(state) else "Changes needed"
    last = state["last_review"] or {}
    elapsed = f" · {last['elapsed']}s" if "elapsed" in last else ""
    lines = [
        f"## 🤖 AI review · {status}",
        "",
        f"Round {state['round_total']} (quota {state['budget_used']}/{MAX_ROUNDS}) · Head `{state['head'][:12]}`"
        f"{elapsed} · [View run]({actions_run_url()})",
        "",
    ]
    if by_id:
        lines.extend(["| Severity | Open | Resolved | Waived |", "| --- | ---: | ---: | ---: |"])
        for severity in SEVERITIES:
            counts = Counter(f["status"] for f in by_id.values() if f["severity"] == severity)
            lines.append(f"| {badge(severity)} | {counts['open']} | {counts['resolved']} | {counts['waived']} |")

    for kind in ("open", "resolved", "waived"):
        group = [f for f in by_id.values() if f["status"] == kind]
        if not group:
            continue
        heading = f"{kind.title()} Findings ({len(group)})"
        if kind == "open":
            lines.extend(["", f"### {heading}", ""])
        else:
            lines.extend(["", "<details>", f"<summary>{heading}</summary>", ""])
        columns = ["ID", "Severity", "Title", "Location"]
        if kind != "open":
            columns.append("Round" if kind == "resolved" else "Waived by")
        lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"])
        for f in group:
            location = f["path"]
            if f.get("line") and f.get("anchor_kind") != "file":
                location += f":{f['line']}"
            cells = [link(f["id"]), badge(f["severity"]), f.get("title") or f["rule"], f"`{location}`"]
            if kind == "resolved":
                cells.append(
                    next((r["label"] for r in reversed(state["round_history"]) if f["id"] in r["resolved"]), "—")
                )
            elif kind == "waived":
                cells.append(f"`{f['waived_by']}`")
            lines.append("| " + " | ".join(c.replace("|", r"\|").replace("\n", " ") for c in cells) + " |")
        if kind != "open":
            lines.extend(["", "</details>"])
    if history := state["round_history"]:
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
            for change in ("new", "resolved", "waived", "reopened"):
                cells.append(", ".join(link(fid) for fid in row[change]) or "—")
            lines.append("| " + " | ".join([*cells, str(row["open"])]) + " |")
        lines.extend(["", "</details>"])
    if state.get("guide_id"):
        lines.extend(["", f"<sub>[AI Review guide]({pr_url}#issuecomment-{state['guide_id']})</sub>"])
    data = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e")
    body = f"{SUMMARY_MARKER}\n\n" + "\n".join(lines) + f"{STATE_DATA_MARKER}{data}\n-->"
    if summary_id is None:
        comment = gh(f"{repo}/issues/{pr}/comments", payload={"body": body})
    else:
        comment = gh(f"{repo}/issues/comments/{summary_id}", "--method", "PATCH", payload={"body": body})
    if artifact:
        dump_json(artifact, comment)
    return comment["id"]


def round_changes(state, before, label, comment_url):
    """Append one row to the round history table."""
    row = {
        "label": label,
        "comment_url": comment_url,
        "new": [],
        "resolved": [],
        "waived": [],
        "reopened": [],
        "open": 0,
    }
    for f in state["findings"]:
        fid, status = f["id"], f["status"]
        if fid not in before:
            row["new"].append(fid)
        elif status != before[fid]:
            row["reopened" if status == "open" else status].append(fid)
        row["open"] += status == "open"
    state["round_history"].append(row)


def publish_gate(repo, pr, state):
    """Apply the pass label and commit status for the reviewed head."""
    if review_passed(state):
        gh(f"{repo}/issues/{pr}/labels", payload={"labels": [AI_REVIEW_PASSED_LABEL]})
        commit_status(repo, state["head"], "success")
    else:
        commit_status(repo, state["head"], "failure")


# --- 3. Authorize events and handle lightweight actions ---


def waive_findings(repo, pr, current_head, comment_url, state, summary_id, selector, reason, actor):
    """Waive matching open findings, resolve their threads and update the board; gate only the reviewed head."""
    selected = [f for f in state["findings"] if f["status"] == "open" and selector in ("all", f["id"])]
    if not summary_id or not selected:
        return False
    before = {f["id"]: f["status"] for f in state["findings"]}
    for f in selected:
        reply_to_finding(repo, pr, f, f"**Waived by `{actor}`**\n\n{reason}")
        review_mutation("resolveReviewThread", "thread { id }", threadId=f["thread_id"])
        f.update(status="waived", evidence=reason, waived_by=actor)
    round_changes(state, before, f"After R{state['round_total']} (manual)", comment_url)
    save_summary(repo, pr, state, summary_id)
    if current_head == state["head"]:
        publish_gate(repo, pr, state)
    return True


def clean_review_comments(repo, pr, labels, bot_id):
    """Delete all AI review issue comments and review threads on this PR."""
    issue_count = 0
    for comment in comments(repo, "issues", pr):
        if (comment["user"] or {}).get("id") == bot_id and comment["body"].startswith(MARKER_PREFIX):
            gh(f"{repo}/issues/comments/{comment['id']}", "--method", "DELETE")
            issue_count += 1

    pull_comments = comments(repo, "pulls", pr)
    ai_roots = {
        comment["id"]
        for comment in pull_comments
        if (comment["user"] or {}).get("id") == bot_id and comment["body"].startswith(FINDING_MARKER)
    }
    replies = [c for c in pull_comments if c.get("in_reply_to_id") in ai_roots]
    roots = [c for c in pull_comments if c["id"] in ai_roots]
    for comment in [*replies, *roots]:
        gh(f"{repo}/pulls/comments/{comment['id']}", "--method", "DELETE")
    remove_labels(repo, pr, labels, AI_REVIEW_PASSED_LABEL)
    return issue_count, len(replies) + len(roots)


def authorize(repo, event, workspace):
    """Authorize events, complete lightweight actions immediately, and queue AI review runs."""
    actor = event["sender"]["login"]
    comment = event.get("comment")
    argument = ""
    if comment:
        pr = event["issue"]["number"]
        parts = comment["body"].strip().split(maxsplit=1)
        command = parts[0]
        if event["sender"]["type"] == "Bot" or command not in (
            "/ai-review",
            "/ai-review-waive",
            "/ai-review-restart",
            "/ai-review-clean",
        ):
            return
        argument = parts[1].strip() if len(parts) == 2 else ""
    else:
        pr = event["pull_request"]["number"]
        command = event["action"]

    pull = gh(f"{repo}/pulls/{pr}")
    if pull["state"] != "open":
        return
    labels = {label["name"] for label in pull["labels"]}
    enabled = AI_REVIEW_LABEL in labels
    if command == "synchronize":
        remove_labels(repo, pr, labels, AI_REVIEW_PASSED_LABEL)
        return
    if command == "unlabeled":
        if not enabled:
            remove_labels(repo, pr, labels, AI_REVIEW_PASSED_LABEL)
            commit_status(repo, pull["head"]["sha"], "error")
        return

    listed = actor in parse_allowlist((workspace / ".github/agent-review/allowlist.txt").read_text())
    if command == "labeled":
        if not enabled:
            return
        if not listed:
            remove_labels(repo, pr, labels, AI_REVIEW_LABEL)
            gh(
                f"{repo}/issues/{pr}/comments",
                payload={
                    "body": f"{NOTICE_MARKER}\n> [!WARNING]\n> Only an allowlisted operator can enable AI review."
                },
            )
            return
        bot_id = gh("user")["id"]
        summary_id, state = load_state(repo, pr, bot_id)
        if summary_id:
            state["budget_used"] = 0
            save_summary(repo, pr, state, summary_id)
            return
        allowlist_url = f"{project_url()}/blob/{os.environ['GITHUB_SHA']}/.github/agent-review/allowlist.txt"
        guide = (
            f"{GUIDE_MARKER}\n"
            "> [!NOTE]\n"
            f"> **AI Review started** for @{pull['user']['login']} (enabled by `{actor}`)"
            f" · [View run]({actions_run_url()})\n\n"
            "<details>\n"
            "<summary>How to use AI Review</summary>\n\n"
            "**Quick workflow**\n\n"
            "1. **Round 1 runs automatically** and posts each finding as an inline thread.\n"
            "2. **Push fixes or reply in a thread** if you disagree or want to add context.\n"
            "3. **Comment `/ai-review`** to run the next round (pushing commits alone won't trigger a review).\n\n"
            "**Commands**\n\n"
            "| Command | What it does | Who |\n"
            "| --- | --- | --- |\n"
            "| `/ai-review` *(optional `<focus>`)* | **Run the next round.** `<focus>` is optional — "
            "add a note to focus on a file or question (e.g. `/ai-review check error handling`). "
            "| Author / Allowlist |\n"
            "| `/ai-review-waive <ID> <reason>` | **Waive open finding(s)** (use `all` for all); "
            "**reason is required** (e.g. `/ai-review-waive F001 intentional`). | Author / Allowlist |\n"
            "| `/ai-review-restart` *(optional `<focus>`)* | **Start over from Round 1**, "
            "ignoring prior rounds. | Allowlist only |\n"
            "| `/ai-review-clean` | **Delete all AI review comments** and reset state on this PR. "
            "| Allowlist only |\n\n"
            f"- **Allowlist:** See [allowlisted operators]({allowlist_url}).\n"
            "- **Round quota:** Re-applying `ai-review` resets the quota without running a new round.\n"
            "</details>"
        )
        guide_id = gh(f"{repo}/issues/{pr}/comments", payload={"body": guide})["id"]
        return {"pr": pr, "command": command, "argument": "", "actor": actor, "guide_id": guide_id}

    if command == "/ai-review-clean":
        if not listed:
            command_feedback(
                repo,
                comment["id"],
                "CAUTION",
                "Permission denied",
                "Only an allowlisted operator can use this command.",
            )
            return
        bot_id = gh("user")["id"]
        issue_count, review_count = clean_review_comments(repo, pr, labels, bot_id)
        command_feedback(
            repo,
            comment["id"],
            "TIP",
            "Cleaned",
            f"Removed {issue_count} issue comment(s) and {review_count} review comment(s).",
        )
        return

    if command == "/ai-review-restart" and not listed:
        command_feedback(
            repo, comment["id"], "CAUTION", "Permission denied", "Only an allowlisted operator can use this command."
        )
        return
    if not listed and actor != pull["user"]["login"]:
        command_feedback(
            repo,
            comment["id"],
            "CAUTION",
            "Permission denied",
            "Only the PR author or an allowlisted operator can use this command.",
        )
        return
    if not enabled:
        command_feedback(
            repo, comment["id"], "WARNING", "Not enabled", "Ask an allowlisted operator to apply the `ai-review` label."
        )
        return

    if command == "/ai-review-waive":
        selector, _, reason = argument.partition(" ")
        reason = reason.strip()
        if not reason:
            command_feedback(
                repo, comment["id"], "WARNING", "Waiver rejected", "Provide a finding ID or `all` and a reason."
            )
            return
        bot_id = gh("user")["id"]
        summary_id, state = load_state(repo, pr, bot_id)
        if waive_findings(
            repo, pr, pull["head"]["sha"], comment["html_url"], state, summary_id, selector, reason, actor
        ):
            command_feedback(
                repo,
                comment["id"],
                "TIP",
                f"Waiver applied to `{selector}`",
                f"[View summary]({project_url()}/pull/{pr}#issuecomment-{summary_id})",
            )
        else:
            command_feedback(repo, comment["id"], "WARNING", "Waiver rejected", "No matching open finding to waive.")
        return

    if command == "/ai-review-restart":
        title = "Queued (restart)"
    else:
        title = "Queued (with focus note)" if argument else "Queued"
    command_feedback(
        repo,
        comment["id"],
        "NOTE",
        title,
        f"Current head `{pull['head']['sha'][:12]}` · [View run]({actions_run_url()})",
    )
    return {
        "pr": pr,
        "command": command,
        "argument": argument,
        "actor": actor,
        "comment_id": comment["id"],
        "comment_url": comment["html_url"],
    }


# --- 4. Collect thread interactions and freeze PR source context ---


def collect_interactions(repo, pr, state, bot_id, operator_note=None):
    """Collect each finding's full thread conversation and human replies after the bot's last reply."""
    findings = {f["id"]: {**f, "thread": [], "pending_comments": []} for f in state["findings"]}
    if findings:
        roots = {f["comment_id"]: f["id"] for f in findings.values() if f.get("comment_id")}
        by_finding = {fid: [] for fid in findings}
        for comment in sorted(comments(repo, "pulls", pr), key=lambda c: c["id"]):
            user = comment["user"]
            fid = roots.get(comment.get("in_reply_to_id"))
            if not fid or not user or (user["type"] == "Bot" and user["id"] != bot_id):
                continue
            is_bot = user["id"] == bot_id
            by_finding[fid].append(
                {
                    "key": f"review:{comment['id']}",
                    "id": comment["id"],
                    "role": "bot" if is_bot else "human",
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
    return {
        "round": state["round_total"] + 1,
        "operator_note": operator_note,
        "last_published_review": state["last_review"] or {},
        "findings": list(findings.values()),
        "required_finding_ids": [f["id"] for f in findings.values() if f["pending_comments"]],
    }


def matching_domains(registry, paths):
    """Select the checklists whose path patterns apply to these files."""
    return [
        domain["name"]
        for domain in registry
        if any(fnmatch.fnmatchcase(path, pattern) for path in paths for pattern in domain["paths"])
    ]


def changed_files(repo, old, new, *paths):
    """Read both names of a rename directly from Git's NUL-delimited records."""
    args = ["git", "-C", repo, "--literal-pathspecs", "diff", "--no-ext-diff", *DIFF_OPTIONS]
    args.extend(["--name-status", "-z", old, new, "--", *paths])
    fields = iter(os.fsdecode(subprocess.check_output(args)).split("\0")[:-1])
    files = []
    for status in fields:
        path = next(fields)
        if status.startswith(("R", "C")):
            files.append({"status": status, "old_path": path, "path": next(fields)})
        else:
            files.append({"status": status, "path": path})
    return files


def python_symbols(repo, parser, entry, old, new, gaps):
    """Locate changed Python definitions on the old and new sides of this file's patch."""
    path = entry["path"]
    old_path = entry.get("old_path", path)
    status = entry["status"]
    revisions = [f"{old}:{old_path}", f"{new}:{path}"]
    if status in ("A", "D"):
        revisions = ["--no-renames", old, new, "--", path]
    cmd = ["git", "-C", repo, "--literal-pathspecs"]
    patch = subprocess.check_output([*cmd, "diff", "--no-textconv", "--no-ext-diff", "-U0", *revisions])
    hunks = re.findall(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", patch, re.M)
    scopes = {"old": [], "new": []}

    def visit(node, parents, spans, found):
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
                anchor_only = all(count == 0 for _, count in matching)
                found.append(({"name": ".".join(parents), "start": start, "end": end}, anchor_only))
        for child in definition.named_children:
            visit(child, parents, spans, found)

    for side, ref, name, offset in (("old", old, old_path, 0), ("new", new, path, 2)):
        if not name.endswith(".py") or (side == "old" and status == "A") or (side == "new" and status == "D"):
            continue
        source = subprocess.check_output([*cmd, "cat-file", "blob", f"{ref}:{name}"])
        root = parser.parse(source).root_node
        if root.has_error:
            gaps.append(f"Incomplete Python syntax tree at {ref}:{name}")
        spans = [(int(h[offset]), int(h[offset + 1] or b"1")) for h in hunks]
        visit(root, (), spans, scopes[side])

    result = {"path": path}
    for side, other in (("old", "new"), ("new", "old")):
        touched = {scope["name"] for scope, anchor_only in scopes[other] if not anchor_only}
        result[side + "_symbols"] = [
            scope for scope, anchor_only in scopes[side] if not anchor_only or scope["name"] in touched
        ]
    return result


def write_structural_diff(repo, old, new, destination):
    """Write the Difftastic structural view for this revision pair."""
    cmd = ["git", "-C", repo, "-c", "diff.external=difft --color=never --display=inline --"]
    with destination.open("wb") as stream:
        subprocess.run([*cmd, "diff", "--ext-diff", *DIFF_OPTIONS, old, new], stdout=stream, check=True)


def extract_python_symbols(repo, files, old, new, gaps):
    """Index changed Python definitions for all Python entries in this diff."""
    py_entries = [entry for entry in files if any(entry[k].endswith(".py") for k in ("path", "old_path") if k in entry)]
    if not py_entries:
        return []
    import tree_sitter_python
    from tree_sitter import Language, Parser

    parser = Parser(Language(tree_sitter_python.language()))
    return [python_symbols(repo, parser, entry, old, new, gaps) for entry in py_entries]


def diff_artifacts(repo, context, name, old, new, registry, gaps):
    """Save the authoritative patch, structural view, routed file list and Python scope index."""
    directory = context / name
    directory.mkdir()
    cmd = ["git", "-C", repo]
    with (directory / "raw.diff").open("wb") as stream:
        subprocess.run(
            [*cmd, "-c", "core.quotePath=false", "diff", "--dst-prefix=b/", "--no-ext-diff", *DIFF_OPTIONS, old, new],
            stdout=stream,
            check=True,
        )
    write_structural_diff(repo, old, new, directory / "structural.diff")
    files = changed_files(repo, old, new)
    for entry in files:
        paths = [entry[key] for key in ("path", "old_path") if key in entry]
        entry["domains"] = matching_domains(registry, paths) or ["general"]
    dump_json(directory / "symbols.json", extract_python_symbols(repo, files, old, new, gaps))
    return {
        "raw_diff": f"{name}/raw.diff",
        "structural_diff": f"{name}/structural.diff",
        "symbols": f"{name}/symbols.json",
        "changed_files": files,
    }


def have_previous_commit(repo, sha):
    """A previous head can be absent after a force push. Try fetching that exact object."""
    cmd = ["git", "-C", repo]
    if subprocess.run([*cmd, "cat-file", "-e", f"{sha}^{{commit}}"], stderr=subprocess.DEVNULL).returncode == 0:
        return True
    return subprocess.run([*cmd, "fetch", "--no-tags", "origin", sha]).returncode == 0


def required_review_paths(pr_files, round_files, changed_rule_files, doc_rule_changed):
    """Select the minimum current PR paths to review. The preprocessor can assign additional paths."""
    all_paths = sorted(entry["path"] for entry in pr_files)
    if round_files is None:
        return all_paths
    rules = [path.removeprefix(".github/agent-review/") for path in changed_rule_files]
    if any(rule == "domains.yaml" or rule.startswith(("L0/", "L1/", "prompts/")) for rule in rules):
        return all_paths

    domains = {rule.split("/")[1] for rule in rules if rule.startswith("L2/")}
    if doc_rule_changed:
        domains.update(DOC_RULE_DIRS)
    touched = {entry["path"] for entry in round_files}
    touched.update(entry["old_path"] for entry in round_files if entry["status"].startswith("R"))
    return sorted(
        entry["path"]
        for entry in pr_files
        if entry["path"] in touched or entry.get("old_path") in touched or domains.intersection(entry["domains"])
    )


def collect_context(repo: Path, output: Path, sources: Path, pull: dict, state: dict, interactions: dict) -> dict:
    """Freeze current source, compare the last published snapshot, then index the evidence for the agents."""
    repo, output = repo.resolve(), output.resolve()
    context = output / "context"
    context.mkdir(parents=True)
    dump_json(context / "interactions.json", interactions)

    repo_base, pr_head = pull["base"]["sha"], pull["head"]["sha"]
    git(repo, "fetch", "--no-tags", "origin", repo_base, pr_head)
    pr_base = git(repo, "merge-base", repo_base, pr_head).strip()
    git(repo, "worktree", "add", "--detach", str(sources / "head"), pr_head)
    pin_file = "vllm-release-tag.commit" if pull["base"]["ref"].startswith("releases/") else "vllm-main-verified.commit"
    upstream_sha = git(repo, "show", f"{pr_head}:.github/{pin_file}").strip()
    if not re.fullmatch("[0-9a-f]{40}", upstream_sha):
        upstream_sha = gh(f"repos/vllm-project/vllm/commits/{quote(upstream_sha, safe='')}")["sha"]
    upstream = sources / "vllm"
    git(sources, "init", "-q", str(upstream))
    git(upstream, "fetch", "--depth=1", "https://github.com/vllm-project/vllm.git", upstream_sha)
    git(upstream, "checkout", "--detach", "FETCH_HEAD")

    kb = context / "knowledge_base"
    shutil.copytree(repo / ".github/agent-review", kb)
    (kb / "context/AGENTS.md").write_text(git(repo, "show", "HEAD:AGENTS.md"))
    registry = yaml.safe_load((kb / "domains.yaml").read_text())["domains"]
    gaps = []
    pr = diff_artifacts(repo, context, "pr", pr_base, pr_head, registry, gaps)
    code = {"pr": pr, "round": None, "baseline": None}
    current = {
        "repo_base": repo_base,
        "pr_base": pr_base,
        "pr_head": pr_head,
        "head_tree": git(repo, "rev-parse", f"{pr_head}^{{tree}}").strip(),
        "upstream": upstream_sha,
        "knowledge_base_revision": git(repo, "rev-parse", "HEAD").strip(),
        "doc_rule_revision": DOC_RULE_REVISION,
    }
    last_review = state.get("last_review") or {}
    previous = last_review.get("snapshot")
    comparison = {"strategy": "initial", "exact_round_delta_available": False}
    round_files = None
    if previous:
        for key in ("repo_base", "pr_base", "pr_head", "head_tree", "upstream"):
            comparison[key + "_changed"] = previous[key] != current[key]
        comparison["doc_rule_changed"] = previous["doc_rule_revision"] != DOC_RULE_REVISION

        old_kb, new_kb = previous["knowledge_base_revision"], current["knowledge_base_revision"]
        rule_files = []
        if old_kb != new_kb:
            parts = ("domains.yaml", "L0", "L1", "L2", "context", "prompts")
            paths = ["AGENTS.md"] + [f".github/agent-review/{part}" for part in parts]
            changes = git(repo, "diff", "--name-only", "--no-renames", "-z", old_kb, new_kb, "--", *paths)
            rule_files = changes.split("\0")[:-1]
        comparison["changed_rule_files"] = rule_files

    if previous and have_previous_commit(repo, previous["pr_head"]):
        old_head, old_base = previous["pr_head"], previous["pr_base"]
        if old_base == pr_base:
            comparison["strategy"] = "direct" if comparison["head_tree_changed"] else "unchanged"
            comparison["exact_round_delta_available"] = True
            code["round"] = diff_artifacts(repo, context, "round", old_head, pr_head, registry, gaps)
            round_files = code["round"]["changed_files"]
        else:
            comparison["strategy"] = "baseline_changed"
            baseline = context / "baseline"
            baseline.mkdir()
            previous_files = changed_files(repo, old_base, old_head)
            current_paths = {entry["path"] for entry in pr["changed_files"]}
            dropped_paths = set()
            for entry in previous_files:
                if entry["path"] not in current_paths:
                    dropped_paths.add(entry["path"])
                    if entry["status"].startswith("R") and entry["old_path"] not in current_paths:
                        dropped_paths.add(entry["old_path"])
            both_rounds = [*pr["changed_files"], *previous_files]
            pr_paths = sorted({f[key] for f in both_rounds for key in ("old_path", "path") if key in f})
            diff = ["git", "-C", repo, "--literal-pathspecs", "diff", "--no-ext-diff", *DIFF_OPTIONS]
            for name, left, right in (
                ("previous_pr.diff", old_base, old_head),
                ("base.diff", old_base, pr_base),
                ("heads.diff", old_head, pr_head),
            ):
                with (baseline / name).open("wb") as stream:
                    if pr_paths:
                        subprocess.run([*diff, left, right, "--", *pr_paths], stdout=stream, check=True)
            base_files = changed_files(repo, old_base, pr_base)
            round_files = list(base_files)
            if pr_paths:
                round_files.extend(changed_files(repo, old_head, pr_head, *pr_paths))
            dump_json(baseline / "changed_files.json", base_files)
            code["baseline"] = {
                "previous_pr_diff": "baseline/previous_pr.diff",
                "base_diff": "baseline/base.diff",
                "head_diff": "baseline/heads.diff",
                "changed_files": "baseline/changed_files.json",
                "dropped_paths": sorted(dropped_paths),
            }
    elif last_review:
        comparison["strategy"] = "unavailable"
        gaps.append("Previous Git history or snapshot unavailable; use the complete PR diff.")

    required_paths = required_review_paths(
        pr["changed_files"],
        round_files,
        comparison.get("changed_rule_files", []),
        comparison.get("doc_rule_changed", False),
    )

    domains = {name for entry in pr["changed_files"] for name in entry["domains"]}
    history_paths = [f["path"] for f in interactions["findings"] if f["status"] != "waived" or f["pending_comments"]]
    if domains.union(matching_domains(registry, history_paths)).intersection(DOC_RULE_DIRS):
        doc_repo = sources / "doc-quality"
        git(sources, "init", "-q", "--bare", str(doc_repo))
        credentials = f"{os.environ['DOC_QUALITY_USERNAME']}:{os.environ['DOC_QUALITY_TOKEN']}"
        auth = "Authorization: Basic " + base64.b64encode(credentials.encode()).decode()
        subprocess.run(
            [
                "git",
                "-C",
                doc_repo,
                "--config-env=http.extraHeader=GITCODE_AUTH",
                "fetch",
                "--depth=1",
                "https://gitcode.com/ascend-ci/doc-quality.git",
                DOC_RULE_REVISION,
            ],
            env={**os.environ, "GITCODE_AUTH": auth},
            check=True,
        )
        for domain, source in DOC_RULE_DIRS.items():
            destination = kb / "L2" / domain / "upstream"
            destination.mkdir(parents=True, exist_ok=True)
            git(doc_repo, f"--work-tree={destination}", "checkout", f"FETCH_HEAD:{source}", "--", ".")

    rule_index = []
    for pattern in ("L0/*.md", "L1/*.md", "L2/*/checklist.md", "L2/*/lessons/*.md"):
        for path in sorted(kb.glob(pattern)):
            rules = re.findall(r"^-\s+`([\w-]+#\w[\w-]*)`", path.read_text(), re.M)
            rule_index.append({"path": path.relative_to(kb).as_posix(), "rules": rules})

    manifest = {
        "review": {
            "pr_number": pull["number"],
            "title": pull["title"],
            "description": pull["body"] or "",
            "round": state["round_total"] + 1,
        },
        "repository": {"path": str(repo), "head_worktree": str(sources / "head"), "upstream_path": str(upstream)},
        "snapshots": {"current": current, "previous": previous},
        "comparison": comparison,
        "code": code,
        "required_paths": required_paths,
        "knowledge_base": {
            "path": str(kb),
            "architecture": "context/architecture.md",
            "matched_domains": sorted(domains),
            "rule_index": rule_index,
        },
        "interaction": {
            "path": "interactions.json",
            "required_finding_ids": interactions["required_finding_ids"],
            "pending_comment_keys": [c["key"] for f in interactions["findings"] for c in f["pending_comments"]],
        },
        "context_gaps": gaps,
    }
    dump_json(context / "manifest.json", manifest)
    return manifest


# --- 5. Run the three agent stages and validate stage outputs ---


def format_elapsed(started):
    """Format elapsed seconds as MM:SS for CI progress logs."""
    secs = max(0, int(time.monotonic() - started))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def format_tool_call(tool, args, run_dir):
    """Return a concise single-line summary of a DSH tool call."""
    if not isinstance(args, dict):
        return tool
    if tool == "subagent":
        name = args.get("name", "subagent")
        desc = " ".join(str(args.get("description", "")).split())
        return f"subagent {name}: {desc[:80]}" if desc else f"subagent {name}"
    if tool in ("read", "write", "edit") and args.get("file_path"):
        path = Path(str(args["file_path"]))
        for base in (run_dir, run_dir.resolve()):
            if path.is_relative_to(base):
                return f"{tool} {path.relative_to(base)}"
        return f"{tool} {'/'.join(path.parts[-3:])}"
    if tool == "bash":
        detail = " ".join(str(args.get("description") or args.get("command") or "").split())
        return f"bash {detail[:80]}" if detail else "bash"
    if tool in ("grep", "glob") and args.get("pattern"):
        return f"{tool} {str(args['pattern'])[:60]}"
    return tool


def poll_subagents(sessions_dir, children, names, stage_name, started, next_report):
    """Incrementally read child DSH sessions, reporting completions and periodic progress."""
    if not sessions_dir.exists():
        return next_report
    for path in sorted(sessions_dir.rglob("session.v4.jsonl")):
        info = children.setdefault(
            path,
            {
                "offset": 0,
                "buf": b"",
                "is_subagent": None,
                "name": "",
                "step": 0,
                "tool": "",
                "done": False,
                "reported": False,
            },
        )
        if info["is_subagent"] is False:
            continue
        with path.open("rb") as fh:
            fh.seek(info["offset"])
            chunk = fh.read()
        if chunk:
            info["offset"] += len(chunk)
            info["buf"] += chunk
            while b"\n" in info["buf"]:
                raw, info["buf"] = info["buf"].split(b"\n", 1)
                if not raw.strip():
                    continue
                ev = json.loads(raw.decode("utf-8", errors="replace"))
                kind = ev.get("type")
                data = ev.get("data") or {}
                if kind == "session":
                    info["is_subagent"] = ev.get("origin") == "subagent"
                    if not info["is_subagent"]:
                        break
                elif kind == "subagent/descriptor":
                    label = data.get("label", "")
                    info["name"] = names.get(label) or label[:24] or path.parent.name[:8]
                elif kind == "turn/start":
                    info["done"] = False
                    info["reported"] = False
                elif kind == "step/start":
                    info["step"] = data.get("step", info["step"])
                elif kind == "tool/call":
                    info["tool"] = data.get("name", info["tool"])
                elif kind == "turn/end":
                    info["done"] = True
        if info["is_subagent"] and info["done"] and not info["reported"]:
            info["reported"] = True
            name = info["name"] or path.parent.name[:8]
            print(f"[{stage_name} {format_elapsed(started)}] ✓ {name} done ({info['step']} steps)", flush=True)

    now = time.monotonic()
    subagents = [c for c in children.values() if c["is_subagent"]]
    if subagents and now >= next_report:
        running = sorted((c for c in subagents if not c["done"]), key=lambda c: c["name"])
        if running:
            done_count = len(subagents) - len(running)
            parts = [
                f"{c['name']}: step {c['step']} ({c['tool']})" if c["tool"] else f"{c['name']}: step {c['step']}"
                for c in running
            ]
            print(
                f"[{stage_name} {format_elapsed(started)}] ({done_count}/{len(subagents)} done) {' | '.join(parts)}",
                flush=True,
            )
        return now + SUBAGENT_REPORT_INTERVAL
    return next_report


def run_agent(stage: Path, prompt: str, effort: str, max_reviewers: int = 0):
    """Save the exact model input, output and native sessions, including each child and its reasoning events."""
    stage.mkdir(parents=True)
    model = os.environ["AI_REVIEW_MODEL"]
    provider = "ai-review-gateway"
    gateway = {
        "api": "openai-completions",
        "apiKeyEnv": "AI_REVIEW_KEY",
        "baseURL": os.environ["AI_REVIEW_API"],
        "compat": {"thinkingFormat": "deepseek", "supportsReasoningEffort": True},
        "models": [{"id": model, "reasoningEfforts": {"low": "low", "high": "high"}}],
    }
    patch = [
        {"id": "agent-default-model", "config": {"provider": provider, "model": model, "reasoningEffort": effort}},
        {"id": "llm-pi-ai", "config": {"providers": {provider: gateway}}},
        {"id": "session-persistence-jsonl", "config": {"root": str(stage / "sessions"), "compression": "none"}},
        {"id": "agent-instructions", "disabled": True},
        {"id": "session-title-llm", "disabled": True},
        {"id": "tool-web", "disabled": True},
        {"id": "tool-subagent-fork", "disabled": True},
        {"id": "tool-agent-team", "disabled": True},
        {"id": "tool-subagent", "disabled": not max_reviewers},
    ]
    if max_reviewers:
        patch.append({"id": "subagent", "config": {"maxActiveSubagents": max_reviewers, "maxDepth": 1}})
    dump_json(stage / "patch.yml", patch)
    prompt_path = stage / "prompt.md"
    prompt_path.write_text(prompt)
    command = [
        "dsh",
        "--profile",
        "headless",
        "--patch",
        str(stage / "patch.yml"),
        "--permission-mode",
        "workspace-write",
        "--json",
        "-",
    ]
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(stage),
        "DSH_HOME": str(stage / "dsh"),
        "AI_REVIEW_KEY": os.environ["AI_REVIEW_KEY"],
        "DEEPSEEK_API_KEY": "boot-gate-placeholder",
    }
    events = stage / "events.jsonl"
    stderr_log = stage / "stderr.log"
    started = time.monotonic()
    step = 0
    last_line = ""
    subagent_names = {}
    children = {}
    next_poll = started + SUBAGENT_POLL_INTERVAL
    next_report = started + SUBAGENT_REPORT_INTERVAL
    sessions_dir = stage / "sessions"

    def handle_line(raw_line):
        nonlocal step, last_line
        line = raw_line.decode("utf-8", errors="replace")
        if not line.strip():
            return
        last_line = line
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return
        kind = event.get("type")
        if kind == "status" and event.get("phase") in ("step_start", "step_end"):
            step = event.get("step", step)
        elif kind == "tool_call":
            tool = event.get("tool", "")
            args = event.get("input") or {}
            if tool == "subagent" and isinstance(args, dict) and args.get("description") and args.get("name"):
                subagent_names[args["description"]] = args["name"]
            prefix = f"step {step} · " if step else ""
            summary = format_tool_call(tool, args, stage.parent)
            print(f"[{stage.name} {format_elapsed(started)}] {prefix}{summary}", flush=True)
        elif kind == "final":
            reason = (event.get("reason") or {}).get("kind", "finished")
            steps = f" ({step} steps)" if step else ""
            print(f"[{stage.name} {format_elapsed(started)}] {reason}{steps}", flush=True)

    print(f"::group::Running {stage.name} ({model}, {effort})", flush=True)
    try:
        with prompt_path.open("rb") as stdin, events.open("wb") as stdout_file, stderr_log.open("wb") as stderr:
            proc = subprocess.Popen(command, cwd=stage, env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=stderr)
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            buf = b""
            while True:
                ready, _, _ = select.select([fd], [], [], SUBAGENT_POLL_INTERVAL if max_reviewers else None)
                if ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        stdout_file.write(raw + b"\n")
                        stdout_file.flush()
                        handle_line(raw)
                if max_reviewers and (not ready or time.monotonic() >= next_poll):
                    next_report = poll_subagents(
                        sessions_dir, children, subagent_names, stage.name, started, next_report
                    )
                    next_poll = time.monotonic() + SUBAGENT_POLL_INTERVAL
            if buf:
                stdout_file.write(buf)
                stdout_file.flush()
                handle_line(buf)
            if max_reviewers:
                poll_subagents(sessions_dir, children, subagent_names, stage.name, started, float("inf"))
            proc.stdout.close()
            returncode = proc.wait()
    finally:
        print("::endgroup::", flush=True)

    if returncode:
        print(stderr_log.read_text(), file=sys.stderr, end="")
        raise subprocess.CalledProcessError(returncode, command)
    if not last_line:
        raise RuntimeError(f"{stage.name} emitted no DSH events. See {stderr_log}")
    final = json.loads(last_line)
    if final["type"] != "final":
        raise RuntimeError(f"{stage.name} exited without a final DSH event. See {events}")
    (stage / "answer.txt").write_text(final["text"])
    if final["reason"]["kind"] != "completed":
        raise RuntimeError(f"{stage.name} ended with {final['reason']}")


def check_coverage(label, actual, expected):
    """Show the missing or repeated IDs so the agent can correct its file."""
    actual, expected = Counter(actual), Counter(expected)
    if actual != expected:
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        raise ValueError(f"{label}: missing {missing}, extra {extra}")


def check_plan(plan, manifest, interactions):
    """Check that the preprocessor gave each pending item one owner."""
    groups = plan["groups"]
    if not plan["pr_intent"].strip() or not plan["round_context"].strip():
        raise ValueError("Describe the PR intent and the evidence for this round")
    if interactions.get("operator_note") and not (plan.get("focus_reply") or "").strip():
        raise ValueError("Answer the focus note in focus_reply")
    for group in groups:
        if not (group["paths"] or group["finding_ids"] or group["comment_keys"]):
            raise ValueError(f"Empty assignment: {group['scope']}")
    check_coverage(
        "comment_keys",
        [item for group in groups for item in group["comment_keys"]],
        manifest["interaction"]["pending_comment_keys"],
    )

    pr_files = manifest["code"]["pr"]["changed_files"]
    pr_paths = {entry["path"] for entry in pr_files}
    paths = [path for group in groups for path in group["paths"]]
    assigned_paths = set(paths)
    if unknown := assigned_paths - pr_paths:
        raise ValueError(f"Primary paths outside the current PR diff: {sorted(unknown)}")
    check_coverage("Primary path assignments", paths, assigned_paths.union(manifest["required_paths"]))
    if (
        manifest["comparison"]["strategy"] not in ("initial", "unavailable")
        and not groups
        and not plan["inherited_scope"].strip()
    ):
        raise ValueError("Explain which previous coverage this round inherits")

    delta = manifest["code"]["round"]
    round_files = delta["changed_files"] if delta else []
    touched = assigned_paths.union(entry["path"] for entry in round_files)
    if manifest["comparison"]["strategy"] == "baseline_changed":
        touched.update(manifest["code"]["baseline"]["dropped_paths"])
    for entry in [*pr_files, *round_files]:
        if entry["path"] in touched and entry["status"].startswith("R"):
            touched.add(entry["old_path"])
    required = set(interactions["required_finding_ids"])
    required.update(f["id"] for f in interactions["findings"] if f["status"] == "open" and f["path"] in touched)
    known = {f["id"] for f in interactions["findings"]}
    selected = [fid for group in groups for fid in group["finding_ids"]]
    if unknown := set(selected) - known:
        raise ValueError(f"Unknown finding IDs: {sorted(unknown)}")
    check_coverage("Historical finding assignments", selected, required.union(selected))


def diff_anchors(pr, context):
    """Map each added RIGHT line to the first RIGHT line of its hunk."""
    anchors = {entry["path"]: {} for entry in pr["changed_files"]}
    path = None
    line = None
    with (context / pr["raw_diff"]).open("rb") as patch:
        for row in patch:
            if row.startswith(b"diff --git "):
                path = line = None
            elif line is None and row.startswith(b"+++ "):
                name = row[4:].rstrip(b"\t\n")
                path = os.fsdecode(name[2:]) if name.startswith(b"b/") else None
            elif row.startswith(b"@@ "):
                hunk = re.match(rb"@@ -[0-9,]+ \+(\d+)", row)
                line = start = int(hunk[1])
            elif path is not None and line is not None:
                if row.startswith(b"+"):
                    anchors[path][line] = start
                if row.startswith((b"+", b" ")):
                    line += 1
    return anchors


def check_anchor(item, anchors):
    """New findings and reviewer candidates share the same public anchor contract."""
    path, line = item["path"], item["line"]
    if path not in anchors:
        raise ValueError(f"{path} is outside the current PR. Anchor the issue on the change that caused it.")
    if line is not None and (type(line) is not int or line not in anchors[path]):
        raise ValueError(f"{path}:{line} is not a changed RIGHT line. Choose a changed line or use null for the file.")


def check_replacement(item, label):
    """Validate an optional single-file replacement edit."""
    if (edit := item.get("replacement")) is None:
        return
    line, start = item["line"], edit["start_line"]
    if line is None or type(start) is not int or not 1 <= start <= line or not isinstance(edit["code"], str):
        raise ValueError(f"Invalid replacement range or code on {label}")


def check_note(note, group, anchors):
    """Check the reviewer's handoff against the findings and comments it owns."""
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


def check_review_result(result, notes, interactions, anchors):
    """Validate reporter decisions against reviewer notes, interactions and PR diff anchors."""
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
    replies = [(r["finding_id"], r["comment_key"]) for r in result["responses"]]
    check_coverage("Developer replies", replies, pending)
    for reply in result["responses"]:
        if not reply["body"].strip():
            raise ValueError(f"Missing answer to {reply['comment_key']}")


def validate_output(path: Path) -> dict:
    """Read and validate a stage deliverable. The agent and the runner share the same checks."""
    path = path.resolve()
    output = path.parents[1]
    data = json.loads(path.read_text())
    context = output / "context"
    manifest = json.loads((context / "manifest.json").read_text())
    interactions = json.loads((context / "interactions.json").read_text())
    if path.name == "plan.json":
        check_plan(data, manifest, interactions)
    else:
        assignments = json.loads((output / "lead.json").read_text())["reviewers"]
        anchors = diff_anchors(manifest["code"]["pr"], context)
        if path.parent.name == "lead":
            check_note(data, assignments[path.stem], anchors)
        elif path.name == "result.json":
            notes = [json.loads((output / "lead" / f"{name}.json").read_text()) for name in assignments]
            check_review_result(data, notes, interactions, anchors)
        else:
            raise ValueError(f"Unknown stage output: {path}")
    return data


def stage_prompts(manifest: dict, output: Path) -> tuple[Path, str, str]:
    output = output.resolve()
    kb = Path(manifest["knowledge_base"]["path"])
    prompts = kb / "prompts"
    validator = shlex.join([sys.executable, str(Path(__file__).resolve()), "validate"])
    shared = (prompts / "common_rules.md").read_text() + f"\nTrusted knowledge base: {kb}\n"
    shared += f"Self-check command (append your output file path): {validator}\n"
    investigation = shared + f"Frozen manifest: {output / 'context/manifest.json'} (resolve paths from its directory)\n"
    return prompts, shared, investigation


def run_preprocessor(manifest: dict, output: Path) -> dict:
    """Run stage 1 to select this round's scope and reviewer assignments."""
    output = output.resolve()
    prompts, _, investigation = stage_prompts(manifest, output)
    plan_path = output / "preprocessor/plan.json"
    task = investigation + (prompts / "preprocessor.md").read_text() + f"\nYour output file: {plan_path}\n"
    run_agent(plan_path.parent, task, "low")
    return validate_output(plan_path)


def run_reviewers(manifest: dict, plan: dict, output: Path) -> tuple[str, list[dict]]:
    """Run stage 2: one reviewer directly, or a lead dispatching native DSH reviewers."""
    output = output.resolve()
    prompts, shared, investigation = stage_prompts(manifest, output)
    assignments = {f"reviewer-{i}": dict(group, id=f"G{i}") for i, group in enumerate(plan["groups"], 1)}
    count = len(assignments)
    mode = {0: "empty", 1: "direct"}.get(count, "coordinated")
    dispatch = output / "lead.json"
    dump_json(dispatch, {"mode": mode, "reviewers": assignments})
    lead_dir = output / "lead"
    reviewer = investigation + (prompts / "reviewer.md").read_text()
    reviewer += f"\nRound plan: {output / 'preprocessor/plan.json'}\nNamed assignments: {dispatch}\n"
    if count == 1:
        task = reviewer + f"Your assignment: reviewer-1\nYour output file: {lead_dir / 'reviewer-1.json'}\n"
        run_agent(lead_dir, task, "high")
    elif count > 1:
        limit = int(os.getenv("AI_REVIEW_MAX_REVIEWERS", "5"))
        if not 1 <= limit <= 5:
            raise ValueError("AI_REVIEW_MAX_REVIEWERS must be between 1 and 5")
        task = shared + (prompts / "lead.md").read_text()
        task += f"\nActive reviewer limit: {limit}\nNamed assignments: {dispatch}\nNotes directory: {lead_dir}\n"
        task += "\nReviewer instructions for each child:\n" + reviewer
        run_agent(lead_dir, task, "high", max_reviewers=limit)
    return mode, [validate_output(lead_dir / f"{name}.json") for name in assignments]


def run_reporter(manifest: dict, plan: dict, notes: list[dict], interactions: dict, output: Path) -> dict:
    """Run stage 3 to reconcile reviewer notes, or reuse the previous summary when no work was planned."""
    if not notes:
        previous = interactions["last_published_review"]
        return {
            "summary": previous.get("summary") or plan["round_context"],
            "findings": [],
            "updates": [],
            "responses": [],
        }
    output = output.resolve()
    prompts, shared, _ = stage_prompts(manifest, output)
    result_path = output / "reporter/result.json"
    handoff = {"plan": plan, "reviewer_notes": notes, "interactions": interactions}
    task = shared + f"Frozen manifest (conflict verification only): {output / 'context/manifest.json'}\n"
    task += (prompts / "reporter.md").read_text()
    task += f"\nYour output file: {result_path}\n\nReview handoff (JSON):\n"
    task += json.dumps(handoff, ensure_ascii=False)
    run_agent(result_path.parent, task, "low")
    return validate_output(result_path)


# --- 6. Publish finding threads, replies and summary board ---


def replacement_view(path, line, replacement, head_worktree, anchors):
    """Compute the diff preview and whether GitHub's native suggestion block can apply cleanly."""
    if replacement is None:
        return "", False
    start = replacement["start_line"]
    lines = (Path(head_worktree) / path).read_text().splitlines()
    preview = "\n".join(
        ["-" + original for original in lines[start - 1 : line]]
        + ["+" + new for new in replacement["code"].splitlines()]
    )
    return preview, start >= anchors[path][line]


def finding_body(f, rule_url, inline, *, replacement=None, preview="", suggestion_mode=False):
    """Render an applicable suggestion only when the thread spans the exact edit."""
    location = f"{f['path']}:{f['line']}" if inline else f["path"]
    rule = f"[`{f['rule']}`]({rule_url})" if rule_url else f"`{f['rule']}`"
    body = (
        f"{FINDING_MARKER}\n{badge(f['severity'])} **{f['id']} · {f['title']}**\n\n{f['body']}\n\n"
        f"**Suggested fix**\n\n{f['suggestion']}\n\nRule: {rule} · `{location}` at `{f['head'][:12]}`"
    )
    if preview:
        language, code = ("suggestion", replacement["code"]) if inline and suggestion_mode else ("diff", preview)
        longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
        fence = "`" * max(3, longest + 1)
        if code and not code.endswith("\n"):
            code += "\n"
        body += f"\n\n{fence}{language}\n{code}{fence}"
    return body


def post_batch_review(pull_id, head, findings, rule_links, head_worktree, anchors, out):
    """Build the round on one pending review. Only submit after every thread is attached."""
    draft = review_mutation("addPullRequestReview", "pullRequestReview { id }", pullRequestId=pull_id, commitOID=head)
    review_id = draft["pullRequestReview"]["id"]
    fields = "thread { id comments(first: 1) { nodes { fullDatabaseId url body } } }"
    try:
        for f, replacement in findings:
            rule_url = rule_links.get(f["rule"])
            preview, suggestion_mode = replacement_view(f["path"], f["line"], replacement, head_worktree, anchors)
            anchor = {"subjectType": "FILE"}
            if f["line"] is not None:
                anchor = {"subjectType": "LINE", "side": "RIGHT", "line": f["line"]}
                if suggestion_mode and replacement["start_line"] < f["line"]:
                    anchor.update(startSide="RIGHT", startLine=replacement["start_line"])
            values = {"pullRequestReviewId": review_id, "path": f["path"]}
            try:
                body = finding_body(
                    f,
                    rule_url,
                    anchor["subjectType"] == "LINE",
                    replacement=replacement,
                    preview=preview,
                    suggestion_mode=suggestion_mode,
                )
                thread = review_mutation("addPullRequestReviewThread", fields, **values, **anchor, body=body)["thread"]
            except subprocess.CalledProcessError:
                if anchor["subjectType"] != "LINE":
                    raise
                anchor = {"subjectType": "FILE"}
                body = finding_body(f, rule_url, False, replacement=replacement, preview=preview)
                thread = review_mutation("addPullRequestReviewThread", fields, **values, **anchor, body=body)["thread"]
            root = thread["comments"]["nodes"][0]
            f.update(
                thread_id=thread["id"],
                comment_id=int(root["fullDatabaseId"]),
                url=root["url"],
                anchor_kind=anchor["subjectType"].lower(),
            )
            dump_json(out / f"{f['id']}-root.json", thread)
        submitted = review_mutation(
            "submitPullRequestReview",
            "pullRequestReview { id url state }",
            pullRequestReviewId=review_id,
            event="COMMENT",
        )
    except Exception:
        review_mutation("deletePullRequestReview", "clientMutationId", pullRequestReviewId=review_id)
        raise
    dump_json(out / "submitted-review.json", submitted)


def disposition_label(old_status, old_severity, new_status, new_severity):
    """Describe how a rechecked finding changed in this round."""
    if new_status == "resolved":
        return "Resolved"
    if old_status == "resolved":
        return f"Reopened · {new_severity}"
    if new_severity != old_severity:
        return f"Severity updated · {old_severity} → {new_severity}"
    return f"Kept open · {new_severity}"


def publish_round(repo, pull, state, summary_id, comment_url, result, manifest, interactions, output):
    """Reserve the first summary before its threads, then publish the linked verdict on the same board."""
    pr = pull["number"]
    out = output / "publication"
    out.mkdir(exist_ok=True)
    existing = {f["id"]: f for f in state["findings"]}
    previous = {fid: (f["status"], f["severity"]) for fid, f in existing.items()}
    state["round_total"] += 1
    state["budget_used"] += 1
    label = f"R{state['round_total']}"

    new_findings = []
    for item in result["findings"]:
        f = {
            **{k: v for k, v in item.items() if k != "replacement"},
            "id": f"F{len(state['findings']) + 1:03d}",
            "status": "open",
            "head": state["head"],
            "created_round": state["round_total"],
        }
        state["findings"].append(f)
        new_findings.append((f, item.get("replacement")))

    updates_by_id = {}
    for update in result["updates"]:
        f = existing[update["id"]]
        f.update(
            status=update["status"],
            severity=update.get("severity", f["severity"]),
            evidence=update["evidence"],
            last_verified_head=state["head"],
        )
        updates_by_id[f["id"]] = update

    responses_by_id = {}
    comments_by_key = {c["key"]: c for f in interactions["findings"] for c in f["pending_comments"]}
    for response in result["responses"]:
        c = comments_by_key[response["comment_key"]]
        responses_by_id.setdefault(response["finding_id"], []).append(
            f"> Re: [`@{c['author']}`]({c['url']})\n\n{response['body']}"
        )

    state["last_review"] = {
        "snapshot": manifest["snapshots"]["current"],
        "summary": result["summary"],
        "run_url": actions_run_url(),
        "elapsed": result["elapsed"],
    }
    round_changes(state, {fid: status for fid, (status, _) in previous.items()}, label, comment_url)
    if new_findings:
        created_placeholder = summary_id is None
        if created_placeholder:
            placeholder = f"{SUMMARY_MARKER}\n\n## 🤖 AI review · Publishing...{STATE_DATA_MARKER}{{}}\n-->"
            summary_id = gh(f"{repo}/issues/{pr}/comments", payload={"body": placeholder})["id"]
        kb = f"{project_url()}/blob/{manifest['snapshots']['current']['knowledge_base_revision']}/.github/agent-review"
        rule_links = {"general": f"{kb}/L0/general.md"}
        for entry in manifest["knowledge_base"]["rule_index"]:
            for rule in entry["rules"]:
                rule_links[rule] = f"{kb}/{quote(entry['path'])}"
        anchors = (
            diff_anchors(manifest["code"]["pr"], output / "context")
            if any(replacement is not None for _, replacement in new_findings)
            else {}
        )
        try:
            post_batch_review(
                pull["node_id"],
                state["head"],
                new_findings,
                rule_links,
                manifest["repository"].get("head_worktree", ""),
                anchors,
                out,
            )
        except Exception:
            if created_placeholder:
                gh(f"{repo}/issues/comments/{summary_id}", "--method", "DELETE")
            raise

    for fid in dict.fromkeys([*updates_by_id, *responses_by_id]):
        f = existing[fid]
        header_parts = [f"**{label}**", f"`{state['head'][:12]}`"]
        sections = []
        if fid in updates_by_id:
            old_status, old_severity = previous[fid]
            header_parts.append(disposition_label(old_status, old_severity, f["status"], f["severity"]))
            if fid not in responses_by_id:
                sections.append(updates_by_id[fid]["evidence"])
        sections.extend(responses_by_id.get(fid, ()))
        header = " · ".join(header_parts)
        detail = "\n\n".join(sections)
        if len(detail) > REPLY_FOLD_CHARS or detail.count("\n") >= REPLY_FOLD_LINES:
            body = f"{header}\n\n<details>\n<summary>Details</summary>\n\n{detail}\n</details>"
        else:
            body = f"{header}\n\n{detail}"
        dump_json(out / f"{fid}-reply.json", reply_to_finding(repo, pr, f, body))
        if f["status"] == "resolved" and previous[fid][0] != "resolved":
            review_mutation("resolveReviewThread", "thread { id }", threadId=f["thread_id"])

    return save_summary(repo, pr, state, summary_id, artifact=out / "summary.json")


# --- 7. Top-level review executor and CLI entry point ---


def review(repo, request, event, workspace, output):
    """Run one AI review round for an authorized request."""
    output = output.resolve()
    pr = request["pr"]
    command = request["command"]
    dump_json(output / "authorization.json", request)
    dump_json(output / "event.json", event)
    pull = gh(f"{repo}/pulls/{pr}")
    dump_json(output / "pull.json", pull)
    bot_id = gh("user")["id"]
    if command == "/ai-review-restart":
        summary_id, state = None, empty_state()
    else:
        summary_id, state = load_state(repo, pr, bot_id)
    dump_json(output / "previous-state.json", state)

    pr_url = f"{project_url()}/pull/{pr}"
    run_link = f"[View run]({actions_run_url()})"
    comment_id = request.get("comment_id") or request.get("guide_id")
    if command == "labeled":
        state["guide_id"] = request["guide_id"]
    if state["budget_used"] >= MAX_ROUNDS:
        command_feedback(
            repo,
            comment_id,
            "CAUTION",
            "Round limit reached",
            f"Remove and reapply `{AI_REVIEW_LABEL}` to reset the quota, or view the "
            f"[summary]({pr_url}#issuecomment-{summary_id}).",
        )
        return

    pr_head, base_ref = pull["head"]["sha"], pull["base"]["ref"]
    started = time.monotonic()
    # The runner synchronizes RUNNER_TEMP between steps. Keep source checkouts local to this container.
    sources = Path(tempfile.mkdtemp(prefix="ai-review-sources-", dir="/tmp"))
    try:
        if summary_id:
            summary_banner(repo, summary_id, "NOTE", f"Reviewing `{pr_head[:12]}` · {run_link}")
        state["head"] = pr_head
        remove_labels(repo, pr, {label["name"] for label in pull["labels"]}, AI_REVIEW_PASSED_LABEL)
        commit_status(repo, pr_head, "pending")
        note = None
        if command in ("/ai-review", "/ai-review-restart") and request["argument"]:
            note = {"actor": request["actor"], "body": request["argument"], "url": request["comment_url"]}
        interactions = collect_interactions(repo, pr, state, bot_id, note)
        manifest = collect_context(workspace, output, sources, pull, state, interactions)

        t0 = time.monotonic()
        plan = run_preprocessor(manifest, output)
        if note:
            command_feedback(
                repo,
                comment_id,
                "NOTE",
                "Review scope planned",
                f"Current head `{pr_head[:12]}` · {run_link}",
                focus=plan["focus_reply"],
            )
        t1 = time.monotonic()
        mode, notes = run_reviewers(manifest, plan, output)
        t2 = time.monotonic()
        result = run_reporter(manifest, plan, notes, interactions, output)
        dump_json(output / "result.json", result)
        dump_json(
            output / "metrics.json",
            {
                "mode": mode,
                "groups": len(notes),
                "duration_seconds": {
                    "preprocessor": round(t1 - t0, 1),
                    "lead_and_reviewers": round(t2 - t1, 1),
                    "reporter": round(time.monotonic() - t2, 1),
                },
            },
        )
        result["elapsed"] = round(time.monotonic() - started)

        latest = gh(f"{repo}/pulls/{pr}")
        if (
            latest["state"] != "open"
            or AI_REVIEW_LABEL not in {label["name"] for label in latest["labels"]}
            or (latest["base"]["ref"], latest["head"]["sha"]) != (base_ref, pr_head)
        ):
            if summary_id:
                summary_banner(
                    repo,
                    summary_id,
                    "WARNING",
                    f"Round on `{pr_head[:12]}` discarded · the PR changed during review · {run_link}",
                )
            commit_status(repo, pr_head, "error")
            command_feedback(
                repo,
                comment_id,
                "WARNING",
                "Round discarded · the PR changed during review",
                f"Commit `{pr_head[:12]}` · {run_link}",
            )
            return

        comment_url = request.get("comment_url") or f"{pr_url}#issuecomment-{comment_id}"
        summary_id = publish_round(repo, pull, state, summary_id, comment_url, result, manifest, interactions, output)
        publish_gate(repo, pr, state)
        dump_json(output / "state.json", state)
        command_feedback(
            repo,
            comment_id,
            "TIP",
            f"Round {state['round_total']} completed ({result['elapsed']}s)",
            f"Commit `{pr_head[:12]}` · [View summary]({pr_url}#issuecomment-{summary_id}) · {run_link}",
            summary_title=f"Round {state['round_total']} summary",
            summary=result["summary"],
        )
    except Exception:
        commit_status(repo, pr_head, "error")
        if summary_id:
            summary_banner(repo, summary_id, "CAUTION", f"Review failed on `{pr_head[:12]}` · {run_link}")
        command_feedback(repo, comment_id, "CAUTION", "Run failed", run_link)
        raise
    finally:
        head = sources / "head"
        if (head / ".git").is_file():
            git(workspace, "worktree", "remove", "--force", str(head))
        shutil.rmtree(sources)


def redact_artifact(directory: Path, key: bytes):
    """Mask literal gateway keys in run outputs, including uncompressed DSH sessions."""
    directory = directory.resolve()
    for path in directory.rglob("*"):
        if path.is_symlink():
            if not path.resolve().is_relative_to(directory):
                path.unlink()
        elif key and path.is_file():
            content = path.read_bytes()
            if key in content:
                path.write_bytes(content.replace(key, b"*" * len(key)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("authorize")
    phases.add_parser("review")
    phases.add_parser("validate", help="Check a stage output file").add_argument("file", type=Path)
    phases.add_parser("redact-artifact", help="Mask the gateway key before upload").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.phase == "validate":
        try:
            validate_output(args.file)
        except (ValueError, KeyError, TypeError, AttributeError, FileNotFoundError) as exc:
            sys.exit(f"Validation failed: {type(exc).__name__}: {exc}")
        print("OK")
        return
    if args.phase == "redact-artifact":
        redact_artifact(args.directory, os.environ.get("AI_REVIEW_KEY", "").encode())
        return
    workspace = Path(os.environ["GITHUB_WORKSPACE"])
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = "repos/" + os.environ["GITHUB_REPOSITORY"]
    if args.phase == "authorize":
        request = authorize(repo, event, workspace)
        if request:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
                print("request=" + json.dumps(request), file=stream)
        return

    output = (
        Path(os.environ["RUNNER_TEMP"])
        / "ai-review"
        / f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    )
    output.mkdir(parents=True, exist_ok=True)
    review(repo, json.loads(os.environ["AI_REVIEW_REQUEST"]), event, workspace, output)


if __name__ == "__main__":
    main()
