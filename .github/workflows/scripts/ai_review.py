#!/usr/bin/env python3
"""Run the three-stage AI review on a GitHub pull request."""

from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import json
import os
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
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
FINDING_MARKER = "<!-- ai-review-finding -->"
STATE_DATA_MARKER = "\n<!-- ai-review-state\n"
REVIEW_REMINDER = (
    "\n\n> [!WARNING]\n"
    "> Please do not push new commits or use other `/review` commands until this review finishes.\n"
    ">\n"
    "> **If you push new commits, the current review round will be discarded.**"
)
SEVERITIES = ("MUST-FIX", "SHOULD-FIX", "NIT")
MAX_ROUNDS = 15
MAX_SUMMARY_CHARS = 65_000  # Leave space for the running, failed or discarded banner.
REPLY_FOLD_CHARS = 500
REPLY_FOLD_LINES = 5
SUBAGENT_POLL_INTERVAL = 5
SUBAGENT_REPORT_INTERVAL = 30
DIFF_OPTIONS = ("--no-color", "--no-textconv", "--find-renames")
DOC_RULE_REVISION = "28a3d1d12245106ac0cba261c1c9700fb11e94ff"
DOC_RULE_DIRS = {
    "doc-quality": "skills/01.评估标准",
    "model-tutorial": "skills/模型教程",
    "feature-guide": "skills/特性指南（推理）",
}


# =========================================================================================
# GitHub and Git helpers
# =========================================================================================


def gh(endpoint, *args, payload=None, recover=None):
    """Retry reads and PATCH. Reconcile an uncertain comment creation before sending it again."""
    command = ["gh", "api", endpoint, *args]
    if payload is not None:
        command.extend(["--input", "-"])
    body = json.dumps(payload) if payload is not None else None
    method = args[args.index("--method") + 1] if "--method" in args else ("GET" if payload is None else "POST")
    safe = method in ("GET", "PATCH") or (endpoint == "graphql" and payload["query"].startswith("query"))

    for attempt in range(3):
        response = subprocess.run(command, input=body, text=True, capture_output=True)
        if not response.returncode:
            return json.loads(response.stdout) if response.stdout.strip() else None

        stderr = response.stderr
        status = re.search(r"HTTP (\d{3})\b", stderr)
        before_send = not status and re.search(
            r"dial tcp|no such host|connection refused|TLS handshake timeout", stderr, re.I
        )
        if not before_send:
            if not (safe or recover):
                break
            if status:
                if status[1] not in ("408", "429", "500", "502", "503", "504"):
                    break
            elif not re.search(r"timed? out|timeout|connection reset|\bEOF\b", stderr, re.I):
                break

        if attempt < 2:
            time.sleep(attempt + 1)
        if recover and not before_send:
            existing = recover()
            if existing is not None:
                return existing

    print(response.stderr, file=sys.stderr, end="")
    response.check_returncode()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True)


def git_fetch(repo, *args, auth=None):
    """Retry transient network failures only. Keep private credentials out of the command line."""
    command = ["git", "-C", str(repo)]
    env = None
    if auth:
        command.append("--config-env=http.extraHeader=GITCODE_AUTH")
        env = {**os.environ, "GITCODE_AUTH": auth}

    for attempt in range(3):
        response = subprocess.run([*command, "fetch", *args], env=env, stderr=subprocess.PIPE, text=True)
        if not response.returncode:
            return
        if attempt == 2 or not re.search(
            r"could not resolve host|failed to connect|connection (?:reset|timed out)|operation timed out|"
            r"early EOF|unexpected disconnect|returned error: (?:429|5[0-9]{2})",
            response.stderr,
            re.I,
        ):
            print(response.stderr, file=sys.stderr, end="")
            response.check_returncode()
        time.sleep(attempt + 1)


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def project_url():
    return f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"


def actions_run_url():
    return f"{project_url()}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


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


def post_comment(repo, pr, body, *, reply_to=None):
    """Recover a lost POST response without posting a duplicate or adopting a previous comment."""
    resource = "pulls" if reply_to else "issues"
    endpoint = f"{repo}/{resource}/{pr}/comments"
    if reply_to:
        endpoint += f"/{reply_to}/replies"

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def recover():
        bot_id = gh("user")["id"]
        matches = [
            comment
            for comment in comments(repo, resource, pr)
            if (comment["user"] or {}).get("id") == bot_id
            and comment.get("in_reply_to_id") == reply_to
            and comment["body"] == body
            and comment["created_at"] >= started
        ]
        if not matches:
            return None
        # GitHub timestamps have second precision. Do not resend or adopt an ambiguous match.
        if len(matches) != 1 or matches[0]["created_at"] == started:
            raise RuntimeError("Cannot identify the newly created review comment")
        return matches[0]

    return gh(endpoint, payload={"body": body}, recover=recover)


def find_draft_thread(review_id, body):
    """Only one thread is added at a time to our pending review."""
    query = """query($id: ID!) {
      node(id: $id) { ... on PullRequestReview {
        comments(last: 1) { nodes { id body } }
        pullRequest { reviewThreads(last: 100) { nodes {
          id comments(first: 1) { nodes { id fullDatabaseId url body } }
        } } }
      } }
    }"""
    draft = gh("graphql", payload={"query": query, "variables": {"id": review_id}})["data"]["node"]
    comments = draft["comments"]["nodes"]
    if not comments or comments[0]["body"] != body:
        return None
    for thread in draft["pullRequest"]["reviewThreads"]["nodes"]:
        roots = thread["comments"]["nodes"]
        if roots and roots[0]["id"] == comments[0]["id"]:
            return {"data": {"addPullRequestReviewThread": {"thread": thread}}}
    raise RuntimeError("The draft comment exists but its thread could not be identified")


def review_mutation(name, fields, **values):
    input_type = name[0].upper() + name[1:] + "Input"
    query = f"mutation($input: {input_type}!) {{ {name}(input: $input) {{ {fields} }} }}"

    def recover():
        return find_draft_thread(values["pullRequestReviewId"], values["body"])

    check = recover if name == "addPullRequestReviewThread" else None
    return gh("graphql", payload={"query": query, "variables": {"input": values}}, recover=check)["data"][name]


def command_feedback(repo, comment_id, level, title, detail, *, focus=None, summary_title=None, summary=None):
    """Update the receipt on a command comment, retaining the command and planning reply."""
    marker = "\n\n<!-- ai-review-receipt -->\n"
    focus_marker = "\n\n<!-- ai-review-focus -->\n"
    endpoint = f"{repo}/issues/comments/{comment_id}"
    original, _, receipt = gh(endpoint)["body"].partition(marker)
    # The first round posts its final receipt on the usage guide itself.
    if original.startswith(GUIDE_MARKER):
        original = original.replace(REVIEW_REMINDER, "", 1)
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


def reply_to_finding(repo, pr, finding, body, *, evidence=None):
    if evidence is not None:
        body += state_block({"evidence": evidence})
    reply = post_comment(repo, pr, body, reply_to=finding["comment_id"])
    if evidence is not None:
        finding["evidence_comment_id"] = reply["id"]
    return reply


# =========================================================================================
# Review state, summary and gate
# =========================================================================================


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


def state_block(data):
    """Keep long evidence compact and prevent code samples from closing the HTML comment."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    encoded = base64.b64encode(zlib.compress(raw)).decode("ascii")
    return STATE_DATA_MARKER + encoded + "\n-->"


def read_state_block(body):
    _, marker, encoded = body.rpartition(STATE_DATA_MARKER)
    if not marker or not encoded.endswith("\n-->"):
        raise ValueError("Missing AI review state. Start a new session with /ai-review-restart.")
    compressed = base64.b64decode(encoded.removesuffix("\n-->"), validate=True)
    return json.loads(zlib.decompress(compressed))


def load_state(repo, pr, bot_id):
    """Restore the latest board and its selected bot comments in a single pass over each collection."""
    board = guide_id = None
    for comment in comments(repo, "issues", pr):
        if (comment["user"] or {}).get("id") != bot_id:
            continue
        body = comment["body"]
        if body.startswith(GUIDE_MARKER):
            guide_id = comment["id"]
        elif body.startswith(SUMMARY_MARKER):
            board = comment

    # A restart supersedes every previous board, including an unreadable one.
    state = read_state_block(board["body"]) if board else empty_state()
    if guide_id is not None:
        state["guide_id"] = guide_id

    # Finding IDs restart at F001. Only the exact root and evidence reply on this board are authoritative.
    threads = comments(repo, "pulls", pr) if state["findings"] else []
    owned = {c["id"]: c for c in threads if (c["user"] or {}).get("id") == bot_id}
    for index, ref in enumerate(state["findings"]):
        root = owned.get(ref["comment_id"])
        if not root or not root["body"].startswith(FINDING_MARKER) or root.get("in_reply_to_id"):
            raise ValueError(f"Missing bot review comment for {ref['id']}")
        finding = read_state_block(root["body"])
        if finding["id"] != ref["id"]:
            raise ValueError(f"Mismatched review comment for {ref['id']}")
        # Match the field order of a freshly published finding for the next round's model input.
        finding.update(thread_id=ref["thread_id"], comment_id=root["id"], url=root["html_url"])
        if "anchor_kind" in ref:
            finding["anchor_kind"] = ref["anchor_kind"]
        if reply_id := ref.get("evidence_comment_id"):
            reply = owned.get(reply_id)
            if not reply or reply.get("in_reply_to_id") != root["id"]:
                raise ValueError(f"Missing bot evidence for {ref['id']}")
            finding["evidence"] = read_state_block(reply["body"])["evidence"]
        finding.update(ref)
        state["findings"][index] = finding
    return board["id"] if board else None, state, threads


def summary_banner(repo, summary_id, level, message):
    """Change the banner above the existing board, preserving its published state."""
    endpoint = f"{repo}/issues/comments/{summary_id}"
    _, heading, content = gh(endpoint)["body"].partition("## 🤖 AI review")
    body = f"{SUMMARY_MARKER}\n\n> [!{level}]\n> {message}\n\n{heading}{content}"
    gh(endpoint, "--method", "PATCH", payload={"body": body})


def summary_body(pr, state):
    """Keep mutable status and comment references here. The threads own all long finding text."""
    fields = (
        "id",
        "status",
        "severity",
        "comment_id",
        "thread_id",
        "anchor_kind",
        "last_verified_head",
        "waived_by",
        "evidence_comment_id",
    )
    refs = [{k: f[k] for k in fields if k in f} for f in state["findings"]]
    saved = {k: v for k, v in state.items() if k != "guide_id"}
    saved["findings"] = refs
    block = state_block(saved)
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

    header = lines.copy()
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
                "<summary>Review History</summary>",
                "",
                "| Event | New | Resolved | Waived | Reopened | Open |",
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

    def render(rows):
        return f"{SUMMARY_MARKER}\n\n" + "\n".join(rows) + block

    body = render(lines)
    if len(body.encode("utf-16-le")) // 2 <= MAX_SUMMARY_CHARS:
        return body

    # Collapsing <details> does not reduce comment length. Prefer open blockers and retain all state.
    header.extend(["", "Compact summary. See the review threads for full details and history.", ""])
    remaining = MAX_SUMMARY_CHARS - len(render(header).encode("utf-16-le")) // 2
    if remaining < 0:
        raise ValueError("Review state exceeds the summary limit. Start a new session with /ai-review-restart.")
    for severity in SEVERITIES:
        for f in by_id.values():
            if f["status"] == "open" and f["severity"] == severity:
                row = f"- {severity} · {link(f['id'])}"
                remaining -= len(row) + 1
                if remaining < 0:
                    return render(header)
                header.append(row)
    return render(header)


def save_summary(repo, pr, state, summary_id, *, artifact=None):
    body = summary_body(pr, state)
    if summary_id is None:
        comment = post_comment(repo, pr, body)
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


# =========================================================================================
# Event authorization and commands
# =========================================================================================


def waiver_targets(text, findings):
    """Validate the entire batch before writing. An inline selector may have a multiline reason."""
    stripped = text.strip()
    if stripped.startswith("/review waive"):
        args = stripped.removeprefix("/review waive").lstrip(" \t")
    else:
        args = stripped.removeprefix("/ai-review-waive").lstrip(" \t")
    batch = args.startswith(("\r", "\n"))
    opened = {f["id"] for f in findings if f["status"] == "open"}
    targets = {}
    rows = args.splitlines() if batch else [args]
    for row in rows:
        parts = row.strip().split(maxsplit=1)
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError("Each finding needs an ID and a reason.")
        selector, reason = parts
        if selector == "all":
            if batch:
                raise ValueError("Use `/review waive all <reason>` on its own.")
            targets = dict.fromkeys(opened, reason)
        elif selector not in opened or selector in targets:
            raise ValueError(f"Expected a distinct open finding ID, got `{selector}`.")
        else:
            targets[selector] = reason
    if not targets:
        raise ValueError("Provide an open finding ID or `all` and a reason.")
    return targets


def waive_findings(repo, pr, comment_url, state, summary_id, targets, actor):
    """Post the validated reasons and record the batch as one manual update."""
    before = {f["id"]: f["status"] for f in state["findings"]}
    for f in state["findings"]:
        if f["id"] not in targets:
            continue
        reason = targets[f["id"]]
        reply_to_finding(repo, pr, f, f"**Waived by `{actor}`**\n\n{reason}", evidence=reason)
        review_mutation("resolveReviewThread", "thread { id }", threadId=f["thread_id"])
        f.update(status="waived", evidence=reason, waived_by=actor)

    round_changes(state, before, f"Waived by {actor}", comment_url)
    save_summary(repo, pr, state, summary_id)

    # A push or label removal can happen while posting the replies.
    latest = gh(f"{repo}/pulls/{pr}")
    enabled = any(label["name"] == AI_REVIEW_LABEL for label in latest["labels"])
    if latest["state"] == "open" and enabled and latest["head"]["sha"] == state["head"]:
        publish_gate(repo, pr, state)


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


def startup_guide(pull, actor):
    return (
        f"{GUIDE_MARKER}\n"
        "> [!NOTE]\n"
        f"> **AI Review started** for @{pull['user']['login']} (enabled by `{actor}`)"
        f" · [View run]({actions_run_url()}){REVIEW_REMINDER}\n\n"
        "<details open>\n"
        "<summary>How to use AI Review</summary>\n\n"
        "Round 1 runs automatically. Follow the links in the summary to review each finding, "
        "then push a fix or reply in the thread.\n\n"
        "**For another round, post `/review` as a new PR comment** in the **Conversation** tab. "
        "Pushes and thread replies alone won't start a review.\n\n"
        "| Command | What it does | Who can use it |\n"
        "| --- | --- | --- |\n"
        "| `/review [focus]` | Review changes and replies since the last round. | PR author or triage+ |\n"
        "| `/review waive <ID> <reason>` | Waive a finding without using a round. "
        "Use `all` for a shared reason. | PR author or triage+ |\n"
        "| `/review restart [focus]` | Start over at Round 1 with a new summary. "
        "Previous comments stay visible. | Triage+ only |\n"
        "| `/review clean` | Delete AI review comments and threads, including human replies. | Triage+ only |\n"
        "| `/review stop` | Stop AI review on this PR and remove the `ai-review` label. | Triage+ only |\n\n"
        "You can add a focus note, e.g. `/review check error handling`. "
        "The bot posts updates on your command comment.\n\n"
        "**Waiving multiple findings with different reasons**\n\n"
        "```text\n/review waive\nF001 The caller validates inputs.\nF004 This version is unsupported.\n```\n\n"
        "**Triage+** means anyone who can apply labels. All `/review` commands require the "
        f"`{AI_REVIEW_LABEL}` label on the PR.\n"
        "</details>"
    )


def enable_review(repo, pull, actor):
    """Handle first-time activation or reset the quota on an existing board."""
    pr = pull["number"]
    bot_id = gh("user")["id"]
    summary_id, state, _ = load_state(repo, pr, bot_id)
    if summary_id:
        state["budget_used"] = 0
        save_summary(repo, pr, state, summary_id)
        return
    guide = startup_guide(pull, actor)
    guide_id = post_comment(repo, pr, guide)["id"]
    return {"pr": pr, "command": "labeled", "argument": "", "actor": actor, "guide_id": guide_id}


def authorize(repo, event):
    """Authorize events, complete lightweight actions immediately, and queue AI review runs."""
    argument = ""
    client_payload = event.get("client_payload")
    if client_payload:
        comment = client_payload["github"]["payload"]["comment"]
        pr = client_payload["pull_request"]["number"]
        actor = comment["user"]["login"]
        action = client_payload["slash_command"]["action"]
        action_map = {
            "run": "/review run",
            "restart": "/review restart",
            "waive": "/review waive",
            "clean": "/review clean",
            "stop": "/review stop",
        }
        if action not in action_map:
            return
        command = action_map[action]
        argument = client_payload["slash_command"]["args"].get("all", "").strip()
    elif event.get("comment"):
        actor = event["sender"]["login"]
        comment = event["comment"]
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
        actor = event["sender"]["login"]
        comment = None
        pr = event["pull_request"]["number"]
        command = event["action"]

    pull = gh(f"{repo}/pulls/{pr}")
    if pull["state"] != "open":
        return
    labels = {label["name"] for label in pull["labels"]}
    enabled = AI_REVIEW_LABEL in labels
    if command in ("synchronize", "unlabeled"):
        if command == "synchronize" or not enabled:
            remove_labels(repo, pr, labels, AI_REVIEW_PASSED_LABEL)
        return

    if command == "labeled":
        if enabled:
            return enable_review(repo, pull, actor)
        return

    author_allowed = command in ("/review run", "/review waive", "/ai-review", "/ai-review-waive")
    if not author_allowed or actor != pull["user"]["login"]:
        permissions = gh(f"{repo}/collaborators/{actor}/permission")["user"]["permissions"]
        if not permissions["triage"]:
            who = "the PR author or users with triage access" if author_allowed else "users with triage access"
            command_feedback(repo, comment["id"], "CAUTION", "Permission denied", f"Only {who} can use this command.")
            return

    if not enabled:
        command_feedback(
            repo, comment["id"], "WARNING", "Not enabled", "Apply the `ai-review` label first (triage access required)."
        )
        return

    if command in ("/review clean", "/ai-review-clean"):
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

    if command == "/review stop":
        remove_labels(repo, pr, labels, AI_REVIEW_LABEL, AI_REVIEW_PASSED_LABEL)
        command_feedback(
            repo,
            comment["id"],
            "TIP",
            "Stopped",
            f"Removed `{AI_REVIEW_LABEL}` and stopped AI review on this PR.",
        )
        return

    if command in ("/review waive", "/ai-review-waive"):
        summary_id, state, _ = load_state(repo, pr, gh("user")["id"])
        try:
            targets = waiver_targets(comment["body"].strip(), state["findings"])
        except ValueError as exc:
            command_feedback(repo, comment["id"], "WARNING", "Waiver rejected", str(exc))
            return

        waive_findings(repo, pr, comment["html_url"], state, summary_id, targets, actor)
        title = f"Waiver applied to `{next(iter(targets))}`" if len(targets) == 1 else f"Waived {len(targets)} findings"
        command_feedback(
            repo, comment["id"], "TIP", title, f"[View summary]({project_url()}/pull/{pr}#issuecomment-{summary_id})"
        )
        return

    if command in ("/review restart", "/ai-review-restart"):
        title = "Queued (restart)"
    else:
        title = "Queued (with focus note)" if argument else "Queued"
    command_feedback(
        repo,
        comment["id"],
        "NOTE",
        title,
        f"Current head `{pull['head']['sha'][:12]}` · [View run]({actions_run_url()}){REVIEW_REMINDER}",
    )
    return {
        "pr": pr,
        "command": command,
        "argument": argument,
        "actor": actor,
        "comment_id": comment["id"],
        "comment_url": comment["html_url"],
    }


# =========================================================================================
# Discussion history and source diffs
# =========================================================================================


def collect_interactions(state, threads, bot_id, operator_note=None):
    """Collect each finding's full thread conversation and human replies after the bot's last reply."""
    findings = {f["id"]: {**f, "thread": [], "pending_comments": []} for f in state["findings"]}
    if findings:
        roots = {f["comment_id"]: f["id"] for f in findings.values() if f.get("comment_id")}
        for comment in sorted(threads, key=lambda c: c["id"]):
            user = comment["user"]
            fid = roots.get(comment.get("in_reply_to_id"))
            if not fid or not user or (user["type"] == "Bot" and user["id"] != bot_id):
                continue
            is_bot = user["id"] == bot_id
            findings[fid]["thread"].append(
                {
                    "key": f"review:{comment['id']}",
                    "id": comment["id"],
                    "role": "bot" if is_bot else "human",
                    "author": user["login"],
                    "body": comment["body"].rsplit(STATE_DATA_MARKER, 1)[0] if is_bot else comment["body"],
                    "url": comment["html_url"],
                    "created_at": comment["created_at"],
                }
            )
        for finding in findings.values():
            finding.pop("evidence_comment_id", None)
            thread = finding["thread"]
            last_bot = max((i for i, item in enumerate(thread) if item["role"] == "bot"), default=-1)
            finding["pending_comments"] = [item for item in thread[last_bot + 1 :] if item["role"] == "human"]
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


SERENA_FIXED_TOOLS = [
    "find_symbol",
    "find_referencing_symbols",
    "get_symbols_overview",
    "search_for_pattern",
]


def file_kind(path: str) -> str:
    """Classify a PR file into coarse review categories for Preprocessor planning."""
    if path.startswith(("docs/", "release_notes/")) or path.endswith((".md", ".po")):
        return "doc"
    if path.startswith("tests/"):
        return "test"
    if path.startswith((".github/", "tools/")):
        return "ci"
    return "code"


def file_module(path: str) -> str:
    """Extract a concise module bucket from a repository-relative path."""
    parts = path.split("/")
    if parts[0] == "vllm_ascend" and len(parts) >= 2:
        if parts[1] == "worker" and len(parts) >= 3 and parts[2] == "v2":
            return f"worker.v2.{parts[3]}" if len(parts) >= 5 else "worker.v2"
        if parts[1] in ("models", "ops", "patch") and len(parts) >= 3:
            return f"{parts[1]}.{Path(parts[2]).stem}"
        return Path(parts[1]).stem
    if parts[0] == "tests" and len(parts) >= 3:
        return f"tests.{parts[1]}.{parts[2]}"
    return parts[0]


def changed_files(repo, old, new, *paths):
    """Read file status, renames, numstat counts, kind and module from Git."""
    base_cmd = ["git", "-C", repo, "--literal-pathspecs", "diff", "--no-ext-diff", *DIFF_OPTIONS]
    fields = iter(
        os.fsdecode(subprocess.check_output([*base_cmd, "--name-status", "-z", old, new, "--", *paths])).split("\0")[
            :-1
        ]
    )
    num_raw = os.fsdecode(subprocess.check_output([*base_cmd, "--numstat", "-z", old, new, "--", *paths])).split("\0")[
        :-1
    ]
    numstat = {}
    idx = 0
    while idx < len(num_raw):
        rec = num_raw[idx]
        idx += 1
        added_s, deleted_s, rest = rec.split("\t", 2)
        added = int(added_s) if added_s.isdigit() else 0
        deleted = int(deleted_s) if deleted_s.isdigit() else 0
        if rest:
            npath = rest
        else:
            npath = num_raw[idx + 1]
            idx += 2
        numstat[npath] = (added, deleted)
    files = []
    for status in fields:
        path = next(fields)
        if status.startswith(("R", "C")):
            new_path = next(fields)
            entry = {"status": status, "old_path": path, "path": new_path}
        else:
            entry = {"status": status, "path": path}
        added, deleted = numstat.get(entry["path"], (0, 0))
        entry.update(added=added, deleted=deleted, kind=file_kind(entry["path"]), module=file_module(entry["path"]))
        files.append(entry)
    return files


def pr_stats(files: list[dict]) -> dict:
    """Summarize file counts, line counts by kind, and touched code modules."""
    by_kind = {k: [f for f in files if f["kind"] == k] for k in ("code", "test", "doc", "ci")}
    return {
        "total_files": len(files),
        "total_lines": sum(f["added"] + f["deleted"] for f in files),
        **{f"{k}_files": len(items) for k, items in by_kind.items()},
        **{f"{k}_lines": sum(f["added"] + f["deleted"] for f in items) for k, items in by_kind.items()},
        "code_modules": sorted({f["module"] for f in by_kind["code"]}),
        "upstream_pin_changed": False,
    }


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
        "stats": pr_stats(files),
    }


def have_previous_commit(repo, sha):
    """A previous head can be absent after a force push. Try fetching that exact object."""
    cmd = ["git", "-C", repo]
    if subprocess.run([*cmd, "cat-file", "-e", f"{sha}^{{commit}}"], stderr=subprocess.DEVNULL).returncode == 0:
        return True
    try:
        git_fetch(repo, "--no-tags", "origin", sha)
    except subprocess.CalledProcessError:
        return False
    return True


def required_review_paths(pr_files, round_files):
    """Only PR changes determine mandatory paths. The planner can expand this scope."""
    if round_files is None:
        return sorted(entry["path"] for entry in pr_files)

    touched = {entry["path"] for entry in round_files}
    touched.update(entry["old_path"] for entry in round_files if entry["status"].startswith("R"))
    return sorted(entry["path"] for entry in pr_files if entry["path"] in touched or entry.get("old_path") in touched)


def read_upstream_pin(repo: Path, commit: str, pin_file: str) -> str | None:
    """Read the pinned upstream vLLM ref from a commit, returning None if absent."""
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:.github/{pin_file}"], text=True, capture_output=True
    )
    return res.stdout.strip() if res.returncode == 0 else None


def resolve_upstream_sha(pin_value: str) -> str:
    if re.fullmatch("[0-9a-f]{40}", pin_value):
        return pin_value
    return gh(f"repos/vllm-project/vllm/commits/{quote(pin_value, safe='')}")["sha"]


def checkout_upstream(
    sources: Path,
    target: Path,
    sha: str,
    *,
    reuse_from: Path | None = None,
    reuse_sha: str | None = None,
    gaps: list[str] | None = None,
) -> bool:
    """Populate an upstream vLLM snapshot, symlinking head/vllm when the pinned SHA is unchanged."""
    if reuse_from is not None and sha == reuse_sha:
        os.symlink(os.path.relpath(reuse_from, target.parent), target)
        return True
    try:
        git(sources, "init", "-q", str(target))
        git_fetch(target, "--depth=1", "https://github.com/vllm-project/vllm.git", sha)
        git(target, "checkout", "--detach", "FETCH_HEAD")
        return True
    except subprocess.CalledProcessError:
        if gaps is None:
            raise
        shutil.rmtree(target, ignore_errors=True)
        gaps.append(f"Upstream vLLM snapshot {sha[:12]} could not be fetched for {target.parent.name}/vllm.")
        return False


# =========================================================================================
# Source snapshots, incremental scope and knowledge base
# =========================================================================================


def compare_rebased_pr(repo, data, previous, current, pr_files):
    """Separate base changes from head changes on the union of old and current PR paths."""
    old_base, old_head = previous["pr_base"], previous["pr_head"]
    pr_base, pr_head = current["pr_base"], current["pr_head"]
    baseline = data / "baseline"
    baseline.mkdir()
    previous_files = changed_files(repo, old_base, old_head)
    current_paths = {entry["path"] for entry in pr_files}
    dropped_paths = set()
    for entry in previous_files:
        if entry["path"] not in current_paths:
            dropped_paths.add(entry["path"])
            if entry["status"].startswith("R") and entry["old_path"] not in current_paths:
                dropped_paths.add(entry["old_path"])
    both_rounds = [*pr_files, *previous_files]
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
    metadata = {
        "previous_pr_diff": "baseline/previous_pr.diff",
        "base_diff": "baseline/base.diff",
        "head_diff": "baseline/heads.diff",
        "changed_files": "baseline/changed_files.json",
        "dropped_paths": sorted(dropped_paths),
    }
    return metadata, round_files


def fetch_documentation_rules(sources, kb):
    """Fetch the pinned documentation standards into the trusted knowledge base."""
    doc_repo = sources / "doc-quality"
    git(sources, "init", "-q", "--bare", str(doc_repo))
    credentials = f"{os.environ['DOC_QUALITY_USERNAME']}:{os.environ['DOC_QUALITY_TOKEN']}"
    auth = "Authorization: Basic " + base64.b64encode(credentials.encode()).decode()
    git_fetch(doc_repo, "--depth=1", "https://gitcode.com/ascend-ci/doc-quality.git", DOC_RULE_REVISION, auth=auth)
    for domain, source in DOC_RULE_DIRS.items():
        destination = kb / "L2" / domain / "upstream"
        destination.mkdir(parents=True, exist_ok=True)
        git(doc_repo, f"--work-tree={destination}", "checkout", f"FETCH_HEAD:{source}", "--", ".")


def index_checklists(kb):
    rule_index = []
    for pattern in ("L0/*.md", "L1/*.md", "L2/*/checklist.md", "L2/*/lessons/*.md"):
        for path in sorted(kb.glob(pattern)):
            rules = re.findall(r"^-\s+`([\w-]+#\w[\w-]*)`", path.read_text(), re.M)
            rule_index.append({"path": path.relative_to(kb).as_posix(), "rules": rules})
    return rule_index


def collect_context(repo: Path, output: Path, sources: Path, pull: dict, state: dict, interactions: dict) -> dict:
    """Freeze head/base/(last) source snapshots, compare the last published snapshot, and index evidence."""
    repo, output = repo.resolve(), output.resolve()
    data = output / "data"
    data.mkdir(parents=True)
    dump_json(data / "interactions.json", interactions)

    repo_base, pr_head = pull["base"]["sha"], pull["head"]["sha"]
    git_fetch(repo, "--no-tags", "origin", repo_base, pr_head)
    pr_base = git(repo, "merge-base", repo_base, pr_head).strip()

    head_root = sources / "head"
    base_root = sources / "base"
    head_root.mkdir(parents=True)
    base_root.mkdir(parents=True)
    head_ascend = head_root / "vllm-ascend"
    base_ascend = base_root / "vllm-ascend"
    git(repo, "worktree", "add", "--detach", str(head_ascend), pr_head)
    git(repo, "worktree", "add", "--detach", str(base_ascend), pr_base)

    pin_file = "vllm-release-tag.commit" if pull["base"]["ref"].startswith("releases/") else "vllm-main-verified.commit"
    head_pin = read_upstream_pin(repo, pr_head, pin_file) or ""
    upstream_sha = resolve_upstream_sha(head_pin)
    head_vllm = head_root / "vllm"
    checkout_upstream(sources, head_vllm, upstream_sha)

    gaps: list[str] = []
    base_pin = read_upstream_pin(repo, pr_base, pin_file)
    base_upstream_sha = (
        upstream_sha if base_pin == head_pin else (resolve_upstream_sha(base_pin) if base_pin else upstream_sha)
    )
    base_vllm = base_root / "vllm"
    base_vllm_ready = checkout_upstream(
        sources, base_vllm, base_upstream_sha, reuse_from=head_vllm, reuse_sha=upstream_sha, gaps=gaps
    )

    kb = data / "knowledge_base"
    shutil.copytree(repo / ".github/agent-review", kb)
    (kb / "context/AGENTS.md").write_text(git(repo, "show", "HEAD:AGENTS.md"))
    registry = yaml.safe_load((kb / "domains.yaml").read_text())["domains"]
    pr = diff_artifacts(repo, data, "pr", pr_base, pr_head, registry, gaps)
    pr["stats"]["upstream_pin_changed"] = base_upstream_sha != upstream_sha
    code = {"pr": pr, "round": None, "baseline": None}
    current = {
        "repo_base": repo_base,
        "pr_base": pr_base,
        "pr_head": pr_head,
        "head_tree": git(repo, "rev-parse", f"{pr_head}^{{tree}}").strip(),
        "upstream": upstream_sha,
        "pr_text": hashlib.sha256(f"{pull['title']}\n{pull['body'] or ''}".encode()).hexdigest(),
        "knowledge_base_revision": git(repo, "rev-parse", "HEAD").strip(),
        "doc_rule_revision": DOC_RULE_REVISION,
    }
    last_review = state.get("last_review") or {}
    previous = last_review.get("snapshot")
    comparison = {"strategy": "initial", "exact_round_delta_available": False}
    round_files = None
    last_root = None
    last_vllm_ready = False
    if previous:
        for key in ("repo_base", "pr_base", "pr_head", "head_tree", "upstream"):
            comparison[key + "_changed"] = previous[key] != current[key]
        comparison["pr_text_changed"] = previous.get("pr_text") != current["pr_text"]

    if previous and have_previous_commit(repo, previous["pr_head"]):
        old_head, old_base = previous["pr_head"], previous["pr_base"]
        last_root = sources / "last"
        last_root.mkdir(parents=True)
        git(repo, "worktree", "add", "--detach", str(last_root / "vllm-ascend"), old_head)
        last_vllm_ready = checkout_upstream(
            sources, last_root / "vllm", previous["upstream"], reuse_from=head_vllm, reuse_sha=upstream_sha, gaps=gaps
        )
        if old_base == pr_base:
            comparison["strategy"] = "direct" if comparison["head_tree_changed"] else "unchanged"
            comparison["exact_round_delta_available"] = True
            code["round"] = diff_artifacts(repo, data, "round", old_head, pr_head, registry, gaps)
            round_files = code["round"]["changed_files"]
        else:
            comparison["strategy"] = "baseline_changed"
            code["baseline"], round_files = compare_rebased_pr(repo, data, previous, current, pr["changed_files"])
    elif last_review:
        comparison["strategy"] = "unavailable"
        gaps.append("Previous Git history or snapshot unavailable; use the complete PR diff.")

    required_paths = required_review_paths(pr["changed_files"], round_files)

    domains = {name for entry in pr["changed_files"] for name in entry["domains"]}
    history_paths = [f["path"] for f in interactions["findings"] if f["status"] != "waived" or f["pending_comments"]]
    if domains.union(matching_domains(registry, history_paths)).intersection(DOC_RULE_DIRS):
        fetch_documentation_rules(sources, kb)

    manifest = {
        "review": {
            "pr_number": pull["number"],
            "title": pull["title"],
            "description": pull["body"] or "",
            "round": state["round_total"] + 1,
        },
        "repository": {
            "path": str(repo),
            "sources_root": str(sources),
            "head_root": str(head_root),
            "head_worktree": str(head_ascend),
            "upstream_path": str(head_vllm),
            "base_worktree": str(base_ascend),
            "base_upstream_path": str(base_vllm) if base_vllm_ready else None,
            "last_worktree": str(last_root / "vllm-ascend") if last_root else None,
            "last_upstream_path": str(last_root / "vllm") if (last_root and last_vllm_ready) else None,
        },
        "snapshots": {"current": current, "previous": previous},
        "comparison": comparison,
        "code": code,
        "required_paths": required_paths,
        "knowledge_base": {
            "path": str(kb),
            "architecture": "context/architecture.md",
            "matched_domains": sorted(domains),
            "rule_index": index_checklists(kb),
        },
        "interaction": {
            "path": "interactions.json",
            "required_finding_ids": interactions["required_finding_ids"],
            "pending_comment_keys": [c["key"] for f in interactions["findings"] for c in f["pending_comments"]],
        },
        "context_gaps": gaps,
    }
    dump_json(data / "manifest.json", manifest)
    return manifest


# =========================================================================================
# DSH runtime, progress and tool configuration
# =========================================================================================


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


# A retried attempt may store usage only in the last usage chunk of its stream.
def _attempt_usage(data: dict) -> dict | None:
    if data.get("usage") is not None:
        return data["usage"]
    for record in reversed(data.get("stream") or []):
        chunk = record.get("chunk", {})
        if chunk.get("type") == "usage":
            return chunk.get("usage")
    return None


class _Usage:
    """Count disjoint DSH usage buckets. Missing steps are unknown, never free."""

    def __init__(self) -> None:
        self.tokens: Counter[str] = Counter()
        self.complete = True
        self.tools: Counter[str] = Counter()
        self.tool_errors = 0
        self.ptc_tools: Counter[str] = Counter()
        self.ptc_errors = 0

    def add(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            self.complete = False
            return
        # DSH omits zero cache buckets. Its total already includes cache reads and writes.
        for key, source in (
            ("input", "inputTokens"),
            ("output", "outputTokens"),
            ("cache_read", "cacheReadTokens"),
            ("cache_write", "cacheWriteTokens"),
            ("total", "totalTokens"),
        ):
            value = usage.get(source, 0 if key.startswith("cache_") else None)
            if isinstance(value, int):
                self.tokens[key] += value
            else:
                self.complete = False

    def ptc(self, kind: str, data: dict) -> None:
        # A nested tool error can also fail its enclosing run_code. Keep the counts separate.
        if kind == "tool/ptc-dispatch-start":
            self.ptc_tools[data["name"]] += 1
        elif kind == "tool/ptc-dispatch":
            self.ptc_errors += int(bool(data.get("isError")))

    def summary(self) -> dict:
        return {
            "tokens": {**self.tokens, "complete": self.complete and bool(self.tokens)},
            "tool_calls": dict(self.tools),
            "tool_errors": self.tool_errors,
            "ptc_calls": self.ptc_tools.total(),
            "ptc_tools": dict(self.ptc_tools),
            "ptc_errors": self.ptc_errors,
        }


def agent_metrics(output: Path, mode: str, groups: int = 0) -> dict:
    """Aggregate top-level and child sessions once. Preserve partial usage when a log is missing."""
    root = output / "agents"
    agents = {}
    complete = True
    totals: Counter[str] = Counter()
    for stage in ("preprocessor", "lead", "reporter"):
        if mode == "empty" and not (root / stage / "events.jsonl").exists():
            continue
        role = "reviewer-1" if stage == "lead" and mode == "direct" else stage
        try:
            agents[role] = json.loads((root / stage / "usage.json").read_text())
        except (OSError, ValueError) as exc:
            print(f"Usage statistics incomplete: {exc}", file=sys.stderr)
            complete = False

    if mode == "coordinated":
        try:
            children = json.loads((root / "lead/subagents.json").read_text())
            complete &= len(children) == groups and groups > 0
            for child in children:
                name = child["name"]
                agents[name if name not in agents else child["session_id"]] = child
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Child statistics incomplete: {exc}", file=sys.stderr)
            complete = False

    for row in agents.values():
        tokens = row["tokens"]
        complete &= tokens["complete"]
        totals.update({k: v for k, v in tokens.items() if k != "complete"})
    if not agents and mode == "empty":
        totals.update(input=0, output=0, cache_read=0, cache_write=0, total=0)
    return {"tokens": {**totals, "complete": complete and bool(totals)}, "agents": agents}


class _Subagent:
    """Observe a DSH v4 child session without controlling its execution."""

    def __init__(self) -> None:
        self.offset = 0
        self.is_child: bool | None = None
        self.label = ""
        self.started = self.updated = 0
        self.status = "running"
        self.steps = self.step = 0
        self.tool = ""
        self.usage = _Usage()
        self.awaiting_message = self.reported = False

    def read(self, path: Path, *, final: bool) -> None:
        if self.is_child is False:
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not final and not line.endswith(b"\n"):
                    break  # DSH is appending this record. Read it again on the next poll.
                self.offset += len(line)
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self.usage.complete = False
                    continue
                kind, data = event.get("type"), event.get("data") or {}
                if kind == "session":
                    self.is_child = event.get("origin") == "subagent"
                    if not self.is_child:
                        return
                    self.started = self.updated = event.get("createdAt", 0)
                self.updated = event.get("time", self.updated)
                if kind == "subagent/descriptor":
                    self.label = data["label"]
                elif kind == "turn/start":
                    self.status = "running"
                    self.reported = False
                elif kind == "step/start":
                    self.steps += 1
                    self.step = data.get("step", self.steps)
                    if self.awaiting_message:
                        self.usage.complete = False
                    self.awaiting_message = True
                elif kind in ("assistant/attempt", "assistant/message"):
                    self.usage.add(_attempt_usage(data))
                    if kind == "assistant/message":
                        self.awaiting_message = False
                elif kind == "tool/call":
                    self.tool = data["name"]
                    self.usage.tools[self.tool] += 1
                elif kind == "tool/result" and event.get("surfaceOp", "append") == "append":
                    self.usage.tool_errors += int(bool(data.get("error") or data.get("message", {}).get("isError")))
                elif kind in ("tool/ptc-dispatch-start", "tool/ptc-dispatch"):
                    self.usage.ptc(kind, data)
                elif kind == "turn/end":
                    self.status = (data.get("reason") or {}).get("kind", "unknown")

    def summary(self, name: str, session_id: str) -> dict:
        if self.awaiting_message or self.status == "running":
            self.usage.complete = False
        return {
            "name": name,
            "session_id": session_id,
            "status": "incomplete" if self.status == "running" else self.status,
            "duration_seconds": (self.updated - self.started) / 1000,
            "steps": self.steps,
            **self.usage.summary(),
        }


def poll_subagents(sessions_dir, children, names, stage_name, started, next_report, *, final=False):
    """Read only new child records. Resolve names again if the parent dispatch event arrived late."""
    running, summaries = [], []
    for path in sorted(sessions_dir.rglob("session.v4.jsonl")):
        child = children.setdefault(path, _Subagent())
        child.read(path, final=final)
        if not child.is_child:
            continue
        name = names.get(child.label) or child.label[:24] or path.parent.name[:8]
        if final:
            summaries.append(child.summary(name, path.parent.name))
        if child.status == "running":
            running.append(f"{name}: step {child.step}" + (f" ({child.tool})" if child.tool else ""))
        elif not child.reported:
            child.reported = True
            print(f"[{stage_name} {format_elapsed(started)}] ✓ {name} done ({child.step} steps)", flush=True)

    if final:
        dump_json(sessions_dir.parent / "subagents.json", summaries)
    elif running and time.monotonic() >= next_report:
        count = sum(bool(c.is_child) for c in children.values())
        print(
            f"[{stage_name} {format_elapsed(started)}] ({count - len(running)}/{count} done) "
            + " | ".join(sorted(running)),
            flush=True,
        )
        return time.monotonic() + SUBAGENT_REPORT_INTERVAL
    return next_report


def reviewer_tool_config() -> tuple[str, str]:
    mode = os.getenv("AI_REVIEW_TOOL_MODE", "ptc")
    search = os.getenv("AI_REVIEW_CODE_SEARCH", "serena")
    if mode not in {"native", "ptc"}:
        raise ValueError(f"Unsupported AI_REVIEW_TOOL_MODE: {mode}")
    if search not in {"none", "serena"}:
        raise ValueError(f"Unsupported AI_REVIEW_CODE_SEARCH: {search}")
    return mode, search


def write_pyright_config(head_root: Path) -> None:
    """Write a navigation-only Pyright config spanning head/vllm-ascend and head/vllm."""
    (head_root / "pyrightconfig.json").write_text(
        json.dumps(
            {
                "include": ["vllm-ascend/vllm_ascend", "vllm-ascend/tests", "vllm/vllm"],
                "extraPaths": ["vllm-ascend", "vllm"],
                "typeCheckingMode": "off",
                "useLibraryCodeForTypes": True,
                "exclude": ["**/.git", "**/__pycache__"],
            },
            indent=2,
        )
        + "\n"
    )


def prepare_serena_workspace(head_root: Path, stage: Path) -> None:
    """Write trusted Pyright and read-only Serena config scoped strictly to head/."""
    write_pyright_config(head_root)
    project_serena = head_root / ".serena"
    project_serena.mkdir(exist_ok=True)
    project = {
        "project_name": "frozen-review",
        "language_servers": ["python"],
        "read_only": True,
        "agent_interface": "tools",
        "fixed_tools": SERENA_FIXED_TOOLS,
        # Pyright must see both repositories under the same pyrightconfig.json for cross-repo references.
        "ls_workspace_folders": ["."],
        "ignored_paths": ["**/.git", "**/__pycache__"],
        "ignore_all_files_in_gitignore": True,
    }
    (project_serena / "project.yml").write_text(yaml.safe_dump(project, sort_keys=False))

    home_serena = stage / ".serena"
    home_serena.mkdir(parents=True, exist_ok=True)
    global_config = {
        "language_backend": "LSP",
        "agent_interface": "tools",
        "gui_log_window": False,
        "web_dashboard": False,
        "web_dashboard_open_on_launch": False,
        "log_level": 30,
        "base_modes": [],
        "projects": [],
        "ls_specific_settings": {
            "python": {"ls_path": shutil.which("pyright-langserver") or "/usr/bin/pyright-langserver"}
        },
    }
    (home_serena / "serena_config.yml").write_text(yaml.safe_dump(global_config, sort_keys=False))


def serena_plugin(head_root: Path, stage: Path) -> dict:
    return {
        "id": "review-serena",
        "name": "@deepseek-ai/dsh-mcp-client",
        "config": {
            "serverName": "serena",
            "transport": "stdio",
            "command": shutil.which("serena") or "/usr/local/bin/serena",
            "args": [
                "start-mcp-server",
                "--project",
                str(head_root),
                "--context",
                "ide",
                "--enable-web-dashboard",
                "false",
                "--enable-gui-log-window",
                "false",
                "--open-web-dashboard",
                "false",
                "--log-level",
                "WARNING",
            ],
            "cwd": str(head_root),
            "env": {"HOME": str(stage)},
            "startupTimeoutMs": 120000,
            "toolCallTimeoutMs": 120000,
            "failOnStartupError": True,
            "reconnect": {"enabled": False},
        },
    }


def reviewer_tool_guidance(mode: str, search: str, head_root: Path, validator: str) -> str:
    """Build explicit tool-usage guidance placed in the Reviewer System Prompt suffix."""
    lines = [
        "## Execution & tool guidance",
        (
            f"- Workspace root (`cwd`): `{head_root}` (`vllm-ascend/` = PR head, "
            "`vllm/` = pinned upstream vLLM, `../base/` = PR base, "
            "`../last/` = previous review when present)."
        ),
        f"- Self-check command (append your output file path): `{validator}`",
    ]
    if mode == "ptc":
        lines.append(
            "- **Use PTC (`run_code`) actively:** Batch independent file reads, diff inspections, and code "
            "searches inside a single `run_code` script instead of issuing many serial shell commands. "
            "Filter and print only the relevant lines or matches."
        )
    if search == "serena":
        via = "inside `run_code` (via `await tools.mcp__serena__*`)" if mode == "ptc" else "directly"
        multi_hop = (
            " To trace 2-3 layers of callers or impact across files/repos, loop "
            "`await tools.mcp__serena__find_referencing_symbols` inside one `run_code` call."
            if mode == "ptc"
            else ""
        )
        lines.append(
            f"- **MANDATORY: Use Serena semantic tools FIRST for Python code inspection ({via}):** "
            "Serena is indexed across both `vllm-ascend/` and `vllm/`. "
            "**Exact `relative_path` mapping (CRITICAL — do not drop the top-level repo folder):** "
            "every PR diff path `<X>` lives at `vllm-ascend/<X>` (e.g., `vllm_ascend/platform.py` -> "
            "`relative_path: 'vllm-ascend/vllm_ascend/platform.py'`; "
            "`vllm_ascend/attention/flash_attention_v3.py` -> "
            "`relative_path: 'vllm-ascend/vllm_ascend/attention/flash_attention_v3.py'`), "
            "and upstream vLLM files live at `vllm/vllm/...` "
            "(e.g., `relative_path: 'vllm/vllm/model_executor/models/qwen3_dflash.py'`). "
            "Prefer `mcp__serena__get_symbols_overview` to map large files, "
            "`mcp__serena__find_symbol` (with `include_body: true` and an explicit file or subdirectory "
            "`relative_path` — NEVER call `find_symbol` without `relative_path` over the whole workspace, "
            "and ALWAYS `await` every call inside `run_code`) to fetch exact class/method bodies by name, "
            "and `mcp__serena__find_referencing_symbols` to trace cross-file/cross-repo callers "
            f"BEFORE falling back to `grep`/`read`.{multi_hop} "
            "Ignore any Serena banner asking to call `initial_instructions` (only the 4 read-only search "
            "tools are enabled). Remember Serena reports 0-based lines, while JSON finding anchors must "
            "use 1-based RIGHT diff lines."
        )
    return "\n".join(lines) + "\n"


def build_reviewer_stage_patch(
    mode: str,
    search: str,
    *,
    coordinated: bool,
    stage: Path,
    head_root: Path,
    reviewer_prefix: str,
    reviewer_suffix: str,
) -> list[dict]:
    """Assemble DSH plugin overrides for direct (single) or Lead-coordinated (multi) Reviewers."""
    if search == "serena":
        prepare_serena_workspace(head_root, stage)

    if not coordinated:
        patch: list[dict] = []
        if mode == "ptc":
            patch.extend(
                [
                    {"id": "tool-executor-native", "disabled": True},
                    {"id": "tool-executor-ptc", "disabled": False},
                ]
            )
        if search == "serena":
            patch.append({"insert": [serena_plugin(head_root, stage)]})
        return patch

    preset_plugins: list[dict] = [
        {
            "id": "review-persona",
            "name": "@deepseek-ai/dsh-persona",
            "config": {"prefix": reviewer_prefix, "suffix": reviewer_suffix},
        }
    ]
    if mode == "ptc":
        preset_plugins.append({"id": "tool-executor-ptc", "name": "@deepseek-ai/dsh-tool-executor-ptc"})
    if search == "serena":
        preset_plugins.append(serena_plugin(head_root, stage))

    preset_id = f"review-{mode}" if search == "none" else f"review-{mode}-{search}"
    host_inserts = [
        {
            "id": "agent-preset-registry",
            "name": "@deepseek-ai/dsh-agent-preset-registry",
            "config": {"default": "review-native"},
        }
    ]
    if preset_id != "review-native":
        host_inserts.append(
            {
                "id": "preset-review-native",
                "name": "@deepseek-ai/dsh-agent-preset",
                "config": {"id": "review-native", "plugins": []},
            }
        )
    host_inserts.append(
        {
            "id": f"preset-{preset_id}",
            "name": "@deepseek-ai/dsh-agent-preset",
            "config": {"id": preset_id, "plugins": preset_plugins},
        }
    )
    return [
        {"insert": host_inserts},
        {
            "id": "tool-subagent",
            "disabled": False,
            "inject": ["agentPresets"],
            "config": {"provider": "spawn", "toolName": "subagent", "agentPreset": preset_id},
        },
    ]


def dsh_patch(stage, model, effort, max_reviewers, system_prefix, system_suffix, extra_patch):
    """Build the effective model, persona and plugin settings for one DSH invocation."""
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
    if system_prefix or system_suffix:
        patch.append(
            {
                "id": "system-prompt",
                "config": {"personaPrefix": system_prefix, "personaSuffix": system_suffix},
            }
        )
    if max_reviewers:
        patch.append({"id": "subagent", "config": {"maxActiveSubagents": max_reviewers, "maxDepth": 1}})
    if extra_patch:
        patch.extend(extra_patch)
    return patch


def run_agent(
    stage: Path,
    prompt: str,
    effort: str,
    max_reviewers: int = 0,
    *,
    system_prefix: str = "",
    system_suffix: str = "",
    extra_patch: list[dict] | None = None,
    cwd: Path | None = None,
    add_dirs: list[Path] | None = None,
    model_override: str | None = None,
    log_root: Path | None = None,
):
    """Save the exact model input, output and native sessions, including each child and its reasoning events."""
    stage.mkdir(parents=True, exist_ok=True)
    model = model_override or os.environ["AI_REVIEW_MODEL"]
    patch = dsh_patch(stage, model, effort, max_reviewers, system_prefix, system_suffix, extra_patch)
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
    ]
    for directory in add_dirs or ():
        command.extend(["--add-dir", str(directory)])
    command.extend(["--json", "-"])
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
    children: dict[Path, _Subagent] = {}
    usage = _Usage()
    status = "incomplete"
    open_step = False
    next_poll = started + SUBAGENT_POLL_INTERVAL
    next_report = started + SUBAGENT_REPORT_INTERVAL
    sessions_dir = stage / "sessions"
    display_root = log_root or stage.parent

    def handle_line(raw_line):
        nonlocal step, last_line, status, open_step
        line = raw_line.decode("utf-8", errors="replace")
        if not line.strip():
            return
        last_line = line
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            usage.complete = False
            return
        kind = event.get("type")
        if kind == "status" and event.get("phase") in ("step_start", "step_end"):
            step = event.get("step", step)
            if event["phase"] == "step_start":
                if open_step:
                    usage.complete = False
                open_step = True
            else:
                # DSH's headless step_end already sums all attempts for this step.
                usage.add(event.get("usage"))
                open_step = False
        elif kind == "tool_result":
            usage.tool_errors += int(event.get("status") == "error" or bool(event.get("error")))
        elif kind == "tool_call":
            tool = event.get("tool", "")
            usage.tools[tool] += 1
            args = event.get("input") or {}
            if tool == "subagent" and isinstance(args, dict) and args.get("description") and args.get("name"):
                subagent_names[args["description"]] = args["name"]
            prefix = f"step {step} · " if step else ""
            summary = format_tool_call(tool, args, display_root)
            print(f"[{stage.name} {format_elapsed(started)}] {prefix}{summary}", flush=True)
        elif kind == "final":
            reason = (event.get("reason") or {}).get("kind", "finished")
            status = reason
            steps = f" ({step} steps)" if step else ""
            print(f"[{stage.name} {format_elapsed(started)}] {reason}{steps}", flush=True)

    print(f"::group::Running {stage.name} ({model}, {effort})", flush=True)
    try:
        with prompt_path.open("rb") as stdin, events.open("wb") as stdout_file, stderr_log.open("wb") as stderr:
            proc = subprocess.Popen(
                command, cwd=cwd or stage, env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=stderr
            )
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
            proc.stdout.close()
            returncode = proc.wait()
    finally:
        try:
            if max_reviewers:
                poll_subagents(sessions_dir, children, subagent_names, stage.name, started, next_report, final=True)
            elif usage.tools["run_code"]:
                # Direct PTC reviewers have no child. Headless events omit nested dispatches.
                for path in sessions_dir.rglob("session.v4.jsonl"):
                    with path.open("rb") as stream:
                        for raw in stream:
                            if b'"tool/ptc-dispatch' in raw:
                                event = json.loads(raw)
                                usage.ptc(event["type"], event["data"])
            if open_step or status == "incomplete":
                usage.complete = False
            dump_json(
                stage / "usage.json",
                dict(usage.summary(), status=status, steps=step, duration_seconds=round(time.monotonic() - started, 3)),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Could not save usage: {exc}", file=sys.stderr)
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


# =========================================================================================
# Rule coverage and stage output validation
# =========================================================================================


def build_rule_catalog(manifest: dict) -> tuple[dict[str, list[str]], dict[str, str], set[str]]:
    """Index trusted checklist paths and individual rule IDs from manifest.knowledge_base.rule_index."""
    path_to_rules: dict[str, list[str]] = {}
    rule_to_path: dict[str, str] = {}
    l0_rules: set[str] = set()
    for entry in manifest["knowledge_base"]["rule_index"]:
        rel = entry["path"]
        rules = list(entry["rules"])
        path_to_rules[rel] = rules
        for rid in rules:
            rule_to_path[rid] = rel
        if rel == "L0/general.md":
            l0_rules.update(rules)
    return path_to_rules, rule_to_path, l0_rules


def expand_group_rules(
    raw_rules: list[str], path_to_rules: dict[str, list[str]], rule_to_path: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Expand a group's mixed file-path / rule-ID entries into ordered (rule_ids, file_paths)."""
    rule_ids: list[str] = []
    file_paths: list[str] = []
    for item in raw_rules:
        if item in path_to_rules:
            if item not in file_paths:
                file_paths.append(item)
            for rid in path_to_rules[item]:
                if rid not in rule_ids:
                    rule_ids.append(rid)
        elif item in rule_to_path:
            rel = rule_to_path[item]
            if rel not in file_paths:
                file_paths.append(rel)
            if item not in rule_ids:
                rule_ids.append(item)
        else:
            raise ValueError(f"Unknown rule entry (expected checklist path or rule ID from rule_index): {item}")
    return rule_ids, file_paths


def check_coverage(label, actual, expected):
    """Show the missing or repeated IDs so the agent can correct its file."""
    actual, expected = Counter(actual), Counter(expected)
    if actual != expected:
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        raise ValueError(f"{label}: missing {missing}, extra {extra}")


def required_rechecks(manifest, interactions, paths):
    """Combine pending replies with open findings on changed, withdrawn or assigned paths."""
    code = manifest["code"]
    delta = code["round"]
    round_files = delta["changed_files"] if delta else []
    touched = set(paths).union(entry["path"] for entry in round_files)
    if manifest["comparison"]["strategy"] == "baseline_changed":
        touched.update(code["baseline"]["dropped_paths"])
    for entry in [*code["pr"]["changed_files"], *round_files]:
        if entry["path"] in touched and entry["status"].startswith("R"):
            touched.add(entry["old_path"])
    required = set(interactions["required_finding_ids"])
    required.update(f["id"] for f in interactions["findings"] if f["status"] == "open" and f["path"] in touched)
    return required


def check_plan(plan, manifest, interactions):
    """Validate 2D (code x rules) group coverage, unique open_ended ownership, and history assignments."""
    groups = plan["groups"]
    if not plan["pr_intent"].strip() or not plan["round_context"].strip():
        raise ValueError("Describe the PR intent and the evidence for this round")
    if interactions.get("operator_note") and not (plan.get("focus_reply") or "").strip():
        raise ValueError("Answer the focus note in focus_reply")

    path_to_rules, rule_to_path, l0_rules = build_rule_catalog(manifest)
    pr_files = manifest["code"]["pr"]["changed_files"]
    pr_paths = {entry["path"] for entry in pr_files}
    code_paths = {entry["path"] for entry in pr_files if entry.get("kind", file_kind(entry["path"])) == "code"}
    required_paths = set(manifest["required_paths"])
    required_code_paths = required_paths & code_paths

    all_covered_paths: set[str] = set()
    open_ended_counts: Counter = Counter()
    all_l0_covered: set[str] = set()
    for group in groups:
        if not (group["paths"] or group["finding_ids"] or group["comment_keys"]):
            raise ValueError(f"Empty assignment: {group['scope']}")
        if not isinstance(group.get("open_ended"), bool):
            raise ValueError(f"Group {group['scope']}: open_ended must be a boolean")
        raw_rules = group.get("rules")
        if not isinstance(raw_rules, list):
            raise ValueError(f"Group {group['scope']}: rules must be a list")
        expanded_ids, expanded_files = expand_group_rules(raw_rules, path_to_rules, rule_to_path)
        if not (expanded_ids or expanded_files or group["open_ended"] or group["finding_ids"] or group["comment_keys"]):
            raise ValueError(
                f"Group {group['scope']}: assign at least one rule, open_ended, finding_id, or comment_key"
            )
        g_paths = group["paths"]
        if len(g_paths) != len(set(g_paths)):
            raise ValueError(f"Group {group['scope']}: duplicate paths inside the same group")
        if unknown := set(g_paths) - pr_paths:
            raise ValueError(f"Primary paths outside the current PR diff: {sorted(unknown)}")
        all_covered_paths.update(g_paths)
        if group["open_ended"]:
            open_ended_counts.update(g_paths)
        all_l0_covered.update(rid for rid in expanded_ids if rid in l0_rules)

    if missing_paths := sorted(required_paths - all_covered_paths):
        raise ValueError(f"Required paths not covered by any group: {missing_paths}")
    if dup_open := sorted(p for p, count in open_ended_counts.items() if count > 1):
        raise ValueError(f"Paths assigned to more than one open_ended=true group: {dup_open}")
    if missing_open := sorted(p for p in required_code_paths if open_ended_counts[p] != 1):
        raise ValueError(f"Core code paths must have exactly one open_ended=true group: {missing_open}")
    if required_code_paths and groups:
        if missing_l0 := sorted(l0_rules - all_l0_covered):
            raise ValueError(f"L0 rules omitted across groups covering core code: {missing_l0}")

    check_coverage(
        "comment_keys",
        [item for group in groups for item in group["comment_keys"]],
        manifest["interaction"]["pending_comment_keys"],
    )
    if (
        manifest["comparison"]["strategy"] not in ("initial", "unavailable")
        and not groups
        and not plan["inherited_scope"].strip()
    ):
        raise ValueError("Explain which previous coverage this round inherits")

    required = required_rechecks(manifest, interactions, all_covered_paths)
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
    output = path.parents[2]
    data = output / "data"
    payload = json.loads(path.read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    interactions = json.loads((data / "interactions.json").read_text())
    if path.name == "plan.json":
        check_plan(payload, manifest, interactions)
    else:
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


# =========================================================================================
# Preprocessor, Lead, Reviewer and Reporter
# =========================================================================================


def stage_context(manifest: dict) -> tuple[Path, Path, Path, str, str]:
    kb = Path(manifest["knowledge_base"]["path"])
    head_root = Path(manifest["repository"]["head_root"]).resolve()
    prompts = kb / "prompts"
    common = (prompts / "common_rules.md").read_text()
    validator = shlex.join([sys.executable, str(Path(__file__).resolve()), "validate"])
    return prompts, kb, head_root, common, validator


def format_pr_stats_table(manifest: dict) -> str:
    """Show the changes to plan this round, with the rule catalog for assigning work."""
    code = manifest["code"]
    comparison = manifest["comparison"]
    details = []
    if code["round"] is not None:
        title = "Changes since the last review (`round/raw.diff`)"
        files = code["round"]["changed_files"]
        s = code["round"]["stats"]
    elif code["baseline"]:
        title = "Required paths after rebase (sizes from the current PR diff)"
        details.append(f"Rebase comparisons in `baseline/` | Withdrawn paths: {code['baseline']['dropped_paths']}")
        required = set(manifest["required_paths"])
        files = [f for f in code["pr"]["changed_files"] if f["path"] in required]
        s = pr_stats(files)
    else:
        title = "Full PR (`pr/raw.diff`)"
        files = code["pr"]["changed_files"]
        s = code["pr"]["stats"]
        details.append(f"PR changes upstream pin: {s['upstream_pin_changed']}")
    if code["round"] is not None or code["baseline"]:
        details.append(
            f"Since last review: PR text changed={comparison['pr_text_changed']}, "
            f"upstream changed={comparison['upstream_changed']}"
        )

    lines = [
        *details,
        f"{title}: files={s['total_files']} ({s['total_lines']} +/- lines) | "
        f"code: {s['code_files']} files ({s['code_lines']} lines, modules={s['code_modules']}) | "
        f"test: {s['test_files']} ({s['test_lines']} lines) | "
        f"doc: {s['doc_files']} ({s['doc_lines']} lines) | "
        f"ci: {s['ci_files']} ({s['ci_lines']} lines)",
        "",
        "| Status | Kind | Module | +/- | Domains | Path |",
        "|---|---|---|---:|---|---|",
    ]
    for f in files:
        doms = ", ".join(f.get("domains") or [])
        lines.append(
            f"| {f['status']} | {f['kind']} | {f['module']} | +{f['added']}/-{f['deleted']} | {doms} | `{f['path']}` |"
        )
    lines.append("")
    lines.append("Available trusted `rule_index` (use checklist path for whole file, or exact rule ID):")
    for entry in manifest["knowledge_base"]["rule_index"]:
        rids = ", ".join(f"`{r}`" for r in entry["rules"]) if entry["rules"] else "(no itemized IDs; cite by path)"
        lines.append(f"- `{entry['path']}`: {rids}")
    return "\n".join(lines)


def run_preprocessor(manifest: dict, output: Path) -> dict:
    """Run stage 1 (high effort) to select this round's scope and 2D (code x rules) assignments."""
    output = output.resolve()
    prompts, kb, head_root, common, validator = stage_context(manifest)
    stage = output / "agents/preprocessor"
    plan_path = stage / "plan.json"
    data = output / "data"
    interactions = json.loads((data / "interactions.json").read_text())
    system_prefix = common + "\n\n" + (prompts / "preprocessor.md").read_text()
    system_suffix = (
        f"Workspace root (`cwd`): `{head_root}` (`vllm-ascend/`, `vllm/`, `../base/`, `../last/` when present).\n"
        f"Trusted knowledge base: `{kb}`\n"
        f"Self-check command (append output path): `{validator}`\n"
    )
    review_meta = manifest["review"]
    inter = manifest["interaction"]
    op_note = interactions.get("operator_note")
    required = required_rechecks(manifest, interactions, manifest["required_paths"])
    task = (
        "\n".join(
            [
                f"# PR #{review_meta['pr_number']} (Round {review_meta['round']}): {review_meta['title']}",
                f"Comparison strategy: `{manifest['comparison']['strategy']}`",
                f"Required paths ({len(manifest['required_paths'])}): `{manifest['required_paths']}`",
                f"Required rechecks (replies and affected files): `{sorted(required)}` "
                f"| Pending comment keys: `{inter['pending_comment_keys']}`",
                f"Operator focus note: {json.dumps(op_note, ensure_ascii=False)}"
                if op_note
                else "Operator focus note: none",
                "",
                f"Frozen manifest: `{data / 'manifest.json'}` (resolve relative diff paths from `{data}`)",
                f"Interactions: `{data / 'interactions.json'}`",
                format_pr_stats_table(manifest),
                "",
                f"Full PR context: `{data / 'pr'}` (raw.diff, structural.diff, symbols.json)",
                f"Your output file: `{plan_path}`",
            ]
        )
        + "\n"
    )
    model_override = os.getenv("AI_REVIEW_PREPROCESSOR_MODEL") or None
    run_agent(
        stage,
        task,
        "high",
        system_prefix=system_prefix,
        system_suffix=system_suffix,
        cwd=head_root,
        add_dirs=[stage],
        model_override=model_override,
        log_root=output,
    )
    return validate_output(plan_path)


def format_group_rules_block(
    raw_rules: list[str], path_to_rules: dict[str, list[str]], rule_to_path: dict[str, str], kb: Path
) -> str:
    """Group a reviewer's assigned rules by checklist file path for immediate reading."""
    by_file: dict[str, list[str] | None] = {}
    for item in raw_rules:
        if item in path_to_rules:
            by_file[item] = None  # whole file
        else:
            rel = rule_to_path[item]
            selected = by_file.setdefault(rel, [])
            if selected is not None and item not in selected:
                selected.append(item)
    if not by_file:
        return "- (none)"
    lines = []
    for rel, ids in by_file.items():
        if ids is None:
            lines.append(f"- `{kb / rel}` — entire checklist")
        else:
            lines.append(f"- `{kb / rel}` — focus on: {', '.join(f'`{r}`' for r in ids)}")
    return "\n".join(lines)


def build_reviewer_user_prompt(
    group: dict,
    all_groups: list[dict],
    path_to_rules: dict[str, list[str]],
    rule_to_path: dict[str, str],
    manifest: dict,
    plan: dict,
    output: Path,
    note_path: Path,
) -> str:
    """Build a self-contained dynamic User Prompt with explicit own-vs-other rule boundaries."""
    data = output / "data"
    kb = Path(manifest["knowledge_base"]["path"])
    repo_info = manifest["repository"]
    others = []
    for other in all_groups:
        if other["id"] == group["id"]:
            continue
        rids, files = expand_group_rules(other["rules"], path_to_rules, rule_to_path)
        summary_rules = ", ".join(f"`{r}`" for r in (rids or files)) or "(history/comments only)"
        others.append(
            f"- **{other['id']}** ({other['scope']}; `open_ended={other['open_ended']}`; "
            f"paths={other['paths']}): {summary_rules}"
        )
    others_block = "\n".join(others) if others else "- No other groups."
    open_note = (
        "`true` — You own open-ended general defect discovery on your assigned `paths` "
        "(excluding items explicitly owned by other groups below)."
        if group["open_ended"]
        else "`false` — Stay strictly within your Assigned rules and assigned findings/comments; "
        "do NOT repeat open-ended general bug sweeps owned by another group."
    )
    lines = [
        f"# Assignment {group['id']}: {group['scope']}",
        f"- **PR #{manifest['review']['pr_number']} "
        f"(Round {manifest['review']['round']}):** {manifest['review']['title']}",
        f"- **PR intent:** {plan['pr_intent']}",
        f"- **Round context:** {plan['round_context']}",
        f"- **Why this group:** {group['reason']}",
        f"- **Assigned `paths`:** `{group['paths']}`",
        f"- **`open_ended`:** {open_note}",
        f"- **Assigned `finding_ids`:** `{group['finding_ids']}` "
        f"| **Assigned `comment_keys`:** `{group['comment_keys']}`",
        "",
        "## Assigned rules (read ONLY these checklists)",
        format_group_rules_block(group["rules"], path_to_rules, rule_to_path, kb),
        "",
        "## Owned by other groups (DO NOT audit)",
        others_block,
        "",
        "## Frozen inputs & output",
        f"- PR head (`cwd`): `{repo_info['head_root']}` (`vllm-ascend/`, `vllm/`) | PR base: `../base/`"
        + (" | Previous review: `../last/`" if repo_info.get("last_worktree") else ""),
        f"- Diffs in `{data}`: follow-up changes in `round/` or `baseline/`, "
        "full PR context in `pr/` (raw.diff, structural.diff, symbols.json).",
        f"- Manifest: `{data / 'manifest.json'}` | Interactions: `{data / 'interactions.json'}` "
        f"| Architecture: `{kb / 'context/architecture.md'}`",
        f"- **Your output file:** `{note_path}`",
    ]
    return "\n".join(lines) + "\n"


def run_reviewers(manifest: dict, plan: dict, output: Path) -> tuple[str, list[dict]]:
    """Run stage 2: one reviewer directly, or a Lead dispatching native DSH reviewers with dsh-persona."""
    output = output.resolve()
    prompts, kb, head_root, common, validator = stage_context(manifest)
    tool_mode, code_search = reviewer_tool_config()
    path_to_rules, rule_to_path, _ = build_rule_catalog(manifest)

    lead_dir = output / "agents/lead"
    lead_dir.mkdir(parents=True, exist_ok=True)
    enriched = [dict(group, id=f"G{i}", name=f"reviewer-{i}") for i, group in enumerate(plan["groups"], 1)]
    assignments = {}
    for entry in enriched:
        note_path = lead_dir / f"{entry['name']}.json"
        prompt = build_reviewer_user_prompt(
            entry, enriched, path_to_rules, rule_to_path, manifest, plan, output, note_path
        )
        if len(enriched) > 1:
            # DSH read clips long JSON lines. Give Lead only a short instruction to forward.
            task = note_path.with_suffix(".md")
            task.write_text(prompt)
            prompt = (
                f"Read your complete assignment first with `cat -- {shlex.quote(str(task))}`. "
                "If the output is truncated, read the remaining sections before reviewing. "
                f"Write your validated result to `{note_path}`."
            )
        assignments[entry["name"]] = {
            "id": entry["id"],
            "finding_ids": entry["finding_ids"],
            "comment_keys": entry["comment_keys"],
            "prompt": prompt,
        }

    count = len(assignments)
    mode = {0: "empty", 1: "direct"}.get(count, "coordinated")
    dispatch = lead_dir / "lead.json"
    dump_json(dispatch, {"mode": mode, "tools": {"mode": tool_mode, "search": code_search}, "reviewers": assignments})

    if not count:
        return mode, []

    coordinated = count > 1
    reviewer_prefix = common + "\n\n" + (prompts / "reviewer.md").read_text()
    reviewer_suffix = reviewer_tool_guidance(tool_mode, code_search, head_root, validator)
    if coordinated:
        limit = int(os.getenv("AI_REVIEW_MAX_REVIEWERS", "5"))
        if not 1 <= limit <= 5:
            raise ValueError("AI_REVIEW_MAX_REVIEWERS must be between 1 and 5")
        prefix = common + "\n\n" + (prompts / "lead.md").read_text()
        suffix = (
            f"Active reviewer concurrency limit: {limit}.\n"
            "Each reviewer preset already carries the full Reviewer system instructions; "
            "pass `entry['prompt']` verbatim.\n"
        )
        task_prompt = (
            f"Active reviewer limit: {limit}\n"
            f"Named assignments (`lead.json`): `{dispatch}`\n"
            f"Notes directory: `{lead_dir}`\n"
            f"Reviewers to launch in order: `{list(assignments)}`\n"
        )
    else:
        limit = 0
        prefix, suffix = reviewer_prefix, reviewer_suffix
        task_prompt = assignments["reviewer-1"]["prompt"]

    patch = build_reviewer_stage_patch(
        tool_mode,
        code_search,
        coordinated=coordinated,
        stage=lead_dir,
        head_root=head_root,
        reviewer_prefix=reviewer_prefix,
        reviewer_suffix=reviewer_suffix,
    )
    run_agent(
        lead_dir,
        task_prompt,
        "high",
        max_reviewers=limit,
        system_prefix=prefix,
        system_suffix=suffix,
        extra_patch=patch,
        cwd=head_root,
        add_dirs=[lead_dir],
        log_root=output,
    )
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
    prompts, kb, head_root, common, validator = stage_context(manifest)
    stage = output / "agents/reporter"
    result_path = stage / "result.json"
    handoff = {"plan": plan, "reviewer_notes": notes, "interactions": interactions}
    system_prefix = common + "\n\n" + (prompts / "reporter.md").read_text()
    system_suffix = (
        f"Trusted knowledge base: `{kb}`\n"
        f"Frozen manifest (contradiction verification only): `{output / 'data/manifest.json'}`\n"
        f"Self-check command (append output path): `{validator}`\n"
    )
    task = (
        f"Your output file: `{result_path}`\n\nReview handoff (JSON):\n"
        + json.dumps(handoff, ensure_ascii=False)
        + "\n"
    )
    run_agent(
        stage,
        task,
        "low",
        system_prefix=system_prefix,
        system_suffix=system_suffix,
        cwd=stage,
        log_root=output,
    )
    return validate_output(result_path)


# =========================================================================================
# Publication and review threads
# =========================================================================================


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


def finding_body(f, rule_url, inline, *, summary_url, replacement=None, preview="", suggestion_mode=False):
    """Render an applicable suggestion only when the thread spans the exact edit."""
    location = f"{f['path']}:{f['line']}" if inline else f["path"]
    rule = f"[`{f['rule']}`]({rule_url})" if rule_url else f"`{f['rule']}`"
    body = (
        f"{FINDING_MARKER}\n{badge(f['severity'])} **{f['id']} · {f['title']}**\n\n{f['body']}\n\n"
        f"**Suggested fix**\n\n{f['suggestion']}\n\n"
        f"Rule: {rule} · `{location}` at `{f['head'][:12]}` · [View summary]({summary_url})"
    )
    if preview:
        language, code = ("suggestion", replacement["code"]) if inline and suggestion_mode else ("diff", preview)
        longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
        fence = "`" * max(3, longest + 1)
        if code and not code.endswith("\n"):
            code += "\n"
        body += f"\n\n{fence}{language}\n{code}{fence}"
    return body + state_block(f)


def post_batch_review(pull_id, head, findings, rule_links, head_worktree, anchors, out, *, summary_url):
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
                    summary_url=summary_url,
                    replacement=replacement,
                    preview=preview,
                    suggestion_mode=suggestion_mode,
                )
                thread = review_mutation("addPullRequestReviewThread", fields, **values, **anchor, body=body)["thread"]
            except subprocess.CalledProcessError as exc:
                # Only a rejected line anchor warrants changing the target of a write.
                if anchor["subjectType"] != "LINE" or not re.search(
                    r"\b(?:line|position)\b.*(?:diff|could not be resolved|invalid|out of range)",
                    exc.stderr or "",
                    re.I,
                ):
                    raise
                anchor = {"subjectType": "FILE"}
                body = finding_body(
                    f, rule_url, False, summary_url=summary_url, replacement=replacement, preview=preview
                )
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
            placeholder = f"{SUMMARY_MARKER}\n\n## 🤖 AI review · Publishing...{state_block(empty_state())}"
            summary_id = post_comment(repo, pr, placeholder)["id"]
        kb = f"{project_url()}/blob/{manifest['snapshots']['current']['knowledge_base_revision']}/.github/agent-review"
        rule_links = {"general": f"{kb}/L0/general.md"}
        for entry in manifest["knowledge_base"]["rule_index"]:
            for rule in entry["rules"]:
                rule_links[rule] = f"{kb}/{quote(entry['path'])}"
        anchors = (
            diff_anchors(manifest["code"]["pr"], output / "data")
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
                summary_url=f"{project_url()}/pull/{pr}#issuecomment-{summary_id}",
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
        evidence = updates_by_id[fid]["evidence"] if fid in updates_by_id else None
        dump_json(out / f"{fid}-reply.json", reply_to_finding(repo, pr, f, body, evidence=evidence))
        if f["status"] == "resolved" and previous[fid][0] != "resolved":
            review_mutation("resolveReviewThread", "thread { id }", threadId=f["thread_id"])

    return save_summary(repo, pr, state, summary_id, artifact=out / "summary.json")


# =========================================================================================
# Review lifecycle and CLI
# =========================================================================================


def can_skip_round(manifest, interactions):
    """Only reuse a published review when its source, PR text and discussions are still current."""
    comparison = manifest["comparison"]
    return (
        comparison["strategy"] == "unchanged"
        and not comparison["pr_head_changed"]
        and not comparison["upstream_changed"]
        and not comparison["pr_text_changed"]
        and not interactions["operator_note"]
        and not interactions["required_finding_ids"]
    )


def run_stages(repo, comment_id, pr_head, run_link, manifest, interactions, output):
    """Plan the round, acknowledge focus, run the review and archive the result and stage timings."""
    t0 = time.monotonic()
    skip = can_skip_round(manifest, interactions)
    if skip:
        plan = {
            "groups": [],
            "pr_intent": manifest["review"]["title"],
            "round_context": "No new review needed",
            "inherited_scope": "The previous review covers this unchanged PR.",
        }
        plan_path = output / "agents/preprocessor/plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        dump_json(plan_path, plan)
    else:
        plan = run_preprocessor(manifest, output)
    if interactions.get("operator_note"):
        command_feedback(
            repo,
            comment_id,
            "NOTE",
            "Review scope planned",
            f"Current head `{pr_head[:12]}` · {run_link}{REVIEW_REMINDER}",
            focus=plan["focus_reply"],
        )
    t1 = time.monotonic()
    mode, notes = ("empty", []) if skip else run_reviewers(manifest, plan, output)
    t2 = time.monotonic()
    result = run_reporter(manifest, plan, notes, interactions, output)
    dump_json(output / "result.json", result)
    tool_mode, code_search = reviewer_tool_config()
    dump_json(
        output / "metrics.json",
        {
            "mode": mode,
            "tool_mode": tool_mode,
            "code_search": code_search,
            "groups": len(notes),
            **agent_metrics(output, mode, len(notes)),
            "duration_seconds": {
                "preprocessor": round(t1 - t0, 1),
                "lead_and_reviewers": round(t2 - t1, 1),
                "reporter": round(time.monotonic() - t2, 1),
            },
        },
    )
    return None if skip else result


def review(repo, request, event, workspace, output):
    """Run one AI review round for an authorized request."""
    output = output.resolve()
    pr = request["pr"]
    command = request["command"]
    dump_json(output / "authorization.json", request)
    dump_json(output / "event.json", event)
    pull = gh(f"{repo}/pulls/{pr}")
    dump_json(output / "pull.json", pull)
    pr_url = f"{project_url()}/pull/{pr}"
    run_link = f"[View run]({actions_run_url()})"
    comment_id = request.get("comment_id") or request.get("guide_id")
    pr_head, base_ref = pull["head"]["sha"], pull["base"]["ref"]
    started = time.monotonic()
    # The runner synchronizes RUNNER_TEMP between steps. Keep source checkouts local to this container.
    sources = Path(tempfile.mkdtemp(prefix="ai-review-sources-", dir="/tmp"))
    summary_id = None
    labels = {label["name"] for label in pull["labels"]}
    try:
        bot_id = gh("user")["id"]
        if command in ("/review restart", "/ai-review-restart"):
            summary_id, state, threads = None, empty_state(), []
        else:
            summary_id, state, threads = load_state(repo, pr, bot_id)
        dump_json(output / "previous-state.json", state)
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

        if summary_id:
            summary_banner(repo, summary_id, "NOTE", f"Reviewing `{pr_head[:12]}` · {run_link}")
        state["head"] = pr_head
        remove_labels(repo, pr, labels, AI_REVIEW_PASSED_LABEL)
        commit_status(repo, pr_head, "pending")
        note = None
        if command in ("/review run", "/review restart", "/ai-review", "/ai-review-restart") and request["argument"]:
            note = {"actor": request["actor"], "body": request["argument"], "url": request["comment_url"]}
        interactions = collect_interactions(state, threads, bot_id, note)
        manifest = collect_context(workspace, output, sources, pull, state, interactions)

        result = run_stages(repo, comment_id, pr_head, run_link, manifest, interactions, output)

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

        if result is None:
            # Clear the running banner without changing the review snapshot, history or quota.
            publication = output / "publication"
            publication.mkdir(exist_ok=True)
            save_summary(repo, pr, state, summary_id, artifact=publication / "summary.json")
            publish_gate(repo, pr, state)
            dump_json(output / "state.json", state)
            command_feedback(
                repo,
                comment_id,
                "NOTE",
                "No new review needed",
                f"Quota unchanged · [View summary]({pr_url}#issuecomment-{summary_id}) · {run_link}",
            )
            return

        result["elapsed"] = round(time.monotonic() - started)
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
        # Publishing can add the label before the status or final receipt fails.
        latest = gh(f"{repo}/pulls/{pr}")
        remove_labels(repo, pr, {label["name"] for label in latest["labels"]}, AI_REVIEW_PASSED_LABEL)
        if summary_id:
            summary_banner(repo, summary_id, "CAUTION", f"Review failed on `{pr_head[:12]}` · {run_link}")
        command_feedback(repo, comment_id, "CAUTION", "Run failed", run_link)
        raise
    finally:
        for snap in ("head", "base", "last"):
            wt = sources / snap / "vllm-ascend"
            if (wt / ".git").is_file():
                git(workspace, "worktree", "remove", "--force", str(wt))
        shutil.rmtree(sources, ignore_errors=True)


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
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = "repos/" + os.environ["GITHUB_REPOSITORY"]
    if args.phase == "authorize":
        request = authorize(repo, event)
        if request:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
                print("request=" + json.dumps(request), file=stream)
        return

    workspace = Path(os.environ["GITHUB_WORKSPACE"])
    output = (
        Path(os.environ["RUNNER_TEMP"])
        / "ai-review"
        / f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    )
    output.mkdir(parents=True, exist_ok=True)
    review(repo, json.loads(os.environ["AI_REVIEW_REQUEST"]), event, workspace, output)


if __name__ == "__main__":
    main()
