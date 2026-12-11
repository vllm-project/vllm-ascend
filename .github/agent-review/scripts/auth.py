"""Authorize GitHub PR events, handle lightweight commands, or queue a review run."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from config import (
    AGENT_REVIEW_DIR,
    AI_REVIEW_LABEL,
    AI_REVIEW_PASSED_LABEL,
    FINDING_MARKER,
    MARKER_PREFIX,
    NOTICE_MARKER,
    AuthRequest,
    ReviewConfig,
    actions_run_url,
    parse_allowlist,
    project_url,
)
from github_client import GitHubClient
from publish import (
    load_state,
    publish_gate,
    record_round_changes,
    save_summary,
    update_feedback,
    update_finding_state,
)

COMMENT_COMMANDS = ("/ai-review", "/ai-review-waive", "/ai-review-restart", "/ai-review-clean")
PR_ACTIONS = ("synchronize", "labeled", "unlabeled")


def _clean_comments(gh: GitHubClient, labels: set[str]) -> tuple[int, int]:
    """Delete all AI review issue comments and review threads on this PR."""
    issue_count = 0
    for comment in gh.issue_comments():
        if (comment["user"] or {}).get("id") == gh.bot_id and comment["body"].startswith(MARKER_PREFIX):
            gh.delete_issue_comment(comment["id"])
            issue_count += 1

    pull_comments = gh.review_comments()
    ai_roots = {
        c["id"]
        for c in pull_comments
        if (c["user"] or {}).get("id") == gh.bot_id and c["body"].startswith(FINDING_MARKER)
    }
    to_delete = [c for c in pull_comments if c.get("in_reply_to_id") in ai_roots] + [
        c for c in pull_comments if c["id"] in ai_roots
    ]
    for comment in to_delete:
        gh.delete_review_comment(comment["id"])

    gh.remove_labels(labels, AI_REVIEW_PASSED_LABEL)
    return issue_count, len(to_delete)


def _waive_findings(
    gh: GitHubClient,
    pr_head: str,
    comment_url: str,
    selector: str,
    reason: str,
    actor: str,
    cfg: ReviewConfig,
) -> int | None:
    """Waive one finding (any status) or all open findings; return summary_id on success."""
    summary_id, state = load_state(gh)
    if not summary_id:
        return None

    selected = (
        [f for f in state.findings if f["status"] == "open"]
        if selector == "all"
        else [f for f in state.findings if f["id"] == selector]
    )
    if not selected:
        return None

    before = {f["id"]: f["status"] for f in state.findings}
    for f in selected:
        gh.reply_review_comment(f["comment_id"], f"**Waived by `{actor}`**\n\n{reason}")
        gh.resolve_thread(f["thread_id"])
        f.update(status="waived", evidence=reason, waived_by=actor)
        update_finding_state(gh, f)

    record_round_changes(state, before, f"After R{state.round_total} (manual)", comment_url)
    save_summary(gh, state, summary_id, cfg)
    if pr_head == state.head:
        publish_gate(gh, state)
    return summary_id


def authorize(
    repo: str,
    event: dict[str, Any],
    workspace: Path,
    cfg: ReviewConfig | None = None,
    *,
    client: GitHubClient | None = None,
) -> AuthRequest | None:
    """Authorize a PR event: finish lightweight actions immediately, or queue a review run."""
    actor = event["sender"]["login"]
    comment = event.get("comment")
    argument = ""

    # 1. Parse trigger event (issue comment command vs PR action).
    if comment:
        if event["sender"]["type"] == "Bot":
            return None
        parts = comment["body"].strip().split(maxsplit=1)
        command = parts[0] if parts else ""
        if command not in COMMENT_COMMANDS:
            return None
        pr = int(event["issue"]["number"])
        argument = parts[1].strip() if len(parts) == 2 else ""
    else:
        command = event["action"]
        if command not in PR_ACTIONS:
            return None
        if command in ("labeled", "unlabeled") and (event.get("label") or {}).get("name") != AI_REVIEW_LABEL:
            return None
        pr = int(event["pull_request"]["number"])

    gh = client or GitHubClient(repo, pr)
    pull = gh.get_pull()
    if pull["state"] != "open":
        return None

    pr_head = pull["head"]["sha"]
    labels = {label["name"] for label in pull["labels"]}
    enabled = AI_REVIEW_LABEL in labels

    # 2. Lightweight PR events requiring no allowlist (push / unlabel).
    if command == "synchronize":
        gh.remove_labels(labels, AI_REVIEW_PASSED_LABEL)
        return None

    if command == "unlabeled":
        if not enabled:
            gh.remove_labels(labels, AI_REVIEW_PASSED_LABEL)
            gh.set_commit_status(pr_head, "error", actions_run_url())
        return None

    kb_dir = workspace / AGENT_REVIEW_DIR
    listed = actor in parse_allowlist((kb_dir / "allowlist.txt").read_text())

    # 3. `ai-review` labeled: allowlist only; reset quota if summary exists, else post guide and queue R1.
    if command == "labeled":
        if not enabled:
            return None
        if not listed:
            gh.remove_labels(labels, AI_REVIEW_LABEL)
            notice = f"{NOTICE_MARKER}\n> [!WARNING]\n> Only an allowlisted operator can enable AI review."
            gh.create_issue_comment(notice)
            return None

        cfg = cfg or ReviewConfig.load(kb_dir / "config.yaml")
        summary_id, state = load_state(gh)
        if summary_id:
            state.budget_used = 0
            save_summary(gh, state, summary_id, cfg)
            return None

        guide = (
            (kb_dir / "prompts/guide.md")
            .read_text()
            .format(
                author=pull["user"]["login"],
                actor=actor,
                run_url=actions_run_url(),
                allowlist_url=f"{project_url()}/blob/{os.environ['GITHUB_SHA']}/{AGENT_REVIEW_DIR}/allowlist.txt",
            )
            .rstrip()
        )
        guide_id = gh.create_issue_comment(guide)["id"]
        return AuthRequest(pr=pr, command=command, argument="", actor=actor, guide_id=guide_id)

    # 4. Comment commands: check permissions/enabled state, then run immediately or queue.
    def reply(level: str, title: str, detail: str) -> None:
        update_feedback(gh, comment["id"], level, title, detail)

    if command in ("/ai-review-clean", "/ai-review-restart") and not listed:
        reply("CAUTION", "Permission denied", "Only an allowlisted operator can use this command.")
        return None

    if command == "/ai-review-clean":
        issue_count, review_count = _clean_comments(gh, labels)
        reply("TIP", "Cleaned", f"Removed {issue_count} issue comment(s) and {review_count} review comment(s).")
        return None

    if not listed and actor != pull["user"]["login"]:
        reply("CAUTION", "Permission denied", "Only the PR author or an allowlisted operator can use this command.")
        return None

    if not enabled:
        reply("WARNING", "Not enabled", f"Ask an allowlisted operator to apply the `{AI_REVIEW_LABEL}` label.")
        return None

    if command == "/ai-review-waive":
        selector, _, raw_reason = argument.partition(" ")
        reason = raw_reason.strip()
        if not selector or not reason:
            reply("WARNING", "Waiver rejected", "Provide a finding ID or `all` and a reason.")
            return None

        cfg = cfg or ReviewConfig.load(kb_dir / "config.yaml")
        summary_id = _waive_findings(gh, pr_head, comment["html_url"], selector, reason, actor, cfg)
        if not summary_id:
            reply("WARNING", "Waiver rejected", "No matching finding to waive.")
            return None

        reply(
            "TIP",
            f"Waiver applied to `{selector}`",
            f"[View summary]({project_url()}/pull/{pr}#issuecomment-{summary_id})",
        )
        return None

    title = (
        "Queued (restart)"
        if command == "/ai-review-restart"
        else ("Queued (with focus note)" if argument else "Queued")
    )
    reply("NOTE", title, f"Current head `{pr_head[:12]}` · [View run]({actions_run_url()})")
    return AuthRequest(
        pr=pr,
        command=command,
        argument=argument,
        actor=actor,
        comment_id=comment["id"],
        comment_url=comment["html_url"],
    )
