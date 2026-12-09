"""Unit tests for the three-stage AI PR review runner."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai_review as ai

BOT_ID = 9001
BASE_SHA = "1" * 40
HEAD_SHA = "2" * 40
HEAD_SHA_2 = "3" * 40
UPSTREAM_SHA = "4" * 40
KB_SHA = "5" * 40


# --- Test fixtures & fakes ---


class FakeGitHub:
    """In-memory fake for the GitHub REST and GraphQL calls used by ai_review."""

    def __init__(self, pr=42, author="author", head=HEAD_SHA, base_ref="main", labels=None):
        self.pull = {
            "number": pr,
            "node_id": f"PR_{pr}",
            "state": "open",
            "title": "Fix attention kernel",
            "body": "PR description",
            "user": {"login": author, "id": 100, "type": "User"},
            "base": {"ref": base_ref, "sha": BASE_SHA},
            "head": {"sha": head},
            "labels": [{"name": name} for name in (labels or [])],
        }
        self.issue_comments = {}
        self.pull_comments = {}
        self.statuses = []
        self.resolved_threads = []
        self.deleted_reviews = []
        self.submitted_reviews = []
        self.fail_inline_paths = set()
        self.fail_file_paths = set()
        self.next_id = 1000

    def _alloc(self):
        self.next_id += 1
        return self.next_id

    @property
    def label_names(self):
        return {label["name"] for label in self.pull["labels"]}

    def set_labels(self, *names):
        self.pull["labels"] = [{"name": name} for name in names]

    def add_issue_comment(self, body, *, login="author", user_id=100, user_type="User"):
        cid = self._alloc()
        self.issue_comments[cid] = {
            "id": cid,
            "body": body,
            "html_url": f"https://github.com/org/repo/pull/{self.pull['number']}#issuecomment-{cid}",
            "user": {"id": user_id, "login": login, "type": user_type},
        }
        return self.issue_comments[cid]

    def add_pull_comment(self, body, *, in_reply_to=None, login="author", user_id=100, user_type="User"):
        cid = self._alloc()
        self.pull_comments[cid] = {
            "id": cid,
            "body": body,
            "in_reply_to_id": in_reply_to,
            "html_url": f"https://github.com/org/repo/pull/{self.pull['number']}#discussion_r{cid}",
            "created_at": f"2026-01-01T00:00:{cid % 60:02d}Z",
            "user": {"id": user_id, "login": login, "type": user_type},
        }
        return self.pull_comments[cid]

    def command_event(self, body, *, actor="author", actor_type="User"):
        comment = self.add_issue_comment(body, login=actor, user_id=200, user_type=actor_type)
        return {
            "issue": {"number": self.pull["number"]},
            "comment": deepcopy(comment),
            "sender": {"login": actor, "type": actor_type},
        }

    def pr_event(self, action, *, actor="maintainer"):
        return {
            "action": action,
            "pull_request": {"number": self.pull["number"]},
            "sender": {"login": actor, "type": "User"},
        }

    def gh(self, endpoint, *args, payload=None):
        """Emulate ai_review.gh() for REST and GraphQL endpoints."""
        method = args[args.index("--method") + 1] if "--method" in args else ("POST" if payload is not None else "GET")
        pr = self.pull["number"]
        repo = "repos/org/repo"

        if endpoint == "user":
            return {"id": BOT_ID, "login": "ai-bot", "type": "Bot"}
        if endpoint == f"{repo}/pulls/{pr}":
            return deepcopy(self.pull)
        if endpoint.startswith(f"{repo}/issues/{pr}/comments"):
            if method == "POST":
                return deepcopy(
                    self.add_issue_comment(payload["body"], login="ai-bot", user_id=BOT_ID, user_type="Bot")
                )
            return [deepcopy(list(self.issue_comments.values()))]
        if endpoint.startswith(f"{repo}/issues/comments/"):
            cid = int(endpoint.rsplit("/", 1)[1])
            if method == "GET":
                return deepcopy(self.issue_comments[cid])
            if method == "PATCH":
                self.issue_comments[cid]["body"] = payload["body"]
                return deepcopy(self.issue_comments[cid])
            if method == "DELETE":
                del self.issue_comments[cid]
                return None
        if endpoint.startswith(f"{repo}/pulls/{pr}/comments") and "/replies" not in endpoint:
            return [deepcopy(list(self.pull_comments.values()))]
        if endpoint.startswith(f"{repo}/pulls/{pr}/comments/") and endpoint.endswith("/replies"):
            root_id = int(endpoint.split("/")[-2])
            return deepcopy(
                self.add_pull_comment(
                    payload["body"], in_reply_to=root_id, login="ai-bot", user_id=BOT_ID, user_type="Bot"
                )
            )
        if endpoint.startswith(f"{repo}/pulls/comments/") and method == "DELETE":
            cid = int(endpoint.rsplit("/", 1)[1])
            del self.pull_comments[cid]
            return None
        if endpoint == f"{repo}/issues/{pr}/labels" and method == "POST":
            existing = self.label_names
            for name in payload["labels"]:
                if name not in existing:
                    self.pull["labels"].append({"name": name})
            return deepcopy(self.pull["labels"])
        if endpoint.startswith(f"{repo}/issues/{pr}/labels/") and method == "DELETE":
            name = endpoint.rsplit("/", 1)[1]
            self.pull["labels"] = [label for label in self.pull["labels"] if label["name"] != name]
            return None
        if endpoint.startswith(f"{repo}/statuses/") and method == "POST":
            self.statuses.append((endpoint.rsplit("/", 1)[1], payload["state"]))
            return payload
        if endpoint.startswith("repos/vllm-project/vllm/commits/"):
            return {"sha": UPSTREAM_SHA}
        if endpoint == "graphql":
            return self._graphql(payload["query"], payload["variables"]["input"])
        raise AssertionError(f"Unhandled gh call: {method} {endpoint} {args}")

    def _graphql(self, query, values):
        if "addPullRequestReview(" in query:
            rid = f"PRR_{self._alloc()}"
            return {"data": {"addPullRequestReview": {"pullRequestReview": {"id": rid}}}}
        if "addPullRequestReviewThread(" in query:
            if values["subjectType"] == "LINE" and values["path"] in self.fail_inline_paths:
                raise subprocess.CalledProcessError(1, "gh")
            if values["subjectType"] == "FILE" and values["path"] in self.fail_file_paths:
                raise subprocess.CalledProcessError(1, "gh")
            comment = self.add_pull_comment(values["body"], login="ai-bot", user_id=BOT_ID, user_type="Bot")
            tid = f"PRRT_{comment['id']}"
            node = {"fullDatabaseId": str(comment["id"]), "url": comment["html_url"], "body": comment["body"]}
            return {"data": {"addPullRequestReviewThread": {"thread": {"id": tid, "comments": {"nodes": [node]}}}}}
        if "submitPullRequestReview(" in query:
            assert "body" not in values
            assert values["event"] == "COMMENT"
            self.submitted_reviews.append(values)
            return {
                "data": {
                    "submitPullRequestReview": {
                        "pullRequestReview": {
                            "id": values["pullRequestReviewId"],
                            "url": "https://r",
                            "state": "COMMENTED",
                        }
                    }
                }
            }
        if "deletePullRequestReview(" in query:
            self.deleted_reviews.append(values["pullRequestReviewId"])
            return {"data": {"deletePullRequestReview": {"clientMutationId": None}}}
        if "resolveReviewThread(" in query:
            self.resolved_threads.append(values["threadId"])
            return {"data": {"resolveReviewThread": {"thread": {"id": values["threadId"]}}}}
        raise AssertionError(f"Unhandled graphql query: {query}")


@pytest.fixture
def env_gh(monkeypatch, tmp_path):
    """Set standard GitHub env vars, create workspace with allowlist, and patch ai.gh."""
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "777")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_SHA", KB_SHA)
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "tmp"))
    monkeypatch.setenv("AI_REVIEW_MODEL", "test-model")
    monkeypatch.setenv("AI_REVIEW_API", "https://gateway.example.invalid")
    monkeypatch.setenv("AI_REVIEW_KEY", "secret-key")
    ws = tmp_path / "ws"
    kb = ws / ".github/agent-review"
    (kb / "prompts").mkdir(parents=True)
    (kb / "L0").mkdir()
    (kb / "L1").mkdir()
    (kb / "context").mkdir()
    (kb / "allowlist.txt").write_text("# ops\nmaintainer\ntriager # inline comment\n")
    (kb / "domains.yaml").write_text("domains:\n  - name: core\n    paths: ['vllm_ascend/*.py']\n")
    (kb / "L0/general.md").write_text("- `general#bug` [Default: MUST-FIX]: Real bug.\n")
    (kb / "L1/checklist.md").write_text("- `L1#style` [Default: SHOULD-FIX]: Keep clean.\n")
    (kb / "context/architecture.md").write_text("# Arch\n")
    for name in ("common_rules.md", "preprocessor.md", "lead.md", "reviewer.md", "reporter.md"):
        (kb / "prompts" / name).write_text(f"# {name}\n")
    fake = FakeGitHub()
    monkeypatch.setattr(ai, "gh", fake.gh)
    return fake, ws


def git_run(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def write_and_commit(repo: Path, files: dict[str, str | None], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
    git_run(repo, "add", "-A")
    git_run(repo, "commit", "-m", message)
    return git_run(repo, "rev-parse", "HEAD")


def init_git_repos(tmp_path: Path):
    """Create a local bare upstream vllm repo, origin repo, and working clone."""
    upstream = tmp_path / "upstream-vllm"
    upstream.mkdir()
    git_run(upstream, "init", "-b", "main")
    git_run(upstream, "config", "user.email", "test@example.com")
    git_run(upstream, "config", "user.name", "Test")
    upstream_sha = write_and_commit(upstream, {"README.md": "vllm\n"}, "init vllm")

    repo = tmp_path / "work"
    repo.mkdir()
    git_run(repo, "init", "-b", "main")
    git_run(repo, "config", "user.email", "test@example.com")
    git_run(repo, "config", "user.name", "Test")
    base_sha = write_and_commit(
        repo,
        {
            "AGENTS.md": "# Guidelines\n",
            ".github/vllm-main-verified.commit": upstream_sha + "\n",
            ".github/vllm-release-tag.commit": "v0.9.0\n",
            ".github/agent-review/domains.yaml": (
                "domains:\n"
                "  - name: core\n"
                "    paths: ['src/*.py']\n"
                "  - name: doc-quality\n"
                "    paths: ['docs/*.md']\n"
            ),
            ".github/agent-review/L0/general.md": "- `general#bug` [Default: MUST-FIX]: Bug.\n",
            ".github/agent-review/L1/checklist.md": "- `L1#rule` [Default: SHOULD-FIX]: Rule.\n",
            ".github/agent-review/L2/core/checklist.md": "- `L2-core#check` [Default: SHOULD-FIX]: Core check.\n",
            ".github/agent-review/L2/core/lessons/01.md": "- `L2-core#lesson` [Default: NIT]: Lesson.\n",
            ".github/agent-review/context/architecture.md": "# Arch\n",
            "src/app.py": "def calc(x):\n    return x + 1\n",
        },
        "initial",
    )
    origin = tmp_path / "origin.git"
    subprocess.check_call(["git", "clone", "--bare", str(repo), str(origin)])
    git_run(repo, "remote", "add", "origin", str(origin))
    return repo, origin, upstream, base_sha, upstream_sha


def seed_summary(fake: FakeGitHub, findings=None, *, head=HEAD_SHA, round_total=1, budget_used=1, guide_id=None):
    state = ai.empty_state() | {
        "head": head,
        "round_total": round_total,
        "budget_used": budget_used,
        "findings": findings or [],
        "round_history": [
            {
                "label": f"R{round_total}",
                "comment_url": "https://github.com/org/repo/pull/42#issuecomment-1",
                "new": [f["id"] for f in (findings or [])],
                "resolved": [],
                "waived": [],
                "reopened": [],
                "open": sum(1 for f in (findings or []) if f["status"] == "open"),
            }
        ],
        "last_review": {"snapshot": None, "summary": "- Initial summary.", "run_url": "https://run", "elapsed": 12},
    }
    if guide_id is not None:
        state["guide_id"] = guide_id
    return ai.save_summary("repos/org/repo", fake.pull["number"], state, None), state


# --- 1. Helpers, state & board rendering ---


def test_parse_allowlist_and_command_feedback(env_gh):
    fake, _ = env_gh
    assert ai.parse_allowlist("# header\nalice\n  bob # maintainer\n\n") == {"alice", "bob"}

    comment = fake.add_issue_comment("/ai-review check memory")
    ai.command_feedback(
        "repos/org/repo", comment["id"], "NOTE", "Queued", "Head `222222222222` · [View run](https://r)"
    )
    ai.command_feedback(
        "repos/org/repo",
        comment["id"],
        "NOTE",
        "Review scope planned",
        "Head `222222222222` · [View run](https://r)",
        focus="Checking `model.py`.",
    )
    planned = fake.issue_comments[comment["id"]]["body"]
    assert planned.startswith("/ai-review check memory\n\n<!-- ai-review-receipt -->")
    assert "[View run](https://r)" in planned
    assert "<summary>Review focus</summary>\n\nChecking `model.py`." in planned

    ai.command_feedback(
        "repos/org/repo",
        comment["id"],
        "TIP",
        "Round 2 completed (42s)",
        "Commit `222222222222` · [View summary](https://s) · [View run](https://r)",
        summary_title="Round 2 summary",
        summary="- **Fixed**: memory leak.",
    )
    done = fake.issue_comments[comment["id"]]["body"]
    assert "**AI Review · Round 2 completed (42s)** · Commit `222222222222`" in done
    assert "> [!TIP]" not in done
    assert "<summary>Review focus</summary>\n\nChecking `model.py`." in done
    assert "<summary>Round 2 summary</summary>\n\n- **Fixed**: memory leak." in done


def test_summary_board_render_and_state_roundtrip(env_gh):
    fake, _ = env_gh
    guide = fake.add_issue_comment(f"{ai.GUIDE_MARKER}\nGuide", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    findings = [
        {
            "id": "F001",
            "path": "a.py",
            "line": 10,
            "anchor_kind": "line",
            "severity": "MUST-FIX",
            "rule": "general#bug",
            "title": "Bad <tag> | check",
            "status": "open",
            "url": "https://github.com/org/repo/pull/42#discussion_r1",
        },
        {
            "id": "F002",
            "path": "b.py",
            "line": None,
            "anchor_kind": "file",
            "severity": "SHOULD-FIX",
            "rule": "L1#style",
            "title": "Old issue",
            "status": "resolved",
            "url": "https://github.com/org/repo/pull/42#discussion_r2",
        },
        {
            "id": "F003",
            "path": "c.py",
            "line": 5,
            "anchor_kind": "line",
            "severity": "NIT",
            "rule": "general#nit",
            "title": "Minor",
            "status": "waived",
            "waived_by": "author",
            "url": "https://github.com/org/repo/pull/42#discussion_r3",
        },
    ]
    state = ai.empty_state() | {
        "head": HEAD_SHA,
        "round_total": 2,
        "budget_used": 2,
        "guide_id": guide["id"],
        "findings": findings,
        "round_history": [
            {
                "label": "R1",
                "comment_url": "https://c1",
                "new": ["F001", "F002", "F003"],
                "resolved": [],
                "waived": [],
                "reopened": [],
                "open": 3,
            },
            {
                "label": "R2",
                "comment_url": "https://c2",
                "new": [],
                "resolved": ["F002"],
                "waived": ["F003"],
                "reopened": [],
                "open": 1,
            },
        ],
        "last_review": {
            "snapshot": None,
            "summary": "Should not appear on board",
            "run_url": "https://r",
            "elapsed": 30,
        },
    }
    sid = ai.save_summary("repos/org/repo", 42, state, None)
    body = fake.issue_comments[sid]["body"]
    assert "## 🤖 AI review · Changes needed" in body
    assert "| ID | Severity | Title | Location |" in body
    assert r"Bad <tag> \| check" in body
    assert "[R1](https://c1)" in body
    assert "Should not appear on board" not in body.partition(ai.STATE_DATA_MARKER)[0]
    assert "\\u003ctag\\u003e" in body.partition(ai.STATE_DATA_MARKER)[2]

    loaded_id, loaded = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert loaded_id == sid
    assert loaded["guide_id"] == guide["id"]
    assert loaded["findings"][0]["title"] == "Bad <tag> | check"


def test_review_passed_and_disposition_label(env_gh):
    state = ai.empty_state()
    state["findings"] = [{"severity": "SHOULD-FIX", "status": "open"}, {"severity": "MUST-FIX", "status": "waived"}]
    assert ai.review_passed(state)
    state["findings"].append({"severity": "MUST-FIX", "status": "open"})
    assert not ai.review_passed(state)

    assert ai.disposition_label("open", "MUST-FIX", "resolved", "MUST-FIX") == "Resolved"
    assert ai.disposition_label("resolved", "NIT", "open", "SHOULD-FIX") == "Reopened · SHOULD-FIX"
    assert ai.disposition_label("open", "SHOULD-FIX", "open", "NIT") == "Severity updated · SHOULD-FIX → NIT"
    assert ai.disposition_label("open", "MUST-FIX", "open", "MUST-FIX") == "Kept open · MUST-FIX"


# --- 2. Authorize & lightweight actions ---


def test_authorize_ignores_closed_bot_and_unknown_events(env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    assert ai.authorize("repos/org/repo", fake.command_event("hello world"), ws) is None
    assert ai.authorize("repos/org/repo", fake.command_event("/ai-review", actor="bot", actor_type="Bot"), ws) is None
    fake.pull["state"] = "closed"
    assert ai.authorize("repos/org/repo", fake.command_event("/ai-review"), ws) is None
    assert ai.authorize("repos/org/repo", fake.pr_event("labeled"), ws) is None


def test_authorize_synchronize_and_unlabeled(env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    assert ai.authorize("repos/org/repo", fake.pr_event("synchronize"), ws) is None
    assert fake.label_names == {ai.AI_REVIEW_LABEL}
    assert fake.statuses == []

    # Removing an unrelated label leaves ai-review intact.
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    assert ai.authorize("repos/org/repo", fake.pr_event("unlabeled"), ws) is None
    assert ai.AI_REVIEW_PASSED_LABEL in fake.label_names

    # Removing ai-review clears passed label and marks commit status error.
    fake.set_labels(ai.AI_REVIEW_PASSED_LABEL)
    assert ai.authorize("repos/org/repo", fake.pr_event("unlabeled"), ws) is None
    assert fake.label_names == set()
    assert fake.statuses == [(HEAD_SHA, "error")]


def test_authorize_labeled_permissions_guide_and_quota_reset(env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)

    # Non-allowlisted actor gets label removed and warning posted.
    assert ai.authorize("repos/org/repo", fake.pr_event("labeled", actor="outsider"), ws) is None
    assert ai.AI_REVIEW_LABEL not in fake.label_names
    assert any(ai.NOTICE_MARKER in c["body"] for c in fake.issue_comments.values())

    # Allowlisted actor first time posts guide and queues review.
    fake.set_labels(ai.AI_REVIEW_LABEL)
    req = ai.authorize("repos/org/repo", fake.pr_event("labeled", actor="maintainer"), ws)
    assert req["command"] == "labeled"
    guide_body = fake.issue_comments[req["guide_id"]]["body"]
    assert guide_body.startswith(ai.GUIDE_MARKER)
    assert "**Quick workflow**" in guide_body
    assert "optional `<focus>`" in guide_body

    # Reapplying label on a PR with an existing summary resets budget_used without running AI.
    sid, _ = seed_summary(fake, budget_used=15, round_total=15)
    assert ai.authorize("repos/org/repo", fake.pr_event("labeled", actor="triager"), ws) is None
    _, reloaded = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert reloaded["budget_used"] == 0
    assert reloaded["round_total"] == 15
    assert sid in fake.issue_comments


def test_authorize_review_and_restart_commands(env_gh):
    fake, ws = env_gh
    # Missing ai-review label warns author.
    ev = fake.command_event("/ai-review", actor="author")
    assert ai.authorize("repos/org/repo", ev, ws) is None
    assert "Not enabled" in fake.issue_comments[ev["comment"]["id"]]["body"]

    fake.set_labels(ai.AI_REVIEW_LABEL)
    # Non-author non-allowlisted denied.
    denied = fake.command_event("/ai-review", actor="stranger")
    assert ai.authorize("repos/org/repo", denied, ws) is None
    assert "Permission denied" in fake.issue_comments[denied["comment"]["id"]]["body"]

    # Author can run /ai-review with focus note, cannot run /ai-review-restart.
    focused = fake.command_event("/ai-review check edge case", actor="author")
    req = ai.authorize("repos/org/repo", focused, ws)
    assert req["command"] == "/ai-review" and req["argument"] == "check edge case"
    assert "Queued (with focus note)" in fake.issue_comments[focused["comment"]["id"]]["body"]

    denied_restart = fake.command_event("/ai-review-restart", actor="author")
    assert ai.authorize("repos/org/repo", denied_restart, ws) is None
    assert "Permission denied" in fake.issue_comments[denied_restart["comment"]["id"]]["body"]

    # Allowlisted operator can run /ai-review-restart.
    restart = fake.command_event("/ai-review-restart fresh look", actor="maintainer")
    req_r = ai.authorize("repos/org/repo", restart, ws)
    assert req_r["command"] == "/ai-review-restart" and req_r["argument"] == "fresh look"
    assert "Queued (restart)" in fake.issue_comments[restart["comment"]["id"]]["body"]


def test_authorize_waive_same_head_and_cross_commit(env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    root1 = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF001", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    root2 = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF002", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    findings = [
        {
            "id": "F001",
            "path": "a.py",
            "line": 1,
            "severity": "MUST-FIX",
            "rule": "general#bug",
            "title": "Bug 1",
            "status": "open",
            "comment_id": root1["id"],
            "thread_id": "T1",
            "url": root1["html_url"],
        },
        {
            "id": "F002",
            "path": "b.py",
            "line": 2,
            "severity": "MUST-FIX",
            "rule": "general#bug",
            "title": "Bug 2",
            "status": "open",
            "comment_id": root2["id"],
            "thread_id": "T2",
            "url": root2["html_url"],
        },
    ]
    seed_summary(fake, findings, head=HEAD_SHA)

    # Missing reason rejected.
    no_reason = fake.command_event("/ai-review-waive F001", actor="author")
    assert ai.authorize("repos/org/repo", no_reason, ws) is None
    assert "Waiver rejected" in fake.issue_comments[no_reason["comment"]["id"]]["body"]

    # Waive F001 on a NEWER head: updates finding/thread/summary, does NOT touch pass label or commit status.
    fake.pull["head"]["sha"] = HEAD_SHA_2
    waive1 = fake.command_event("/ai-review-waive F001 intentional design", actor="author")
    assert ai.authorize("repos/org/repo", waive1, ws) is None
    assert "Waiver applied to `F001`" in fake.issue_comments[waive1["comment"]["id"]]["body"]
    assert fake.resolved_threads == ["T1"]
    assert fake.statuses == []
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names

    # Waive remaining open finding on the reviewed head: publishes pass label and success status.
    fake.pull["head"]["sha"] = HEAD_SHA
    waive_all = fake.command_event("/ai-review-waive all accepted risk", actor="maintainer")
    assert ai.authorize("repos/org/repo", waive_all, ws) is None
    assert fake.resolved_threads == ["T1", "T2"]
    assert ai.AI_REVIEW_PASSED_LABEL in fake.label_names
    assert fake.statuses == [(HEAD_SHA, "success")]


def test_authorize_clean_removes_only_ai_comments(env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    guide = fake.add_issue_comment(f"{ai.GUIDE_MARKER}\nGuide", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    summary_id, _ = seed_summary(fake)
    human_issue = fake.add_issue_comment("Normal PR comment", login="author")
    ai_root = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF001", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    ai_reply = fake.add_pull_comment("Thanks!", in_reply_to=ai_root["id"], login="author")
    human_review = fake.add_pull_comment("Human inline note", login="reviewer")

    # Author cannot clean.
    denied = fake.command_event("/ai-review-clean", actor="author")
    assert ai.authorize("repos/org/repo", denied, ws) is None
    assert "Permission denied" in fake.issue_comments[denied["comment"]["id"]]["body"]

    # Allowlisted cleans all AI comments and passed label, leaving human comments untouched.
    clean_ev = fake.command_event("/ai-review-clean", actor="maintainer")
    assert ai.authorize("repos/org/repo", clean_ev, ws) is None
    assert guide["id"] not in fake.issue_comments and summary_id not in fake.issue_comments
    assert human_issue["id"] in fake.issue_comments
    assert ai_root["id"] not in fake.pull_comments and ai_reply["id"] not in fake.pull_comments
    assert human_review["id"] in fake.pull_comments
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    clean_body = fake.issue_comments[clean_ev["comment"]["id"]]["body"]
    assert "Removed 2 issue comment(s) and 2 review comment(s)." in clean_body


# --- 3. Interactions & git context collection ---


def test_collect_interactions_tracks_thread_and_pending_human_replies(env_gh):
    fake, _ = env_gh
    root = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF001", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    c_old = fake.add_pull_comment("First reply", in_reply_to=root["id"], login="author")
    c_bot = fake.add_pull_comment(
        "Bot response", in_reply_to=root["id"], login="ai-bot", user_id=BOT_ID, user_type="Bot"
    )
    fake.add_pull_comment(
        "Third-party bot noise", in_reply_to=root["id"], login="other-bot", user_id=999, user_type="Bot"
    )
    c_new = fake.add_pull_comment("Follow-up question", in_reply_to=root["id"], login="author")

    state = ai.empty_state() | {
        "round_total": 1,
        "findings": [{"id": "F001", "status": "open", "comment_id": root["id"], "path": "a.py"}],
    }
    interactions = ai.collect_interactions("repos/org/repo", 42, state, BOT_ID, {"actor": "author", "body": "focus"})
    assert interactions["round"] == 2
    assert interactions["required_finding_ids"] == ["F001"]
    f = interactions["findings"][0]
    assert [m["id"] for m in f["thread"]] == [c_old["id"], c_bot["id"], c_new["id"]]
    assert [m["role"] for m in f["thread"]] == ["human", "bot", "human"]
    assert [m["key"] for m in f["pending_comments"]] == [f"review:{c_new['id']}"]


def test_required_review_paths():
    pr_files = [
        {"path": "src/a.py", "status": "M", "domains": ["core"]},
        {"path": "src/b.py", "status": "R100", "old_path": "src/old.py", "domains": ["core"]},
        {"path": "docs/guide.md", "status": "M", "domains": ["doc-quality"]},
    ]
    assert ai.required_review_paths(pr_files, None, [], False) == ["docs/guide.md", "src/a.py", "src/b.py"]
    assert ai.required_review_paths(pr_files, [{"path": "src/a.py", "status": "M"}], [], False) == ["src/a.py"]
    assert ai.required_review_paths(pr_files, [{"path": "src/old.py", "status": "M"}], [], False) == ["src/b.py"]
    assert ai.required_review_paths(pr_files, [], [".github/agent-review/L2/core/checklist.md"], False) == [
        "src/a.py",
        "src/b.py",
    ]
    assert ai.required_review_paths(pr_files, [], [".github/agent-review/L0/general.md"], False) == [
        "docs/guide.md",
        "src/a.py",
        "src/b.py",
    ]
    assert ai.required_review_paths(pr_files, [], [], True) == ["docs/guide.md"]


def test_collect_context_strategies_and_rule_diffs(tmp_path, monkeypatch, env_gh):
    """Verify initial, direct, unchanged, baseline_changed, unavailable, and release tag pin without external tools."""
    repo, origin, upstream, base_sha, upstream_sha = init_git_repos(tmp_path)
    monkeypatch.setattr(ai, "write_structural_diff", lambda r, o, n, dst: dst.write_text("stub structural diff\n"))
    monkeypatch.setattr(ai, "extract_python_symbols", lambda r, files, o, n, gaps: [])
    orig_git = ai.git

    def local_git(target, *args):
        remapped = [str(upstream) if a == "https://github.com/vllm-project/vllm.git" else a for a in args]
        return orig_git(target, *remapped)

    monkeypatch.setattr(ai, "git", local_git)

    git_run(repo, "checkout", "-b", "pr-branch", base_sha)
    head1 = write_and_commit(repo, {"src/app.py": "def calc(x):\n    return x + 2\n", "src/extra.py": "X = 1\n"}, "r1")
    git_run(repo, "push", "origin", "pr-branch")
    git_run(repo, "checkout", "main")

    def pull_obj(base, head, ref="main"):
        return {"number": 42, "title": "PR", "body": "", "base": {"sha": base, "ref": ref}, "head": {"sha": head}}

    def run_collect(name, base, head, state, ref="main"):
        out = tmp_path / f"out-{name}"
        src = tmp_path / f"src-{name}"
        src.mkdir()
        try:
            return ai.collect_context(
                repo, out, src, pull_obj(base, head, ref), state, {"findings": [], "required_finding_ids": []}
            )
        finally:
            if (src / "head/.git").is_file():
                orig_git(repo, "worktree", "remove", "--force", str(src / "head"))

    # 1. Initial round
    m1 = run_collect("initial", base_sha, head1, ai.empty_state())
    assert m1["comparison"]["strategy"] == "initial"
    assert m1["snapshots"]["current"]["upstream"] == upstream_sha
    assert m1["required_paths"] == ["src/app.py", "src/extra.py"]
    assert any("L2-core#check" in r["rules"] for r in m1["knowledge_base"]["rule_index"])
    assert any("L2-core#lesson" in r["rules"] for r in m1["knowledge_base"]["rule_index"])

    # 2. Unchanged round (same head_tree)
    state_r1 = ai.empty_state() | {"round_total": 1, "last_review": {"snapshot": m1["snapshots"]["current"]}}
    m2 = run_collect("unchanged", base_sha, head1, state_r1)
    assert m2["comparison"]["strategy"] == "unchanged"
    assert m2["comparison"]["exact_round_delta_available"] is True
    assert m2["required_paths"] == []

    # 3. Direct round (new commit on same pr_base) + KB rule change
    git_run(repo, "checkout", "pr-branch")
    head2 = write_and_commit(repo, {"src/app.py": "def calc(x):\n    return x + 3\n"}, "r2")
    git_run(repo, "push", "origin", "pr-branch")
    git_run(repo, "checkout", "main")
    write_and_commit(repo, {".github/agent-review/L2/core/checklist.md": "- `L2-core#check`: Updated.\n"}, "kb update")
    m3 = run_collect("direct", base_sha, head2, state_r1)
    assert m3["comparison"]["strategy"] == "direct"
    assert m3["comparison"]["changed_rule_files"] == [".github/agent-review/L2/core/checklist.md"]
    assert m3["required_paths"] == ["src/app.py", "src/extra.py"]

    # 4. Baseline changed (rebased onto newer main, dropping src/extra.py)
    new_base = write_and_commit(repo, {"README.md": "main moved\n"}, "main advance")
    git_run(repo, "push", "origin", "main")
    git_run(repo, "checkout", "-b", "rebased", new_base)
    head3 = write_and_commit(repo, {"src/app.py": "def calc(x):\n    return x + 4\n"}, "rebased")
    git_run(repo, "push", "origin", "rebased")
    git_run(repo, "checkout", "main")
    m4 = run_collect("rebased", new_base, head3, state_r1)
    assert m4["comparison"]["strategy"] == "baseline_changed"
    assert m4["code"]["baseline"]["dropped_paths"] == ["src/extra.py"]
    assert (tmp_path / "out-rebased/context/baseline/base.diff").exists()

    # 5. Unavailable previous commit (force-pushed away)
    missing_state = ai.empty_state() | {
        "round_total": 1,
        "last_review": {"snapshot": {**m1["snapshots"]["current"], "pr_head": "f" * 40}},
    }
    m5 = run_collect("unavailable", new_base, head3, missing_state)
    assert m5["comparison"]["strategy"] == "unavailable"
    assert m5["context_gaps"]

    # 6. Releases branch resolves non-SHA tag via GitHub API
    git_run(upstream, "tag", "v0.9.0")
    monkeypatch.setattr(ai, "gh", lambda ep, *a, **kw: {"sha": upstream_sha})
    m6 = run_collect("release", new_base, head3, ai.empty_state(), ref="releases/v0.9")
    assert m6["snapshots"]["current"]["upstream"] == upstream_sha


def test_diff_artifacts_structural_and_symbols(tmp_path):
    """Integration test for real difft structural diff and tree-sitter Python symbol extraction."""
    if not shutil.which("difft"):
        pytest.skip("difft not installed")
    try:
        import tree_sitter_python  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"tree_sitter_python unavailable: {exc}")

    repo, _, _, base_sha, _ = init_git_repos(tmp_path)
    head = write_and_commit(
        repo,
        {
            "src/app.py": "class Box:\n    def calc(self, x):\n        return x * 2\n",
            "src/broken.py": "def bad(:\n    pass\n",
        },
        "modify and break",
    )
    out = tmp_path / "ctx"
    out.mkdir()
    gaps = []
    registry = [{"name": "core", "paths": ["src/*.py"]}]
    info = ai.diff_artifacts(repo, out, "pr", base_sha, head, registry, gaps)
    assert (out / info["structural_diff"]).read_text().strip()
    symbols = json.loads((out / info["symbols"]).read_text())
    app_entry = next(entry for entry in symbols if entry["path"] == "src/app.py")
    assert any(s["name"] == "calc" for s in app_entry["old_symbols"])
    assert any(s["name"] == "Box.calc" for s in app_entry["new_symbols"])
    assert any("Incomplete Python syntax tree" in gap for gap in gaps)


# --- 4. Agent execution, progress streaming & validators ---


def test_run_agent_archives_and_streams_progress(tmp_path, monkeypatch, capsys, env_gh):
    tool = tmp_path / "dsh"
    stage = tmp_path / "run" / "lead"
    tool.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys, time\n"
        "assert sys.stdin.read() == 'review prompt'\n"
        "stage = pathlib.Path.cwd()\n"
        "sessions = stage / 'sessions' / 'bucket'\n"
        "lead_s = sessions / 'session-main' / 'session.v4.jsonl'\n"
        "child_s = sessions / 'child-1' / 'session.v4.jsonl'\n"
        "lead_s.parent.mkdir(parents=True)\n"
        "child_s.parent.mkdir(parents=True)\n"
        "def emit(obj): print(json.dumps(obj), flush=True)\n"
        "emit({'type': 'status', 'phase': 'step_start', 'step': 1})\n"
        "emit({'type': 'tool_call', 'tool': 'read', 'input': {'file_path': str(stage.parent / 'lead.json')}})\n"
        "emit({'type': 'status', 'phase': 'step_start', 'step': 2})\n"
        "emit({'type': 'tool_call', 'tool': 'subagent', 'input': {'name': 'reviewer-1', 'description': 'Review A'}})\n"
        "emit({'type': 'tool_call', 'tool': 'wait_agent', 'input': {'timeout_ms': 60000}})\n"
        "lead_s.write_text(json.dumps({'type': 'session', 'id': 'session-main'}) + '\\n')\n"
        "with child_s.open('w') as fh:\n"
        "    for rec in [\n"
        "        {'type': 'session', 'origin': 'subagent'},\n"
        "        {'type': 'subagent/descriptor', 'data': {'label': 'Review A'}},\n"
        "        {'type': 'step/start', 'data': {'step': 5}},\n"
        "        {'type': 'tool/call', 'data': {'name': 'bash'}},\n"
        "    ]:\n"
        "        fh.write(json.dumps(rec) + '\\n')\n"
        "time.sleep(0.12)\n"
        "with child_s.open('a') as fh:\n"
        "    fh.write(json.dumps({'type': 'step/start', 'data': {'step': 8}}) + '\\n')\n"
        "    fh.write(json.dumps({'type': 'turn/end', 'data': {'turn': 1}}) + '\\n')\n"
        "time.sleep(0.08)\n"
        "emit({'type': 'final', 'reason': {'kind': 'completed'}, 'text': 'All done.'})\n"
        "print('diag info', file=sys.stderr)\n"
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(ai, "SUBAGENT_POLL_INTERVAL", 0.03)
    monkeypatch.setattr(ai, "SUBAGENT_REPORT_INTERVAL", 0.05)

    ai.run_agent(stage, "review prompt", "high", max_reviewers=3)

    assert (stage / "prompt.md").read_text() == "review prompt"
    assert (stage / "answer.txt").read_text() == "All done."
    assert (stage / "stderr.log").read_text() == "diag info\n"
    plugins = {p["id"]: p for p in json.loads((stage / "patch.yml").read_text())}
    assert plugins["subagent"]["config"]["maxActiveSubagents"] == 3
    out = capsys.readouterr().out
    assert "::group::Running lead (test-model, high)" in out
    assert "step 1 · read lead.json" in out
    assert "step 2 · subagent reviewer-1: Review A" in out
    assert "(0/1 done) reviewer-1: step 5 (bash)" in out
    assert "✓ reviewer-1 done (8 steps)" in out
    assert "completed (2 steps)" in out
    assert "::endgroup::" in out


@pytest.mark.parametrize(
    ("script", "exc_type", "pattern"),
    [
        ("import sys; print('gateway 502', file=sys.stderr); sys.exit(2)", subprocess.CalledProcessError, ""),
        ("pass", RuntimeError, "emitted no DSH events"),
        ("print('{\"type\":\"status\"}')", RuntimeError, "without a final DSH event"),
        ("print('{\"type\":\"final\",\"reason\":{\"kind\":\"max_steps\"},\"text\":\"\"}')", RuntimeError, "max_steps"),
    ],
)
def test_run_agent_failure_modes(tmp_path, monkeypatch, capsys, env_gh, script, exc_type, pattern):
    tool = tmp_path / "dsh"
    tool.write_text(f"#!{sys.executable}\n{script}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(exc_type, match=pattern or None):
        ai.run_agent(tmp_path / "stage", "prompt", "low")
    captured = capsys.readouterr()
    assert "::endgroup::" in captured.out
    if exc_type is subprocess.CalledProcessError:
        assert "gateway 502" in captured.err


def test_check_plan_rules():
    manifest = {
        "comparison": {"strategy": "direct"},
        "code": {
            "pr": {
                "changed_files": [
                    {"path": "a.py", "status": "M"},
                    {"path": "b.py", "status": "R100", "old_path": "old.py"},
                ]
            },
            "round": {"changed_files": [{"path": "a.py", "status": "M"}]},
        },
        "required_paths": ["a.py"],
        "interaction": {"pending_comment_keys": ["review:10"]},
    }
    interactions = {
        "operator_note": {"body": "focus"},
        "required_finding_ids": ["F001"],
        "findings": [
            {"id": "F001", "status": "open", "path": "a.py"},
            {"id": "F002", "status": "open", "path": "old.py"},
        ],
    }
    valid_plan = {
        "pr_intent": "Fix bug",
        "round_context": "Recheck a.py",
        "focus_reply": "Rechecking a.py.",
        "inherited_scope": "",
        "groups": [{"scope": "Core", "paths": ["a.py"], "finding_ids": ["F001"], "comment_keys": ["review:10"]}],
    }
    ai.check_plan(valid_plan, manifest, interactions)

    # Missing focus_reply when operator_note present
    bad = deepcopy(valid_plan)
    bad["focus_reply"] = " "
    with pytest.raises(ValueError, match="focus_reply"):
        ai.check_plan(bad, manifest, interactions)

    # Path outside PR diff
    bad = deepcopy(valid_plan)
    bad["groups"][0]["paths"] = ["a.py", "outside.py"]
    with pytest.raises(ValueError, match="outside the current PR diff"):
        ai.check_plan(bad, manifest, interactions)

    # Assigning renamed file b.py requires open finding on old.py (F002)
    bad = deepcopy(valid_plan)
    bad["groups"][0]["paths"] = ["a.py", "b.py"]
    with pytest.raises(ValueError, match="F002"):
        ai.check_plan(bad, manifest, interactions)

    # Empty groups without inherited_scope on incremental round
    empty_manifest = deepcopy(manifest)
    empty_manifest["required_paths"] = []
    empty_manifest["interaction"]["pending_comment_keys"] = []
    empty_manifest["code"]["round"]["changed_files"] = []
    empty_plan = {**valid_plan, "groups": [], "inherited_scope": ""}
    with pytest.raises(ValueError, match="inherits"):
        empty_inter = {"operator_note": {"body": "x"}, "required_finding_ids": [], "findings": []}
        ai.check_plan(empty_plan, empty_manifest, empty_inter)


def test_diff_anchors_check_note_and_validate_cli(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    ctx = out / "context"
    (ctx / "pr").mkdir(parents=True)
    (out / "lead").mkdir()
    (out / "reporter").mkdir()
    (ctx / "pr/raw.diff").write_text(
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,2 +1,3 @@\n"
        " x = 1\n"
        "+y = 2\n"
        " z = 3\n"
    )
    pr_meta = {"raw_diff": "pr/raw.diff", "changed_files": [{"path": "a.py", "status": "M"}]}
    anchors = ai.diff_anchors(pr_meta, ctx)
    assert anchors == {"a.py": {2: 1}}

    group = {"id": "G1", "paths": ["a.py"], "finding_ids": ["F001"], "comment_keys": ["review:1"]}
    note = {
        "group_id": "G1",
        "candidates": [
            {
                "id": "C1",
                "path": "a.py",
                "line": 2,
                "evidence": "Bad value.",
                "replacement": {"start_line": 2, "code": "y = 3"},
            }
        ],
        "handoffs": [],
        "rechecks": [{"id": "F001", "status": "resolved", "evidence": "Fixed."}],
        "feedback": [{"id": "review:1", "evidence": "Confirmed."}],
    }
    ai.check_note(note, group, anchors)

    bad_note = deepcopy(note)
    bad_note["candidates"][0]["line"] = 3  # context line, not added
    with pytest.raises(ValueError, match="not a changed RIGHT line"):
        ai.check_note(bad_note, group, anchors)

    # Full validate_output + CLI validate on result.json
    manifest = {
        "comparison": {"strategy": "direct"},
        "code": {"pr": pr_meta, "round": None},
        "required_paths": ["a.py"],
        "interaction": {"pending_comment_keys": ["review:1"]},
    }
    interactions = {
        "findings": [
            {"id": "F001", "status": "open", "pending_comments": [{"key": "review:1"}]},
            {"id": "F002", "status": "waived", "pending_comments": []},
        ],
        "required_finding_ids": ["F001"],
    }
    ai.dump_json(ctx / "manifest.json", manifest)
    ai.dump_json(ctx / "interactions.json", interactions)
    ai.dump_json(out / "lead.json", {"mode": "direct", "reviewers": {"reviewer-1": group}})
    ai.dump_json(out / "lead/reviewer-1.json", note)
    result = {
        "summary": "- Fixed F001, opened one issue.",
        "findings": [
            {
                "source": "G1/C1",
                "path": "a.py",
                "line": 2,
                "severity": "SHOULD-FIX",
                "rule": "general#bug",
                "title": "Wrong value",
                "body": "- `y` should be 3.",
                "suggestion": "Set `y = 3`.",
                "replacement": {"start_line": 2, "code": "y = 3"},
            }
        ],
        "updates": [{"id": "F001", "status": "resolved", "evidence": "Fixed in patch."}],
        "responses": [{"finding_id": "F001", "comment_key": "review:1", "body": "Confirmed fixed."}],
    }
    res_path = out / "reporter/result.json"
    ai.dump_json(res_path, result)
    monkeypatch.setattr(sys, "argv", ["ai_review.py", "validate", str(res_path)])
    ai.main()
    assert capsys.readouterr().out.strip() == "OK"

    # Malformed JSON exits cleanly with Validation failed
    res_path.write_text("{")
    with pytest.raises(SystemExit, match="Validation failed: JSONDecodeError"):
        ai.main()


def test_stage_dispatch_empty_direct_and_coordinated(tmp_path, monkeypatch, env_gh):
    _, ws = env_gh
    out = tmp_path / "out"
    (out / "context/pr").mkdir(parents=True)
    (out / "context/pr/raw.diff").write_text("")
    manifest = {
        "knowledge_base": {"path": str(ws / ".github/agent-review")},
        "code": {"pr": {"raw_diff": "pr/raw.diff", "changed_files": []}},
        "interaction": {"pending_comment_keys": []},
    }
    interactions = {"findings": [], "required_finding_ids": [], "last_published_review": {"summary": "Prior summary"}}
    ai.dump_json(out / "context/manifest.json", manifest)
    ai.dump_json(out / "context/interactions.json", interactions)

    calls = []

    def fake_run_agent(stage, prompt, effort, max_reviewers=0):
        calls.append((stage.name, effort, max_reviewers))
        stage.mkdir(parents=True, exist_ok=True)
        if stage.name == "lead":
            dispatch = json.loads((out / "lead.json").read_text())["reviewers"]
            for name, grp in dispatch.items():
                ai.dump_json(
                    stage / f"{name}.json",
                    {"group_id": grp["id"], "candidates": [], "handoffs": [], "rechecks": [], "feedback": []},
                )

    monkeypatch.setattr(ai, "run_agent", fake_run_agent)

    # Empty plan skips reviewers & reporter, reusing previous summary
    mode, notes = ai.run_reviewers(manifest, {"groups": []}, out)
    assert mode == "empty" and notes == [] and calls == []
    res = ai.run_reporter(manifest, {"round_context": "ctx"}, notes, interactions, out)
    assert res["summary"] == "Prior summary"

    # Direct mode (1 group) runs without subagents
    group = {"scope": "One", "paths": [], "finding_ids": [], "comment_keys": []}
    mode, notes = ai.run_reviewers(manifest, {"groups": [group]}, out)
    assert mode == "direct" and len(notes) == 1 and calls[-1] == ("lead", "high", 0)

    # Coordinated mode (2 groups) enables subagents up to AI_REVIEW_MAX_REVIEWERS
    monkeypatch.setenv("AI_REVIEW_MAX_REVIEWERS", "4")
    mode, notes = ai.run_reviewers(manifest, {"groups": [group, group]}, out)
    assert mode == "coordinated" and len(notes) == 2 and calls[-1] == ("lead", "high", 4)

    monkeypatch.setenv("AI_REVIEW_MAX_REVIEWERS", "9")
    with pytest.raises(ValueError, match="between 1 and 5"):
        ai.run_reviewers(manifest, {"groups": [group, group]}, out)


# --- 5. Publishing & top-level review lifecycle ---


def test_finding_body_and_replacement_view(tmp_path, env_gh):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "a.py").write_text("line1\nold_code\nline3\n")
    anchors = {"a.py": {2: 2, 3: 2}}

    # In-hunk replacement renders suggestion block with badge before ID.
    preview, suggest = ai.replacement_view("a.py", 2, {"start_line": 2, "code": "new_code"}, wt, anchors)
    assert suggest is True
    f = {
        "id": "F001",
        "path": "a.py",
        "line": 2,
        "severity": "MUST-FIX",
        "rule": "general#bug",
        "title": "Fix it",
        "body": "- Broken.",
        "suggestion": "Use `new_code`.",
        "head": HEAD_SHA,
    }
    body = ai.finding_body(
        f,
        "https://rule",
        True,
        replacement={"start_line": 2, "code": "new_code"},
        preview=preview,
        suggestion_mode=True,
    )
    assert body.splitlines()[1].startswith("![MUST-FIX](")
    assert "**F001 · Fix it**" in body.splitlines()[1]
    assert "```suggestion\nnew_code\n```" in body

    # Cross-hunk start_line falls back to diff fence and adapts backtick length.
    preview2, suggest2 = ai.replacement_view("a.py", 2, {"start_line": 1, "code": "```\ncode\n```"}, wt, anchors)
    assert suggest2 is False
    body2 = ai.finding_body(
        f, None, True, replacement={"start_line": 1, "code": "```\ncode\n```"}, preview=preview2, suggestion_mode=False
    )
    assert "````diff\n" in body2


def test_post_batch_review_fallback_and_rollback(tmp_path, env_gh):
    fake, _ = env_gh
    out = tmp_path / "pub"
    out.mkdir()
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "a.py").write_text("x = 1\ny = 2\n")
    anchors = {"a.py": {2: 1}}

    # Inline failure falls back to FILE anchor and submits without review body.
    fake.fail_inline_paths.add("a.py")
    f = {
        "id": "F001",
        "path": "a.py",
        "line": 2,
        "severity": "SHOULD-FIX",
        "rule": "general#bug",
        "title": "Issue",
        "body": "- Detail.",
        "suggestion": "Fix.",
        "head": HEAD_SHA,
    }
    ai.post_batch_review("PR_42", HEAD_SHA, [(f, {"start_line": 2, "code": "y = 3"})], {}, wt, anchors, out)
    assert f["anchor_kind"] == "file"
    assert len(fake.submitted_reviews) == 1
    assert "```diff\n" in fake.pull_comments[f["comment_id"]]["body"]

    # Unrecoverable FILE failure deletes pending draft review.
    fake.fail_file_paths.add("a.py")
    with pytest.raises(subprocess.CalledProcessError):
        ai.post_batch_review("PR_42", HEAD_SHA, [(dict(f), None)], {}, wt, anchors, out)
    assert len(fake.deleted_reviews) == 1


def test_publish_round_updates_replies_and_resolution(tmp_path, env_gh):
    fake, _ = env_gh
    out = tmp_path / "out"
    (out / "context").mkdir(parents=True)
    root1 = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF001", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    root2 = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF002", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    findings = [
        {
            "id": "F001",
            "path": "a.py",
            "line": 1,
            "severity": "MUST-FIX",
            "rule": "general#bug",
            "title": "Bug",
            "status": "open",
            "comment_id": root1["id"],
            "thread_id": "T1",
            "url": root1["html_url"],
        },
        {
            "id": "F002",
            "path": "b.py",
            "line": 2,
            "severity": "SHOULD-FIX",
            "rule": "general#bug",
            "title": "Warn",
            "status": "open",
            "comment_id": root2["id"],
            "thread_id": "T2",
            "url": root2["html_url"],
        },
    ]
    sid, state = seed_summary(fake, findings, round_total=1, budget_used=1)
    manifest = {
        "snapshots": {"current": {"knowledge_base_revision": KB_SHA}},
        "knowledge_base": {"rule_index": []},
        "code": {"pr": {"raw_diff": "pr/raw.diff", "changed_files": []}},
        "repository": {"head_worktree": ""},
    }
    interactions = {
        "findings": [
            {
                "id": "F001",
                "pending_comments": [{"key": "review:9", "author": "author", "url": "https://reply9"}],
            },
            {"id": "F002", "pending_comments": []},
        ]
    }
    long_evidence = "Downgraded after checking callers. " + ("Detail sentence. " * 20)
    result = {
        "summary": "- Resolved F001, downgraded F002.",
        "elapsed": 25,
        "findings": [],
        "updates": [
            {"id": "F001", "status": "resolved", "evidence": "Redundant update text"},
            {"id": "F002", "status": "open", "severity": "NIT", "evidence": long_evidence},
        ],
        "responses": [{"finding_id": "F001", "comment_key": "review:9", "body": "Confirmed fixed!"}],
    }
    ai.publish_round("repos/org/repo", fake.pull, state, sid, "https://cmd", result, manifest, interactions, out)

    # Short reply stays unfolded; update.evidence is omitted when responses answer the thread.
    f1_reply = next(c["body"] for c in fake.pull_comments.values() if c["in_reply_to_id"] == root1["id"])
    assert f1_reply.startswith(f"**R2** · `{HEAD_SHA[:12]}` · Resolved\n\n> Re: [`@author`](https://reply9)")
    assert "<details>" not in f1_reply
    assert "Redundant update text" not in f1_reply
    assert fake.resolved_threads == ["T1"]

    # Long reply dynamically folds into <details> with plain-text severity in header.
    f2_reply = next(c["body"] for c in fake.pull_comments.values() if c["in_reply_to_id"] == root2["id"])
    assert f2_reply.startswith(f"**R2** · `{HEAD_SHA[:12]}` · Severity updated · SHOULD-FIX → NIT\n\n<details>\n")
    assert "<summary>Details</summary>" in f2_reply
    assert "Downgraded after checking callers." in f2_reply


def test_review_end_to_end_restart_and_quota_limit(tmp_path, monkeypatch, env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    cmd_comment = fake.add_issue_comment("/ai-review check a.py")

    def fake_collect(workspace, output, sources, pull, state, interactions):
        ctx = output / "context"
        (ctx / "pr").mkdir(parents=True, exist_ok=True)
        (ctx / "pr/raw.diff").write_text("diff --git a/a.py b/a.py\n+++ b/a.py\n@@ -1 +1 @@\n+x = 1\n")
        return {
            "snapshots": {"current": {"knowledge_base_revision": KB_SHA, "pr_head": pull["head"]["sha"]}},
            "knowledge_base": {"path": str(ws / ".github/agent-review"), "rule_index": []},
            "code": {"pr": {"raw_diff": "pr/raw.diff", "changed_files": [{"path": "a.py", "status": "M"}]}},
            "repository": {"head_worktree": str(sources / "head")},
        }

    monkeypatch.setattr(ai, "collect_context", fake_collect)
    monkeypatch.setattr(
        ai, "run_preprocessor", lambda m, o: {"focus_reply": "Checking a.py.", "groups": [{"scope": "A"}]}
    )
    monkeypatch.setattr(ai, "run_reviewers", lambda m, p, o: ("direct", [{"group_id": "G1"}]))
    monkeypatch.setattr(
        ai,
        "run_reporter",
        lambda m, p, n, i, o: {
            "summary": "- Checked `a.py`, no blocking issues.",
            "findings": [],
            "updates": [],
            "responses": [],
        },
    )

    request = {
        "pr": 42,
        "command": "/ai-review",
        "argument": "check a.py",
        "actor": "author",
        "comment_id": cmd_comment["id"],
        "comment_url": cmd_comment["html_url"],
    }
    for name in ("run1", "run-limit", "run-restart"):
        (tmp_path / name).mkdir()
    ai.review("repos/org/repo", request, {}, ws, tmp_path / "run1")
    assert ai.AI_REVIEW_PASSED_LABEL in fake.label_names
    assert fake.statuses == [(HEAD_SHA, "pending"), (HEAD_SHA, "success")]
    cmd_body = fake.issue_comments[cmd_comment["id"]]["body"]
    assert "**AI Review · Round 1 completed" in cmd_body
    assert "<summary>Review focus</summary>\n\nChecking a.py." in cmd_body
    assert "<summary>Round 1 summary</summary>" in cmd_body

    # Budget limit rejects /ai-review
    sid, state = ai.load_state("repos/org/repo", 42, BOT_ID)
    state["budget_used"] = ai.MAX_ROUNDS
    ai.save_summary("repos/org/repo", 42, state, sid)
    limit_cmd = fake.add_issue_comment("/ai-review")
    ai.review(
        "repos/org/repo",
        {**request, "argument": "", "comment_id": limit_cmd["id"], "comment_url": limit_cmd["html_url"]},
        {},
        ws,
        tmp_path / "run-limit",
    )
    assert "Round limit reached" in fake.issue_comments[limit_cmd["id"]]["body"]

    # /ai-review-restart ignores prior state and starts fresh at Round 1
    restart_cmd = fake.add_issue_comment("/ai-review-restart")
    ai.review(
        "repos/org/repo",
        {**request, "command": "/ai-review-restart", "argument": "", "comment_id": restart_cmd["id"]},
        {},
        ws,
        tmp_path / "run-restart",
    )
    _, restarted = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert restarted["round_total"] == 1 and restarted["budget_used"] == 1


@pytest.mark.parametrize("drift", ["head", "base", "unlabeled", "closed"])
def test_review_discards_when_pr_changed_before_publish(tmp_path, monkeypatch, env_gh, drift):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    sid, _ = seed_summary(fake)
    cmd = fake.add_issue_comment("/ai-review")

    def mutate_during_review(m, p, n, i, o):
        if drift == "head":
            fake.pull["head"]["sha"] = HEAD_SHA_2
        elif drift == "base":
            fake.pull["base"]["ref"] = "releases/v0.9"
        elif drift == "unlabeled":
            fake.set_labels()
        elif drift == "closed":
            fake.pull["state"] = "closed"
        return {"summary": "- Done.", "findings": [], "updates": [], "responses": []}

    monkeypatch.setattr(
        ai, "collect_context", lambda *a: {"snapshots": {"current": {}}, "code": {"pr": {}}, "repository": {}}
    )
    monkeypatch.setattr(ai, "run_preprocessor", lambda m, o: {"groups": []})
    monkeypatch.setattr(ai, "run_reviewers", lambda m, p, o: ("empty", []))
    monkeypatch.setattr(ai, "run_reporter", mutate_during_review)

    out = tmp_path / f"run-{drift}"
    out.mkdir()
    request = {"pr": 42, "command": "/ai-review", "argument": "", "actor": "author", "comment_id": cmd["id"]}
    ai.review("repos/org/repo", request, {}, ws, out)

    assert fake.statuses == [(HEAD_SHA, "pending"), (HEAD_SHA, "error")]
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    assert "Round discarded" in fake.issue_comments[cmd["id"]]["body"]
    assert "discarded" in fake.issue_comments[sid]["body"]


def test_review_failure_sets_error_status_and_banner(tmp_path, monkeypatch, env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    sid, _ = seed_summary(fake)
    cmd = fake.add_issue_comment("/ai-review")
    monkeypatch.setattr(ai, "collect_context", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))

    out = tmp_path / "run-fail"
    out.mkdir()
    request = {"pr": 42, "command": "/ai-review", "argument": "", "actor": "author", "comment_id": cmd["id"]}
    with pytest.raises(RuntimeError, match="boom"):
        ai.review("repos/org/repo", request, {}, ws, out)
    assert fake.statuses == [(HEAD_SHA, "pending"), (HEAD_SHA, "error")]
    assert "Review failed" in fake.issue_comments[sid]["body"]
    assert "Run failed" in fake.issue_comments[cmd["id"]]["body"]


def test_main_authorize_writes_github_output(tmp_path, monkeypatch, env_gh):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    event_path = tmp_path / "event.json"
    gh_out = tmp_path / "github_output"
    ai.dump_json(event_path, fake.command_event("/ai-review", actor="author"))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setattr(sys, "argv", ["ai_review.py", "authorize"])
    ai.main()
    line = gh_out.read_text().strip()
    assert line.startswith("request=")
    assert json.loads(line.removeprefix("request="))["command"] == "/ai-review"


def test_redact_artifact_and_cli(tmp_path, monkeypatch):
    artifact = tmp_path / "run"
    nested = artifact / "lead/sessions/child"
    nested.mkdir(parents=True)
    key = b"super-secret-token"
    (nested / "session.v4.jsonl").write_bytes(b'{"k":"' + key + b'"}\n')
    log = artifact / "review.log"
    log.write_bytes(b"header " + key + b"\n")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(key)
    (artifact / "escape.link").symlink_to(outside)
    (artifact / "inside.link").symlink_to(log)

    ai.redact_artifact(artifact, key)
    assert (nested / "session.v4.jsonl").read_bytes() == b'{"k":"' + b"*" * len(key) + b'"}\n'
    assert log.read_bytes() == b"header " + b"*" * len(key) + b"\n"
    assert not (artifact / "escape.link").is_symlink()
    assert (artifact / "inside.link").is_symlink()
    assert outside.read_bytes() == key

    # Empty AI_REVIEW_KEY preserves files via CLI
    log.write_text("Model error\n")
    monkeypatch.delenv("AI_REVIEW_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["ai_review.py", "redact-artifact", str(artifact)])
    ai.main()
    assert log.read_text() == "Model error\n"
