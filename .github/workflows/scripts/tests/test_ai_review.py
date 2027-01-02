"""Unit tests for the three-stage AI PR review runner."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import ai_review as ai  # noqa: E402  (path set in conftest.py)
import command_router
import pytest
import yaml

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
        self.triagers = {"triager", "maintainer"}
        self.issue_comments = {}
        self.pull_comments = {}
        self.statuses = []
        self.status_payloads = []
        self.deleted_reviews = []
        self.submitted_reviews = []
        self.fail_inline_paths = {}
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

    def command_event(self, body, *, actor="author"):
        comment = self.add_issue_comment(body, login=actor, user_id=200)
        event = {"issue": {"number": self.pull["number"]}, "comment": comment}
        match = command_router.parse_command(body)
        return {"client_payload": command_router.build_client_payload(event, match, self.pull)}

    def command_comment(self, event):
        return self.issue_comments[event["client_payload"]["github"]["payload"]["comment"]["id"]]

    def gh(self, endpoint, *args, payload=None, recover=None, missing_ok=False):
        """Emulate ai_review.gh() for REST and GraphQL endpoints."""
        method = args[args.index("--method") + 1] if "--method" in args else ("POST" if payload is not None else "GET")
        pr = self.pull["number"]
        repo = "repos/org/repo"

        if endpoint == "users/github-actions[bot]":
            return {"id": BOT_ID, "login": "github-actions[bot]", "type": "Bot"}
        if endpoint.startswith(f"{repo}/collaborators/") and endpoint.endswith("/permission"):
            actor = endpoint.split("/")[-2]
            return {"permission": "read", "user": {"permissions": {"triage": actor in self.triagers}}}
        if endpoint == f"{repo}/pulls/{pr}":
            return deepcopy(self.pull)
        if endpoint == f"{repo}/commits/{self.pull['head']['sha']}/status?per_page=100":
            states = dict(self.statuses)
            statuses = [{"context": "ci", "state": "success"}]
            if self.pull["head"]["sha"] in states:
                statuses.append({"context": "ai-review", "state": states[self.pull["head"]["sha"]]})
            return [{"statuses": statuses}]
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
            self.status_payloads.append(payload)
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
                raise subprocess.CalledProcessError(1, "gh", stderr=self.fail_inline_paths[values["path"]])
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
        raise AssertionError(f"Unhandled graphql query: {query}")


@pytest.fixture
def github_output(monkeypatch, tmp_path):
    output = tmp_path / "github_output"
    output.touch()
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    return output


@pytest.fixture
def env_gh(monkeypatch, tmp_path):
    """Set standard GitHub env vars, create the review workspace, and patch ai.gh."""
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
            "src/AGENTS.md": "# Src Guidelines\n",
            ".github/vllm-main-verified.commit": upstream_sha + "\n",
            ".github/vllm-release-tag.commit": "v0.9.0\n",
            ".github/agent-review/domains.yaml": (
                "domains:\n  - name: core\n    paths: ['src/*.py']\n  - name: doc-quality\n    paths: ['docs/*.md']\n"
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


def seed_summary(fake: FakeGitHub, findings=None, *, head=HEAD_SHA, round_total=1, budget_used=1):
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
    for f in state["findings"]:
        root = fake.pull_comments[f["comment_id"]]
        root["body"] = ai.FINDING_MARKER + ai.state_block(f)
    return ai.save_summary("repos/org/repo", fake.pull["number"], state, None), state


# --- 1. Helpers, state & board rendering ---


@pytest.mark.parametrize(
    "method, error, attempts",
    [
        ("GET", "HTTP 503", 3),
        ("PATCH", "connection reset by peer", 3),
        ("POST", "dial tcp: no such host", 3),
        ("POST", "HTTP 502", 1),
        ("GET", "HTTP 403", 1),
    ],
)
def test_gh_retries_only_safe_requests(monkeypatch, method, error, attempts):
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", error)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(ai.time, "sleep", lambda _: None)
    with pytest.raises(subprocess.CalledProcessError):
        ai.gh("endpoint", "--method", method, payload=None if method == "GET" else {"body": "test"})
    assert len(calls) == attempts


def test_remove_labels_tolerates_only_missing_labels(monkeypatch):
    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", f"gh: {error} (HTTP {error})")

    monkeypatch.setattr(subprocess, "run", fail)
    label = ai.AI_REVIEW_PASSED_LABEL
    error = 404
    ai.remove_labels("repos/org/repo", 42, {label}, label)
    with pytest.raises(subprocess.CalledProcessError):
        ai.gh("repos/org/repo/pulls/42")
    error = 403
    with pytest.raises(subprocess.CalledProcessError):
        ai.remove_labels("repos/org/repo", 42, {label}, label)


def test_bot_user_id_looks_up_the_actions_bot(monkeypatch):
    """The workflow token is an installation token with no user of its own; resolve the Actions bot user."""
    endpoints = []
    monkeypatch.setattr(ai, "gh", lambda endpoint, *a, **kw: endpoints.append(endpoint) or {"id": BOT_ID})

    assert ai.bot_user_id() == BOT_ID
    assert endpoints == ["users/github-actions[bot]"]


@pytest.mark.parametrize("reply_to", [None, 31])
def test_post_comment_recovers_only_new_matching_bot_comment(monkeypatch, reply_to):
    comment = {"user": {"id": BOT_ID}, "body": "same", "in_reply_to_id": reply_to, "created_at": "2031-01-01T00:00:00Z"}
    history = [
        {**comment, "user": {"id": 100}},
        {**comment, "created_at": "2026-01-01T00:00:00Z"},
        {**comment, "in_reply_to_id": 32},
        {**comment, "body": "other"},
    ]
    posted = []

    def lost_response(cmd, **kwargs):
        if kwargs.get("input"):
            posted.append(cmd[2])
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 504")
        result = {"id": BOT_ID} if cmd[2] == "users/github-actions[bot]" else [history]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result), "")

    monkeypatch.setattr(subprocess, "run", lost_response)
    monkeypatch.setattr(ai.time, "sleep", lambda _: None)
    monkeypatch.setattr(ai.time, "strftime", lambda *_: "2026-01-01T00:00:00Z")
    with pytest.raises(RuntimeError, match="Cannot identify"):
        ai.post_comment("repos/org/repo", 42, "same", reply_to=reply_to)

    history.pop(1)
    with pytest.raises(subprocess.CalledProcessError):
        ai.post_comment("repos/org/repo", 42, "same", reply_to=reply_to)
    assert len(posted) == 4

    history.append({**comment, "id": 101})
    assert ai.post_comment("repos/org/repo", 42, "same", reply_to=reply_to)["id"] == 101
    assert len(posted) == 5


def test_draft_thread_recovered_without_duplicate(monkeypatch):
    comment = {"id": "node", "body": "problem"}
    thread = {"id": "thread", "comments": {"nodes": [comment]}}
    draft = {"comments": {"nodes": [comment]}, "pullRequest": {"reviewThreads": {"nodes": [thread]}}}
    requests = []

    def respond(cmd, **kw):
        query = json.loads(kw["input"])["query"]
        requests.append(query.split("(", 1)[0])
        if query.startswith("mutation"):
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 502")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"data": {"node": draft}}), "")

    monkeypatch.setattr(subprocess, "run", respond)
    monkeypatch.setattr(ai.time, "sleep", lambda _: None)
    result = ai.review_mutation(
        "addPullRequestReviewThread", "thread { id }", pullRequestReviewId="draft", body="problem"
    )
    assert result["thread"]["id"] == "thread"
    assert requests == ["mutation", "query"]


@pytest.mark.parametrize(("error", "attempts"), [("early EOF", 3), ("authentication failed", 1)])
def test_git_fetch_retries_transient_failures(monkeypatch, error, attempts):
    waits = []

    def fail(cmd, **kw):
        assert "private-token" not in str(cmd)
        assert kw["env"]["GITCODE_AUTH"] == "private-token"
        return subprocess.CompletedProcess(cmd, 1, "", error)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(ai.time, "sleep", waits.append)
    with pytest.raises(subprocess.CalledProcessError):
        ai.git_fetch(".", "origin", "main", auth="private-token")
    assert waits == list(range(1, attempts))


def test_command_feedback(env_gh):
    fake, _ = env_gh

    comment = fake.add_issue_comment("/ai-review check memory")
    ai.command_feedback(
        "repos/org/repo", comment["id"], "NOTE", "In progress", "Head `222222222222` · [View run](https://r)"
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
    for finding in findings:
        finding.update(body="Original text -->", suggestion="Fix it", head=HEAD_SHA)
        root = fake.add_pull_comment(
            ai.finding_body(finding, None, finding["line"] is not None, summary_url="https://summary"),
            login="ai-bot",
            user_id=BOT_ID,
            user_type="Bot",
        )
        finding.update(comment_id=root["id"], thread_id=f"T{root['id']}", url=root["html_url"])

    state = ai.empty_state() | {
        "head": HEAD_SHA,
        "round_total": 2,
        "budget_used": 2,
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
    assert "<summary>Review History</summary>" in body
    assert "| Event | New | Resolved | Waived | Reopened | Open |" in body
    assert "[R1](https://c1)" in body
    assert "[AI Review guide](https://docs.vllm.ai/projects/ascend/en/latest/community/ai-review.html)" in body
    assert "Should not appear on board" not in body.partition(ai.STATE_DATA_MARKER)[0]
    assert "Original text" not in body
    hidden = fake.pull_comments[findings[0]["comment_id"]]["body"].rpartition(ai.STATE_DATA_MARKER)[2]
    assert "<tag>" not in hidden

    loaded_id, loaded, _ = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert loaded_id == sid
    assert loaded["findings"] == findings
    fake.pull_comments[findings[0]["comment_id"]]["user"]["id"] = 100
    with pytest.raises(ValueError, match="Missing bot review comment for F001"):
        ai.load_state("repos/org/repo", 42, BOT_ID)


def test_large_summary_retains_blockers_and_full_state(env_gh):
    fake, _ = env_gh
    findings = []
    for i in range(160):
        f = {
            "id": f"F{i + 1:03d}",
            "path": "vllm_ascend/worker/model_runner.py",
            "title": "Large finding with details about an issue",
            "body": "Long investigation. " * 100,
            "suggestion": "Fix it.",
            "severity": "MUST-FIX" if i == 159 else "SHOULD-FIX",
            "rule": "general#bug",
            "head": HEAD_SHA,
            "status": "open" if i == 159 else "resolved",
        }
        root = fake.add_pull_comment(
            ai.finding_body(f, None, False, summary_url="https://summary"), login="ai-bot", user_id=BOT_ID
        )
        f.update(comment_id=root["id"], thread_id=f"T{root['id']}", url=root["html_url"])
        findings.append(f)

    state = ai.empty_state() | {"head": HEAD_SHA, "findings": findings}
    sid = ai.save_summary("repos/org/repo", 42, state, None)
    ai.summary_banner("repos/org/repo", sid, "NOTE", "Reviewing current head")
    board = fake.issue_comments[sid]["body"]
    assert len(board) < 65536
    assert f"[F160]({findings[-1]['url']})" in board
    assert "Long investigation" not in board
    assert ai.load_state("repos/org/repo", 42, BOT_ID)[1] == state


def test_open_must_fix_count_and_disposition_label():
    state = ai.empty_state()
    state["findings"] = [{"severity": "SHOULD-FIX", "status": "open"}, {"severity": "MUST-FIX", "status": "waived"}]
    assert ai.open_must_fix_count(state) == 0
    state["findings"].append({"severity": "MUST-FIX", "status": "open"})
    assert ai.open_must_fix_count(state) == 1

    assert ai.disposition_label("open", "MUST-FIX", "resolved", "MUST-FIX") == "Resolved"
    assert ai.disposition_label("resolved", "NIT", "open", "SHOULD-FIX") == "Reopened · SHOULD-FIX"
    assert ai.disposition_label("open", "SHOULD-FIX", "open", "NIT") == "Severity updated · SHOULD-FIX → NIT"
    assert ai.disposition_label("open", "MUST-FIX", "open", "MUST-FIX") == "Kept open · MUST-FIX"


# --- 2. Authorize & lightweight actions ---


def test_authorize_ignores_pr_closed_after_dispatch(env_gh):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    event = fake.command_event("/review")
    fake.pull["state"] = "closed"
    assert ai.authorize("repos/org/repo", event) is None


@pytest.mark.parametrize(
    "event_head, current_status, keep_pass",
    [(HEAD_SHA_2, None, False), (HEAD_SHA_2, "success", True), (HEAD_SHA, None, True)],
)
def test_synchronize_only_clears_a_stale_pass(env_gh, github_output, event_head, current_status, keep_pass):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    fake.pull["head"]["sha"] = HEAD_SHA_2
    fake.statuses = [(HEAD_SHA, "success")]
    if current_status:
        fake.statuses.append((HEAD_SHA_2, current_status))
    before = fake.statuses.copy()
    event = {"action": "synchronize", "pull_request": {"number": 42, "head": {"sha": event_head}}}

    assert ai.authorize("repos/org/repo", event) is None
    assert (ai.AI_REVIEW_PASSED_LABEL in fake.label_names) == keep_pass
    assert ai.AI_REVIEW_LABEL in fake.label_names
    assert fake.statuses == before
    assert not github_output.read_text()


@pytest.mark.parametrize("actor", ["author", "triager"])
def test_authorize_review_requires_label_and_accepts_focus(env_gh, actor):
    fake, _ = env_gh
    ev = fake.command_event("/ai-review", actor=actor)
    assert ai.authorize("repos/org/repo", ev) is None
    assert "Not enabled" in fake.command_comment(ev)["body"]
    assert not fake.label_names

    fake.set_labels(ai.AI_REVIEW_LABEL)
    focused = fake.command_event("/review check edge case", actor=actor)
    req = ai.authorize("repos/org/repo", focused)
    assert req["command"] == "/review run" and req["argument"] == "check edge case"
    receipt = fake.command_comment(focused)["body"]
    assert "**AI Review · In progress (with focus note)**" in receipt
    assert f"[View run]({ai.actions_run_url()})\n\n> [!WARNING]\n" in receipt


@pytest.mark.parametrize("command", ["/ai-review", "/ai-review-waive F001 intentional"])
def test_authorize_rejects_other_readers(env_gh, command):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    denied = fake.command_event(command, actor="stranger")
    assert ai.authorize("repos/org/repo", denied) is None
    assert "Permission denied" in fake.command_comment(denied)["body"]


def test_restart_requires_label_permission_even_for_author(env_gh):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    denied = fake.command_event("/ai-review-restart")
    assert ai.authorize("repos/org/repo", denied) is None
    assert "Permission denied" in fake.command_comment(denied)["body"]

    fake.triagers.add("author")
    fake.set_labels()
    disabled = fake.command_event("/ai-review-restart")
    assert ai.authorize("repos/org/repo", disabled) is None
    assert "Not enabled" in fake.command_comment(disabled)["body"]

    fake.set_labels(ai.AI_REVIEW_LABEL)
    restart = fake.command_event("/ai-review-restart fresh look")
    req = ai.authorize("repos/org/repo", restart)
    assert req["command"] == "/review restart" and req["argument"] == "fresh look"
    receipt = fake.command_comment(restart)["body"]
    assert "**AI Review · In progress (restart)**" in receipt
    assert f"[View run]({ai.actions_run_url()})\n\n> [!WARNING]\n" in receipt


def seed_open_findings(fake):
    fake.set_labels(ai.AI_REVIEW_LABEL)
    findings = []
    for i in (1, 2):
        root = fake.add_pull_comment(ai.FINDING_MARKER, login="ai-bot", user_id=BOT_ID, user_type="Bot")
        findings.append(
            {
                "id": f"F{i:03d}",
                "path": f"file{i}.py",
                "line": i,
                "severity": "MUST-FIX",
                "rule": "general#bug",
                "title": f"Bug {i}",
                "status": "open",
                "comment_id": root["id"],
                "thread_id": f"T{i}",
                "url": root["html_url"],
            }
        )
    seed_summary(fake, findings)


def test_authorize_waive_same_head_and_cross_commit(env_gh, github_output):
    fake, _ = env_gh
    seed_open_findings(fake)

    # Missing reason rejected.
    no_reason = fake.command_event("/ai-review-waive F001", actor="author")
    assert ai.authorize("repos/org/repo", no_reason) is None
    assert "Waiver rejected" in fake.command_comment(no_reason)["body"]

    # Waive F001 on a NEWER head: updates finding/thread/summary, does NOT touch pass label or commit status.
    fake.pull["head"]["sha"] = HEAD_SHA_2
    waive1 = fake.command_event("/ai-review-waive F001 intentional design", actor="author")
    assert ai.authorize("repos/org/repo", waive1) is None
    assert "Waiver applied to `F001`" in fake.command_comment(waive1)["body"]
    assert github_output.read_text().splitlines() == ['thread_ids=["T1"]']
    assert fake.statuses == []
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names

    # Waive remaining open finding on the reviewed head: publishes pass label and success status.
    fake.pull["head"]["sha"] = HEAD_SHA
    # Keep the multiline reason within the router's 8,000-character comment limit.
    reason = "Accepted risk. See the caller. -->\n" * 200
    waive_all = fake.command_event(f"/review  WAIVE all {reason.strip()}", actor="maintainer")
    assert ai.authorize("repos/org/repo", waive_all) is None
    assert github_output.read_text().splitlines() == ['thread_ids=["T1"]', 'thread_ids=["T2"]']
    sid, waived, threads = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert f"[Waived by maintainer]({fake.command_comment(waive_all)['html_url']})" in fake.issue_comments[sid]["body"]
    assert all("[View summary]" not in c["body"] for c in threads if c["in_reply_to_id"])
    assert [f["evidence"] for f in waived["findings"]] == ["intentional design", reason.strip()]
    assert all(len(c["body"].encode("utf-16-le")) // 2 < 65536 for c in threads)
    assert ai.AI_REVIEW_PASSED_LABEL in fake.label_names
    assert fake.statuses == [(HEAD_SHA, "success")]


def test_batch_waiver_validates_all_rows_before_writing(env_gh, github_output):
    fake, _ = env_gh
    seed_open_findings(fake)
    for invalid in ("F001 duplicate", "F002", "all invalid", "F003 missing"):
        event = fake.command_event(f"/review waive\nF001 valid\n{invalid}")
        ai.authorize("repos/org/repo", event)
        assert "Waiver rejected" in fake.command_comment(event)["body"]
    assert len(fake.pull_comments) == 2
    assert not github_output.read_text() and not fake.statuses


@pytest.mark.parametrize("blocked", [False, True])
def test_unchanged_pr_preserves_history_and_quota_without_inference(
    tmp_path, monkeypatch, env_gh, github_output, blocked
):
    fake, ws = env_gh
    if blocked:
        seed_open_findings(fake)
    else:
        fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
        seed_summary(fake, head=HEAD_SHA)
    sid, before, _ = ai.load_state("repos/org/repo", 42, BOT_ID)
    request = ai.authorize("repos/org/repo", fake.command_event("/ai-review"))
    comparison = dict(strategy="unchanged", pr_head_changed=False, upstream_changed=False, pr_text_changed=False)
    monkeypatch.setattr(ai, "collect_context", lambda *a: {"comparison": comparison, "review": {"title": "PR"}})
    monkeypatch.setattr(ai, "run_agent", lambda *a, **k: pytest.fail("unexpected model call"))
    ai.review("repos/org/repo", request, {}, ws, tmp_path)

    assert ai.load_state("repos/org/repo", 42, BOT_ID)[:2] == (sid, before)
    assert fake.status_payloads[-1] == {
        "state": "failure" if blocked else "success",
        "context": "ai-review",
        "description": "Changes needed · 2 open MUST-FIX" if blocked else "Review passed",
        "target_url": ai.actions_run_url(),
    }
    assert github_output.read_text().strip() == ("open_must_fix_count=2" if blocked else "")
    assert "Quota unchanged" in fake.issue_comments[request["comment_id"]]["body"]
    assert "Reviewing" not in fake.issue_comments[sid]["body"]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["tokens"]["total"] == 0 and metrics["tokens"]["complete"]
    assert metrics["agents"] == {}


@pytest.mark.parametrize("drift", ["none", "push", "unlabeled", "closed"])
def test_batch_waiver_tracks_individual_reasons_and_rechecks_gate(env_gh, monkeypatch, github_output, drift):
    fake, _ = env_gh
    seed_open_findings(fake)
    save_summary = ai.save_summary

    def save_then_change_pr(*args):
        assert not github_output.read_text()
        save_summary(*args)
        if drift == "push":
            fake.pull["head"]["sha"] = HEAD_SHA_2
        elif drift == "unlabeled":
            fake.set_labels()
        elif drift == "closed":
            fake.pull["state"] = "closed"

    monkeypatch.setattr(ai, "save_summary", save_then_change_pr)
    event = fake.command_event("/ai-review-waive\r\nF002 second reason\r\nF001 first reason")
    ai.authorize("repos/org/repo", event)
    _, state, _ = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert [f["evidence"] for f in state["findings"]] == ["first reason", "second reason"]
    assert state["round_history"][-1]["waived"] == ["F001", "F002"]
    assert state["budget_used"] == 1
    assert sorted(json.loads(github_output.read_text().removeprefix("thread_ids="))) == ["T1", "T2"]
    assert fake.statuses == ([(HEAD_SHA, "success")] if drift == "none" else [])
    assert (ai.AI_REVIEW_PASSED_LABEL in fake.label_names) == (drift == "none")


@pytest.mark.parametrize("enabled", [True, False])
def test_authorize_clean_removes_only_ai_comments(env_gh, enabled):
    fake, _ = env_gh
    if enabled:
        fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    welcome = fake.add_issue_comment(
        "👋 Hi! Thank you for contributing to **vLLM Ascend**.\n\n> **✨ How to use AI Review**",
        login="ai-bot",
        user_id=BOT_ID,
        user_type="Bot",
    )
    summary_id, _ = seed_summary(fake)
    human_issue = fake.add_issue_comment("Normal PR comment", login="author")
    ai_root = fake.add_pull_comment(f"{ai.FINDING_MARKER}\nF001", login="ai-bot", user_id=BOT_ID, user_type="Bot")
    ai_reply = fake.add_pull_comment("Thanks!", in_reply_to=ai_root["id"], login="author")
    human_review = fake.add_pull_comment("Human inline note", login="reviewer")

    # Author cannot clean.
    denied = fake.command_event("/ai-review-clean", actor="author")
    assert ai.authorize("repos/org/repo", denied) is None
    assert "Permission denied" in fake.command_comment(denied)["body"]

    # A triager can remove AI comments and the passed label when ai-review is enabled,
    # and is blocked when the ai-review label is absent.
    clean_ev = fake.command_event("/ai-review-clean", actor="triager")
    assert ai.authorize("repos/org/repo", clean_ev) is None
    clean_body = fake.command_comment(clean_ev)["body"]
    assert welcome["id"] in fake.issue_comments
    if not enabled:
        assert "Not enabled" in clean_body
        assert summary_id in fake.issue_comments
        return
    assert summary_id not in fake.issue_comments
    assert human_issue["id"] in fake.issue_comments
    assert ai_root["id"] not in fake.pull_comments and ai_reply["id"] not in fake.pull_comments
    assert human_review["id"] in fake.pull_comments
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    assert "Removed 1 issue comment(s) and 2 review comment(s)." in clean_body


def test_stop_requires_triage_and_removes_both_labels(env_gh):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    denied = fake.command_event("/review stop")
    assert ai.authorize("repos/org/repo", denied) is None
    assert "Permission denied" in fake.command_comment(denied)["body"]

    stop = fake.command_event("/review stop", actor="triager")
    assert ai.authorize("repos/org/repo", stop) is None
    assert ai.AI_REVIEW_LABEL not in fake.label_names
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    assert "Disabled" in fake.command_comment(stop)["body"]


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
    interactions = ai.collect_interactions(
        state, list(fake.pull_comments.values()), BOT_ID, {"actor": "author", "body": "focus"}
    )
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
    assert ai.required_review_paths(pr_files, None) == ["docs/guide.md", "src/a.py", "src/b.py"]
    assert ai.required_review_paths(pr_files, [{"path": "src/a.py", "status": "M"}]) == ["src/a.py"]
    assert ai.required_review_paths(pr_files, [{"path": "src/old.py", "status": "M"}]) == ["src/b.py"]
    assert ai.required_review_paths(pr_files, []) == []


def test_collect_context_strategies_and_rule_diffs(tmp_path, monkeypatch, env_gh):
    """Verify initial, direct, unchanged, baseline_changed, unavailable, and release tag pin without external tools."""
    repo, origin, upstream, base_sha, upstream_sha = init_git_repos(tmp_path)
    monkeypatch.setattr(ai, "write_structural_diff", lambda r, o, n, dst: dst.write_text("stub structural diff\n"))
    monkeypatch.setattr(ai, "extract_python_symbols", lambda r, files, o, n, gaps: [])
    orig_git = ai.git
    orig_fetch = ai.git_fetch

    def local_fetch(target, *args):
        remapped = [str(upstream) if a == "https://github.com/vllm-project/vllm.git" else a for a in args]
        return orig_fetch(target, *remapped)

    monkeypatch.setattr(ai, "git_fetch", local_fetch)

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
            for worktree in src.glob("*/vllm-ascend"):
                orig_git(repo, "worktree", "remove", "--force", str(worktree))

    # 1. Initial round
    m1 = run_collect("initial", base_sha, head1, ai.empty_state())
    assert m1["comparison"]["strategy"] == "initial"
    assert m1["snapshots"]["current"]["upstream"] == upstream_sha
    assert m1["required_paths"] == ["src/app.py", "src/extra.py"]
    assert "src/extra.py" in ai.format_pr_stats_table(m1)
    assert any("L2-core#check" in r["rules"] for r in m1["knowledge_base"]["rule_index"])
    assert any("L2-core#lesson" in r["rules"] for r in m1["knowledge_base"]["rule_index"])
    kb1 = Path(m1["knowledge_base"]["path"])
    assert (kb1 / "context/AGENTS.md").read_text() == "# Guidelines\n"
    assert (kb1 / "context/src/AGENTS.md").read_text() == "# Src Guidelines\n"

    # 2. Unchanged round (same head_tree)
    state_r1 = ai.empty_state() | {"round_total": 1, "last_review": {"snapshot": m1["snapshots"]["current"]}}
    m2 = run_collect("unchanged", base_sha, head1, state_r1)
    assert m2["comparison"]["strategy"] == "unchanged"
    assert m2["comparison"]["exact_round_delta_available"] is True
    assert m2["required_paths"] == []
    assert "src/extra.py" not in ai.format_pr_stats_table(m2)
    quiet = {"operator_note": None, "required_finding_ids": []}
    assert ai.can_skip_round(m2, quiet)
    assert not ai.can_skip_round(m2, quiet | {"operator_note": {"body": "focus"}})
    assert not ai.can_skip_round(m2, quiet | {"required_finding_ids": ["F001"]})
    different_text = {**m1["snapshots"]["current"], "pr_text": "changed"}
    edited = run_collect("edited", base_sha, head1, state_r1 | {"last_review": {"snapshot": different_text}})
    assert not ai.can_skip_round(edited, quiet)
    assert edited["required_paths"] == []

    # 3. Direct round (new commit on same pr_base) + KB rule change
    git_run(repo, "checkout", "pr-branch")
    head2 = write_and_commit(repo, {"src/app.py": "def calc(x):\n    return x + 3\n"}, "r2")
    git_run(repo, "push", "origin", "pr-branch")
    git_run(repo, "checkout", "main")
    write_and_commit(repo, {".github/agent-review/L2/core/checklist.md": "- `L2-core#check`: Updated.\n"}, "kb update")
    m3 = run_collect("direct", base_sha, head2, state_r1)
    assert m3["comparison"]["strategy"] == "direct"
    assert m3["required_paths"] == ["src/app.py"]
    stats = ai.format_pr_stats_table(m3)
    assert "src/app.py" in stats and "src/extra.py" not in stats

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
    rebased_stats = ai.format_pr_stats_table(m4)
    assert "src/app.py" in rebased_stats and "src/extra.py" in rebased_stats
    assert (tmp_path / "out-rebased/data" / m4["code"]["baseline"]["base_diff"]).exists()

    # 5. Unavailable previous commit (force-pushed away)
    missing_state = ai.empty_state() | {
        "round_total": 1,
        "last_review": {"snapshot": {**m1["snapshots"]["current"], "pr_head": "f" * 40}},
    }
    m5 = run_collect("unavailable", new_base, head3, missing_state)
    assert m5["comparison"]["strategy"] == "unavailable"
    assert "src/app.py" in ai.format_pr_stats_table(m5)
    assert m5["context_gaps"]

    # 6. Releases branch resolves non-SHA tag via GitHub API, and trusted AGENTS.md
    # snapshots ignore untrusted PR-head edits to module AGENTS.md files.
    git_run(repo, "checkout", "rebased")
    head4 = write_and_commit(repo, {"src/AGENTS.md": "# Untrusted PR Guidelines\n"}, "pr agents edit")
    git_run(repo, "push", "origin", "rebased")
    git_run(repo, "checkout", "main")
    git_run(upstream, "tag", "v0.9.0")
    monkeypatch.setattr(ai, "gh", lambda ep, *a, **kw: {"sha": upstream_sha})
    m6 = run_collect("release", new_base, head4, ai.empty_state(), ref="releases/v0.9")
    assert m6["snapshots"]["current"]["upstream"] == upstream_sha
    assert (Path(m6["knowledge_base"]["path"]) / "context/src/AGENTS.md").read_text() == "# Src Guidelines\n"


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


def assert_agent_log_isolation(output):
    group, stop, *_, resume, end = output.splitlines()
    assert group.startswith("::group::")
    token = stop.removeprefix("::stop-commands::")
    assert token and token != stop
    assert resume == f"::{token}::"
    assert end == "::endgroup::"


def test_run_agent_archives_and_streams_progress(tmp_path, monkeypatch, capsys, env_gh):
    tool = tmp_path / "dsh"
    stage = tmp_path / "run" / "agents" / "lead"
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
        "usage = dict(inputTokens=12, outputTokens=6, cacheReadTokens=8, cacheWriteTokens=3, totalTokens=29)\n"
        "chunk = {'chunk': {'type': 'usage', 'usage': usage}}\n"
        "emit({'type': 'status', 'phase': 'step_start', 'step': 1})\n"
        "emit({'type': 'tool_call', 'tool': 'read', 'input': {'file_path': str(stage.parent / 'lead.json')}})\n"
        "emit({'type': 'tool_result', 'status': 'error'})\n"
        "emit({'type': 'status', 'phase': 'step_end', 'step': 1, 'usage': usage})\n"
        "emit({'type': 'status', 'phase': 'step_start', 'step': 2})\n"
        "emit({'type': 'tool_call', 'tool': 'subagent', 'input': {'name': 'reviewer-1', 'description': 'Review A'}})\n"
        "emit({'type': 'tool_call', 'tool': 'wait_agent', 'input': {'timeout_ms': 60000}})\n"
        "lead_s.write_text(json.dumps({'type': 'session', 'id': 'session-main'}) + '\\n')\n"
        "with child_s.open('w') as fh:\n"
        "    for rec in [\n"
        "        {'type': 'session', 'origin': 'subagent', 'createdAt': 1000},\n"
        "        {'type': 'subagent/descriptor', 'data': {'label': 'Review A'}},\n"
        "        {'type': 'step/start', 'data': {'step': 5}},\n"
        "        {'type': 'assistant/attempt', 'data': {'stream': [chunk, chunk]}},\n"
        "        {'type': 'assistant/message', 'data': {'usage': usage, 'stream': [chunk]}},\n"
        "        {'type': 'tool/call', 'data': {'name': 'bash'}},\n"
        "        {'type': 'tool/result', 'data': {'message': {'isError': True}}},\n"
        "        {'type': 'tool/ptc-dispatch-start', 'data': {'name': 'grep'}},\n"
        "        {'type': 'tool/ptc-dispatch', 'data': {'isError': True}},\n"
        "    ]:\n"
        "        fh.write(json.dumps(rec) + '\\n')\n"
        "time.sleep(0.12)\n"
        "with child_s.open('a') as fh:\n"
        "    fh.write(json.dumps({'type': 'step/start', 'data': {'step': 8}}) + '\\n')\n"
        "    fh.write(json.dumps({'type': 'assistant/message', 'data': {'usage': usage}}) + '\\n')\n"
        "    fh.write(json.dumps({'type': 'turn/end', 'time': 3567, 'data': {'reason': {'kind': 'completed'}}}))\n"
        "emit({'type': 'status', 'phase': 'step_end', 'step': 2, 'usage': usage})\n"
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
    assert_agent_log_isolation(out)

    lead = json.loads((stage / "usage.json").read_text())
    assert lead["tool_calls"] == {"read": 1, "subagent": 1, "wait_agent": 1}
    assert lead["tool_errors"] == 1
    (child,) = json.loads((stage / "subagents.json").read_text())
    assert (child["name"], child["status"], child["duration_seconds"], child["steps"]) == (
        "reviewer-1",
        "completed",
        2.567,
        2,
    )
    assert child["tool_calls"] == {"bash": 1} and child["tool_errors"] == 1
    assert child["ptc_tools"] == {"grep": 1} and child["ptc_errors"] == 1
    # Two messages plus one retried attempt. Its repeated stream sample counts only once.
    assert child["tokens"] == dict(input=36, output=18, cache_read=24, cache_write=9, total=87, complete=True)
    for role in ("preprocessor", "reporter"):
        (stage.parent / role).mkdir()
        ai.dump_json(stage.parent / role / "usage.json", lead)
    metrics = ai.agent_metrics(tmp_path / "run", "coordinated", 1)
    assert metrics["tokens"] == dict(input=108, output=54, cache_read=72, cache_write=27, total=261, complete=True)
    assert not ai.agent_metrics(tmp_path / "run", "coordinated", 2)["tokens"]["complete"]


def test_usage_reports_missing_steps_and_separates_direct_ptc(tmp_path, monkeypatch, env_gh):
    stage = tmp_path / "agents" / "lead"
    session = stage / "sessions" / "session.v4.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({"type": "tool/ptc-dispatch-start", "data": {"name": "find_symbol"}}) + "\n")
    events = [
        {"type": "status", "phase": "step_end", "step": 1, "usage": dict(inputTokens=7, outputTokens=2, totalTokens=9)},
        {"type": "tool_call", "tool": "run_code"},
        {"type": "status", "phase": "step_end", "step": 2},
        {"type": "final", "reason": {"kind": "completed"}, "text": "OK"},
    ]
    tool = tmp_path / "dsh"
    tool.write_text(f"#!{sys.executable}\n" + "".join(f"print({json.dumps(e)!r})\n" for e in events))
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    ai.run_agent(stage, "prompt", "high")
    direct = ai.agent_metrics(tmp_path, "direct")["agents"]["reviewer-1"]
    assert direct["tokens"] == dict(input=7, output=2, cache_read=0, cache_write=0, total=9, complete=False)
    assert direct["ptc_tools"] == {"find_symbol": 1} and direct["tool_calls"] == {"run_code": 1}


@pytest.mark.parametrize(
    ("script", "exc_type", "pattern"),
    [
        ("import sys; sys.stderr.write('gateway 502'); sys.exit(2)", subprocess.CalledProcessError, ""),
        ("pass", RuntimeError, "emitted no DSH events"),
        ('print(\'{"type":"status"}\')', RuntimeError, "without a final DSH event"),
        ('print(\'{"type":"final","reason":{"kind":"max_steps"},"text":""}\')', RuntimeError, "max_steps"),
    ],
)
def test_run_agent_failure_modes(tmp_path, monkeypatch, capsys, env_gh, script, exc_type, pattern):
    tool = tmp_path / "dsh"
    tool.write_text(f"#!{sys.executable}\n{script}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys, "stderr", sys.stdout)  # The workflow merges stderr into stdout before tee.
    with pytest.raises(exc_type, match=pattern or None):
        ai.run_agent(tmp_path / "stage", "prompt", "low")
    out = capsys.readouterr().out
    assert_agent_log_isolation(out)
    if exc_type is subprocess.CalledProcessError:
        assert "gateway 502" in out.splitlines()


def test_check_plan_rules():
    manifest = {
        "comparison": {"strategy": "direct"},
        "knowledge_base": {"rule_index": [{"path": "L0/general.md", "rules": ["general#bug"]}]},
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
        "groups": [
            {
                "scope": "Core",
                "paths": ["a.py"],
                "open_ended": True,
                "rules": ["L0/general.md"],
                "finding_ids": ["F001"],
                "comment_keys": ["review:10"],
            }
        ],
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

    # A reply can be investigated by finding ID without assigning the file for review.
    follow_up = deepcopy(manifest)
    follow_up["comparison"]["strategy"] = "unchanged"
    follow_up["required_paths"] = []
    follow_up["code"]["round"]["changed_files"] = []
    focused = deepcopy(valid_plan)
    focused["groups"][0].update(paths=[], rules=[], open_ended=False)
    ai.check_plan(focused, follow_up, interactions)

    # With no new evidence, both open findings can be carried forward.
    follow_up["interaction"]["pending_comment_keys"] = []
    quiet = {**interactions, "operator_note": None, "required_finding_ids": []}
    empty_plan = {**valid_plan, "groups": [], "inherited_scope": ""}
    with pytest.raises(ValueError, match="inherits"):
        ai.check_plan(empty_plan, follow_up, quiet)
    empty_plan["inherited_scope"] = "No changes since the last review."
    ai.check_plan(empty_plan, follow_up, quiet)

    # Withdrawing a file requires a recheck even without a thread reply.
    follow_up["comparison"]["strategy"] = "direct"
    follow_up["code"]["pr"]["changed_files"].pop(0)  # a.py left the PR diff.
    follow_up["code"]["round"]["changed_files"] = [{"path": "a.py", "status": "D"}]
    with pytest.raises(ValueError, match="F001"):
        ai.check_plan(empty_plan, follow_up, quiet)
    focused["groups"][0]["comment_keys"] = []
    ai.check_plan(focused, follow_up, quiet)


def test_diff_anchors_check_note_and_validate_cli(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    ctx = out / "data"
    (ctx / "pr").mkdir(parents=True)
    lead = out / "agents/lead"
    lead.mkdir(parents=True)
    (out / "agents/reporter").mkdir()
    (ctx / "pr/raw.diff").write_text(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,3 @@\n x = 1\n+y = 2\n z = 3\n"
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
    ai.dump_json(lead / "lead.json", {"mode": "direct", "reviewers": {"reviewer-1": group}})
    ai.dump_json(lead / "reviewer-1.json", note)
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
    res_path = out / "agents/reporter/result.json"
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
    (out / "data/pr").mkdir(parents=True)
    (out / "data/pr/raw.diff").write_text("")
    manifest = {
        "repository": {"head_root": str(ws), "head_worktree": str(ws / "vllm-ascend")},
        "review": {"pr_number": 42, "round": 1, "title": "Fix calculation"},
        "knowledge_base": {"path": str(ws / ".github/agent-review"), "rule_index": []},
        "code": {"pr": {"raw_diff": "pr/raw.diff", "changed_files": []}},
        "interaction": {"pending_comment_keys": []},
    }
    interactions = {"findings": [], "required_finding_ids": [], "last_published_review": {"summary": "Prior summary"}}
    ai.dump_json(out / "data/manifest.json", manifest)
    ai.dump_json(out / "data/interactions.json", interactions)

    calls = []

    def fake_run_agent(stage, prompt, effort, max_reviewers=0, **kwargs):
        calls.append((stage.name, effort, max_reviewers))
        stage.mkdir(parents=True, exist_ok=True)
        if stage.name == "reporter":
            assert kwargs["cwd"] == ws
            assert stage in kwargs["add_dirs"]
            assert str(ws / "vllm-ascend") in kwargs["system_suffix"]
            ai.dump_json(stage / "result.json", {"summary": "Reviewed", "findings": [], "updates": [], "responses": []})
        elif stage.name == "lead":
            dispatch = json.loads((stage / "lead.json").read_text())["reviewers"]
            for name, grp in dispatch.items():
                if max_reviewers:
                    task = stage / f"{name}.md"
                    assert str(task) in grp["prompt"] and len(grp["prompt"]) < 2000
                    assignment = task.read_text()
                else:
                    assignment = prompt
                assert plan["round_context"] in assignment
                assert assignment.endswith(f"**Your output file:** `{stage / (name + '.json')}`\n")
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
    group = {
        "scope": "Core",
        "reason": "Changed calculation",
        "paths": ["a.py"],
        "open_ended": True,
        "rules": [],
        "finding_ids": [],
        "comment_keys": [],
    }
    plan = {"pr_intent": "Fix calculation", "round_context": "历史讨论 " * 600 + "last key", "groups": [group]}
    mode, notes = ai.run_reviewers(manifest, plan, out)
    assert mode == "direct" and len(notes) == 1 and calls[-1] == ("lead", "high", 0)

    # Coordinated mode (2 groups) enables subagents up to AI_REVIEW_MAX_REVIEWERS
    monkeypatch.setenv("AI_REVIEW_MAX_REVIEWERS", "4")
    plan["groups"].append({**group, "scope": "Tests", "paths": ["tests/test_a.py"]})
    mode, notes = ai.run_reviewers(manifest, plan, out)
    assert mode == "coordinated" and len(notes) == 2 and calls[-1] == ("lead", "high", 4)
    project = json.loads((ws / "pyrightconfig.json").read_text())
    assert {"vllm-ascend/vllm_ascend", "vllm/vllm"} <= set(project["include"])
    serena = yaml.safe_load((ws / ".serena/project.yml").read_text())
    assert serena["ls_workspace_folders"] == ["."]

    result = ai.run_reporter(manifest, plan, notes, interactions, out)
    assert result["summary"] == "Reviewed"

    monkeypatch.setenv("AI_REVIEW_MAX_REVIEWERS", "9")
    with pytest.raises(ValueError, match="between 1 and 5"):
        ai.run_reviewers(manifest, plan, out)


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
        summary_url="https://summary",
        replacement={"start_line": 2, "code": "new_code"},
        preview=preview,
        suggestion_mode=True,
    )
    assert body.splitlines()[1].startswith("![MUST-FIX](")
    assert "**F001 · Fix it**" in body.splitlines()[1]
    assert "```suggestion\nnew_code\n```" in body

    # Cross-hunk start_line falls back to diff fence and adapts backtick length.
    replacement = {"start_line": 1, "code": "```\ncode\n```"}
    preview2, suggest2 = ai.replacement_view("a.py", 2, replacement, wt, anchors)
    assert suggest2 is False
    body2 = ai.finding_body(f, None, True, summary_url="https://summary", replacement=replacement, preview=preview2)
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
    fake.fail_inline_paths["a.py"] = "gh: Line must be part of the diff"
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
    replacement = {"start_line": 2, "code": "y = 3"}
    ai.post_batch_review("PR_42", HEAD_SHA, [(f, replacement)], {}, wt, anchors, out, summary_url="https://summary")
    assert f["anchor_kind"] == "file"
    assert len(fake.submitted_reviews) == 1
    assert "```diff\n" in fake.pull_comments[f["comment_id"]]["body"]
    assert "[View summary](https://summary)" in fake.pull_comments[f["comment_id"]]["body"]

    # Unrecoverable FILE failure deletes pending draft review.
    fake.fail_file_paths.add("a.py")
    with pytest.raises(subprocess.CalledProcessError):
        ai.post_batch_review("PR_42", HEAD_SHA, [(dict(f), None)], {}, wt, anchors, out, summary_url="https://summary")
    assert len(fake.deleted_reviews) == 1

    # A lost response must not create a second thread with a FILE anchor.
    fake.fail_inline_paths["a.py"] = "HTTP 502"
    fake.fail_file_paths.clear()
    with pytest.raises(subprocess.CalledProcessError):
        ai.post_batch_review("PR_42", HEAD_SHA, [(dict(f), None)], {}, wt, anchors, out, summary_url="https://summary")
    assert len(fake.deleted_reviews) == 2
    assert len(fake.submitted_reviews) == 1


@pytest.mark.parametrize("previous_status", ["open", "resolved"])
def test_publish_round_updates_replies_and_resolution(tmp_path, env_gh, github_output, previous_status):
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
            "status": previous_status,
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
    # Comfortably above REPLY_FOLD_CHARS so the reply folds into <details>;
    # the assert pins the coupling so raising the threshold again cannot
    # silently break this expectation (#25685 did exactly that).
    long_evidence = "Downgraded after checking callers. " + ("Detail sentence. " * 40)
    assert len(long_evidence) > ai.REPLY_FOLD_CHARS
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
    assert "Redundant update text" not in f1_reply.partition(ai.STATE_DATA_MARKER)[0]
    # A human may have reopened a previously resolved thread for discussion.
    assert github_output.read_text().splitlines() == (['thread_ids=["T1"]'] if previous_status == "open" else [])

    # Long reply dynamically folds into <details> with plain-text severity in header.
    f2_reply = next(c["body"] for c in fake.pull_comments.values() if c["in_reply_to_id"] == root2["id"])
    assert f2_reply.startswith(f"**R2** · `{HEAD_SHA[:12]}` · Severity updated · SHOULD-FIX → NIT\n\n<details>\n")
    assert "<summary>Details</summary>" in f2_reply
    assert "Downgraded after checking callers." in f2_reply
    assert "[View summary]" not in f1_reply and "[View summary]" not in f2_reply

    # Even when a direct reply replaces the visible evidence, follow-up reviews still get the exact evidence.
    _, loaded, threads = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert loaded["findings"][0]["status"] == "resolved"
    restored = ai.collect_interactions(loaded, threads, BOT_ID)["findings"]
    assert restored[0]["evidence"] == "Redundant update text"
    assert restored[1]["evidence"] == long_evidence
    assert restored[1]["severity"] == "NIT"
    for finding in restored:
        assert ai.STATE_DATA_MARKER not in finding["thread"][0]["body"]
        assert "evidence_comment_id" not in finding

    del fake.pull_comments[loaded["findings"][0]["evidence_comment_id"]]
    with pytest.raises(ValueError, match="Missing bot evidence for F001"):
        ai.load_state("repos/org/repo", 42, BOT_ID)


def test_review_end_to_end_restart_and_quota_limit(tmp_path, monkeypatch, env_gh):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    request = ai.authorize("repos/org/repo", fake.command_event("/ai-review check a.py"))

    def fake_collect(workspace, output, sources, pull, state, interactions):
        ctx = output / "context"
        (ctx / "pr").mkdir(parents=True, exist_ok=True)
        (ctx / "pr/raw.diff").write_text("diff --git a/a.py b/a.py\n+++ b/a.py\n@@ -1 +1 @@\n+x = 1\n")
        return {
            "comparison": {"strategy": "initial"},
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
            "findings": [
                {
                    "path": "a.py",
                    "line": 1,
                    "severity": "NIT",
                    "rule": "general",
                    "title": "Unclear name",
                    "body": "The name is ambiguous.",
                    "suggestion": "Rename x.",
                }
            ],
            "updates": [],
            "responses": [],
        },
    )

    for name in ("run1", "run-limit", "run-restart"):
        (tmp_path / name).mkdir()
    ai.review("repos/org/repo", request, {}, ws, tmp_path / "run1")
    assert ai.AI_REVIEW_PASSED_LABEL in fake.label_names
    assert fake.statuses == [(HEAD_SHA, "pending"), (HEAD_SHA, "success")]
    assert fake.status_payloads[0]["description"] == "Review in progress"
    cmd_body = fake.issue_comments[request["comment_id"]]["body"]
    assert "**AI Review · Round 1 completed" in cmd_body
    assert "[!WARNING]" not in cmd_body
    assert "<summary>Review focus</summary>\n\nChecking a.py." in cmd_body
    assert "<summary>Round 1 summary</summary>" in cmd_body

    # Budget limit rejects /ai-review
    sid, state, _ = ai.load_state("repos/org/repo", 42, BOT_ID)
    state["budget_used"] = ai.MAX_ROUNDS
    ai.save_summary("repos/org/repo", 42, state, sid)
    limited = ai.authorize("repos/org/repo", fake.command_event("/ai-review"))
    ai.review("repos/org/repo", limited, {}, ws, tmp_path / "run-limit")
    limit_body = fake.issue_comments[limited["comment_id"]]["body"]
    assert "Round limit reached" in limit_body
    assert "`/review restart`" in limit_body

    # /ai-review-restart ignores prior state and starts fresh at Round 1
    fake.issue_comments[sid]["body"] = ai.SUMMARY_MARKER + "\nDamaged previous board"
    restart = ai.authorize("repos/org/repo", fake.command_event("/ai-review-restart", actor="triager"))
    ai.review("repos/org/repo", restart, {}, ws, tmp_path / "run-restart")
    new_sid, restarted, _ = ai.load_state("repos/org/repo", 42, BOT_ID)
    assert restarted["round_total"] == 1 and restarted["budget_used"] == 1
    assert restarted["round_history"][0]["comment_url"] == restart["comment_url"]
    root = fake.pull_comments[restarted["findings"][0]["comment_id"]]["body"]
    rule_line = next(line for line in root.splitlines() if line.startswith("Rule:"))
    assert rule_line.endswith(f" · [View summary]({fake.issue_comments[new_sid]['html_url']})")


@pytest.mark.parametrize("drift", ["head", "base", "unlabeled", "closed"])
def test_review_discards_when_pr_changed_before_publish(tmp_path, monkeypatch, env_gh, drift):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    sid, _ = seed_summary(fake)
    request = ai.authorize("repos/org/repo", fake.command_event("/ai-review"))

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
        ai,
        "collect_context",
        lambda *a: {
            "comparison": {"strategy": "initial"},
            "snapshots": {"current": {}},
            "code": {"pr": {}},
            "repository": {},
        },
    )
    monkeypatch.setattr(ai, "run_preprocessor", lambda m, o: {"groups": []})
    monkeypatch.setattr(ai, "run_reviewers", lambda m, p, o: ("empty", []))
    monkeypatch.setattr(ai, "run_reporter", mutate_during_review)

    out = tmp_path / f"run-{drift}"
    out.mkdir()
    ai.review("repos/org/repo", request, {}, ws, out)

    assert fake.statuses == [(HEAD_SHA, "pending"), (HEAD_SHA, "error")]
    assert fake.status_payloads[-1]["description"] == "Review discarded · PR changed during review"
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    assert "Round discarded" in fake.issue_comments[request["comment_id"]]["body"]
    assert "discarded" in fake.issue_comments[sid]["body"]


@pytest.mark.parametrize(
    "phase, exception, message, statuses",
    [
        ("state", ValueError, "Missing AI review state", ["error"]),
        ("context", RuntimeError, "context failed", ["pending", "error"]),
        ("receipt", RuntimeError, "receipt failed", ["pending", "success", "error"]),
    ],
)
def test_review_failure_sets_error_status_and_banner(
    tmp_path, monkeypatch, env_gh, phase, exception, message, statuses
):
    fake, ws = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL, ai.AI_REVIEW_PASSED_LABEL)
    sid, _ = seed_summary(fake)
    if phase == "state":
        fake.issue_comments[sid]["body"] = ai.SUMMARY_MARKER
    request = ai.authorize("repos/org/repo", fake.command_event("/ai-review"))

    def collect(*args):
        if phase == "context":
            raise RuntimeError("context failed")
        return {"snapshots": {"current": {}}}

    feedback = ai.command_feedback

    def send_receipt(repo, comment_id, level, *args, **kwargs):
        if level == "TIP":
            raise RuntimeError("receipt failed")
        return feedback(repo, comment_id, level, *args, **kwargs)

    monkeypatch.setattr(ai, "collect_context", collect)
    monkeypatch.setattr(ai, "command_feedback", send_receipt)
    monkeypatch.setattr(
        ai, "run_stages", lambda *a: {"summary": "Done", "findings": [], "updates": [], "responses": []}
    )

    out = tmp_path / "run-fail"
    out.mkdir()
    with pytest.raises(exception, match=message):
        ai.review("repos/org/repo", request, {}, ws, out)
    assert fake.statuses == [(HEAD_SHA, status) for status in statuses]
    assert fake.status_payloads[-1]["description"] == "Review execution failed"
    if phase != "state":
        assert "Review failed" in fake.issue_comments[sid]["body"]
    assert ai.AI_REVIEW_PASSED_LABEL not in fake.label_names
    assert "Run failed" in fake.issue_comments[request["comment_id"]]["body"]


def test_main_authorize_writes_github_output(tmp_path, monkeypatch, env_gh, github_output):
    fake, _ = env_gh
    fake.set_labels(ai.AI_REVIEW_LABEL)
    event_path = tmp_path / "event.json"
    ai.dump_json(event_path, fake.command_event("/ai-review", actor="author"))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setattr(sys, "argv", ["ai_review.py", "authorize"])
    ai.main()
    line = github_output.read_text().strip()
    assert line.startswith("request=")
    request = json.loads(line.removeprefix("request="))
    assert request["command"] == "/review run"
    assert "**AI Review · In progress**" in fake.issue_comments[request["comment_id"]]["body"]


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
