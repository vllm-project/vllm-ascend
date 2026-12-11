"""Runtime configuration, shared constants, data carriers, and lightweight utilities."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re
import yaml

if TYPE_CHECKING:
    from github_client import GitHubClient

# ============================================================================
# Constants & Config
# ============================================================================

AI_REVIEW_LABEL = "ai-review"
AI_REVIEW_PASSED_LABEL = "ai-review-passed"

MARKER_PREFIX = "<!-- ai-review-"
GUIDE_MARKER = "<!-- ai-review-guide -->"
SUMMARY_MARKER = "<!-- ai-review-summary -->"
NOTICE_MARKER = "<!-- ai-review-notice -->"
FINDING_MARKER = "<!-- ai-review-finding -->"
STATE_DATA_MARKER = "\n<!-- ai-review-state\n"
FINDING_DATA_MARKER = "\n<!-- ai-review-finding-state\n"
RECEIPT_MARKER = "\n\n<!-- ai-review-receipt -->\n"
FOCUS_MARKER = "\n\n<!-- ai-review-focus -->\n"

SEVERITIES = ("MUST-FIX", "SHOULD-FIX", "NIT")
DIFF_OPTIONS = ("--no-color", "--no-textconv", "--find-renames")
AGENT_REVIEW_DIR = ".github/agent-review"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass(frozen=True)
class ReviewConfig:
    """Typed runtime configuration loaded from `.github/agent-review/config.yaml`."""

    max_rounds: int
    max_reviewers: int
    reply_fold_chars: int
    reply_fold_lines: int
    subagent_poll_interval: int
    subagent_report_interval: int
    doc_rules_repo: str
    doc_rules_revision: str
    doc_rules_dirs: dict[str, str]
    dsh: dict[str, Any]
    pyright: dict[str, Any]
    serena: dict[str, Any]

    @classmethod
    def load(cls, path: Path | None = None) -> ReviewConfig:
        raw = yaml.safe_load((path or DEFAULT_CONFIG_PATH).read_text())
        review = raw["review"]
        doc_rules = raw["doc_rules"]
        return cls(
            max_rounds=int(review["max_rounds"]),
            max_reviewers=int(review["max_reviewers"]),
            reply_fold_chars=int(review["reply_fold_chars"]),
            reply_fold_lines=int(review["reply_fold_lines"]),
            subagent_poll_interval=int(review["subagent_poll_interval"]),
            subagent_report_interval=int(review["subagent_report_interval"]),
            doc_rules_repo=str(doc_rules["repo"]),
            doc_rules_revision=str(doc_rules["revision"]),
            doc_rules_dirs=dict(doc_rules["dirs"]),
            dsh=dict(raw["dsh"]),
            pyright=dict(raw["pyright"]),
            serena=dict(raw["serena"]),
        )


def dump_json(path: Path, value: Any) -> None:
    """Write formatted UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def encode_hidden_json(marker: str, data: dict[str, Any]) -> str:
    """Serialize JSON inside an HTML comment block with angle brackets escaped."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    safe = raw.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"{marker}{safe}\n-->"


def decode_hidden_json(body: str, marker: str) -> dict[str, Any] | None:
    """Extract JSON from an HTML comment block, or return None if absent."""
    if marker not in body:
        return None
    payload = body.rsplit(marker, 1)[1].removesuffix("\n-->")
    return json.loads(payload)


def git(repo: Path | str, *args: str) -> str:
    """Run a git command in `repo` and return stdout."""
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def project_url() -> str:
    return f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"


def actions_run_url() -> str:
    return f"{project_url()}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def parse_allowlist(text: str) -> set[str]:
    return {name for line in text.splitlines() if (name := line.partition("#")[0].strip())}


def diff_anchors(pr: dict[str, Any], data_dir: Path) -> dict[str, dict[int, int]]:
    """Map each added RIGHT line in the PR diff to the first RIGHT line of its hunk."""
    anchors: dict[str, dict[int, int]] = {entry["path"]: {} for entry in pr["changed_files"]}
    path: str | None = None
    line: int | None = None
    start = 0

    with (data_dir / pr["raw_diff"]).open("rb") as patch:
        for row in patch:
            if row.startswith(b"diff --git "):
                path = line = None
            elif line is None and row.startswith(b"+++ "):
                name = row[4:].rstrip(b"\t\n")
                path = os.fsdecode(name[2:]) if name.startswith(b"b/") else None
            elif row.startswith(b"@@ "):
                match = re.match(rb"@@ -[0-9,]+ \+(\d+)", row)
                assert match is not None
                line = start = int(match[1])
            elif path is not None and line is not None:
                if row.startswith(b"+"):
                    anchors[path][line] = start
                if row.startswith((b"+", b" ")):
                    line += 1

    return anchors


# ============================================================================
# Data Carriers & RunContext
# ============================================================================


@dataclass(frozen=True)
class AuthRequest:
    """Serialized payload passed from the authorize job to the review job."""

    pr: int
    command: str
    argument: str
    actor: str
    comment_id: int | None = None
    comment_url: str = ""
    guide_id: int | None = None

    @property
    def feedback_comment_id(self) -> int:
        cid = self.comment_id if self.comment_id is not None else self.guide_id
        assert cid is not None
        return cid

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuthRequest:
        return cls(
            pr=int(data["pr"]),
            command=str(data["command"]),
            argument=str(data.get("argument", "")),
            actor=str(data["actor"]),
            comment_id=data.get("comment_id"),
            comment_url=str(data.get("comment_url", "")),
            guide_id=data.get("guide_id"),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pr": self.pr,
            "command": self.command,
            "argument": self.argument,
            "actor": self.actor,
        }

        if self.comment_id is not None:
            data["comment_id"] = self.comment_id
        if self.comment_url:
            data["comment_url"] = self.comment_url
        if self.guide_id is not None:
            data["guide_id"] = self.guide_id

        return data


@dataclass
class ReviewState:
    """PR-level review state; Summary stores only `{fid: {comment_id, thread_id}}`, details live on finding comments."""

    head: str = ""
    round_total: int = 0
    budget_used: int = 0
    finding_refs: dict[str, dict[str, Any]] = field(default_factory=dict)
    findings: list[dict[str, Any]] = field(default_factory=list)
    round_history: list[dict[str, Any]] = field(default_factory=list)
    last_review: dict[str, Any] | None = None
    guide_id: int | None = None

    @property
    def passed(self) -> bool:
        return not any(f["severity"] == "MUST-FIX" and f["status"] == "open" for f in self.findings)

    @classmethod
    def from_summary_dict(cls, data: dict[str, Any]) -> ReviewState:
        raw_findings = data.get("findings")
        refs: dict[str, dict[str, Any]] = {}
        inline_findings: list[dict[str, Any]] = []

        if isinstance(raw_findings, dict):
            for fid, ref in raw_findings.items():
                if isinstance(ref, dict):
                    refs[str(fid)] = {"comment_id": int(ref["comment_id"]), "thread_id": str(ref.get("thread_id", ""))}
                else:
                    refs[str(fid)] = {"comment_id": int(ref), "thread_id": ""}
        elif isinstance(raw_findings, list):
            # Smooth upgrade path for PRs whose previous summary used the legacy embedded list format.
            inline_findings = list(raw_findings)
            for f in inline_findings:
                if f.get("comment_id"):
                    refs[str(f["id"])] = {"comment_id": int(f["comment_id"]), "thread_id": str(f.get("thread_id", ""))}

        return cls(
            head=data.get("head", ""),
            round_total=int(data.get("round_total", 0)),
            budget_used=int(data.get("budget_used", 0)),
            finding_refs=refs,
            findings=inline_findings,
            round_history=list(data.get("round_history") or []),
            last_review=data.get("last_review"),
            guide_id=data.get("guide_id"),
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Pure serialization of PR-level Summary payload (no side effects on `self`)."""
        refs = dict(self.finding_refs)
        for f in self.findings:
            if f.get("comment_id"):
                refs[f["id"]] = {
                    "comment_id": int(f["comment_id"]),
                    "thread_id": str(f.get("thread_id", "")),
                }

        data: dict[str, Any] = {
            "head": self.head,
            "round_total": self.round_total,
            "budget_used": self.budget_used,
            "findings": refs,
            "round_history": self.round_history,
            "last_review": self.last_review,
        }
        if self.guide_id is not None:
            data["guide_id"] = self.guide_id

        return data

    def to_dict(self) -> dict[str, Any]:
        """Full snapshot including hydrated findings for run artifacts and debugging."""
        clean_findings = [{k: v for k, v in f.items() if not k.startswith("_")} for f in self.findings]
        return {**self.to_summary_dict(), "hydrated_findings": clean_findings}


@dataclass
class RunContext:
    """Unified run carrier holding clients, config, state, and canonical file paths for file-based stage handoff."""

    repo: str
    request: AuthRequest
    cfg: ReviewConfig
    gh: GitHubClient
    workspace: Path
    output: Path
    sources: Path
    pull: dict[str, Any]
    state: ReviewState
    summary_id: int | None
    started: float = field(default_factory=time.monotonic)
    mode: str = "empty"
    groups_count: int = 0
    stage_durations: dict[str, float] = field(default_factory=dict)

    @property
    def pr_head(self) -> str:
        return self.pull["head"]["sha"]

    @property
    def base_ref(self) -> str:
        return self.pull["base"]["ref"]

    @property
    def pr_url(self) -> str:
        return f"{project_url()}/pull/{self.request.pr}"

    @property
    def run_url(self) -> str:
        return actions_run_url()

    @property
    def feedback_comment_id(self) -> int:
        return self.request.feedback_comment_id

    @property
    def trigger_comment_url(self) -> str:
        return self.request.comment_url or f"{self.pr_url}#issuecomment-{self.feedback_comment_id}"

    @property
    def summary_url(self) -> str:
        assert self.summary_id is not None
        return f"{self.pr_url}#issuecomment-{self.summary_id}"

    @property
    def data_dir(self) -> Path:
        return self.output / "data"

    @property
    def kb_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def prompts_dir(self) -> Path:
        return self.data_dir / "prompts"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    @property
    def interactions_path(self) -> Path:
        return self.data_dir / "interactions.json"

    @property
    def preprocessor_dir(self) -> Path:
        return self.output / "agents/preprocessor"

    @property
    def plan_path(self) -> Path:
        return self.preprocessor_dir / "plan.json"

    @property
    def lead_dir(self) -> Path:
        return self.output / "agents/lead"

    @property
    def lead_dispatch_path(self) -> Path:
        return self.lead_dir / "lead.json"

    @property
    def reporter_dir(self) -> Path:
        return self.output / "agents/reporter"

    @property
    def handoff_path(self) -> Path:
        return self.reporter_dir / "handoff.json"

    @property
    def result_path(self) -> Path:
        return self.reporter_dir / "result.json"

    @property
    def publication_dir(self) -> Path:
        return self.output / "publication"
