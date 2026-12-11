"""Agent runtime tools: Serena/Pyright MCP setup and DSH subprocess execution."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from config import ReviewConfig, dump_json

# ============================================================================
# Serena & Pyright Workspace Setup
# ============================================================================


def setup_serena(head_root: Path, stage_dir: Path, cfg: ReviewConfig) -> dict[str, Any]:
    """Write Pyright + read-only Serena configs scoped to `head_root` and return the DSH MCP plugin."""
    dump_json(head_root / "pyrightconfig.json", cfg.pyright)

    project_serena = head_root / ".serena"
    project_serena.mkdir(exist_ok=True)
    (project_serena / "project.yml").write_text(yaml.safe_dump(cfg.serena["project"], sort_keys=False))

    home_cfg = deepcopy(cfg.serena["home"])
    home_cfg["ls_specific_settings"] = {
        "python": {"ls_path": shutil.which("pyright-langserver") or "pyright-langserver"}
    }
    home_serena = stage_dir / ".serena"
    home_serena.mkdir(parents=True, exist_ok=True)
    (home_serena / "serena_config.yml").write_text(yaml.safe_dump(home_cfg, sort_keys=False))

    mcp_cfg = deepcopy(cfg.serena["mcp"])
    mcp_cfg.update(
        command=shutil.which("serena") or "serena",
        args=["start-mcp-server", "--project", str(head_root), "--context", "ide"],
        cwd=str(head_root),
        env={"HOME": str(stage_dir)},
    )
    return {"id": "review-serena", "name": "@deepseek-ai/dsh-mcp-client", "config": mcp_cfg}


# ============================================================================
# DSH Progress Logger & Subprocess Runner
# ============================================================================


@dataclass
class _SubagentProgress:
    """Incremental parse state for one child DSH `session.v4.jsonl` file."""

    offset: int = 0
    buf: bytes = b""
    is_subagent: bool | None = None
    name: str = ""
    step: int = 0
    tool: str = ""
    done: bool = False
    reported: bool = False


class StageProgressLogger:
    """Stream concise DSH tool activity and child subagent progress to CI logs."""

    def __init__(
        self,
        stage_name: str,
        sessions_dir: Path,
        display_root: Path,
        cfg: ReviewConfig,
        *,
        track_subagents: bool = False,
    ):
        self.stage_name = stage_name
        self.sessions_dir = sessions_dir
        self.display_root = display_root
        self.poll_interval = cfg.subagent_poll_interval
        self.report_interval = cfg.subagent_report_interval
        self.track_subagents = track_subagents

        self.started = time.monotonic()
        self.step = 0
        self.last_line = ""

        self._subagent_names: dict[str, str] = {}
        self._children: dict[Path, _SubagentProgress] = {}
        self._next_poll = self.started + self.poll_interval
        self._next_report = self.started + self.report_interval

    def format_elapsed(self) -> str:
        secs = max(0, int(time.monotonic() - self.started))
        return f"{secs // 60:02d}:{secs % 60:02d}"

    def format_tool_call(self, tool: str, args: Any) -> str:
        """Return a concise single-line summary of a DSH tool call."""
        if not isinstance(args, dict):
            return tool

        if tool == "subagent":
            name, desc = args.get("name", "subagent"), " ".join(str(args.get("description", "")).split())
            return f"subagent {name}: {desc[:80]}" if desc else f"subagent {name}"

        if tool in ("read", "write", "edit") and args.get("file_path"):
            path = Path(str(args["file_path"]))
            for base in (self.display_root, self.display_root.resolve()):
                if path.is_relative_to(base):
                    return f"{tool} {path.relative_to(base)}"
            return f"{tool} {'/'.join(path.parts[-3:])}"

        if tool == "bash":
            detail = " ".join(str(args.get("description") or args.get("command") or "").split())
            return f"bash {detail[:80]}" if detail else "bash"

        if tool in ("grep", "glob") and args.get("pattern"):
            return f"{tool} {str(args['pattern'])[:60]}"

        return tool

    def handle_line(self, raw_line: bytes) -> None:
        line = raw_line.decode("utf-8", errors="replace")
        if not line.strip():
            return

        self.last_line = line
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return

        kind = event.get("type")
        if kind == "status" and event.get("phase") in ("step_start", "step_end"):
            self.step = event.get("step", self.step)
        elif kind == "tool_call":
            tool, args = event.get("tool", ""), event.get("input") or {}
            if tool == "subagent" and isinstance(args, dict) and args.get("description") and args.get("name"):
                self._subagent_names[args["description"]] = args["name"]
            prefix = f"step {self.step} · " if self.step else ""
            print(
                f"[{self.stage_name} {self.format_elapsed()}] {prefix}{self.format_tool_call(tool, args)}",
                flush=True,
            )
        elif kind == "final":
            reason = (event.get("reason") or {}).get("kind", "finished")
            steps = f" ({self.step} steps)" if self.step else ""
            print(f"[{self.stage_name} {self.format_elapsed()}] {reason}{steps}", flush=True)

    def poll_subagents(self, *, final: bool = False) -> None:
        """Incrementally read child DSH sessions, reporting completions and periodic progress."""
        if not self.track_subagents or not self.sessions_dir.exists():
            return

        for path in sorted(self.sessions_dir.rglob("session.v4.jsonl")):
            info = self._children.setdefault(path, _SubagentProgress())
            if info.is_subagent is False:
                continue

            with path.open("rb") as fh:
                fh.seek(info.offset)
                chunk = fh.read()

            if chunk:
                info.offset += len(chunk)
                info.buf += chunk
                while b"\n" in info.buf:
                    raw, info.buf = info.buf.split(b"\n", 1)
                    if not raw.strip():
                        continue
                    ev = json.loads(raw.decode("utf-8", errors="replace"))
                    kind, data = ev.get("type"), ev.get("data") or {}
                    if kind == "session":
                        info.is_subagent = ev.get("origin") == "subagent"
                        if not info.is_subagent:
                            break
                    elif kind == "subagent/descriptor":
                        label = data.get("label", "")
                        info.name = self._subagent_names.get(label) or label[:24] or path.parent.name[:8]
                    elif kind == "turn/start":
                        info.done = info.reported = False
                    elif kind == "step/start":
                        info.step = data.get("step", info.step)
                    elif kind == "tool/call":
                        info.tool = data.get("name", info.tool)
                    elif kind == "turn/end":
                        info.done = True

            if info.is_subagent and info.done and not info.reported:
                info.reported = True
                name = info.name or path.parent.name[:8]
                print(
                    f"[{self.stage_name} {self.format_elapsed()}] ✓ {name} done ({info.step} steps)",
                    flush=True,
                )

        if final:
            return

        now = time.monotonic()
        subagents = [c for c in self._children.values() if c.is_subagent]
        if subagents and now >= self._next_report:
            running = sorted((c for c in subagents if not c.done), key=lambda c: c.name)
            if running:
                done_count = len(subagents) - len(running)
                parts = [
                    f"{c.name}: step {c.step} ({c.tool})" if c.tool else f"{c.name}: step {c.step}" for c in running
                ]
                print(
                    f"[{self.stage_name} {self.format_elapsed()}] ({done_count}/{len(subagents)} done) "
                    f"{' | '.join(parts)}",
                    flush=True,
                )
            self._next_report = now + self.report_interval

    def maybe_poll(self, *, ready: bool) -> None:
        if self.track_subagents and (not ready or time.monotonic() >= self._next_poll):
            self.poll_subagents()
            self._next_poll = time.monotonic() + self.poll_interval


def build_base_patch(stage_dir: Path, effort: str, cfg: ReviewConfig) -> list[dict[str, Any]]:
    """Build the common DSH gateway, model, persistence, and disabled-plugin patch entries."""
    model = os.environ["AI_REVIEW_MODEL"]
    provider = cfg.dsh["provider"]
    gateway = {
        "api": "openai-completions",
        "apiKeyEnv": "AI_REVIEW_KEY",
        "baseURL": os.environ["AI_REVIEW_API"],
        "compat": deepcopy(cfg.dsh["gateway_compat"]),
        "models": [{"id": model, "reasoningEfforts": {"low": "low", "high": "high"}}],
    }
    return [
        {"id": "agent-default-model", "config": {"provider": provider, "model": model, "reasoningEffort": effort}},
        {"id": "llm-pi-ai", "config": {"providers": {provider: gateway}}},
        {"id": "session-persistence-jsonl", "config": {"root": str(stage_dir / "sessions"), "compression": "none"}},
        *({"id": plugin_id, "disabled": True} for plugin_id in cfg.dsh["disabled_plugins"]),
    ]


def run_dsh(
    stage_dir: Path,
    patch: list[dict[str, Any]],
    prompt: str,
    cfg: ReviewConfig,
    *,
    cwd: Path | None = None,
    add_dirs: list[Path] | None = None,
    log_root: Path | None = None,
    track_subagents: bool = False,
) -> None:
    """Execute one DSH session from a complete patch list and prompt, archiving all artifacts."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    dump_json(stage_dir / "patch.yml", patch)
    prompt_path = stage_dir / "prompt.md"
    prompt_path.write_text(prompt)

    command = [
        "dsh",
        "--profile",
        "headless",
        "--patch",
        str(stage_dir / "patch.yml"),
        "--permission-mode",
        "workspace-write",
    ]
    for directory in add_dirs or ():
        command.extend(["--add-dir", str(directory)])
    command.extend(["--json", "-"])

    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(stage_dir),
        "DSH_HOME": str(stage_dir / "dsh"),
        "AI_REVIEW_KEY": os.environ["AI_REVIEW_KEY"],
        "DEEPSEEK_API_KEY": "boot-gate-placeholder",
    }
    events, stderr_log = stage_dir / "events.jsonl", stage_dir / "stderr.log"
    progress = StageProgressLogger(
        stage_dir.name, stage_dir / "sessions", log_root or stage_dir.parent, cfg, track_subagents=track_subagents
    )

    model = os.environ["AI_REVIEW_MODEL"]
    effort = next((p["config"]["reasoningEffort"] for p in patch if p.get("id") == "agent-default-model"), "")
    print(f"::group::Running {stage_dir.name} ({model}, {effort})", flush=True)
    try:
        with prompt_path.open("rb") as stdin, events.open("wb") as stdout_file, stderr_log.open("wb") as stderr:
            proc = subprocess.Popen(
                command, cwd=cwd or stage_dir, env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=stderr
            )
            assert proc.stdout is not None
            fd, buf = proc.stdout.fileno(), b""
            timeout = cfg.subagent_poll_interval if track_subagents else None

            while True:
                ready, _, _ = select.select([fd], [], [], timeout)
                if ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        stdout_file.write(raw + b"\n")
                        stdout_file.flush()
                        progress.handle_line(raw)
                progress.maybe_poll(ready=bool(ready))

            if buf:
                stdout_file.write(buf)
                stdout_file.flush()
                progress.handle_line(buf)
            progress.poll_subagents(final=True)
            proc.stdout.close()
            returncode = proc.wait()
    finally:
        print("::endgroup::", flush=True)

    if returncode:
        print(stderr_log.read_text(), file=sys.stderr, end="")
        raise subprocess.CalledProcessError(returncode, command)

    if not progress.last_line:
        raise RuntimeError(f"{stage_dir.name} emitted no DSH events. See {stderr_log}")

    final = json.loads(progress.last_line)
    if final["type"] != "final":
        raise RuntimeError(f"{stage_dir.name} exited without a final DSH event. See {events}")

    (stage_dir / "answer.txt").write_text(final["text"])
    if final["reason"]["kind"] != "completed":
        raise RuntimeError(f"{stage_dir.name} ended with {final['reason']}")
