# SPDX-License-Identifier: Apache-2.0
"""Record installed software versions during an image build."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import regex as re

CONTEXT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = Path("/usr/share/vllm-ascend/build-info.json")
NOT_INSTALLED = 3
PROBE_TIMEOUT_SECONDS = 30


def select_commands(rules: dict, dockerfile: str) -> dict[str, list[str]]:
    """Apply general first, followed by matching regexes in declaration order."""
    commands: dict[str, list[str]] = {}
    groups = [rules["general"]]
    groups.extend(
        entries for pattern, entries in rules.items() if pattern != "general" and re.search(pattern, dockerfile)
    )
    for entries in groups:
        for entry in entries:
            commands[entry["key"]] = entry["argv"]
    return commands


def run_probe(command: list[str]) -> dict[str, str]:
    try:
        result = subprocess.run(
            command,
            cwd=CONTEXT_DIR,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"status": "unknown"}
    if result.returncode == NOT_INSTALLED:
        return {"status": "not_installed"}
    value = result.stdout.strip()
    if result.returncode or not value:
        return {"status": "unknown"}
    return {"status": "found", "value": value}


def collect(dockerfile: str) -> None:
    rules = json.loads((CONTEXT_DIR / "commands.json").read_text(encoding="utf-8"))
    selected = select_commands(rules, dockerfile)
    components = {key: run_probe(command) for key, command in selected.items()}
    snapshot = {
        "schema_version": 1,
        "build": {"dockerfile": dockerfile},
        "architecture": platform.machine(),
        "components": components,
    }
    snapshot_json = json.dumps(snapshot, indent=2, ensure_ascii=False)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(snapshot_json + "\n", encoding="utf-8")
    OUTPUT_PATH.chmod(0o644)
    print(snapshot_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("dockerfile")
    args = parser.parse_args()
    collect(args.dockerfile)


if __name__ == "__main__":
    main()
