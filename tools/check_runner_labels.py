#!/usr/bin/env python3
"""Fail when configured runner labels are missing from .github/actionlint.yaml."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ACTIONLINT_PATH = ROOT / ".github" / "actionlint.yaml"
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
CONFIGS_DIR = WORKFLOWS_DIR / "configs"

sys.path.insert(0, str(WORKFLOWS_DIR / "scripts"))
from runner_labels import load_runner_config, runner_pool_labels  # noqa: E402


def collect_yaml_fields(path: Path, field_names: tuple[str, ...]) -> set[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    found: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in field_names:
                    if isinstance(value, str):
                        found.add(value)
                    elif isinstance(value, list):
                        found.update(item for item in value if isinstance(item, str))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    return found


def collect_runner_labels() -> dict[str, set[str]]:
    sources = {
        "nightly_config.yaml": collect_yaml_fields(CONFIGS_DIR / "nightly_config.yaml", ("os", "runner")),
        "weekly_config.yaml": collect_yaml_fields(CONFIGS_DIR / "weekly_config.yaml", ("os", "runner")),
        "test_config.yaml": collect_yaml_fields(CONFIGS_DIR / "test_config.yaml", ("runner_label",)),
    }
    sources["runner_label.json"] = set(load_runner_config())
    csrc_data = json.loads((CONFIGS_DIR / "csrc_cache_targets.json").read_text(encoding="utf-8"))
    sources["csrc_cache_targets.json"] = {
        target["runner"]
        for target in csrc_data.values()
        if isinstance(target, dict) and isinstance(target.get("runner"), str)
    }
    return sources


def main() -> int:
    try:
        allowed = runner_pool_labels(yaml.safe_load(ACTIONLINT_PATH.read_text()), ACTIONLINT_PATH)
        sources = collect_runner_labels()
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1

    errors = []
    for source, labels in sources.items():
        unknown = sorted(labels - allowed)
        if unknown:
            errors.append(f"{source}: {', '.join(unknown)}")
    if errors:
        print("Runner label(s) missing from .github/actionlint.yaml:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
