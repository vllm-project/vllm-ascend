# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Resolve runner pool names and scheduling labels for CI jobs."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path


def runner_pool_labels(actionlint: dict, source: Path) -> set[str]:
    """Keep scheduling labels out of the hardware allowlist."""
    section = actionlint.get("self-hosted-runner") if isinstance(actionlint, dict) else None
    labels = section.get("labels") if isinstance(section, dict) else None
    if not isinstance(labels, list) or not labels:
        raise ValueError(f"{source} must define self-hosted-runner.labels as a non-empty list")
    pools = set()
    for label in labels:
        if not isinstance(label, str) or not label or label.strip() != label:
            raise ValueError(f"Invalid runner label {label!r} in {source}")
        if not label.startswith("prior="):
            pools.add(label)
    return pools


@cache
def load_runner_config() -> dict[str, dict]:
    """Use the registry from the workflow checkout, never the PR test tree."""
    path = Path(__file__).resolve().parent.parent / "configs" / "runner_label.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_runner_labels(runner: str) -> list[str]:
    """Keep the pool first and set an explicit priority for every registered NPU pool."""
    pool = load_runner_config().get(runner)
    if pool is not None and pool["chip"] != "cpu":
        return [runner, "prior=5"]
    return [runner]


def _matrix_runner(path: str, entry: dict) -> str:
    """Multi-node jobs schedule a controller independently of the LWS worker pool."""
    if path == "a2.multi_node.test_config":
        return "linux-aarch64-a2b3-0" if entry.get("run-on-recipe") is True else "linux-cpu-8"
    if path in {"a3.multi_node.test_config", "a3.double_node.test_config"}:
        return "linux-aarch64-a3-800t-0"
    if path == "a5.multi_node.test_config":
        return "linux-a5-0"
    return entry["os"]


def label_matrices(lines: Iterable[str], sections: dict[str, str]) -> Iterator[str]:
    """Apply the workflow's scheduling policy after the target branch has validated its matrix."""
    for line in lines:
        name, payload = line.split("=", 1)
        entries = json.loads(payload)
        for entry in entries:
            entry["runs_on"] = build_runner_labels(_matrix_runner(sections[name], entry))
        yield f"{name}={json.dumps(entries, separators=(',', ':'))}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runner", help="Hardware label selected by a manual workflow")
    source.add_argument("--matrix", type=Path, help="Output file from resolve_nightly_tests.py")
    args = parser.parse_args()
    if args.matrix is None:
        print(json.dumps(build_runner_labels(args.runner)))
    else:
        with args.matrix.open(encoding="utf-8") as lines:
            for output in label_matrices(lines, json.loads(os.environ["MATRIX_OUTPUTS"])):
                print(output)


if __name__ == "__main__":
    main()
