#!/usr/bin/env python3
"""Thin CLI entrypoint for AI review: lazily dispatches to auth, pipeline, validation, or redaction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def redact_artifact(directory: Path, key: bytes) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("authorize", help="Authorize event, run lightweight commands, or queue review")
    phases.add_parser("review", help="Run one AI review round and publish results")
    phases.add_parser("validate", help="Validate a stage deliverable file").add_argument("file", type=Path)
    phases.add_parser("redact-artifact", help="Mask the gateway key before upload").add_argument("directory", type=Path)

    args = parser.parse_args()

    if args.phase == "validate":
        from validation import validate_file

        try:
            validate_file(args.file)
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
        from auth import authorize

        request = authorize(repo, event, workspace)
        if request:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
                print("request=" + json.dumps(request.to_dict()), file=stream)
        return

    from pipeline import run_review

    output = (
        Path(os.environ["RUNNER_TEMP"])
        / "ai-review"
        / f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    )
    output.mkdir(parents=True, exist_ok=True)
    run_review(repo, json.loads(os.environ["AI_REVIEW_REQUEST"]), event, workspace, output)


if __name__ == "__main__":
    main()
