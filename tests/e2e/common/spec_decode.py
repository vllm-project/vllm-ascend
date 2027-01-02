"""Shared helpers for speculative-decoding acceptance sampling in nightly and PR tests.

Single-node, internal-DP and external-DP harnesses all need to parse the
speculative configuration from server commands, pick the accuracy benchmark
that owns the acceptance sampling window, and prime the draft counters with a
warmup request. This module keeps those mechanics in one place; deployment
specifics (which command is the decode side, which endpoints expose metrics)
stay in each harness.
"""

import json
import shlex
from collections.abc import Callable
from typing import Any

import requests

SPECULATIVE_CONFIG_FLAGS = ("--speculative-config", "--speculative_config")


def read_spec_decode_counts(
    metrics: list,
    num_speculative_tokens: int,
    counter_type: type[Any],
    vector_type: type[Any],
) -> tuple[int, int, list[int], list[int]]:
    """Sum rounds, accepted tokens, and the accepted and drafted vectors across engines."""
    num_drafts = 0
    num_accepted_tokens = 0
    accepted_per_pos = [0] * num_speculative_tokens
    drafted_per_pos = None
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, counter_type)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, counter_type)
            num_accepted_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, vector_type)
            for pos, count in enumerate(metric.values):
                accepted_per_pos[pos] += count
        elif metric.name == "vllm:spec_decode_num_draft_tokens_per_pos":
            assert isinstance(metric, vector_type)
            if drafted_per_pos is None:
                drafted_per_pos = [0] * num_speculative_tokens
            for pos, count in enumerate(metric.values):
                drafted_per_pos[pos] += count

    if drafted_per_pos is None:
        drafted_per_pos = [num_drafts] * num_speculative_tokens
    return num_drafts, num_accepted_tokens, accepted_per_pos, drafted_per_pos


def split_server_cmd(server_cmd: list[str] | str) -> list[str]:
    """Normalize a server command given as a list or a shell string."""
    if isinstance(server_cmd, str):
        try:
            return shlex.split(server_cmd)
        except ValueError:
            return server_cmd.split()
    return list(server_cmd)


def extract_flag_value(server_cmd: list[str] | str, flag: str) -> str | None:
    """Return the value following `flag` in a server command, or None."""
    cmd_list = split_server_cmd(server_cmd)
    try:
        idx = cmd_list.index(flag)
        return cmd_list[idx + 1]
    except (ValueError, IndexError):
        return None


def parse_json_flag(server_cmd: list[str] | str, flag: str) -> dict[str, Any]:
    """Extract and JSON-parse the value following `flag` in a server command."""
    val = extract_flag_value(server_cmd, flag)
    if not val:
        return {}
    try:
        return json.loads(val)
    except (json.JSONDecodeError, ValueError):
        return {}


def get_speculative_config(server_cmd: list[str] | str) -> dict[str, Any]:
    """Parse the speculative config using either supported flag spelling."""
    for flag in SPECULATIVE_CONFIG_FLAGS:
        spec_config = parse_json_flag(server_cmd, flag)
        if spec_config:
            return spec_config
    return {}


def get_speculative_num_tokens(server_cmd: list[str] | str, default: int = 1) -> int:
    """Return the draft position count derived from the (decode-side) command."""
    spec_config = get_speculative_config(server_cmd)
    return int(spec_config.get("num_speculative_tokens", default))


def select_acceptance_case(
    cases: list[tuple[str, dict[str, Any]]],
    requested: str | None,
) -> int | None:
    """Return the index of the accuracy benchmark that owns the acceptance window.

    ``cases`` is a list of ``(name, case_config)`` pairs in execution order. An
    explicit ``requested`` name must reference an accuracy case. Without one,
    the sole accuracy case is auto-selected only when no performance case is
    configured; otherwise None is returned and the caller keeps the legacy
    whole-session sampling window.
    """
    if requested:
        for index, (name, case_config) in enumerate(cases):
            if name == requested:
                if case_config.get("case_type") != "accuracy":
                    raise ValueError(f"acceptance_rate.benchmark {requested!r} must reference an accuracy benchmark")
                return index
        names = [name for name, _ in cases]
        raise ValueError(f"acceptance_rate.benchmark {requested!r} is not configured in benchmarks: {names}")

    accuracy_indices = [
        index for index, (_, case_config) in enumerate(cases) if case_config.get("case_type") == "accuracy"
    ]
    performance_indices = [
        index for index, (_, case_config) in enumerate(cases) if case_config.get("case_type") == "performance"
    ]
    if len(accuracy_indices) == 1 and not performance_indices:
        return accuracy_indices[0]
    return None


def make_chat_warmup_fn(chat_url: str, model: str) -> Callable[[], None]:
    """Build a warmup request that initializes spec-decode counters before sampling."""

    def warmup_fn() -> None:
        requests.post(
            chat_url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hello!"}],
                "max_tokens": 16,
            },
            timeout=120,
        )

    return warmup_fn
