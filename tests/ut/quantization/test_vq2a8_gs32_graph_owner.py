# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GS32 full-graph owner lifecycle on CPU; graph submission alone is emulated."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[3]


def _method_ast(relative_path, class_name, method_name):
    module = ast.parse((REPO / relative_path).read_text(encoding="utf-8"))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


@pytest.fixture
def full_graph_probe():
    path = REPO / "tests/e2e/nightly/test_vq2a8_gs32_full_graph.py"
    spec = importlib.util.spec_from_file_location("gs32_full_graph_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gs32_full_graph_probe_uses_named_rpc_and_public_decode_graph(full_graph_probe):
    probe = full_graph_probe
    state = {"captures": 1, "replays": 3, "validity_owners": 43}
    llm = NS(collective_rpc=Mock(return_value=[state]))
    assert probe.graph_state(llm) == state
    llm.collective_rpc.assert_called_once_with("vq2a8_gs32_full_graph_state")
    options = probe.runner_options("full_graph")
    assert options["enforce_eager"] is False
    assert options["max_num_seqs"] == 1
    assert options["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert options["compilation_config"]["cudagraph_capture_sizes"] == [1]
    assert options["compilation_config"]["cudagraph_num_of_warmups"] >= 1
    assert not options["enforce_eager"]
    assert probe.runner_options("fused")["enforce_eager"] is True


@pytest.mark.parametrize("failure", ["no_graph", "recapture", "missing_replay", "missing_owner"])
def test_gs32_full_graph_probe_rejects_partial_or_fake_graph_acceptance(full_graph_probe, failure):
    probe = full_graph_probe
    previous, current = [
        {
            "captures": 1,
            "replays": replays,
            "validity_owners": 43,
            "decode": {"captures": 1, "replays": replays},
            "decode_buckets": {"1": {"captures": 1, "replays": replays}},
        }
        for replays in (3, 6)
    ]
    probe.check_graph_progress("full_graph", previous, current, 43)
    if failure == "no_graph":
        current["captures"] = 0
    elif failure == "recapture":
        current["captures"] = 2
    elif failure == "missing_replay":
        current["replays"] = 5
        current["decode"]["replays"] = 5
        current["decode_buckets"]["1"]["replays"] = 5
    else:
        current["validity_owners"] = 42
    with pytest.raises(AssertionError):
        probe.check_graph_progress("full_graph", previous, current, 43)


@pytest.mark.parametrize("failure", ["token", "logprob", "nonfinite", "top_set"])
def test_gs32_full_graph_probe_rejects_changed_generation(full_graph_probe, failure):
    probe = full_graph_probe
    expected = {"prompt_token_ids": [1] * 32, "token_ids": [2] * 4, "logprobs": [{"2": -0.1} for _ in range(4)]}
    actual = {"prompt_token_ids": [1] * 32, "token_ids": [2] * 4, "logprobs": [{"2": -0.1} for _ in range(4)]}
    probe.compare_requests(actual, expected)
    if failure == "token":
        actual["token_ids"][0] = 3
    elif failure == "logprob":
        actual["logprobs"][0]["2"] = -0.2
    elif failure == "nonfinite":
        actual["logprobs"][0]["2"] = float("nan")
    else:
        actual["logprobs"][0]["3"] = -1.0
    with pytest.raises(AssertionError):
        probe.compare_requests(actual, expected)
