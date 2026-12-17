# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen3.5 DCP comparison for #13746.

Set QWEN35_DCP_MODELS to a local directory containing Qwen3.5-0.8B.
The default probe uses four NPUs. Set QWEN35_DCP_CARDS=8 for the full
matrix, which also requires Qwen3.5-35B-A3B. Run from the repository root:

    python -m pytest -sv tests/e2e/nightly/feature -k qwen3_5_dcp

The regression checks DCP 1 generation and the specific expected startup
rejections. Set QWEN35_DCP_REQUIRE_GENERATION=1 to require matching tokens
on eligible layouts when testing a backend that supports GQA DCP.
Use the printed summary path to inspect the per-launch JSON and logs.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parents[2] / "common" / "qwen3_5_dcp.py"
MATRIX = ["--cards", "8", "--tp", "4", "8", "--with-mtp"]


def test_qwen3_5_dcp_plan():
    """Each probe needs a matching baseline and the requested input and sampling coverage."""
    plan = json.loads(subprocess.check_output([sys.executable, str(DRIVER), *MATRIX]))
    jobs = {(j["model"], j["tp"], j["mtp"], j["dcp"]) for j in plan["planned"]}
    expected = {
        (model, tp, mtp, dcp)
        for model in ("dense", "moe")
        for tp in (4, 8)
        for mtp in (False, True)
        for dcp in (1, 2, 4, 8)
        if tp % dcp == 0
    }
    assert jobs == expected and len(plan["planned"]) == len(expected)
    assert plan["mode"] == "regression" and plan["passed"] is None
    assert {(j["tp"], j["dcp"]) for j in plan["planned"] if j["probe"] == "topology"} == {(4, 4), (8, 8)}
    assert not plan["unplanned_dcp"] and not plan["results"]
    assert set(plan["case_keys"]) == {
        f"{prompt}/{length}/{mode}"
        for prompt in ("en", "zh", "code")
        for length in ("short", 4096, 16384, 65536)
        for mode in ("greedy", "sample")
    }


def test_qwen3_5_dcp_runtime(tmp_path):
    root = os.environ.get("QWEN35_DCP_MODELS")
    if not root:
        pytest.skip("Set QWEN35_DCP_MODELS to run the multi-NPU comparison with local model snapshots")
    cards = os.environ.get("QWEN35_DCP_CARDS", "4")
    if cards == "4":
        options = ["--cards", "4", "--tp", "4", "--dcp", "2", "--lengths", "4096"]
    elif cards == "8":
        options = [*MATRIX, "--moe", str(Path(root) / "Qwen3.5-35B-A3B")]
    else:
        pytest.fail("QWEN35_DCP_CARDS must be 4 or 8")
    strict = os.environ.get("QWEN35_DCP_REQUIRE_GENERATION", "0")
    if strict == "1":
        options.append("--require-generation")
    elif strict != "0":
        pytest.fail("QWEN35_DCP_REQUIRE_GENERATION must be 0 or 1")

    out = tmp_path / "qwen3_5_dcp"
    summary = out / "summary.json"
    print(f"DCP evidence: {summary}", flush=True)
    cmd = [sys.executable, str(DRIVER), "--run", "--dense", str(Path(root) / "Qwen3.5-0.8B"), "--out", str(out)]
    result = subprocess.run([*cmd, *options], check=False)
    assert summary.is_file(), f"Driver exited with {result.returncode} before writing {summary}"
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert len(report["results"]) == len(report["planned"]) > 0
    assert report["mode"] == ("generation" if strict == "1" else "regression")
    assert result.returncode == 0 and report["passed"] is True, [
        (r["model"], r["tp"], r["dcp"], r["mtp"], r["expected_status"], r["status"])
        for r in report["results"]
        if not r["passed"]
    ]
