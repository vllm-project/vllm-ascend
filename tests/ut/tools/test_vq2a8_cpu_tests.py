# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU acceptance selection and process isolation; no tensor math is simulated."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENTRYPOINT = REPO_ROOT / "tools/run_vq2a8_cpu_tests.py"


@pytest.fixture
def driver():
    spec = importlib.util.spec_from_file_location("vq2a8_cpu_test_driver", ENTRYPOINT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suites_include_core_tools_and_independent_kernel_host_tests(driver):
    contracts = driver.select_tests(REPO_ROOT, "contracts")
    assert REPO_ROOT / "tests/ut/quantization/test_vq2a8_gs32_staged.py" in contracts
    assert REPO_ROOT / "tests/ut/quantization/test_vq2a8_gs32_reference_backend.py" in contracts
    tools = driver.select_tests(REPO_ROOT, "tools")
    for name in (
        "test_evalscope_accuracy_runner.py",
        "test_evalscope_accuracy_summary.py",
        "test_evalscope_dataset_prepare.py",
        "test_repack_vq2a8_non_routed.py",
        "test_repack_vq2a8_dspark.py",
        "test_convert_vq2_mixed_gs32_v3.py",
        "test_inspect_vq2a8_checkpoint.py",
        "test_vq2a8_long_context_throughput.py",
        "test_vq2a8_benchmark_metrics.py",
        "test_vq2a8_throughput_benchmark.py",
        "test_vq2a8_cpu_tests.py",
    ):
        assert REPO_ROOT / "tests/ut/tools" / name in tools
    kernel = driver.select_tests(REPO_ROOT, "kernel-host")
    assert {path.name for path in kernel} >= {
        "test_framework_contract.py",
    }
    assert not set(contracts) & set(tools)
    assert not set(kernel) & set(contracts + tools)


def test_default_preserves_contracts_and_forwards_pytest_arguments(driver, monkeypatch):
    calls = []
    before = dict(sys.modules)

    def run(command, **options):
        calls.append((command, options))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", run)
    assert driver.main(["-k", "rounding", "--collect-only"]) == 0
    assert len(calls) == 1
    command, options = calls[0]
    assert command[command.index("--run-suite") + 1] == "contracts"
    assert command[-3:] == ["-k", "rounding", "--collect-only"]
    assert options == {"cwd": REPO_ROOT, "check": False}
    assert all(sys.modules.get(name) is value for name, value in before.items())


def test_all_runs_distinct_children_and_stops_at_failed_suite(driver, monkeypatch):
    selected = []

    def run(command, **options):
        suite = command[command.index("--run-suite") + 1]
        selected.append(suite)
        return SimpleNamespace(returncode=3 if suite == "tools" else 0)

    monkeypatch.setattr(driver.subprocess, "run", run)
    assert driver.main(["--suite", "all"]) == 3
    assert selected == ["contracts", "tools"]


def test_dry_run_never_imports_torch_or_launches_children(driver, monkeypatch, capsys):
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **k: pytest.fail("dry-run launched a child"))
    before = sys.modules.get("torch")
    assert driver.main(["--suite", "all", "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [stage["suite"] for stage in report["stages"]] == list(driver.SUITES)
    assert sys.modules.get("torch") is before
    assert "no NPU" in report["scope"]


def test_empty_selection_fails_before_running_any_suite(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **k: pytest.fail("empty suite launched a child"))
    with pytest.raises(SystemExit) as failure:
        driver.main(["--repo", str(tmp_path), "--suite", "tools"])
    assert failure.value.code == 2


def test_real_child_processes_isolate_namespace_packages_between_suites(tmp_path):
    repository = tmp_path / "isolated checkout"
    (repository / "vllm_ascend").mkdir(parents=True)
    (repository / "vllm_ascend/__init__.py").write_text("REAL_PACKAGE = True\n", encoding="utf-8")
    # This stub only permits exercising orchestration in an environment without
    # PyTorch. The three synthetic tests contain no tensors or numerical checks.
    (repository / "torch.py").write_text(
        "__version__ = 'orchestration-fixture'\n"
        "def set_num_threads(value): pass\n"
        "def set_num_interop_threads(value): pass\n",
        encoding="utf-8",
    )
    for suite, directory, assertion in (
        (
            "contracts",
            "tests/ut/quantization",
            "import vllm_ascend\n    assert not hasattr(vllm_ascend, 'REAL_PACKAGE')",
        ),
        (
            "tools",
            "tests/ut/tools",
            "assert 'vllm_ascend' not in sys.modules\n    import vllm_ascend\n"
            "    assert vllm_ascend.REAL_PACKAGE\n    assert 'torch' not in sys.modules",
        ),
        (
            "kernel-host",
            "csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/tests",
            "assert 'vllm_ascend' not in sys.modules\n    assert 'torch' not in sys.modules",
        ),
    ):
        test_root = repository / directory
        test_root.mkdir(parents=True)
        output = repository / f"{suite}.pid"
        (test_root / "test_vq2a8_isolation.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            f"def test_isolation():\n    {assertion}\n"
            f"    Path({str(output)!r}).write_text(str(os.getpid()))\n",
            encoding="utf-8",
        )
    result = subprocess.run(
        [sys.executable, str(ENTRYPOINT), "--repo", str(repository), "--suite", "all"],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "", "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    pids = {int(path.read_text()) for path in repository.glob("*.pid")}
    assert len(pids) == 3 and os.getpid() not in pids
