# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import run_triton_memcheck
from tools.run_triton_memcheck import adapt_legacy_header, assess_result

RUNNER = Path(__file__).resolve().parents[3] / "tools/run_triton_memcheck.py"
COMPLETE = (
    "[mssanitizer] Start memcheck sanitizer on kernel copy\n"
    "[mssanitizer] Sanitizer finished on kernel copy. No error detected.\n"
)


@pytest.mark.parametrize(
    "tool_code,child_code,log,output",
    [
        (0, 1, COMPLETE, ""),
        (0, None, COMPLETE, ""),
        (1, 0, COMPLETE, ""),
        (0, 0, "", ""),
        (0, 0, COMPLETE.splitlines()[0], ""),
        (0, 0, COMPLETE + "====== ERROR: illegal read of size 40", ""),
        (0, 0, COMPLETE + "====== WARNING: out of bounds when writing data", ""),
        (0, 0, COMPLETE + "[mssanitizer] Warning:unrecognized diagnostic", ""),
        (0, 0, COMPLETE + "record buffer overflow", ""),
        (0, 0, COMPLETE, "target exited abnormally"),
        (0, 0, COMPLETE, "====== ERROR: illegal read of size 40"),
    ],
)
def test_reject_incomplete_or_failed_checks(tool_code, child_code, log, output):
    assert assess_result(tool_code, child_code, log, output)["status"] == "failed"


def test_register_warnings_remain_visible():
    log = COMPLETE + "[mssanitizer] Warning:Register VECTOR_MASK_0 was not reset to default in block aiv(0)"
    result = assess_result(0, 0, log, "")
    assert result["status"] == "passed_with_warnings"
    assert result["vector_mask_warnings"] == 1
    assert assess_result(0, 0, COMPLETE, "")["status"] == "passed"
    assert assess_result(0, 0, COMPLETE, log.splitlines()[-1])["status"] == "passed_with_warnings"


def test_legacy_adapter_rejects_unverified_tool_build(tmp_path, monkeypatch):
    monkeypatch.delenv("TRITON_DEVICE_PRINT", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(RUNNER),
            "--legacy-host-args",
            "--kernel-name",
            "copy",
            "--output-dir",
            str(tmp_path / "output"),
            "--",
            "target.py",
        ],
    )
    monkeypatch.setattr(run_triton_memcheck.shutil, "which", lambda _: "mssanitizer")
    monkeypatch.setattr(
        run_triton_memcheck.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="mssanitizer 26.2.0 (different-build)"),
    )
    with pytest.raises(SystemExit) as exc:
        run_triton_memcheck.main()
    assert exc.value.code == 2
    assert not (tmp_path / "output").exists()


def test_legacy_adapter_rejects_missing_reserved_pointer(tmp_path, monkeypatch):
    driver = tmp_path / "driver.py"
    driver.write_text("# no reserved sanitizer argument")
    monkeypatch.setenv("TRITON_ENABLE_SANITIZER", "1")
    monkeypatch.delenv("TRITON_DEVICE_PRINT", raising=False)
    monkeypatch.setattr(run_triton_memcheck.importlib, "import_module", lambda _: SimpleNamespace(__file__=str(driver)))
    with pytest.raises(RuntimeError, match="expected reserved final DTData"):
        run_triton_memcheck.enable_legacy_host_args()


@pytest.mark.parametrize("header", ["different ABI", "args, arg_size, nullptr, 0);" * 2])
def test_reject_unknown_launch_header(header):
    with pytest.raises(RuntimeError, match="Unsupported Triton"):
        adapt_legacy_header(header)


def test_reserved_pointer_is_replaced_only_once():
    original = "aclrtLaunchKernelWithHostArgs(args, arg_size, nullptr, 0);"
    adapted = adapt_legacy_header(original)
    assert adapted == "aclrtLaunchKernelWithHostArgs(args, arg_size - sizeof(void*), nullptr, 0);"
    with pytest.raises(RuntimeError):
        adapt_legacy_header(adapted)


@pytest.mark.parametrize("target_code,expected_exit", [(0, 0), (3, 1)])
def test_cli_checks_target_even_when_checker_returns_zero(tmp_path, target_code, expected_exit):
    # Reproduce the checker's misleading zero status using a real child process.
    checker = tmp_path / "mssanitizer"
    checker.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, subprocess, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('mssanitizer test build')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path(sys.argv[sys.argv.index('--log-file') + 1]).write_text({COMPLETE!r})\n"
        "subprocess.run(sys.argv[sys.argv.index('--') + 1:], check=False)\n"
        "sys.exit(0)\n"
    )
    checker.chmod(0o755)
    target = tmp_path / "target.py"
    target.write_text(
        "import os, pathlib, random, sys\n"
        "assert os.environ['ASCEND_RT_VISIBLE_DEVICES'] == '0'\n"
        "assert os.environ['PYTORCH_NO_NPU_MEMORY_CACHING'] == '1'\n"
        "assert os.environ['TRITON_ENABLE_SANITIZER'] == '1'\n"
        "assert not pathlib.Path(os.environ['TRITON_CACHE_DIR']).exists()\n"
        f"sys.exit({target_code})\n"
    )
    output = tmp_path / "results"
    environment = os.environ.copy()
    environment["PATH"] = str(tmp_path) + os.pathsep + environment["PATH"]
    environment.pop("TRITON_DEVICE_PRINT", None)
    command = [sys.executable, str(RUNNER), "--kernel-name", "copy", "--output-dir", str(output), "--", str(target)]
    result = subprocess.run(command, env=environment, capture_output=True, text=True)
    assert result.returncode == expected_exit, result.stderr + result.stdout
    summary = json.loads((output / "summary.json").read_text())
    assert summary["target_exit_code"] == target_code
    assert summary["tool_exit_code"] == 0
    # Reusing records/cache from an earlier invocation must never yield a pass.
    repeated = subprocess.run(command, env=environment, capture_output=True, text=True)
    assert repeated.returncode != 0


@pytest.mark.parametrize(
    "body,expected", [("raise RuntimeError('failed')", 1), ("raise SystemExit(4)", 4), ("pass", 0)]
)
def test_child_records_completion(tmp_path, body, expected):
    target = tmp_path / "target.py"
    target.write_text(body)
    status = tmp_path / "status.json"
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--child-status", str(status), "--", str(target)], capture_output=True, text=True
    )
    assert result.returncode == expected
    assert json.loads(status.read_text())["exit_code"] == expected
