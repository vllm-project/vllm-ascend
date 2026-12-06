# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a Python Triton test under memcheck and validate both process and logs."""

import argparse
import importlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import regex as re

LEGACY_BUILD = "ec8b9896111f569580115f7b435774f31cb3acff"
LAUNCH_ARGUMENTS = "args, arg_size, nullptr, 0);"
REGISTER_WARNING = re.compile(r"\[mssanitizer\] Warning:Register VECTOR_MASK_[01] was not reset to default")


def adapt_legacy_header(source: str) -> str:
    """Let the old checker append memInfo into the reserved final pointer slot."""
    if source.count(LAUNCH_ARGUMENTS) != 1:
        raise RuntimeError("Unsupported Triton launch header; refusing to change argument size")
    return source.replace(LAUNCH_ARGUMENTS, "args, arg_size - sizeof(void*), nullptr, 0);")


def enable_legacy_host_args() -> None:
    # Import only in the instrumented child, after its environment is configured.
    if os.environ.get("TRITON_ENABLE_SANITIZER") != "1":
        raise RuntimeError("The host-argument workaround requires sanitizer instrumentation")
    if os.environ.get("TRITON_DEVICE_PRINT", "0").lower() not in ("0", "false"):
        raise RuntimeError("Device printing cannot share the sanitizer argument slot")
    driver = importlib.import_module("triton.backends.ascend.driver")
    driver_source = Path(driver.__file__).read_text()
    expected = "{'void* DTData __attribute__((aligned(8)));'}"
    if expected not in driver_source or "', static_cast<void*>(nullptr)'" not in driver_source:
        raise RuntimeError("Triton does not have the expected reserved final DTData slot")
    original = driver.generate_npu_header_src
    adapt_legacy_header(original())  # Fail before compiling/launching a kernel.
    driver.generate_npu_header_src = lambda: adapt_legacy_header(original())


def run_child(target: list[str], status_path: Path, legacy: bool) -> int:
    code = 1
    try:
        # tools/bisect must not shadow the standard-library module during imports.
        tools_directory = Path(__file__).resolve().parent
        sys.path[:] = [path for path in sys.path if Path(path).resolve() != tools_directory]
        sys.path.insert(0, str(Path.cwd()))
        if legacy:
            enable_legacy_host_args()
        if not target:
            raise ValueError("A Python script or -m module is required")
        if target[0] == "-m":
            if len(target) < 2:
                raise ValueError("Missing module after -m")
            sys.argv = target[1:]
            runpy.run_module(target[1], run_name="__main__", alter_sys=True)
        else:
            sys.argv = target
            target_directory = Path(target[0]).resolve().parent
            if target_directory != tools_directory:
                sys.path.insert(0, str(target_directory))
            runpy.run_path(target[0], run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        traceback.print_exc()
    try:
        torch = sys.modules.get("torch")
        if torch is not None and hasattr(torch, "npu") and torch.npu.is_initialized():
            torch.npu.synchronize()
    except BaseException:
        traceback.print_exc()
        code = 1
    status_path.write_text(json.dumps({"exit_code": code}))
    return code


def assess_result(tool_code: int, child_code: int | None, log: str, output: str) -> dict:
    started = log.count("Start memcheck sanitizer on kernel")
    finished = log.count("Sanitizer finished on kernel")
    reasons = []
    if tool_code != 0:
        reasons.append(f"mssanitizer exited with {tool_code}")
    if child_code != 0:
        reasons.append(f"target did not complete successfully (exit_code={child_code})")
    if started == 0 or finished != started:
        reasons.append(f"incomplete kernel checks: {started} started, {finished} finished")
    diagnostics = (
        log + "\n" + "\n".join(line for line in output.splitlines() if line.startswith(("[mssanitizer]", "======")))
    )
    register_warnings = len(REGISTER_WARNING.findall(diagnostics))
    for line in diagnostics.splitlines():
        if (
            re.search(r"\b(ERROR|WARNING|Warning)\b", line)
            and not REGISTER_WARNING.search(line)
            or re.search(
                r"(?:record|cache|buffer).*(?:overflow|full|truncate|truncation|discard|insufficient)", line, re.I
            )
        ):
            reasons.append(line)
    if re.search(r"exited abnormally|Traceback \(most recent call last\)|error code is 507035", output):
        reasons.append("target output contains an abnormal-exit diagnostic")
    return {
        "status": "failed" if reasons else ("passed_with_warnings" if register_warnings else "passed"),
        "kernels_started": started,
        "kernels_finished": finished,
        "vector_mask_warnings": register_warnings,
        "failures": list(dict.fromkeys(reasons)),
        "target_exit_code": child_code,
        "tool_exit_code": tool_code,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Physical device ID, not npu-smi card ID")
    parser.add_argument("--kernel-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-size", type=int, default=16, help="Checker record MB per block")
    parser.add_argument("--legacy-host-args", action="store_true", help="Adapt the affected 26.2.0 build only")
    parser.add_argument("--child-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("target", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    target = args.target[1:] if args.target[:1] == ["--"] else args.target
    if args.child_status:
        return run_child(target, args.child_status, args.legacy_host_args)
    if not args.kernel_name or not args.output_dir or not target:
        parser.error("--kernel-name, --output-dir and a Python target after -- are required")
    if args.device < 0 or not 1 <= args.cache_size <= 8192:
        parser.error("device must be nonnegative and cache-size must be in [1, 8192]")
    if os.environ.get("TRITON_DEVICE_PRINT", "0").lower() not in ("0", "false"):
        parser.error("device print and sanitizer cannot share the final argument slot")
    checker = shutil.which("mssanitizer")
    if checker is None:
        parser.error("mssanitizer is not on PATH")
    version = subprocess.run([checker, "--version"], capture_output=True, text=True, check=True).stdout
    if args.legacy_host_args and not re.search(r"mssanitizer 26\.2\.0 \(" + LEGACY_BUILD + r"\)", version):
        parser.error("legacy-host-args is restricted to the verified mssanitizer 26.2.0 build")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False, mode=0o750)
    status_path = directory / "target_status.json"
    log_path = directory / "memcheck.log"
    output_path = directory / "target.log"
    environment = os.environ.copy()
    environment.update(
        {
            "ASCEND_RT_VISIBLE_DEVICES": str(args.device),
            "TRITON_ENABLE_SANITIZER": "1",
            "TRITON_DISABLE_LINE_INFO": "0",
            "TRITON_CACHE_DIR": str(directory / "triton_cache"),
            "PYTORCH_NO_NPU_MEMORY_CACHING": "1",
        }
    )
    command = [
        checker,
        "--tool",
        "memcheck",
        "--cache-size",
        str(args.cache_size),
        "--kernel-name",
        args.kernel_name,
        "--log-file",
        str(log_path),
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        "--child-status",
        str(status_path),
    ]
    if args.legacy_host_args:
        command.append("--legacy-host-args")
    command.extend(["--", *target])
    with output_path.open("w") as output_file:
        result = subprocess.run(command, env=environment, stdout=output_file, stderr=subprocess.STDOUT)
    child_code = json.loads(status_path.read_text())["exit_code"] if status_path.exists() else None
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    summary = assess_result(result.returncode, child_code, log, output_path.read_text(errors="replace"))
    summary.update(
        {
            "device": args.device,
            "kernel_name": args.kernel_name,
            "legacy_host_args": args.legacy_host_args,
            "checker_version": version.strip(),
        }
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Full diagnostics: {directory}")
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
