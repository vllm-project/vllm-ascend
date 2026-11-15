#!/usr/bin/env python3
"""Generate independent cases, launch the dynamic ACLNN harness and verify BF16."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
INPUT_FILES = (
    "input_x.bin",
    "input_x_scale.bin",
    "input_gate_up_weight.bin",
    "input_gate_up_weight_aux.bin",
    "input_gate_up_norm_scale.bin",
    "input_down_weight.bin",
    "input_down_weight_aux.bin",
    "input_down_norm_scale.bin",
    "input_group_list.bin",
    "input_is_gate_up_weight_w4.bin",
    "input_is_down_weight_w4.bin",
)
GOLDEN_FILES = (
    "golden_output.bin",
    "golden_output_fp32.bin",
    "golden_gate_up_bf16.bin",
    "golden_hidden_fp8.bin",
    "golden_hidden_scale.bin",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def filename(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{label}: requires a simple name without directory components")
    return value


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}: requires an integer >= {minimum}")
    return value


def validate_variant(value, label):
    if type(value) is not int or value not in (0, 1, 2):
        raise ValueError(f"{label}: requires integer SwiGLU variant 0, 1 or 2")
    return value


def validate_case(case):
    filename(case["name"], "case name")
    if "swiglu_variant" in case:
        validate_variant(case["swiglu_variant"], f"{case['name']}: swiglu_variant")
    for key, multiple in (("k", 64), ("n", 128), ("d", 32)):
        if integer(case[key], key, 1) % multiple:
            raise ValueError(f"{case['name']}: {key} must be divisible by {multiple}")
    groups = case["group_list"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 256:
        raise ValueError("group_list requires 1..256 expert counts")
    for value in groups:
        integer(value, "M_i")
    if not sum(groups):
        raise ValueError("sum(group_list) must be positive")
    routes = []
    for key in ("gate_up_w4", "down_w4"):
        values = case[key]
        if not isinstance(values, list) or len(values) != len(groups):
            raise ValueError(f"{key}: requires one 0/1 entry per expert")
        if any(type(v) is not int or v not in (0, 1) for v in values):
            raise ValueError(f"{key}: entries must be integer 0 or 1")
        routes.append(values)
    if any(gu == 1 and down == 0 for gu, down in zip(*routes)):
        raise ValueError(f"{case['name']}: W4+W2 is unsupported")
    integer(case.get("seed", 1234), "seed")
    if case.get("x_mode", "normal") not in ("normal", "zero"):
        raise ValueError("x_mode must be normal or zero")


def validate_precision(precision):
    for key in ("rtol", "atol"):
        value = precision[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    rate = precision["required_match_rate"]
    if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 <= rate <= 100:
        raise ValueError("required_match_rate must be in [0,100]")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def case_files():
    return (
        [f"input/{name}" for name in INPUT_FILES]
        + ["input/metadata.json"]
        + [f"golden/{name}" for name in GOLDEN_FILES]
    )


def seal_case(case_dir, case, variant):
    manifest = {
        "schema_version": 1,
        "case": case,
        "swiglu_variant": variant,
        "files": {name: sha256(case_dir / name) for name in case_files()},
    }
    write_json(case_dir / "case_manifest.json", manifest)


def check_case(case_dir, case, variant):
    manifest = read_json(case_dir / "case_manifest.json")
    if manifest.get("schema_version") != 1 or manifest["case"] != case:
        raise ValueError("case_manifest.json does not match the recorded case")
    if manifest.get("swiglu_variant", 0) != variant:
        raise ValueError("case_manifest.json does not match the requested SwiGLU variant")
    if set(manifest["files"]) != set(case_files()):
        raise ValueError("case_manifest.json has missing or unexpected input/golden files")
    for name, expected in manifest["files"].items():
        if sha256(case_dir / name) != expected:
            raise ValueError(f"input/golden changed after generation: {case_dir / name}")


def command(cmd, cwd, log):
    print(f"$ {shlex.join(str(arg) for arg in cmd)}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"$ {shlex.join(str(arg) for arg in cmd)}\n")
        handle.flush()
        process = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise


def generate(case_dir, case, variant):
    def csv(key):
        return ",".join(str(v) for v in case[key])

    cmd = [
        "/home/Anaconda3/envs/xxz/bin/python3",
        "-u",
        str(SCRIPTS / "gen_data.py"),
        str(len(case["group_list"])),
        str(case["k"]),
        str(case["n"]),
        str(case["d"]),
        "--group-list",
        csv("group_list"),
        "--is-gate-up-weight-w4",
        csv("gate_up_w4"),
        "--is-down-weight-w4",
        csv("down_w4"),
        "--seed",
        str(case.get("seed", 1234)),
        "--x-mode",
        case.get("x_mode", "normal"),
        "--swiglu-variant",
        str(variant),
    ]
    code = command(cmd, case_dir, case_dir / "generate.log")
    if code:
        return code
    # The reference generator writes output/*.bin; the harness receives a separate empty output/.
    (case_dir / "output").rename(case_dir / "golden")
    (case_dir / "output").mkdir()
    seal_case(case_dir, case, variant)
    return 0


def verify(case_dir, precision, output_file, variant):
    check_cmd = [
        "/home/Anaconda3/envs/xxz/bin/python3",
        "-u",
        str(SCRIPTS / "verify_mixed_w2_w4.py"),
        "--input-dir",
        str(case_dir / "input"),
        "--output-dir",
        str(case_dir / "golden"),
        "--output",
        str(case_dir / "output" / output_file),
        "--swiglu-variant",
        str(variant),
        "--rtol",
        str(precision["rtol"]),
        "--atol",
        str(precision["atol"]),
        "--required-match-rate",
        str(precision["required_match_rate"]),
        "--report",
        str(case_dir / "precision_report.json"),
    ]
    # output-dir points to golden/ so the verifier also validates the BF16/FP32 golden pair.
    return command(check_cmd, case_dir, case_dir / "verify.log")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "precision_cases.json")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--suite", choices=("smoke", "extended", "all"), default=None)
    select.add_argument("--case", action="append", help="case name; repeat to select several")
    parser.add_argument("--list", action="store_true", help="show available cases without generating")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--generate-only", action="store_true")
    modes.add_argument("--verify-only", type=Path, metavar="RUN_DIR", help="verify an existing generated run")
    parser.add_argument("--run-dir", type=Path, help="new run directory; must not already exist")
    parser.add_argument("--harness", type=Path, help="default ../test_mixed_w2_w4_dynamic; build with build_harness.sh")
    parser.add_argument(
        "--swiglu-variant", type=int, choices=(0, 1, 2), help="override the variant for every selected case"
    )
    parser.add_argument("--output-file", help="raw BF16 basename written by harness; default output.bin")
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--required-match-rate", type=float)
    return parser.parse_args()


def run(args):
    if args.verify_only and (args.generate_only or args.run_dir or args.list):
        raise ValueError("--verify-only cannot be combined with --generate-only, --run-dir or --list")
    if args.verify_only:
        run_dir = args.verify_only.resolve()
        record = read_json(run_dir / "run_manifest.json")
        if args.suite:
            raise ValueError("--verify-only accepts --case, not --suite")
        cases, precision = record["cases"], dict(record["precision"])
        if record.get("schema_version") == 1:
            # Earlier runners used one global variant, even if a case had its own field.
            old_variant = validate_variant(record.get("swiglu_variant"), "run_manifest.json: swiglu_variant")
            recorded_variants = {case["name"]: old_variant for case in cases}
        elif record.get("schema_version") == 2:
            recorded_variants = record.get("case_swiglu_variants")
            if not isinstance(recorded_variants, dict) or set(recorded_variants) != {c["name"] for c in cases}:
                raise ValueError("run_manifest.json: case_swiglu_variants must contain exactly the recorded cases")
            for name, value in recorded_variants.items():
                validate_variant(value, f"run_manifest.json: {name}")
        else:
            raise ValueError("run_manifest.json must describe schema 1 or 2")
        output_file = args.output_file or record["output_file"]
        harness = None
    else:
        config = read_json(args.config.resolve())
        if config.get("schema_version") != 1:
            raise ValueError("config must describe schema 1")
        default_variant = validate_variant(config.get("swiglu_variant", 0), "config: swiglu_variant")
        cases, precision = config["cases"], dict(config["precision"])
        output_file = args.output_file or config.get("output_file", "output.bin")
        harness = args.harness or ROOT.parent / "test_mixed_w2_w4_dynamic"
        harness = harness.resolve()
        if not args.case:
            suite = args.suite or "smoke"
            if suite != "all" and not args.list:
                cases = [case for case in cases if case.get("suite") == suite]
        run_dir = (
            args.run_dir.resolve()
            if args.run_dir
            else ROOT
            / "precision_runs"
            / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
        )
    filename(output_file, "output_file")
    # Do not allow a reference filename to be mistaken for the device output.
    if output_file in GOLDEN_FILES:
        raise ValueError("output_file must not use a golden filename")
    for key in ("rtol", "atol", "required_match_rate"):
        override = getattr(args, key)
        if override is not None:
            precision[key] = override
    validate_precision(precision)
    names = [case["name"] for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("duplicate case names")
    if args.case:
        if any(name not in names for name in args.case):
            raise ValueError(f"unknown case; available: {', '.join(names)}")
        cases = [case for case in cases if case["name"] in args.case]
    if not cases:
        raise ValueError("no cases selected")
    case_variants = {}
    for case in cases:
        validate_case(case)
        name = case["name"]
        if args.verify_only:
            case_variant = recorded_variants[name]
            if args.swiglu_variant is not None and args.swiglu_variant != case_variant:
                raise ValueError(f"--verify-only: {name} must use recorded SwiGLU variant {case_variant}")
        else:
            case_variant = (
                args.swiglu_variant if args.swiglu_variant is not None else case.get("swiglu_variant", default_variant)
            )
        case_variants[name] = case_variant
    values = set(case_variants.values())
    run_variant = next(iter(values)) if len(values) == 1 else None
    if args.list:
        for case in cases:
            print(
                f"{case['name']:<24} suite={case.get('suite', '-'):8} "
                f"G/M/K/N/D={len(case['group_list'])}/{sum(case['group_list'])}/"
                f"{case['k']}/{case['n']}/{case['d']} "
                f"group_list={case['group_list']}, x={case.get('x_mode', 'normal')}, "
                f"swiglu_variant={case_variants[case['name']]}"
            )
        return 0
    # Check before creating data; no CPU golden is ever substituted for device output.
    try:
        __import__("numpy")
        if not args.verify_only:
            __import__("ml_dtypes")
    except ImportError as error:
        raise ValueError(
            f"missing Python dependency: {error}; install requirements.txt using the same Python interpreter"
        ) from error
    if not args.generate_only and not args.verify_only:
        if not harness.is_file() or not os.access(harness, os.X_OK):
            raise ValueError(
                f"harness is missing or not executable: {harness}; "
                "run bash mixed_w2_w4_test/build_harness.sh, or use --harness PATH"
            )
        if not os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
            raise ValueError("ASCEND_CUSTOM_OPP_PATH is not set; export the working pkg path first")
    if not args.verify_only:
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(
            run_dir / "run_manifest.json",
            {
                "schema_version": 2,
                "swiglu_variant": run_variant,
                "case_swiglu_variants": case_variants,
                "cases": cases,
                "precision": precision,
                "output_file": output_file,
                "harness": str(harness),
                "harness_prefix": ["0", "0", "1"],
                "python": sys.executable,
            },
        )
    summary = {
        "run_dir": str(run_dir),
        "mode": "verify" if args.verify_only else "generate" if args.generate_only else "generate_run_verify",
        "precision": precision,
        "cases": [],
        "swiglu_variant": run_variant,
        "case_swiglu_variants": case_variants,
    }
    print(
        f"Run directory: {run_dir}, swigluVariant={run_variant if run_variant is not None else 'per-case'}", flush=True
    )
    for index, case in enumerate(cases, 1):
        variant = case_variants[case["name"]]
        print(f"\n[{index}/{len(cases)}] {case['name']}, swigluVariant={variant}", flush=True)
        case_dir = run_dir / case["name"]
        entry = {"name": case["name"], "directory": str(case_dir), "swiglu_variant": variant}
        try:
            if not args.verify_only:
                case_dir.mkdir()
                code = generate(case_dir, case, variant)
                if code:
                    raise ValueError(f"generator exited {code}; see generate.log")
            check_case(case_dir, case, variant)
            if args.generate_only:
                entry["status"] = "GENERATED"
            else:
                if not args.verify_only:
                    if any((case_dir / "output").iterdir()):
                        raise ValueError("output/ must be empty before launching harness")
                    launch = [str(harness), "0", "0", "1", str(case_dir / "input"), str(case_dir / "output")]
                    if variant:
                        launch.append(str(variant))
                    code = command(launch, ROOT.parent, case_dir / "harness.log")
                    if code:
                        raise ValueError(f"harness exited {code}; see harness.log")
                check_case(case_dir, case, variant)
                code = verify(case_dir, precision, output_file, variant)
                entry["status"] = "PASS" if code == 0 else "FAIL" if code == 1 else "ERROR"
                entry["verify_exit_code"] = code
                if (case_dir / "precision_report.json").is_file() and code in (0, 1):
                    entry["report"] = str(case_dir / "precision_report.json")
        except (OSError, ValueError, KeyError, TypeError) as error:
            entry.update(status="ERROR", error=str(error))
            print(f"ERROR: {error}", file=sys.stderr, flush=True)
        summary["cases"].append(entry)
        write_json(run_dir / "summary.json", summary)
        print(f"{case['name']}: {entry['status']}", flush=True)
    statuses = [entry["status"] for entry in summary["cases"]]
    summary["status"] = (
        "ERROR"
        if "ERROR" in statuses
        else "FAIL"
        if "FAIL" in statuses
        else "GENERATED"
        if args.generate_only
        else "PASS"
    )
    write_json(run_dir / "summary.json", summary)
    print(f"\n{summary['status']} — {run_dir / 'summary.json'}", flush=True)
    return 2 if summary["status"] == "ERROR" else 1 if summary["status"] == "FAIL" else 0


def main():
    try:
        return run(parse_args())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Partial results remain in the printed run directory.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
