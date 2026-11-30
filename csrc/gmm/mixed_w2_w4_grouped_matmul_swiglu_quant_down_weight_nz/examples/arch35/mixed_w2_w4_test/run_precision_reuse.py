#!/usr/bin/env python3
"""Re-run precision harness+verify for a subset of cases against a master generation.

Reuses input/ and golden/ from a completed run_precision.py run directory via
symlinks, so the expensive input+golden generation happens exactly once.
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def command(cmd, cwd, log):
    print(f"$ {shlex.join(str(a) for a in cmd)}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"$ {shlex.join(str(a) for a in cmd)}\n")
        handle.flush()
        process = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "precision_cases_200.json")
    parser.add_argument("--master-dir", type=Path, required=True,
                        help="run directory produced by run_precision.py (holds input/golden)")
    parser.add_argument("--run-dir", type=Path, required=True, help="new run directory")
    parser.add_argument("--stride", type=int, default=4,
                        help="select every Nth case of the sorted case list")
    parser.add_argument("--offset", type=int, default=0, help="stride offset")
    parser.add_argument("--names-file", type=Path, default=None,
                        help="select exactly the case names listed in this file (one per line)")
    parser.add_argument("--harness", type=Path, default=ROOT.parent / "test_mixed_w2_w4_dynamic")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    precision = config["precision"]
    cases = sorted(config["cases"], key=lambda c: c["name"])
    if args.names_file is not None:
        wanted = [line.strip() for line in args.names_file.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        by_name = {c["name"]: c for c in cases}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            raise SystemExit(f"names-file has unknown cases: {missing}")
        selected = [by_name[n] for n in wanted]
    else:
        selected = [c for i, c in enumerate(cases) if (i + args.offset) % args.stride == 0]

    master = args.master_dir.resolve()
    if not (master / "run_manifest.json").is_file():
        raise SystemExit(f"master dir missing run_manifest.json: {master}")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    harness = args.harness.resolve()

    summary = {"run_dir": str(args.run_dir), "master_dir": str(master),
               "stride": args.stride, "offset": args.offset,
               "precision": precision, "cases": []}
    args.run_dir.joinpath("summary.json").unlink(missing_ok=True)
    write_json(args.run_dir / "summary.json", summary)

    for index, case in enumerate(selected, 1):
        name = case["name"]
        variant = case.get("swiglu_variant", config.get("swiglu_variant", 0))
        print(f"\n[{index}/{len(selected)}] {name}, swigluVariant={variant}", flush=True)
        case_dir = args.run_dir / name
        entry = {"name": name, "directory": str(case_dir), "swiglu_variant": variant}
        try:
            src = master / name
            case_dir.mkdir()
            (case_dir / "input").symlink_to(src / "input")
            (case_dir / "golden").symlink_to(src / "golden")
            (case_dir / "output").mkdir()
            launch = [str(harness), "0", "0", "1", str(case_dir / "input"), str(case_dir / "output")]
            if variant:
                launch.append(str(variant))
            code = command(launch, ROOT.parent, case_dir / "harness.log")
            if code:
                raise ValueError(f"harness exited {code}; see harness.log")
            check_cmd = ["/home/Anaconda3/envs/xxz/bin/python3", "-u",
                         str(SCRIPTS := ROOT / "scripts" / "verify_mixed_w2_w4.py"),
                         "--input-dir", str(case_dir / "input"),
                         "--output-dir", str(case_dir / "golden"),
                         "--output", str(case_dir / "output" / "output.bin"),
                         "--swiglu-variant", str(variant),
                         "--rtol", str(precision["rtol"]),
                         "--atol", str(precision["atol"]),
                         "--required-match-rate", str(precision["required_match_rate"]),
                         "--report", str(case_dir / "precision_report.json")]
            code = command(check_cmd, case_dir, case_dir / "verify.log")
            entry["status"] = "PASS" if code == 0 else "FAIL" if code == 1 else "ERROR"
            entry["verify_exit_code"] = code
        except (OSError, ValueError) as error:
            entry.update(status="ERROR", error=str(error))
            print(f"ERROR: {error}", file=sys.stderr, flush=True)
        summary["cases"].append(entry)
        write_json(args.run_dir / "summary.json", summary)
        print(f"{name}: {entry.get('status')}", flush=True)

    statuses = [entry["status"] for entry in summary["cases"]]
    summary["status"] = ("ERROR" if "ERROR" in statuses else
                         "FAIL" if "FAIL" in statuses else "PASS")
    write_json(args.run_dir / "summary.json", summary)
    print(f"\n{summary['status']} — {args.run_dir / 'summary.json'}", flush=True)
    return 2 if summary["status"] == "ERROR" else 1 if summary["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
