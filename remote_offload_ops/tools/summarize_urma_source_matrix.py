#!/usr/bin/env python3
"""汇总单会话 URMA source 矩阵；仅分析已有文件，不需要设备或第三方包。"""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
from collections import Counter, defaultdict

MANIFEST = "run_id host_device host_eid_index device device_eid cpu numa pmu delta_kib rounds iterations prefix exit_code".split()
PERF = "case_index round bracket role case mapping mode base_bytes delta_bytes payload_bytes wr_count post_count signaled_count samples p50_us post_mean_us ready_generation verified".split()
EVENTS = {"tlb": ("tbu_tlb_cache_hit_rate", "driver_ratio_x100"),
          "lat": ("ummu_req_average_latency", "driver_average_latency_x100")}
ROLES = ("before", "treatment", "after")


def read_csv(path, required, errors, delimiter=","):
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            missing = set(required) - set(reader.fieldnames or [])
            if missing:
                errors.append(f"{path.name}: missing columns {','.join(sorted(missing))}")
                return []
            rows = []
            for row in reader:
                if None in row or any(row.get(k) is None for k in required):
                    errors.append(f"{path.name}:{reader.line_num}: incomplete/malformed row")
                    continue
                rows.append(row)
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        errors.append(f"{path.name}: {exc}")
        return []


def integer(row, key, minimum=0):
    value = int(row[key])
    if value < minimum:
        raise ValueError(f"{key} < {minimum}")
    return value


def number(row, key, positive=False):
    value = float(row[key])
    if not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f"invalid {key}")
    return value


def median(values):
    return statistics.median(values) if values else None


def fmt(value):
    if value is None:
        return "NA"
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def paired_brackets(rows, mapping, rounds, iterations, delta, drift, errors):
    grouped, seen, duplicates = defaultdict(list), set(), set()
    all_ids = Counter(r["case_index"] for r in rows)
    for row in rows:
        if row["mapping"] != mapping:
            continue
        try:
            key = integer(row, "case_index")
            if key in seen or all_ids[row["case_index"]] > 1:
                duplicates.add(key)
            seen.add(key)
            grouped[integer(row, "bracket")].append(row)
        except (ValueError, KeyError) as exc:
            errors.append(f"{mapping}: invalid case/bracket: {exc}")
    complete, stable, calibration = [], [], []
    used = set()
    for bracket, records in grouped.items():
        try:
            if len(records) != 3 or {r["role"] for r in records} != set(ROLES):
                raise ValueError("incomplete/duplicate roles")
            ordered = [next(r for r in records if r["role"] == role) for role in ROLES]
            b, t, a = ordered
            round_id = integer(t, "round")
            target = integer(t, "delta_bytes")
            if round_id >= rounds or target not in (0, delta) or (round_id, target) in used:
                raise ValueError("unexpected/duplicate round or treatment delta")
            for r in ordered:
                expected = {"case": "source_shift", "mode": "chain2", "base_bytes": "0", "verified": "1"}
                if any(r[k] != v for k, v in expected.items()):
                    raise ValueError("wrong geometry/case or unverified data")
                if (integer(r, "case_index") in duplicates or integer(r, "round") != round_id or
                        integer(r, "samples", 1) != iterations or integer(r, "payload_bytes") != 8388608 or
                        tuple(integer(r, k) for k in ("wr_count", "post_count", "signaled_count")) != (3, 1, 1)):
                    raise ValueError("duplicate case or inconsistent sample/payload/WR metadata")
                integer(r, "ready_generation", 1)
                number(r, "p50_us", True)
                number(r, "post_mean_us")
            if integer(b, "delta_bytes") or integer(a, "delta_bytes"):
                raise ValueError("reference is not delta=0")
            used.add((round_id, target))
            ref = (float(b["p50_us"]) + float(a["p50_us"])) / 2
            test = float(t["p50_us"])
            drift_pct = abs(float(b["p50_us"]) - float(a["p50_us"])) / ref * 100
            pair = {"rows": ordered, "ref": ref, "test": test, "delta": test-ref, "ratio": test/ref,
                    "drift": drift_pct, "post0": (float(b["post_mean_us"])+float(a["post_mean_us"]))/2,
                    "postD": float(t["post_mean_us"])}
            if target == 0:
                calibration.append(pair)
            if target == delta:
                complete.append(pair)
                if drift_pct <= drift:
                    stable.append(pair)
        except (ValueError, KeyError, StopIteration) as exc:
            errors.append(f"{mapping}/bracket={bracket}: {exc}")
    return complete, stable, calibration, len(seen)


def pmu_pairs(stable, pmu_rows, run, errors):
    index = {}
    for row in pmu_rows:
        try:
            key = (integer(row, "case_index"), row["event"])
            if key in index:
                index[key] = None
                errors.append(f"duplicate PMU case/event={key}")
            else:
                index[key] = row
        except (KeyError, ValueError) as exc:
            errors.append(f"invalid PMU key: {exc}")
    result = {}
    for short, (event, semantics) in EVENTS.items():
        pairs, rejected = [], Counter()
        for pair in stable:
            values = []
            for perf in pair["rows"]:
                p = index.get((int(perf["case_index"]), event))
                try:
                    if not p:
                        raise ValueError("missing/duplicate event")
                    if p["status"] != "ok" or p["semantics"] != semantics:
                        raise ValueError(f"status={p['status']} semantics={p['semantics']} error={p.get('error', '')}")
                    for k in ("round", "bracket", "role", "case", "mapping", "mode", "base_bytes", "delta_bytes"):
                        if p[k] != perf[k]:
                            raise ValueError(f"join mismatch {k}")
                    if (p["pmu_device"] != run["pmu"] or integer(p, "iterations", 1) != int(run["iterations"]) or
                            integer(p, "generation_last", 1) != int(perf["ready_generation"]) or
                            integer(p, "payload_bytes_per_iteration") != int(perf["payload_bytes"]) or
                            integer(p, "time_enabled_ns", 1) != integer(p, "time_running_ns", 1)):
                        raise ValueError("generation/device/iterations/timing mismatch")
                    values.append(integer(p, "raw_value"))
                except (ValueError, KeyError) as exc:
                    rejected[str(exc)] += 1
                    break
            if len(values) == 3:
                pairs.append(((values[0]+values[2])/2, values[1]))
        result.update({short+"_valid_pairs": len(pairs), short+"0_raw": median([p[0] for p in pairs]),
                       short+"D_raw": median([p[1] for p in pairs])})
        if rejected:
            errors.append(f"{event} rejected_pairs="+str(dict(rejected)))
    return result


def compact_environment(prefix, run):
    path = Path(str(prefix)+".environment.txt")
    selected, groups = [], set()
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                line = line.rstrip()
                group = next((k for k in ("command=", "kernel=", "transport=", "source_va=", "pmu.")
                              if line.startswith(k)), None)
                if re.match(r"^[0-9a-fA-F]+\s+.*urma-source-probe", line):
                    group = "arena_numa_maps"
                if group:
                    groups.add(group)
                    if line not in selected:
                        selected.append(line)
    except OSError as exc:
        selected.append(f"MISSING environment: {exc}")
    for group in ("command=", "kernel=", "transport=", "source_va=", "arena_numa_maps"):
        if group not in groups:
            selected.append("MISSING "+group)
    if run["pmu"] not in ("", "-", "none", "off", "0") and "pmu." not in groups:
        selected.append("MISSING pmu metadata")
    return "\n".join([f"RUN {run['run_id']} prefix={run['prefix']}"]+selected)+"\n\n"


def analyze_run(root, run, drift):
    errors, outputs, environment = [], [], ""
    try:
        if run.get("manifest_error"):
            raise ValueError(run["manifest_error"])
        prefix = (root/run["prefix"]).resolve()
        if Path(run["prefix"]).is_absolute() or root not in prefix.parents:
            raise ValueError("prefix must be relative and stay inside run-dir")
        rounds, iterations, delta = integer(run, "rounds", 1), integer(run, "iterations", 1), integer(run, "delta_kib")*1024
        rows = read_csv(Path(str(prefix)+".csv"), PERF, errors)
        if any(r["mapping"] not in ("ordinary", "alias") for r in rows):
            errors.append("unexpected mapping in performance CSV")
        requested_pmu = run["pmu"] not in ("", "-", "none", "off", "0")
        pmu_errors = []
        pmu_rows = read_csv(Path(str(prefix)+".pmu.csv"), ["case_index", "event", "status"], pmu_errors) if requested_pmu else []
        environment = compact_environment(prefix, run)
        try:
            text = Path(str(prefix)+".summary.txt").read_text(encoding="utf-8")
            match = re.search(r"^URMA_SOURCE_PROBE status=(\w+)", text, re.M)
            source_status = match.group(1) if match else "missing"
        except (OSError, UnicodeError):
            source_status = "missing"
        for mapping in ("ordinary", "alias"):
            problems = list(errors)
            complete, stable, calibration, seen = paired_brackets(rows, mapping, rounds, iterations, delta, drift, problems)
            done = len(complete) == rounds and len(calibration) == rounds and not problems
            problems.extend(pmu_errors)
            before_pmu_errors = len(problems)
            pmu = pmu_pairs(stable, pmu_rows, run, problems) if requested_pmu else {}
            pmu_status = ("off" if not requested_pmu else "ok" if stable and
                          not pmu_errors and len(problems) == before_pmu_errors and
                          all(pmu[k+"_valid_pairs"] == len(stable) for k in EVENTS) else "partial")
            if run["exit_code"] not in ("running", "0", "2") or source_status == "failed":
                status = "FAILED"
            elif not done or run["exit_code"] != "0" or source_status != "pass" or pmu_status == "partial":
                status = "PARTIAL"
            else:
                status = "PASS" if len(stable) == rounds else "UNSTABLE"
            row = {**run, "mapping": mapping, "status": status, "data_complete": int(done), "source_status": source_status,
                   "cases_seen": seen, "expected_pairs": rounds, "complete_pairs": len(complete), "stable_pairs": len(stable),
                   "missing_pairs": max(0, rounds-len(complete)), "calibration_pairs": len(calibration),
                   "calibration_stable": sum(p["drift"] <= drift for p in calibration), "pmu_status": pmu_status,
                   "max_drift_pct": max((p["drift"] for p in complete), default=None), **pmu}
            for metric in ("ref", "test", "delta", "ratio", "post0", "postD"):
                row[metric+"_median"] = median([p[metric] for p in stable])
            row["errors"] = "; ".join(dict.fromkeys(problems)) or "-"
            outputs.append(row)
    except (ValueError, KeyError, OSError) as exc:
        for mapping in ("ordinary", "alias"):
            outputs.append({**run, "mapping": mapping, "status": "FAILED", "data_complete": 0, "errors": str(exc)})
        environment = f"RUN {run.get('run_id', '?')} INVALID metadata: {exc}\n\n"
    return outputs, environment


def atomic_write(path, text):
    fd, temporary = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def campaign_environment(root, runs):
    try:
        text = (root/"campaign-environment.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "CAMPAIGN MISSING campaign-environment.txt\n\n", "unknown", 5.0
    selected, cpus = [], {r["cpu"] for r in runs}
    prefixes = ("started_utc=", "probe=", "planned_runs=", "passes=", "drift_pct=", "repo_head=", "probe_sha256=",
                "wrapper_sha256=", "Linux ", "Darwin ", "Cpus_allowed_list:", "Mems_allowed_list:", "npu_visibility ")
    for line in text.splitlines():
        cpu = re.match(r"^\s*(\d+)\s+\d+\s+\d+\s+\d+\s+", line)
        if line.startswith(prefixes) or (cpu and cpu.group(1) in cpus):
            selected.append(line)
    planned = re.search(r"^planned_runs=(\d+)$", text, re.M)
    drift = re.search(r"^drift_pct=([0-9]+(?:\.[0-9]+)?)$", text, re.M)
    return ("CAMPAIGN (topology: only selected CPUs)\n"+"\n".join(selected)+"\n\n",
            planned.group(1) if planned else "unknown", float(drift.group(1)) if drift else 5.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--drift-pct", type=float, help="默认复用 campaign drift_pct；无记录时用 5")
    args = parser.parse_args()
    root, errors = args.run_dir.resolve(), []
    runs = read_csv(root/"runs.tsv", MANIFEST, errors, "\t")
    if not runs and errors:
        parser.error("; ".join(errors))
    latest = {}
    for run in runs:
        old = latest.get(run["run_id"])
        if old and any(old.get(k) != run.get(k) for k in MANIFEST+["pass"] if k != "exit_code"):
            run["manifest_error"] = "run journal changed immutable metadata"
        elif old and old.get("manifest_error"):
            run["manifest_error"] = old["manifest_error"]
        latest[run["run_id"]] = run
    runs = list(latest.values())
    identities = {key: Counter(r[key] for r in runs) for key in ("run_id", "prefix")}
    campaign, planned, recorded_drift = campaign_environment(root, runs)
    args.drift_pct = recorded_drift if args.drift_pct is None else args.drift_pct
    if not math.isfinite(args.drift_pct) or not 0 <= args.drift_pct <= 100:
        parser.error("--drift-pct must be finite and within [0,100]")
    result, environments = [], [campaign]
    for run in runs:
        duplicates = [key for key, counts in identities.items() if counts[run[key]] > 1]
        if duplicates:
            run["manifest_error"] = "duplicate manifest "+",".join(duplicates)
        rows, environment = analyze_run(root, run, args.drift_pct)
        result.extend(rows)
        environments.append(environment)
    columns = MANIFEST[:1]+["pass"]+MANIFEST[1:]+["mapping", "status", "data_complete", "source_status", "cases_seen", "expected_pairs", "complete_pairs",
        "stable_pairs", "missing_pairs", "calibration_pairs", "calibration_stable", "max_drift_pct", "ref_median", "test_median",
        "delta_median", "ratio_median", "post0_median", "postD_median", "pmu_status", "tlb_valid_pairs", "tlb0_raw", "tlbD_raw",
        "lat_valid_pairs", "lat0_raw", "latD_raw", "errors"]
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: fmt(row.get(k)) for k in columns} for row in result)
    lines = [f"URMA_SOURCE_MATRIX started_runs={len(runs)} planned_runs={planned} finished_runs={sum(r['exit_code'] != 'running' for r in runs)} drift_pct={args.drift_pct:g}",
        "单位 us；只取 verified 稳定配对。t0=(before.p50+after.p50)/2；d、ratio 逐对计算后取 median；post 是 case mean 的 median。",
        "cpu=初始化/SDK亲和性，mem=source NUMA；每 run 新 MR。pairs=稳定/预期；退出失败或数据不完整不标 PASS。",
        "tlb/lat=系统级 PMU raw(x100)，可能含背景流量，不转单位/缩放；pmu_pairs=tlb/lat 三角色均有效的配对数；NA 非零。", ""]
    lines.extend("MANIFEST_WARNING "+error for error in errors)
    compact = lambda value: "NA" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
    table_rows = [["run", "host", "cpu", "mem", "map", "status", "pairs", "t0_us", "tD_us", "d_us", "ratio",
                   "post0/D", "tlb0/D", "lat0/D", "pmu_pairs", "pmu"]]
    for row in result:
        pair = lambda a, b: compact(row.get(a))+"/"+compact(row.get(b))
        table_rows.append([str(row[k]) for k in ("run_id", "host_device", "cpu", "numa", "mapping", "status")]+
            [pair("stable_pairs", "expected_pairs")]+[compact(row.get(k+"_median")) for k in ("ref", "test", "delta", "ratio")]+
            [pair("post0_median", "postD_median"), pair("tlb0_raw", "tlbD_raw"), pair("lat0_raw", "latD_raw"),
             pair("tlb_valid_pairs", "lat_valid_pairs"), row["pmu"]])
    widths = [max(len(row[i]) for row in table_rows) for i in range(len(table_rows[0]))]
    lines.extend(" ".join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip() for row in table_rows)
    for row in result:
        if row["status"] != "PASS":
            reason = row.get("errors", "-")
            if reason == "-":
                reason = f"exit={row['exit_code']} source={row.get('source_status', 'NA')} max_drift_pct={compact(row.get('max_drift_pct'))}"
            lines.append(f"  {row['run_id']}/{row['mapping']}: {reason}")
    for name, text in (("summary.tsv", table.getvalue()), ("summary.txt", "\n".join(lines)+"\n"),
                       ("environment-compact.txt", "".join(environments))):
        atomic_write(root/name, text)
    print(f"reports={root}/summary.txt,{root}/summary.tsv,{root}/environment-compact.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
