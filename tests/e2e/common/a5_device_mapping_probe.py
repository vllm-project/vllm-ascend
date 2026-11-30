# SPDX-License-Identifier: Apache-2.0
"""Model-free SDK probe coordinator; every selected device gets a fresh process."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import regex as re

DEVICE_TIMEOUT_SECONDS = 60
TRANSPORT_TIMEOUT_SECONDS = 120
QUERY_TIMEOUT_SECONDS = 10
MAX_TRACE_BYTES = 256 * 1024
MAX_TRACE_SCAN_BYTES = 16 * 1024 * 1024
MAX_CONFIG_BYTES = 1024 * 1024
CONFIG_PATHS = ("/etc/hccn.conf", "/etc/ascend_install.info", "/usr/local/Ascend/driver/version.info")
ENV_KEYS = (
    "ASCEND_VISIBLE_DEVICES",
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_HOME_PATH",
    "ASCEND_TOOLKIT_HOME",
    "LD_LIBRARY_PATH",
    "ASCEND_GLOBAL_RESOURCE_CONFIG",
    "ASCEND_LOCAL_COMM_RES",
    "VLLM_HOST_IP",
    "HCCL_IF_IP",
    "HCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "ASCEND_GLOBAL_LOG_LEVEL",
    "ASCEND_SLOG_PRINT_TO_STDOUT",
    "ASCEND_GLOBAL_EVENT_ENABLE",
    "TEST_MF_TRANSPORT_FULL_MESH",
)
REQUIRED_APIS = {
    "aclInit",
    "aclrtGetDeviceCount",
    "aclrtSetDevice",
    "aclrtGetDevice",
    "aclrtGetLogicDevIdByUserDevId",
    "aclrtGetPhyDevIdByUserDevId",
    "aclrtGetUserDevIdByPhyDevId",
    "aclrtGetUserDevIdByLogicDevId",
    "aclrtResetDevice",
    "aclFinalize",
}


def validate_reports(reports, required_apis=REQUIRED_APIS):
    """Return all errors, including incomplete/crashed probes; never infer IDs."""
    errors = []
    physical_ids = []
    if len(reports) != 2 or {r["role"] for r in reports} != {"P", "D"}:
        errors.append("Expected one report for each of P and D")
    for report in reports:
        mask = report["env"].get("ASCEND_RT_VISIBLE_DEVICES") or ""
        assigned = mask.split(",")
        if len(assigned) != 2 or any(not value.strip().isdigit() for value in assigned):
            errors.append(f"{report['role']}: invalid two-device runtime mask {mask!r}")
            continue
        if [p["user"] for p in report["probes"]] != [0, 1]:
            errors.append(f"{report['role']}: incomplete device probes")
        for probe in report["probes"]:
            label = f"{report['role']} user={probe['user']}"
            if probe["returncode"] != 0 or probe.get("timeout"):
                errors.append(f"{label}: child failed or timed out")
            calls = [e for e in probe["events"] if e.get("event") == "return"]
            if len(calls) != len(required_apis) or {e["api"] for e in calls} != required_apis:
                errors.append(f"{label}: missing SDK results")
            for call in calls:
                if call["rc"] != 0:
                    errors.append(f"{label}: {call['api']} returned {call['rc']}")
            mappings = [e for e in probe["events"] if e.get("event") == "mapping"]
            if len(mappings) != 1:
                errors.append(f"{label}: missing mapping result")
                continue
            mapping = mappings[0]
            user = probe["user"]
            if user not in (0, 1):
                errors.append(f"{label}: unexpected user device ID")
                continue
            if mapping["count"] != 2:
                errors.append(f"{label}: expected two SDK-visible devices, got {mapping['count']}")
            if any(mapping[key] != user for key in ("user", "current", "user_from_physical", "user_from_logical")):
                errors.append(f"{label}: device selection or inverse mapping mismatch")
            if mapping["logical"] != int(assigned[user]):
                errors.append(f"{label}: runtime mask and SDK logical ID disagree")
            if mapping["physical"] < 0:
                errors.append(f"{label}: invalid physical ID")
            physical_ids.append(mapping["physical"])
    if len(physical_ids) != 4 or len(set(physical_ids)) != 4:
        errors.append(f"Expected four distinct physical devices, got {physical_ids}")
    return errors


def validate_transport_reports(reports):
    """Require all same-process snapshots and exactly one successful init."""
    errors = []
    snapshot_apis = REQUIRED_APIS - {"aclInit", "aclrtSetDevice", "aclrtResetDevice", "aclFinalize"}
    stages = ("after_torch", "after_import", "after_initialize")
    for report in reports:
        for probe in report["probes"]:
            events = probe["events"]
            transport = [e for e in events if e.get("event") == "transport"]
            starts = [e for e in transport if e["stage"] == "initialize_start"]
            returns = [e for e in transport if e["stage"] == "initialize_return"]
            if len(starts) != 1 or len(returns) != 1 or returns[0].get("rc") != 0:
                errors.append(f"{report['role']} user={probe['user']}: initialization missing or failed")
            if sum(e["stage"] == "complete" for e in transport) != 1:
                errors.append(f"{report['role']} user={probe['user']}: did not complete")
            mappings = [e for e in events if e.get("event") == "mapping"]
            if len(mappings) != len(stages) or any(m != mappings[0] for m in mappings):
                errors.append(f"{report['role']} user={probe['user']}: mapping changed or snapshot missing")
    for stage in stages:
        snapshots = []
        for report in reports:
            probes = []
            for probe in report["probes"]:
                events = []
                active = False
                for item in probe["events"]:
                    if item.get("event") == "transport":
                        if item["stage"] == stage + "_start":
                            active = True
                        elif item["stage"] == stage + "_return":
                            active = False
                    elif active:
                        events.append(item)
                probes.append({**probe, "events": events})
            snapshots.append({**report, "probes": probes})
        errors.extend(f"{stage}: {error}" for error in validate_reports(snapshots, snapshot_apis))
    return errors


def file_visibility(name):
    """Record metadata, never configuration contents or files outside the container."""
    path = Path(name)
    result = {"path": name, "resolved": str(path.resolve())}
    try:
        info = path.stat()
        result.update(size=info.st_size, mode=oct(stat.S_IMODE(info.st_mode)))
        if stat.S_ISCHR(info.st_mode):
            result.update(major=os.major(info.st_rdev), minor=os.minor(info.st_rdev))
        elif stat.S_ISREG(info.st_mode) and info.st_size <= MAX_CONFIG_BYTES:
            with path.open("rb") as stream:
                content = stream.read(MAX_CONFIG_BYTES + 1)
            if len(content) <= MAX_CONFIG_BYTES:
                result["sha256"] = hashlib.sha256(content).hexdigest()
    except OSError as exc:
        result.update(error=str(exc), errno=exc.errno)
    return result


def configuration_visibility():
    """Observe the job container only; PID 1 and mount roots are not host evidence."""
    result: dict[str, object] = {"scope": "job_container", "files": [file_visibility(name) for name in CONFIG_PATHS]}
    result["devices"] = [
        file_visibility(str(path))
        for path in sorted(Path("/dev").glob("*"))
        if path.name.startswith(("davinci", "devmm", "hisi_hdc"))
    ]
    namespaces = {}
    for name in ("mnt", "net", "pid", "user"):
        try:
            namespaces[name] = os.readlink(f"/proc/self/ns/{name}")
        except OSError as exc:
            namespaces[name] = str(exc)
    result["namespaces"] = namespaces
    try:
        # Only mount topology, not options/sources that might contain credentials.
        mounts = []
        targets = (*CONFIG_PATHS, "/dev", "/sys", "/usr/local/Ascend/driver")
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            fields = line.split()
            mount = fields[4]
            if any(t == mount or t.startswith(mount.rstrip("/") + "/") for t in targets):
                mounts.append({"mountpoint": mount, "root": fields[3], "filesystem": fields[fields.index("-") + 1]})
        result["mounts"] = mounts
    except OSError as exc:
        result["mounts_error"] = str(exc)
    return result


def available_file_tracer():
    """Check ptrace permission without touching an NPU or changing capabilities."""
    tracer = shutil.which("strace")
    if tracer is None:
        return None, {"unavailable": "strace is not installed"}
    try:
        check = subprocess.run(
            [tracer, "--kill-on-exit", "-e", "trace=%file", "-o", os.devnull, "/bin/true"],
            capture_output=True,
            timeout=QUERY_TIMEOUT_SECONDS,
        )
        report = {"returncode": check.returncode, "stderr": check.stderr.decode("utf-8", errors="replace")}
        return (tracer if check.returncode == 0 else None), report
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, {"unavailable": str(exc)}


def run_bond_query(command, tracer=None):
    result = {"command": command}
    # Trace filenames and syscall results only, never read buffers or configuration
    # contents. Each query executes once, including when tracing fails.
    with tempfile.TemporaryDirectory(prefix="a5-bond-query-") as directory:
        trace = Path(directory) / "files.log"
        actual = (
            [tracer, "--kill-on-exit", "-f", "-s", "256", "-e", "trace=%file", "-o", str(trace), *command]
            if tracer
            else command
        )
        try:
            query = subprocess.run(actual, capture_output=True, timeout=QUERY_TIMEOUT_SECONDS)
            result.update(
                returncode=query.returncode,
                stdout=query.stdout.decode("utf-8", errors="replace"),
                stderr=query.stderr.decode("utf-8", errors="replace"),
            )
        except subprocess.TimeoutExpired as exc:
            result.update(
                timeout=True,
                stdout=(exc.stdout or b"").decode("utf-8", errors="replace"),
                stderr=(exc.stderr or b"").decode("utf-8", errors="replace"),
            )
        except OSError as exc:
            result["error"] = str(exc)
        if tracer:
            try:
                with trace.open("rb") as stream:
                    raw = stream.read(MAX_TRACE_SCAN_BYTES + 1)
                scanned = raw[:MAX_TRACE_SCAN_BYTES]
                text = scanned.decode("utf-8", errors="replace")
                # Repetitive sysfs enumeration can fill the preview before the
                # actual IP lookup. Scan beyond it, retaining configuration calls
                # separately and both ends of the trace, with explicit limits.
                preview = scanned
                if len(scanned) > MAX_TRACE_BYTES:
                    half = MAX_TRACE_BYTES // 2
                    preview = scanned[:half] + b"\n... preview omitted ...\n" + scanned[-half:]
                config_calls = "\n".join(
                    line for line in text.splitlines() if re.search(r'\.(conf|cfg|ini|json)"', line)
                )
                config_bytes = config_calls.encode("utf-8")
                result["file_trace"] = {
                    "text": preview.decode("utf-8", errors="replace"),
                    "truncated": len(scanned) > MAX_TRACE_BYTES,
                    "scan_truncated": len(raw) > MAX_TRACE_SCAN_BYTES,
                    "scanned_bytes": len(scanned),
                    "scanned_sha256": hashlib.sha256(scanned).hexdigest(),
                    "config_calls": config_bytes[:MAX_TRACE_BYTES].decode("utf-8", errors="replace"),
                    "config_calls_truncated": len(config_bytes) > MAX_TRACE_BYTES,
                }
                configs = sorted(
                    {
                        name
                        for name in re.findall(r'"(/[^"\n]+)"', text)
                        if name.startswith(("/etc/", "/usr/local/Ascend/"))
                        and name.endswith((".conf", ".cfg", ".ini", ".json"))
                    }
                )
                result["accessed_configs"] = [file_visibility(name) for name in configs]
            except OSError as exc:
                result["file_trace"] = {"unavailable": str(exc)}
    return result


def query_observed_bond(stdout, pid, events, tracer=None):
    """Compare HIXL's logical argument with the observed physical ID, same bond.

    Run after the transport child exits so diagnostics cannot affect its result.
    Never guess a slot from the allocation string or query an unobserved device.
    """
    slots = set(re.findall(rf"\b{pid} GetDevSlotId:.*success, device_id=(\d+), slot_id=(\d+)", stdout))
    logical_ids = {str(e["logical"]) for e in events if e.get("event") == "mapping"}
    if len(slots) != 1 or len(logical_ids) != 1:
        return {"unavailable": "Expected one observed HIXL slot and SDK logical ID"}
    logical, slot = slots.pop()
    if logical not in logical_ids:
        return {"unavailable": "HIXL device and SDK logical ID disagree"}
    default = Path("/usr/local/Ascend/driver/tools/hccn_tool")
    tool = str(default) if os.access(default, os.X_OK) else shutil.which("hccn_tool")
    if tool is None:
        return {"unavailable": "hccn_tool is not executable"}
    command = [tool, "-g", "-ip", "-i", logical, "-d", f"bond{slot}"]
    result = {**run_bond_query(command, tracer), "logical": logical, "slot": slot}
    mappings = [e for e in events if e.get("event") == "mapping"]
    physical_ids = {e.get("physical") for e in mappings}
    if len(physical_ids) != 1 or any(type(value) is not int or value < 0 for value in physical_ids):
        result["physical_query"] = {"unavailable": "Missing or unstable SDK physical ID; no alternate query"}
        return result
    physical = physical_ids.pop()
    result["physical"] = physical
    if str(physical) == logical:
        result["physical_query"] = {"same_as_logical_query": True}
    else:
        # This is an argument-semantics experiment, not an assertion that the tool
        # accepts physical IDs. Do not change the mask, bond, protocol or result.
        alternate = [tool, "-g", "-ip", "-i", str(physical), "-d", f"bond{slot}"]
        result["physical_query"] = run_bond_query(alternate, tracer)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--role", required=True, choices=("P", "D"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--transport-library")
    args = parser.parse_args()
    report = {"role": args.role, "pid": os.getpid(), "env": {k: os.environ.get(k) for k in ENV_KEYS}, "probes": []}
    tracer = None
    if args.transport_library:
        report["configuration_visibility"] = configuration_visibility()
        tracer, report["file_tracer"] = available_file_tracer()
    output = Path(args.output)
    # Preserve the effective child environment even if the native SDK hangs.
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for user in (0, 1):
        events: list[dict[str, object]] = []
        probe = {"user": user, "events": events, "returncode": None, "timeout": False}
        command = [args.binary, str(user)]
        timeout = DEVICE_TIMEOUT_SECONDS
        if args.transport_library:
            command = [
                sys.executable,
                str(Path(__file__).with_name("a5_mooncake_init_probe.py")),
                "--library",
                args.transport_library,
                "--user",
                str(user),
            ]
            timeout = TRANSPORT_TIMEOUT_SECONDS
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            probe["pid"] = child.pid
            try:
                stdout, stderr = child.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                stdout, stderr = child.communicate()
                probe["timeout"] = True
            probe["returncode"] = child.returncode
        stdout_text = stdout.decode("utf-8", errors="replace")
        probe["stdout"] = stdout_text
        probe["stderr"] = stderr.decode("utf-8", errors="replace")
        for line in stdout_text.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and "event" in event:
                events.append(event)
        if args.transport_library:
            probe["bond_query"] = query_observed_bond(stdout_text, probe["pid"], events, tracer)
        report["probes"].append(probe)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("A5_DEVICE_MAPPING " + json.dumps({**report, "probes": [probe]}), flush=True)
    # Validation belongs to the parent, which can compare the two physical sets.


if __name__ == "__main__":
    main()
