# SPDX-License-Identifier: Apache-2.0
"""Discover DeepSeek A5 P/D endpoints when HIXL CLI table generation fails."""

import gzip
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import regex as re


def _probe_device(ordinal: int, count: int, state: Path) -> None:
    # Import the NPU runtime only in the child, after setting the full device mask.
    import torch
    import torch_npu  # noqa: F401
    from mooncake.engine import TransferEngine  # type: ignore[import-not-found]
    from vllm.platforms import current_platform

    if torch.npu.device_count() != count:
        raise RuntimeError(f"Expected {count} visible NPUs for DeepSeek HIXL discovery")
    torch.npu.set_device(ordinal)
    physical = current_platform.visible_device_id_to_physical_device_id(ordinal)
    engine = TransferEngine()
    state.write_text("initializing")
    status = engine.initialize(os.environ["VLLM_HOST_IP"], "P2PHANDSHAKE", "ascend", "")
    if status != 0:
        raise RuntimeError(f"Mooncake initialization failed on NPU {physical}: {status}")
    state.write_text(str(physical))
    del engine


def _read_table(logs: Path) -> dict:
    """Read one complete indexed list after the probe has flushed its CANN logs."""
    pattern = re.compile(
        r"LogEndpointList:\s*\[(\d+)\]\s+protocol=(\w+),\s*comm_id=(\w+),\s*placement=(\w+),\s*"
        r"plane=(\w*),\s*dst_eid=(\w*),\s*net_instance_id=([^,\s]+)$"
    )
    entries = {}
    networks = set()
    for path in logs.rglob("*"):
        if not path.is_file() or path.suffix not in (".log", ".gz"):
            continue
        with gzip.open(path, "rt", errors="replace") if path.suffix == ".gz" else path.open(errors="replace") as stream:
            for line in stream:
                # HIXL also logs summaries from a separate [EndpointGenerator] logger.
                if "LogEndpointList:" not in line or "[EndpointGenerator]" in line:
                    continue
                match = pattern.search(line.rstrip())
                if not match:
                    raise ValueError(f"Unrecognized HIXL endpoint record in {path}")
                index, protocol, eid, placement, plane, dst, network = match.groups()
                if int(index) in entries:
                    raise ValueError(f"Duplicate HIXL endpoint index {index} in {logs}")
                networks.add(network)
                ep = {"protocol": protocol, "comm_id": eid, "placement": placement}
                if plane:
                    ep["plane"] = plane
                if dst:
                    ep["dst_eid"] = dst
                entries[int(index)] = ep
    if len(networks) != 1 or sorted(entries) != list(range(len(entries))):
        raise ValueError(f"Incomplete or inconsistent HIXL endpoint logs in {logs}")
    return {"version": "1.3", "net_instance_id": networks.pop(), "endpoint_list": [entries[i] for i in sorted(entries)]}


def _run_probe(directory: Path, env: dict[str, str], ordinal: int, count: int) -> None:
    for attempt in (1, 2):
        work = directory / f"probe-{ordinal}-{attempt}"
        logs = work / "plogs"
        logs.mkdir(parents=True)
        state = work / "state"
        args = [sys.executable, "-m", __name__, str(ordinal), str(count), str(state)]
        child = subprocess.Popen(args, env={**env, "ASCEND_PROCESS_LOG_PATH": str(logs)}, start_new_session=True)
        try:
            status = child.wait(timeout=180)
        except BaseException as error:
            # A cancelled test must also release the probe's NPU and listener.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
            if not isinstance(error, subprocess.TimeoutExpired) or attempt == 2:
                raise
            if not state.exists() or state.read_text() != "initializing":
                raise
            print(f"Retrying timed-out Mooncake initialization for ordinal {ordinal}", flush=True)
            continue
        if status:
            raise subprocess.CalledProcessError(status, args)
        physical = int(state.read_text())
        table = _read_table(logs)
        (directory / f"local_comm_res_{ordinal}_{physical}.json").write_text(json.dumps(table))
        return


def generate_probe_tables(directory: Path, environment: dict[str, str], device_count: int) -> None:
    """Keep automatic discovery and verbose GE logging confined to short-lived probe processes."""
    levels = [x for x in environment.get("ASCEND_MODULE_LOG_LEVEL", "").split(":") if x and not x.startswith("GE=")]
    env = {
        **environment,
        "VLLM_HOST_IP": environment.get("VLLM_HOST_IP") or environment.get("HCCL_IF_IP") or "127.0.0.1",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "ASCEND_MODULE_LOG_LEVEL": ":".join([*levels, "GE=0"]),
        "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
    }
    for ordinal in range(device_count):
        _run_probe(directory, env, ordinal, device_count)


if __name__ == "__main__":
    _probe_device(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
