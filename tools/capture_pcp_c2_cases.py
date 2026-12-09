# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect PCP C2 shapes from a real model run, including spawned workers.

Usage:
    python tools/capture_pcp_c2_cases.py --output-dir /tmp/pcp-c2 -- \
        python -m vllm.entrypoints.cli.main serve MODEL [normal server options]

Run a workload, stop the server normally, then merge the per-process JSON files.
This temporary diagnostic records host tensor metadata only. It does not copy
tensor contents, synchronize the NPU, or claim compilation/accuracy measurements.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Install the hook through sitecustomize so spawn/exec workers inherit it too.
# Imports of the actual model/operator remain lazy until their normal owner loads
# them. No NPU imports or device initialization occur in this launcher.
_HOOK = r"""
import atexit
import builtins
import functools
import json
import os
import sys
import threading
from pathlib import Path

_OUTPUT = Path(__OUTPUT__)
_TARGET = "vllm_ascend.ops.triton.compressor.compressor_triton"
_original_import = builtins.__import__
_seen = set()
_lock = threading.RLock()


def _install():
    module = sys.modules.get(_TARGET)
    if module is None or not hasattr(module, "pack_pcp_c2_rows"):
        return
    original = module.pack_pcp_c2_rows
    if getattr(original, "_pcp_c2_capture", False):
        return

    @functools.wraps(original)
    def capture(kv, scores, send_indices, valid_mask, packed_output):
        case = {
            "tokens": int(kv.shape[0]),
            "send_rows": int(send_indices.numel()),
            "width": int(kv.shape[1]),
            "kv_stride": list(kv.stride()),
            "score_stride": list(scores.stride()),
        }
        key = json.dumps(case, sort_keys=True)
        with _lock:
            if key not in _seen:
                _seen.add(key)
                # Persist before execution so a normal server shutdown is not
                # required. One file per PID avoids collisions between ranks.
                temporary = _OUTPUT / ("cases-" + str(os.getpid()) + ".tmp")
                destination = temporary.with_suffix(".json")
                temporary.write_text(
                    json.dumps([json.loads(item) for item in sorted(_seen)], indent=2) + "\n"
                )
                temporary.replace(destination)
        return original(kv, scores, send_indices, valid_mask, packed_output)

    capture._pcp_c2_capture = True
    module.pack_pcp_c2_rows = capture


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    result = _original_import(name, globals, locals, fromlist, level)
    if name == _TARGET:
        with _lock:
            _install()
    return result


def _after_fork():
    global _lock
    _lock = threading.RLock()
    _seen.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
builtins.__import__ = _import
atexit.register(lambda: setattr(builtins, "__import__", _original_import))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Original model command, after --")
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide the original model command after --")
    if importlib.util.find_spec("sitecustomize") is not None:
        parser.error("existing sitecustomize detected; use an environment without a custom startup hook")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("cases-*.json")):
        parser.error("use a fresh output directory to keep captures from different runs separate")
    with tempfile.TemporaryDirectory(prefix="pcp-c2-capture-") as directory:
        hook_path = Path(directory) / "sitecustomize.py"
        hook_path.write_text(_HOOK.replace("__OUTPUT__", repr(str(output))))
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            value for value in (directory, environment.get("PYTHONPATH", "")) if value
        )
        print(f"Capturing PCP C2 metadata in {output}", flush=True)
        try:
            result = subprocess.run(command, env=environment, check=False)
        except KeyboardInterrupt:
            return 130
        if result.returncode == 0 and not any(output.glob("cases-*.json")):
            print("No PCP C2 calls captured; check PCP selection, worker environment and workload.", file=sys.stderr)
            return 2
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
