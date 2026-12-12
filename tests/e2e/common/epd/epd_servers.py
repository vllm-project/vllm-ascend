#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

"""Reusable EPD (encoder-prefill-decode) test server helpers."""

import copy
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import psutil
import regex as re

from tests.e2e.common.serving.remote_openai_server import ProcessTreeTermination, RemoteOpenAIServer

DISAGG_EPD_PROXY_SCRIPT = (
    Path(__file__).parent.parent.parent.parent.parent / "examples" / "disaggregated_encoder" / "disagg_epd_proxy.py"
)
_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 30
_OUTPUT_READER_JOIN_TIMEOUT_SECONDS = 5.0
_MAX_FORCED_SHUTDOWN_MESSAGES = 16
_MAX_DIAGNOSTIC_LENGTH = 2048
_FORCED_SHUTDOWN_DIAGNOSTIC = re.compile(
    r"\b(?:Process|Subprocess) manager: force killing remaining process"
    r"|\bDP server .+ did not exit within .+; force killing\."
)


class RemoteEPDServer(RemoteOpenAIServer):
    def _start_server(self, model: str, server_cmd: list[str], env_dict: dict[str, str] | None) -> None:
        """Subclasses override this method to customize server process launch"""
        raise NotImplementedError("RemoteEPDServer should use _start_server_with_prefix instead")

    def __init__(
        self,
        vllm_serve_args: list[str] | list[list[str]],
        server_host: str = "0.0.0.0",
        env_dict: dict[str, str] | None = None,
        max_wait_seconds: float | None = 2800,
        per_instance_env: list[dict[str, str]] | None = None,
        assert_clean_exit: bool = True,
    ) -> None:
        self._proc_list = []
        self.exit_codes: list[int | None] = []
        self.shutdown_results: dict[int, ProcessTreeTermination] = {}
        self._session_children: dict[int, dict[int, psutil.Process]] = {}
        self._output_threads: dict[int, list[threading.Thread]] = {}
        self._output_reader_errors: list[str] = []
        self._forced_shutdown_messages: dict[str, deque[str]] = {}
        self._terminated_instances: dict[int, int | None] = {}
        self._terminated = False
        self.assert_clean_exit = assert_clean_exit

        self.env_dict: dict[str, str] = {}
        if env_dict is not None:
            self.env_dict.update(env_dict)

        self.env_dict["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
        self.env_dict["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
        self.env_dict["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        self.vllm_serve_args_list = []
        self.health_url_list = []
        self.host = server_host

        if isinstance(vllm_serve_args, list):
            if not all(isinstance(item, list) for item in vllm_serve_args):
                args_copy = copy.deepcopy(vllm_serve_args)
                self.vllm_serve_args_list.append([str(arg) for arg in args_copy])
            else:
                self.vllm_serve_args_list = [
                    [str(arg) for arg in sublist] for sublist in copy.deepcopy(vllm_serve_args)
                ]
        else:
            raise RuntimeError("vllm_serves_args must be a list")

        if per_instance_env is not None and len(per_instance_env) != len(self.vllm_serve_args_list):
            raise ValueError(
                "per_instance_env must provide one dict per instance: "
                f"got {len(per_instance_env)}, expected {len(self.vllm_serve_args_list)}"
            )

        visible = self.env_dict.get("ASCEND_RT_VISIBLE_DEVICES", os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
        devices = [device.strip() for device in visible.split(",") if device.strip()]
        serve_arg_cmd = ["vllm", "serve"]
        deadline = time.monotonic() + (float(max_wait_seconds) if max_wait_seconds is not None else 2800.0)

        try:
            for i, vllm_serve_arg in enumerate(self.vllm_serve_args_list):
                if not any(
                    arg == "--shutdown-timeout" or arg.startswith("--shutdown-timeout=") for arg in vllm_serve_arg
                ):
                    vllm_serve_arg.extend(["--shutdown-timeout", str(_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS)])
                instance_env = dict(self.env_dict)
                overrides = per_instance_env[i] if per_instance_env is not None else {}
                if devices and i >= len(devices) and "ASCEND_RT_VISIBLE_DEVICES" not in overrides:
                    raise ValueError(f"No allocated NPU for EPD instance {i}")
                instance_env["ASCEND_RT_VISIBLE_DEVICES"] = devices[i] if i < len(devices) else str(i)
                instance_env.update({key: str(value) for key, value in overrides.items()})
                if "--port" not in vllm_serve_arg:
                    raise ValueError(f"instance {i} must specify --port: {vllm_serve_arg}")
                port_index = vllm_serve_arg.index("--port") + 1
                if port_index >= len(vllm_serve_arg):
                    raise ValueError(f"instance {i} must give a value after --port: {vllm_serve_arg}")
                try:
                    self.port = int(vllm_serve_arg[port_index])
                except ValueError as exc:
                    raise ValueError(
                        f"instance {i} has a non-integer --port value: {vllm_serve_arg[port_index]!r}"
                    ) from exc

                self.health_url_list.append(super().url_for("health"))
                self._start_server_with_prefix([*serve_arg_cmd, *vllm_serve_arg], instance_env, f"[VLLM_{i}] ")

                # Launch the next stage only when all its predecessors are
                # ready. Share the startup budget across the whole topology.
                super()._wait_for_multiple_servers(
                    [(self.host, url) for url in self.health_url_list],
                    timeout=max(0.0, deadline - time.monotonic()),
                    always_check_nodes=True,
                )
        except BaseException:
            # A later instance or the readiness wait can fail after earlier
            # instances already started. __enter__/__exit__ are not reached in
            # that case, so terminate here instead of leaking NPU-holding peers.
            self._terminate_server()
            raise

    def _poll(self) -> int | None:
        """Return the exit code of any instance that stopped during startup.

        _wait_for_multiple_servers() calls this while it polls /health. Returning
        None unconditionally would hide a crashed "vllm serve" until the startup
        timeout (2800 s by default) expires.
        """
        for proc in self._proc_list:
            result = proc.poll()
            if result is not None:
                return result
        return None

    def _observe_output_line(self, line: str, prefix: str) -> None:
        """Keep bounded evidence of forced shutdown performed inside vLLM."""
        if _FORCED_SHUTDOWN_DIAGNOSTIC.search(line):
            messages = self._forced_shutdown_messages.setdefault(prefix, deque(maxlen=_MAX_FORCED_SHUTDOWN_MESSAGES))
            messages.append(line.strip()[:_MAX_DIAGNOSTIC_LENGTH])

    def _read_output(self, pipe, prefix):
        with pipe:
            for line in iter(pipe.readline, ""):
                self._observe_output_line(line, prefix)
                print(f"{prefix}: {line}", end="")

    def _run_output_reader(self, pipe, prefix: str) -> None:
        try:
            self._read_output(pipe, prefix)
        except Exception as exc:
            # A reader that failed before EOF cannot rule out a forced shutdown.
            self._output_reader_errors.append(f"{prefix}{exc!r}"[:_MAX_DIAGNOSTIC_LENGTH])
            traceback.print_exc()

    def _start_server_with_prefix(
        self, server_cmd: list[str], env_dict: dict[str, str] | None, log_prefix: str
    ) -> None:
        env = os.environ.copy()
        if env_dict is not None:
            env.update(env_dict)
        proc = subprocess.Popen(
            server_cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        # Register the child before setting up readers so constructor failure
        # always tears down this process as well as earlier stages.
        self._proc_list.append(proc)
        self._session_children[proc.pid] = {}
        readers: list[threading.Thread] = []
        self._output_threads[proc.pid] = readers
        pipes = (proc.stdout, proc.stderr)
        try:
            for pipe in pipes:
                reader = threading.Thread(target=self._run_output_reader, args=(pipe, log_prefix), daemon=True)
                reader.start()
                readers.append(reader)
        except BaseException:
            # Started readers own their pipes and are joined during teardown.
            for pipe in pipes[len(readers) :]:
                if pipe is not None:
                    pipe.close()
            raise

    def _join_output_readers(self, proc) -> None:
        """Drain shutdown diagnostics before a caller inspects the termination evidence."""
        deadline = time.monotonic() + _OUTPUT_READER_JOIN_TIMEOUT_SECONDS
        for thread in getattr(self, "_output_threads", {}).get(proc.pid, ()):
            thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def _terminate_servers(self) -> list[int | None]:
        """Kill server processes and their children, returning their exit codes.

        Idempotent: after the first stop the recorded exit codes are returned
        unchanged. This matters on the failure path, where the readiness wait and
        the constructor both ask for cleanup: signalling an already-reaped pid a
        second time could hit a pid recycled by the OS.
        """
        if self._terminated:
            for proc in self._proc_list:
                self._join_output_readers(proc)
            return self.exit_codes
        print("vllm instance is stopping")
        # Drain consumers before their producers, while keeping codes in
        # launch order for callers that index the E/P/D instances.
        self.exit_codes = [None] * len(self._proc_list)
        for index in reversed(range(len(self._proc_list))):
            self.exit_codes[index] = self.terminate_instance(index)
        self._terminated = True
        return self.exit_codes

    def _terminate_server(self) -> None:
        """Override the framework hook; the exit codes are exposed through stop()."""
        self._terminate_servers()

    def _remaining_descendants(self, proc: subprocess.Popen) -> list[psutil.Process]:
        """Recover reparented workers from this launch's private session."""
        known = getattr(self, "_session_children", {}).get(proc.pid)
        if known is None:
            return []
        members = {}
        for pid in psutil.pids():
            if pid == proc.pid:
                continue
            try:
                if os.getsid(pid) == proc.pid:
                    worker = psutil.Process(pid)
                    # Check membership again after capturing the process identity.
                    if os.getsid(pid) == proc.pid:
                        members[pid] = worker
            except (ProcessLookupError, PermissionError, psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        # If the root PID already belongs to another process, its new session
        # isn't ours. Keep only the psutil identities recorded before exit.
        if proc.poll() is None or not psutil.pid_exists(proc.pid):
            known.update(members)
        return list(known.values())

    def instance_pids(self, *, include_children: bool = False) -> list[int]:
        """Return roots, optionally including live and recorded descendants."""
        pids = dict.fromkeys(proc.pid for proc in self._proc_list)
        if include_children:
            for result in self.shutdown_results.values():
                pids.update(dict.fromkeys(result.pids))
            for proc in self._proc_list:
                if proc.pid in self.shutdown_results:
                    continue
                try:
                    if proc.poll() is not None:
                        pids.update(dict.fromkeys(child.pid for child in self._remaining_descendants(proc)))
                        continue
                    children = psutil.Process(proc.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    continue
                known = getattr(self, "_session_children", {}).get(proc.pid)
                if known is not None:
                    known.update((child.pid, child) for child in children)
                pids.update(dict.fromkeys(child.pid for child in children))
        return list(pids)

    def terminate_instance(self, index: int) -> int | None:
        """Stop one instance; a second call returns the recorded exit code."""
        terminated = getattr(self, "_terminated_instances", {})
        self._terminated_instances = terminated
        if index in terminated:
            self._join_output_readers(self._proc_list[index])
            return terminated[index]
        proc = self._proc_list[index]
        result = self._terminate_process_tree(proc)
        if result is not None:
            self.shutdown_results[proc.pid] = result
        try:
            code = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            code = None
        self._join_output_readers(proc)
        self._terminated_instances[index] = code
        return code

    def stop(self) -> list[int | None]:
        """Stop every instance and return their exit codes."""
        return self._terminate_servers()

    def assert_no_forced_shutdown(self) -> None:
        """Reject forced or incomplete shutdown while allowing expected failure exit codes."""
        for proc in self._proc_list:
            self._join_output_readers(proc)
        still_alive = [(index, proc.pid) for index, proc in enumerate(self._proc_list) if proc.poll() is None]
        if still_alive:
            raise AssertionError(f"server processes still alive after shutdown (index, pid): {still_alive}")
        killed = {pid for result in self.shutdown_results.values() for pid in result.killed_pids}
        killed.update(
            pid
            for result in self.shutdown_results.values()
            for pid, code in result.exit_codes.items()
            if code == -signal.SIGKILL
        )
        killed.update(proc.pid for proc in self._proc_list if proc.poll() == -signal.SIGKILL)
        if killed:
            raise AssertionError(f"server process tree required SIGKILL during shutdown (pids): {sorted(killed)}")
        alive = [pid for result in self.shutdown_results.values() for pid in result.alive_pids]
        if alive:
            raise AssertionError(f"server descendants still alive after shutdown (pids): {alive}")
        pending_readers = [
            pid
            for pid, threads in getattr(self, "_output_threads", {}).items()
            if any(thread.is_alive() for thread in threads)
        ]
        if pending_readers:
            raise AssertionError(f"server output readers did not finish after shutdown (pids): {pending_readers}")
        if getattr(self, "_output_reader_errors", None):
            raise AssertionError(f"server output readers failed: {self._output_reader_errors}")
        diagnostics = [
            f"{prefix}{line}"
            for prefix, lines in getattr(self, "_forced_shutdown_messages", {}).items()
            for line in lines
        ]
        if diagnostics:
            raise AssertionError(f"vLLM internally forced process shutdown: {diagnostics}")

    def _assert_clean_shutdown(self) -> None:
        """Reject forced or incomplete tree shutdown even when roots exit cleanly."""
        self.assert_no_forced_shutdown()
        allowed_exit_codes = {0, -signal.SIGTERM}
        unexpected = [(index, code) for index, code in enumerate(self.exit_codes) if code not in allowed_exit_codes]
        if unexpected:
            raise AssertionError(f"unexpected server exit codes (index, code): {unexpected}")
        unexpected_children = [
            (pid, code)
            for result in self.shutdown_results.values()
            for pid, code in result.exit_codes.items()
            if pid != result.root_pid and code is not None and code not in allowed_exit_codes
        ]
        if unexpected_children:
            raise AssertionError(f"unexpected server descendant exit codes (pid, code): {unexpected_children}")

    def __enter__(self):
        """Context manager entry point."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop processes and verify exit. The caller owns any shared EC directories."""
        self._terminate_server()
        # Never mask an exception raised inside the ``with`` block with a teardown assertion.
        if exc_type is None and getattr(self, "assert_clean_exit", True):
            self._assert_clean_shutdown()


class DisaggEpdProxy(RemoteEPDServer):
    script = DISAGG_EPD_PROXY_SCRIPT
    health_endpoint = "health"

    def __init__(
        self,
        proxy_args: list[str] | str | None = None,
        env_dict: dict[str, str] | None = None,
        server_host: str = "0.0.0.0",
        max_wait_seconds: float | None = 2800,
        assert_clean_exit: bool = True,
    ) -> None:
        if proxy_args is None:
            proxy_args_list: list[str] = []
        elif isinstance(proxy_args, str):
            proxy_args_list = shlex.split(proxy_args)
        else:
            proxy_args_list = proxy_args

        self.proxy_args = proxy_args_list
        self.env_dict: dict[str, str] = {}
        if env_dict is not None:
            self.env_dict.update(env_dict)
        self._proc_list = list()
        self.exit_codes: list[int | None] = []
        self.shutdown_results: dict[int, ProcessTreeTermination] = {}
        self._session_children: dict[int, dict[int, psutil.Process]] = {}
        self._output_threads: dict[int, list[threading.Thread]] = {}
        self._output_reader_errors: list[str] = []
        self._forced_shutdown_messages: dict[str, deque[str]] = {}
        self._terminated = False
        self.assert_clean_exit = assert_clean_exit
        self.host = server_host

        # Validate the port before launching: when the argument list is rejected
        # the context manager is never entered, so a started proxy would leak.
        if "--port" not in self.proxy_args:
            raise ValueError(f"proxy args must include --port: {self.proxy_args}")
        port_index = self.proxy_args.index("--port") + 1
        if port_index >= len(self.proxy_args):
            raise ValueError(f"proxy args must give a value after --port: {self.proxy_args}")
        try:
            self.port = int(self.proxy_args[port_index])
        except ValueError as exc:
            raise ValueError(f"proxy --port value is not an integer: {self.proxy_args[port_index]!r}") from exc

        print(f"proxy param is: {self.proxy_args}")
        proxy_cmd = [sys.executable, str(self.script), *self.proxy_args]
        timeout_value = float(max_wait_seconds) if max_wait_seconds is not None else 2800.0
        try:
            self._start_server_with_prefix(proxy_cmd, self.env_dict, "[PROXY] ")
            super()._wait_for_multiple_servers([(self.host, self.url_for(self.health_endpoint))], timeout=timeout_value)
        except BaseException:
            self._terminate_server()
            raise

    def __enter__(self):
        """Context manager entry point."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point - reuse the base teardown and verification."""
        super().__exit__(exc_type, exc_val, exc_tb)


class LayerwiseEpdProxy(DisaggEpdProxy):
    """Apply the same readiness, teardown and exit checks to the layerwise proxy."""

    script = (
        DISAGG_EPD_PROXY_SCRIPT.parents[1] / "epd_disaggregated" / "epd_load_balance_proxy_layerwise_server_example.py"
    )
    health_endpoint = "healthcheck"
