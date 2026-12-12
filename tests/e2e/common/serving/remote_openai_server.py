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

"""Reusable vLLM OpenAI server process helper for end-to-end tests."""

import contextlib
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import openai
import psutil
import requests
from requests.exceptions import RequestException

from tests.e2e.common.multi_node.internal_dp.multi_node_config import DisaggregatedPrefillCfg, NodeInfo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessTreeTermination:
    """Shutdown evidence, including workers whose exit code is unavailable.

    Non-child processes can disappear without an observable exit code after
    their parent reaps them. Their code is None; forced kills are always
    recorded independently of whether an exit code can be collected.
    """

    root_pid: int
    pids: tuple[int, ...]
    exit_codes: dict[int, int | None]
    killed_pids: tuple[int, ...]
    alive_pids: tuple[int, ...]


def _process_is_alive(process: psutil.Process) -> bool:
    with contextlib.suppress(psutil.NoSuchProcess):
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    return False


class RemoteOpenAIServer:
    DUMMY_API_KEY = "token-abc123"  # vLLM's OpenAI server does not need API key

    def _start_server(self, model: str, server_cmd: list[str], env_dict: dict[str, str] | None) -> None:
        """Subclasses override this method to customize server process launch"""
        env = os.environ.copy()
        # the current process might initialize npu,
        # to be safe, we should use spawn method
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if env_dict is not None:
            env.update(env_dict)
        logger.info("Starting server with command: %s", " ".join(server_cmd))
        self.proc: subprocess.Popen = subprocess.Popen(
            server_cmd,
            env=env,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )

    def __init__(
        self,
        model: str,
        vllm_serve_args: list[str] | str,
        *,
        server_host: str = "0.0.0.0",
        server_port: int = 8080,
        env_dict: dict[str, str] | None = None,
        seed: int | None = None,
        auto_port: bool = True,
        nodes_info: list[NodeInfo] | None = None,
        disaggregated_prefill: DisaggregatedPrefillCfg | None = None,
        proxy_port: int | None = None,
        max_wait_seconds: float | None = None,
        override_hf_configs: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(vllm_serve_args, str):
            vllm_serve_args = shlex.split(vllm_serve_args)
        else:
            vllm_serve_args = ["vllm", "serve", model, *vllm_serve_args]
        if auto_port:
            from vllm.utils.network_utils import get_open_port

            if "-p" in vllm_serve_args or "--port" in vllm_serve_args:
                raise ValueError("You have manually specified the port when `auto_port=True`.")

            # No need for a port if using unix sockets
            if "--uds" not in vllm_serve_args:
                # Don't mutate the input args
                vllm_serve_args = vllm_serve_args + ["--port", str(get_open_port())]
        if seed is not None:
            if "--seed" in vllm_serve_args:
                raise ValueError(f"You have manually specified the seed when `seed={seed}`.")

            vllm_serve_args = vllm_serve_args + ["--seed", str(seed)]

        if override_hf_configs is not None:
            vllm_serve_args = vllm_serve_args + ["--hf-overrides", json.dumps(override_hf_configs)]

        self.host = str(server_host)
        self.port = int(server_port)
        # for multi-nodes test
        self.nodes_info = nodes_info
        self.disaggregated_prefill = disaggregated_prefill
        self.cur_index = os.getenv("LWS_WORKER_INDEX", 0)
        self.proxy_port = proxy_port

        self._start_server(model, vllm_serve_args, env_dict)
        max_wait_seconds = max_wait_seconds or 2800
        if self.disaggregated_prefill:
            assert proxy_port is not None, "for disaggregated_prefill, proxy port must be provided"
            self._wait_for_server_pd(timeout=max_wait_seconds)
        else:
            self._wait_for_multiple_servers([(self.host, self.url_for("health"))], timeout=max_wait_seconds)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._terminate_server()

    def _poll(self) -> int | None:
        """Subclasses override this method to customize process polling"""
        return self.proc.poll()

    def hang_until_terminated(self, url) -> None:
        """
        Wait until the server process terminates.
        This is for headless mode, where the api server
        process only exists in the leader node.
        """
        logger.info("Hanging until server process terminates...")
        client = requests
        try:
            while True:
                try:
                    resp = client.get(url, timeout=5)
                    if resp.status_code != 200:
                        break
                    time.sleep(5)
                except Exception:
                    break
        finally:
            self._terminate_server()

    def _wait_for_server_pd(self, timeout: float):
        # Wait for all api_server nodes ready
        assert self.nodes_info is not None, "cluster info must be provided"
        proxy_port = self.proxy_port

        def url_health(ip: str, port: int) -> str:
            return f"http://{ip}:{port}/health"

        targets = [
            (node_info.ip, url_health(node_info.ip, self.port))
            for node_info in self.nodes_info
            if not node_info.headless
        ]

        # Wait for proxy ready
        master_node = self.nodes_info[0]
        url_proxy = f"http://{master_node.ip}:{proxy_port}/healthcheck"

        # Wait for master node proxy first
        self._wait_for_multiple_servers([(master_node.ip, url_proxy)], timeout=timeout)

        # Then wait for all api_server nodes
        self._wait_for_multiple_servers(targets=targets, timeout=timeout)

    def _wait_for_multiple_servers(
        self, targets, timeout: float, log_interval: float = 30.0, always_check_nodes: bool = False
    ):
        """
        targets: List[(node_ip, url)]
        log_interval
        """
        start = time.monotonic()
        client = requests

        # Key by (node_ip, url): several servers may share one IP (e.g. the
        # single-node PD/EPD modes start multiple engines on 127.0.0.1), so a
        # plain-IP key would collapse their readiness state together and make
        # the timeout message report an empty not-ready list.
        ready = {(node_ip, url): False for node_ip, url in targets}

        last_log_time = 0.0

        while True:
            now = time.monotonic()
            result = self._poll()
            if result is not None:
                self._terminate_server()
                raise RuntimeError(f"Server exited unexpectedly during startup (exit code {result}).")
            all_ready = True
            should_log = (now - last_log_time) >= log_interval

            for node_ip, url in targets:
                if ready[(node_ip, url)] and not always_check_nodes:
                    continue

                try:
                    resp = client.get(url, timeout=min(5.0, max(timeout - (time.monotonic() - start), 0.01)))
                    if resp.status_code == 200:
                        ready[(node_ip, url)] = True
                        logger.info("[READY] Node %s: %s is ready.", node_ip, url)
                    else:
                        ready[(node_ip, url)] = False
                        all_ready = False
                        if should_log:
                            logger.debug("[WAIT] %s: HTTP %s", url, resp.status_code)
                except RequestException:
                    ready[(node_ip, url)] = False
                    all_ready = False
                    if should_log:
                        logger.debug("[WAIT] %s: connection failed", url)

            if should_log:
                last_log_time = now

            if all_ready:
                break

            if time.monotonic() - start >= timeout:
                not_ready_nodes = [url for (_, url), ok in ready.items() if not ok]
                self._terminate_server()
                raise RuntimeError(
                    f"Timeout: these nodes did not become ready: {not_ready_nodes} in time: {timeout}s"
                ) from None

            time.sleep(min(5.0, max(0.0, timeout - (time.monotonic() - start))))

    @property
    def url_root(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _terminate_server(self) -> None:
        """Subclasses override this method to customize server process termination"""
        self._terminate_process_tree(self.proc)

    def _remaining_descendants(self, proc: subprocess.Popen) -> list[psutil.Process]:
        """Subclasses with isolated sessions can recover workers after the parent exits."""
        return []

    def _terminate_process_tree(
        self,
        proc: subprocess.Popen,
        *,
        parent_timeout: float = 60,
        child_timeout: float = 10,
        kill_timeout: float = 10,
    ) -> ProcessTreeTermination:
        """Stop a recursive process tree and retain any SIGKILL escalation."""
        children: dict[int, psutil.Process] = {}
        exit_codes: dict[int, int | None] = {proc.pid: proc.poll()}
        killed_pids: list[int] = []

        # Never resolve an already reaped PID to a new process. Popen also
        # checks for exit before signalling its own child.
        if exit_codes[proc.pid] is None:
            with contextlib.suppress(psutil.NoSuchProcess):
                children.update((child.pid, child) for child in psutil.Process(proc.pid).children(recursive=True))
            proc.terminate()
            try:
                exit_codes[proc.pid] = proc.wait(timeout=parent_timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                killed_pids.append(proc.pid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    exit_codes[proc.pid] = proc.wait(timeout=kill_timeout)

        # Include orphans and workers started during the parent's drain.
        children.update((child.pid, child) for child in self._remaining_descendants(proc))
        exit_codes.update(dict.fromkeys(children))
        # Process.wait() uses a numeric PID. Check the recorded identity first
        # to avoid reaping an unrelated child that reused a former worker PID.
        waitable = [child for child in children.values() if child.is_running()]
        for child in waitable:
            with contextlib.suppress(psutil.NoSuchProcess):
                if _process_is_alive(child):
                    child.terminate()

        gone, still_alive = psutil.wait_procs(waitable, timeout=child_timeout)
        for child in gone:
            exit_codes[child.pid] = child.returncode

        for child in still_alive:
            with contextlib.suppress(psutil.NoSuchProcess):
                if _process_is_alive(child):
                    child.kill()
                    killed_pids.append(child.pid)
        gone, _ = psutil.wait_procs(still_alive, timeout=kill_timeout)
        for child in gone:
            exit_codes[child.pid] = child.returncode

        alive_pids = [proc.pid] if proc.poll() is None else []
        alive_pids.extend(child.pid for child in children.values() if _process_is_alive(child))
        return ProcessTreeTermination(
            root_pid=proc.pid,
            pids=tuple(exit_codes),
            exit_codes=exit_codes,
            killed_pids=tuple(killed_pids),
            alive_pids=tuple(alive_pids),
        )

    def url_for(self, *parts: str) -> str:
        return self.url_root + "/" + "/".join(parts)

    def get_client(self, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = 600
        return openai.OpenAI(
            base_url=self.url_for("v1"),
            api_key=self.DUMMY_API_KEY,
            max_retries=0,
            **kwargs,
        )

    def get_async_client(self, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = 600
        return openai.AsyncOpenAI(base_url=self.url_for("v1"), api_key=self.DUMMY_API_KEY, max_retries=0, **kwargs)
