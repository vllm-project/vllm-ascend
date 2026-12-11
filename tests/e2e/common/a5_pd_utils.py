# SPDX-License-Identifier: Apache-2.0
"""Shared four-device A5 P/D startup and HIXL discovery from PR #22314."""

import os
import tempfile
from pathlib import Path

import pytest
import requests
from vllm.utils.network_utils import get_ip

from tests.e2e.common.glm53flash_comm_res import comm_resource_signature, prepare_comm_resources
from tests.e2e.common.multi_node.utils import get_net_interface
from tests.e2e.conftest import RemotePDServer


def serving_env():
    # Match the shared PD helper's Mooncake library lookup and the distributed
    # launcher's NIC binding. HTTP clients can still use loopback.
    host_ip = os.environ.get("VLLM_HOST_IP") or os.environ.get("HCCL_IF_IP") or get_ip()
    interface = get_net_interface(host_ip)
    # HIXL uses the CANN GE logging module. Preserve other module settings.
    log_levels = [
        item
        for item in os.environ.get("ASCEND_MODULE_LOG_LEVEL", "").split(":")
        if item and item.partition("=")[0] != "GE"
    ]
    env = {
        "LD_LIBRARY_PATH": f"/usr/local/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "ASCEND_MODULE_LOG_LEVEL": ":".join([*log_levels, "GE=1"]),
        # Keep serving plogs on disk, outside the Actions console log limit.
        "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        "VLLM_HOST_IP": host_ip,
        "HCCL_IF_IP": host_ip,
        "HCCL_SOCKET_IFNAME": interface,
        "GLOO_SOCKET_IFNAME": interface,
        "TP_SOCKET_IFNAME": interface,
    }
    # A runner may supply physical endpoint resources. Do not replace them
    # with auto-discovery, as in run_pd_disaggregation's A5 setup.
    if not any(name in os.environ for name in ("ASCEND_LOCAL_COMM_RES", "ASCEND_GLOBAL_RESOURCE_CONFIG")):
        env["ASCEND_LOCAL_COMM_RES"] = '{"version":"1.3"}'
    transport_keys = (
        "ASCEND_LOCAL_COMM_RES",
        "ASCEND_GLOBAL_RESOURCE_CONFIG",
        "MC_ASCEND_GLOBAL_RESOURCE_CONFIG",
        "HCCL_INTRA_ROCE_ENABLE",
        "TEST_MF_TRANSPORT_FULL_MESH",
        "ASCEND_MODULE_LOG_LEVEL",
        "ASCEND_SLOG_PRINT_TO_STDOUT",
    )
    print(
        "A5 PD communication setup:",
        {
            "host_ip": host_ip,
            "interface": interface,
            **{key: env.get(key, os.environ.get(key)) for key in transport_keys},
        },
        flush=True,
    )
    return env


@pytest.fixture(name="hixl_log_envs")
def hixl_log_envs_fixture(tmp_path, eager):
    # The existing selected-tests artifact step collects this prefix, even
    # after a test failure. A fresh directory isolates each parametrized case.
    runner_temp = os.environ.get("RUNNER_TEMP")
    mode = "eager" if eager else "graph-prefix"
    log_root = (
        Path(tempfile.mkdtemp(prefix=f"selected-tests-a5-pd-hixl-{mode}-", dir=runner_temp))
        if runner_temp
        else tmp_path
    )
    environments = []
    for role in ("prefill", "decode"):
        path = log_root / role
        path.mkdir(parents=True, exist_ok=True)
        environments.append({"ASCEND_PROCESS_LOG_PATH": str(path)})
    print("A5 PD HIXL log directories:", environments, flush=True)
    return environments


@pytest.fixture(scope="module", name="resolve_pd_resources")
def resolve_pd_resources_fixture(tmp_path_factory):
    # Discover lazily, after the test has waited for free NPU memory. Each job
    # runs both parameterizations in this worker and owns one resource set.
    signature = None
    resources = None
    discovery_error: Exception | None = None

    def resolve(environment):
        nonlocal signature, resources, discovery_error
        current = comm_resource_signature(environment)
        if signature is not None:
            assert current == signature, "A5 PD device allocation or communication environment changed between modes"
            if discovery_error is not None:
                raise RuntimeError("Shared A5 PD resource discovery failed") from discovery_error
            assert resources is not None
            print(f"A5 PD: reusing verified HIXL resources from {resources}", flush=True)
            return resources

        runner_temp = os.environ.get("RUNNER_TEMP")
        root = (
            Path(tempfile.mkdtemp(prefix="selected-tests-a5-pd-hixl-shared-", dir=runner_temp))
            if runner_temp
            else tmp_path_factory.mktemp("a5-pd-hixl-shared")
        )
        signature = current
        try:
            resources = prepare_comm_resources(root / "discovery", environment)
        except Exception as error:
            discovery_error = error
            raise
        return resources

    return resolve


class A5PDServer(RemotePDServer):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A constructor failure never enters the context manager.
            self._terminate_server()
            raise


def rpc(url, method, *args):
    response = requests.post(url + "/collective_rpc", json={"method": method, "args": list(args)}, timeout=60)
    response.raise_for_status()
    return [
        item for result in response.json()["results"] for item in (result if isinstance(result, list) else [result])
    ]
