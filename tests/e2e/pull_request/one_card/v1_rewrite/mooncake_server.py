# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vllm.utils.network_utils import get_open_ports_list

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemoteOpenAIServer
from tests.e2e.pull_request.ascendstore_v1_benchmark import BLOCK_SIZE, MODEL


@contextmanager
def serve_mooncake(
    tmp_path: Path,
    model: str,
    connector: str,
    *,
    max_len: int = 1024,
    max_seqs: int = 1,
    pool_bytes: int = 1 << 30,
    buffer_bytes: int = 64 << 20,
    worker_extension: str | None = None,
) -> Iterator[RemoteOpenAIServer]:
    master_port, metrics_port, server_port, lookup_port = get_open_ports_list(4)
    pool_config = MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": pool_bytes,
            "local_buffer_size": buffer_bytes,
        },
        master_port=master_port,
        metrics_port=metrics_port,
    )
    transfer: dict[str, Any] = {
        "kv_connector": connector,
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"backend": "mooncake"},
    }
    if connector == "AscendStoreConnector":
        transfer["kv_connector_extra_config"]["lookup_rpc_port"] = lookup_port
    args = shlex.split(f"""
        --host 127.0.0.1 --port {server_port} --served-model-name {MODEL}
        --dtype bfloat16 --block-size {BLOCK_SIZE} --max-model-len {max_len} --max-num-batched-tokens {max_len}
        --max-num-seqs {max_seqs} --gpu-memory-utilization 0.8 --enable-prefix-caching --prefix-caching-hash-algo sha256
        --enforce-eager --no-enable-chunked-prefill --no-async-scheduling --seed 42
    """) + ["--kv-transfer-config", json.dumps(transfer)]
    if worker_extension:
        args.extend(("--worker-extension-cls", worker_extension))
    with SingleNodeMooncakeManager(pool_config, f"{tmp_path.name}-{master_port}") as pool:
        env = {
            **pool.server_envs,
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_KV_CACHE_LAYOUT": "NHD",
            "VLLM_SERVER_DEV_MODE": "1",
        }
        with RemoteOpenAIServer(
            model, args, server_host="127.0.0.1", server_port=server_port, auto_port=False, env_dict=env
        ) as server:
            yield server
