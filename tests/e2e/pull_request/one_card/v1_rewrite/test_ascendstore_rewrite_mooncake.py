# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import shlex
from pathlib import Path

import pytest
from vllm.tokenizers import get_tokenizer
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_ports_list

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemoteOpenAIServer
from tests.e2e.pull_request.ascendstore_v1_benchmark import (
    BLOCK_SIZE,
    MODEL,
    assert_prompt_sources,
    make_requests,
    reset_local_prefix_cache,
    run_benchmark,
)


@pytest.mark.e2e_model(MODEL)
def test_whole_block_mooncake_round_trip(tmp_path: Path) -> None:
    model = maybe_model_redirect(MODEL)
    tokenizer = get_tokenizer(model)
    prompt_tokens = 2 * BLOCK_SIZE + 1
    samples = make_requests(tokenizer, "rewrite-smoke", count=1, prompt_tokens=prompt_tokens, output_tokens=8)
    master_port, metrics_port, server_port = get_open_ports_list(3)
    pool_config = MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": 1 << 30,
            "local_buffer_size": 64 << 20,
        },
        master_port=master_port,
        metrics_port=metrics_port,
    )
    transfer = {
        "kv_connector": "AscendStoreRewriteConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"backend": "mooncake"},
    }
    args = shlex.split(f"""
        --host 127.0.0.1 --port {server_port} --served-model-name {MODEL}
        --dtype bfloat16 --block-size {BLOCK_SIZE} --max-model-len 1024 --max-num-batched-tokens 1024
        --max-num-seqs 1 --gpu-memory-utilization 0.8 --enable-prefix-caching --prefix-caching-hash-algo sha256
        --enforce-eager --no-enable-chunked-prefill --no-async-scheduling --seed 42
    """) + ["--kv-transfer-config", json.dumps(transfer)]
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
            cold = run_benchmark(server, tokenizer, samples)
            assert_prompt_sources(cold, external=False, request_count=1, prompt_tokens=prompt_tokens)
            reset_local_prefix_cache(server)
            warm = run_benchmark(server, tokenizer, samples)
            assert_prompt_sources(warm, external=True, request_count=1, prompt_tokens=prompt_tokens)
            assert warm["generated_texts"] == cold["generated_texts"]
