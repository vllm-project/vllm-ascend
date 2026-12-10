# SPDX-License-Identifier: Apache-2.0
"""Verify that a repeated request hits UCM on a single Ascend NPU."""

import json
import time

import pytest
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

MODEL = "Qwen/Qwen3-0.6B"
BLOCK_SIZE = 128
pytestmark = pytest.mark.e2e_model(MODEL)


def _cached_prompt_tokens(client):
    # One complete KV block and one uncached token, independent of tokenization.
    response = client.completions.create(model="ucm-test", prompt=[42] * (BLOCK_SIZE + 1), max_tokens=1, temperature=0)
    return response.usage.prompt_tokens_details.cached_tokens


@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_ucm_prefix_cache(tmp_path):
    model = maybe_model_redirect(MODEL)
    store = tmp_path / "blocks"
    store.mkdir()
    config = tmp_path / "ucm.yaml"
    config.write_text(
        json.dumps(
            {
                "ucm_connectors": [
                    {
                        "ucm_connector_name": "UcmPipelineStore",
                        "ucm_connector_config": {
                            "store_pipeline": "Cache|Posix",
                            "storage_backends": str(store),
                            "cache_buffer_capacity_gb": 1,
                            "posix_io_engine": "psync",
                        },
                    }
                ],
                "use_layerwise": False,
                "enable_event_sync": True,
            }
        )
    )
    args = [
        "--served-model-name",
        "ucm-test",
        "--enforce-eager",
        "--tensor-parallel-size",
        "1",
        # With local prefix caching disabled, only UCM can supply cached tokens.
        "--no-enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--block-size",
        str(BLOCK_SIZE),
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "1",
        "--gpu-memory-utilization",
        "0.5",
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "UCMConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"UCM_CONFIG_FILE": str(config)},
            }
        ),
    ]
    env = {"ENABLE_UCM_PATCH": "1", "PYTHONHASHSEED": "42", "UCM_LOG_PATH": str(tmp_path / "logs")}
    with (
        RemoteOpenAIServer(model, args, env_dict=env, seed=42, server_host="127.0.0.1") as server,
        server.get_client(timeout=120) as client,
    ):
        assert _cached_prompt_tokens(client) == 0

        # Posix publishes the block by renaming its .tmp file after the asynchronous write.
        deadline = time.monotonic() + 60
        while not any(path.is_file() and not path.suffix for path in store.rglob("*")):
            if time.monotonic() >= deadline:
                pytest.fail("UCM did not publish the first request's KV block")
            time.sleep(0.1)

        assert _cached_prompt_tokens(client) > 0
