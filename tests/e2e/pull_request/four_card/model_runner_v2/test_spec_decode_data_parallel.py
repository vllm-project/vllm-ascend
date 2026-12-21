# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""DSpark speculative decoding under DP with Model Runner V2."""

import faulthandler
import os
import threading
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

DEEPSEEK_V4_DSPARK_MODEL = os.environ.get(
    "DEEPSEEK_V4_DSPARK_MODEL_PATH",
    "UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test",
)

PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

DATA_PARALLEL_SIZE = 2
# 16,388 = lcm(16,384) + 4; DSpark trims the final lcm block, so 16,384 is a
# guaranteed 0-hit workload. See expected_hit_token_count().
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Perf prompt: two lcm blocks plus a tail -> 32,768 / 36,408 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# Chunked prefill cap: 2048 = 16 blocks of 128, keeps the activation peak low.
POOL_BATCHED_TOKENS = 2048

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        standalone_dram_size="40GB",  # DP2 x TP2 x 10GB
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )


CASE_NAME = "dsv4_dp2_pool_watch"


class PoolTraceWorker:
    """Temporary PR #25751 diagnostics, installed only in the pool leg's worker processes."""

    def init_worker_extension(self):
        # Import after device initialization so the parent does not load the NPU worker stack.
        from vllm.v1.worker.gpu import model_runner

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
        from vllm_ascend.models.deepseek_v4.model import DeepseekV4Model
        from vllm_ascend.worker.v2.model_runner import NPUModelRunner
        from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

        tag = f"[DSV4_POOL_TRACE dp={self.parallel_config.data_parallel_rank} rank={self.rank} pid={os.getpid()}]"
        history = deque(maxlen=128)
        step = 0
        last_step = None

        def watch():
            dumped = None
            while True:
                time.sleep(5)
                started = last_step
                if started is None or started == dumped or time.monotonic() - started < 60:
                    continue
                dumped = started
                print(f"{tag} no new step for 60s, recent events (monotonic seconds):", flush=True)
                for line in history.copy():
                    print(f"{tag} {line}", flush=True)
                faulthandler.dump_traceback(all_threads=True)

        def trace(owner, name, label):
            original = getattr(owner, name)

            @wraps(original)
            def traced(*args, **kwargs):
                nonlocal step, last_step
                if owner is NPUModelRunner:
                    output = args[1] if len(args) > 1 else kwargs["scheduler_output"]
                    if output.num_scheduled_tokens and not kwargs.get("dummy_run", False):
                        last_step = time.monotonic()
                        step += 1
                        tokens = output.total_num_scheduled_tokens
                        batch = f"{last_step:.6f} step={step} tokens={tokens} reqs={len(output.num_scheduled_tokens)}"
                        history.append(batch)
                        if tokens >= POOL_BATCHED_TOKENS and step <= 128:
                            print(f"{tag} {batch}", flush=True)
                if last_step is None:
                    return original(*args, **kwargs)
                prefix = f"step={step} tid={threading.get_ident():x} {label}"
                history.append(f"{time.monotonic():.6f} {prefix} begin")
                try:
                    return original(*args, **kwargs)
                finally:
                    history.append(f"{time.monotonic():.6f} {prefix} end")

            setattr(owner, name, traced)

        trace(NPUModelRunner, "execute_model", "execute")
        trace(model_runner, "dispatch_cg_and_sync_dp", "dp_sync")
        trace(DeepseekV4Model, "forward", "target")
        trace(AscendDSparkSpeculator, "propose", "dspark")
        trace(KVPoolWorker, "wait_for_previous_save", "wait_previous")
        trace(KVPoolWorker, "wait_for_save", "submit_save")
        trace(KVCacheStoreSendingThread, "_handle_stored_request", "sender")
        trace(MemcacheBackend, "exists", "memcache_exists")
        trace(MemcacheBackend, "put", "memcache_put")
        print(f"{tag} enabled async_scheduling={self.scheduler_config.async_scheduling}", flush=True)
        threading.Thread(target=watch, name="dsv4-pool-watch", daemon=True).start()


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Leg A enables the memcache pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=2,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            enable_expert_parallel=True,
            tokenizer_mode="deepseek_v4",
            block_size=128,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.93,
            quantization="ascend",
            enforce_eager=False,
            async_scheduling=True,
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
            attention_config={"indexer_kv_dtype": "int8"},
            compilation_config={
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [6, 12],
            },
            additional_config={"enable_fused_mc2": 0},
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["worker_extension_cls"] = f"{__name__}.PoolTraceWorker"
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(DPVllmRunner(DEEPSEEK_V4_DSPARK_MODEL, **kwargs))


@pytest.mark.spec_decode(hccl_buffsize=2048)
@pytest.mark.e2e_model(DEEPSEEK_V4_DSPARK_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="dspark",
    parallel="DP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_dspark_spec_decoding_dp4_full_graph() -> None:
    tokenizer = AutoTokenizer.from_pretrained(DEEPSEEK_V4_DSPARK_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        outputs = runner.generate_greedy(PROMPTS, max_tokens=32)
        assert len(outputs) == len(PROMPTS)
        assert all(output_ids and output_text.strip() for output_ids, output_text in outputs)

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            check_output=False,  # DSpark cold/hit outputs differ deterministically, so H3 is off
            answer_secret=POOL_SECRET,
            tag="dsv4-dp2-memcache",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
    )
