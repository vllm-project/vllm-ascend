# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 mooncake KV-pool A/B watch for Qwen3.6-27B W8A8 on two dies.

The a5-8 runner already caches ``Eco-Tech/Qwen3.6-27B-w8a8-mxfp8`` for the A5
nightly suite, so this watch reuses that checkpoint and claims the smallest
full-mesh-capable die pair (TP2). The pool rides mooncake's in-board UB fabric,
which is why this case needs no memlock probe: KV never goes through
memfabric-managed host memory.

The checkpoint's KV cache keeps the default dtype. The C8 MXFP8 variant
(``Qwen3.6-27B-w8a8c8-mxfp8`` with ``kv_cache_dtype="mxfp8"``) cannot use the
AscendStore mooncake backend, because that path only transfers K/V and drops
the per-layer scale caches.

Qwen3.6-27B has 16 x (3 Gated DeltaNet + 1 gated attention) layers, and its
hybrid KV groups share an 896-token lcm, which the engine block size divides.
"""

import os
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)
from tests.e2e.pull_request.one_card.kv_pool.kv_pool_helpers import PoolOnlyAsyncScheduler
from vllm_ascend.utils import vllm_version_is

MODEL = os.environ.get("QWEN36_POOL_MODEL", "Eco-Tech/Qwen3.6-27B-w8a8-mxfp8")

POOL_PROMPT_TOKENS = 16388
POOL_LCM_BLOCK_SIZE = 896
POOL_BLOCK_SIZE = 128
POOL_MAX_NUM_BATCHED_TOKENS = 16384
POOL_PERF_PROMPT_TOKENS = 10 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# Pilot floor: the exact hit-token count is calibrated after the first run.
MIN_POOL_HIT_TOKENS = 8 * POOL_BLOCK_SIZE
CASE_NAME = "qwen36_27b_w8a8_tp2_mooncake"
# The workflow job allows 120 minutes. A hung pool or engine start would hold
# the a5-8 runner that long, so end the case after 30 minutes and keep the
# partial log instead.
CASE_TIMEOUT_SECONDS = 30 * 60


def _start_case_timeout(seconds: int) -> None:
    def _watch() -> None:
        time.sleep(seconds)
        print(f"[kv_pool_timeout] case exceeded {seconds}s, exiting", flush=True)
        os._exit(4)

    threading.Thread(name="kv-pool-timeout", target=_watch, daemon=True).start()


POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
        # Hybrid GDN needs the synchronous mamba state copy-after-load on the
        # bulk path; async loads skip it and silently corrupt the restored
        # state.
        "load_async": False,
    },
}


def _build_pool_config() -> MooncakeKVPoolConfig:
    # A 16K-token prefix stays well under 1GiB of KV per rank, so the 2GiB
    # segment keeps the whole working set resident and eviction-free.
    return MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": "2GB",
            "local_buffer_size": "1GB",
        },
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Leg A enables the mooncake pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=2,
            quantization="ascend",
            block_size=POOL_BLOCK_SIZE,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=POOL_MAX_NUM_BATCHED_TOKENS,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=not use_pool,
            enable_chunked_prefill=True,
            async_scheduling=True,
            seed=1024,
            disable_log_stats=False,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if vllm_version_is("0.34.0"):
            kwargs["mamba_cache_mode"] = "align"
        elif use_pool:
            # Main requires prefix caching on to allocate transferable Mamba
            # states; disable the local lookups and writes in the scheduler so
            # every hit in the pooled leg comes from the pool.
            kwargs["enable_prefix_caching"] = True
            kwargs["scheduler_cls"] = PoolOnlyAsyncScheduler
        if use_pool:
            pool = stack.enter_context(SingleNodeMooncakeManager(_build_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(maybe_model_redirect(MODEL), **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
        # The single-node 950 pod has no usable out-of-frame scale-out plane;
        # pin the mooncake store to the in-board peer-to-peer fabric.
        "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen36_27b_w8a8_tp2_mooncake_pool_ab_a5() -> None:
    _start_case_timeout(CASE_TIMEOUT_SECONDS)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        sampling = SamplingParams(temperature=0.0, max_tokens=16)
        outputs = runner.generate(["Hello, my name is"], sampling)
        assert outputs and outputs[0][1] and outputs[0][1][0].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=MIN_POOL_HIT_TOKENS,
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="qwen36-a5-mooncake",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
        pool_first=True,
        perf_reset_local=True,
        perf_seed_concurrency=True,
    )
