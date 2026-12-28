# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Level-2 sleep discards parameters and reload restores the output."""

from __future__ import annotations

import os
import time

import torch
from vllm import LLM, SamplingParams
from vllm.logger import logger

from tests.e2e.common.rlhf.common import MODEL_NAME
from tests.e2e.pull_request.one_card.rlhf.state_transitions.c8_mxfp_camem_helper import (
    run_in_spawned_process,
    run_level2_discard_and_refresh,
)

# The offline engine starts a separate core process. Spawn is required for a
# clean process tree on Ascend and for the reload RPC below.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def _embedding_weight(worker):
    """Return the preserved embedding weight from one worker."""
    parameters = dict(worker.model_runner.get_model().named_parameters())
    return parameters["model.embed_tokens.weight"].detach().cpu().clone()


def test_level2_preserved_parameter_survives_without_reload():
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_sleep_mode=True,
        enforce_eager=True,
        additional_config={"weight_nz_mode": 0},
        sleep_preserve_parameter_names=["model.embed_tokens.weight"],
    )
    before = llm.collective_rpc(_embedding_weight)[0]

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])

    after = llm.collective_rpc(_embedding_weight)[0]
    assert torch.equal(after, before)


def test_level2_discard_reload_restores_output():
    start = time.perf_counter()
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_sleep_mode=True,
        enforce_eager=True,
        additional_config={"weight_nz_mode": 0},
    )
    ready = time.perf_counter()
    sampling = SamplingParams(temperature=0, max_tokens=8)
    prompt = "The capital of France is"
    before = llm.generate([prompt], sampling)[0].outputs[0]
    golden_ids = list(before.token_ids)
    assert golden_ids
    generated = time.perf_counter()

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])

    reload_start = time.perf_counter()
    # reload_weights is currently an engine RPC rather than a public HTTP
    # endpoint. This test exercises the level-2 discard + reload path.
    llm.llm_engine.engine_core.collective_rpc(
        "reload_weights",
        kwargs={"weights_path": MODEL_NAME},
    )
    reloaded = time.perf_counter()
    llm.wake_up(tags=["kv_cache"])

    awake = time.perf_counter()
    after = llm.generate([prompt], sampling)[0].outputs[0]
    logger.info(
        "Level 2 startup=%.3fs first=%.3fs sleep_and_wake_weights=%.3fs reload=%.3fs wake_kv=%.3fs second=%.3fs",
        ready - start,
        generated - ready,
        reload_start - generated,
        reloaded - reload_start,
        awake - reloaded,
        time.perf_counter() - awake,
    )
    assert after.text == before.text
    assert list(after.token_ids) == golden_ids


def test_level2_discard_and_weight_refresh_restore_c8_v_scale():
    """Level-2 discard restores C8_MXFP kv_cache[3] before reload, and refresh updates subsequent wakes."""
    run_in_spawned_process(run_level2_discard_and_refresh)
