# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Verify reload and live weight preservation across sleep transitions."""

from __future__ import annotations

import os

import torch
from vllm import LLM, SamplingParams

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
    sampling = SamplingParams(temperature=0, max_tokens=8)
    prompt = "The capital of France is"
    golden = llm.generate([prompt], sampling)[0].outputs[0].text

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])

    # reload_weights is currently an engine RPC rather than a public HTTP
    # endpoint. This test exercises the level-2 discard + reload path.
    llm.llm_engine.engine_core.collective_rpc(
        "reload_weights",
        kwargs={"weights_path": MODEL_NAME},
    )
    llm.wake_up(tags=["kv_cache"])

    after = llm.generate([prompt], sampling)[0].outputs[0].text
    assert after == golden


def test_level2_discard_and_weight_refresh_restore_c8_v_scale():
    """Level-2 discard restores C8_MXFP kv_cache[3] before reload, and refresh updates subsequent wakes."""
    run_in_spawned_process(run_level2_discard_and_refresh)


@torch.inference_mode()
def _checkpoint_marker(worker, update=False):
    # A reload from disk would lose this in-place update. Use one scalar
    # in an unused embedding row so the prompt remains unchanged.
    weight = worker.get_model().model.embed_tokens.weight
    if update:
        weight[0, 0].fill_(1 if float(weight[0, 0].cpu()) != 1 else -1)
    return os.getpid(), float(weight[0, 0].cpu())


def test_checkpoint_sleep_restarts_workers_and_preserves_only_level1_updates():
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_sleep_mode=True,
        enforce_eager=True,
        distributed_executor_backend="vllm_ascend.device_allocator.checkpoint_executor.NPUCheckpointExecutor",
        additional_config={"weight_nz_mode": 0, "rl_config": {"enabled": True, "sleep_mode_extra_cleanup": True}},
    )
    sampling = SamplingParams(temperature=0, max_tokens=8)
    prompt = "The capital of France is"
    golden = llm.generate([prompt], sampling)[0].outputs[0].token_ids
    original_pid, original = llm.collective_rpc(_checkpoint_marker)[0]
    llm.sleep(level=0)
    llm.release_kv_cache_memory()
    assert llm.wake_up(tags=["kv_cache"])
    assert llm.collective_rpc(_checkpoint_marker)[0] == (original_pid, original)

    _, updated = llm.collective_rpc(_checkpoint_marker, args=(True,))[0]
    assert updated != original
    updated_golden = llm.generate([prompt], sampling)[0].outputs[0].token_ids

    llm.sleep(level=1)
    assert llm.llm_engine.is_sleeping()
    assert llm.wake_up()
    new_pid, restored = llm.collective_rpc(_checkpoint_marker)[0]
    assert new_pid != original_pid and restored == updated
    assert llm.generate([prompt], sampling)[0].outputs[0].token_ids == updated_golden

    llm.sleep(level=2)
    assert not llm.wake_up(tags=["weights"])
    last_pid, reloaded = llm.collective_rpc(_checkpoint_marker)[0]
    assert last_pid != new_pid and reloaded == original
    assert llm.wake_up(tags=["kv_cache"])
    assert llm.generate([prompt], sampling)[0].outputs[0].token_ids == golden
