# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
    set_current_vllm_config,
)

from vllm_ascend import utils
from vllm_ascend.models.deepseek_v41.engram import parallel
from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize("fails", [False, True])
def test_idle_dummy_batch_scopes_and_restores_config(fails):
    config = VllmConfig()
    outer_config = VllmConfig()

    def dummy(num_tokens, **kwargs):
        assert get_current_vllm_config() is config
        assert num_tokens == 2
        # The idle dummy forward keeps the EPLB record gate alive so the
        # tokens its experts execute for the busy ranks reach the window.
        expected = {
            "uniform_decode": True,
            "is_idle_dp": True,
            "num_active_loras": 0,
            "allow_skip_drafts": True,
        }
        assert kwargs == expected
        if fails:
            raise RuntimeError("dummy failed")

    worker = SimpleNamespace(
        vllm_config=config,
        log_memory_stats=Mock(),
        model_runner=SimpleNamespace(uniform_decode_query_len=2, decode_query_len=2, _dummy_run=dummy),
    )
    with set_current_vllm_config(outer_config):
        if fails:
            with pytest.raises(RuntimeError, match="dummy failed"):
                NPUWorker.execute_dummy_batch(worker)
        else:
            NPUWorker.execute_dummy_batch(worker)
        assert get_current_vllm_config() is outer_config


@pytest.mark.parametrize("fails", [False, True])
def test_execute_model_scopes_and_restores_config(fails):
    config = VllmConfig()
    outer_config = VllmConfig()

    def run_model(scheduler_output, intermediate_tensors):
        assert get_current_vllm_config() is config
        assert intermediate_tensors is None
        if fails:
            raise RuntimeError("execute failed")
        return None

    worker = SimpleNamespace(
        vllm_config=config,
        log_memory_stats=Mock(),
        _pp_transport=None,
        profiler=None,
        model_runner=SimpleNamespace(is_pooling_model=False, execute_model=run_model),
    )
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=4)
    ascend_config = SimpleNamespace(msmonitor_use_daemon=False)
    pp_group = SimpleNamespace(is_first_rank=True)
    with (
        patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.worker.worker.get_pp_group", return_value=pp_group),
        set_current_vllm_config(outer_config),
    ):
        if fails:
            with pytest.raises(RuntimeError, match="execute failed"):
                NPUWorker.execute_model(worker, scheduler_output)
        else:
            assert NPUWorker.execute_model(worker, scheduler_output) is None
        assert get_current_vllm_config() is outer_config


def test_execute_model_and_idle_dummy_agree_on_recompute_engram_slot(monkeypatch):
    """Active and idle DP ranks must see the same current VllmConfig and Engram slot."""
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    ascend_config = SimpleNamespace(
        msmonitor_use_daemon=False,
        scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
    )
    context = SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([6, 1024])))
    group = SimpleNamespace(rank_in_group=0, world_size=2)
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(parallel, "get_forward_context", lambda: context)
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: 96)
    monkeypatch.setattr(parallel, "get_dp_group", lambda: group)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: group)

    slots: dict[str, int] = {}

    def active_run(scheduler_output, intermediate_tensors):
        slots["active"] = parallel.engram_gathered_num_tokens()
        return None

    def idle_run(num_tokens, **kwargs):
        slots["idle"] = parallel.engram_gathered_num_tokens()

    worker = SimpleNamespace(
        vllm_config=config,
        log_memory_stats=Mock(),
        _pp_transport=None,
        profiler=None,
        model_runner=SimpleNamespace(
            is_pooling_model=False,
            decode_query_len=6,
            execute_model=active_run,
            _dummy_run=idle_run,
        ),
    )
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=1024)
    pp_group = SimpleNamespace(is_first_rank=True)
    with (
        patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.worker.worker.get_pp_group", return_value=pp_group),
        set_current_vllm_config(None),
    ):
        assert get_current_vllm_config_or_none() is None
        NPUWorker.execute_model(worker, scheduler_output)
        NPUWorker.execute_dummy_batch(worker)
        assert get_current_vllm_config_or_none() is None

    assert slots == {"active": 96, "idle": 96}
