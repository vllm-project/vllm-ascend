# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.config import VllmConfig, get_current_vllm_config, set_current_vllm_config

from vllm_ascend.utils import vllm_version_is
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
        }
        if not vllm_version_is("0.35.0"):
            expected["allow_skip_drafts"] = True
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


@pytest.mark.parametrize("lockstep_without_dp_sync", [False, True])
def test_idle_dummy_batch_disables_skip_drafts_for_lockstep_dp(monkeypatch, lockstep_without_dp_sync):
    import vllm_ascend.worker.worker as worker_module

    config = VllmConfig()
    seen_kwargs = {}

    def dummy(num_tokens, **kwargs):
        seen_kwargs.update(kwargs)

    worker = SimpleNamespace(
        vllm_config=config,
        log_memory_stats=Mock(),
        model_runner=SimpleNamespace(uniform_decode_query_len=2, decode_query_len=2, _dummy_run=dummy),
    )
    monkeypatch.setattr(worker_module, "vllm_version_is", lambda _: False)
    monkeypatch.setattr(
        worker_module,
        "can_force_lockstep_draft_without_dp_sync",
        lambda cfg: lockstep_without_dp_sync,
    )
    NPUWorker.execute_dummy_batch(worker)
    assert seen_kwargs["allow_skip_drafts"] is (not lockstep_without_dp_sync)
