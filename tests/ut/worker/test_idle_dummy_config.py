# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.config import VllmConfig, get_current_vllm_config, set_current_vllm_config

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("cross_dp", [False, True])
def test_idle_dummy_batch_scopes_and_restores_config(fails, cross_dp):
    config = VllmConfig()
    if cross_dp:
        if not hasattr(config.parallel_config, "tensor_parallel_group_sizes"):
            pytest.skip("Requires vLLM vocabulary groups")
        config.parallel_config.data_parallel_size = 2
        config.parallel_config.tensor_parallel_group_sizes = {"lm_head": 2}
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
        if cross_dp:
            expected["join_dp_sampling"] = True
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
