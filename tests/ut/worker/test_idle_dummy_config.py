# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config, set_current_vllm_config
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.worker.v2.model_runner import NPUModelRunner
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
        assert kwargs == {
            "uniform_decode": True,
            "skip_gdn_state_update": True,
            "keep_eplb_recording": True,
            "is_dp_dummy": True,
        }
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


def test_idle_dp_batches_submit_before_waiting_for_previous_completion():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._dp_dummy_done = None
    runner.input_buffers = SimpleNamespace(dummy_num_tokens=None)
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    runner.adaptive_verification = None
    runner.debugger = None
    runner.eplb = Mock()
    calls = Mock()
    with (
        patch("torch.npu.Event", return_value=calls.event) as create_event,
        patch.object(GPUModelRunner, "_dummy_run", side_effect=lambda *args, **kwargs: calls.run()),
    ):
        runner._dummy_run(4, uniform_decode=True)
        runner._dummy_run(4, is_profile=True)
        create_event.assert_not_called()
        for _ in range(3):
            runner._dummy_run(4, uniform_decode=True, is_dp_dummy=True)
    create_event.assert_called_once_with()
    warmup_and_profile = [call.run(), call.run()]
    first = [call.run(), call.event.record()]
    subsequent = [call.run(), call.event.synchronize(), call.event.record()]
    assert calls.mock_calls == warmup_and_profile + first + subsequent * 2
