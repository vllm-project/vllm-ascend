# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput

from vllm_ascend.observability.runtime_guard import hooks
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.sentinel import npu_worker_sentinel


def _make_worker(output: AsyncOutput, *, fault_tolerance: bool, runtime_guard_enabled: bool):
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.rank = 0
    worker.parallel_config = SimpleNamespace(enable_fault_tolerance=fault_tolerance)
    guard = Mock()
    if runtime_guard_enabled:
        output = hooks.maybe_wrap_v2_async_output(output, SimpleNamespace(runtime_guard=guard))
    worker.model_runner = SimpleNamespace(sample_tokens=Mock(return_value=output))
    return worker, guard


@pytest.mark.parametrize("runtime_guard_enabled", [False, True])
def test_async_copy_fault_quarantines_worker_and_preserves_kv_result(monkeypatch, runtime_guard_enabled):
    sentinel = SimpleNamespace(worker_faulted=False, fault_info=None, _fault_lock=Lock(), reset_device=Mock())
    monkeypatch.setattr(npu_worker_sentinel, "_sentinel", sentinel)
    monkeypatch.setattr(hooks, "is_async_output_rank", lambda: True)
    kv_output = KVConnectorOutput(finished_sending={"r1"})
    inner = AsyncOutput.__new__(AsyncOutput)
    inner.model_runner_output = replace(EMPTY_MODEL_RUNNER_OUTPUT, req_ids=["r1"], kv_connector_output=kv_output)
    inner.take_kv_transfer_results = None
    inner.copy_event = Mock()
    inner.copy_event.synchronize.side_effect = RuntimeError("device copy failed")
    worker, guard = _make_worker(inner, fault_tolerance=True, runtime_guard_enabled=runtime_guard_enabled)

    proc = WorkerProc.__new__(WorkerProc)
    proc.worker_response_mq = Mock()
    proc.enqueue_output(worker.sample_tokens(None))

    failure = (WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT, kv_output)
    if worker_module.vllm_version_is("0.35.0"):
        proc.worker_response_mq.enqueue.assert_called_once_with(failure)
    else:
        proc.worker_response_mq.enqueue.assert_called_once_with((0, *failure))
    sentinel.reset_device.assert_not_called()
    assert sentinel.worker_faulted
    assert sentinel.fault_info == "RuntimeError: device copy failed"
    guard.check_after_sample.assert_not_called()
    with pytest.raises(RuntimeError, match="worker is faulted"):
        worker.sample_tokens(None)
    worker.model_runner.sample_tokens.assert_called_once_with(None)


@pytest.mark.parametrize("fault_tolerance", [False, True])
def test_successful_async_copy_still_runs_runtime_guard(monkeypatch, fault_tolerance):
    sentinel = SimpleNamespace(worker_faulted=False, fault_info=None, _fault_lock=Lock(), reset_device=Mock())
    monkeypatch.setattr(npu_worker_sentinel, "_sentinel", sentinel if fault_tolerance else None)
    monkeypatch.setattr(hooks, "is_async_output_rank", lambda: True)
    inner = AsyncOutput.__new__(AsyncOutput)
    inner.model_runner_output = replace(EMPTY_MODEL_RUNNER_OUTPUT, req_ids=["r1"])
    inner.take_kv_transfer_results = None
    inner.copy_event = Mock()
    inner.sampled_token_ids = np.array([[30, 99]])
    inner.num_sampled_tokens_np = np.array([1])
    inner.num_drafted_tokens_per_req_np = None
    inner.sampling_mask_tensors = None
    inner.num_nans = None
    inner.logprobs_tensors = None
    inner.prompt_logprobs_dict = {}
    inner.prompt_token_id_logprobs_dict = {}
    inner.pending_aux_output = None
    inner._has_fault = None
    worker, guard = _make_worker(inner, fault_tolerance=fault_tolerance, runtime_guard_enabled=True)

    output = worker.sample_tokens(None).get_output()

    assert output is inner.model_runner_output
    guard.check_after_sample.assert_called_once_with(sampled_token_ids=[[30]], req_ids=["r1"])
    sentinel.reset_device.assert_not_called()
