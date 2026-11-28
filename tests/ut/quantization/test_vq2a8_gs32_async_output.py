# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real CPU status tensors with deferred copies; no NPU execution proof."""
# ruff: noqa: F401, F811  # Pytest fixtures are injected by name.

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest
import torch

from tests.ut.quantization.test_vq2a8_gs32_fixtures import modules
from tests.ut.quantization.test_vq2a8_gs32_mrv2 import v2_quantization_runner


@pytest.fixture
def async_validity(modules, monkeypatch):
    pending_copies = []
    peer = NS(failed=0)
    original_empty = torch.empty
    original_copy = torch.Tensor.copy_

    def empty(*args, **kwargs):
        assert kwargs.pop("pin_memory") is True
        return original_empty(*args, **kwargs)

    def copy_(destination, source, non_blocking=False):
        if non_blocking:
            pending_copies.append((destination, source))
            return destination
        return original_copy(destination, source)

    def finish_copies(copies):
        for destination, source in copies:
            original_copy(destination, source)
        copies.clear()

    class Output:
        def __init__(self):
            copies = list(pending_copies)
            pending_copies.clear()
            self.model_runner_output = object()
            self.copy_event = NS(synchronize=Mock(side_effect=lambda: finish_copies(copies)))

        def get_output(self):
            self.copy_event.synchronize()
            return self.model_runner_output

    group = NS(all_reduce=Mock(side_effect=lambda failed: failed + peer.failed))
    modules.stub("vllm.distributed", get_tp_group=lambda: group)
    modules.stub("vllm.v1.outputs", AsyncModelRunnerOutput=Output)
    record_stream = Mock()
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    monkeypatch.setattr(torch, "npu", NS(stream=lambda _: nullcontext()), raising=False)
    copy_stream = NS(wait_stream=Mock(), synchronize=Mock(side_effect=lambda: finish_copies(pending_copies)))
    implementation = modules.load(
        "vllm_ascend.worker.v2.quantization_validity", "vllm_ascend/worker/v2/quantization_validity.py"
    )
    return NS(
        impl=implementation,
        output=Output,
        peer=peer,
        group=group,
        main=object(),
        copy=copy_stream,
        record_stream=record_stream,
    )


@pytest.mark.parametrize("peer_failure", [False, True], ids=["local-layer-failure", "non-output-rank-failure"])
def test_async_status_survives_reuse_and_rejects_later_outputs(async_validity, peer_failure):
    h = async_validity
    state = h.impl.QuantizationValidityState()
    flags = torch.ones(2, dtype=torch.bool)
    outputs = []
    for valid in (True, False, True):
        flags.zero_()  # Same shared graph storage is reused every step.
        flags[0] = True
        flags[1] = valid or peer_failure
        h.peer.failed = int(not valid and peer_failure)
        snapshot = h.impl.AsyncQuantizationValidity(flags, h.main, h.copy, state)
        outputs.append(snapshot.wrap_output(h.output()))
    flags.zero_()
    assert h.group.all_reduce.call_count == h.record_stream.call_count == 3
    assert h.copy.wait_stream.call_args_list == [call(h.main)] * 3
    for output in outputs:
        output.output.copy_event.synchronize.assert_not_called()
    assert outputs[0].get_output() is outputs[0].model_runner_output
    outputs[0].output.copy_event.synchronize.assert_called_once()
    for output in outputs[1:]:
        with pytest.raises(RuntimeError, match="failed validity"):
            output.get_output()
    outputs[1].output.copy_event.synchronize.assert_called_once()
    outputs[2].output.copy_event.synchronize.assert_not_called()  # Sticky error rejects later output immediately.


@pytest.mark.parametrize("valid", [True, False])
def test_synchronous_output_cannot_bypass_validation(async_validity, valid):
    h = async_validity
    state = h.impl.QuantizationValidityState()
    snapshot = h.impl.AsyncQuantizationValidity(torch.tensor([valid]), h.main, h.copy, state)
    output = object()
    if valid:
        assert snapshot.wrap_output(output) is output
    else:
        with pytest.raises(RuntimeError, match="failed validity"):
            snapshot.wrap_output(output)
        assert state.failed.is_set()
    h.copy.synchronize.assert_called_once()


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_runner_defers_check_and_keeps_final_output_owned(v2_quantization_runner, async_validity, async_scheduling):
    h, runner_test = async_validity, v2_quantization_runner
    runner = runner_test.runner
    runner.scheduler_config.async_scheduling = async_scheduling
    runner.load_model()
    runner.pcp_manager = None
    runner.use_spec_pp = False
    runner.main_stream, runner.output_copy_stream = h.main, h.copy
    runner_test.state.batch = runner_test.batch
    runner_test.state.output = h.output
    runner_test.state.values[1] = False
    runner_test.state.events.clear()
    scheduler = NS(total_num_scheduled_tokens=1, num_scheduled_tokens={"request": 1})
    runner.execute_model(scheduler)
    runner_test.state.events.clear()
    output = runner.sample_tokens(None)
    assert runner_test.state.events == ["upstream_sample"]
    assert not runner._quantization_validity_pending
    output.output.copy_event.synchronize.assert_not_called()
    # The last request may finish without another forward: its output still checks.
    runner.execute_model(NS(total_num_scheduled_tokens=0, num_scheduled_tokens={}))
    with pytest.raises(RuntimeError, match="failed validity"):
        output.get_output()
    with pytest.raises(RuntimeError, match="failed validity"):
        runner.execute_model(scheduler)
    assert runner.execute_model_state is None
