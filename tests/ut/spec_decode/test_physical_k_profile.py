# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Physical-K profiling, native confidence snapshots and verification budgets on CPU."""

from contextlib import nullcontext
from inspect import signature
from types import MethodType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as native_av

from vllm_ascend.worker.v2.spec_decode.physical_k_profile import configure_physical_k_profiling


class Buffer:
    def __init__(self, width):
        self.gpu = torch.ones((2, width))
        self.np = np.ones((2, width))

    def copy_to_cpu(self):
        np.copyto(self.np, self.gpu.numpy())


def config(width):
    return NS(
        speculative_config=NS(num_speculative_tokens=width),
        additional_config={"dynamic_spec_config": {"method": "dspark", "physical_k": {"min_k": 3, "auto_tune": True}}},
    )


def record_native(manager, values, batch):
    # Execute the actual pinned native record method, including its global
    # confidence-table copy and stale-index flip, without a device context.
    with (
        patch.object(native_av.torch.accelerator, "current_stream", return_value=None),
        patch.object(native_av, "stream", lambda *args: nullcontext()),
    ):
        native_av.AdaptiveVerificationManager.record_confidences(manager, values, batch)


@pytest.fixture(autouse=True)
def single_tp_rank(monkeypatch):
    group = NS(broadcast_object=lambda value, src: value)
    monkeypatch.setattr(native_av, "get_tp_group", lambda: group)
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.av_budget.get_tp_group", lambda: group)
    monkeypatch.setenv("VLLM_ASCEND_AV_SCORE_TOLERANCE", "0")


def make_manager(width=7):
    manager = NS(
        num_speculative_steps=width,
        num_bonus_tokens=1,
        _max_total_logits=128,
        req_states=NS(
            max_num_reqs=2,
            req_id_to_index={"r": 0, "s": 1},
            num_computed_tokens_np=np.full(2, 100),
            prefill_len=NS(np=np.zeros(2)),
            device="cpu-fixture",
        ),
        _early_exit=None,
        _undrafted=None,
        kv_cost_ms_per_token=0.0,
        _stale_idx=0,
        _stale_confidences=[Buffer(width), Buffer(width)],
        _copy_events=[Mock(), Mock()],
        _copy_stream=NS(wait_stream=lambda stream: None),
        _pending_resets=[[], []],
        _confidence_probs=torch.ones((2, width)),
        cost_tables=(np.ones(3), np.ones(128)),
        batches_to_profile=lambda sizes: [{"num_tokens": 2, "num_reqs": 2, "context_len": 1024}],
        set_initial_cost_curves=lambda samples: None,
    )
    manager.get_num_tokens = MethodType(native_av.AdaptiveVerificationManager.get_num_tokens, manager)
    manager.add_request = MethodType(native_av.AdaptiveVerificationManager.add_request, manager)
    manager.record_confidences = MethodType(record_native, manager)
    manager = configure_physical_k_profiling(manager, config(width))
    manager._physical_k_draft_costs = {
        k: {1: 1.0 if k == 3 else 10.0, 2: 1.0 if k == 3 else 10.0} for k in range(3, width + 1)
    }
    return manager


def record(manager, width):
    batch = NS(
        num_reqs=1,
        idx_mapping=torch.tensor([0]),
        idx_mapping_np=np.array([0]),
        _vllm_ascend_produced_confidence_k=width,
    )
    values = torch.full((1, manager.num_speculative_steps), 0.99)
    values[:, :width] = 0.9
    manager.record_confidences(values, batch)


def get(manager, width, request="r"):
    if "slots" in signature(native_av.AdaptiveVerificationManager.get_num_tokens).parameters:
        slot = manager.req_states.req_id_to_index[request]
        manager.get_num_tokens(np.array([width + 1]), np.array([width]), np.array([slot]))
    else:
        manager.get_num_tokens({request: width + 1}, {request: list(range(width))})
    return manager._physical_k_recommendation


def test_only_readable_full_width_probe_updates_recommendation():
    manager = make_manager()
    record(manager, 7)
    record(manager, 7)
    assert get(manager, 7) == (1, 3)
    record(manager, 3)
    assert get(manager, 3) is None
    record(manager, 7)
    assert get(manager, 7) is None
    record(manager, 3)
    assert get(manager, 3) == (1, 3)


def test_recycled_request_slot_does_not_inherit_old_full_width_labels():
    manager = make_manager()
    record(manager, 7)
    record(manager, 7)
    assert get(manager, 7) == (1, 3)
    manager.req_states.req_id_to_index["new"] = 0
    manager.add_request(0)
    record(manager, 7)
    assert get(manager, 7, request="new") is None
    record(manager, 7)
    assert get(manager, 7, request="new") == (1, 3)


def test_profile_uses_captured_graph_timings():
    manager = make_manager(width=4)
    cases = list(manager.batches_to_profile([2]))
    assert cases[0]["profile_physical_k"] == 4
    samples = [
        NS(num_reqs=case["num_reqs"], physical_k=case["profile_physical_k"], drafter_ms=10.0, full_cudagraph=True)
        for case in cases
    ]
    next(sample for sample in samples if sample.physical_k == 3 and sample.num_reqs == 1).drafter_ms = 6000
    for sample in samples:
        if sample.physical_k == 3 and sample.num_reqs == 2:
            sample.full_cudagraph = False
    manager.set_initial_cost_curves(samples)
    assert manager._physical_k_draft_costs[3] == {1: 10.0}


@pytest.mark.parametrize("tolerance,budget,recommended_k", [(0, 3, 4), (0.01, 4, 3)])
def test_cost_and_confidence_select_physical_k(monkeypatch, tolerance, budget, recommended_k):
    monkeypatch.setenv("VLLM_ASCEND_AV_SCORE_TOLERANCE", str(tolerance))
    manager = make_manager(width=4)
    manager.cost_tables = (np.ones(3), np.array([0.0, 0.5, 0.7, 0.9, 1.0, 1.096]))
    manager._physical_k_draft_costs = {3: {1: 0.945}, 4: {1: 1.0}}
    record(manager, 4)
    record(manager, 4)
    manager._stale_confidences[manager._stale_idx].np[0] = [0.8, 0.5, 0.5, 0.5]
    assert get(manager, 4) == (1, recommended_k)
    assert manager._batch_budget[2] == budget
