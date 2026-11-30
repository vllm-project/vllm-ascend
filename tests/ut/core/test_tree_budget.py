# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_config import get_tree_spec_config
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.core.tree_scheduler import TreeAsyncScheduler, TreeScheduler
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


def _config(budget=32, budget_by_batch_size=()):
    return get_tree_spec_config(
        SimpleNamespace(
            additional_config={
                "tree_spec_config": {
                    "budget": budget,
                    "budget_by_batch_size": budget_by_batch_size,
                }
            }
        )
    )


@pytest.mark.parametrize(("requests", "expected"), [(0, 32), (3, 32), (4, 16), (7, 16), (8, 8), (128, 8)])
def test_tree_budget_thresholds(requests, expected):
    config = _config(budget_by_batch_size=[[4, 16], [8, 8]])
    assert config.verification_widths == (33, 17, 9)
    assert config.budget_for_batch_size(requests) == expected
    assert _config().budget_for_batch_size(requests) == 32


@pytest.mark.parametrize(
    "schedule",
    [
        [[4, 32]],
        [[4, 0]],
        [[0, 16]],
        [[4, 16], [4, 8]],
        [[8, 16], [4, 8]],
        [[4, 8], [8, 16]],
        [[4, 129]],
        [[True, 16]],
        [[4, "16"]],
        [[4]],
    ],
)
def test_invalid_tree_budget_schedule(schedule):
    with pytest.raises(ValueError, match=r"tree_spec_config"):
        _config(budget_by_batch_size=schedule)


@pytest.mark.parametrize("scheduler_cls", [TreeScheduler, TreeAsyncScheduler])
def test_tree_schedule_admits_prefix_and_restores_skipped_proposal(scheduler_cls):
    config = _config(8, [[2, 3], [3, 1]])
    scheduler = scheduler_cls.__new__(scheduler_cls)
    scheduler.tree_config = config
    scheduler.tree_budget = config.budget
    scheduler.num_spec_tokens = 15
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.current_step = 1
    scheduler.decode_stagger = 1

    published = list(range(8))
    request = SimpleNamespace(
        request_id="decode",
        spec_token_ids=published,
        is_prefill_chunk=False,
        num_output_placeholders=4,
        use_structured_output=False,
    )
    skipped = SimpleNamespace(spec_token_ids=published, is_prefill_chunk=False)
    prefill = SimpleNamespace(spec_token_ids=[], is_prefill_chunk=True)
    scheduler.running = [request, skipped, prefill]
    scheduler.requests = {request.request_id: request}

    def schedule(self, *, throttle_prefills):
        # The native scheduler sees the shortened proposal before allocating
        # KV and counting model rows. Simulate a skipped request and a normal
        # scheduled request whose proposal is consumed.
        assert self.num_spec_tokens == 3
        assert request.spec_token_ids == skipped.spec_token_ids == [0, 1, 2]
        output = SimpleNamespace(
            num_spec_tokens_to_schedule=self.num_spec_tokens,
            scheduled_spec_decode_tokens={request.request_id: request.spec_token_ids},
            num_scheduled_tokens={request.request_id: 4},
            pending_structured_output_tokens=False,
            has_structured_output_spec_decode=False,
            has_structured_output_requests=False,
        )
        request.spec_token_ids = []
        self._update_after_schedule(output)
        return output

    with (
        patch.object(Scheduler, "schedule", schedule),
        patch.object(Scheduler, "_update_after_schedule"),
    ):
        output = scheduler.schedule()

    assert output.num_spec_tokens_to_schedule == scheduler.num_spec_tokens == 15
    assert output.scheduled_spec_decode_tokens[request.request_id] == [0, 1, 2]
    assert skipped.spec_token_ids is published
    if scheduler_cls is TreeAsyncScheduler:
        # Count the current step's actual rows and reserve the full *next*
        # proposal so downshifting cannot prevent a later upshift.
        assert request.num_output_placeholders == 8
        assert request.spec_token_ids == [-1] * config.budget
    else:
        assert request.num_output_placeholders == 4
        assert request.spec_token_ids == []


def test_adaptive_full_graphs_are_keyed_by_request_width():
    config = _config(7, [[2, 3], [6, 2]])
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.max_num_reqs = 10
    manager.decode_request_sizes = [1, 2, 4, 8, 10]
    manager.lora_capture_cases = [0]
    manager.compilation_config = SimpleNamespace(max_cudagraph_capture_size=40, max_decode_cudagraph_capture_tokens=20)
    base = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=1, uniform_token_count=8)
    manager._capture_descs = {CUDAGraphMode.FULL: [base]}
    manager._add_adaptive_tree_graphs(config)

    captured = manager._capture_descs[CUDAGraphMode.FULL]
    assert {(desc.num_reqs, desc.uniform_token_count) for desc in captured} == {
        (1, 8),
        (4, 4),
        (5, 4),
        (6, 3),
    }
    assert manager._decode_descs[(8, 0, 1)][1] == base
    # 2 × 4 would alias the existing 1 × 8 attention update handles. Use the
    # next width-4 graph, with room for request padding.
    narrow = manager._decode_descs[(4, 0, 1)][2]
    assert narrow.num_reqs == 4
    assert narrow.num_tokens == 16


def test_fia_only_batches_uniform_tree_widths():
    config = _config(7, [[2, 3]])
    with patch("vllm_ascend.attention.tree_spec.get_tree_spec_config", return_value=config):
        shape = AscendAttentionBackendImpl._tree_fia_bsnd_shape
        assert shape([4, 8, 12], 3) == (3, 4)
        assert shape([8, 16], 2) == (2, 8)
        assert shape([2, 8], 2) is None
        assert shape([3, 6], 2) is None
        assert shape([4], 2) is None
