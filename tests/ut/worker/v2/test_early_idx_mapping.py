# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vllm_ascend.worker.v2 import model_runner as mr


@pytest.mark.parametrize(
    "dp, dummy, prefill, expected",
    [(2, False, False, True), (1, False, False, False), (2, True, False, False), (2, False, True, False)],
)
def test_early_mapping_only_for_dp_decode(monkeypatch, dp, dummy, prefill, expected):
    runner = object.__new__(mr.NPUModelRunner)
    runner.pcp_manager = None
    runner.parallel_config = SimpleNamespace(data_parallel_size=dp)
    runner.device = "cpu"
    runner.vllm_config = SimpleNamespace()
    runner._target_uses_flashmla = False
    runner._early_idx_mapping = object()
    batch = SimpleNamespace(has_prefill=prefill, idx_mapping_np=np.array([3, 0]))
    monkeypatch.setattr(mr.GPUModelRunner, "gather_batch_req_state", lambda *_: (batch, 1))
    monkeypatch.setattr(mr.expert_offload, "prepare_batch", lambda *_: None)
    copy = Mock()
    monkeypatch.setattr(mr, "async_copy_to_gpu", copy)
    assert runner.gather_batch_req_state(None, dummy) == (batch, 1)
    if expected:
        copy.assert_called_once_with(batch.idx_mapping_np, device="cpu")
        assert runner._early_idx_mapping[0] is batch.idx_mapping_np
        assert runner._early_idx_mapping[1] is copy.return_value
    else:
        copy.assert_not_called()
        assert runner._early_idx_mapping is None
