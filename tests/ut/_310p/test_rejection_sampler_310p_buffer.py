# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Regression: MTP rejection sampler must not shrink host buffers across steps.

The temperature path used to *assign* the per-step result tensors onto
``sampled_tokens_cpu`` / ``num_sampled_cpu`` / ``num_rejected_cpu``, replacing
the preallocated ``max_num_reqs`` rows with the current step's row count and
shrinking capacity for later wider batches. The fix copies into slices of the
preallocated buffers, so the regression test drives ``__call__`` with a
one-request step and asserts the capacity afterwards.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


@pytest.fixture
def sampler_310v2():
    """Build RejectionSampler310V2 with NPU / parent init mocked out."""

    def _parent_init(self, sampler, spec_config, device, **kwargs):
        del sampler, device, kwargs
        self.num_speculative_steps = int(getattr(spec_config, "num_speculative_tokens", 1))

    with (
        patch("vllm_ascend._310p.worker.v2.rejection_sampler.torch.npu.Stream", MagicMock),
        patch("vllm_ascend._310p.worker.v2.rejection_sampler.torch.npu.Event", MagicMock),
        patch(
            "vllm_ascend._310p.worker.v2.rejection_sampler.is_pin_memory_available",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler.RejectionSampler.__init__",
            _parent_init,
        ),
    ):
        from vllm_ascend._310p.worker.v2.rejection_sampler import RejectionSampler310V2

        mock_sampler = SimpleNamespace(max_num_reqs=32)
        spec = MagicMock()
        spec.num_speculative_tokens = 1
        spec.method = "mtp"

        return RejectionSampler310V2(mock_sampler, spec, device=torch.device("cpu"))


def test_rejects_early_exit_placeholder_counts(sampler_310v2):
    with pytest.raises(NotImplementedError, match="draft_early_exit"):
        sampler_310v2(torch.empty(1, 4), MagicMock(), num_drafts=torch.tensor([0]))


def test_host_buffers_keep_max_num_reqs_capacity(sampler_310v2):
    assert sampler_310v2.sampled_tokens_cpu.shape[0] == 32
    assert sampler_310v2.num_sampled_cpu.shape[0] == 32
    assert sampler_310v2.num_rejected_cpu.shape[0] == 32


def test_temperature_step_copies_into_preallocated_buffers(sampler_310v2):
    """A 1-request temperature step must leave capacity at max_num_reqs."""
    import vllm_ascend._310p.worker.v2.rejection_sampler as rs_module

    rs = sampler_310v2
    width = rs.num_speculative_steps + 1
    logits = torch.zeros(2, 8)
    input_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        expanded_idx_mapping=np.array([0, 0]),
        input_ids=torch.tensor([[3, 7]], dtype=torch.int32),
        logits_indices=torch.zeros(2, dtype=torch.int64),
        cu_num_logits_np=np.array([0, 2]),
        seq_lens_np=np.array([16], dtype=np.int32),
        prefill_len_np=np.array([0], dtype=np.int32),
    )
    # The mocked parent __init__ skips the real attribute wiring.
    rs.sampler = SimpleNamespace(
        apply_sampling_params=lambda *args, **kwargs: logits,
        _temperature_np=np.array([1.0]),
        _use_min_tokens=np.array([False]),
        _source_generators={},
    )

    sampled_cpu = torch.full((1, width), 9, dtype=torch.int32)
    with (
        patch.object(
            rs_module,
            "probabilistic_rejection_sample_cpu",
            return_value=(None, None, sampled_cpu, torch.tensor([2], dtype=torch.int32)),
        ),
        patch.object(
            rs_module,
            "get_num_sampled_and_rejected_cpu",
            return_value=(None, None, torch.tensor([2], dtype=torch.int32), torch.tensor([0], dtype=torch.int32)),
        ),
        patch.object(rs, "_build_logprobs_tensors", return_value=None),
        patch.object(rs_module, "SamplerOutput", MagicMock()),
    ):
        rs(logits, input_batch, None)

    # The old bug assigned the 1-row tensors, shrinking capacity to 1.
    assert rs.sampled_tokens_cpu.shape[0] == 32
    assert rs.num_sampled_cpu.shape[0] == 32
    assert rs.num_rejected_cpu.shape[0] == 32
    assert torch.equal(rs.sampled_tokens_cpu[:1], sampled_cpu)
    assert int(rs.num_sampled_cpu[0]) == 2
    assert int(rs.num_rejected_cpu[0]) == 0
