# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import prepare_dflash_inputs as mod


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


@pytest.mark.parametrize("has_is_padding", [True, False])
def test_prepare_dflash_inputs_forwards_is_padding_without_fill(monkeypatch, has_is_padding):
    monkeypatch.setattr(mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(mod, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(
        mod,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
    )
    kernel = _RecordingKernel()
    monkeypatch.setattr(mod, "_prepare_dflash_inputs_kernel", kernel)

    is_padding = MagicMock(name="is_padding")
    input_buffers = SimpleNamespace(
        input_ids=torch.zeros(16, dtype=torch.int32),
        positions=torch.zeros(16, dtype=torch.int64),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        seq_lens=torch.zeros(4, dtype=torch.int32),
    )
    if has_is_padding:
        input_buffers.is_padding = is_padding

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
        positions=torch.zeros(8, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
    )

    mod.prepare_dflash_inputs_triton(
        input_buffers=input_buffers,
        query_slot_mapping=torch.zeros(16, dtype=torch.int64),
        context_positions=torch.zeros(8, dtype=torch.int64),
        context_slot_mapping=torch.zeros(8, dtype=torch.int64),
        sample_indices=torch.zeros(8, dtype=torch.int32),
        sample_pos=torch.zeros(8, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(8, dtype=torch.int32),
        temperature=torch.zeros(4, dtype=torch.float32),
        seeds=torch.zeros(4, dtype=torch.int64),
        input_batch=input_batch,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(4, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(4, dtype=torch.int32),
        input_temperature=torch.zeros(4, dtype=torch.float32),
        input_seeds=torch.zeros(4, dtype=torch.int64),
        block_table=torch.zeros((4, 4), dtype=torch.int32),
        block_size=16,
        cp_rank=0,
        cp_size=1,
        cp_interleave=1,
        parallel_drafting_token_id=123,
        num_query_per_req=4,
        num_speculative_steps=3,
        max_num_reqs=4,
        max_num_tokens=16,
        max_model_len=64,
    )

    assert len(kernel.calls) == 1
    out_is_padding_arg = kernel.calls[0][1][5]
    if has_is_padding:
        assert out_is_padding_arg is is_padding
        is_padding.__getitem__.assert_not_called()
        is_padding.fill_.assert_not_called()
    else:
        assert out_is_padding_arg is None
