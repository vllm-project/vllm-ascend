# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import inspect
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.mamba import aligned_indices


def _launch(table_ptrs, seq_lens, output, num_reqs):
    aligned_indices.launch_get_aligned_state_indices_multi_group_kernel(
        table_ptrs,
        seq_lens,
        output,
        64,
        seq_lens.stride(0),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        num_reqs,
        CACHE_BLOCK_SIZE=16,
        NUM_GROUPS=output.shape[0],
        BLOCK_GROUPS=32,
        NUM_STATE_SLOTS=output.shape[2],
        BLOCK_STATE_SLOTS=4,
        BLOCK_ROWS=32,
        num_warps=1,
    )


@pytest.mark.parametrize("num_reqs", [0, 17, 32])
def test_gather_launcher_uses_one_program_per_group(monkeypatch, num_reqs):
    kernel = MagicMock()
    monkeypatch.setattr(aligned_indices, "_aligned_indices_kernel", kernel)
    seq_lens = torch.ones(66, dtype=torch.int32)[::2]
    output = torch.full((24, 33, 3), -99, dtype=torch.int32)
    table_ptrs = torch.zeros(24, dtype=torch.int64)
    _launch(table_ptrs, seq_lens, output, num_reqs)
    if not num_reqs:
        kernel.__getitem__.assert_not_called()
        return
    kernel.__getitem__.assert_called_once_with((num_reqs, 24))
    launch = kernel.__getitem__.return_value
    launch.assert_called_once()
    args, kwargs = launch.call_args
    assert args[0] is table_ptrs and args[1] is seq_lens and args[2] is output
    assert args[3:] == (64, 2, num_reqs)
    assert kwargs == {
        "MAX_REQS": 33,
        "STATE_SLOTS": 3,
        "CACHE_BLOCK_SIZE": 16,
        "multibuffer": False,
        "unit_flag": False,
    }


def test_kernel_has_no_pointer_tensors():
    source = inspect.getsource(aligned_indices._aligned_indices_kernel)
    assert "tl.arange" not in source
    assert "tl.splat" not in source
    assert "tl.static_range" in source


def test_gather_launcher_rejects_non_contiguous_output():
    output = torch.empty((24, 64, 8), dtype=torch.int32)[:, :, ::2]
    with pytest.raises(AssertionError):
        _launch(torch.zeros(24, dtype=torch.int64), torch.ones(64, dtype=torch.int32), output, 1)
