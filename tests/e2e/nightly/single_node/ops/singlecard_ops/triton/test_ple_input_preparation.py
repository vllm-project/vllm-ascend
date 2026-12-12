# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp.ple_input_preparation import prepare_ple_inputs

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


@pytest.mark.parametrize("use_pcp", [False, True])
@pytest.mark.parametrize("num_reqs", [0, 3])
@torch.inference_mode()
def test_prepare_ple_inputs_partial_tiles(use_pcp, num_reqs):
    eos = 99
    padded_reqs = 5
    capacity = 19
    context = torch.full((capacity, 3), -1, dtype=torch.int32, device="npu")
    offsets = torch.full((capacity + 1,), -1, dtype=torch.int32, device="npu")
    query_offsets = [0, 1, 3, 4, 5, 6] if num_reqs else [0] * (padded_reqs + 1)
    num_tokens = query_offsets[num_reqs]
    batch = SimpleNamespace(
        pcp=object() if use_pcp else None,
        num_reqs=num_reqs,
        num_reqs_after_padding=padded_reqs,
        num_tokens=num_tokens,
        query_start_loc=torch.tensor(query_offsets, dtype=torch.int32, device="npu"),
        idx_mapping=torch.tensor([0, 2, 2][:num_reqs], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([1, 5, 11][:num_reqs], dtype=torch.int32, device="npu"),
    )
    state = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([0, 2, 7], dtype=torch.int32, device="npu")),
        all_token_ids=SimpleNamespace(gpu=torch.arange(48, dtype=torch.int32, device="npu").view(3, 16)),
    )

    offset_view, context_view = prepare_ple_inputs(batch, state, context, offsets, eos)

    expected_offsets = torch.full((capacity + 1,), num_tokens, dtype=torch.int32)
    expected_offsets[: padded_reqs + 1] = torch.tensor(query_offsets, dtype=torch.int32)
    context_rows = padded_reqs if use_pcp else capacity
    expected_context = torch.full((capacity, 3), -1, dtype=torch.int32)
    expected_context[:context_rows] = eos
    if num_reqs:
        history = [[32, 33, 34], [39, 40, 41]] if use_pcp else [[36, 37, 38], [36, 37, 38]]
        expected_context[1:3] = torch.tensor(history, dtype=torch.int32)
    assert offset_view.data_ptr() == offsets.data_ptr()
    assert context_view.data_ptr() == context.data_ptr()
    assert offset_view.shape == (padded_reqs + 1,)
    assert context_view.shape == (context_rows, 3)
    torch.testing.assert_close(offsets.cpu(), expected_offsets)
    torch.testing.assert_close(context.cpu(), expected_context)
