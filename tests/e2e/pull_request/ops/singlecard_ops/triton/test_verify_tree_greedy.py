# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401

from tests.e2e.pull_request.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler


def test_tree_path_with_truncated_sibling_and_inactive_rows():
    num_reqs, tree_size = 4, 16
    mapping = np.array([2, 0, 1, 3], dtype=np.int32)
    parents = i32([-1, 0, 0, 1, *range(3, tree_size - 1)]).repeat(num_reqs, 1)
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        spec_tree_parents=parents,
        cu_num_logits=i32([0, 4, 6, 7, 7]),
        query_start_loc=i32([0, 4, 6, 9, 9]),
        seq_lens=i32([8, 8, 3, 0]),
        idx_mapping=torch.tensor(mapping, device="npu"),
        idx_mapping_np=mapping,
        input_ids=i32([9, 10, 20, 30, 19, 10, 50, 51, 52]),
        logits_indices=torch.tensor([0, 1, 2, 3, 4, 5, 8], dtype=torch.int64, device="npu"),
    )
    sampler = SimpleNamespace(
        compute_nans=False,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=i32([1, 9, 2, 1]))),
        sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=np.zeros(num_reqs))),
    )
    logits = torch.zeros((7, 64), device="npu")
    targets = torch.tensor([[10], [30], [0], [40], [20], [63], [0]], dtype=torch.int64, device="npu")
    logits.scatter_(1, targets, 1.0)
    verify = TreeRejectionSampler(sampler, num_reqs, tree_size, logits.device)

    # The first row accepts two children and a bonus. The second row's
    # matching child is truncated. Chunked prefill and empty rows are inactive.
    output = verify(logits, batch)
    assert output.num_sampled.cpu().tolist() == [3, 1, 0, 0]
    assert output.num_rejected.cpu().tolist() == [1, 1, 0, 0]
    assert output.sampled_token_ids[0, :3].cpu().tolist() == [10, 30, 40]
    assert output.sampled_token_ids[1, :1].cpu().tolist() == [20]
    inactive = [-1] * tree_size
    assert batch.spec_tree_path.cpu().tolist() == [[0, 1, 3, *inactive[3:]], [0, *inactive[1:]], inactive, inactive]

    # Selecting the sibling on the next step must clear the old grandchild.
    path_ptr = batch.spec_tree_path.data_ptr()
    logits[0].zero_()
    logits[0, 20] = 1.0
    output = verify(logits, batch)
    assert output.num_sampled.cpu().tolist() == [2, 1, 0, 0]
    assert output.num_rejected.cpu().tolist() == [2, 1, 0, 0]
    assert output.sampled_token_ids[0, :2].cpu().tolist() == [20, 0]
    assert batch.spec_tree_path.data_ptr() == path_ptr
    assert batch.spec_tree_path[0].cpu().tolist() == [0, 2, *inactive[2:]]
