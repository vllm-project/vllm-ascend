# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import _Kernel, _Language, load_triton_functions


def test_sparse_chunk_filter_preserves_order_and_empty_rows():
    language = _Language()
    namespace = {"tl": language}
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/sparse_index_remap.py"
    load_triton_functions(path, {"_slice_sparse_indices_kernel"}, namespace)
    kernel = _Kernel(namespace["_slice_sparse_indices_kernel"], language)
    indices = torch.tensor([[9, -1, 5, 4, 8, 3, 7], [0, 1, 9, -1, -1, -1, -1]], dtype=torch.int32)
    starts = torch.tensor([4, 3], dtype=torch.int32)
    ends = torch.tensor([9, 3], dtype=torch.int32)
    output = torch.empty_like(indices)
    counts = torch.empty(2, dtype=torch.int32)
    kernel[(2,)](indices, starts, ends, output, counts, STRIDE=7, K=7, BLOCK=8, num_warps=1)
    assert output.tolist() == [[1, 0, 4, 3, -1, -1, -1], [-1] * 7]
    assert counts.tolist() == [4, 0]
