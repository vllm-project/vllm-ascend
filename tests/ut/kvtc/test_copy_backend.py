# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import torch

from vllm_ascend.kvtc.copy_backend import DIRECTION_H2D, build_params, copy_blocks


def test_merge_only_jointly_contiguous_blocks():
    src = {"a": torch.empty(12, 4), "b": torch.empty(12, 7, dtype=torch.int8)}
    dst = {k: torch.empty_like(v) for k, v in src.items()}
    params = build_params(src, dst, DIRECTION_H2D)
    with patch.object(torch.ops._C_ascend, "swap_blocks_batch", create=True) as submit:
        copy_blocks([], [], params)
        submit.assert_not_called()
        # One source is read twice. The last two pairs are adjacent only on
        # the source side. None of those boundaries may be merged.
        copy_blocks([1, 2, 3, 4, 5, 5, 6, 8, 9], [0, 1, 2, 3, 4, 5, 6, 7, 9], params)
        submit.assert_called_once()
        sources, destinations, sizes, direction, small = submit.call_args.args
    assert direction == DIRECTION_H2D and small
    assert sources.tolist() == [t[i].data_ptr() for t in src.values() for i in [1, 5, 8, 9]]
    assert destinations.tolist() == [t[i].data_ptr() for t in dst.values() for i in [0, 5, 7, 9]]
    assert sizes.tolist() == [80, 32, 16, 16, 35, 14, 7, 7]


def test_two_plane_pca_chunk_fits_queued_descriptor_limit():
    src = {k: torch.empty(8, 12) for k in ("k", "v")}
    dst = {k: torch.empty_like(v) for k, v in src.items()}
    params = build_params(src, dst, DIRECTION_H2D)
    with patch.object(torch.ops._C_ascend, "swap_blocks_batch", create=True) as submit:
        copy_blocks(list(range(8)), list(range(8)), params)
        submit.assert_called_once()
        _, _, sizes, _, small = submit.call_args.args
    assert small and sizes.tolist() == [48] * 16
