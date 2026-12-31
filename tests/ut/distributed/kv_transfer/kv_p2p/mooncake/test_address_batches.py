# SPDX-License-Identifier: Apache-2.0
"""Check Mooncake pull address ordering across batch sizes."""

import numpy as np
import numpy.typing as npt
import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks


@pytest.mark.parametrize("groups", [0, 1, 2, 16, 31, 32, 33, 128, 2048])
def test_address_paths_preserve_order_and_existing_output(groups):
    local = [list(range(3 * i, 3 * i + i % 3 + 1)) for i in range(groups)]
    remote = [list(range(5 * i, 5 * i + len(group))) for i, group in enumerate(local)]
    src_chunks: list[npt.NDArray[np.uint64]] = [np.array([11], dtype=np.uint64)]
    dst_chunks: list[npt.NDArray[np.uint64]] = [np.array([22], dtype=np.uint64)]
    length_chunks: list[npt.NDArray[np.uint64]] = [np.array([33], dtype=np.uint64)]
    ranges = (
        np.array([group[0] for group in local], dtype=np.uint64),
        np.array([group[0] for group in remote], dtype=np.uint64),
        np.array([len(group) for group in local], dtype=np.uint64),
    )
    MooncakePullRecvingThread._append_block_transfer_addresses(
        ranges, 1000, 2000, 128, 256, 64, src_chunks, dst_chunks, length_chunks, 7, 9
    )
    src = concat_uint64_chunks(src_chunks).tolist()
    dst = concat_uint64_chunks(dst_chunks).tolist()
    lengths = concat_uint64_chunks(length_chunks).tolist()
    assert src == [11] + [1000 + group[0] * 128 + 7 for group in local]
    assert dst == [22] + [2000 + group[0] * 256 + 9 for group in remote]
    assert lengths == [33] + [64 * len(group) for group in local]
