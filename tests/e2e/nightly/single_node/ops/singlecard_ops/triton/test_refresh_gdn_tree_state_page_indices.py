# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import GDNTreePageBatch, GDNTreePagePointers


@pytest.mark.parametrize("slots", [2, 17, 33, 129])
def test_refresh_gdn_tree_pages_matches_copy_and_gather(slots):
    # Siblings share an initial column. The accepted root can start elsewhere.
    host_columns = torch.arange(slots, dtype=torch.int64).unsqueeze(0) // 2
    host_columns[0, 0] = slots - 1
    columns = host_columns.npu()
    batch = GDNTreePageBatch(GDNTreePagePointers())
    builder = Mock()
    groups = []
    for offset in (100, 1000):
        # The block table can contain columns beyond this verification row.
        host_pages = torch.arange(offset, offset + slots + 2, dtype=torch.int32).unsqueeze(0)
        src = host_pages.npu()
        dst = src.new_full((1, slots), -1)
        init = torch.full_like(dst, -1)
        metadata = SimpleNamespace(
            spec_state_indices_tensor=dst,
            spec_decode_metadata=SimpleNamespace(init_state_indices=init),
        )
        assert batch.add(columns, src, builder, metadata)
        groups.append((host_pages, src, dst, init))

    batch.finish(columns)

    assert builder._finalize_metadata.call_count == len(groups)
    for host_pages, src, dst, init in groups:
        torch.testing.assert_close(src.cpu(), host_pages, rtol=0, atol=0)
        torch.testing.assert_close(dst.cpu(), host_pages[:, :slots], rtol=0, atol=0)
        torch.testing.assert_close(init.cpu(), host_pages.gather(1, host_columns), rtol=0, atol=0)
