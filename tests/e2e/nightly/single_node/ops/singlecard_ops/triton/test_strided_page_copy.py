# SPDX-License-Identifier: Apache-2.0
"""NPU bitwise page-copy/APC tests, including production per-page strides.

Page counts are bounded for CI; per-page dimensions, strides and nonzero
offsets retain the actual padded GDN cache layout. No performance assertions.
"""

from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops import gdn_tree_apc as apc
from vllm_ascend.ops.triton import strided_page_copy as primitive


@pytest.fixture(scope="module")
def device():
    torch.npu.set_device(0)
    return torch.device("npu:0")


class Storage:
    def __init__(self, device, shape, strides, dtype, offset=9):
        self.shape, self.strides, self.offset = shape, strides, offset
        self.word_dtype = torch.int32 if dtype == torch.float32 else torch.int16
        count = offset + shape[0] * strides[0] + 9
        base = 0x3F800000 if dtype == torch.float32 else 0x3F80
        self.expected = ((torch.arange(count, dtype=torch.int64) % 127) + base).to(self.word_dtype)
        self.view = self.expected.as_strided(shape, strides, offset)
        # Preserve payloads/signed zero, not merely NaN-aware float equality.
        specials = (
            [0x7FC01234, 0x7F800000, -0x800000, -0x80000000]
            if dtype == torch.float32
            else [0x7FC1, 0x7F80, -0x80, -0x8000]
        )
        selection = (1,) + (0,) * (len(shape) - 2) + (slice(0, 4),)
        self.view[selection].copy_(torch.tensor(specials, dtype=self.word_dtype))
        self.backing = self.expected.to(device)
        self.tensor = self.backing.view(dtype).as_strided(shape, strides, offset)

    def check(self):
        torch.npu.synchronize()
        assert torch.equal(self.backing.cpu(), self.expected)


def indices(values, device, dtype=torch.int32, stride=1):
    backing = torch.full((len(values) * stride,), -999, dtype=dtype)
    backing[::stride] = torch.tensor(values, dtype=dtype)
    return backing.to(device)[::stride]


@pytest.mark.parametrize(
    "shape,strides,dtype,offset",
    [
        ((8, 32, 128, 128), (589824, 16384, 128, 1), torch.float32, 204800),
        ((8, 10, 8192), (1179648, 8192, 1), torch.bfloat16, 327680),
        ((8, 8192, 10), (1179648, 10, 1), torch.bfloat16, 41),
        ((8, 2, 3, 4), (128, 24, 6, 1), torch.float32, 17),
    ],
)
@pytest.mark.parametrize("index_dtype,index_stride", [(torch.int32, 1), (torch.int64, 2)])
def test_gather_snapshot_before_permuted_scatter(device, shape, strides, dtype, offset, index_dtype, index_stride):
    storage = Storage(device, shape, strides, dtype, offset)
    source_ids, target_ids = [1, 1, 3], [3, 1, 2]
    # Repeated sources are legal. Destinations MUST be distinct/private: the
    # primitive intentionally performs no host readback to check device IDs.
    assert len(set(target_ids)) == len(target_ids)
    src = indices(source_ids, device, index_dtype, index_stride)
    dst = indices(target_ids, device, index_dtype, index_stride)
    assert primitive.can_copy_strided_pages(storage.tensor, src)
    launches = []
    real_kernel = primitive._copy_pages_kernel

    class Spy:
        def __getitem__(self, grid):
            launch = real_kernel[grid]

            def delegated(*args, **kwargs):
                result = launch(*args, **kwargs)
                launches.append(args[-2])  # Actual GATHER constexpr.
                return result

            return delegated

    with patch.object(primitive, "_copy_pages_kernel", Spy()):
        for _ in range(2):
            snapshot = storage.view[source_ids].clone()
            scratch = primitive.gather_strided_pages(storage.tensor, src)
            assert torch.equal(scratch.view(storage.word_dtype).cpu(), snapshot)
            storage.check()  # Gather never writes ANY cache/padding word.
            for row, page in enumerate(target_ids):
                storage.view[page].copy_(snapshot[row])
            primitive.scatter_strided_pages(storage.tensor, dst, scratch)
            storage.check()
    assert launches == [True, False, True, False]


def test_empty_and_unsupported_metadata_do_not_write(device):
    storage = Storage(device, (8, 2, 3, 4), (128, 24, 6, 1), torch.float32)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    scratch = primitive.gather_strided_pages(storage.tensor, empty)
    primitive.scatter_strided_pages(storage.tensor, empty, scratch)
    storage.check()
    idx = indices([1, 2], device)
    for cache in (
        storage.tensor.to(torch.float16),
        storage.tensor.transpose(1, 2),
        storage.tensor.as_strided((8, 2, 3, 4), (8, 24, 6, 1)),
    ):
        assert not primitive.can_copy_strided_pages(cache, idx)
    storage.check()


@pytest.mark.parametrize("dim_first,batched", [(False, False), (True, False), (False, True)])
def test_apc_complete_state_matches_independent_snapshot(device, dim_first, batched):
    shape, strides = ((12, 7, 10), (400, 13, 1)) if dim_first else ((12, 10, 7), (400, 10, 1))
    conv = Storage(device, shape, strides, torch.bfloat16)
    state = Storage(device, (12, 2, 3, 4), (128, 24, 6, 1), torch.float32)
    page_ids = [[1, 3, 2, 4], [5, 7, 6, 8]]
    pages = torch.tensor(page_ids, dtype=torch.int32, device=device)
    for path_ids in ([[0, 3, 1, 3], [0, 2, 2, 1]], [[0, 1, 0, 2], [0, 3, 1, 2]]):
        # Independent INTEGER snapshots include nonfinite payloads and padding.
        old_conv, old_state = conv.view.clone(), state.view.clone()
        for row, selected in enumerate(path_ids):
            root = page_ids[row][0]
            source = old_conv[root].transpose(0, 1) if dim_first else old_conv[root]
            destination = conv.view[root].transpose(0, 1) if dim_first else conv.view[root]
            for output, node in enumerate(selected):
                destination[2 + output].copy_(source[2 + node])
                state.view[page_ids[row][output]].copy_(old_state[page_ids[row][node]])
        paths = torch.tensor(path_ids, dtype=torch.int32, device=device)
        # Observe REAL gather/scatter calls; wraps keeps the Triton launches.
        # A fallback that happens to return correct state must fail this test.
        with (
            patch.object(primitive, "gather_strided_pages", wraps=primitive.gather_strided_pages) as gathers,
            patch.object(primitive, "scatter_strided_pages", wraps=primitive.scatter_strided_pages) as scatters,
        ):
            if batched:
                apc.linearize_gdn_tree_batch(
                    conv.tensor, state.tensor, pages, paths, 4, dim_first, use_strided_page_copy=True
                )
            else:
                for row in range(2):
                    apc.linearize_gdn_tree_request(
                        conv.tensor, state.tensor, pages[row], paths[row], 4, dim_first, use_strided_page_copy=True
                    )
            assert gathers.call_count == (2 if batched else 4)
            assert scatters.call_count == (2 if batched else 4)
        conv.check()
        state.check()
