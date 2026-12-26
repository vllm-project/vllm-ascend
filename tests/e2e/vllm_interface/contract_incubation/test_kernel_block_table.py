# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the kernel-block-table view used by packed KV caches.

Targets the public entry points ``AttentionGroup.map_to_kernel_block_table``
and ``AttentionGroup.build_metadata`` (which routes through the private
``_with_kernel_block_table``). Pure CPU and vendor-neutral: the group is a
``@dataclass(eq=False, slots=True)`` so it can be constructed directly with a
stub spec exposing only ``.block_size`` and CPU int32 tensors; no attention
backend, no distributed init, no real model.

When a backend needs blocks smaller than the KV-cache manager's, its block
table must address *kernel* blocks: kernel block ``j`` of manager block ``b``
is ``b * stride + j``. Every attention backend's ``build_metadata`` /
cudagraph-capture path and the spec-decode FULL-graph refresh
(``speculator._map_kernel_block_tables``) rely on this expansion. Upstream has
no behavior test for the mapping itself; here we pin the expansion formula,
the per-ubatch buffer slicing, input immutability, and the metadata
pass-through contract that those consumers depend on.
"""

import dataclasses

import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.utils import AttentionGroup


class _StubSpec:
    """map_to_kernel_block_table only reads ``.block_size``."""

    def __init__(self, block_size):
        self.block_size = block_size


class _RecordingBuilder:
    """Captures the metadata object handed to the backend builder."""

    def __init__(self):
        self.built = None
        self.captured = None

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        self.built = common_attn_metadata
        return ("built", common_prefix_len, kwargs)

    def build_for_cudagraph_capture(self, common_attn_metadata):
        self.captured = common_attn_metadata
        return "captured"


def _make_group(
    *,
    block_size=16,
    kernel_block_size=4,
    kernel_block_stride=0,
    num_builders=2,
    max_reqs=8,
    width=64,
):
    """Construct an AttentionGroup with a preallocated kernel block table.

    Mirrors the buffer layout ``create_metadata_builders`` allocates:
    ``kernel_block_table[num_builders, max_reqs, width]`` int32 and
    ``kernel_block_offsets = arange(block_size // kernel_block_size)``.
    """
    group = AttentionGroup(
        backend=object,  # unused on the mapping / build path
        layer_names=["layer0"],
        kv_cache_spec=_StubSpec(block_size),
        kv_cache_group_id=0,
        kernel_block_size=kernel_block_size,
        kernel_block_stride=kernel_block_stride,
    )
    if kernel_block_size is not None:
        group.kernel_block_table = torch.zeros(
            num_builders, max_reqs, width, dtype=torch.int32
        )
        group.kernel_block_offsets = torch.arange(
            block_size // kernel_block_size, dtype=torch.int32
        )
    group.metadata_builders = [_RecordingBuilder() for _ in range(num_builders)]
    return group


def _make_common(block_table, num_reqs=None):
    rows = block_table.shape[0]
    num_reqs = rows if num_reqs is None else num_reqs
    return CommonAttentionMetadata(
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32),
        query_start_loc_cpu=torch.arange(rows + 1, dtype=torch.int32),
        seq_lens=torch.full((rows,), 8, dtype=torch.int32),
        num_reqs=num_reqs,
        num_actual_tokens=rows,
        max_query_len=1,
        max_seq_len=8,
        block_table_tensor=block_table,
        slot_mapping=torch.zeros(rows, dtype=torch.int64),
    )


# --- expansion formula -------------------------------------------------------


@pytest.mark.cpu_test
@pytest.mark.parametrize("kernel_block_stride", [0, 7])
def test_expansion_formula(kernel_block_stride):
    block_size, kernel_block_size = 16, 4
    group = _make_group(
        block_size=block_size,
        kernel_block_size=kernel_block_size,
        kernel_block_stride=kernel_block_stride,
    )
    block_table = torch.tensor([[0, 3, 5], [2, 4, 9]], dtype=torch.int32)
    out = group.map_to_kernel_block_table(block_table)

    bpr = block_size // kernel_block_size  # kernel blocks per manager block
    stride = kernel_block_stride or bpr
    assert out.shape == (2, 3 * bpr)
    for r in range(2):
        for c in range(3):
            for j in range(bpr):
                assert out[r, c * bpr + j].item() == block_table[r, c].item() * stride + j


@pytest.mark.cpu_test
def test_stride_defaults_to_blocks_per_kv_block():
    group = _make_group(block_size=16, kernel_block_size=4, kernel_block_stride=0)
    block_table = torch.tensor([[1, 2]], dtype=torch.int32)
    out = group.map_to_kernel_block_table(block_table)
    # stride 0 → falls back to blocks_per_kv_block = 4
    assert out[0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]


@pytest.mark.cpu_test
def test_input_block_table_not_modified():
    group = _make_group()
    block_table = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    before = block_table.clone()
    group.map_to_kernel_block_table(block_table)
    assert torch.equal(block_table, before)


@pytest.mark.cpu_test
def test_ubatch_idx_selects_distinct_buffer_slice():
    group = _make_group(num_builders=2)
    bt0 = torch.tensor([[1, 2]], dtype=torch.int32)
    bt1 = torch.tensor([[5, 6]], dtype=torch.int32)
    out0 = group.map_to_kernel_block_table(bt0, ubatch_idx=0)
    out1 = group.map_to_kernel_block_table(bt1, ubatch_idx=1)
    # Each ubatch writes its own persistent slice; neither clobbers the other.
    assert out0[0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    assert out1[0].tolist() == [20, 21, 22, 23, 24, 25, 26, 27]
    assert torch.equal(group.kernel_block_table[0, :1, :8], out0)
    assert torch.equal(group.kernel_block_table[1, :1, :8], out1)


@pytest.mark.cpu_test
def test_none_kernel_block_size_returns_same_object():
    group = _make_group(kernel_block_size=None)
    block_table = torch.tensor([[1, 2]], dtype=torch.int32)
    assert group.map_to_kernel_block_table(block_table) is block_table


# --- build_metadata pass-through --------------------------------------------


@pytest.mark.cpu_test
def test_build_metadata_none_kernel_passes_same_object():
    group = _make_group(kernel_block_size=None)
    common = _make_common(torch.tensor([[1, 2]], dtype=torch.int32))
    group.build_metadata(common, ubatch_idx=0)
    assert group.metadata_builders[0].built is common


@pytest.mark.cpu_test
def test_build_metadata_maps_only_block_table_field():
    group = _make_group(block_size=16, kernel_block_size=4)
    block_table = torch.tensor([[1, 2]], dtype=torch.int32)
    common = _make_common(block_table)
    group.build_metadata(common, ubatch_idx=0)
    built = group.metadata_builders[0].built

    assert built is not common
    # Only block_table_tensor changes; every other field is preserved.
    assert built.block_table_tensor is not common.block_table_tensor
    for f in dataclasses.fields(CommonAttentionMetadata):
        if f.name == "block_table_tensor":
            continue
        assert getattr(built, f.name) is getattr(common, f.name), f.name
    # The mapped table follows the expansion formula.
    assert built.block_table_tensor[0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    # The caller's original metadata is untouched.
    assert common.block_table_tensor is block_table


@pytest.mark.cpu_test
def test_build_metadata_routes_to_selected_ubatch_builder():
    group = _make_group(num_builders=2)
    common = _make_common(torch.tensor([[1, 2]], dtype=torch.int32))
    group.build_metadata(common, ubatch_idx=1, common_prefix_len=3)
    assert group.metadata_builders[0].built is None
    assert group.metadata_builders[1].built is not None


@pytest.mark.cpu_test
def test_cudagraph_capture_uses_mapped_table():
    group = _make_group(block_size=16, kernel_block_size=4)
    common = _make_common(torch.tensor([[2, 3]], dtype=torch.int32))
    group.build_metadata_for_cudagraph_capture(common, ubatch_idx=0)
    captured = group.metadata_builders[0].captured
    assert captured is not common
    assert captured.block_table_tensor[0].tolist() == [8, 9, 10, 11, 12, 13, 14, 15]