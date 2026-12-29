# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Exercises native A3 sparse attention")
@torch.inference_mode()
def test_sparse_attn_level3_compressed_page_order():
    length, heads, dim = 1024, 8, 512
    page_size, ratio, topk = 64, 4, 512
    pages = length // ratio // page_size
    generator = torch.Generator().manual_seed(137)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=generator, device="cpu").to(dtype)

    q = rand(length, heads, dim).npu()
    ori = rand(length // page_size, page_size, 1, dim).npu()
    cmp_kv = rand(pages, page_size, 1, dim)
    sinks = rand(heads, dtype=torch.float32).npu()
    ori_table = torch.arange(len(ori), dtype=torch.int32, device="npu").view(1, -1)
    cmp_table = torch.arange(pages, dtype=torch.int32, device="cpu")

    # Interleave pages so adjacent Top-K entries span pages. Only completed
    # compression groups are visible, including rows with an unpaired last entry.
    order = torch.arange(length // ratio, dtype=torch.int32, device="cpu").view(pages, page_size).T.flatten()
    indices = torch.full((length, 1, topk), -1, dtype=torch.int32, device="cpu")
    for count in range(1, length // ratio + 1):
        start = count * ratio - 1
        indices[start : start + ratio, 0, :count] = order[order < count]
    indices = indices.npu()

    cu = torch.tensor([0, length], dtype=torch.int32, device="npu")
    options = dict(
        cu_seqlens_q=cu,
        cu_seqlens_ori_kv=cu,
        seqused_kv=torch.tensor([length], dtype=torch.int32, device="npu"),
        ori_win_left=127,
        ori_win_right=0,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        cmp_ratio=ratio,
        layout_q="TND",
        layout_kv="PA_ND",
    )
    ops = torch.ops._C_ascend

    def run(kv, table):
        out, _ = ops.npu_sparse_attn_sharedkv(
            q,
            **options,
            ori_kv=ori,
            ori_block_table=ori_table,
            cmp_kv=kv.npu(),
            cmp_block_table=table.view(1, -1).npu(),
            cmp_sparse_indices=indices,
            sinks=sinks,
            softmax_scale=dim**-0.5,
            metadata=metadata,
        )
        return out.cpu()

    previous = torch.npu._get_deterministic_level()
    try:
        torch.npu.set_deterministic_level(3)
        metadata = ops.npu_sparse_attn_sharedkv_metadata(
            heads,
            1,
            dim,
            **options,
            batch_size=1,
            max_seqlen_q=length,
            max_seqlen_kv=length,
            cmp_topk=topk,
            has_ori_kv=True,
            has_cmp_kv=True,
            device="npu",
        )
        original = run(cmp_kv, cmp_table)
        # Reverse both the storage and the mapping so every logical KV stays identical.
        remapped = run(cmp_kv.flip(0), cmp_table.flip(0))
    finally:
        torch.npu.set_deterministic_level(previous)

    assert torch.isfinite(original).all()
    assert torch.equal(original.view(torch.uint8), remapped.view(torch.uint8))
