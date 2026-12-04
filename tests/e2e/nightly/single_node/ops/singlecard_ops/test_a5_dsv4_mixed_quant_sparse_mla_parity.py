# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A5 DeepSeek V4 C4 FP8 sparse attention parity against the custom OPP."""

import os

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
    mixed_quant_sparse_flash_mla_fp8,
    mixed_quant_sparse_flash_mla_metadata_fp8,
)
from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import enable_custom_op


def _bf16_bits(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _both_cache_layouts(rng, length, strided):
    page_size = 128
    pages = length // page_size
    shape = (2 * pages, page_size, 1)
    rope = _bf16_bits(rng.normal(0, 0.25, (*shape, 64))).view(np.uint8)
    values = np.array([0xB8, 0, 0x38], np.uint8)[rng.integers(0, 3, (*shape, 448))]
    exp = rng.integers(124, 128, (*shape, 7), dtype=np.uint8)
    table = rng.permutation(2 * pages).reshape(2, pages).astype(np.int32)

    def pack(width, scale):
        storage = np.full((2 * pages, page_size + int(strided), 1, width), 0x38, np.uint8)
        packed = storage[:, :page_size]
        packed[...] = 0
        packed[..., :128] = rope
        packed[..., 128:576] = values
        packed[..., 576 : 576 + scale.shape[-1]] = scale
        return torch.from_numpy(storage).npu().view(torch.float8_e4m3fn)[:, :page_size]

    return pack(640, exp), pack(608, (exp.astype(np.uint16) << 7).view(np.uint8)), torch.from_numpy(table).npu()


@pytest.mark.parametrize("qlen,strided", [(1, False), (1, True), (8, True)])
def test_a5_dsv4_c4_fp8_parity(qlen, strided):
    if os.getenv("VLLM_ASCEND_RUN_A5_CANN930_PARITY") != "1":
        pytest.skip("Opt in with a CANN 9.3.0 A5 environment and the legacy custom OPP")
    if not is_950():
        pytest.skip("Requires Ascend 950")
    enable_custom_op()
    rng = np.random.default_rng(123)
    old_ori, new_ori, ori_pages = _both_cache_layouts(rng, 512, strided)
    old_cmp, new_cmp, cmp_pages = _both_cache_layouts(rng, 128, strided)
    q_bits = _bf16_bits(rng.normal(0, 0.25, (2 * qlen, 64, 512)))
    q = torch.from_numpy(q_bits).view(torch.bfloat16).npu()
    indices = torch.full((2 * qlen, 1, 512), -1, dtype=torch.int32, device="npu")
    indices[..., :128] = torch.arange(128, dtype=torch.int32, device="npu")
    kwargs = {
        "seqused_kv": torch.full((2,), 512, dtype=torch.int32, device="npu"),
        "cu_seqlens_q": torch.arange(3, dtype=torch.int32, device="npu") * qlen,
        "cmp_ratio": 4,
        "layout_q": "TND",
        "ori_win_left": 127,
    }
    meta_kwargs = dict(num_heads_q=64, num_heads_kv=1, head_dim=512,
                       batch_size=2, max_seqlen_q=qlen, max_seqlen_kv=512, cmp_topk=512)
    attend_kwargs = dict(ori_block_table=ori_pages, cmp_block_table=cmp_pages, cmp_sparse_indices=indices,
                         sinks=torch.zeros(64, dtype=torch.float32, device="npu"), softmax_scale=512 ** -0.5)
    legacy_kwargs = dict(layout_kv="PA_ND", kv_quant_mode=1, tile_size=64, rope_head_dim=64,
                         ori_mask_mode=4, cmp_mask_mode=3)
    legacy = torch.ops._C_ascend
    old_meta = legacy.npu_kv_quant_sparse_attn_sharedkv_metadata(
        has_ori_kv=True, has_cmp_kv=True, **legacy_kwargs, **meta_kwargs, **kwargs
    )
    old_out, _ = legacy.npu_kv_quant_sparse_attn_sharedkv(
        q, ori_kv=old_ori, cmp_kv=old_cmp, metadata=old_meta, **legacy_kwargs, **attend_kwargs, **kwargs
    )
    new_meta = mixed_quant_sparse_flash_mla_metadata_fp8(**meta_kwargs, **kwargs)
    new_out, _ = mixed_quant_sparse_flash_mla_fp8(
        q, ori_kv=new_ori, cmp_kv=new_cmp, metadata=new_meta, max_seqlen_kv=512, **attend_kwargs, **kwargs
    )
    old_cpu, new_cpu = old_out.cpu(), new_out.cpu()
    assert torch.isfinite(old_cpu).all() and torch.isfinite(new_cpu).all()
    if qlen == 1:
        torch.testing.assert_close(new_cpu, old_cpu, rtol=0, atol=0)
    else:
        lower = torch.nextafter(old_cpu, torch.full_like(old_cpu, -torch.inf))
        upper = torch.nextafter(old_cpu, torch.full_like(old_cpu, torch.inf))
        assert ((new_cpu >= lower) & (new_cpu <= upper)).all()
