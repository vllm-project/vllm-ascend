# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HY4 target/draft MLA projection and packed-cache helpers."""

import torch
import torch_npu
from torch import nn

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field, supports_paged_field_gather
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import cache_slots, head_bmm
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND


def quantize_hy4_c8(latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_dynamic_block_quant(
        latent.contiguous().unsqueeze(1),
        dst_type=torch.float8_e4m3fn,
        row_block_size=1,
        col_block_size=SFA_QSFA_TILE_SIZE,
    )


def pack_hy4_kv(latent: torch.Tensor, rope: torch.Tensor, *, use_fp8_cache: bool) -> torch.Tensor:
    if not use_fp8_cache:
        return torch.cat((latent, rope), dim=-1)
    payload, scales = quantize_hy4_c8(latent)
    return pack_c8_components(payload, rope.contiguous(), scales)


def split_mla_kv_b_weights(
    kv_b_proj: nn.Module,
    local_heads: int,
    nope_dim: int,
    v_dim: int,
    latent_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = kv_b_proj.weight.data
    if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_ND:
        weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_ND)
    return weight.reshape(local_heads, nope_dim + v_dim, latent_dim).split((nope_dim, v_dim), dim=1)


def prepare_mla_decode_projections(
    kv_b_proj: nn.Module,
    local_heads: int,
    nope_dim: int,
    v_dim: int,
    latent_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    wk, wv = split_mla_kv_b_weights(kv_b_proj, local_heads, nope_dim, v_dim, latent_dim)
    return wk.contiguous(), wv.transpose(1, 2).contiguous()


def absorb_mla_query(q_nope: torch.Tensor, q_pe: torch.Tensor, wk: torch.Tensor) -> torch.Tensor:
    return torch.cat((head_bmm(q_nope, wk), q_pe), dim=-1)


def gather_paged_cache_rows(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    positions: torch.Tensor,
    columns: slice,
) -> torch.Tensor:
    start, end, step = columns.indices(cache.shape[-1])
    if supports_paged_field_gather(cache, block_table, positions, start, end, step):
        return gather_paged_field(cache, block_table, positions, block_size, start, end)
    # Gather from dense rows before slicing fields. A column slice of the
    # full cache can cause torch-npu to materialize every page for each read.
    slots = cache_slots(block_table, block_size, positions)
    rows = cache.index_select(0, slots.flatten())[:, columns].contiguous()
    return rows.view(*positions.shape, rows.shape[-1])
