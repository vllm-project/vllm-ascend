# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HY4 target/draft MLA projection and packed-cache adaptation."""

import torch
import torch_npu
from torch import nn
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import cache_slots, head_bmm

ACL_FORMAT_ND = 2


class HY4MLACacheMixin:
    """Storage/projection contract shared by HY4 target and embedded DFly."""

    use_fp8_cache: bool
    local_heads: int
    nope_dim: int
    v_dim: int
    latent_dim: int
    kv_b_proj: nn.Module
    _decode_key_projection: torch.Tensor | None
    _decode_value_projection: torch.Tensor | None

    def _pack_kv(self, latent, rope):
        if not self.use_fp8_cache:
            return torch.cat((latent, rope), dim=-1)
        payload, scales = self._quantize_c8(latent)
        return pack_c8_components(payload, rope.contiguous(), scales)

    @staticmethod
    def _quantize_c8(latent):
        return torch_npu.npu_dynamic_block_quant(
            latent.contiguous().unsqueeze(1),
            dst_type=torch.float8_e4m3fn,
            row_block_size=1,
            col_block_size=SFA_QSFA_TILE_SIZE,
        )

    def _kv_b_weights(self):
        weight = self.kv_b_proj.weight.data
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_ND:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
        if weight.dtype == torch.int8:
            # W8A8 post-processing transposes this TP shard to [latent_dim, local_outputs].
            scales = getattr(self.kv_b_proj, "weight_scale_fp32", None)
            outputs = self.local_heads * (self.nope_dim + self.v_dim)
            if scales is None or scales.shape != (outputs,) or weight.shape != (self.latent_dim, outputs):
                raise ValueError("HY4 Flash MLA requires a processed W8A8 KV projection with one scale per output.")
            weight = (weight.T.float() * scales[:, None]).to(torch.bfloat16)
        return weight.reshape(self.local_heads, self.nope_dim + self.v_dim, self.latent_dim).split(
            (self.nope_dim, self.v_dim), dim=1
        )

    def _absorb_query(self, q_nope, q_pe):
        wk = self._decode_key_projection
        wv = self._decode_value_projection
        if wk is None:
            wk, wv = self._kv_b_weights()
            wk = wk.contiguous()
            wv = wv.transpose(1, 2).contiguous()
        # Quant MLA Prolog has already absorbed the key projection for SWA.
        absorbed = getattr(self, "_hy4_quant_prolog", None) is not None and q_nope.shape[-1] == self.latent_dim
        q_latent = q_nope if absorbed else head_bmm(q_nope, wk)
        return torch.cat((q_latent, q_pe), dim=-1), wv

    @staticmethod
    def _gather(cache, block_table, block_size, positions, columns: slice):
        start, end, step = columns.indices(cache.shape[-1])
        if (
            HAS_TRITON
            and cache.device.type == "npu"
            and cache.dtype == torch.uint8
            and cache.ndim == 2
            and cache.is_contiguous()
            and cache.storage_offset() % 4 == 0
            and cache.shape[-1] % 4 == 0
            and step == 1
            and 0 < end - start <= 1024
            and start % 4 == end % 4 == 0
            and positions.device == block_table.device == cache.device
            and positions.dtype in (torch.int32, torch.int64)
            and block_table.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and block_table.ndim in (1, 2)
            and block_table.stride(-1) == 1
            and (block_table.ndim == 1 or (positions.ndim == 2 and positions.shape[0] <= block_table.shape[0]))
        ):
            return gather_paged_field(cache, block_table, positions, block_size, start, end)
        # Gather from dense rows before slicing fields. A column slice of the
        # full cache can cause torch-npu to materialize every page for each read.
        slots = cache_slots(block_table, block_size, positions)
        rows = cache.index_select(0, slots.flatten())[:, columns].contiguous()
        return rows.view(*positions.shape, rows.shape[-1])
