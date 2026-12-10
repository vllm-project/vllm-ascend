# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eager DCP for Ergo's full-attention layers."""

from dataclasses import replace

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
from vllm_ascend.attention.context_parallel.common_cp import DCPImplMixin

logger = init_logger(__name__)


class AscendErgoDCPImpl(DCPImplMixin, AscendAttentionBackendImpl):
    can_return_lse_for_decode = True
    _kv_tile_size = 2048

    def _sequence_attention(self, query, block_table, seq_len):
        tokens, heads, head_size = query.shape
        num_kv_heads = self.num_kv_heads
        queries_per_kv = heads // num_kv_heads
        queries = query.transpose(0, 1).reshape(num_kv_heads, queries_per_kv * tokens, head_size).float()
        query_positions = torch.arange(seq_len - tokens, seq_len, device=query.device)
        stripe = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        stride = stripe * self.dcp_size
        rounds, remainder = divmod(seq_len, stride)
        local_len = rounds * stripe + min(max(remainder - self.dcp_rank * stripe, 0), stripe)
        block_size = self.key_cache.shape[1]

        out = queries.new_zeros(queries.shape)
        lse = queries.new_full(queries.shape[:-1], -torch.inf)
        for start in range(0, local_len, self._kv_tile_size):
            local = torch.arange(start, min(start + self._kv_tile_size, local_len), device=query.device)
            positions = local // stripe * stride + self.dcp_rank * stripe + local % stripe
            blocks = block_table[local // block_size].long()
            in_block = local % block_size
            keys = self.key_cache[blocks, in_block].transpose(0, 1).float()
            values = self.value_cache[blocks, in_block].transpose(0, 1).float()
            scores = (queries @ keys.transpose(-1, -2)) * self.scale
            scores = scores.view(num_kv_heads, queries_per_kv, tokens, -1)
            scores.masked_fill_(positions > query_positions[:, None], -torch.inf)
            scores = scores.flatten(1, 2)
            tile_lse = torch.logsumexp(scores, dim=-1)
            # A rank may have no visible tokens for one of the first queries.
            tile_anchor = torch.where(torch.isfinite(tile_lse), tile_lse, 0.0)
            tile_out = (scores - tile_anchor.unsqueeze(-1)).exp() @ values
            merged_lse = torch.logaddexp(lse, tile_lse)
            anchor = torch.where(torch.isfinite(merged_lse), merged_lse, 0.0)
            out = out * (lse - anchor).exp().unsqueeze(-1) + tile_out * (tile_lse - anchor).exp().unsqueeze(-1)
            lse = merged_lse
        return out.view(heads, tokens, head_size).transpose(0, 1), lse.view(heads, tokens).transpose(0, 1)

    def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
        # SlidingWindowManager already evicts old tokens locally and expects
        # unsharded block tables. Use the existing kernel for those layers.
        if self.sliding_window is not None:
            return super().forward_impl(query, key, value, kv_cache, attn_metadata, output)

        tokens = attn_metadata.num_actual_tokens
        if not tokens:
            return output
        queries = self._dcp_all_gather(query[:tokens], dim=1)
        start = 0
        pieces = []
        for row, (end, seq_len) in enumerate(zip(attn_metadata.actual_seq_lengths_q, attn_metadata.seq_lens_list)):
            partial, lse = self._sequence_attention(queries[start:end], attn_metadata.block_tables[row], seq_len)
            pieces.append(torch.cat((partial, lse.unsqueeze(-1)), dim=-1))
            start = end
        local = torch.cat(pieces)
        # Gather normalized partials and their LSEs in FP32. Slice the local
        # TP heads after gathering to avoid combining unused output heads.
        gathered = self._dcp_all_gather(local, dim=0).view(self.dcp_size, tokens, queries.size(1), -1)
        first = self.dcp_rank * self.num_heads
        gathered = gathered[:, :, first : first + self.num_heads]
        values, lse = gathered[..., :-1], gathered[..., -1:]
        output[:tokens].copy_((values * lse.softmax(dim=0)).sum(dim=0))
        return output


class AscendErgoDCPBackend(AscendAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[AscendErgoDCPImpl]:
        return AscendErgoDCPImpl

    @classmethod
    def get_runtime_shapes(cls, spec, num_blocks, layout, kernel_block_size=None):
        return AscendAttentionBackend.get_runtime_shapes(spec, num_blocks, layout, kernel_block_size)


class AscendErgoAttentionLayer(Attention):
    def __init__(self, *args, **kwargs):
        parallel = get_current_vllm_config().parallel_config
        if parallel.decode_context_parallel_size > 1:
            kwargs["attn_backend"] = AscendErgoDCPBackend
        super().__init__(*args, **kwargs)

    def get_kv_cache_config(self, vllm_config):
        config = super().get_kv_cache_config(vllm_config)
        if config is not None and vllm_config.parallel_config.decode_context_parallel_size > 1:
            sharded = config.manager_cls is FullAttentionManager
            logger.info_once("Ergo DCP cache policy: %s, sharded=%s", config.manager_cls.__name__, sharded)
            return replace(config, spec=replace(config.spec, dcp_sharded=sharded))
        return config
