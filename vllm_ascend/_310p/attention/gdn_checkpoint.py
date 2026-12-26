# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Export 310P GDN prefill checkpoints from native FwdH chunk starts."""

from dataclasses import dataclass

import torch
from vllm.logger import logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import CHUNK_SIZE
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import get_mamba_cache_mode


def initialize_gdn_checkpoints_310(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    config = layer.vllm_config
    if (
        config.model_config.dtype != torch.float16
        or get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.parallel_config.use_ubatching
        or config.kv_transfer_config is not None
        or config.speculative_config is not None
        or is_conv_state_dim_first()
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
        or layer.conv_kernel_size != 4
    ):
        logger.warning_once(
            "Ignoring gdn_internal_prefill_checkpoints on 310P. Requires FP16, prefix caching, "
            "PCP=1, K=V=128, conv width 4 with SD layout, no ubatching, KV transfer or speculative decoding."
        )
        return
    layer._ascend_internal_checkpoint_enabled = True
    layer._checkpoint_alignment = CHUNK_SIZE


def _unpack_chunk_states(h: torch.Tensor, chunks: torch.Tensor, *, nz: bool) -> torch.Tensor:
    """Gather only selected [H, chunk, K, V] slots, returning cache order [N, H, V, K]."""
    states = h[0].index_select(1, chunks).transpose(0, 1)
    if not nz:
        return states.transpose(-1, -2).contiguous()
    # Native 310P FwdH/FwdO share zN(K,V): [V/16, K, 16].
    n, heads, k, v = states.shape
    return states.reshape(n, heads, v // 16, k, 16).transpose(-1, -2).reshape(n, heads, v, k)


@dataclass(frozen=True)
class GDNCheckpoint310:
    pages: torch.Tensor
    chunks: torch.Tensor
    conv_rows: torch.Tensor

    @classmethod
    def build(cls, metadata: GDNAttentionMetadata) -> "GDNCheckpoint310 | None":
        checkpoint = metadata.checkpoint
        if checkpoint is None:
            return None
        # The common builder already removed empty prefill rows and masked
        # unallocated pages. Compact once per batch, never once per layer.
        offsets = checkpoint.checkpoint_offsets
        rows = torch.nonzero(offsets > 0, as_tuple=True)[0]
        if rows.numel() == 0:
            return None
        offsets = offsets.index_select(0, rows).long()
        starts = metadata.prefill_query_start_loc.long()
        # 310P packs leading decodes as one padded chunk each. FwdH pads
        # every sequence separately, while the convolution sees unpadded QKV.
        lengths = starts[1:] - starts[:-1]
        counts = (lengths + CHUNK_SIZE - 1) // CHUNK_SIZE
        first = counts.cumsum(0) - counts + metadata.num_decodes
        chunks = first.index_select(0, rows) + offsets // CHUNK_SIZE
        ends = starts.index_select(0, rows) + metadata.num_decode_tokens + offsets
        conv_rows = ends[:, None] + torch.arange(-3, 0, device=ends.device)
        return cls(checkpoint.state_indices.index_select(0, rows).long(), chunks, conv_rows.flatten())

    def export(self, h: torch.Tensor, *, raw_qkv: torch.Tensor, conv: torch.Tensor, ssm: torch.Tensor) -> None:
        # Native WY and the zN FwdH ABI shipped together. Older 310P
        # extensions use Torch WY and emit ordinary row-major K,V states.
        nz = hasattr(torch.ops._C_ascend, "chunk_gated_delta_rule_compute_wy")
        states = _unpack_chunk_states(h, self.chunks, nz=nz)
        history = raw_qkv.index_select(0, self.conv_rows)
        # Preserve padded page strides. Never reshape the cache into a copy.
        conv.view(conv.size(0), -1).index_copy_(0, self.pages, history.view(self.pages.numel(), -1).to(conv.dtype))
        ssm.view(ssm.size(0), -1).index_copy_(0, self.pages, states.flatten(1).to(ssm.dtype))
