# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compact DFly history mirrors and per-invocation scratch pages."""

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_c8_rows

# Native QSFA limits each draft attention invocation to eight requests.
ATTENTION_BATCH_CHUNK = 8


def mirror_layer_suffixes(config) -> tuple[str, ...]:
    """Use the same selection for physical allocation and KV block accounting."""
    speculative = getattr(config, "speculative_config", None)
    if (
        getattr(speculative, "method", None) != "dfly"
        or config.kv_transfer_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8"
        or config.scheduler_config.disable_hybrid_kv_cache_manager
        or not HAS_TRITON
        or not is_950()
    ):
        return ()
    from vllm_ascend.ascend_config import KVPPConfig

    if KVPPConfig.from_vllm_config(config).size != 1:
        return ()
    width = speculative.num_speculative_tokens + 1
    if not 1 < width <= config.cache_config.block_size:
        return ()
    layers = speculative.draft_model_config.hf_text_config.target_kv_layers
    return tuple(f".layers.{i}.self_attn.attn" for i in sorted(set(layers)))


def supports_mirror_layout(cache_config) -> bool:
    """The engine resolves the physical layout after constructing the model."""
    layout = cache_config.get_resolved_kv_cache_layout()
    return layout.is_layer_compact and layout.is_block_compact


class DFlyC8Mirror:
    """One compact C8 row per physical target slot followed by reusable draft pages."""

    def __init__(self, block_size: int, device: torch.device):
        self.block_size = block_size
        self.first_page = 0
        # Profile the fixed workspace during model loading. Only history scales
        # with the block count and is charged to the KV pool.
        self.cache = torch.empty((ATTENTION_BATCH_CHUNK * block_size, C8_ROW_BYTES), dtype=torch.uint8, device=device)

    def bind(self, target: torch.Tensor) -> None:
        if target.ndim != 4 or target.dtype != torch.uint8:
            raise ValueError("DFly C8 mirror requires a packed paged target cache")
        # The runner can split scheduler blocks into smaller kernel pages.
        self.block_size = target.shape[2]
        self.first_page = target.shape[0] * target.shape[1]
        # Release previous storage before allocating the combined backing.
        self.cache = target.new_empty((0,))
        self.cache = target.new_empty(((self.first_page + ATTENTION_BATCH_CHUNK) * self.block_size, C8_ROW_BYTES))

    def write(self, slots, payload, rope, scales) -> None:
        write_c8_rows(self.cache, slots, payload, rope, scales)
