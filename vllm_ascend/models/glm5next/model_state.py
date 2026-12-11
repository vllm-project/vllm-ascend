# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

from .kda import Glm5NextLinearAttention, _supports_tilelang_kda_prefill

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables


class Glm5NextModelState(AscendMambaHybridModelState):
    def initialize_kv_cache(self, kv_cache_config: "KVCacheConfig", block_tables: "BlockTables") -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        dtype = self.vllm_config.model_config.dtype
        kernel_config = getattr(self.vllm_config, "kernel_config", None)
        # Profiling may bind a temporary cache outside the runner's registration window.
        if (
            dtype != torch.bfloat16
            or not _supports_tilelang_kda_prefill()
            or not getattr(kernel_config, "enable_jit_warmup", True)
            or JitWarmupRegistry._active.get() is None
        ):
            return

        layer_names = (name for group in kv_cache_config.kv_cache_groups for name in group.layer_names)
        for layer in get_layers_from_vllm_config(self.vllm_config, Glm5NextLinearAttention, layer_names).values():
            layer.register_tilelang_kda_prefill_warmup(dtype)
