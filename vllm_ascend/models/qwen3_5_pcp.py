# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN token maps for Qwen3.5-397B deployments with a PCP backend."""

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_ascend.attention.gdn_attn_builder import AscendGDNPCPMetadataBuilder
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


class Qwen35Moe397BPCPModelState(AscendMambaHybridModelState):
    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        # Graph capture and replay need each builder's persistent buffer addresses.
        builders: list[AscendGDNPCPMetadataBuilder] = []
        if not for_capture and cudagraph_mode != CUDAGraphMode.FULL:
            builders = [
                builder
                for groups in attn_groups
                for group in groups_with_metadata_builders(groups)
                if isinstance(builder := group.get_metadata_builder(0), AscendGDNPCPMetadataBuilder)
            ]

        # A later step may overwrite the same restore tensor in place.
        cache: dict[tuple, tuple[torch.Tensor, ...]] = {}
        for builder in builders:
            builder.pcp_permutation_cache = cache
        try:
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        finally:
            for builder in builders:
                builder.pcp_permutation_cache = None
