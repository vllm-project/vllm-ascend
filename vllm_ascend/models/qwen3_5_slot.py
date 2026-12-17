# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.model_executor.models.prefix_lm_utils import PrefixLMMixin
from vllm.model_executor.models.qwen3_5_slot import Qwen3_5ForSlotDecision

from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.utils import is_950
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


class AscendSlotDecisionModelState(PrefixLMMixin, AscendMambaHybridModelState):
    """Reuse upstream request ranges and build all cache groups on Ascend."""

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
        metadata = AscendMambaHybridModelState.prepare_attn(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        ranges = self._block_ranges(input_batch)
        if ranges:
            for full, groups in zip(self.full_groups, attn_groups, strict=True):
                if not full:
                    continue
                for group in groups:
                    for layer in group.layer_names:
                        layer_metadata = metadata[layer]
                        if not isinstance(layer_metadata, AscendMetadata):
                            raise RuntimeError("PrefixLM requires Ascend full-attention metadata")
                        layer_metadata.bidirectional_blocks = ranges
        return metadata


class AscendQwen3_5ForSlotDecision(Qwen3_5ForSlotDecision):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        parallel = vllm_config.parallel_config
        if not is_950() or max(parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) != 1:
            raise ValueError("Qwen3.5 SlotDecision requires Ascend 950DT without context parallelism")
        if not vllm_config.model_config.enforce_eager or vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Qwen3.5 SlotDecision requires --enforce-eager and --no-enable-prefix-caching")
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def get_model_state_cls() -> type[AscendSlotDecisionModelState]:
        return AscendSlotDecisionModelState
