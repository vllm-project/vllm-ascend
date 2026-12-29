# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.utils import enable_sfa, vllm_version_is

if not vllm_version_is("0.36.0"):
    from vllm.config import ParallelGroup, VllmConfig
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, GlmMoeDsaForCausalLM

    class AscendGlmMoeDsaConfig(GlmMoeDsaForCausalLM):
        @classmethod
        def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
            groups = vllm_config.parallel_config.tensor_parallel_group_sizes
            had_q_proj = ParallelGroup.Q_PROJ in groups
            super().verify_and_update_config(vllm_config)
            # TODO(vllm-project/vllm#71466): Drop this cleanup when GLM defaults
            # respect platform Q replication support. Keep explicit and legacy overrides.
            if not had_q_proj and (enable_sfa(vllm_config) or vllm_config.lora_config is not None):
                groups.pop(ParallelGroup.Q_PROJ, None)

    MODELS_CONFIG_MAP["GlmMoeDsaForCausalLM"] = AscendGlmMoeDsaConfig
