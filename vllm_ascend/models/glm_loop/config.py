# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.model_executor.models.config import GlmLoopForCausalLMConfig, register_model_config
from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout


class AscendGlmLoopConfig(GlmLoopForCausalLMConfig):
    # Keep upstream physical-to-logical config expansion, replace CUDA kernel selection.
    @staticmethod
    def verify_and_update_config(vllm_config):
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        layout = resolve_glm_loop_layout(model.hf_text_config)
        if layout.cycles != 2 or not model.enforce_eager:
            raise ValueError("Ascend GLM Loop requires two cycles and --enforce-eager")
        if (
            model.dtype != torch.bfloat16
            or model.quantization
            or vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")
        ):
            raise ValueError("Ascend GLM Loop requires BF16 weights and KV cache")
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or vllm_config.kv_transfer_config is not None
        ):
            raise ValueError("Ascend GLM Loop requires PP=PCP=DCP=1 and local KV cache")
        if spec is not None and spec.method != "dflash":
            raise ValueError("Ascend GLM Loop only supports DFlash speculation")


def register_glm_loop_config():
    for arch in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
        register_model_config(arch, AscendGlmLoopConfig)
