# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig

from . import NANO_ARCHITECTURES


class Mistral5NanoConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        geometry = (config.hidden_size, config.moe_latent_size, config.linear_num_householder)
        index_heads = {(3072, 768, 3): 4, (5632, 1536, 3): 8}.get(geometry)
        if index_heads is None:
            raise ValueError("Ascend Mistral 5 currently supports the Nano and Flash preview checkpoints only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral 5 requires --dtype bfloat16")
        if model_config.quantization or model_config.quantization_config:
            raise ValueError("Mistral 5 uses the original MXFP4 checkpoint. Omit --quantization.")
        quant = model_config.model_arch_config.quantization_config
        if quant and quant.get("quant_method") not in ("mistral5", "mistral_large5"):
            raise ValueError("Mistral 5 requires the original Mistral 5 MXFP4 checkpoint")

        if config.index_topk != 2048 or model_config.max_model_len > 1_048_576:
            raise ValueError("Mistral 5 MQA requires --max-model-len 1048576 or less (prompt plus output)")
        if model_config.max_model_len > config.index_topk and (
            config.index_n_heads,
            config.index_head_dim,
            config.num_key_value_heads,
            config.head_dim,
        ) != (index_heads, 128, 1, 256):
            raise ValueError("Invalid sparse MQA head geometry for Mistral 5")
        # Avoid selecting MLA/SFA and its hybrid page packing for ordinary MQA.
        config.nano_topk = config.index_topk
        del config.index_topk

        # The model loader consumes the packed weights itself. Do this before
        # vLLM resolves the checkpoint's mixed mistral5 quantization.
        model_config.model_arch_config.quantization_config = None
        for cfg in (model_config.hf_config, config):
            if hasattr(cfg, "quantization_config"):
                del cfg.quantization_config

    @staticmethod
    def verify_and_update_config(vllm_config):
        cache = vllm_config.cache_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if spec is not None:
            if vllm_config.model_config.hf_text_config.hidden_size != 3072:
                raise ValueError("Mistral 5 Flash requires speculation disabled")
            if spec.method != "mtp" or not 1 <= spec.num_speculative_tokens <= 3:
                raise ValueError("Nano supports native MTP with one to three draft tokens")
            draft = getattr(spec, "draft_model_config", None)
            text_config = getattr(draft, "hf_text_config", None)
            if getattr(text_config, "model_type", None) not in ("mistral5_mtp", "mistral_large5_mtp"):
                raise ValueError("Nano requires its checkpoint's MTP head")
        if (
            cache.cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
        ):
            raise ValueError("Mistral 5 requires BF16 KV and convolution history with FP32 recurrent state")
        if parallel.tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError("Mistral 5 requires tensor parallel size 1, 2, 4 or 8")
        if (
            parallel.enable_expert_parallel
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise ValueError("Mistral 5 supports tensor parallelism only")
        # vLLM resolves --enforce-eager after this hook. Keep graph capture opt-in.
        if not vllm_config.model_config.enforce_eager:
            compilation = vllm_config.compilation_config
            if compilation.mode:
                raise ValueError("Mistral 5 requires compilation mode NONE")
            compilation.mode = CompilationMode.NONE
            if not compilation.cudagraph_mode:
                compilation.cudagraph_mode = CUDAGraphMode.NONE
            mode = compilation.cudagraph_mode
            if mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
                if spec is not None:
                    raise ValueError("Mistral 5 piecewise graphs require speculation disabled")
                from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled

                if not is_breakable_cudagraph_enabled(compilation):
                    raise ValueError(
                        "Mistral 5 requires breakable graphs for piecewise capture. Set VLLM_USE_BREAKABLE_CUDAGRAPH=1."
                    )
            elif mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError(
                    "Mistral 5 cannot capture full prefill. Use FULL_DECODE_ONLY or breakable piecewise graphs."
                )
        cache.mamba_ssm_cache_dtype = "float32"
        # vLLM runs the shared hybrid cache hook after this model-specific hook.


def register_mistral5_config(family="Mistral5"):
    from vllm.model_executor.models.config import register_model_config

    if family == "Mistral5":
        architectures = (*NANO_ARCHITECTURES, "Mistral5MTP")
    else:
        architectures = tuple(f"{family}For{task}" for task in ("CausalLM", "ConditionalGeneration")) + (f"{family}MTP",)
    for architecture in architectures:
        register_model_config(architecture, Mistral5NanoConfig)
