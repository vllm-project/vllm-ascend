# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig


class Mistral5NanoConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        if (config.hidden_size, config.moe_latent_size, config.linear_num_householder) != (3072, 768, 3):
            raise ValueError("Ascend Mistral 5 currently supports the Nano preview checkpoint only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral 5 Nano requires --dtype bfloat16")
        mm = model_config.multimodal_config
        if mm is not None and not mm.language_model_only:
            raise ValueError("Mistral 5 Nano requires --language-model-only")
        if model_config.quantization or model_config.quantization_config:
            raise ValueError("Nano loads the original MXFP4 experts into BF16. Omit --quantization.")
        quant = model_config.model_arch_config.quantization_config
        if quant and quant.get("quant_method") != "mistral5":
            raise ValueError("Nano requires the original Mistral 5 MXFP4 checkpoint")

        if config.index_topk != 2048 or model_config.max_model_len > 1_048_576:
            raise ValueError("Nano MQA requires --max-model-len 1048576 or less (prompt plus output)")
        if model_config.max_model_len > config.index_topk and (
            config.index_n_heads,
            config.index_head_dim,
            config.num_key_value_heads,
            config.head_dim,
        ) != (4, 128, 1, 256):
            raise ValueError("Sparse Nano requires four 128-wide index heads and one 256-wide KV head")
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
        if cache.enable_prefix_caching or vllm_config.speculative_config:
            raise ValueError("Nano requires --no-enable-prefix-caching and speculation disabled")
        if (
            cache.cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
        ):
            raise ValueError("Nano requires BF16 KV and convolution history with FP32 recurrent state")
        if parallel.tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError("Nano TP size must divide both 16 attention heads and 24 GDP heads")
        if (
            parallel.enable_expert_parallel
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise ValueError("Nano supports tensor parallelism only")
        # vLLM resolves --enforce-eager after this hook. Keep decode graphs opt-in.
        if not vllm_config.model_config.enforce_eager:
            compilation = vllm_config.compilation_config
            if compilation.mode:
                raise ValueError("Nano requires compilation mode NONE")
            compilation.mode = CompilationMode.NONE
            if not compilation.cudagraph_mode:
                compilation.cudagraph_mode = CUDAGraphMode.NONE
            if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError("Nano supports eager execution or FULL_DECODE_ONLY ACLGraph")
        cache.mamba_ssm_cache_dtype = "float32"
        # vLLM runs the shared hybrid cache hook after this model-specific hook.


def register_mistral5_nano():
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import register_model_config

    for task in ("CausalLM", "ConditionalGeneration"):
        register_model_config(f"Mistral5For{task}", Mistral5NanoConfig)
    # The upstream Pixtral wrapper resolves its text decoder through ModelRegistry.
    ModelRegistry.register_model(
        "Mistral5ForCausalLM", "vllm_ascend.models.mistral5.model:AscendMistral5NanoForCausalLM"
    )
