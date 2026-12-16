# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Preserve the formal HY4 checkpoint's nested text and FP8 configuration."""

from copy import deepcopy

import torch
from transformers import AutoConfig, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.config import ModelConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.transformers_utils.configs.hy_v4 import HYV4Config


class HYV4VLConfig(PreTrainedConfig):
    """Configuration compatibility for vLLM releases preceding formal HY4 VL.

    The composition and delegation follow the Hy4 A5 image. Keeping the root
    quantization recipe intact is essential: the language fields live under
    text_config, while compressed-tensors describes weights at the root.
    No vision model or processor is constructed by this text-only adapter.
    """

    model_type = "hy_v4_vl"
    sub_configs = {"text_config": HYV4Config, "vision_config": PreTrainedConfig}

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = HYV4Config(**text_config) if isinstance(text_config, dict) else text_config
        if self.text_config is None:
            self.text_config = HYV4Config()
        self.vision_config = PreTrainedConfig(**vision_config) if isinstance(vision_config, dict) else vision_config
        for name in ("tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id"):
            setattr(self, name, getattr(self.text_config, name))

    def __getattr__(self, name):
        text = self.__dict__.get("text_config")
        if text is not None:
            return getattr(text, name)
        raise AttributeError(name)


def register_hy4_config() -> None:
    """Use the same early config extension point as the Hy4 image."""
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    # Do not replace a future upstream formal-HY4 configuration implementation.
    if "hy_v4_vl" not in CONFIG_MAPPING:
        _CONFIG_REGISTRY.setdefault("hy_v4_vl", HYV4VLConfig)
        AutoConfig.register("hy_v4_vl", HYV4VLConfig, exist_ok=True)


def get_hy4_text_config(model_config: ModelConfig) -> PreTrainedConfig:
    """Resolve the language fields without mutating the original checkpoint."""
    config = deepcopy(model_config.hf_text_config)
    if config.model_type != "hy_v4":
        raise ValueError("The formal HY4 adapter requires text model_type='hy_v4'")
    for destination, source in (
        ("router_scaling_factor", "routed_scaling_factor"),
        ("num_experts", "n_routed_experts"),
        ("expert_hidden_dim", "moe_intermediate_size"),
        ("num_shared_experts", "n_shared_experts"),
        ("route_norm", "norm_topk_prob"),
    ):
        setattr(config, destination, getattr(config, source))
    for name in ("mlp_layer_types", "layer_types", "indexer_types"):
        values = getattr(config, name, None)
        if config.num_hidden_layers <= 0 or values is None or len(values) != config.num_hidden_layers:
            raise ValueError(f"HY4 {name} must describe every decoder layer")
    if config.gating_type not in ("headwise", "elementwise"):
        raise ValueError(f"Unsupported HY4 gating type: {config.gating_type}")
    return config


def validate_bringup_config(config: VllmConfig) -> None:
    """Keep the first A5 dummy port's unsupported combinations explicit."""
    parallel = config.parallel_config
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("Formal HY4 A5 dummy bring-up currently requires PP1")
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError("HY4 attention sinks currently require PCP1 and DCP1")
    if config.load_config.load_format != "dummy":
        raise ValueError("Formal HY4 A5 bring-up currently requires --load-format dummy")
    if config.speculative_config is not None:
        spec = config.speculative_config
        draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
        if not getattr(draft, "ascend_dfly", False):
            raise ValueError("Formal HY4 requires its checkpoint's DFly speculative draft")
        assert draft is not None
        if not spec.enforce_eager:
            raise ValueError("HY4 DFly currently requires speculative enforce_eager=true")
        if config.lora_config is not None:
            raise ValueError("HY4 DFly does not support LoRA in this dummy port")
        if spec.kv_cache_dtype not in (None, "auto", "bfloat16") or config.cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
        ):
            raise ValueError("HY4 DFly currently requires BF16 KV cache")
        if config.model_config.dtype != torch.bfloat16:
            raise ValueError("HY4 DFly currently requires --dtype bfloat16")
        hisparse = config.attention_config.hisparse_config
        if hisparse is not None:
            width = spec.num_speculative_tokens + 1
            topk = ((draft.target_index_topk + (draft.context_local_window or 0) + width + 127) // 128) * 128
            capacity = hisparse.device_buffer_size
            if capacity is None or not width * topk <= capacity <= 32768:
                raise ValueError(
                    f"HY4 HiSparse+DFly requires explicit device_buffer_size in [{width * topk}, 32768]; "
                    "target and draft readers must share one cache geometry"
                )
    if config.speculative_config is not None or config.attention_config.hisparse_config is not None:
        if parallel.tensor_parallel_size != 8 or parallel.data_parallel_size != 1:
            raise ValueError("HY4 HiSparse/DFly dummy bring-up currently requires TP8 and DP1")
    if not config.model_config.enforce_eager:
        # Capture only uniform target decode. The existing MRV2 DFlash
        # manager uses spec.enforce_eager to keep DFly outside this graph.
        if (
            config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or parallel.tensor_parallel_size != 8
            or parallel.data_parallel_size != 1
            or config.attention_config.hisparse_config is None
        ):
            raise ValueError("HY4 requires --enforce-eager or FULL_DECODE_ONLY with TP8 DP1 HiSparse")
    if config.model_config.quantization != "compressed-tensors":
        raise ValueError("Preserve the official HY4-FP8 compressed-tensors recipe")
    if config.cache_config.cache_dtype not in ("auto", "bfloat16", "float16"):
        raise ValueError("Formal HY4 dummy bring-up currently requires BF16/FP16 KV cache")
    if parallel.enable_eplb:
        raise ValueError("Dynamic EPLB is not qualified for formal HY4 A5 dummy bring-up")
