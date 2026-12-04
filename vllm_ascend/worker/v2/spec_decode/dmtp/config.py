# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_ARCHITECTURE

from vllm_ascend.device.hardware_profile import FlashAttentionNpu3Model, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def validate_dmtp_engine_config(config: "VllmConfig") -> None:
    spec = config.speculative_config
    if getattr(spec, "custom_method", None) != "dmtp":
        if (
            spec is not None
            and spec.draft_model_config is not None
            and DMTP_ARCHITECTURE in spec.draft_model_config.architectures
        ):
            raise ValueError("Use method='dmtp' with a DMTP draft checkpoint.")
        return
    if spec.draft_sample_method != "greedy" or spec.rejection_sample_method != "standard":
        raise ValueError("DMTP requires greedy drafting and standard verification.")
    if spec.enable_adaptive_verification or spec.num_speculative_tokens_per_batch_size is not None:
        raise ValueError("DMTP does not support adaptive verification or dynamic draft lengths.")
    target = spec.target_model_config
    cfg = target.hf_text_config
    if not (
        cfg.model_type == "qwen3_5_text"
        and getattr(cfg, "mtp_num_hidden_layers", 0) == 1
        and cfg.hidden_size == 5120
        and cfg.num_hidden_layers == 64
        and not getattr(cfg, "mtp_use_dedicated_embeddings", False)
    ):
        raise ValueError("DMTP requires a Qwen3.6-27B target with one native MTP layer and shared embeddings.")
    layout = spec.draft_model_config.hf_config.dflash_config
    required = {
        "mtp_prefix_rank": 256,
        "target_layer_ids": [0, 15, 30, 45, 60],
        "draft_layer_context_windows": [4096] * 5,
        "hidden_norm_zero_centered_gamma": True,
    }
    for key, expected in required.items():
        if layout.get(key) != expected:
            raise ValueError(f"DMTP on Ascend requires dflash_config.{key}={expected!r}.")
    if target.dtype != torch.bfloat16 or target.quantization or spec.draft_model_config.quantization:
        raise ValueError("DMTP currently requires unquantized BF16 target and draft weights.")
    if config.scheduler_config.async_scheduling:
        raise ValueError("DMTP requires --no-async-scheduling.")
    if not config.model_config.enforce_eager and find_spec("flash_attn_npu_3") is None:
        raise ValueError("DMTP without --enforce-eager requires flash_attn_npu_3 for batched native MTP attention.")
    if (
        not config.model_config.enforce_eager
        and FlashAttentionNpu3Model.QWEN not in get_current_hardware_profile().flash_attn_npu_3_models
    ):
        raise ValueError("DMTP without --enforce-eager requires hardware supported by the Qwen FA3 backend.")
    if config.cache_config.cache_dtype not in ("auto", "bfloat16") or spec.kv_cache_dtype not in (
        None,
        "auto",
        "bfloat16",
    ):
        raise ValueError("DMTP currently requires a BF16 KV cache.")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("DMTP requires --no-enable-prefix-caching.")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or spec.draft_parallel_config.tensor_parallel_size != parallel.tensor_parallel_size
        or parallel.tensor_parallel_size != 2
    ):
        raise ValueError("DMTP currently requires TP2 for both models and PP/DP/PCP/DCP of 1.")
    if config.model_config.max_model_len > 3072:
        raise ValueError("DMTP currently requires --max-model-len <= 3072.")
    mm_config = config.model_config.multimodal_config
    if mm_config is not None and not mm_config.language_model_only:
        raise ValueError("DMTP accepts text inputs only. Set --language-model-only.")
    if getattr(parallel, "enable_batch_sharded_sampling", False):
        raise ValueError("DMTP does not support batch-sharded sampling.")
    if config.kv_transfer_config is not None or config.lora_config is not None:
        raise ValueError("DMTP does not support KV transfer or LoRA.")
