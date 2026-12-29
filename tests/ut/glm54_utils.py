# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.glm54 import config as glm54_config


def config():
    """The configuration of a six-layer GLM-5.4 text model: two prelude, two loop and two coda layers."""
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            hf_config=glm54_config.GlmLoopTextConfig(
                first_k_dense_replace=2,
                loop_prelude_layers=2,
                loop_layers=2,
                loop_coda_layers=2,
                loop_cycles=2,
                loop_swa_window=128,
                num_hidden_layers=6,
                q_lora_rank=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_attention_heads=16,
            ),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={},
    )
