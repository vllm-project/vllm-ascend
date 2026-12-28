# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Make unsupported combinations fail at configuration, before weight loading."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_ascend.attention.tree_attention.common_tree import TreeShape, get_tree_spec_config


def glm_config():
    return NS(
        speculative_config=NS(
            method="dflash",
            draft_model_config=NS(architectures=["DFlash2DraftModel"]),
            num_speculative_tokens=15,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
            prefill_context_kv_only=False,
            draft_decode_context_parallel_size=None,
        ),
        model_config=NS(
            architectures=["GlmMoeDsaForCausalLM"],
            dtype=torch.bfloat16,
            hf_text_config=NS(index_topk=2048),
            max_model_len=16384,
        ),
        parallel_config=NS(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=NS(async_scheduling=False, max_num_seqs=8),
        kv_transfer_config=None,
        cache_config=NS(use_replayssm=False, block_size=128, enable_prefix_caching=False),
        attention_config=NS(indexer_kv_dtype="fp8"),
        additional_config={
            "tree_spec_config": dict(budget=15, candidate_size=16, draft_lm_head="/weights/head.safetensors")
        },
    )


def test_glm_w16_config():
    config = glm_config()
    tree = get_tree_spec_config(config)
    assert tree is not None
    tree.validate_runtime(config)
    assert TreeShape.from_config(config).target_verification_width == 16
    for temperature in (0.0, 0.5, 1.0):
        tree.validate_sampling_params(SamplingParams(temperature=temperature))
    for params in (SamplingParams(top_k=16), SamplingParams(top_p=0.9), SamplingParams(logprobs=1)):
        with pytest.raises(VLLMValidationError):
            tree.validate_sampling_params(params)
    config.additional_config.clear()
    assert get_tree_spec_config(config) is None


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("tree", "candidate_size", 64),
        ("tree", "budget", 16),
        ("tree", "budget", "15"),
        ("tree", "draft_lm_head", ""),
        ("tree", "unknown", 1),
        ("cache_config", "enable_prefix_caching", True),
        ("cache_config", "block_size", 64),
        ("attention_config", "indexer_kv_dtype", "int8"),
        ("speculative_config", "enable_adaptive_verification", True),
        ("speculative_config", "prefill_context_kv_only", True),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("tree", "draft_lm_head", None),
        ("scheduler_config", "async_scheduling", True),
        ("scheduler_config", "max_num_seqs", 9),
        ("parallel_config", "tensor_parallel_size", 4),
        ("model_config", "max_model_len", 16385),
        ("model_config", "architectures", ["Qwen3_5ForConditionalGeneration"]),
        ("speculative_config", "num_speculative_tokens", 7),
    ],
)
def test_glm_rejects_incompatible_config(group, key, value):
    config = glm_config()
    if group == "tree":
        config.additional_config["tree_spec_config"][key] = value
    else:
        setattr(getattr(config, group), key, value)
    with pytest.raises(ValueError):
        get_tree_spec_config(config).validate_runtime(config)


@pytest.mark.parametrize(
    "limit,mode,expected",
    [(64, "FULL_DECODE_ONLY", [16, 32, 64]), (8, "FULL_DECODE_ONLY", [32, 64]), (64, "NONE", [32, 64])],
)
def test_capture_sizes_respect_graph_limits(limit, mode, expected):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.attention.tree_attention.common_tree import ensure_tree_capture_sizes

    config = glm_config()
    config.scheduler_config.max_num_batched_tokens = 128
    config.compilation_config = NS(
        cudagraph_mode=CUDAGraphMode[mode], max_cudagraph_capture_size=limit, cudagraph_capture_sizes=[32, 64]
    )
    ensure_tree_capture_sizes(config)
    assert config.compilation_config.cudagraph_capture_sizes == expected
    config.additional_config.clear()
    config.compilation_config.cudagraph_capture_sizes = [32]
    ensure_tree_capture_sizes(config)
    assert config.compilation_config.cudagraph_capture_sizes == [32]
