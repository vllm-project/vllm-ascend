# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Model descriptions, reduced configurations and weight-transfer test matrix."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm import envs

from tests.e2e.common.rlhf.weight_transfer.checkpoint_adapters import (
    build_glm53_flash_meta_model,
    deepseek_v4_checkpoint_name,
    deepseek_v4_draft_parameters,
    deepseek_v4_vision_params,
    expand_fused_expert_params,
    expand_minimax_m3_params,
    glm53_flash_checkpoint_name,
    kimi_k3_parameter_shapes,
    language_model_checkpoint_name,
    minimax_m3_checkpoint_name,
    qwen3_draft_parameters,
)

if TYPE_CHECKING:
    import torch
    from vllm.distributed.weight_transfer.base import WeightSource


@dataclass(frozen=True)
class WeightUpdateModelCase:
    """A layer-reduced model whose complete parameter set is reloaded."""

    id: str
    model: str
    hf_overrides: dict[str, Any]
    # Build this case's payload source instead of ``FixedRandomWeightSource``.
    # DeepSeek-V4.1 overrides it: Transformers has no ``deepseek_v41``, so its
    # layout comes from the published checkpoint's safetensors headers
    # (``DeepseekV41WeightSource`` in ``weight_source``).
    weight_source_factory: Callable[[Any, torch.device], WeightSource] | None = None
    meta_config_attribute: str | None = None
    meta_model_builder: Callable[[Any], torch.nn.Module] | None = None
    checkpoint_model_prefix: str | None = None
    checkpoint_name_map: Callable[[str], str] | None = None
    checkpoint_param_expander: Callable[[str, tuple[int, ...]], list[tuple[str, tuple[int, ...]]]] = (
        expand_fused_expert_params
    )
    checkpoint_parameter_adapter: Callable | None = None
    expert_intermediate_size: int | None = None
    trust_remote_code: bool = True
    extra_server_args: tuple[str, ...] = ()
    # None preserves the existing single-file startup checkpoint.
    checkpoint_shard_size_bytes: int | None = None
    prompts: tuple[str | tuple[int, ...], ...] = (
        "The capital of France is",
        "Explain why the sky is blue in one sentence:",
    )
    extra_param_builder: Callable[[Any], list[tuple[str, tuple[int, ...], Any]]] | None = None
    image_prompt: bool = False
    # One representative model covers both backends and packing modes.
    full_transfer_matrix: bool = False
    skip_reason: str | None = None
    """Why neither lane can carry this case yet.

    A case whose model is not ready for the transaction is skipped in both lanes
    instead of being reported as a transfer regression; the reason is attached to
    the case so the report says which prerequisite is missing.
    """

    # Enumerate checkpoint shapes without importing training kernels.
    checkpoint_shape_builder: Callable[[Any], Iterable[tuple[str, tuple[int, ...]]]] | None = None

    # Module globs in the expanded checkpoint namespace, without the .weight suffix.
    # Model owners select the projections offline. Unlisted modules keep their original dtype.
    quantized_modules: tuple[str, ...] = ()

    def server_args(self) -> list[str]:
        # Run the worker out-of-process. With a single-process executor the
        # worker shares the engine core's ``VllmConfig``, and ``EngineCoreProc``
        # rewrites ``cache_config.block_size`` to the minimum block size across
        # the KV cache groups before the worker recomputes the KV cache specs.
        # DeepSeek-V4's block-size tables are keyed by the user-facing 32/64/128,
        # so the rewritten value (8/4/2) raises ``KeyError`` on every lookup. An
        # out-of-process worker gets its own config copy, taken before that
        # rewrite. This applies to both TP1 and multi-worker TP2 servers.
        return [
            "--hf-overrides",
            json.dumps(self.hf_overrides),
            "--distributed-executor-backend",
            "mp",
            *self.extra_server_args,
        ]


def _step5_weight_source(case: WeightUpdateModelCase, device: torch.device) -> WeightSource:
    from tests.e2e.common.rlhf.weight_transfer.weight_source import Step5WeightSource

    return Step5WeightSource(case, device)


STEP5_CASE = WeightUpdateModelCase(
    id="step5-vl-tp2",
    model="stepfun-ai/Step-5-Preview-BF16",
    hf_overrides={
        "text_config": {
            # Keep three sliding-attention layers and one full-attention DSA/MoE layer.
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_theta": [10_000.0] * 3 + [10_000_000.0],
            "partial_rotary_factors": [1.0] * 3 + [1 / 3],
            "swiglu_limits": [7.0] * 4,
            "swiglu_limits_shared": [7.0] * 4,
            "num_nextn_predict_layers": 0,
            "moe_num_experts": 16,
            "moe_layer_list": [3],
            "moe_layers_enum": "3",
            # TP2 leaves one local KV head per rank in the DSA layer.
            "num_attention_heads": 32,
            "num_sliding_attention_heads": 32,
            "num_attention_groups": 2,
            "num_attention_groups_full_attention": 2,
            "num_attention_groups_sliding_attention": 2,
            "attention_other_setting": {"num_attention_heads": 32, "num_attention_groups": 2},
            # Keep one past region so the indexer must rank candidates on the image request.
            "sparse_config": {"sparse_indexer_num_heads": 8, "num_provider_groups": 2, "topk": 1},
        },
        "vision_config": {"layers": 2},
    },
    weight_source_factory=_step5_weight_source,
    image_prompt=True,
    extra_server_args=(
        "--no-enable-prefix-caching",
        "--max-num-seqs",
        "1",
        "--mm-processor-cache-gb",
        "0",
    ),
)


QWEN35_CASE = WeightUpdateModelCase(
    id="qwen3.5-35b-a3b-moe-layout",
    model="Qwen/Qwen3.5-35B-A3B",
    full_transfer_matrix=True,
    hf_overrides={
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        },
    },
    # The public checkpoint is multimodal, while this test serves its
    # language model architecture. Enumerate every parameter from the text
    # config so visual parameters are neither skipped nor sent by mistake.
    meta_config_attribute="text_config",
    checkpoint_model_prefix="model.language_model.",
)


QWEN_CASES = (QWEN35_CASE,)


def _qwen38_weight_source(case: WeightUpdateModelCase, device: torch.device) -> WeightSource:
    """Payload source for Qwen3.8-Flash-Next with initialized PLE hash buffers."""
    # Imported lazily: ``weight_source`` imports this module.
    from tests.e2e.common.rlhf.weight_transfer.weight_source import Qwen38WeightSource

    return Qwen38WeightSource(case, device)


# Keep Qwen3.8-Flash-Next separate from ``QWEN_CASES``: it currently exercises
# unpacked TP2 IPC only and is not part of the HCCL / direct-reload Qwen matrix.
QWEN38_CASE = WeightUpdateModelCase(
    id="qwen3.8-flash-next-4layers-small-ple-mrope-head128",
    model="Qwen/Qwen3.8-Flash-Next",
    hf_overrides={
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "language_model_only": False,
        "text_config": {
            "num_hidden_layers": 4,
            # Overrides run after config normalization; use the runtime QSA name.
            "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
            "ple_layer_ids": [2],
            "ngram_vocab_size_base": 4096,
            "head_dim": 128,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.5,
            },
            "mtp_num_hidden_layers": 0,
            "mtp": {
                "hybrid": True,
                "layer_types": [],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 0,
                "rope_theta": 10000000,
            },
        },
    },
    # Enumerate the text model on meta while retaining the conditional-generation
    # architecture/MRoPE in both inference servers.
    meta_config_attribute="text_config",
    checkpoint_model_prefix="model.language_model.",
    checkpoint_shard_size_bytes=2 * 2**30,
    weight_source_factory=_qwen38_weight_source,
    extra_server_args=(
        "--max-num-seqs",
        "4",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--engram-config",
        '{"cpu_offload":false}',
        "--kv-cache-memory-bytes",
        str(4 * 2**30),
    ),
)


def _mxfp8_weight_source(case: WeightUpdateModelCase, device: torch.device) -> WeightSource:
    from tests.e2e.common.rlhf.weight_transfer.weight_source import MXFPWeightSource

    return MXFPWeightSource(case, device)


QWEN35_W8A8_MXFP_CASE = replace(
    QWEN35_CASE,
    id="qwen35-quant-mxfp8",
    weight_source_factory=_mxfp8_weight_source,
    extra_server_args=("--quantization", "ascend"),
    # Select all shards of each fused projection using checkpoint names.
    quantized_modules=(
        "model.language_model.layers.*.linear_attn.in_proj_qkv",
        "model.language_model.layers.*.linear_attn.in_proj_z",
        "model.language_model.layers.*.linear_attn.in_proj_b",
        "model.language_model.layers.*.linear_attn.in_proj_a",
        "model.language_model.layers.*.linear_attn.out_proj",
        "model.language_model.layers.*.self_attn.q_proj",
        "model.language_model.layers.*.self_attn.k_proj",
        "model.language_model.layers.*.self_attn.v_proj",
        "model.language_model.layers.*.self_attn.o_proj",
        "model.language_model.layers.*.mlp.shared_expert.gate_proj",
        "model.language_model.layers.*.mlp.shared_expert.up_proj",
        "model.language_model.layers.*.mlp.shared_expert.down_proj",
        "model.language_model.layers.*.mlp.experts.*.gate_proj",
        "model.language_model.layers.*.mlp.experts.*.up_proj",
        "model.language_model.layers.*.mlp.experts.*.down_proj",
    ),
)


QWEN_QUANT_CASES = (QWEN35_W8A8_MXFP_CASE,)


DEEPSEEK_V4_CASE = WeightUpdateModelCase(
    id="deepseek-v4-flash-bf16",
    model="deepseek-ai/DeepSeek-V4-Flash",
    hf_overrides={
        "num_hidden_layers": 4,
        "n_routed_experts": 8,
        # The official checkpoint is quantized; this fixture generates BF16 weights.
        "quantization_config": None,
        # Transformers aliases these fields; override both to avoid its 18432 default.
        "intermediate_size": 2048,
        "moe_intermediate_size": 2048,
        "compress_ratios": [0, 0, 4, 128],
    },
    checkpoint_name_map=deepseek_v4_checkpoint_name,
    # The HF ``from_config`` model sizes every expert MLP by
    # ``intermediate_size`` (18432), while the checkpoint - and therefore the
    # served model - use ``moe_intermediate_size`` (2048); verified against
    # the real safetensors header of ``experts.0.w1.weight`` == [2048, 4096].
    expert_intermediate_size=2048,
    extra_server_args=("--tokenizer-mode", "deepseek_v4"),
)


DEEPSEEK_CASES = (DEEPSEEK_V4_CASE,)


def _deepseek_v41_weight_source(case: WeightUpdateModelCase, device: torch.device) -> WeightSource:
    """Payload source for DeepSeek-V4.1, which has no Transformers meta model."""
    # Imported lazily: ``weight_source`` imports this module, and the header
    # reader it needs is not part of every lane's import path.
    from tests.e2e.common.rlhf.weight_transfer.weight_source import DeepseekV41WeightSource

    return DeepseekV41WeightSource(case, device)


# DeepSeek-V4.1 weight-transfer coverage, including one Engram layer.
#
# The Engram table is shrunk on purpose: `engram_vocab_size` drives the row count
# (EngramLayout draws one prime per n-gram size and head pair near it), not
# `engram_num_embeddings`, so the released 384M x 256 BF16 tables (~183 GiB) become
# ~241 MiB per rank at TP=2 and fit the two cards with the rest of the payload.
# The table is offloaded to host memory (`cpu_offload: true`), which is the
# configuration the OOM and the stale-rows bug were reported for: the lookup reads
# the registered host range, so the layerwise reload must keep the table out of the
# meta device (upstream #68048, through `_skip_layerwise_reload`).
#
# `full_transfer_matrix=False` keeps the case on the unpacked NPU IPC path only.
DEEPSEEK_V41_CASE = WeightUpdateModelCase(
    id="deepseek-v4.1-flash-engram-6l",
    # Served from the published repo like the V4 lanes (config/tokenizer via HF cache).
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    # Flat keys: ``DeepseekV41Config`` flattens ``text_config`` before vLLM applies
    # overrides, so a nested ``{"text_config": {...}}`` would replace the sub-config
    # instead (see ``_dsv41_text_config``).
    #
    # A plain six-layer prefix of the released stack: the payload comes from the
    # published headers, so a layer promoted to an ``index``/``kv`` *source* would
    # need ``compressor``/``indexer`` weights only the real sources have. Covers
    # ratio 0 at 0-1, the first source at 2 and its consumers at 3-5; ratio 1 and
    # candidate blocks start at layer 20 (21 layers), a nightly-sized lane.
    hf_overrides={
        "num_hidden_layers": 6,
        "compress_ratios": [0, 0, 2, 2, 2, 2],
        "index_source_layer_ids": [2],
        "kv_source_layer_ids": [2],
        "n_routed_experts": 8,
        "num_nextn_predict_layers": 0,
        "dspark_noise_token_id": None,
        # One Engram table on layer 1 (a kept, ratio-0 layer), sized down from the
        # released 384M rows so the payload fits two cards; see the note above.
        "engram_layer_ids": [1],
        "engram_vocab_size": 40960,
        "engram_num_embeddings": [1048576],
        "engram_rotation_config": {
            "value_projection_rotated": True,
            "value_basis": "quarot_global",
            "key_and_gate_basis": "original",
            "runtime_delta_rotation": False,
        },
        "max_position_embeddings": 4096,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 4096,
        },
        "image_token_id": 0,
        # The lane is served in bf16; the released descriptor would quantize it.
        "dtype": "bfloat16",
        "quantization_config": None,
    },
    extra_server_args=(
        "--tokenizer-mode",
        "deepseek_v41",
        # Host-offloaded table: the configuration the reported bug was about.
        "--engram-config",
        '{"cpu_offload": true}',
    ),
    weight_source_factory=_deepseek_v41_weight_source,
)


DEEPSEEK_V41_CASES = (DEEPSEEK_V41_CASE,)


# Offline low-precision module selection adapted from the ModelSlim
# deepseek_v4_1_flash_w8a8_mxfp8 recipe.  Keep this explicit in the test case:
# the test neither reads nor executes the recipe YAML.  Patterns use expanded
# checkpoint names without the ``.weight`` suffix.  The reduced case disables
# MTP, so its separately quantized MTP patterns are intentionally absent here.
# The recipe's Engram table uses a separate INT8_SYM storage format, not W8A8
# MXFP8, and is disabled for this first MXFP8 weight-update case.
DEEPSEEK_V41_W8A8_MXFP8_MODULES = (
    "layers.*.attn.wq_b",
    "layers.*.attn.indexer.wq_b",
    "layers.*.ffn.shared_experts.w1",
    "layers.*.ffn.shared_experts.w2",
    "layers.*.ffn.shared_experts.w3",
    "layers.*.ffn.experts.*.w1",
    "layers.*.ffn.experts.*.w2",
    "layers.*.ffn.experts.*.w3",
)

DEEPSEEK_V41_W8A8_MXFP8_MODEL = os.environ.get("DSV41_W8A8_MXFP8_MODEL", "/mnt/weight/DeepSeek-V4.1-Flash-w8a8-mxfp8")


def _deepseek_v41_mxfp8_weight_source(case: WeightUpdateModelCase, device: torch.device) -> WeightSource:
    """Export selected V4.1 projections as W8A8 MXFP8 on top of BF16 masters."""
    from tests.e2e.common.rlhf.weight_transfer.weight_source import DeepseekV41WeightSource, MXFPWeightSource

    return MXFPWeightSource(case, device, bf16_source=DeepseekV41WeightSource(case, device))


_DEEPSEEK_V41_MXFP8_HF_OVERRIDES = {
    key: value for key, value in DEEPSEEK_V41_CASE.hf_overrides.items() if key != "quantization_config"
}
_DEEPSEEK_V41_MXFP8_HF_OVERRIDES["engram_layer_ids"] = []
DEEPSEEK_V41_W8A8_MXFP8_CASE = replace(
    DEEPSEEK_V41_CASE,
    id="deepseek-v4.1-flash-w8a8-mxfp8-6l",
    model=DEEPSEEK_V41_W8A8_MXFP8_MODEL,
    full_transfer_matrix=True,
    hf_overrides=_DEEPSEEK_V41_MXFP8_HF_OVERRIDES,
    extra_server_args=("--tokenizer-mode", "deepseek_v41", "--quantization", "ascend"),
    weight_source_factory=_deepseek_v41_mxfp8_weight_source,
    quantized_modules=DEEPSEEK_V41_W8A8_MXFP8_MODULES,
    skip_reason=None
    if os.path.isdir(DEEPSEEK_V41_W8A8_MXFP8_MODEL)
    else f"local DeepSeek-V4.1 W8A8 MXFP8 checkpoint is not available at {DEEPSEEK_V41_W8A8_MXFP8_MODEL}",
)

DEEPSEEK_V41_MXFP8_CASES = (DEEPSEEK_V41_W8A8_MXFP8_CASE,)


DEEPSEEK_V4_VISION_CASE = WeightUpdateModelCase(
    id="deepseek-v4-flash-vision-bf16-4l-vit2-e8-hash3",
    model="deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
    full_transfer_matrix=True,
    hf_overrides={
        "architectures": ["DeepseekV4ForConditionalGeneration"],
        "num_hidden_layers": 4,
        "vision_n_layers": 2,
        "n_routed_experts": 8,
        "num_hash_layers": 3,
        "num_nextn_predict_layers": 0,
        "dspark_target_layer_ids": [],
        "quantization_config": None,
    },
    checkpoint_name_map=deepseek_v4_checkpoint_name,
    expert_intermediate_size=2048,
    extra_param_builder=deepseek_v4_vision_params,
    image_prompt=True,
    extra_server_args=("--tokenizer-mode", "deepseek_v4"),
)


GLM51_CASE = WeightUpdateModelCase(
    id="glm-5.1-sfa-derived-kv",
    model="zai-org/GLM-5.1",
    hf_overrides={
        "num_hidden_layers": 4,
        # Keep the trainer payload and TP workers within the test memory budget.
        "n_routed_experts": 8,
    },
)

GLM53_FLASH_CASE = WeightUpdateModelCase(
    id="glm-5.3-flash-kda-sfa-mhc",
    # ModelScope's zai-org mirror lacks the tokenizer files.
    model="ZhipuAI/GLM-5.3-Flash" if envs.VLLM_USE_MODELSCOPE else "zai-org/GLM-5.3-Flash",
    hf_overrides={
        "architectures": ["Glm5NextForCausalLM"],
        # The generated payload is BF16, irrespective of the published FP8 config.
        "quantization_config": None,
        "text_config": {
            "num_hidden_layers": 4,
            "n_routed_experts": 8,
            "num_nextn_predict_layers": 0,
            "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
            "mlp_layer_types": ["dense"] * 3 + ["sparse"],
            "indexer_types": ["full"] * 4,
        },
    },
    meta_config_attribute="text_config",
    meta_model_builder=build_glm53_flash_meta_model,
    checkpoint_name_map=glm53_flash_checkpoint_name,
    extra_server_args=(
        "--block-size",
        "128",
        "--max-num-seqs",
        "1",
    ),
)


_KIMI_LINEAR_ATTN_CONFIG = {
    "full_attn_layers": [4],
    "kda_layers": [1, 2, 3],
    "head_dim": 128,
    "num_heads": 96,
    "short_conv_kernel_size": 4,
    "use_full_rank_gate": True,
    "gate_lower_bound": -5.0,
}


KIMI_K3_CASE = WeightUpdateModelCase(
    id="kimi-k3-kda-mla-moe",
    model="moonshotai/Kimi-K3",
    hf_overrides={
        "architectures": ["KimiLinearForCausalLM"],
        "quantization_config": None,
        # The text-only state shape helper reads the outer config.
        "linear_attn_config": _KIMI_LINEAR_ATTN_CONFIG,
        "text_config": {
            "num_hidden_layers": 4,
            "num_experts": 8,
            "num_experts_per_token": 4,
            "num_nextn_predict_layers": 0,
            "quantization_config": None,
            # Exercise a residual-block boundary in the four-layer text tower.
            "attn_res_block_size": 2,
            "linear_attn_config": _KIMI_LINEAR_ATTN_CONFIG,
        },
    },
    meta_config_attribute="text_config",
    checkpoint_shape_builder=kimi_k3_parameter_shapes,
    extra_server_args=("--enable-prefix-caching",),
)


_KIMI_K31_MODEL = "moonshotai/Kimi-K3.1-Pro"
_KIMI_K31_INDEX_TOPK = 512
KIMI_K31_CASE = replace(
    KIMI_K3_CASE,
    id="kimi-k3.1-pro-kda-dsa",
    model=_KIMI_K31_MODEL,
    checkpoint_name_map=language_model_checkpoint_name,
    hf_overrides={
        "quantization_config": None,
        # Both configs copy index_topk from dsa_config before HF overrides are applied.
        "index_topk": _KIMI_K31_INDEX_TOPK,
        "text_config": {
            **KIMI_K3_CASE.hf_overrides["text_config"],
            "index_topk": _KIMI_K31_INDEX_TOPK,
            "dsa_config": {
                "dsa_layers": [4],
                "index_topk": _KIMI_K31_INDEX_TOPK,
                "index_head_dim": 128,
                "index_num_heads": 32,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
                "index_topk_freq": 1,
                "index_skip_topk_offset": 1,
            },
        },
    },
    # Exercise DSA selection with 64 more tokens than the indexer can keep.
    prompts=(*KIMI_K3_CASE.prompts, tuple(range(1000, 1000 + _KIMI_K31_INDEX_TOPK + 64))),
    extra_server_args=(
        *KIMI_K3_CASE.extra_server_args,
        "--language-model-only",
        # Load the custom config from the model repo for both servers.
        "--hf-config-path",
        _KIMI_K31_MODEL,
        "--max-num-seqs",
        "1",
        "--kv-cache-memory-bytes",
        str(256 * 2**20),
    ),
)


# Bound KV allocation to leave room for the sparse-attention graph workspace.
MINIMAX_M3_KV_CACHE_BYTES = 128 * 2**20


MINIMAX_M3_CASE = WeightUpdateModelCase(
    id="minimax-m3-sparse-moe-layout",
    # CI uses ModelScope's namespace; Hugging Face publishes under MiniMaxAI.
    model="MiniMax/MiniMax-M3" if envs.VLLM_USE_MODELSCOPE else "MiniMaxAI/MiniMax-M3",
    hf_overrides={
        "architectures": ["MiniMaxM3SparseForCausalLM"],
        "text_config": {
            "num_hidden_layers": 4,
            "num_local_experts": 8,
            # Explicit schedules for the fixed four-layer test model;
            # native config derives these before overrides are applied.
            "layer_types": ["full_attention", "full_attention", "full_attention", "minimax_m3_sparse"],
            "mlp_layer_types": ["dense", "dense", "dense", "sparse"],
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_index_dim": 128,
                "sparse_num_index_heads": 4,
                # One local block plus one score-selected block; the prompt spans five.
                "sparse_topk_blocks": 2,
                "sparse_block_size": 128,
                "sparse_score_type": "max",
                "sparse_init_block": 0,
                "sparse_local_block": 1,
                "sparse_attention_freq": [0, 0, 0, 1],
                "sparse_disable_index_value": [0, 0, 0, 1],
            },
        },
    },
    # Token IDs make the multi-block length independent of tokenizer segmentation.
    prompts=(tuple(range(1000, 1640)),),
    meta_config_attribute="text_config",
    checkpoint_model_prefix="language_model.model.",
    checkpoint_name_map=minimax_m3_checkpoint_name,
    checkpoint_param_expander=expand_minimax_m3_params,
    # The legacy remote config creates a generic text config; the native
    # Transformers config resolves to the registered text model instead.
    trust_remote_code=False,
    extra_server_args=("--block-size", "128", "--kv-cache-memory-bytes", str(MINIMAX_M3_KV_CACHE_BYTES)),
)


MINIMAX_M31_FLASH_CASE = replace(
    MINIMAX_M3_CASE,
    id="minimax-m3.1-flash-sparse-moe-layout",
    model="MiniMax/MiniMax-M3.1-Flash" if envs.VLLM_USE_MODELSCOPE else "MiniMaxAI/MiniMax-M3.1-Flash",
    hf_overrides={
        **MINIMAX_M3_CASE.hf_overrides,
        # The published checkpoint is quantized; this lane generates BF16 weights.
        "quantization_config": None,
        "text_config": {
            **MINIMAX_M3_CASE.hf_overrides["text_config"],
            # Flash uses sparse attention in every layer, including the dense MLP layers.
            "layer_types": ["minimax_m3_sparse"] * 4,
            "sparse_attention_config": {
                **MINIMAX_M3_CASE.hf_overrides["text_config"]["sparse_attention_config"],
                "sparse_attention_freq": [1] * 4,
                "sparse_disable_index_value": [1] * 4,
            },
        },
    },
)


# Keep packed lanes skipped until #18763 fixes cross-stream chunk loading.
# HCCL's second update diverged in #18726 (38570793020, attempts 1/2) and
# main daily runs 38186343470, 38325024027, 38657430708 and 38679145716;
# unpacked passed. Remove the shared skip after validating the fix.
PACKED_LANE_SKIP_REASON = (
    "packed weight transfer is flaky: the receive buffer of a chunk is filled and "
    "loaded on different NPU streams, so the layerwise reload can read tensors "
    "retained from an earlier chunk without ordering against their allocation "
    "(#18726; fix proposed in #18763)"
)


MODEL_CASES = (
    *QWEN_CASES,
    *DEEPSEEK_CASES,
    *DEEPSEEK_V41_CASES,
    GLM51_CASE,
    KIMI_K3_CASE,
    KIMI_K31_CASE,
    MINIMAX_M3_CASE,
    MINIMAX_M31_FLASH_CASE,
)


@dataclass(frozen=True)
class DraftWeightUpdateCase:
    """A target/draft pair exercising a real speculative architecture."""

    id: str
    target: WeightUpdateModelCase
    draft: WeightUpdateModelCase
    method: str
    draft_architecture: str
    num_speculative_tokens: int = 2
    draft_sample_method: str = "greedy"


# Keep the published hidden/MLP/head dimensions, vocabulary and tokenizer.
# Like the target cases above, reduce depth rather than inventing a tiny width.
QWEN3_DRAFT_TARGET = WeightUpdateModelCase(
    id="qwen3-reduced",
    model="Qwen/Qwen3-8B",
    hf_overrides={"num_hidden_layers": 4, "layer_types": ["full_attention"] * 4},
)


QWEN3_EAGLE3_CASE = DraftWeightUpdateCase(
    id="qwen3-eagle3",
    target=QWEN3_DRAFT_TARGET,
    method="eagle3",
    draft_architecture="Eagle3Qwen3ForCausalLM",
    draft=replace(
        QWEN3_DRAFT_TARGET,
        id="qwen3-eagle3-draft",
        hf_overrides={
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "architectures": ["Eagle3Qwen3ForCausalLM"],
            "draft_vocab_size": 151936,
            # MRV2 uses 1-based capture-after indices.
            "eagle_aux_hidden_state_layer_ids": [1, 2, 3],
        },
        checkpoint_parameter_adapter=qwen3_draft_parameters,
    ),
)
QWEN3_DFLASH_CASE = DraftWeightUpdateCase(
    id="qwen3-dflash",
    target=QWEN3_DRAFT_TARGET,
    method="dflash",
    draft_architecture="DFlashQwen3ForCausalLM",
    draft=replace(
        QWEN3_DRAFT_TARGET,
        id="qwen3-dflash-draft",
        hf_overrides={
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "architectures": ["DFlashDraftModel"],
            "draft_vocab_size": 151936,
            "eagle_aux_hidden_state_layer_ids": [1, 2, 3],
            "block_size": 3,
            "num_target_layers": 4,
            # DFlash uses zero-based target decoder indices.
            "dflash_config": {"mask_token_id": 151669, "target_layer_ids": [0, 1, 2]},
        },
        checkpoint_parameter_adapter=qwen3_draft_parameters,
    ),
)
DEEPSEEK_V4_DSPARK_CASE = DraftWeightUpdateCase(
    id="deepseek-v4-flash-dspark",
    method="dspark",
    draft_architecture="DSparkDeepseekV4ForCausalLM",
    draft_sample_method="probabilistic",
    target=replace(
        DEEPSEEK_V4_CASE,
        id="deepseek-v4-flash-dspark-target",
        model="deepseek-ai/DeepSeek-V4-Flash-0731",
        skip_reason=None,
    ),
    draft=replace(
        DEEPSEEK_V4_CASE,
        id="deepseek-v4-flash-dspark-draft",
        model="deepseek-ai/DeepSeek-V4-Flash-0731",
        skip_reason=None,
        checkpoint_parameter_adapter=partial(deepseek_v4_draft_parameters, method="dspark"),
        hf_overrides={
            "num_hidden_layers": 4,
            "n_routed_experts": 8,
            "quantization_config": None,
            "intermediate_size": 2048,
            "moe_intermediate_size": 2048,
            "num_hash_layers": 0,
            "mlp_layer_types": ["moe"] * 4,
            "compress_ratios": [0] * 5,
            "n_mtp_layers": 1,
            "dspark_num_mtp_layers": 1,
            "dspark_block_size": 2,
            "dspark_target_layer_ids": [0, 1, 2],
            "dspark_markov_rank": 256,
            "enable_confidence_head": True,
            "dspark_noise_token_id": 128799,
        },
    ),
)

DEEPSEEK_V4_MTP_CASE = DraftWeightUpdateCase(
    id="deepseek-v4-flash-mtp",
    method="mtp",
    draft_architecture="DeepSeekV4MTP",
    target=replace(
        DEEPSEEK_V4_CASE,
        id="deepseek-v4-flash-mtp-target",
        skip_reason=None,
    ),
    draft=replace(
        DEEPSEEK_V4_CASE,
        id="deepseek-v4-flash-mtp-draft",
        skip_reason=None,
        hf_overrides={
            "num_hidden_layers": 4,
            "n_routed_experts": 8,
            "quantization_config": None,
            "intermediate_size": 2048,
            "moe_intermediate_size": 2048,
            "num_hash_layers": 0,
            "mlp_layer_types": ["moe"] * 4,
            "compress_ratios": [0] * 5,
            "num_nextn_predict_layers": 1,
        },
        checkpoint_parameter_adapter=partial(deepseek_v4_draft_parameters, method="mtp"),
    ),
)

DRAFT_MODEL_CASES = (QWEN3_EAGLE3_CASE, QWEN3_DFLASH_CASE, DEEPSEEK_V4_DSPARK_CASE, DEEPSEEK_V4_MTP_CASE)


def pytest_model_cases(backend: str, *, model_cases: tuple[WeightUpdateModelCase, ...] = MODEL_CASES) -> list[Any]:
    """Select coverage and mark known limitations before entering a runner."""
    # Case data and adapters remain usable without importing pytest.
    import pytest

    if backend not in ("npu_ipc", "hccl"):
        raise ValueError(f"Unsupported weight transfer backend: {backend}")
    parameters = []
    for packed in (False, True):
        for case in model_cases:
            if not ((backend == "npu_ipc" and not packed) or case.full_transfer_matrix):
                continue
            marks = [pytest.mark.e2e_model(case.model)]
            reason = case.skip_reason or (PACKED_LANE_SKIP_REASON if packed else None)
            if reason:
                marks.append(pytest.mark.skip(reason=f"{case.id}: {reason}"))
            parameters.append(
                pytest.param(case, packed, id=f"{'packed' if packed else 'unpacked'}-{case.id}", marks=marks)
            )
    return parameters


def pytest_qwen_reload_cases(backend: str) -> list[Any]:
    """Exercise both reload modes for unpacked Qwen transfer; keep the packed skip once."""
    import pytest

    cases = []
    for parameter in pytest_model_cases(backend, model_cases=QWEN_CASES):
        case, packed = parameter.values
        for mode in ("layerwise",) if packed else ("layerwise", "direct"):
            cases.append(pytest.param(case, packed, mode, marks=parameter.marks, id=f"{parameter.id}-{mode}"))
    return cases


def pytest_qwen_mxfp_reload_cases(backend: str) -> list[Any]:
    """Exercise direct reload for Qwen MXFP with the shared transfer marks."""
    import pytest

    return [
        pytest.param(*parameter.values, "direct", marks=parameter.marks, id=f"{parameter.id}-direct")
        for parameter in pytest_model_cases(backend, model_cases=QWEN_QUANT_CASES)
    ]


def pytest_deepseek_v41_mxfp8_direct_cases(backend: str) -> list[Any]:
    """Exercise direct reload for DeepSeek-V4.1 MXFP8 with the shared transfer marks."""
    import pytest

    return [
        pytest.param(*parameter.values, "direct", marks=parameter.marks, id=f"{parameter.id}-direct")
        for parameter in pytest_model_cases(backend, model_cases=DEEPSEEK_V41_MXFP8_CASES)
    ]


def pytest_qwen38_flash_reload_cases(backend: str) -> list[Any]:
    """Exercise layerwise unpacked reload for Qwen3.8-Flash-Next."""
    import pytest

    cases = []
    for parameter in pytest_model_cases(backend, model_cases=(QWEN38_CASE,)):
        case, packed = parameter.values
        cases.append(pytest.param(case, packed, "layerwise", marks=parameter.marks, id=f"{parameter.id}-layerwise"))
    return cases
