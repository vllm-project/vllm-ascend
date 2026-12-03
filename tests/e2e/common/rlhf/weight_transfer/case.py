# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Model descriptions, reduced configurations and weight-transfer test matrix."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from vllm import envs

from tests.e2e.common.rlhf.weight_transfer.checkpoint_adapters import (
    deepseek_v4_checkpoint_name,
    deepseek_v4_draft_parameters,
    deepseek_v4_vision_params,
    expand_fused_expert_params,
    expand_minimax_m3_params,
    minimax_m3_checkpoint_name,
    qwen3_draft_parameters,
)

if TYPE_CHECKING:
    import torch
    from vllm.distributed.weight_transfer.base import WeightSource


class WeightSourceFactory(Protocol):
    def __call__(self, case: WeightUpdateModelCase, device: torch.device, *, seed: int) -> WeightSource: ...


class WeightUpdateAudit(Protocol):
    """Case-specific observations and checks for a live weight update."""

    def capture_tensors(self, server: Any) -> Any: ...

    def capture_state(self, server: Any) -> Any: ...

    def check_updates(
        self,
        *,
        initial_state: Any,
        updated_states: list[Any],
        references: list[Any],
        updates: list[Any],
        case: WeightUpdateModelCase,
    ) -> None: ...


@dataclass(frozen=True)
class WeightUpdateModelCase:
    """A layer-reduced model whose complete parameter set is reloaded."""

    id: str
    model: str
    hf_overrides: dict[str, Any]
    # Build this case's payload source instead of ``FixedRandomWeightSource``.
    # Factories receive the seed so A/B sources remain independently reproducible.
    weight_source_factory: WeightSourceFactory | None = None
    weight_update_audit_factory: Callable[[], WeightUpdateAudit] | None = None
    meta_config_attribute: str | None = None
    checkpoint_model_prefix: str | None = None
    checkpoint_name_map: Callable[[str], str] | None = None
    checkpoint_param_expander: Callable[[str, tuple[int, ...]], list[tuple[str, tuple[int, ...]]]] = (
        expand_fused_expert_params
    )
    checkpoint_parameter_adapter: Callable | None = None
    expert_intermediate_size: int | None = None
    trust_remote_code: bool = True
    extra_server_args: tuple[str, ...] = ()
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


def _mxfp8_weight_source(case: WeightUpdateModelCase, device: torch.device, *, seed: int) -> WeightSource:
    # Lazy imports avoid a cycle: weight_source imports the case descriptions.
    from tests.e2e.common.rlhf.weight_transfer.weight_source import MXFP8_SCHEME, MXFPWeightSource

    # The HCCL B source uses seed=1. Magnify and flip its quantized weights so
    # both FP8 values and E8M0 scales change relative to A.
    alternate_weight_multiplier = -8.0
    return MXFPWeightSource(
        case,
        device,
        seed=seed,
        scheme=MXFP8_SCHEME,
        weight_multiplier=alternate_weight_multiplier if seed == 1 else 1.0,
    )


def _mxfp4_weight_source(case: WeightUpdateModelCase, device: torch.device, *, seed: int) -> WeightSource:
    from tests.e2e.common.rlhf.weight_transfer.weight_source import MXFP4_SCHEME, MXFPWeightSource

    alternate_weight_multiplier = -8.0
    return MXFPWeightSource(
        case,
        device,
        seed=seed,
        scheme=MXFP4_SCHEME,
        weight_multiplier=alternate_weight_multiplier if seed == 1 else 1.0,
    )


def _mx_weight_update_audit() -> WeightUpdateAudit:
    from tests.e2e.common.rlhf.weight_transfer.reference_check import MXWeightUpdateAudit

    return MXWeightUpdateAudit()


QWEN35_W8A8_MXFP_CASE = WeightUpdateModelCase(
    id="qwen35-quant-mxfp8",
    model="Qwen/Qwen3.5-35B-A3B",
    full_transfer_matrix=True,
    weight_source_factory=_mxfp8_weight_source,
    weight_update_audit_factory=_mx_weight_update_audit,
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
    meta_config_attribute="text_config",
    checkpoint_model_prefix="model.language_model.",
    extra_server_args=(
        "--quantization",
        "ascend",
        "--worker-extension-cls",
        "tests.e2e.common.rlhf.weight_transfer.reference_check.MXFP8AuditWorker",
    ),
)


QWEN35_W4A8_MXFP_CASE = WeightUpdateModelCase(
    id="qwen35-quant-mxfp4",
    model="Qwen/Qwen3.5-35B-A3B",
    full_transfer_matrix=True,
    weight_source_factory=_mxfp4_weight_source,
    weight_update_audit_factory=_mx_weight_update_audit,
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
    meta_config_attribute="text_config",
    checkpoint_model_prefix="model.language_model.",
    extra_server_args=(
        "--quantization",
        "ascend",
        "--worker-extension-cls",
        "tests.e2e.common.rlhf.weight_transfer.reference_check.MXFP4AuditWorker",
    ),
)


QWEN_QUANT_CASES = (QWEN35_W8A8_MXFP_CASE, QWEN35_W4A8_MXFP_CASE)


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
    skip_reason=(
        "DeepSeek-V4-Flash is skipped in both lanes for now: its reload needs "
        "the attention-sink fix that lives in #16355, and the two-card HCCL "
        "lane has an open problem with the model as well"
    ),
)


DEEPSEEK_CASES = (DEEPSEEK_V4_CASE,)


def _dsv41_engram_args() -> tuple[str, ...]:
    """``--engram-config`` for the V4.1 lane, or nothing when engram is off.

    Gated because ``EngramConfig.verify_model_config()`` rejects an engram config
    for a model with no n-gram embeddings, so a lane served from a config with
    ``engram_layer_ids == []`` must not pass it at all. ``cpu_offload`` stays
    switchable to tell the host/UVA-backed table apart from a device one.
    """
    if os.environ.get("DSV41_ENGRAM", "1") != "1":
        return ()
    offload = "true" if os.environ.get("DSV41_ENGRAM_CPU_OFFLOAD", "1") == "1" else "false"
    return ("--engram-config", f'{{"cpu_offload": {offload}}}')


def _deepseek_v41_weight_source(case: WeightUpdateModelCase, device: torch.device, *, seed: int) -> WeightSource:
    """Payload source for DeepSeek-V4.1, which has no Transformers meta model."""
    # Imported lazily: ``weight_source`` imports this module, and the header
    # reader it needs is not part of every lane's import path.
    from tests.e2e.common.rlhf.weight_transfer.weight_source import DeepseekV41WeightSource

    return DeepseekV41WeightSource(case, device, seed=seed)


# Engram host-offload coverage. The published V4.1 checkpoint ships two Engram
# tables of 384M x 256 BF16 rows (`text_config.engram_num_embeddings`), i.e.
# ~183 GiB each; reloading one must update the registered host range instead of
# materializing the table on the device, which is the OOM this lane guards.
#
# `full_transfer_matrix=False` keeps the case on the unpacked NPU IPC path only:
# `pytest_model_cases` selects a non-matrix case for `npu_ipc` with
# `packed=False` and drops it from every other lane, so the packed buffer
# lifecycle cannot mask a reload regression here.
#
# Scope.  The lane covers the host/UVA table across a level-2 sleep -> wake ->
# weight transfer -> KV-cache wake cycle, plus the value update of every
# non-Engram parameter: the payload is regenerated per round, so the post-update
# generation has to reproduce a reference started from the same payload.
#
# It does NOT cover an Engram *value* update, and passing this lane must not be
# read as evidence that one lands.  `AscendParallelEngramEmbedding._weight_loader`
# deliberately ignores `loaded_weight` and re-reads the rows from the indexed
# shard bound by `bind_checkpoint` - that streaming is what keeps a
# 22.89 GiB-per-rank table off the device - while `iter_full()` regenerates the
# same fixed-seed payload every round (W0 == W1 == W2) and the oracle compares
# against the startup reference.  A transfer that never landed therefore still
# matches.  Covering it needs distinct per-round payloads, a loader that consumes
# the transferred tensor inside the reload window, and a per-round reference;
# tracked separately.
DEEPSEEK_V41_ENGRAM_CASE = WeightUpdateModelCase(
    id="deepseek-v4.1-flash-engram-cpu-offload",
    # V4.1 cannot be enumerated through Transformers, so the lane is served from
    # a local copy of the released config (plus its tokenizer) rather than a repo
    # id. All 40 layers and the released shape parameters are kept so the
    # published headers stay authoritative; only the expert count, the engram
    # vocabulary and the MTP stages are reduced, and that reduction lives in the
    # model directory's own config.json rather than in ``--hf-overrides``.
    model=os.environ.get("DSV41_MODEL_DIR", ""),
    # The reduction lives in that config.json; a nested override would replace the
    # sub-config (see ``_dsv41_text_config``).
    hf_overrides={},
    extra_server_args=(
        "--tokenizer-mode",
        "deepseek_v41",
        # The flag, not the default of ``cpu_offload``, is what enables offload.
        *_dsv41_engram_args(),
    ),
    weight_source_factory=_deepseek_v41_weight_source,
    skip_reason=(
        None if os.environ.get("DSV41_MODEL_DIR") else "set DSV41_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory"
    ),
)


DEEPSEEK_V41_CASES = (DEEPSEEK_V41_ENGRAM_CASE,)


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

GLM_CASES = (GLM51_CASE,)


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


MODEL_CASES = (*QWEN_CASES, *DEEPSEEK_CASES, *DEEPSEEK_V41_CASES, *GLM_CASES, MINIMAX_M3_CASE, MINIMAX_M31_FLASH_CASE)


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


def pytest_reload_cases(
    backend: str,
    *,
    model_cases: tuple[WeightUpdateModelCase, ...],
    packed: bool | None = None,
) -> list[Any]:
    """Expand reload modes while preserving the default packed-lane skip.

    An explicitly selected lane runs both modes with only case-specific skips.
    """
    import pytest

    cases = []
    for parameter in pytest_model_cases(backend, model_cases=model_cases):
        case, case_packed = parameter.values
        if packed is not None and case_packed != packed:
            continue
        marks = parameter.marks
        if packed is not None:
            # The caller explicitly selects a supported lane, e.g. packed FP8.
            # Preserve case-specific skips instead of inheriting the BF16 packed skip.
            marks = [pytest.mark.e2e_model(case.model)]
            if case.skip_reason:
                marks.append(pytest.mark.skip(reason=f"{case.id}: {case.skip_reason}"))
        for mode in ("layerwise",) if case_packed and packed is None else ("layerwise", "direct"):
            cases.append(pytest.param(case, case_packed, mode, marks=marks, id=f"{parameter.id}-{mode}"))
    return cases
