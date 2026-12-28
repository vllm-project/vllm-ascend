# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import ConfigDict, Field, TypeAdapter
from vllm.exceptions import VLLMValidationError

from vllm_ascend.config_utils import config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


@config(config=ConfigDict(frozen=True))
class TreeSpecConfig:
    """Configure MegaTree's fixed-width DFlash2 candidate lattice."""

    budget: int = Field(ge=15, le=15, strict=True)
    draft_lm_head: str = Field(min_length=1)
    candidate_size: Literal[16] = 16

    def indexer_scratch_blocks(self, max_num_seqs: int) -> int:
        """Two private pages per GLM branch for the partial prefix and continuation."""
        return 2 * (self.budget + 1) * max_num_seqs

    def validate_runtime(self, vllm_config: VllmConfig) -> None:
        spec = vllm_config.speculative_config
        draft = spec.draft_model_config if spec is not None else None
        if (
            spec is None
            or spec.method != "dflash"
            or draft is None
            or "DFlash2DraftModel" not in (draft.architectures or ())
        ):
            raise ValueError("MegaTree requires a DFlash2 draft model")
        target = vllm_config.model_config
        if "GlmMoeDsaForCausalLM" not in target.architectures:
            raise ValueError("MegaTree requires a GLM DSA target")
        self._validate_dsa(vllm_config)
        if spec.num_speculative_tokens != 15:
            raise ValueError("MegaTree requires num_speculative_tokens=15")
        if (
            spec.enable_adaptive_verification
            or spec.uses_dynamic_speculative_decoding()
            or spec.prefill_context_kv_only
        ):
            raise ValueError("MegaTree requires fixed-depth speculative decoding on the target")
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
            raise ValueError("MegaTree does not support pipeline or prefill context parallelism")
        if parallel.decode_context_parallel_size != 1 or spec.draft_decode_context_parallel_size not in (None, 1):
            raise ValueError("MegaTree does not support decode context parallelism")

    def _validate_dsa(self, config: VllmConfig) -> None:
        target = config.model_config
        hf = target.hf_text_config
        if target.dtype != torch.bfloat16 or getattr(hf, "index_topk", None) != 2048:
            raise ValueError("GLM MegaTree requires BF16 activations and Top-2048 DSA")
        if config.scheduler_config.async_scheduling or getattr(config.cache_config, "use_replayssm", False):
            raise ValueError("GLM MegaTree requires synchronous scheduling without RecoverSSM")
        if config.cache_config.enable_prefix_caching:
            raise ValueError("GLM MegaTree requires --no-enable-prefix-caching for branch-local KV writes")
        if config.cache_config.block_size != 128:
            raise ValueError("GLM MegaTree requires 128-token cache blocks")
        if config.attention_config.indexer_kv_dtype not in ("auto", "fp8"):
            raise ValueError("GLM MegaTree requires an FP8 indexer")
        if config.kv_transfer_config is not None:
            raise ValueError("GLM MegaTree uses local branch pages and does not support KV transfer")
        if config.parallel_config.tensor_parallel_size != 8:
            raise ValueError("GLM MegaTree requires TP8")
        if config.scheduler_config.max_num_seqs > 8 or target.max_model_len > 16384:
            raise ValueError("GLM MegaTree supports up to 8 requests and 16384 tokens")

    def validate_sampling_params(self, params: SamplingParams) -> None:
        """Reject unsupported tree sampling before the request reaches EngineCore."""
        if (
            params.logprobs is not None
            or params.logprob_token_ids
            or params.structured_outputs is not None
            or params.logit_bias
            or params.allowed_token_ids
            or params.bad_words
            or params.min_tokens
            or params.thinking_token_budget is not None
            or params.presence_penalty != 0
            or params.frequency_penalty != 0
            or params.repetition_penalty != 1
        ):
            raise VLLMValidationError("MegaTree requires sampling without logit processors or output logprobs")
        if params.temperature > 0 and (params.top_k > 0 or params.top_p != 1.0 or params.min_p != 0.0):
            raise VLLMValidationError("MegaTree temperature sampling requires top_k=0 or -1, top_p=1, and min_p=0")


_TREE_SPEC_CONFIG_ADAPTER = TypeAdapter(TreeSpecConfig)


def get_tree_spec_config(vllm_config: VllmConfig | None = None) -> TreeSpecConfig | None:
    """Read the Tree option before platform initialization or from the active config."""
    if vllm_config is None:
        # Lazy: ascend_config imports this module for the field type, so the
        # active-config fallback must not import ascend_config at module scope.
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            return get_ascend_config().tree_spec_config
        except RuntimeError:
            return None

    additional_config = getattr(vllm_config, "additional_config", None) or {}
    if "tree_spec_config" not in additional_config:
        return None
    try:
        return _TREE_SPEC_CONFIG_ADAPTER.validate_python(additional_config["tree_spec_config"])
    except ValueError as exc:
        raise ValueError(f"Invalid additional_config.tree_spec_config: {exc}") from exc


@dataclass(frozen=True)
class TreeShape:
    """Separate draft depth from the root-excluded tree budget.

    Node 0 is the accepted root; token/parent/depth storage contains nodes
    1..B. The DFlash2 draft runs one anchor query and one query per draft step.
    """

    draft_depth: int
    draft_node_budget: int

    def __post_init__(self) -> None:
        if self.draft_depth != 15 or self.draft_node_budget != 15:
            raise ValueError("GLM MegaTree requires draft depth and node budget 15")

    @property
    def draft_query_width(self) -> int:
        """DFlash2 projects one anchor followed by all draft positions."""
        return 1 + self.draft_depth

    @property
    def target_verification_width(self) -> int:
        """Maximum target rows per request, including its accepted root."""
        return 1 + self.draft_node_budget

    @classmethod
    def from_config(cls, vllm_config: VllmConfig) -> TreeShape | None:
        """Resolve early platform defaults without requiring Ascend's singleton."""
        tree_config = get_tree_spec_config(vllm_config)
        if tree_config is None:
            return None
        spec = vllm_config.speculative_config
        if spec is None or spec.num_speculative_tokens is None:
            raise ValueError("MegaTree requires speculative_config with num_speculative_tokens=15")
        return cls(draft_depth=spec.num_speculative_tokens, draft_node_budget=tree_config.budget)


def ensure_tree_capture_sizes(vllm_config: VllmConfig) -> None:
    from vllm.config.compilation import CUDAGraphMode

    compilation = vllm_config.compilation_config
    shape = TreeShape.from_config(vllm_config)
    if shape is not None and compilation.cudagraph_capture_sizes and compilation.cudagraph_mode != CUDAGraphMode.NONE:
        # Include W16 when reusing an explicit capture list from a different draft.
        # An explicitly configured ceiling and the scheduler limit still apply.
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        if compilation.max_cudagraph_capture_size is not None:
            limit = min(limit, compilation.max_cudagraph_capture_size)
        if shape.target_verification_width <= limit:
            compilation.cudagraph_capture_sizes = sorted(
                set(compilation.cudagraph_capture_sizes) | {shape.target_verification_width}
            )
