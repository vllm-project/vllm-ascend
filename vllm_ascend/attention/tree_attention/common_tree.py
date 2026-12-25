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


def align_up(value: int, alignment: int = 128) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


@config(config=ConfigDict(frozen=True))
class TreeSpecConfig:
    """Configure MegaTree's fixed-width DFlash2 candidate lattice."""

    budget: int = Field(ge=1, le=128, strict=True)
    candidate_size: Literal[64] = 64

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
        if "Qwen3_5ForConditionalGeneration" not in target.architectures or target.dtype != torch.bfloat16:
            raise ValueError("MegaTree requires a BF16 Qwen3.x hybrid target")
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
        if gdn_tree_recoverssm_enabled(vllm_config) and getattr(
            vllm_config.mamba_config, "enable_stochastic_rounding", False
        ):
            # Stochastic page rounding would randomize the committed
            # checkpoint trajectory between identical steps.
            raise ValueError("RecoverSSM tree verification does not support stochastic rounding")
        if gdn_tree_recoverssm_enabled(vllm_config) and vllm_config.scheduler_config.async_scheduling:
            # The RecoverSSM commit reads the acceptance against this step's
            # attention metadata after the forward pass; async scheduling may
            # already have swapped in the next step's tables by then.
            raise ValueError("MegaTree with use_replayssm requires synchronous scheduling")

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


def gdn_tree_recoverssm_enabled(vllm_config: VllmConfig) -> bool:
    """Resolve RecoverSSM for MegaTree before or after platform validation."""
    if get_tree_spec_config(vllm_config) is None:
        return False
    cache = getattr(vllm_config, "cache_config", None)
    return bool(getattr(cache, "_ascend_tree_recoverssm", False) or getattr(cache, "use_replayssm", False))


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
        if self.draft_depth != 15 or not 1 <= self.draft_node_budget <= 128:
            raise ValueError("MegaTree requires draft depth 15 and a node budget from 1 through 128")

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
        # The target verifies B+1 rows and the parallel draft runs D+1.
        # Keep both gears when a deployment reuses its previous size list.
        # An explicitly configured ceiling and the scheduler limit still apply.
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        if compilation.max_cudagraph_capture_size is not None:
            limit = min(limit, compilation.max_cudagraph_capture_size)
        widths = (shape.target_verification_width, shape.draft_query_width)
        compilation.cudagraph_capture_sizes = sorted(
            set(compilation.cudagraph_capture_sizes).union(w for w in widths if w <= limit)
        )


def enforce_tree_scheduler(vllm_config: VllmConfig) -> None:
    if get_tree_spec_config(vllm_config) is None:
        return
    runtime_scheduler = vllm_config.scheduler_config
    tree_schedulers = (
        "vllm_ascend.core.tree_scheduler.TreeScheduler",
        "vllm_ascend.core.tree_scheduler.TreeAsyncScheduler",
    )
    if runtime_scheduler.scheduler_cls is not None and runtime_scheduler.scheduler_cls not in tree_schedulers:
        raise ValueError("MegaTree requires the standard scheduler")
    runtime_scheduler.scheduler_cls = tree_schedulers[bool(runtime_scheduler.async_scheduling)]


def widen_decode_query_len_for_tree(vllm_config: VllmConfig, decode_query_len: int) -> int:
    shape = TreeShape.from_config(vllm_config)
    if shape is not None:
        return max(decode_query_len, shape.target_verification_width)
    return decode_query_len
