# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import ConfigDict, Field, TypeAdapter
from vllm.exceptions import VLLMValidationError

from vllm_ascend.config_utils import config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


@config(config=ConfigDict(frozen=True))
class TreeSpecConfig:
    """Configure a target node budget for DFlash2 or terminal-fork MTP trees."""

    budget: int | None = Field(default=None, ge=1, le=128, strict=True)
    candidate_size: Literal[64] = 64
    gdn_fused_preprocessing: bool = Field(default=False, strict=True)
    gdn_norm_epsilon: float = Field(default=1e-6, gt=0, allow_inf_nan=False)
    ple_fused_convolution: bool = Field(default=False, strict=True)

    # TODO(vllm-project/vllm): [PATCH] Remove this copy when vLLM separates tree budget from draft depth.
    def target_config(self, config: VllmConfig) -> VllmConfig:
        """Size target model, request buffers, caches and graphs from the node count.

        DFlash2 keeps the original config, including its fixed query width.
        Both models share the compilation context and cache configuration.
        """
        if self.budget is None or self.budget == config.num_speculative_tokens:
            return config
        target = copy(config)
        target.speculative_config = copy(config.speculative_config)
        target.speculative_config.num_speculative_tokens = self.budget
        return target

    # TODO(vllm-project/vllm#71940): [PATCH] Delegate shared checks to VllmConfig when drafts_trees is set.
    def validate_runtime(self, vllm_config: VllmConfig) -> None:
        spec = vllm_config.speculative_config
        draft = spec.draft_model_config if spec is not None else None
        is_mtp = spec is not None and spec.method == "mtp"
        if self.gdn_fused_preprocessing and not is_mtp:
            raise ValueError("Fused tree GDN preprocessing currently requires MTP tree verification")
        if self.ple_fused_convolution and not is_mtp:
            raise ValueError("Fused tree PLE convolution currently requires MTP tree verification")
        if is_mtp:
            self._validate_mtp_runtime(vllm_config)
        elif (
            spec is None
            or spec.method != "dflash"
            or draft is None
            or "DFlash2DraftModel" not in (draft.architectures or ())
        ):
            raise ValueError("Tree speculation requires a DFlash2 or supported MTP draft model")
        target = vllm_config.model_config
        if not is_mtp and (
            "Qwen3_5ForConditionalGeneration" not in target.architectures or target.dtype != torch.bfloat16
        ):
            raise ValueError("MegaTree requires a BF16 Qwen3.x hybrid target")
        # ``budget`` is the maximum number of nodes in the verification tree,
        # while ``num_speculative_tokens`` controls the draft model's sequential
        # depth.  They are independent knobs.  Keep the depth configurable and
        # only reject a draft depth that cannot fit in the configured tree.
        if self.budget is not None and spec.num_speculative_tokens > self.budget:
            raise ValueError("MegaTree requires num_speculative_tokens <= tree_spec_config.budget")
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
        if getattr(vllm_config.cache_config, "use_replayssm", False):
            raise ValueError("MegaTree requires standard GDN state storage")
        if vllm_config.cache_config.enable_prefix_caching and not is_mtp:
            raise ValueError("MegaTree requires --no-enable-prefix-caching")

    def _validate_mtp_runtime(self, vllm_config: VllmConfig) -> None:
        """Require an explicit target implementation, not an architecture-name bypass."""
        from vllm.model_executor.model_loader import get_model_cls

        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.draft_model_config is None:
            raise ValueError("MTP terminal trees require a configured MTP draft model")
        if spec.draft_sample_method != "greedy" or getattr(spec, "draft_early_exit", False):
            raise ValueError("MTP terminal trees require fixed-depth greedy draft sampling")
        if spec.use_local_argmax_reduction:
            raise ValueError("MTP terminal trees require vocabulary logits; disable use_local_argmax_reduction")
        target = vllm_config.model_config
        if target.dtype != torch.bfloat16:
            raise ValueError("MTP terminal trees currently require a BF16 target")
        model_cls = get_model_cls(target)
        get_state = getattr(model_cls, "get_model_state_cls", None)
        state_cls = get_state() if get_state is not None else None
        if not getattr(state_cls, "supports_mtp_tree", False):
            raise ValueError("MTP terminal trees require a target model state with MTP tree verification support")
        if vllm_config.cache_config.enable_prefix_caching and not getattr(
            state_cls, "supports_mtp_tree_prefix_caching", False
        ):
            raise ValueError("MTP terminal trees require explicit target state support for prefix caching")
        if not target.enforce_eager or spec.enforce_eager is False:
            raise ValueError("MTP terminal trees currently require eager target and draft execution")

    # TODO(vllm-project/vllm#71940): [PATCH] Delegate shared checks to InputProcessor when drafts_trees is set.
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


def max_decode_width(vllm_config: VllmConfig) -> int:
    """Shared communication buffers must fit both draft and target forwards."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or not spec.num_speculative_tokens:
        return 1
    tree = get_tree_spec_config(vllm_config)
    if tree is None or tree.budget is None:
        return 1 + spec.num_speculative_tokens
    return 1 + max(spec.num_speculative_tokens, tree.budget)


# TODO(vllm-project/vllm): [PATCH] Remove with TreeScheduler when vLLM handles separate tree budgets.
def enforce_tree_scheduler(vllm_config: VllmConfig, *, has_scheduler_override: bool = False) -> None:
    tree = get_tree_spec_config(vllm_config)
    if tree is None or tree.budget in (None, vllm_config.num_speculative_tokens):
        return
    runtime_scheduler = vllm_config.scheduler_config
    tree_schedulers = (
        "vllm_ascend.core.tree_scheduler.TreeScheduler",
        "vllm_ascend.core.tree_scheduler.TreeAsyncScheduler",
    )
    if has_scheduler_override or runtime_scheduler.scheduler_cls not in (None, *tree_schedulers):
        raise ValueError("MegaTree requires the standard scheduler")
    runtime_scheduler.scheduler_cls = tree_schedulers[bool(runtime_scheduler.async_scheduling)]
