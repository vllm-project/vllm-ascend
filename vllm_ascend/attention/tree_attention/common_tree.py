# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import ConfigDict, Field, TypeAdapter
from vllm.exceptions import VLLMValidationError

from vllm_ascend.config_utils import config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


@config(config=ConfigDict(frozen=True))
class TreeSpecConfig:
    """Configure MegaTree's fixed-width DFlash2 candidate lattice."""

    budget: int | None = Field(default=None, ge=1, le=128, strict=True)
    candidate_size: Literal[16, 64] = 64
    draft_lm_head: str | None = Field(default=None, min_length=1)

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
        if (
            spec is None
            or spec.method != "dflash"
            or draft is None
            or "DFlash2DraftModel" not in (draft.architectures or ())
        ):
            raise ValueError("MegaTree requires a DFlash2 draft model")
        target = vllm_config.model_config
        if is_glm_dsa_target(vllm_config):
            self._validate_glm(vllm_config, spec.num_speculative_tokens)
        elif "Qwen3_5ForConditionalGeneration" not in target.architectures or target.dtype != torch.bfloat16:
            raise ValueError("MegaTree requires a BF16 Qwen3.x hybrid target")
        elif self.draft_lm_head is not None or self.candidate_size != 64:
            raise ValueError("Qwen MegaTree requires candidate_size=64 and the shared draft projection")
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
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("MegaTree requires --no-enable-prefix-caching")

    def _validate_glm(self, config: VllmConfig, depth: int | None) -> None:
        from vllm_ascend.attention.tree_attention.dsa_layout import MAX_WIDTH, PAGE

        target = config.model_config
        if depth is None or not 1 <= depth < MAX_WIDTH:
            raise ValueError(f"GLM MegaTree requires draft depth in [1, {MAX_WIDTH - 1}]")
        # With one draft level the only children available are the root's candidates.
        if depth == 1 and self.budget is not None and self.budget > self.candidate_size:
            raise ValueError("GLM MegaTree requires at least two draft levels when budget exceeds candidate_size")
        if target.dtype != torch.bfloat16 or getattr(target.hf_text_config, "index_topk", None) != 2048:
            raise ValueError("GLM MegaTree requires BF16 activations and Top-2048 DSA")
        if getattr(target.hf_text_config, "index_head_dim", None) != 128:
            raise ValueError("GLM MegaTree requires index_head_dim=128")
        if config.cache_config.block_size != PAGE:
            raise ValueError(f"GLM MegaTree requires {PAGE}-token cache blocks")
        if config.attention_config.indexer_kv_dtype != "fp8":
            raise ValueError("GLM MegaTree requires --attention-config.indexer_kv_dtype fp8")
        if not get_current_hardware_profile().supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("GLM MegaTree requires an A5 FP8 indexer")
        if self.draft_lm_head is not None and not Path(self.draft_lm_head).is_file():
            raise ValueError(f"GLM MegaTree draft_lm_head must point to a file: {self.draft_lm_head}")
        # The indexer can shard its KV cache even when attention uses a single DCP rank.
        if getattr(config.parallel_config, "max_dcp_size", 1) != 1:
            raise ValueError("GLM MegaTree requires an unsharded DSA indexer cache")
        if config.kv_transfer_config is not None:
            raise ValueError("GLM MegaTree uses local branch pages and does not support KV transfer")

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


def is_glm_dsa_target(vllm_config: VllmConfig | None) -> bool:
    target = getattr(vllm_config, "model_config", None)
    return "GlmMoeDsaForCausalLM" in (getattr(target, "architectures", None) or ())


def get_glm_tree_spec_config(vllm_config: VllmConfig | None) -> TreeSpecConfig | None:
    return get_tree_spec_config(vllm_config) if is_glm_dsa_target(vllm_config) else None


def max_decode_width(vllm_config: VllmConfig) -> int:
    """Shared communication buffers must fit both draft and target forwards."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or not spec.num_speculative_tokens:
        return 1
    tree = get_tree_spec_config(vllm_config)
    if tree is None or tree.budget is None:
        return 1 + spec.num_speculative_tokens
    return 1 + max(spec.num_speculative_tokens, tree.budget)


def ancestor_mask(parents: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    size = parents.shape[-1]
    jump = parents.long().clamp_min(0)
    visible = nodes[:, None] == nodes
    if parents.ndim == 2:
        # Flatten independent trees so each round selects whole ancestor rows.
        offsets = torch.arange(parents.shape[0], device=parents.device)[:, None] * size
        jump = (jump + offsets).flatten()
        visible = visible.expand(parents.shape[0], -1, -1).reshape(-1, size)
    # Double the ancestor distance each round. The root is its own ancestor.
    for _ in range((size - 1).bit_length()):
        visible = visible | visible.index_select(0, jump)
        jump = jump.index_select(0, jump)
    return visible.view(*parents.shape, size)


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
