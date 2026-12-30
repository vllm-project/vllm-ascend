# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, Literal

import torch
from pydantic import ConfigDict, Field, TypeAdapter, model_validator
from pydantic_core import ArgsKwargs
from vllm.exceptions import VLLMValidationError

from vllm_ascend.attention.tree_attention.dsa_layout import TREE_WIDTHS
from vllm_ascend.config_utils import config

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm.sampling_params import SamplingParams

GLM_TREE_BUDGETS = tuple(width - 1 for width in TREE_WIDTHS)
GLM_CANDIDATE_SIZE = 16


def uses_dflash2(spec: SpeculativeConfig | None) -> bool:
    """DFlash and DFlash2 share the method name. Check the loaded draft architecture."""
    if spec is None or spec.method != "dflash":
        return False
    return "DFlash2DraftModel" in (getattr(spec.draft_model_config, "architectures", None) or ())


@config(config=ConfigDict(frozen=True))
class TreeSpecConfig:
    """Configure MegaTree's fixed-width DFlash2 candidate lattice."""

    budget: int | None = Field(default=None, ge=1, le=128, strict=True)
    candidate_size: Literal[16, 64] = 64
    draft_lm_head: str | None = Field(default=None, min_length=1)

    @property
    def is_glm(self) -> bool:
        """The GLM layout uses the original, unrotated draft projection."""
        return self.draft_lm_head is not None

    @model_validator(mode="before")
    @classmethod
    def _default_glm_candidate_size(cls, data: Any) -> Any:
        options = data.kwargs if isinstance(data, ArgsKwargs) else data
        if isinstance(options, dict) and options.get("draft_lm_head") is not None and "candidate_size" not in options:
            options = {**options, "candidate_size": GLM_CANDIDATE_SIZE}
            return ArgsKwargs(data.args, options) if isinstance(data, ArgsKwargs) else options
        return data

    @model_validator(mode="after")
    def _validate_layout(self) -> TreeSpecConfig:
        if self.is_glm:
            if self.budget not in GLM_TREE_BUDGETS or self.candidate_size != GLM_CANDIDATE_SIZE:
                raise ValueError(f"GLM MegaTree requires a budget in {GLM_TREE_BUDGETS} and candidate_size=16")
        elif self.candidate_size != 64:
            raise ValueError("MegaTree requires draft_lm_head for candidate_size=16")
        return self

    def indexer_scratch_blocks(self, max_num_seqs: int) -> int:
        """Reserve two private pages per GLM branch for the prefix tail and continuation."""
        if not self.is_glm or self.budget is None:
            raise ValueError("Only GLM MegaTree uses private indexer pages")
        return 2 * (self.budget + 1) * max_num_seqs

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
        if spec is None or not uses_dflash2(spec):
            raise ValueError("MegaTree requires a DFlash2 draft model")
        target = vllm_config.model_config
        if self.is_glm:
            if "GlmMoeDsaForCausalLM" not in target.architectures:
                raise ValueError("MegaTree requires a GLM DSA target with draft_lm_head")
            depth = spec.num_speculative_tokens
            if depth is None or depth < 1 or self.budget is None:
                raise ValueError("GLM MegaTree requires a positive draft depth and a tree budget")
            # A single level can only expand the root. Deeper trees can reuse the candidate lattice.
            if depth == 1 and self.budget > self.candidate_size:
                raise ValueError("GLM MegaTree requires at least two draft levels for budgets above 16")
            self._validate_dsa(vllm_config)
        elif "GlmMoeDsaForCausalLM" in target.architectures:
            raise ValueError("GLM MegaTree requires tree_spec_config.draft_lm_head")
        elif "Qwen3_5ForConditionalGeneration" not in target.architectures or target.dtype != torch.bfloat16:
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
        # The indexer can shard its KV cache even when attention uses a single DCP rank.
        # TODO: Drop the scalar fallback once all supported vLLM versions expose max_dcp_size.
        dcp_size = getattr(parallel, "max_dcp_size", parallel.decode_context_parallel_size)
        if dcp_size != 1 or spec.draft_decode_context_parallel_size not in (None, 1):
            raise ValueError("MegaTree does not support decode context parallelism")
        if getattr(vllm_config.cache_config, "use_replayssm", False):
            raise ValueError("MegaTree does not support RecoverSSM")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("MegaTree requires --no-enable-prefix-caching")

        from vllm_ascend.attention.tree_attention.sampling import check_tree_processors

        check_tree_processors(target)

    def _validate_dsa(self, config: VllmConfig) -> None:
        target = config.model_config
        hf = target.hf_text_config
        if target.dtype != torch.bfloat16 or getattr(hf, "index_topk", None) != 2048:
            raise ValueError("GLM MegaTree requires BF16 activations and Top-2048 DSA")
        if config.scheduler_config.async_scheduling:
            raise ValueError("GLM MegaTree requires synchronous scheduling")
        if config.cache_config.block_size != 128:
            raise ValueError("GLM MegaTree requires 128-token cache blocks")
        if config.attention_config.indexer_kv_dtype != "fp8":
            raise ValueError("GLM MegaTree requires --attention-config.indexer_kv_dtype fp8")
        if config.kv_transfer_config is not None:
            raise ValueError("GLM MegaTree uses local branch pages and does not support KV transfer")
        if config.parallel_config.tensor_parallel_size != 8:
            raise ValueError("GLM MegaTree requires TP8")
        # History uses the engine's paged KV allocation. Only the tail and the branch
        # need private pages, regardless of the model's configured context length.
        if config.scheduler_config.max_num_seqs > 8:
            raise ValueError("GLM MegaTree supports up to 8 requests")

    # TODO(vllm-project/vllm#71940): [PATCH] Delegate shared checks to InputProcessor when drafts_trees is set.
    @staticmethod
    def validate_sampling_params(params: SamplingParams) -> None:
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


def get_tree_spec_config(vllm_config: VllmConfig) -> TreeSpecConfig | None:
    """Read the owning engine's tree options, including during early setup."""
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    if "tree_spec_config" not in additional_config:
        return None
    try:
        return _TREE_SPEC_CONFIG_ADAPTER.validate_python(additional_config["tree_spec_config"])
    except ValueError as exc:
        raise ValueError(f"Invalid additional_config.tree_spec_config: {exc}") from exc


def get_glm_tree_spec_config(vllm_config: VllmConfig) -> TreeSpecConfig | None:
    """Resolve the fixed-width sparse layout from the owning engine."""
    tree = get_tree_spec_config(vllm_config)
    return tree if tree is not None and tree.is_glm else None


def ensure_tree_capture_sizes(vllm_config: VllmConfig) -> None:
    tree = get_glm_tree_spec_config(vllm_config)
    if tree is None or tree.budget is None:
        return

    from vllm.config.compilation import CUDAGraphMode

    compilation = vllm_config.compilation_config
    if compilation.cudagraph_capture_sizes and compilation.cudagraph_mode != CUDAGraphMode.NONE:
        # Include the target width when reusing an explicit list from a different draft.
        # An explicitly configured ceiling and the scheduler limit still apply.
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        if compilation.max_cudagraph_capture_size is not None:
            limit = min(limit, compilation.max_cudagraph_capture_size)
        width = tree.budget + 1
        if width <= limit:
            compilation.cudagraph_capture_sizes = sorted(set(compilation.cudagraph_capture_sizes) | {width})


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
