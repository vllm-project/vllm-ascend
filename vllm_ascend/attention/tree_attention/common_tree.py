# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import ConfigDict, Field, TypeAdapter

from vllm_ascend.config_utils import config

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def align_up(value: int, alignment: int = 128) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


def tree_mask_query_capacity() -> int | None:
    """Storage/visibility capacity B+1, independent of scheduled target rows.

    Target capture and dispatch use TreeShape.target_verification_width. This helper
    sizes root-inclusive visibility storage, including for a truncated tree.
    """
    tree_config = get_tree_spec_config()
    return None if tree_config is None else tree_config.budget + 1


def dummy_tree_visibility(
    num_decode: int,
    device: torch.device,
    budget: int | None = None,
) -> torch.Tensor:
    """Identity visibility for FULL capture when the dummy batch has no tree."""
    if budget is None:
        query_len = tree_mask_query_capacity()
        budget = query_len - 1 if query_len is not None else 1
    vis = torch.eye(budget, dtype=torch.bool, device=device)
    return vis.unsqueeze(0).expand(num_decode, -1, -1).contiguous()


def seq_lens_are_tree_query(seq_lens: torch.Tensor | None, num_decode: int) -> bool:
    """Dummy FULL capture sets seq_len == query_len; tree verify is 1+budget."""
    tree_q = tree_mask_query_capacity()
    if tree_q is None or seq_lens is None or num_decode <= 0:
        return False
    sl = seq_lens[:num_decode]
    if sl.numel() != num_decode or sl.device.type != "cpu":
        return False
    return all(v == tree_q for v in sl.tolist())


def is_draft_forward() -> bool:
    """True only inside a draft forward that already has a forward context.

    Graph ``prepare_attn`` runs before ``set_forward_context``; treat that as
    target so dummy tree visibility can still be injected.
    """
    from vllm.forward_context import is_forward_context_available

    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    return is_forward_context_available() and bool(_EXTRA_CTX.is_draft_model)


def need_dummy_tree_visibility_for_capture() -> bool:
    """Target FULL capture only; draft decode must keep its own mask/indices."""
    from vllm.forward_context import is_forward_context_available

    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    if not is_forward_context_available():
        return False
    if not _EXTRA_CTX.capturing or is_draft_forward():
        return False
    return tree_mask_query_capacity() is not None


def _tree_spec_mask_caps() -> tuple[int, int, int] | None:
    """Max (num_decode, query_len, kv_len) when tree spec is enabled."""
    query_len = tree_mask_query_capacity()
    if query_len is None:
        return None
    max_num_seqs = 1
    max_model_len = query_len
    try:
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        max_num_seqs = int(vcfg.scheduler_config.max_num_seqs)
        max_model_len = int(vcfg.model_config.max_model_len)
    except (RuntimeError, AssertionError):
        pass
    return (
        max_num_seqs,
        query_len,
        align_up(max_model_len, 128),
    )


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
        import torch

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
            raise ValueError(
                "RecoverSSM tree verification does not support stochastic rounding"
            )
        if gdn_tree_recoverssm_enabled(vllm_config) and vllm_config.scheduler_config.async_scheduling:
            # The RecoverSSM commit reads the acceptance against this step's
            # attention metadata after the forward pass; async scheduling may
            # already have swapped in the next step's tables by then.
            raise ValueError(
                "MegaTree with use_replayssm requires synchronous scheduling"
            )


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


def _validate_draft_fa3_backend(selector) -> bool:
    """Select the device-tiling FA3 backend for tree draft and target attention.

    Both the DFlash2 draft and the MegaTree target's self-attention swap the
    V1 backend for FA3; the loader tag (``dflash_head``) only picks which
    impl/builder pair each side gets in ``fa3_tree``.
    """
    from importlib.util import find_spec

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or get_tree_spec_config(config) is None:
        return False
    if find_spec("flash_attn_npu_3") is None:
        return False
    return (
        # FA3 requires FP16/BF16 Q and unquantized KV.
        selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not (
            selector.use_dcp
            or selector.use_mm_prefix
            or selector.use_rswa
            or selector.use_batch_invariant
            or selector.use_per_head_quant_scales
        )
    )


def ensure_tree_capture_sizes(vllm_config: VllmConfig) -> None:
    from vllm.config.compilation import CUDAGraphMode

    compilation = vllm_config.compilation_config
    shape = TreeShape.from_config(vllm_config)
    if (
        shape is not None
        and compilation.cudagraph_capture_sizes
        and compilation.cudagraph_mode != CUDAGraphMode.NONE
    ):
        # The target verifies B+1 rows and the parallel draft runs D+1.
        # Keep both gears when a deployment reuses its previous size list.
        # An explicitly configured ceiling and the scheduler limit still apply.
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        if compilation.max_cudagraph_capture_size is not None:
            limit = min(limit, compilation.max_cudagraph_capture_size)
        widths = (shape.target_verification_width, shape.draft_depth + 1)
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
