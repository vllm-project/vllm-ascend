# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from vllm_ascend.utils import lmhead_tp_enable, lmhead_tp_max_num_logits, lmhead_tp_pad_rows

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class LmheadTPDraftSamplingMixin:
    """Align draft LM-head collectives without exposing padding to sampling.

    Pad hidden states to the group-agreed capacity, then trim logits before
    upstream sampling reads per-row metadata or writes the draft logits cache.
    """

    # Attributes injected by the hosting speculator; annotated for standalone
    # mypy analysis.
    method: str
    vllm_config: "VllmConfig"
    _lmhead_pad_size: int | None
    max_num_reqs: int
    num_speculative_steps: int
    use_local_argmax_reduction: bool

    # Speculators bypassing this compute_draft_logits hook need their own
    # alignment (DSpark wraps compute_draft_logits; DFlash2 aligns rows in
    # compute_candidates). Paths without such alignment opt out, e.g. LiLiCorr.
    _lmhead_tp_sample_draft_supported = True

    def _lmhead_tp_max_num_logits(self) -> int:
        return lmhead_tp_max_num_logits(self.max_num_reqs, self.num_speculative_steps + 1)

    @contextmanager
    def _lmhead_pad_size_context(
        self, dp_sync=None, capture_num_reqs: int | None = None, *, pad_size: int | None = None
    ):
        # TODO: Integrate this padding logic into the main execution flow.
        # The context manager currently minimizes changes to that flow.
        previous = getattr(self, "_lmhead_pad_size", None)
        if pad_size is not None:
            self._lmhead_pad_size = pad_size
        elif previous is None and lmhead_tp_enable() and self.method == "mtp":
            pad_size = self._lmhead_tp_max_num_logits()
            if self.vllm_config.parallel_config.decode_context_parallel_size == 1:
                # Each draft step samples one hidden-state row per request,
                # regardless of the target's speculative verification length.
                # DP requests must agree across ranks; never substitute a local
                # count when a sync state lacks the shared request bound.
                request_bound = getattr(dp_sync, "num_reqs", None) if dp_sync is not None else capture_num_reqs
                pad_size = self.max_num_reqs
                if request_bound is not None:
                    # Keep a non-empty collective shape for dummy/idle calls.
                    pad_size = min(pad_size, max(1, int(request_bound)))
            self._lmhead_pad_size = pad_size
        try:
            yield
        finally:
            self._lmhead_pad_size = previous

    def _lmhead_tp_validate_draft_sampling(self) -> None:
        """Validate LM-head TP only for workers that sample drafts."""
        if not lmhead_tp_enable():
            return
        if not self._lmhead_tp_sample_draft_supported:
            raise NotImplementedError(
                f"lmhead TP does not support {type(self).__name__}: its draft "
                "sampling does not go through sample_draft, so the "
                "group-aligned row padding cannot be applied."
            )
        if self.use_local_argmax_reduction:
            raise NotImplementedError(
                "lmhead TP does not support use_local_argmax_reduction: "
                "get_top_tokens reduces over the local vocab shard only, which "
                "silently produces wrong tokens under pure-DP lmhead TP."
            )

    def compute_draft_logits(self, hidden_states: torch.Tensor, spec_step_idx: int) -> torch.Tensor:
        if not lmhead_tp_enable():
            return super().compute_draft_logits(hidden_states, spec_step_idx)  # type: ignore[misc]

        num_logits = hidden_states.shape[0]
        padded = lmhead_tp_pad_rows(
            hidden_states,
            getattr(self, "_lmhead_pad_size", None) or self._lmhead_tp_max_num_logits(),
            "max_num_reqs * (num_speculative_steps + 1)",
        )
        logits = super().compute_draft_logits(padded, spec_step_idx)  # type: ignore[misc]
        # Keep every original row (including DFlash's multiple rows per request),
        # but remove the extra LM-head TP rows before any sampler/cache access.
        return logits[:num_logits]


def validate_local_argmax_lm_head_mode(
    draft_model: torch.nn.Module | None,
    use_local_argmax_reduction: bool,
) -> None:
    """Reject unsupported Ascend LM-head sharding modes for local argmax."""
    if not use_local_argmax_reduction or draft_model is None:
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

    lm_heads: list[object] = []
    seen_ids: set[int] = set()
    top_lm_head = getattr(draft_model, "lm_head", None)
    if top_lm_head is not None:
        lm_heads.append(top_lm_head)
        seen_ids.add(id(top_lm_head))
    modules_fn = getattr(draft_model, "modules", None)
    if callable(modules_fn):
        for module in modules_fn():
            if isinstance(module, ParallelLMHead) and id(module) not in seen_ids:
                lm_heads.append(module)
                seen_ids.add(id(module))

    for lm_head in lm_heads:
        parallel_mode = getattr(lm_head, "parallel_mode", None)
        if parallel_mode in (VocabParallelMode.PCP_X_TP, VocabParallelMode.FINE_GRAINED):
            raise ValueError(
                "use_local_argmax_reduction=True is not supported when the draft "
                f"LM head uses {parallel_mode.name} vocabulary sharding; "
                "disable speculative_config.use_local_argmax_reduction "
                "(standard TP sharding with PCP enabled remains supported)."
            )
