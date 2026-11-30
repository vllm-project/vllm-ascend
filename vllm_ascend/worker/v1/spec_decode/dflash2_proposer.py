from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.v1.sample.metadata import SamplingMetadata

from vllm_ascend.ops.triton.spec_decode.utils import dflash2_greedy_selector_walk_kernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.worker.v1.spec_decode.dflash_proposer import AscendDflashProposer


def is_dflash2_draft(speculative_config: Any) -> bool:
    """True when method is dflash and the draft architecture is DFlash2DraftModel."""
    if speculative_config.method != "dflash":
        return False
    return "DFlash2DraftModel" in (speculative_config.draft_model_config.architectures or [])


def greedy_select_path(candidate_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Walk the best path from the verified anchor (T=0).

    ``candidate_ids``: ``[num_reqs, num_steps, top_k]``
    ``scores``: ``[num_reqs, num_steps, top_k, top_k]`` (prev → cand)
    Returns ``[num_reqs, num_steps]`` token ids.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    assert candidate_ids.is_contiguous()
    assert scores.is_contiguous()
    output_tokens = torch.empty(
        (num_reqs, num_steps),
        dtype=candidate_ids.dtype,
        device=candidate_ids.device,
    )
    init_device_properties_triton()
    num_programs = min(num_reqs, get_vectorcore_num())
    dflash2_greedy_selector_walk_kernel[(num_programs,)](
        scores,
        candidate_ids,
        output_tokens,
        num_reqs,
        num_steps=num_steps,
        top_k=top_k,
    )
    return output_tokens


class AscendDflash2Proposer(AscendDflashProposer):
    """DFlash2 v1 proposer: same input layout as DFlash, selector instead of argmax."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        runner=None,
    ):
        super().__init__(vllm_config, device, runner=runner)
        assert vllm_config.speculative_config is not None
        if vllm_config.speculative_config.draft_sample_method == "probabilistic":
            raise ValueError(
                "DFlash2 probabilistic draft sampling is not supported on the v1 "
                "model runner; use greedy (the default) instead."
            )
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.selector_top_k = int(draft_config["selector_top_k"])
        self.use_dflash2_selector = True

        num_query_per_req = 1 + self.num_speculative_tokens
        self._anchor_indices = (
            torch.arange(self.max_batch_size, device=self.device, dtype=torch.int64) * num_query_per_req
        )
        self._selector_input_buffers = self._allocate_selector_input_buffers()

    def _allocate_selector_input_buffers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Persistent buffers for the compiled selector, or ``None`` when unused.

        ``ACLGraphWrapper`` replays with the pointers recorded at capture time and
        does not copy runtime inputs into static buffers, so every input of the
        independently compiled ``CandidateSelector`` must live at a stable address.
        The buffers are only needed when the draft actually runs in a piecewise
        ACL graph; eager and full-graph-only configurations keep the zero-copy
        path.
        """
        compilation_config = getattr(self, "compilation_config", None)
        if (
            not getattr(self, "use_cuda_graph", False)
            or compilation_config is None
            or not compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
        ):
            return None

        candidate_shape = (self.max_batch_size, self.num_speculative_tokens, self.selector_top_k)
        return (
            torch.empty(candidate_shape, dtype=torch.int64, device=self.device),
            torch.empty(candidate_shape, dtype=torch.float32, device=self.device),
            torch.empty(
                (self.max_batch_size, self.num_speculative_tokens, self.hidden_size),
                dtype=self.dtype,
                device=self.device,
            ),
            torch.empty(self.max_batch_size, dtype=self.input_ids.dtype, device=self.device),
        )

    def _stage_selector_inputs(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refresh the persistent selector inputs and return the buffer views.

        Without buffers (no piecewise graph) the inputs are passed through
        unchanged, so the eager path pays no copy.
        """
        buffers = getattr(self, "_selector_input_buffers", None)
        if buffers is None:
            return candidate_ids, unary_logits, hidden, anchor_token_ids

        num_reqs = hidden.shape[0]
        num_steps = hidden.shape[1]
        if num_reqs > self.max_batch_size or num_steps > self.num_speculative_tokens:
            raise ValueError(
                "DFlash2 selector staging buffers are too small: got "
                f"batch={num_reqs} steps={num_steps}, capacity "
                f"batch={self.max_batch_size} steps={self.num_speculative_tokens}."
            )

        staged_candidates = buffers[0][:num_reqs, :num_steps].copy_(candidate_ids)
        staged_logits = buffers[1][:num_reqs, :num_steps].copy_(unary_logits)
        staged_hidden = buffers[2][:num_reqs, :num_steps].copy_(hidden)
        staged_anchors = buffers[3][:num_reqs].copy_(anchor_token_ids)
        return staged_candidates, staged_logits, staged_hidden, staged_anchors

    def _maybe_share_lm_head(self, model: nn.Module) -> None:
        if getattr(self.model, "draft_id_to_target_id", None) is not None:
            raise ValueError(
                "DFlash2 does not support a reduced draft vocabulary; "
                "the selector top-k needs the unquantized target LM head."
            )
        self.model.has_own_lm_head = False
        super()._maybe_share_lm_head(model)

    def compute_draft_token_ids(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplingMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # DFlash2 always drafts greedily: probabilistic sampling is rejected in
        # __init__, so draft probs are never produced here.
        num_sample = hidden_states.shape[0]
        num_steps = self.num_speculative_tokens
        if num_sample % num_steps != 0:
            raise ValueError(
                f"DFlash2 expected hidden states divisible by num_speculative_tokens={num_steps}, got {num_sample}."
            )
        num_reqs = num_sample // num_steps
        hidden = hidden_states.view(num_reqs, num_steps, -1)
        candidate_ids, unary_logits = self.model.compute_candidates(hidden.flatten(0, 1))
        candidate_ids = candidate_ids.view(num_reqs, num_steps, self.selector_top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        anchor_token_ids = self.input_ids[self._anchor_indices[:num_reqs]]
        # The selector is a separately compiled module: under a piecewise ACL
        # graph its inputs must be refreshed in place, otherwise replay reads the
        # capture-time pointers and faults (CANN 507011 / invalid GM address).
        selector_inputs = self._stage_selector_inputs(
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )
        scores = self.model.model.candidate_selector(*selector_inputs)
        return greedy_select_path(candidate_ids, scores).reshape(-1), None
