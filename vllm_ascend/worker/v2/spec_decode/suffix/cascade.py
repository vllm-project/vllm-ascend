# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend MRV2 suffix -> draft-model cascade speculator.

Reuses upstream ``vllm.v1.worker.gpu.spec_decode.suffix.cascade.SuffixCascadeSpeculator``
directly when available (vllm-project/vllm#76995). When running against an
upstream vLLM build that predates #76995, falls back to an upstream-aligned
implementation backed by the NPU Triton launch adapters in
``vllm_ascend.ops.triton.spec_decode.suffix_cascade``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.ops.triton.spec_decode.suffix_cascade import (
    launch_suffix_cascade_dense_logits,
    launch_suffix_cascade_merge,
    launch_suffix_cascade_sparse_logits,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.attn_utils import AttentionGroup
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator
    from vllm.v1.worker.gpu.states import RequestState

try:
    from vllm.v1.worker.gpu.spec_decode.suffix.cascade import (
        SuffixCascadeSpeculator as _BaseSuffixCascadeSpeculator,
    )

    _HAS_UPSTREAM_CASCADE = True
except ImportError:
    _HAS_UPSTREAM_CASCADE = False

    class _BaseSuffixCascadeSpeculator(DraftModelSpeculator):  # type: ignore[no-redef]
        """Upstream-aligned fallback for vLLM builds predating vllm#76995."""

        def __init__(
            self,
            vllm_config: VllmConfig,
            device: torch.device,
            req_states: RequestState,
            neural: DraftModelSpeculator,
            suffix: SuffixSpeculator,
        ) -> None:
            spec = vllm_config.speculative_config
            assert spec is not None
            self.vllm_config = vllm_config
            self.speculative_config = spec
            self.device = device
            self.req_states = req_states
            self.neural = neural
            self.suffix = suffix
            self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
            self.num_speculative_steps: int = spec.num_speculative_tokens
            self.neural_steps: int = neural.num_speculative_steps
            self.min_match: int = int(getattr(spec, "suffix_cascade_min_match", 0))
            self.min_valid: int = int(getattr(spec, "suffix_cascade_min_valid", 4))
            self.enable_adaptive_verification: bool = bool(
                getattr(neural, "enable_adaptive_verification", False) and suffix.enable_adaptive_verification
            )
            self.supports_mm_inputs: bool = bool(getattr(neural, "supports_mm_inputs", False))

            self.draft_tokens = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.int64,
                device=device,
            )
            self.used_suffix = torch.zeros(
                self.max_num_reqs,
                dtype=torch.int8,
                device=device,
            )
            self.draft_token_confidence_probs = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.float32,
                device=device,
            )
            self.draft_logits: DraftLogitsCache | None = None
            self._prev_suffix_tok: torch.Tensor | None = None
            self._attach_draft_logits()

        def _attach_draft_logits(self) -> None:
            self.draft_logits = self.neural.draft_logits
            if self.draft_logits is None:
                self._prev_suffix_tok = None
                return
            dtype, fill = self.neural.draft_logits_spec(self.neural.vllm_config)
            if self.draft_logits.values.shape[1] < self.num_speculative_steps:
                sharded = self.draft_logits.row_mapping is not None
                wide_cache = DraftLogitsCache(
                    self.max_num_reqs,
                    self.num_speculative_steps,
                    self.neural.vocab_size,
                    dtype=dtype,
                    fill=fill,
                    device=self.device,
                    sharded=sharded,
                )
                self.neural.draft_logits = wide_cache
                self.draft_logits = wide_cache
            num_rows = self.draft_logits.values.shape[0]
            init_state = -1 if fill == -float("inf") else -2
            self._prev_suffix_tok = torch.full(
                (num_rows, self.num_speculative_steps),
                init_state,
                dtype=torch.int64,
                device=self.device,
            )

        def __getattr__(self, name: str) -> Any:
            if name == "neural":
                raise AttributeError(name)
            return getattr(self.neural, name)

        @property
        def pcp_manager(self) -> Any:
            return self.neural.pcp_manager

        @pcp_manager.setter
        def pcp_manager(self, value: Any) -> None:
            self.neural.pcp_manager = value

        def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
            self.suffix.add_request(req_index, new_req_data)
            self.neural.add_request(req_index, new_req_data)

        def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
            self.suffix.on_requests_finished(finished_req_ids)
            self.neural.on_requests_finished(finished_req_ids)

        def reset_state(self) -> None:
            self.suffix.reset_state()
            self.neural.reset_state()

        def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
            self.suffix.init_cudagraph_manager(cudagraph_mode)
            self.neural.init_cudagraph_manager(cudagraph_mode)

        def capture(self) -> None:
            self.suffix.capture()
            self.neural.capture()

        def load_model(self, target_model: torch.nn.Module) -> None:
            want_wide_logits = (
                getattr(self.neural, "use_draft_logits", False)
                and self.num_speculative_steps > self.neural_steps
                and hasattr(self.neural, "_init_draft_logits")
            )
            if want_wide_logits:
                orig_init = self.neural._init_draft_logits

                def _init_wide_draft_logits(tm: torch.nn.Module) -> None:
                    self.neural.num_speculative_steps = self.num_speculative_steps
                    try:
                        orig_init(tm)
                    finally:
                        self.neural.num_speculative_steps = self.neural_steps

                self.neural._init_draft_logits = _init_wide_draft_logits  # type: ignore[method-assign]
            try:
                self.neural.load_model(target_model)
            finally:
                if want_wide_logits:
                    self.neural.__dict__.pop("_init_draft_logits", None)
            self.supports_mm_inputs = self.neural.supports_mm_inputs
            self._attach_draft_logits()

        def load_draft_model(
            self,
            target_model: torch.nn.Module,
            target_attn_layer_names: set[str],
        ) -> torch.nn.Module:
            return self.neural.load_draft_model(target_model, target_attn_layer_names)

        def free_unused_weights(self, target_model: torch.nn.Module) -> None:
            self.neural.free_unused_weights(target_model)

        def set_eplb_state(self, eplb_state: Any) -> None:
            self.neural.set_eplb_state(eplb_state)

        def supports_batch_sharded_draft_logits(self) -> bool:
            return self.neural.supports_batch_sharded_draft_logits()

        def set_attn(
            self,
            model_state: Any,
            kv_cache_config: Any,
            block_tables: Any,
            target_input_buffers: Any,
            target_attn_groups: list[list[AttentionGroup]],
            kernel_block_sizes: list[int],
        ) -> None:
            self.neural.set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes=kernel_block_sizes,
            )

        def update_max_model_len(self, max_model_len: int) -> None:
            self.neural.update_max_model_len(max_model_len)
            self.suffix.max_model_len = max_model_len

        def prepare_propose(
            self,
            input_batch: InputBatch,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            sampler: Sampler,
        ) -> None:
            self.neural.prepare_propose(input_batch, num_sampled, num_rejected, sampler)

        def prepare_watermarking(self, watermarker: Any, idx_mapping: torch.Tensor) -> None:
            self.neural.prepare_watermarking(watermarker, idx_mapping)

        def shutdown(self) -> None:
            self.neural.shutdown()

        def _sync_draft_logits(
            self,
            num_reqs: int,
            idx_mapping: torch.Tensor,
            drafts: torch.Tensor,
            eff_k_neural: int,
        ) -> None:
            assert self.draft_logits is not None
            assert self._prev_suffix_tok is not None
            vals = self.draft_logits.values
            cand_sampler = getattr(self.neural, "candidate_sampler", None)
            if cand_sampler is not None and hasattr(cand_sampler, "cached_candidate_ids"):
                top_k = int(cand_sampler.top_k)
                launch_suffix_cascade_sparse_logits(
                    vals,
                    vals.stride(0),
                    vals.stride(1),
                    vals.shape[2],
                    self.draft_logits.row_mapping,
                    idx_mapping,
                    self.used_suffix,
                    drafts,
                    drafts.stride(0),
                    self._prev_suffix_tok,
                    cand_sampler.cached_candidate_ids,
                    eff_k_neural,
                    HAS_SPARSE_CAND=True,
                    TOP_K=top_k,
                    BLOCK_K=max(2, triton.next_power_of_2(top_k)),
                    W=self.num_speculative_steps,
                    K_NEURAL=self.neural_steps,
                    num_warps=1,
                )
            else:
                launch_suffix_cascade_dense_logits(
                    vals,
                    vals.stride(0),
                    vals.stride(1),
                    vals.shape[2],
                    self.draft_logits.row_mapping,
                    idx_mapping,
                    self.used_suffix,
                    drafts,
                    drafts.stride(0),
                    self._prev_suffix_tok,
                    eff_k_neural,
                    W=self.num_speculative_steps,
                    K_NEURAL=self.neural_steps,
                    BLOCK_V=1024,
                    num_warps=4,
                )

        @torch.inference_mode()
        def propose(
            self,
            input_batch: InputBatch,
            attn_metadata: dict[str, Any],
            slot_mappings: dict[str, torch.Tensor],
            last_hidden_states: torch.Tensor,
            aux_hidden_states: list[torch.Tensor] | None,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            last_sampled: torch.Tensor,
            next_prefill_tokens: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            dp_sync_state: DPSyncState | None = None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
            is_profile: bool = False,
            num_speculative_tokens: int | None = None,
        ) -> torch.Tensor:
            num_reqs = input_batch.num_reqs
            if dummy_run:
                self.neural.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings,
                    last_hidden_states=last_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    last_sampled=last_sampled,
                    next_prefill_tokens=next_prefill_tokens,
                    temperature=temperature,
                    seeds=seeds,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=num_speculative_tokens,
                )
                return self.draft_tokens[:num_reqs]

            if num_speculative_tokens == 0:
                self.neural.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings,
                    last_hidden_states=last_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    last_sampled=last_sampled,
                    next_prefill_tokens=next_prefill_tokens,
                    temperature=temperature,
                    seeds=seeds,
                    dp_sync_state=dp_sync_state,
                    dummy_run=False,
                    skip_attn_for_dummy_run=False,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=0,
                )
                return self.draft_tokens[:num_reqs]

            neural_tokens = (
                min(num_speculative_tokens, self.neural_steps)
                if num_speculative_tokens is not None
                else self.neural_steps
            )
            neural_drafts = self.neural.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=False,
                skip_attn_for_dummy_run=False,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=neural_tokens,
            )
            suffix_drafts = self.suffix.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=False,
                skip_attn_for_dummy_run=False,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

            neural_conf = getattr(self.neural, "draft_token_confidence_probs", None)
            adaptive = self.enable_adaptive_verification and neural_conf is not None
            est = getattr(self.neural, "acceptance_estimator", None)
            neural_valid = getattr(est, "valid", None) if (adaptive and est is not None) else None
            has_neural_valid = neural_valid is not None
            eff_k_neural = min(neural_tokens, int(neural_drafts.shape[1]))
            out = self.draft_tokens[:num_reqs]
            w_po2 = max(2, triton.next_power_of_2(self.num_speculative_steps))
            launch_suffix_cascade_merge(
                suffix_drafts,
                suffix_drafts.stride(0),
                self.suffix.num_valid,
                self.suffix.match_len,
                neural_drafts,
                neural_drafts.stride(0),
                last_sampled.view(-1),
                input_batch.idx_mapping,
                num_sampled,
                out,
                out.stride(0),
                self.used_suffix,
                self.suffix.draft_token_confidence_probs if adaptive else out,
                neural_conf if adaptive else out,
                self.draft_token_confidence_probs if adaptive else out,
                self.suffix.last_bucket if adaptive else self.used_suffix,
                neural_valid if has_neural_valid else self.used_suffix,
                neural_valid.stride(0) if has_neural_valid else 0,
                eff_k_neural,
                min_match=self.min_match,
                min_valid=self.min_valid,
                W=self.num_speculative_steps,
                K_NEURAL=self.neural_steps,
                W_PO2=w_po2,
                ADAPTIVE=adaptive,
                HAS_NEURAL_VALID=has_neural_valid,
                num_warps=2,
            )

            if self.draft_logits is not None:
                self._sync_draft_logits(num_reqs, input_batch.idx_mapping, out, eff_k_neural)

            return out


class AscendSuffixCascadeSpeculator(_BaseSuffixCascadeSpeculator):
    """Ascend MRV2 wrapper over upstream ``SuffixCascadeSpeculator``.

    Adds Ascend-specific wiring that upstream does not own:
    - Propagating ``update_stream`` assignments from ``NPUModelRunner`` down to
      the inner Ascend neural speculator's ACL graph managers.
    - Guarding empty batches (`num_reqs == 0`) so Ascend never launches a
      Triton kernel with `coreDim=0`.
    """

    @property
    def update_stream(self) -> Any:
        return getattr(self.neural, "update_stream", None)

    @update_stream.setter
    def update_stream(self, value: Any) -> None:
        self.neural.update_stream = value

    @torch.inference_mode()
    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        input_batch = kwargs.get("input_batch", args[0] if args else None)
        if input_batch is not None and input_batch.num_reqs == 0 and not kwargs.get("dummy_run", False):
            return self.draft_tokens[:0]
        return super().propose(*args, **kwargs)
