# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.logger import logger
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_draft_load_config, process_weights_after_loading
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.common.dfly_speculator import DFlyProposeInputs, HYV4DFlyQueryModel, HYV4DFlySpeculator
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype, set_default_torch_dtype
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.models.hy_v4_flash.dfly import (
    CHECKPOINT_PREFIX,
    MODEL_PREFIX,
    FlashDFlyDraft,
)
from vllm_ascend.models.hy_v4_flash.dfly21 import Fuse012DFlyDraft, LocalHeadInputs
from vllm_ascend.models.hy_v4_flash.dfly_config import FUSE012
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, requires_draft_vocab_dp_sync
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin

from .aclgraph import DFlyAclGraphManager
from .target_reuse import AscendDFlyTargetReuse


def _get_draft_quant_config(config: VllmConfig):
    """Load checkpoint quantization metadata before mapping the draft namespace."""
    model = config.model_config
    if model.quantization == "fp8" and getattr(model.hf_text_config, "mtp_fusion", None) == FUSE012:
        # The A3 checkpoint pairs an FP8 target with the original BF16 draft.
        # The draft loader checks tensor storage against the unquantized model.
        return None
    quant = VllmConfig.get_quantization_config(config.model_config, config.load_config)
    if quant is not None:
        overrides = {
            f"{CHECKPOINT_PREFIX}{i}.": f"{MODEL_PREFIX}.layers.{i}."
            for i in range(config.model_config.hf_text_config.num_hidden_layers)
        }
        overrides[CHECKPOINT_PREFIX] = f"{MODEL_PREFIX}."
        quant.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=overrides))
        quant.packed_modules_mapping = FlashDFlyDraft.packed_modules_mapping.copy()
    return quant


class AscendFlashDFlySpeculator(LmheadTPDraftSamplingMixin, HYV4DFlySpeculator):
    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        # Upstream __init__ hard-codes CUDA KV dtype/connector validation,
        # rejecting Ascend's `fp8` name. Both variants reuse upstream query
        # preparation and sampling with their own query width and correction.
        DraftModelSpeculator.__init__(self, vllm_config, device)
        if not vllm_version_is("0.36.0"):
            self.use_logit_correction = False
        draft_dtype = self.speculative_config.kv_cache_dtype
        if draft_dtype is not None:
            target_dtype = vllm_config.cache_config.cache_dtype
            model = vllm_config.model_config
            if kv_cache_dtype_str_to_dtype(draft_dtype, model) != kv_cache_dtype_str_to_dtype(target_dtype, model):
                raise ValueError(
                    f"HY4 DFly shares the target KV cache ({target_dtype}), but the draft requested {draft_dtype}. "
                    "Omit speculative_config.kv_cache_dtype to inherit the target dtype."
                )
        self._lmhead_tp_validate_draft_sampling()
        draft_config = self.draft_model_config.hf_text_config
        self.draft_cls = Fuse012DFlyDraft if getattr(draft_config, "mtp_fusion", None) == FUSE012 else FlashDFlyDraft
        self.sample_from_anchor = bool(getattr(draft_config, "sample_from_anchor", self.draft_cls.sample_from_anchor))
        self.num_query_per_req = self.draft_cls.query_width_for(self.num_speculative_steps, self.sample_from_anchor)
        self.offsets = torch.arange(self.num_query_per_req, device=device)
        self._step_cols = self.offsets[: self.num_speculative_steps].to(torch.int32)
        self.cudagraph_manager: CudaGraphManager | None = None
        self._draft_vllm_config = copy(vllm_config)
        self._draft_vllm_config.model_config = self.draft_model_config
        self._draft_vllm_config.parallel_config = copy(self.speculative_config.draft_parallel_config)
        self._draft_vllm_config.parallel_config.enable_expert_parallel = False
        self._draft_vllm_config.parallel_config.is_moe_model = False
        self._init_query_buffers()
        # Bound during load_draft_model, before proposals and graph capture.
        self.reuse: AscendDFlyTargetReuse
        self._storage_validated = False
        self._real_num_reqs: int | None = None
        self._target_attn_metadata: dict[str, Any] | None = None
        self.query_model: HYV4DFlyQueryModel | None = None

    def _init_query_buffers(self) -> None:
        self.query_capacity = min(self.max_num_reqs, self.max_num_tokens // self.num_query_per_req)
        self._dp_batch: InputBatch | None = None
        self.target_hidden_states = torch.zeros(
            (self.query_capacity, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.active_requests = torch.zeros(self.query_capacity, dtype=torch.bool, device=self.device)
        self.source_rows = torch.zeros(self.query_capacity, dtype=torch.long, device=self.device)
        self.anchors = torch.zeros_like(self.source_rows)
        self.mrope_positions = None

    def load_draft_model(self, target_model, target_attn_layer_names):
        config = copy(self._draft_vllm_config)
        config.load_config = get_draft_load_config(config)
        # The target loader has already mapped checkpoint prefixes into the
        # language-model wrapper. Resolve the draft's exclusions from HF again.
        config.quant_config = _get_draft_quant_config(config)

        if config.load_config.load_format not in ("auto", "safetensors", "fastsafetensors"):
            raise ValueError("DFly draft loading requires safetensors")
        loader = DefaultModelLoader(config.load_config)
        with set_current_vllm_config(config), set_default_torch_dtype(self.dtype):
            with torch.device(self.device):
                draft = self.draft_cls(config)
            loader.load_weights(draft, self.draft_model_config)
            process_weights_after_loading(draft, self.draft_model_config, self.device)
        self._draft_vllm_config = config
        self.reuse = AscendDFlyTargetReuse(target_model, draft, self.max_num_tokens, self.query_capacity, self.device)
        self.target = self.reuse.target
        if not vllm_version_is("0.36.0"):
            self.use_logit_correction = getattr(draft, "logit_correction", None) is not None
        draft.bind_lm_head(self.target.lm_head)
        # Preserve the legacy draft's projection policy without installing one for fuse012.
        hook = draft.logits_processor.projection_hook
        processor = self.target.logits_processor
        if (
            hook is not None
            and isinstance(processor, AscendLogitsProcessor)
            and processor.projection_hook is None
            and getattr(self.target.lm_head, "projection_hook", None) is None
        ):
            processor.projection_hook = hook
        confidence = None
        if self.enable_adaptive_verification and getattr(draft, "confidence_head", None) is not None:
            self.use_acceptance_estimator = False
            confidence = self.draft_token_confidence_probs
        self.query_model = draft.create_query_model(self.target, self.draft_tokens, self._sample_step, confidence)
        logger.info(
            "HYV4 Flash DFly loaded %d layers (FFN width %d), proposing %d tokens per step.",
            len(draft.layers),
            draft.ffn_width,
            self.num_speculative_steps,
        )
        return draft

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes=None,
    ):
        self.model_state = model_state
        self.reuse.bind_block_tables(kv_cache_config, block_tables)
        self._storage_validated = False
        if self.requires_dp_vocab_sync():
            # Upstream dispatches on InputBatch.num_reqs. Reserve a draft-only
            # batch for ranks with fewer requests than the shared vocabulary group.
            self._dp_batch = InputBatch.make_dummy(self.query_capacity, self.query_capacity, self.input_buffers)
            self._dp_batch.seq_lens_cpu_upper_bound.fill_(self.max_model_len)
        rope = getattr(model_state, "rope_state", None)
        if rope is not None:
            if rope.num_dims <= 0 or rope.prefill_delta.gpu.ndim != 1:
                raise ValueError("HYV4 DFly requires a one-dimensional per-request RoPE delta")
            self.mrope_positions = torch.zeros(
                (rope.num_dims, self.max_num_tokens), dtype=torch.long, device=self.device
            )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if not cudagraph_mode.has_full_cudagraphs() or self.speculative_config.enforce_eager:
            return
        if self.dp_size > 1 and not DFlyAclGraphManager.supports_dp_graph(self):
            logger.warning_once(
                "HYV4 DFly DP ACLGraph requires a local TP1 draft; keeping eager drafting for this layout."
            )
            return
        compilation = self.vllm_config.compilation_config
        width = self.num_query_per_req
        max_reqs = self.query_capacity
        graph_batches = sorted(
            {size for size in compilation.decode_cudagraph_capture_request_sizes or () if 0 < size <= max_reqs}
        )
        if not graph_batches:
            return
        self.cudagraph_manager = DFlyAclGraphManager(
            self._draft_vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {width: max_reqs},
            self,
            decode_request_sizes=graph_batches,
        )
        if self.dp_size > 1:
            logger.info(
                "HYV4 DFly DP ACLGraph enabled for %d replicas; capture request sizes: %s.",
                self.dp_size,
                graph_batches,
            )

    def requires_dp_vocab_sync(self) -> bool:
        return self.dp_size > 1 and requires_draft_vocab_dp_sync(self.target.model.embed_tokens, self.target.lm_head)

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        self.reuse.validate_storage()

        def create_forward_fn(desc):
            batch = desc.num_tokens // self.num_query_per_req
            # Follow upstream HYV4 DFly: prepare an all-padding query and its
            # attention state OUTSIDE the graph. Only the query model is captured.
            self._prepare_query(None, 0, batch)
            metadata, slots = self._query_attention_state(desc, None)
            return lambda mode: self._run_query_model(desc.num_tokens, metadata, slots, mode)

        manager.capture(create_forward_fn)

    def _prepare_query(
        self, inputs: DFlyProposeInputs | None, num_reqs: int, padded_batch: int, write_slots: bool = False
    ) -> None:
        # C8 draft queries have no writable target KV slots. The reuse adapter
        # builds C8/Top-K metadata after upstream has filled accepted query rows.
        if self._real_num_reqs is not None:
            num_reqs = min(num_reqs, self._real_num_reqs)
        if not num_reqs or inputs is None:
            inputs = self._dummy_propose_inputs()
        super()._prepare_query(inputs, num_reqs, padded_batch, write_slots=False)
        self.reuse.build_metadata(
            self.input_buffers.positions,
            self._target_attn_metadata,
            self.active_requests,
            self.source_rows,
            self.anchors,
            num_reqs,
            padded_batch,
        )

    def _query_attention_state(self, desc, seq_lens_cpu_upper_bound):
        return self.reuse.metadata, None

    def _profile_query_model(self, batch: int) -> None:
        if batch == 0:
            return
        query_model = self.query_model
        assert query_model is not None
        positions = self.offsets.repeat(batch)
        if self.vllm_config.model_config.uses_mrope:
            positions = positions.expand(self.vllm_config.model_config.mrope_num_dims, -1)
        token_ids = positions[0] if positions.ndim == 2 else positions
        # Exercise fusion, correction and sampling before target KV is bound.
        # Padding rows never write real request state or draft logits.
        self.idx_mapping[:batch].fill_(-1)
        with self._lmhead_pad_size_context(pad_size=batch):
            query_model(
                input_ids=token_ids,
                positions=positions,
                target_hidden=self.target_hidden_states[:batch],
                active=self.active_requests[:batch].zero_(),
            )

    def _run_query_model(self, count, metadata, slots, cg_mode):
        with (
            self._lmhead_pad_size_context(pad_size=count // self.num_query_per_req),
            self.model.use_attention_metadata(metadata),
        ):
            # The per-layer adapter consumes metadata through its context.
            super()._run_query_model(count, None, None, cg_mode)

    if vllm_version_is("0.36.0"):

        def _sample_step(self, step: int, hidden: torch.Tensor | LocalHeadInputs) -> torch.Tensor:
            # The release lane's DFly speculator calls compute_logits directly and
            # bypasses DraftModelSpeculator.sample_draft, which skips the LM-head TP
            # row padding in LmheadTPDraftSamplingMixin.
            batch = hidden.hidden.shape[0] if isinstance(hidden, LocalHeadInputs) else hidden.shape[0]
            pos = self.anchors[:batch] + step
            return self.sample_draft(
                hidden,
                pos,
                self.idx_mapping[:batch],
                self.temperature,
                self.seeds,
                self._step_cols[step],
                self.draft_logits,
            )

    else:

        def _sample_step(  # type: ignore[misc]
            self,
            step: int,
            sample_in: torch.Tensor | LocalHeadInputs,
            *,
            slot_hidden: torch.Tensor | None = None,
            lc_low: torch.Tensor | None = None,
            logits_as_input: bool = False,
        ) -> torch.Tensor:
            del slot_hidden, lc_low
            batch = sample_in.hidden.shape[0] if isinstance(sample_in, LocalHeadInputs) else sample_in.shape[0]
            pos = self.anchors[:batch] + step
            return self.sample_draft(
                sample_in,
                pos,
                self.idx_mapping[:batch],
                self.temperature,
                self.seeds,
                self._step_cols[step],
                self.draft_logits,
                logits_as_input=logits_as_input,
            )

    @contextmanager
    def _proposal_context(
        self, batch: InputBatch, local_reqs: int, num_reqs: int, attn_metadata: dict[str, Any]
    ) -> Iterator[InputBatch]:
        draft = batch if batch.num_reqs == num_reqs else self._dp_batch
        assert draft is not None
        if draft is not batch:
            draft.num_reqs = num_reqs
            # Only live rows need the three target views read by DFlyProposeInputs.
            if local_reqs:
                draft.query_start_loc = batch.query_start_loc
                draft.positions = batch.positions
                draft.idx_mapping = batch.idx_mapping

        previous = self._real_num_reqs, self._target_attn_metadata
        self._real_num_reqs, self._target_attn_metadata = local_reqs, attn_metadata
        try:
            yield draft
        finally:
            self._real_num_reqs, self._target_attn_metadata = previous
            if draft is not batch and local_reqs:
                draft.query_start_loc = self.input_buffers.query_start_loc
                draft.positions = self.input_buffers.positions
                draft.idx_mapping = self.idx_mapping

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
        result = self.draft_tokens[:num_reqs]
        shared_vocab = self.requires_dp_vocab_sync()
        if dummy_run and is_profile:
            self._profile_query_model(self.query_capacity if shared_vocab else min(num_reqs, self.query_capacity))
            return result.fill_(-1)

        local_reqs = 0 if dummy_run or num_speculative_tokens == 0 else num_reqs
        if shared_vocab:
            # Local warmup can return rank-local counts in a DPSyncState.
            if dp_sync_state is None or should_skip_dp_coordination():
                if dummy_run:
                    return result.fill_(-1)
                raise RuntimeError("DFly with shared vocabulary requires DP coordination during inference")
            if dp_sync_state.skip_drafts:
                return result.fill_(-1)
            # Every rank runs the shared bucket. _prepare_query masks local K=0
            # and idle ranks before the upstream query model reads their inputs.
            num_reqs = dp_sync_state.num_reqs
            dummy_run, num_speculative_tokens = False, None
        elif not local_reqs:
            return result.fill_(-1)

        with self._proposal_context(input_batch, local_reqs, num_reqs, attn_metadata) as draft_batch:
            super().propose(
                draft_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=False,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        if not local_reqs:
            result.fill_(-1)
        return result
