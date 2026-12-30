# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Huginn graphs share weights, input buffers and per-layer KV pages."""

from dataclasses import dataclass, replace
from typing import cast

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from .aclgraph_utils import ModelAclGraphManager
from .spec_decode.loopmax.config import BLOCK_SIZE, MAX_DRAFT_TOKENS, is_loopmax, use_batch_invariant_verification


@dataclass(frozen=True, kw_only=True)
class HuginnDescriptor(BatchExecutionDescriptor):
    steps: int


class HuginnGraphManager(ModelAclGraphManager):
    cudagraph_mode: CUDAGraphMode
    _capture_descs: dict[CUDAGraphMode, list[BatchExecutionDescriptor]]

    def _init_candidates(self) -> None:
        super()._init_candidates()
        if self.cudagraph_mode != CUDAGraphMode.FULL:
            return
        # FULL normally uses token-keyed mixed graphs for every batch. Huginn
        # also needs its compact uniform decode and LoopMax verification graphs.
        prefill = self._capture_descs.pop(CUDAGraphMode.FULL, [])
        self.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        try:
            super()._init_candidates()
        finally:
            self.cudagraph_mode = CUDAGraphMode.FULL
        decode = self._capture_descs.get(CUDAGraphMode.FULL, [])
        if prefill or decode:
            self._capture_descs[CUDAGraphMode.FULL] = sorted(
                [*prefill, *decode], key=lambda desc: desc.num_tokens, reverse=True
            )

    @staticmethod
    def _is_full_prefill(desc: BatchExecutionDescriptor) -> bool:
        return desc.cg_mode == CUDAGraphMode.FULL and desc.uniform_token_count is None and desc.max_query_len is None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = self.vllm_config.model_config.hf_config
        self.default_steps = self.batch_steps = config.mean_recurrence
        self.batch_has_continuous = False
        spec = getattr(self.vllm_config, "speculative_config", None)
        self.loopmax = is_loopmax(spec)
        self.serial_loopmax = self.loopmax and not use_batch_invariant_verification()
        self.loopmax_graph_width = spec.num_speculative_tokens + 1 if spec is not None and self.loopmax else 0
        self.loopmax_padding_limit = (
            self.loopmax_graph_width if self.loopmax_graph_width > MAX_DRAFT_TOKENS + 1 else BLOCK_SIZE
        )
        self.variants: dict[tuple[int, BatchExecutionDescriptor], HuginnDescriptor] = {}
        shapes = self._capture_descs.get(CUDAGraphMode.FULL)
        if not shapes or self.cudagraph_mode not in (
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL,
        ):
            return
        depths = [self.default_steps] if self.loopmax else config.decode_graph_steps()
        for depth in depths:
            for shape in shapes:
                if self.cudagraph_mode == CUDAGraphMode.FULL and self._is_full_prefill(shape):
                    if depth != self.default_steps:
                        continue
                self.variants[depth, shape] = HuginnDescriptor(**vars(shape), steps=depth)
        # Include all variants in vLLM's graph memory estimate.
        self._capture_descs[CUDAGraphMode.FULL] = list(self.variants.values())
        token_sizes = sorted({shape.num_tokens for shape in shapes if not self._is_full_prefill(shape)})
        logger.info("Huginn decode ACLGraphs for steps %s and token sizes %s", depths, token_sizes)
        if self.cudagraph_mode == CUDAGraphMode.FULL:
            prefill_sizes = sorted({shape.num_tokens for shape in shapes if self._is_full_prefill(shape)})
            logger.info(
                "Huginn full prefill ACLGraphs for %d steps and token sizes %s", self.default_steps, prefill_sizes
            )

    def select_batch(self, req_ids):
        state = self.model_runner.model_state
        self.batch_has_continuous = not state.prompts.keys().isdisjoint(req_ids)
        if not self.variants and self.batch_has_continuous:
            # Only decode-only graphs have bounded, stable latent buffers.
            self.batch_steps = None
        else:
            self.batch_steps = state.batch_steps(req_ids)

    def capture(self, model, model_state, *args, **kwargs):
        if not self.variants:
            return super().capture(model, model_state, *args, **kwargs)
        original = self._capture_descs
        # vLLM samples only the largest graphs during memory profiling.
        # With variants enabled, __init__ replaces every FULL descriptor.
        descs = cast(list[HuginnDescriptor], original[CUDAGraphMode.FULL])
        if self.serial_loopmax:
            descs = [desc for desc in descs if desc.num_tokens == 1]
        descs = descs[: self._max_full_descs_to_capture]
        prefill = original.get(CUDAGraphMode.PIECEWISE, [])
        depths = list(dict.fromkeys(d.steps for d in descs))
        if prefill:
            # Capture the widest prefill graphs first, at the default depth.
            # The separate FULL decode variants still support other depths.
            depths = [self.default_steps, *(d for d in depths if d != self.default_steps)]
        try:
            for steps in depths:
                model_state.capture_steps = steps
                self._capture_descs = {}
                full: list[BatchExecutionDescriptor] = [d for d in descs if d.steps == steps]
                if full:
                    self._capture_descs[CUDAGraphMode.FULL] = full
                if prefill and steps == self.default_steps:
                    self._capture_descs[CUDAGraphMode.PIECEWISE] = prefill
                super().capture(model, model_state, *args, **kwargs)
        finally:
            model_state.capture_steps = None
            self._capture_descs = original

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        if self.serial_loopmax and num_tokens > num_reqs:
            # Multi-row target verification runs through native single-token
            # decode. Proposal graphs are captured and replayed separately.
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        desc = super().dispatch(
            num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
        )
        if self.cudagraph_mode == CUDAGraphMode.FULL and self._is_full_prefill(desc):
            if (
                max_query_len is None
                and self.batch_steps == self.default_steps
                and not self.batch_has_continuous
                and desc.num_tokens - num_tokens <= (num_tokens // 16 if self.loopmax else 0)
            ):
                variant = self.variants.get((self.default_steps, desc))
                if variant is not None and variant in self.graphs:
                    return variant
            desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        if desc.cg_mode == CUDAGraphMode.PIECEWISE:
            if (
                max_query_len is None
                and self.batch_steps == self.default_steps
                and not self.batch_has_continuous
                # Native Huginn has stochastic, shape-dependent initialization.
                # Keep its token count exact; batch-invariant LoopMax can pad
                # slightly without adding significant recurrent computation.
                and desc.num_tokens - num_tokens <= (num_tokens // 16 if self.loopmax else 0)
            ):
                return desc
            # Preserve the existing decode dispatch, including compact LoopMax
            # verification, and use eager for prefill with custom latent state
            # or recurrence depth.
            desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        if desc.cg_mode == CUDAGraphMode.NONE:
            if (
                self.loopmax
                and not self.serial_loopmax
                and num_reqs > 1
                and num_tokens > num_reqs
                and num_reqs <= self.vllm_config.scheduler_config.max_num_seqs
                and max_query_len is not None
                and 1 < max_query_len <= self.loopmax_graph_width
            ):
                # Mixed draft lengths still fit a full-width verification
                # graph. FIA updates request boundaries at replay, so only the
                # physical token capacity needs to match.
                candidate = min(
                    (
                        variant
                        for variant in self.variants.values()
                        if variant.num_reqs is not None
                        and not self._is_full_prefill(variant)
                        and variant.num_tokens == variant.num_reqs * self.loopmax_graph_width
                        and variant.num_tokens >= num_tokens
                        and variant.num_active_loras == num_active_loras
                        and variant.num_ubatches == num_ubatches
                        and variant.steps == self.batch_steps
                        and variant in self.graphs
                    ),
                    key=lambda variant: variant.num_tokens,
                    default=None,
                )
                if candidate is not None:
                    return candidate
            if (
                self.loopmax
                and not self.serial_loopmax
                and num_reqs == 1
                and 1 < num_tokens <= self.loopmax_padding_limit
                and max_query_len is not None
                and max_query_len <= self.loopmax_padding_limit
            ):
                # The base dispatch table keys uniform graphs by query
                # width. Keep the original target graph's BF16 arithmetic
                # even when the scheduler omits invalid draft slots.
                for candidate in self.variants.values():
                    if (
                        candidate.num_tokens == self.loopmax_graph_width
                        and not self._is_full_prefill(candidate)
                        and candidate.num_reqs == num_reqs
                        and candidate.num_active_loras == num_active_loras
                        and candidate.num_ubatches == num_ubatches
                        and candidate.steps == self.batch_steps
                        and candidate in self.graphs
                    ):
                        logger.info_once(
                            "Padding short Huginn LoopMax proposals to the %d-row target ACLGraph", candidate.num_tokens
                        )
                        return candidate
                if (
                    self.loopmax_graph_width > MAX_DRAFT_TOKENS + 1
                    and self.loopmax_graph_width <= self.vllm_config.scheduler_config.max_num_batched_tokens
                ):
                    # Use the same physical width for eager verification. Padding
                    # must not add scheduler-visible draft tokens or KV writes.
                    return replace(desc, num_tokens=self.loopmax_graph_width)
            return desc
        if not self.variants and self.batch_steps == self.default_steps:
            return desc
        variant = self.variants.get((self.batch_steps, desc))
        if variant is not None and variant in self.graphs:
            return variant
        # Mixed depths and uncaptured depths need the actual, unpadded batch.
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )

    def run_fullgraph(self, desc):
        if isinstance(desc, HuginnDescriptor):
            if self.cudagraph_mode == CUDAGraphMode.FULL and self._is_full_prefill(desc):
                logger.info_once("Replaying Huginn full prefill ACLGraph with %d rows", desc.num_tokens)
            elif self.loopmax:
                logger.info_once("Replaying Huginn LoopMax target ACLGraph with %d rows", desc.num_tokens)
            else:
                logger.info_once(
                    "Replaying Huginn decode ACLGraph with %d steps and %d tokens", desc.steps, desc.num_tokens
                )
        return super().run_fullgraph(desc)
