# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from typing import Any, cast

import numpy as np
import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
from vllm_ascend.attention.flashmla import FlashMLAMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import prepare_dflash_inputs_triton
from vllm_ascend.utils import lmhead_tp_max_num_logits, vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory, build_attn_metadata_wrapper
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.pcp_utils import prepare_replicated_draft_profile_inputs


@contextmanager
def draft_metadata_request_count(speculator: Any, num_reqs: int) -> Iterator[None]:
    """Share the live request count and FIA lengths across builds within one proposal."""
    previous_count = getattr(speculator, "_draft_metadata_num_reqs", None)
    previous_lengths = getattr(speculator, "_proposal_host_lengths", None)
    speculator._draft_metadata_num_reqs = num_reqs
    speculator._proposal_host_lengths = {}
    try:
        yield
    finally:
        speculator._draft_metadata_num_reqs = previous_count
        speculator._proposal_host_lengths = previous_lengths


def prepare_draft_fia_lengths(
    speculator: Any, num_reqs: int, num_reqs_padded: int, *, window_step: int | None = None
) -> tuple[torch.Tensor, list[int] | None]:
    """Prepare rejection-adjusted KV lengths and, for a capped window, the valid Q prefix."""
    cache = getattr(speculator, "_proposal_host_lengths", None)
    key = (num_reqs, num_reqs_padded, window_step)
    if cache is not None and key in cache:
        return cache[key]

    kv_lens = torch.zeros(num_reqs_padded, dtype=torch.int32, device="cpu")
    live = kv_lens[:num_reqs]
    valid_queries = None
    if window_step is None:
        live.copy_(speculator.input_buffers.seq_lens[:num_reqs])
    else:
        # The clipped KV length alone cannot distinguish live query rows from padding.
        stride = speculator.num_speculative_steps
        live.copy_(speculator.sample_pos[: num_reqs * stride : stride])
        live.add_(window_step - 1)
        valid_queries = [max(0, window_step - max(0, end - speculator.max_model_len)) for end in live.tolist()]
        live.clamp_(max=speculator.max_model_len)

    result = kv_lens, valid_queries
    if cache is not None:
        cache[key] = result
    return result


def detect_draft_attn_architecture(
    attn_groups: Any, *, inspect_mla_builders: bool = True
) -> tuple[str | None, bool, bool]:
    """Return the draft architecture and whether all MLA groups use FlashMLA or the A3 sink."""
    backend = _get_graph_update_backend(attn_groups)
    if issubclass(backend, AscendMLABackend):
        if not inspect_mla_builders:
            return "MLA", False, False
        builders = [
            group.get_metadata_builder(0)
            for groups in attn_groups
            for group in groups
            if issubclass(group.backend, AscendMLABackend)
        ]
        use_a3 = all(getattr(builder, "use_a3_mla_sink", False) for builder in builders)
        use_flashmla = all(
            getattr(builder, "flashmla_state", None) is not None and not getattr(builder, "use_a3_mla_sink", False)
            for builder in builders
        )
        return "MLA", bool(builders) and use_flashmla, bool(builders) and use_a3
    if issubclass(backend, AscendAttentionBackend):
        return "GQA", False, False
    return None, False, False


def install_ascend_dflash_input_preparation() -> None:
    # DFlash and DSpark share the input-preparation symbol in the upstream module.
    if vllm_version_is("0.34.0"):
        dflash_speculator.prepare_dflash_inputs = prepare_dflash_inputs_triton
    else:
        dflash_speculator.prepare_dflash_inputs = _prepare_dflash_inputs_with_block_stride


def _prepare_dflash_inputs_with_block_stride(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    input_temperature: torch.Tensor,
    input_seeds: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    block_stride: int,
    *args: Any,
    **kwargs: Any,
) -> None:
    # Upstream main passes block_stride between block_size and cp_rank.
    prepare_dflash_inputs_triton(
        input_buffers,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        input_temperature,
        input_seeds,
        block_table,
        block_size,
        *args,
        block_stride=block_stride,
        **kwargs,
    )


@contextmanager
def _override_dflash_graph_query_lens(decode_query_lens: Mapping[int, int]) -> Iterator[None]:
    """Supply multi-width decode_query_lens to upstream init_cudagraph_manager."""
    original_cls = dflash_speculator.DFlashCudaGraphManager

    def _factory(
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens_arg: Mapping[int, int] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        kwargs["decode_query_lens"] = decode_query_lens
        return original_cls(vllm_config, device, cudagraph_mode, *args, **kwargs)

    dflash_speculator.DFlashCudaGraphManager = _factory  # type: ignore[assignment]
    try:
        yield
    finally:
        dflash_speculator.DFlashCudaGraphManager = original_cls


class DynamicDraftWidthMixin:
    """Narrow parallel draft passes to the scheduled runtime K under dynamic SD.

    Scoping the active step/query width around upstream ``propose()`` keeps
    ``prepare_dflash_inputs``, ACLGraph dispatch, attention metadata, and
    draft sampling aligned without duplicating the upstream proposal loop.
    """

    _supports_dynamic_k_narrowing: bool = True
    num_speculative_steps: int
    num_query_per_req: int
    max_num_reqs: int
    device: torch.device
    sample_col: torch.Tensor
    draft_tokens: torch.Tensor
    draft_token_confidence_probs: torch.Tensor | None
    speculative_config: Any

    def _init_dynamic_draft_width(self) -> None:
        if not hasattr(self, "num_speculative_steps") or not hasattr(self, "num_query_per_req"):
            return
        max_steps = self.num_speculative_steps
        self._max_speculative_steps = max_steps
        self._max_num_query_per_req = self.num_query_per_req
        self._query_len_offset = self._max_num_query_per_req - max_steps
        self._full_draft_tokens = self.draft_tokens
        self._full_draft_token_confidence_probs: torch.Tensor | None = getattr(
            self, "draft_token_confidence_probs", None
        )
        self._draft_block_steps: tuple[int, ...] = self._collect_dynamic_draft_steps()
        self._sample_cols: dict[int, torch.Tensor] = {max_steps: self.sample_col}
        for k in self._draft_block_steps:
            if k not in self._sample_cols:
                self._sample_cols[k] = torch.arange(k, dtype=torch.int32, device=self.device).repeat(self.max_num_reqs)

    def _collect_dynamic_draft_steps(self) -> tuple[int, ...]:
        max_steps = self._max_speculative_steps
        if (
            not self._supports_dynamic_k_narrowing
            or getattr(self, "dp_size", 1) > 1
            or getattr(self, "context_kv_only", False)
        ):
            return (max_steps,)
        speculative_config = getattr(self, "speculative_config", None)
        uses_dynamic = getattr(speculative_config, "uses_dynamic_speculative_decoding", None)
        if speculative_config is None or not callable(uses_dynamic) or not uses_dynamic():
            return (max_steps,)
        dense_schedule = build_dynamic_sd_schedule_lookup(
            speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_num_reqs,
            vllm_num_speculative_tokens=max_steps,
        )
        positive_steps = sorted({int(k) for k in dense_schedule[1:] if 0 < int(k) <= max_steps})
        return tuple(positive_steps) if positive_steps else (max_steps,)

    def _query_len_for_steps(self, num_steps: int) -> int:
        offset = int(getattr(self, "_query_len_offset", self.num_query_per_req - self.num_speculative_steps))
        return num_steps + offset

    def _can_narrow_draft_block(self) -> bool:
        steps = getattr(self, "_draft_block_steps", None)
        if (
            not steps
            or not self._supports_dynamic_k_narrowing
            or getattr(self, "dp_size", 1) > 1
            or getattr(self, "context_kv_only", False)
        ):
            return False
        max_steps = int(getattr(self, "_max_speculative_steps", self.num_speculative_steps))
        return any(k < max_steps for k in steps)

    def _draft_decode_query_lens(self) -> dict[int, int]:
        max_steps = int(getattr(self, "_max_speculative_steps", self.num_speculative_steps))
        max_query_len = self._query_len_for_steps(max_steps)
        if not self._can_narrow_draft_block():
            return {max_query_len: self.max_num_reqs}
        dense_schedule = build_dynamic_sd_schedule_lookup(
            self.speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_num_reqs,
            vllm_num_speculative_tokens=max_steps,
        )
        # Ascending batch size so each active query width keeps its widest batch.
        query_lens = {
            self._query_len_for_steps(int(k)): batch_size
            for batch_size, k in enumerate(dense_schedule)
            if batch_size > 0 and 0 < int(k) <= max_steps
        }
        return query_lens or {max_query_len: self.max_num_reqs}

    def _resolve_draft_steps(
        self,
        num_speculative_tokens: int | None,
        *,
        dummy_run: bool = False,
        is_profile: bool = False,
    ) -> int | None:
        max_steps: int | None = getattr(self, "_max_speculative_steps", getattr(self, "num_speculative_steps", None))
        if (
            max_steps is None
            or dummy_run
            or is_profile
            or num_speculative_tokens is None
            or isinstance(num_speculative_tokens, bool)
            or not self._can_narrow_draft_block()
        ):
            return max_steps
        sample_cols = getattr(self, "_sample_cols", None)
        if sample_cols is not None and num_speculative_tokens in sample_cols:
            return num_speculative_tokens
        return max_steps

    @contextmanager
    def _draft_block_width(self, num_steps: int | None) -> Iterator[None]:
        current_steps: int | None = getattr(self, "num_speculative_steps", None)
        max_steps: int | None = getattr(self, "_max_speculative_steps", current_steps)
        if num_steps is None or max_steps is None or num_steps == current_steps or not self._can_narrow_draft_block():
            yield
            return
        if num_steps <= 0 or num_steps > max_steps or num_steps not in self._sample_cols:
            raise ValueError(f"Unsupported dynamic draft width {num_steps} (expected in {self._draft_block_steps}).")
        prev_steps = self.num_speculative_steps
        prev_query = self.num_query_per_req
        prev_col = self.sample_col
        prev_tokens = self.draft_tokens
        prev_conf = getattr(self, "draft_token_confidence_probs", None)
        acceptance_estimator = getattr(self, "acceptance_estimator", None)
        prev_est_steps = (
            getattr(acceptance_estimator, "num_speculative_steps", None) if acceptance_estimator is not None else None
        )
        draft_watermarker = getattr(self, "draft_watermarker", None)
        prev_wm_steps = (
            getattr(draft_watermarker, "num_speculative_steps", None) if draft_watermarker is not None else None
        )
        self.num_speculative_steps = num_steps
        self.num_query_per_req = self._query_len_for_steps(num_steps)
        self.sample_col = self._sample_cols[num_steps]
        self.draft_tokens = self._full_draft_tokens[:, :num_steps]
        if self._full_draft_token_confidence_probs is not None:
            self.draft_token_confidence_probs = self._full_draft_token_confidence_probs[:, :num_steps]
        if acceptance_estimator is not None and prev_est_steps is not None:
            acceptance_estimator.num_speculative_steps = num_steps
        if draft_watermarker is not None and prev_wm_steps is not None:
            draft_watermarker.num_speculative_steps = num_steps
        try:
            yield
        finally:
            self.num_speculative_steps = prev_steps
            self.num_query_per_req = prev_query
            self.sample_col = prev_col
            self.draft_tokens = prev_tokens
            if self._full_draft_token_confidence_probs is not None:
                self.draft_token_confidence_probs = prev_conf
            if acceptance_estimator is not None and prev_est_steps is not None:
                acceptance_estimator.num_speculative_steps = prev_est_steps
            if draft_watermarker is not None and prev_wm_steps is not None:
                draft_watermarker.num_speculative_steps = prev_wm_steps

    @contextmanager
    def _draft_block_width_for_query_len(self, query_len: int) -> Iterator[None]:
        offset = int(getattr(self, "_query_len_offset", self.num_query_per_req - self.num_speculative_steps))
        with self._draft_block_width(query_len - offset):
            yield

    def _finalize_narrowed_draft_outputs(
        self,
        draft_tokens: torch.Tensor,
        num_draft_steps: int | None,
    ) -> torch.Tensor:
        max_steps = getattr(self, "_max_speculative_steps", getattr(self, "num_speculative_steps", None))
        if (
            num_draft_steps is not None
            and max_steps is not None
            and num_draft_steps < max_steps
            and draft_tokens.shape[-1] == num_draft_steps
        ):
            num_reqs = draft_tokens.shape[0]
            full_conf = getattr(self, "_full_draft_token_confidence_probs", None)
            if full_conf is not None:
                # Match AdaptiveVerificationManager's unpredicted-slot fallback (1.0) so
                # record_confidences() never publishes stale or NaN trailing columns that
                # a later wider step reads when computing the verification budget.
                full_conf[:num_reqs, num_draft_steps:].fill_(1.0)
            return self._full_draft_tokens[:num_reqs]
        return draft_tokens

    def _lmhead_tp_max_num_logits(self) -> int:
        # Keep LM-head TP collective capacity fixed at the maximum configured K.
        max_steps = int(getattr(self, "_max_speculative_steps", self.num_speculative_steps))
        return lmhead_tp_max_num_logits(self.max_num_reqs, max_steps + 1)


class AscendDFlashSpeculator(DynamicDraftWidthMixin, LmheadTPDraftSamplingMixin, DFlashSpeculator):
    use_a3_mla_sink: bool = False
    _windowed_fia_layers: tuple[str, ...] = ()
    _windowed_flashmla_builders: tuple[FlashMLAMetadataBuilder, ...] = ()

    def supports_batch_sharded_draft_logits(self) -> bool:
        # NPU draft-logits kernels index the cache by request state.
        return False

    @draft_config_context()
    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # QuaRot targets require draft weights to be aligned after sharing
        # target layers, using the target Ascend configuration.
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        return model

    def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
        assert self.input_batch is not None
        num_reqs = getattr(self, "_draft_metadata_num_reqs", None)
        if num_reqs is None:
            num_reqs = self.input_batch.num_reqs
        assert 0 <= num_reqs <= num_reqs_padded, "draft requests exceed graph capacity"
        num_tokens_padded = num_reqs_padded * self.num_query_per_req
        # Core delegates the uniform build to the same _build_attn_metadata hook used in eager mode.
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=num_tokens_padded, num_reqs=num_reqs_padded
        )
        attn_metadata = super()._build_uniform_attn_metadata(
            num_reqs=num_reqs,
            batch_desc=batch_desc,
            num_query_per_req=self.num_query_per_req,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=self._group_causal,
        )
        return [attn_metadata]

    def _build_uniform_attn_metadata(self, batch_desc: BatchExecutionDescriptor, *args, **kwargs):
        # The FULL graph manager refreshes the captured A3 schedule exactly once.
        if self.use_a3_mla_sink and batch_desc.cg_mode == CUDAGraphMode.FULL:
            return None
        return super()._build_uniform_attn_metadata(batch_desc, *args, **kwargs)

    def _build_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        query_start_loc_np: np.ndarray,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Build Ascend draft metadata through the upstream attention hook.

        Eager propose() reaches the builder through this hook with only
        ``build_attn_metadata_wrapper()`` outside, so the FIA factory
        context must live here; ``build_draft_attn_metadatas`` alone only
        covers FULL-graph replay. FIA needs rejection-adjusted host lengths.
        A windowed FlashMLA group consumes the device KV lengths directly
        and needs the valid Q prefix when a proposal hits the model limit.
        """
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        # The draft forward may process padded inputs outside FULL graphs, but
        # attention only consumes the tokens owned by real requests there.
        num_tokens = batch_desc.num_tokens if batch_desc.cg_mode == CUDAGraphMode.FULL else int(query_start_loc_np[-1])
        use_fia = self.attn_architecture == "MLA" and not (self.use_flashmla or self.use_a3_mla_sink)
        use_band = self.attn_architecture == "MLA" and bool(self._windowed_flashmla_builders)
        valid_queries = None
        seq_lens_cpu = None
        with build_attn_metadata_wrapper(), ExitStack() as stack:
            if use_fia:
                capped_fia = self._windowed_fia_layers and self.draft_max_seq_len == self.max_model_len
                seq_lens_cpu, valid_queries = prepare_draft_fia_lengths(
                    self, num_reqs, num_reqs_padded, window_step=step if capped_fia else None
                )
            if use_band and self.draft_max_seq_len == self.max_model_len:
                # Both DFlash sampling layouts store first Q position + 1 in the first sample slot.
                stride = self.num_speculative_steps
                first_positions = self.sample_pos[: num_reqs * stride : stride] - 1
                for builder in self._windowed_flashmla_builders:
                    stack.enter_context(builder.limit_query_positions(first_positions, self.max_model_len))
            if use_fia or use_band:
                stack.enter_context(
                    build_attn_metadata_factory(
                        self.input_buffers.positions,
                        num_tokens,
                        is_prefilling=self.draft_is_prefilling[:num_reqs_padded],
                        seq_lens_cpu=seq_lens_cpu,
                        attn_state=AscendAttentionState.ChunkedPrefill,
                        parallel_config=self.attn_vllm_config.parallel_config,
                    )
                )
            attn_metadata = super()._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=query_start_loc_np,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=step,
                causal=causal,
                dcp_local_seq_lens=dcp_local_seq_lens,
            )
        if batch_desc.cg_mode == CUDAGraphMode.FULL and attn_metadata is not None and not self.use_a3_mla_sink:
            # FULL replay uses the captured padded Q, so FIA needs cumulative
            # query lengths through every padded request slot. This covers
            # FIA-backed GQA and MLA drafts alike, as in DSpark.
            self._update_draft_attn_metadata(attn_metadata, num_reqs_padded)
        if use_fia and attn_metadata and valid_queries is not None and any(count < step for count in valid_queries):
            self._split_window_query_padding(attn_metadata, valid_queries)
        return attn_metadata

    def _split_window_query_padding(self, attn_metadata, valid_queries: list[int]) -> None:
        """Give FIA the valid query prefix and a separate zero-KV sequence for its padding."""
        # TODO: Remove this split and _windowed_fia_layers once FIA device tiling
        # right-aligns the causal window to the valid Q prefix at max_model_len,
        # including fixed-width padded queries during FULL graph replay.
        width = self.num_query_per_req
        by_group = {}
        for name in self._windowed_fia_layers:
            metadata = attn_metadata[name]
            group = id(metadata)
            if group not in by_group:
                decode = metadata.decode
                query_ends, kv_lens, rows = [], [], []
                for req, end in enumerate(decode.actual_seq_lengths_q):
                    count = valid_queries[req] if req < len(valid_queries) else 0
                    if 0 < count < width:
                        query_ends.append(end - width + count)
                        kv_lens.append(decode.seq_lens_list[req])
                        rows.append(req)
                    query_ends.append(end)
                    kv_lens.append(decode.seq_lens_list[req] if count == width else 0)
                    rows.append(req if count == width else 0)
                # Layers in one attention group share metadata. Leave any other
                # consumer of that metadata on its original request layout.
                split = replace(
                    decode, actual_seq_lengths_q=query_ends, seq_lens_list=kv_lens, block_table=decode.block_table[rows]
                )
                by_group[group] = replace(metadata, decode=split)
            attn_metadata[name] = by_group[group]

    def _update_draft_attn_metadata(self, attn_metadata, num_reqs_padded):
        """Rebuild ``actual_seq_lengths_q`` from the padded request count,
        mirroring Eagle's ``_update_decode_attn_metadata``.

        Upstream ``Speculator._build_draft_attn_metadata`` clamps
        ``query_start_loc`` at the real ``num_reqs`` to keep the cumulative
        series non-decreasing, so when a batch is padded to a capture size
        (``num_reqs_padded > num_reqs``) the cumulative query lengths stop at
        ``num_reqs * num_query_per_req`` instead of ``num_tokens_padded``. The
        Ascend FIA operator requires, in TND layout, that the last element of
        ``actual_seq_lengths_q`` equals the query token count of the graph
        being replayed; otherwise tiling fails with
        ``queryT != last element of actualSequenceLengthQ``.
        """
        query_lens_list = [(i + 1) * self.num_query_per_req for i in range(num_reqs_padded)]
        for layer_name, metadata in attn_metadata.items():
            decode_metadata = getattr(metadata, "decode", None)
            if decode_metadata is not None:
                decode_metadata.actual_seq_lengths_q = query_lens_list
            else:
                metadata.actual_seq_lengths_q = query_lens_list
            # Backend subclasses can use different metadata contracts (e.g.
            # device-length CANN FlashAttn). Restrict KV trimming to FIA itself.
            if self.attn_backends[layer_name] is not AscendAttentionBackend:
                continue
            # The builder may append a synthetic request for the padded Q tail.
            # Uniform Q already covers that tail, so discard its extra KV row.
            metadata.seq_lens_list = metadata.seq_lens_list[:num_reqs_padded]
            metadata.seq_lens = metadata.seq_lens[:num_reqs_padded]
            metadata.seq_lens_cpu = metadata.seq_lens_cpu[:num_reqs_padded]
            if metadata.block_tables is not None:
                metadata.block_tables = metadata.block_tables[:num_reqs_padded]

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self._init_dynamic_draft_width()
        self._lmhead_tp_validate_draft_sampling()

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if self.speculative_config.enforce_eager:
            cudagraph_mode = CUDAGraphMode.NONE
        if self._can_narrow_draft_block():
            with _override_dflash_graph_query_lens(self._draft_decode_query_lens()):
                super().init_cudagraph_manager(cudagraph_mode)
        else:
            super().init_cudagraph_manager(cudagraph_mode)
        # The Ascend graph manager is patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # It needs this speculator to update full-graph params, so set it here.
        self.query_cudagraph_manager.speculator = self
        self.query_cudagraph_manager.update_stream = self.update_stream

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        assert kernel_block_sizes is not None or vllm_version_is("0.34.0"), (
            "kernel_block_sizes is required by vLLM main"
        )
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            **({} if vllm_version_is("0.34.0") else {"kernel_block_sizes": kernel_block_sizes}),
        )
        self._context_slot_mappings = torch.zeros(
            len(self.draft_kv_cache_group_ids),
            self.max_num_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        # npu needs attn_backends to update full graph params in run_fullgraph.
        attn_backends: dict[str, type[AttentionBackend]] = {}
        get_layer_names = getattr(self.model, "get_draft_kv_cache_layer_names", None)
        get_causal = getattr(self.model, "get_draft_attn_causal", None)
        # Causality belongs to the model layer even when several layers share a KV group.
        draft_causal = dict(zip(get_layer_names(), get_causal())) if get_layer_names and get_causal else {}
        windowed_fia_layers: list[str] = []
        windowed_flashmla_layers: set[str] = set()
        active_layer_names = self.draft_attn_layer_names
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            layer_names = kv_cache_group_spec.layer_names
            if active_layer_names is not None:
                layer_names = list(active_layer_names.intersection(layer_names))

            layer_type = cast(type[Any], AttentionLayerBase)
            attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)

            for layer_name in layer_names:
                layer = attn_layers[layer_name]
                attn_backends[layer_name] = layer.get_attn_backend()
                impl = getattr(layer, "impl", None)
                if layer_name not in draft_causal or not isinstance(impl, AscendMLAImpl) or impl.sliding_window is None:
                    continue
                if not draft_causal[layer_name]:
                    raise ValueError(f"Windowed MLA draft layers must be causal (layer {layer_name}).")
                if isinstance(impl, AscendMlaDCPImpl):
                    raise ValueError(f"Windowed MLA draft layer {layer_name} cannot use decode context parallelism.")
                if impl.use_flashmla or getattr(impl, "use_a3_mla_sink", False):
                    windowed_flashmla_layers.add(layer_name)
                else:
                    windowed_fia_layers.append(layer_name)

        self.attn_backends = attn_backends
        self._windowed_fia_layers = tuple(windowed_fia_layers)
        # vLLM main skips draft metadata builders on context-KV-only prefill.
        inspect_mla_builders = vllm_version_is("0.34.0") or not self.context_kv_only
        self._windowed_flashmla_builders = ()
        if inspect_mla_builders:
            self._windowed_flashmla_builders = tuple(
                group.get_metadata_builder(0).flashmla_state
                for groups in self.attn_groups
                for group in groups
                if not windowed_flashmla_layers.isdisjoint(group.layer_names)
            )
        install_ascend_dflash_input_preparation()
        self.attn_architecture, self.use_flashmla, self.use_a3_mla_sink = detect_draft_attn_architecture(
            self.attn_groups, inspect_mla_builders=inspect_mla_builders
        )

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
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        sync_state = dp_sync_state
        if self.pcp_manager is not None:
            # The target's DP sync describes PCP-local requests. The replicated
            # draft consumes the restored global batch and must negotiate its
            # own capacity, including on idle/profile steps.
            sync_state = None
        if dummy_run and skip_attn_for_dummy_run:
            # Profiling runs the draft with its own query token count, which
            # can differ from the target batch. Let forward_context coordinate
            # the actual draft counts instead of reusing the target DP state.
            # TODO: Drop the sync_state reset once main2main includes upstream vLLM
            # #54856 (facd9a74a1), which resets the profiling DP counts.
            sync_state = None
            input_batch, last_hidden_states, aux_hidden_states = prepare_replicated_draft_profile_inputs(
                input_batch, last_hidden_states, aux_hidden_states, self.input_buffers
            )
        self.input_batch = input_batch
        # Upstream trims DP dummy draft requests before selecting its graph,
        # while input_batch still describes the padded target batch. Replay
        # metadata must use the same count without mutating the target batch.
        num_draft_reqs = input_batch.num_reqs
        if dummy_run and sync_state is not None:
            num_draft_reqs = min(num_draft_reqs, sync_state.num_reqs)
        num_draft_steps = self._resolve_draft_steps(
            num_speculative_tokens,
            dummy_run=dummy_run,
            is_profile=is_profile,
        )
        with (
            self._draft_block_width(num_draft_steps),
            draft_metadata_request_count(self, num_draft_reqs),
            build_attn_metadata_wrapper(),
        ):
            draft_tokens = super().propose(
                input_batch,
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
                sync_state,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        return self._finalize_narrowed_draft_outputs(draft_tokens, num_draft_steps)
