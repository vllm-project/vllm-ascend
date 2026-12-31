# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context

import vllm_ascend.models.glm54.qsmla as qsmla
from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadataBuilder,
    AscendSFAPCPDCPMetadataBuilder,
    sfa_softmax_lse,
)
from vllm_ascend.attention.indexer import (
    AscendHiSparseIndexerBackend,
    AscendHiSparseIndexerMetadataBuilder,
)
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadata, AscendHiSparseMetadataBuilder
from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, PreprocessType, merge_prefill_chunks
from vllm_ascend.device import hardware_profile
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.c8 import compact_c8_indices
from vllm_ascend.models.glm54 import catlass
from vllm_ascend.models.glm54.config import GLM54_MTP_TYPE, uses_catlass_producer
from vllm_ascend.models.glm54.indexer import Glm54IndexerBackend as Glm54IndexerBackend
from vllm_ascend.models.glm54.indexer import Glm54IndexerMetadataBuilder, uses_model_rope
from vllm_ascend.models.glm54.quantization import Glm54MXFP8KVProjection
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


def _bank_state(
    result: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # DCP has already normalized the main bank across ranks. Local SFA returns max and sum.
    if len(result) == 2:
        output, lse = result
    else:
        output, maximum, mass = result
        lse = sfa_softmax_lse(maximum, mass)
    valid = active & torch.isfinite(lse)
    return output.masked_fill(~valid.unsqueeze(-1), 0), lse.masked_fill(~valid, -torch.inf)


def _merge_banks(first, window, query_ends: torch.Tensor) -> torch.Tensor:
    # Mask rows outside the query offsets. Uniform PCP graphs extend offsets to
    # the capture width, so PCP restores only scheduled rows before sampling.
    rows = torch.arange(first[0].shape[0], device=first[0].device, dtype=query_ends.dtype)
    active = rows[:, None] < query_ends[-1]
    main, main_lse = _bank_state(first, active)
    local, local_lse = _bank_state(window, active)
    # At least one LSE must be finite for attention_update, including padding.
    both_empty = (main_lse == -torch.inf) & (local_lse == -torch.inf)
    main_lse = main_lse.masked_fill(both_empty, 0)
    merged, _, _ = merge_prefill_chunks(
        [main.flatten(0, 1).float(), local.flatten(0, 1).float()],
        [main_lse.flatten(), local_lse.flatten()],
        None,
        return_lse=False,
    )
    return merged.view_as(main).to(local.dtype)


def _sfa_indices(indices: torch.Tensor) -> torch.Tensor:
    padding = -indices.shape[-1] % SFA_QSFA_TILE_SIZE
    if padding:
        indices = F.pad(indices, (0, padding), value=-1)
    return indices.unsqueeze(1)


def _window_indices(positions, window_size):
    start = (positions + 1 - window_size).clamp_min(0)
    local = start[:, None] + torch.arange(window_size, device=positions.device, dtype=torch.int32)
    return local.masked_fill(local > positions[:, None], -1)


class _LoopIndices:
    """Keep only the current anchor's selection and the common window for one forward."""

    def __init__(self):
        self.key = None
        self.anchor = None
        self.selected = None

    def get(self, impl: "Glm54SFAImpl", metadata: AscendSFAMetadata, window_size: int):
        assert metadata.positions is not None
        count = metadata.num_actual_tokens
        key = (id(metadata.positions), count, window_size)
        if self.key != key:
            self.positions = positions = metadata.positions[:count].to(torch.int32)
            self.local = _sfa_indices(_window_indices(positions, window_size))
            self.key = key
            self.selected = None
        # Layers between two full indexers share the same retained Top-K buffer.
        if self.selected is None or self.anchor is not impl.topk_indices_buffer:
            self.selected = impl._history_indices(self.positions)
            self.anchor = impl.topk_indices_buffer
        return self.selected, self.local


_loop_indices: ContextVar[_LoopIndices | None] = ContextVar("glm54_loop_indices", default=None)


@contextmanager
def use_loop_indices():
    step = _LoopIndices()
    token = _loop_indices.set(step)
    try:
        yield step
    finally:
        _loop_indices.reset(token)


class _Glm54RoPEMixin:
    use_rope: bool
    vllm_config: VllmConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_rope = self.use_rope and not uses_model_rope(self.vllm_config)


class Glm54SFAMetadataBuilder(_Glm54RoPEMixin, AscendSFAMetadataBuilder):
    def _build(self, common_attn_metadata, draft_index=None):
        metadata = super()._build(common_attn_metadata, draft_index=draft_index)
        if metadata.pcp_partitioned and metadata.pcp_has_global_prefill:
            # Only GLM-5.4 QSMLA needs the per-step segment layout on both banks.
            layout = qsmla.pcp_window_layout(self.vllm_config, common_attn_metadata, metadata)
            setattr(metadata, qsmla.PCP_WINDOW_LAYOUT_ATTR, layout)
        return metadata


class Glm54SFADCPMetadataBuilder(_Glm54RoPEMixin, AscendSFADCPMetadataBuilder):
    """Use model-owned RoPE with the sharded main cache."""


class Glm54SFAPCPDCPMetadataBuilder(Glm54SFAMetadataBuilder, AscendSFAPCPDCPMetadataBuilder):
    """Validate the same PCP segments for the DCP history and the replicated window."""


class Glm54SFABackend(AscendSFABackend):
    @staticmethod
    def shared_plane_signature(spec):
        """Full and Loop groups share latent and RoPE planes, but own distinct block IDs."""
        if (
            not spec.contiguous_cache_components
            or spec.uses_packed_sfa_main_cache
            or spec.mla_cache_layout == "token_interleaved"
            or spec.kv_lora_rank is None
            or not spec.qk_rope_head_dim
            or spec.page_size_padded is not None
        ):
            return None
        return ("mla", spec.num_states, spec.num_kv_heads, spec.component_bytes, spec.dtype, spec.rope_dtype)

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def get_builder_cls(cls):
        builder = super().get_builder_cls()
        if builder is AscendSFAPCPDCPMetadataBuilder:
            return Glm54SFAPCPDCPMetadataBuilder
        if builder is AscendSFADCPMetadataBuilder:
            return Glm54SFADCPMetadataBuilder
        return Glm54SFAMetadataBuilder

    @classmethod
    def get_impl_cls(cls):
        impl = super().get_impl_cls()
        if impl is AscendSFADCPImpl:
            return Glm54SFADCPImpl
        if impl is not AscendSFAImpl:
            raise ValueError("GLM-5.4 requires SFA without KV offload")
        return Glm54SFAImpl


class _Glm54SFAMixin(AscendSFAImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hf_config = self.vllm_config.model_config.hf_config
        if hf_config.model_type == GLM54_MTP_TYPE and getattr(hf_config, "index_share_for_mtp_iteration", False):
            self.retain_loop_topk()
        scheme = self._get_layer_quant_method(self.kv_b_proj)
        if isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
            self.kv_b_proj.quant_method = Glm54MXFP8KVProjection(scheme)

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        super().process_weights_after_loading(act_dtype)
        if self.preprocess_type == PreprocessType.PROLOG_V3 and self._quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            from vllm_ascend.models.glm54.mla_prolog import wrap_mla_prolog

            self._prolog_v3_op = wrap_mla_prolog(self, self._prolog_v3_op)

    def retain_loop_topk(self) -> None:
        """Save this anchor's selection for the later passes sharing its buffer."""
        self.use_index_cache = True

    def _project_native_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.fused_qkv_a_proj is not None and self.q_a_layernorm is not None
        q_c, kv = self.fused_qkv_a_proj(hidden_states)[0].split(
            (self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim), dim=-1
        )
        return self.q_a_layernorm(q_c), kv


class Glm54SFAImpl(_Glm54SFAMixin):
    """The first pass owns the projections and the Top-K reused by later passes."""

    _qsfa_op: Callable | None = None
    _qsmla_csa_op: Callable | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = self.vllm_config
        if not uses_catlass_producer(config):
            return
        if (
            self.c8_cache_dtype != torch.float8_e4m3fn
            or config.parallel_config.decode_context_parallel_size != 1
            or self.num_heads not in (8, 64)
            or not config.model_config.enforce_eager
        ):
            raise ValueError("GLM-5.4 KV producer requires eager FP8 CATLASS with DCP=1 and 8 or 64 local heads")
        self._qsfa_op, self._qsmla_csa_op = catlass.resident_ops()

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        if self._qsfa_op is None:
            return super()._execute_sparse_flash_attention_process(
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
            )
        count = attn_metadata.num_actual_tokens
        out = catlass.resident_attention(
            self._qsfa_op,
            ql_nope[:count],
            q_pe[:count],
            kv_cache[0],
            attn_metadata.block_table if block_table is None else block_table,
            topk_indices[:count],
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            self.scale,
        )
        # PCP pads local inputs for collectives. Never expose those rows to paged attention.
        if count < ql_nope.shape[0]:
            out = F.pad(out, (0, 0, 0, 0, 0, ql_nope.shape[0] - count))
        return out

    def get_loop_topk(self, positions: torch.Tensor) -> torch.Tensor:
        """Read the retained selection without modifying the shared buffer."""
        selected = self._get_indexcache_topk_indices(positions.shape[0]).squeeze(1)
        selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
        # SFA stops at the first -1. Only saved Top-K can contain holes.
        return compact_c8_indices(selected.to(torch.int32))

    def _history_indices(self, positions: torch.Tensor) -> torch.Tensor:
        return _sfa_indices(self.get_loop_topk(positions))

    def _preprocess_window(
        self, hidden_states: torch.Tensor, cache: tuple[torch.Tensor, ...], metadata: AscendSFAMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = hidden_states.shape[0]
        assert metadata.cos is not None and metadata.sin is not None
        cos, sin = metadata.cos[:count], metadata.sin[:count]
        gather_kv = needs_pcp_kv_gather(metadata, self.is_pcp_decode_sharded)
        if self.preprocess_type == PreprocessType.PROLOG_V3:
            slots = metadata.pcp_prolog_local_slots if gather_kv else metadata.slot_mapping[:count]
            assert slots is not None
            _, q_latent, q_rope, _ = self._sfa_preprocess_prolog_v3(
                hidden_states, cache, cos, sin, slots, attn_metadata=metadata, use_indexer=False
            )
            if gather_kv:
                self._sync_pcp_kv_cache(cache, metadata)
            return q_latent, q_rope

        q_c, kv = self._project_native_qkv(hidden_states)
        slots = self._get_sfa_kv_slot_mapping(metadata) if gather_kv else metadata.slot_mapping[:count]
        kv_outputs = self.exec_kv(kv, cos, sin, cache, slots, metadata)
        q_latent, q_rope = self._q_proj_and_k_up_proj(q_c)
        q_rope = self.rope_single(q_rope, cos, sin)
        if self.uses_packed_sfa_main_cache:
            if callable(kv_outputs):
                kv_outputs = kv_outputs()
            k_rope, k_latent = kv_outputs[:2]
            scale = kv_outputs[2] if len(kv_outputs) == 3 else None
            self._store_packed_kv_cache(k_rope, k_latent, scale, cache, slots, metadata)
        return q_latent, q_rope

    def forward_window(
        self,
        hidden_states: torch.Tensor,
        window_cache: tuple[torch.Tensor, ...],
        window_metadata: AscendSFAMetadata,
        output: torch.Tensor,
        *,
        main_cache: tuple[torch.Tensor, ...],
        main_metadata: AscendSFAMetadata,
        window_size: int,
    ) -> torch.Tensor:
        count = main_metadata.num_actual_tokens
        gather_kv = needs_pcp_kv_gather(main_metadata, self.is_pcp_decode_sharded)
        rows = main_metadata.num_input_tokens if gather_kv else count
        if not rows:
            return output.zero_()
        q_latent, q_rope = self._preprocess_window(hidden_states[:rows], window_cache, window_metadata)
        self._prefetch_o_proj_in_preprocess()
        if gather_kv:
            # Empty PCP ranks still provide main history for this pass.
            self._on_kv_cache_written(main_cache, main_metadata)
        self._prefetch_o_proj_before_attention(main_metadata)
        if not count:
            latent = torch.zeros_like(q_latent)
        else:
            latent = self._attend_window(
                q_latent[:count], q_rope[:count], main_cache, window_cache, main_metadata, window_metadata, window_size
            )
            if rows > count:
                latent = F.pad(latent, (0, 0, 0, 0, 0, rows - count))
        self._finalize_o_proj(self._v_up_proj(latent), output[:rows])
        output[rows:].zero_()
        return output

    def _attend_window(self, q_latent, q_rope, main_cache, window_cache, main_metadata, window_metadata, window_size):
        if self._qsmla_csa_op is not None:
            if window_size != 128:
                raise ValueError("GLM-5.4 CATLASS CSA requires a 128-token window")
            return catlass.resident_attention(
                self._qsmla_csa_op,
                q_latent,
                q_rope,
                main_cache[0],
                main_metadata.block_table,
                self._get_indexcache_topk_indices(q_latent.shape[0]),
                main_metadata.cum_query_lens,
                main_metadata.seq_lens,
                self.scale,
                window=(window_cache[0], window_metadata.block_table),
            )
        indices = _loop_indices.get() or _LoopIndices()
        selected, local = indices.get(self, window_metadata, window_size)
        packed_query = None
        if self.uses_packed_sfa_main_cache:
            if main_cache[0].dtype == torch.int8:
                latent = qsmla.try_window(
                    self,
                    q_latent,
                    q_rope,
                    selected,
                    main_cache[0],
                    window_cache[0],
                    main_metadata,
                    window_metadata,
                    window_size,
                )
                if latent is not None:
                    return latent
            packed_query = torch.cat((q_latent, q_rope), dim=-1)

        first = self._attend_history(q_latent, q_rope, main_cache, main_metadata, selected, packed_query)
        window = self._attend_bank(q_latent, q_rope, window_cache, window_metadata, local, packed_query)
        return _merge_banks(first, window, window_metadata.cum_query_lens)

    def _attend_history(self, q_latent, q_rope, cache, metadata, selected, packed_query):
        return self._attend_bank(q_latent, q_rope, cache, metadata, selected, packed_query)

    def _attend_bank(self, q_latent, q_rope, cache, metadata, indices, packed_query):
        return DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_latent,
            q_rope,
            cache,
            indices,
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
            sparse_mode=0,
            return_lse=True,
            packed_query=packed_query,
        )


class Glm54SFADCPImpl(AscendSFADCPImpl, Glm54SFAImpl):
    """Only the main cache is sharded. Reuse local window attention and merge it exactly once."""

    def _history_indices(self, positions: torch.Tensor) -> torch.Tensor:
        # The DCP backend remaps the original global Top-K to each rank.
        return self._get_indexcache_topk_indices(positions.shape[0])

    def _attend_history(self, q_latent, q_rope, cache, metadata, selected, packed_query):
        return self._execute_sparse_flash_attention_process(
            q_latent,
            q_rope,
            cache,
            selected,
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
            return_lse=True,
        )


class Glm54HiSparseIndexerMetadataBuilder(Glm54IndexerMetadataBuilder, AscendHiSparseIndexerMetadataBuilder):
    pass


class Glm54HiSparseIndexerBackend(Glm54IndexerBackend, AscendHiSparseIndexerBackend):
    def _build_cache_spec(self, source, vllm_config):
        spec = super()._build_cache_spec(source, vllm_config)
        # Four MX scale bytes occupy the same space as a single FP32 scale.
        return replace(spec, cache_sparse_li_c8=True) if self.enable_sparse_li_mxfp8 else spec

    def write_cache(
        self,
        k_li: torch.Tensor,
        k_li_scale: torch.Tensor | None,
        slot_mapping: torch.Tensor,
        cache_scatter_indices: torch.Tensor | None = None,
    ) -> None:
        if not self.enable_sparse_li_mxfp8:
            return super().write_cache(k_li, k_li_scale, slot_mapping, cache_scatter_indices)
        if k_li_scale is None:
            raise ValueError("HiSparse MXFP8 Indexer requires scales")

        # MXFP8 uses the HiSparse page layout with four E8M0 bytes per key.
        from vllm_ascend.hisparse.binding import write_hisparse_indexer_c8

        key, scale = self.k_cache.kv_cache
        write_hisparse_indexer_c8(key, scale, k_li, k_li_scale, slot_mapping.reshape(-1))

    @staticmethod
    def get_builder_cls():
        return Glm54HiSparseIndexerMetadataBuilder


class Glm54HiSparseMetadataBuilder(_Glm54RoPEMixin, AscendHiSparseMetadataBuilder):
    pass


class Glm54HiSparseSFABackend(Glm54SFABackend):
    @staticmethod
    def get_builder_cls():
        return Glm54HiSparseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Glm54HiSparseImpl


class Glm54HiSparseImpl(_Glm54SFAMixin, AscendHiSparseImpl):
    has_kv_reuse_cache = False
    _loop_decode_kv: tuple[torch.Tensor, torch.Tensor, bool] | None = None
    _int8_qsmla_op: Callable | None = None
    _qsfa_op: Callable | None = None
    _qsfa_gather: catlass.QSFAGather | None = None
    _qsmla_csa_op: Callable | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.c8_cache_dtype == torch.int8:
            self.hisparse_cache.runtime._ascend_logical_page_support = qsmla.supports_logical_pages
            return
        if self.c8_cache_dtype != torch.float8_e4m3fn or self.num_heads not in (8, 64):
            return
        if not hardware_profile.get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
            return
        self._qsfa_op = catlass.load_op("quant_sparse_flash_attention")
        self._qsmla_csa_op = catlass.load_op("mixed_quant_sparse_flash_mla")
        if self.index_group_index == 0 and self.ascend_hisparse_cache_handle is not None:
            gather = catlass.load_op("mixed_qsfa_gather")
            if gather is not None:
                self.ascend_hisparse_cache_handle.enable_gather_plan()
                self._qsfa_gather = catlass.QSFAGather(gather)

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        self._loop_decode_kv = None
        self._int8_qsmla_op = qsmla.decode_op(self, attn_metadata)
        if (
            (self._int8_qsmla_op is not None or self._qsfa_op is not None or self._qsfa_gather is not None)
            and attn_metadata is not None
            and self.index_group_index == 0
            and attn_metadata.c8_overlap
            and (self._qsfa_gather is None or attn_metadata.num_prefills)
        ):
            # Paged kernels need a completed refill. Only FP8 Gather can consume the leader's plan.
            attn_metadata = copy(attn_metadata)
            attn_metadata.c8_overlap = False
        return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)

    def _attention_physical(
        self,
        query,
        query_rope,
        packed_cache,
        physical_topk,
        *,
        indices_are_mapped=False,
        lengths=None,
        overlap_inputs=None,
    ):
        # Only C8 decode supplies lengths. Staged prefill can follow in the same batch.
        if self.has_kv_reuse_cache and lengths is not None:
            # The resolver owns the shared rows. Keep Loop1's selection stable until Loop2.
            retained = physical_topk.clone() if self._int8_qsmla_op is not None else physical_topk
            self._loop_decode_kv = (packed_cache, retained, indices_are_mapped)
        if self._int8_qsmla_op is not None and lengths is not None and overlap_inputs is None:
            selection = (packed_cache, physical_topk, indices_are_mapped)
            result = qsmla.try_decode(self._int8_qsmla_op, query, query_rope, selection, self.scale)
            if result is not None:
                return result
        if overlap_inputs is not None and self._qsfa_gather is not None and indices_are_mapped:
            plan, host = overlap_inputs
            result = self._qsfa_gather(query, query_rope, packed_cache, physical_topk, plan, host, self.scale)
            if result is not None:
                return result
            overlap_inputs = catlass.native_plan(plan, physical_topk.shape[1]), host
        # Followers have already waited for their own refill. A pending leader plan
        # must go to native overlap if the fused kernel cannot consume it.
        if (
            self._qsfa_op is not None
            and lengths is not None
            and (overlap_inputs is None or self.index_group_index != 0)
        ):
            result = catlass.try_qsfa(
                self._qsfa_op, query, query_rope, packed_cache, physical_topk, indices_are_mapped, self.scale
            )
            if result is not None:
                return result
        return super()._attention_physical(
            query,
            query_rope,
            packed_cache,
            physical_topk,
            indices_are_mapped=indices_are_mapped,
            lengths=lengths,
            overlap_inputs=overlap_inputs,
        )

    def _run_paged_prefill(
        self, query, query_rope, logical_topk, metadata, query_ends, key_lengths, kv_cache, block_table
    ):
        if self._qsfa_op is not None and query_rope is not None:
            count = metadata.num_actual_tokens - metadata.num_decode_tokens
            result = catlass.try_qsfa_prefill(
                self._qsfa_op,
                query[:count],
                query_rope[:count],
                kv_cache[0],
                block_table,
                logical_topk[:count],
                metadata,
                self.scale,
            )
            if result is not None:
                return result
        return super()._run_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths, kv_cache, block_table
        )

    def _stage_prefill_pages(self, metadata):
        host = self.hisparse_cache.runtime.host_cache
        host = host.view(-1, metadata.prefill.host_staging_plan.block_size, host.shape[-1])
        return self.index_group.stage_prefill_rows(self.index_group_index, host, metadata)

    def _stage_prefill_topk(self, logical, metadata):
        staged, staged_table, req_ids = self._stage_prefill_pages(metadata)
        nonnegative = logical.clamp_min(0)
        block_ids = nonnegative.to(torch.int64) // metadata.block_size
        # Masked padding can have a negative request ID after subtracting
        # the decode count. Use a safe table row before restoring the -1 mask.
        request_tables = staged_table[req_ids[: logical.shape[0]].clamp_min(0).to(torch.int64)]
        physical = torch.gather(request_tables, 1, block_ids) * metadata.block_size
        physical = physical + nonnegative % metadata.block_size
        return staged, physical.masked_fill(logical < 0, -1).to(torch.int32)

    def forward_window(
        self,
        hidden_states: torch.Tensor,
        window_cache: tuple[torch.Tensor, ...],
        window_metadata: AscendSFAMetadata,
        output: torch.Tensor,
        *,
        main_metadata: AscendHiSparseMetadata,
        slots: torch.Tensor,
        attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Project and write only the local window. Main owns the HiSparse swap state."""
        count = window_metadata.num_actual_tokens
        assert main_metadata.cos is not None and main_metadata.sin is not None
        cos, sin = main_metadata.cos[:count], main_metadata.sin[:count]
        # Bypass the HiSparse Main write target. Loop2 owns SWA slots and reuses Loop1's Top-K.
        if self.preprocess_type == PreprocessType.PROLOG_V3:
            _, q_latent, q_rope, _ = AscendSFAImpl._sfa_preprocess_prolog_v3(
                self,
                hidden_states[:count],
                window_cache,
                cos,
                sin,
                slots,
                attn_metadata=window_metadata,
                use_indexer=False,
            )
        else:
            q_c, kv = self._project_native_qkv(hidden_states[:count])
            _, _, _, payload = self._native_c8_kv(kv, cos, sin, window_cache, slots, window_metadata)
            valid = None
            if getattr(main_metadata, "hisparse_for_capture", False):
                assert main_metadata.query_start_loc is not None
                valid = main_metadata.query_start_loc[-1:]
            cache_ops.scatter_packed_kv(
                payload, payload[:, :0], window_cache[0].squeeze(2).view(torch.uint8), slots, valid
            )
            q_latent, q_rope = self._q_proj_and_k_up_proj(q_c)
            q_rope = self.rope_single(q_rope, cos, sin)
        self._prefetch_o_proj_in_preprocess()
        self._prefetch_o_proj_before_attention(main_metadata)
        indices = self._get_indexcache_topk_indices(count).squeeze(1)
        result = attend(q_latent, q_rope, indices)
        self._finalize_o_proj(self._v_up_proj(result), output[:count])
        output[count:].zero_()
        return output


class LoopAttentionImpl:
    """Bind the physical attention layer to an independent window cache."""

    def __init__(self, source: AscendMLAAttention, window: int):
        if not isinstance(source.impl, Glm54SFAImpl):
            raise ValueError("GLM-5.4 requires the Ascend SFA loop implementation")
        self.source = source
        self.window = window

    # Core checks each registered layer. The source SFA implementation runs
    # both attention banks, even when the window's KV pages are replicated.
    @property
    def dcp_world_size(self) -> int:
        return self.source.impl.dcp_world_size

    @property
    def need_to_return_lse_for_decode(self) -> bool:
        return self.source.impl.need_to_return_lse_for_decode

    @property
    def supports_mtp_with_cp_non_trivial_interleave_size(self) -> bool:
        return self.source.impl.supports_mtp_with_cp_non_trivial_interleave_size

    def forward(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendSFAMetadata | None,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if attn_metadata is None or (
            not attn_metadata.pcp_partitioned
            and (attn_metadata.num_actual_tokens == 0 or attn_metadata.cum_query_lens.numel() == 0)
        ):
            return output.zero_()
        from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector

        # Window attention bypasses the layer transfer hooks in AscendSFAImpl._forward_impl.
        wait_for_kv_layer_from_connector(layer_name)
        result = self._forward_window(hidden_states, kv_cache, attn_metadata, output)
        maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
        return result

    def _forward_window(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendSFAMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        main = metadata[self.source.layer_name]
        impl = self.source.impl
        with impl._o_proj_batch(main):
            return impl.forward_window(
                hidden_states,
                kv_cache,
                attn_metadata,
                output,
                main_cache=self.source.kv_cache,
                main_metadata=main,
                window_size=self.window,
            )
