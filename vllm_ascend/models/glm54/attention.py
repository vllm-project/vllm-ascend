# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadataBuilder,
    AscendSFAPCPDCPMetadataBuilder,
    sfa_softmax_lse,
)
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, PreprocessType, merge_prefill_chunks
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.c8 import compact_c8_indices
from vllm_ascend.models.glm54.config import GLM54_MTP_TYPE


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
    # Graph replay can leave both the output and the statistics of padded rows unwritten.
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


def _uses_model_rope(vllm_config):
    return "mrope_section" in (vllm_config.model_config.hf_text_config.rope_parameters or {})


class Glm54IndexerMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.use_rope = self.use_rope and not _uses_model_rope(vllm_config)


class Glm54IndexerBackend(AscendSFAIndexerBackend):
    supports_unified_kv_cache = True

    def __init__(self, vllm_indexer, qk_rope_head_dim):
        super().__init__(vllm_indexer, qk_rope_head_dim)
        self.is_rope_neox_style = False
        self.use_torch_npu_lightning_indexer = True

    def _resolve_cache_quantization(self, vllm_config: VllmConfig) -> tuple[bool, bool]:
        if vllm_config.model_config.hf_config.model_type != GLM54_MTP_TYPE:
            return super()._resolve_cache_quantization(vllm_config)
        # The target's expanded layer IDs cannot identify the physical predictor.
        return AscendConfig.resolve_sparse_li_cache(
            vllm_config.quant_config, self.k_cache.prefix, vllm_config.attention_config.indexer_kv_dtype
        )

    @classmethod
    def supports_fused_cache_store(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls():
        return Glm54IndexerMetadataBuilder


class Glm54SFAMetadataBuilder(AscendSFAMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, **kwargs)
        self.use_rope = self.use_rope and not _uses_model_rope(vllm_config)


class Glm54SFADCPMetadataBuilder(Glm54SFAMetadataBuilder, AscendSFADCPMetadataBuilder):
    """Use model-owned RoPE with the sharded main cache."""


class Glm54SFAPCPDCPMetadataBuilder(Glm54SFAMetadataBuilder, AscendSFAPCPDCPMetadataBuilder):
    """Use model-owned RoPE with combined prefill and decode sharding."""


class Glm54SFABackend(AscendSFABackend):
    supports_unified_kv_cache = True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)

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


class Glm54WindowSFABackend(Glm54SFABackend):
    @staticmethod
    def get_builder_cls():
        # Window pages stay replicated even when DCP shards the main cache.
        return Glm54SFAMetadataBuilder


class Glm54SFAImpl(AscendSFAImpl):
    """The first pass owns the projections and the Top-K reused by later passes."""

    def retain_loop_topk(self) -> None:
        """Save this anchor's selection for the later passes sharing its buffer."""
        self.use_index_cache = True

    def get_loop_topk(self, positions: torch.Tensor) -> torch.Tensor:
        """Read the retained selection without modifying the shared buffer."""
        selected = self._get_indexcache_topk_indices(positions.shape[0]).squeeze(1)
        selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
        # SFA stops at the first -1. Only saved Top-K can contain holes.
        return compact_c8_indices(selected.to(torch.int32))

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
                hidden_states, cache, cos, sin, slots, attn_metadata=metadata
            )
            if gather_kv:
                self._sync_pcp_kv_cache(cache, metadata)
            return q_latent, q_rope

        assert self.fused_qkv_a_proj is not None and self.q_a_layernorm is not None
        q_c, kv = self.fused_qkv_a_proj(hidden_states)[0].split(
            (self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim), dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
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
        count = q_latent.shape[0]
        assert window_metadata.positions is not None
        positions = window_metadata.positions[:count].to(torch.int32)
        start = (positions + 1 - window_size).clamp_min(0)
        local = start[:, None] + torch.arange(window_size, device=positions.device, dtype=torch.int32)
        local = local.masked_fill(local > positions[:, None], -1)
        packed_query = torch.cat((q_latent, q_rope), dim=-1) if self.uses_packed_sfa_main_cache else None

        first = self._attend_history(q_latent, q_rope, main_cache, main_metadata, positions, packed_query)
        window = self._attend_bank(q_latent, q_rope, window_cache, window_metadata, local, packed_query)
        return _merge_banks(first, window, window_metadata.cum_query_lens)

    def _attend_history(self, q_latent, q_rope, cache, metadata, positions, packed_query):
        selected = self.get_loop_topk(positions)
        return self._attend_bank(q_latent, q_rope, cache, metadata, selected, packed_query)

    def _attend_bank(self, q_latent, q_rope, cache, metadata, indices, packed_query):
        return DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_latent,
            q_rope,
            cache,
            _sfa_indices(indices),
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
            sparse_mode=0,
            return_lse=True,
            packed_query=packed_query,
        )


class Glm54SFADCPImpl(AscendSFADCPImpl, Glm54SFAImpl):
    """Only the main cache is sharded. Reuse local window attention and merge it exactly once."""

    def _attend_history(self, q_latent, q_rope, cache, metadata, positions, packed_query):
        # The DCP backend remaps global Top-K and handles both gathered KV and sharded queries.
        return self._execute_sparse_flash_attention_process(
            q_latent,
            q_rope,
            cache,
            self._get_indexcache_topk_indices(q_latent.shape[0]),
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
            return_lse=True,
        )


class LoopAttentionImpl:
    """Bind the physical attention layer to an independent window cache."""

    def __init__(self, source: AscendMLAAttention, window: int):
        if not isinstance(source.impl, Glm54SFAImpl):
            raise ValueError("GLM-5.4 requires the Ascend SFA loop implementation")
        self.source = source
        self.window = window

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
