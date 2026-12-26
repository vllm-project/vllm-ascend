# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl, AscendSFAMetadata, AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, PreprocessType, merge_prefill_chunks
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.c8 import compact_c8_indices
from vllm_ascend.models.glm54.config import GLM54_MTP_TYPE
from vllm_ascend.models.glm54.quantization import Glm54MXFP8KVProjection
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


def _bank_state(
    result: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    output, maximum, mass = result
    # SFA reports [KV heads, tokens, query groups]. A fully masked bank
    # can leave its output undefined, even though its softmax mass is zero.
    valid = (mass > 0).transpose(0, 1).flatten(1) & active
    lse = (maximum.float() + mass.float().log()).transpose(0, 1).flatten(1)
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
    return merged.view_as(main).to(main.dtype)


def _sfa_indices(indices: torch.Tensor) -> torch.Tensor:
    padding = -indices.shape[-1] % SFA_QSFA_TILE_SIZE
    if padding:
        indices = F.pad(indices, (0, padding), value=-1)
    return indices.unsqueeze(1)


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
            start = (positions + 1 - window_size).clamp_min(0)
            local = start[:, None] + torch.arange(window_size, device=positions.device, dtype=torch.int32)
            self.local = _sfa_indices(local.masked_fill(local > positions[:, None], -1))
            self.key = key
            self.selected = None
        # Layers between two full indexers share the same retained Top-K buffer.
        if self.selected is None or self.anchor is not impl.topk_indices_buffer:
            self.selected = _sfa_indices(impl.get_loop_topk(self.positions))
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


def _uses_model_rope(vllm_config):
    return "mrope_section" in (vllm_config.model_config.hf_text_config.rope_parameters or {})


class Glm54IndexerMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.use_rope = self.use_rope and not _uses_model_rope(vllm_config)


class Glm54IndexerBackend(AscendSFAIndexerBackend):
    def __init__(self, vllm_indexer, qk_rope_head_dim):
        super().__init__(vllm_indexer, qk_rope_head_dim)
        self.is_rope_neox_style = False
        self.use_torch_npu_lightning_indexer = True

    def _resolve_cache_quantization(self, vllm_config: VllmConfig) -> tuple[bool, bool]:
        if vllm_config.model_config.hf_config.model_type != GLM54_MTP_TYPE:
            return super()._resolve_cache_quantization(vllm_config)
        # The target's expanded layer IDs cannot identify the physical predictor.
        description = getattr(vllm_config.quant_config, "quant_description", None)
        if not isinstance(description, dict):
            return False, False
        prefix = self.k_cache.prefix.removesuffix(".k_cache")
        quant_type = description.get(f"{prefix}.quant_type", description.get(f"{prefix}.wq_b.weight"))
        dtype = vllm_config.attention_config.indexer_kv_dtype
        c8_types, c4_types = AscendConfig.get_sparse_li_quant_types(dtype)
        return dtype in ("int8", "fp8") and quant_type in c8_types, dtype == "mxfp4" and quant_type in c4_types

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


class Glm54SFABackend(AscendSFABackend):
    @classmethod
    def is_mla(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls():
        return Glm54SFAMetadataBuilder

    @classmethod
    def get_impl_cls(cls):
        if super().get_impl_cls() is not AscendSFAImpl:
            raise ValueError("GLM-5.4 requires local SFA without KV offload or context parallelism")
        return Glm54SFAImpl


class Glm54SFAImpl(AscendSFAImpl):
    """The first pass owns the projections and the Top-K reused by later passes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scheme = self._get_layer_quant_method(self.kv_b_proj)
        if isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
            self.kv_b_proj.quant_method = Glm54MXFP8KVProjection(scheme)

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
        slots = metadata.slot_mapping[:count]
        if self.preprocess_type == PreprocessType.PROLOG_V3:
            _, q_latent, q_rope, _ = self._sfa_preprocess_prolog_v3(
                hidden_states, cache, cos, sin, slots, attn_metadata=metadata, use_indexer=False
            )
            return q_latent, q_rope

        assert self.fused_qkv_a_proj is not None and self.q_a_layernorm is not None
        q_c, kv = self.fused_qkv_a_proj(hidden_states)[0].split(
            (self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim), dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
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
        count = window_metadata.num_actual_tokens
        q_latent, q_rope = self._preprocess_window(hidden_states[:count], window_cache, window_metadata)
        self._prefetch_o_proj_in_preprocess()
        indices = _loop_indices.get() or _LoopIndices()
        selected, local = indices.get(self, window_metadata, window_size)
        packed_query = torch.cat((q_latent, q_rope), dim=-1) if self.uses_packed_sfa_main_cache else None

        def attend_bank(cache, indices, metadata):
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

        first = attend_bank(main_cache, selected, main_metadata)
        window = attend_bank(window_cache, local, window_metadata)
        latent = _merge_banks(first, window, window_metadata.cum_query_lens)
        self._finalize_o_proj(self._v_up_proj(latent), output[:count])
        output[count:].zero_()
        return output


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
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0 or attn_metadata.cum_query_lens.numel() == 0:
            return output.zero_()
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        return self.source.impl.forward_window(
            hidden_states,
            kv_cache,
            attn_metadata,
            output,
            main_cache=self.source.kv_cache,
            main_metadata=metadata[self.source.layer_name],
            window_size=self.window,
        )
