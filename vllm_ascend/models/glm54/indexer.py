# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 indexer projections, cache format and Top-K selection."""

from dataclasses import replace

import torch
import torch_npu
from vllm.config import VllmConfig

from vllm_ascend.attention.indexer import (
    AscendSFAIndexerBackend,
    AscendSFAIndexerMetadataBuilder,
    QLIMetadataBuffers,
    QLIMetadataConfig,
    get_qli_metadata,
)
from vllm_ascend.device import hardware_profile
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.glm54 import flashinfer
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK, GLM54_MTP_TYPE
from vllm_ascend.models.glm54.quantization import configure_indexer_wk
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD

# validate_glm54_config enforces this shape for MXFP8. The metadata producer
# and the native fallback must agree even when capture skips CATLASS.
_MXFP8_QLI = QLIMetadataConfig(flashinfer.INDEX_HEADS, flashinfer.INDEX_DIM, quant_mode=3, topk=GLM54_INDEX_TOPK)


def uses_model_rope(vllm_config):
    return "mrope_section" in (vllm_config.model_config.hf_text_config.rope_parameters or {})


class Glm54IndexerMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.use_rope = self.use_rope and not uses_model_rope(vllm_config)
        if (
            getattr(kv_cache_spec, "scale_dtype", None) != torch.float8_e8m0fnu
            or kv_cache_spec.dtype != torch.float8_e4m3fn
        ):
            return
        # In eager mode a rare fallback can build its plan inline. Graph
        # replay needs the shared, address-stable buffers refreshed each step.
        if vllm_config.model_config.enforce_eager and flashinfer.load_qli() is not None:
            self._qli_metadata_buffers = None
        else:
            self._qli_metadata_buffers = QLIMetadataBuffers(_MXFP8_QLI, self._max_num_reqs)


def _select_mxfp8(query, weights, indexer, metadata, query_scale):
    """Read the current layer's freshly scattered K and scales on either route."""
    key, scales = indexer.k_cache.kv_cache
    if key.dtype != torch.float8_e4m3fn or scales.dtype != torch.float8_e8m0fnu or scales.shape != (*key.shape[:-1], 4):
        raise ValueError("GLM-5.4 MXFP8 requires an E4M3 key and four E8M0 scale bytes per row")
    # Both cache allocators store a flat four-byte row. Split only its
    # last dimension so a hybrid page keeps the original stride and pointer.
    key_scale = scales.unflatten(-1, (2, 2))
    query = query.view(-1, indexer.n_head, indexer.head_dim)
    if indexer.indexer_select is not None:
        selected = indexer.indexer_select(query, query_scale, weights, key, key_scale, metadata, indexer.topk_tokens)
        if selected is not None:
            return selected

    from cann_ops_transformer import ops

    inputs = get_qli_metadata(
        metadata.qli_inputs,
        _MXFP8_QLI,
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        ops.quant_lightning_indexer_metadata,
    )
    indices, _ = ops.quant_lightning_indexer(
        query,
        key,
        weights.float(),
        query_scale,
        key_scale,
        topk=inputs.config.topk,
        quant_mode=inputs.config.quant_mode,
        cu_seqlens_q=inputs.query_start_loc,
        seqused_k=inputs.seq_lens,
        block_table=metadata.block_table,
        metadata=inputs.metadata,
        max_seqlen_q=-1,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
        return_value=0,
    )
    return indices


class Glm54IndexerBackend(AscendSFAIndexerBackend):
    enable_sparse_li_mxfp8 = False

    def __init__(self, vllm_indexer, qk_rope_head_dim):
        super().__init__(vllm_indexer, qk_rope_head_dim)
        configure_indexer_wk(vllm_indexer)
        self.is_rope_neox_style = False
        self.use_torch_npu_lightning_indexer = True
        self.indexer_select = None
        if self.enable_sparse_li_mxfp8 and flashinfer.load_qli() is not None:
            self.indexer_select = flashinfer.QliSelector()

    def _resolve_cache_quantization(self, vllm_config: VllmConfig) -> tuple[bool, bool]:
        quant = vllm_config.quant_config
        if (
            vllm_config.model_config.hf_config.model_type != GLM54_MTP_TYPE
            or quant is None
            or quant.get_name() != ASCEND_QUANTIZATION_METHOD
        ):
            return super()._resolve_cache_quantization(vllm_config)
        # The target's expanded layer IDs cannot identify the physical predictor.
        description = getattr(quant, "quant_description", None)
        if not isinstance(description, dict):
            return False, False
        prefix = self.k_cache.prefix.removesuffix(".k_cache")
        quant_type = description.get(f"{prefix}.quant_type", description.get(f"{prefix}.wq_b.weight"))
        dtype = vllm_config.attention_config.indexer_kv_dtype
        c8 = dtype in ("int8", "fp8") and quant_type in ("INT8_DYNAMIC", "W8A8_MXFP8")
        if dtype == "int8" and quant_type == "W8A8_DYNAMIC":
            c8 = hardware_profile.get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
        c4 = dtype == "mxfp4" and quant_type == "W8A8_MXFP8"
        return c8, c4

    @property
    def enable_sparse_li_quant(self) -> bool:
        # Reuse Hadamard and the two-component writer without enabling
        # scalar C8 scales or the packed C4 key layout.
        return self.enable_sparse_li_mxfp8 or super().enable_sparse_li_quant

    def _build_cache_spec(self, source, vllm_config):
        self.enable_sparse_li_mxfp8 = vllm_config.attention_config.indexer_kv_dtype == "mxfp8"
        spec = super()._build_cache_spec(source, vllm_config)
        if not self.enable_sparse_li_mxfp8:
            return spec
        # The dtype field is inherited from vLLM's AttentionSpec.
        return replace(  # type: ignore[call-arg]
            spec, dtype=torch.float8_e4m3fn, scale_dim=self.head_dim // 32, scale_dtype=torch.float8_e8m0fnu
        )

    def _quantize_transformed_li_tensor(self, x, *, defer_scale_cast=False):
        if not self.enable_sparse_li_mxfp8:
            return super()._quantize_transformed_li_tensor(x, defer_scale_cast=defer_scale_cast)
        values, scales = torch_npu.npu_dynamic_mx_quant(x.view(-1, self.head_dim), dst_type=torch.float8_e4m3fn)
        return values, scales.view(*x.shape[:-1], 2, 2).view(torch.float8_e8m0fnu)

    def forward(self, hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk=True):
        # Metadata is shared by a group. A stateless selector uses the
        # consuming layer's cache and leaves any caller-supplied selector intact.
        if self.enable_sparse_li_mxfp8 and compute_topk and indexer_metadata.topk_selector is None:
            indexer_metadata.topk_selector = _select_mxfp8
        return super().forward(hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk)

    @classmethod
    def supports_fused_cache_store(cls) -> bool:
        # HiSparse must use its own shared-slab writer.
        return cls is Glm54IndexerBackend

    @staticmethod
    def get_builder_cls():
        return Glm54IndexerMetadataBuilder
