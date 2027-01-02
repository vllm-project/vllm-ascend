# SPDX-License-Identifier: Apache-2.0
"""Optional GLM-5.3 kernels on the standard SFA weight and metadata lifecycle."""

from dataclasses import dataclass
from functools import partial
from typing import cast
from weakref import proxy

import torch
from vllm.distributed import get_pcp_group
from vllm.logger import logger

from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
)
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.attention.utils import write_paged_cache as _write_paged_cache
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.models.glm5 import env_enabled, mla_prolog
from vllm_ascend.models.glm5.indexer import Glm53MXIndexerBackend, PCPOverlap, pcp_overlap
from vllm_ascend.models.glm5.qsfa import FlashInferQSFA, get_qsfa_kernel, supports_qsfa
from vllm_ascend.ops.triton.pcp_kv_cache import copy_pcp_kv_cache
from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod


class Glm53SFABackend(AscendSFABackend):
    @classmethod
    def is_mla(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls():
        return Glm53SFAMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Glm53SFAImpl


@dataclass
class Glm53SFAMetadata(AscendSFAMetadata):
    qsfa: FlashInferQSFA | None = None


class Glm53SFAMetadataBuilder(AscendSFAMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls=Glm53SFAMetadata, **kwargs)
        self.qsfa_kernel = get_qsfa_kernel() if supports_qsfa(vllm_config, self.kernel_block_size) else None

    def _build(self, common_attn_metadata, draft_index=None):
        metadata = cast(Glm53SFAMetadata, super()._build(common_attn_metadata, draft_index))
        # Only pure prefill has the contiguous query spans expected by QSFA.
        if (
            self.qsfa_kernel is not None
            and draft_index is None
            and common_attn_metadata.copy_sfa_draft_index is None
            and metadata.num_prefills > 0
            and not metadata.num_decodes
            and not metadata.num_decode_tokens
        ):
            metadata.qsfa = FlashInferQSFA.prepare(metadata, common_attn_metadata.query_start_loc_cpu, self.qsfa_kernel)
            if metadata.qsfa is None and metadata.num_actual_tokens:
                logger.warning_once("FlashInfer QSFA received incompatible step metadata. Using native SFA.")
        return metadata


class Glm53MLAPrologMixin(AscendSFAImpl):
    """Share weight preparation without overriding the selected backend's KV lifecycle."""

    _mla: mla_prolog.Adapter | None = None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        if self._mla is not None and self._mla.captured:
            raise RuntimeError("Recreate the GLM-5.3 worker before reloading captured MLA weights")
        self._mla = None
        super().process_weights_after_loading(act_dtype)

    def _process_weights_for_fused_prolog_v3(self) -> None:
        # Decode and MTP keep native MLAPO unless explicitly opted in.
        if self._quant_type is not AscendW8A8MXFP8DynamicLinearMethod or (
            self.is_kv_consumer and not env_enabled("GLM53_FI_D_MLA")
        ):
            return super()._process_weights_for_fused_prolog_v3()

        # Native setup disposes source projections on the KV consumer. Retain
        # only their scale views until the adapter has packed the two slices.
        src = self.fused_qkv_a_proj.weight_scale.detach()
        uq = self.q_proj.weight_scale.detach()
        super()._process_weights_for_fused_prolog_v3()
        self._mla = mla_prolog.prepare(self, src, uq)
        if self._mla is not None:
            # Keep the native operator as fallback without retaining the layer.
            self._prolog_v3_op = partial(self._mla, proxy(self), self._prolog_v3_op)


class Glm53SFAImpl(Glm53MLAPrologMixin):
    def _forward_impl(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        args = layer_name, hidden_states, kv_cache, attn_metadata, output
        if (
            attn_metadata is None
            or not attn_metadata.pcp_partitioned
            or not attn_metadata.num_actual_tokens
            or attn_metadata.num_decode_tokens
            or self.preprocess_type != PreprocessType.PROLOG_V3
            or not self.enable_sparse_sfa_c8
            or not self.runtime_has_indexer
            or self.skip_topk
            or self._is_mtp_layer
        ):
            return super()._forward_impl(*args)

        backend = getattr(self.indexer, "impl", None)
        if not isinstance(backend, Glm53MXIndexerBackend) or not backend.can_overlap_pcp(
            self._get_indexer_attn_metadata(), attn_metadata.num_input_tokens
        ):
            return super()._forward_impl(*args)

        # Keep the regular wrapper and connector boundaries. The indexer consumes
        # this layer's main gather after QLIProlog, before notifying the connector.
        overlap = PCPOverlap(backend)
        token = pcp_overlap.set(overlap)
        try:
            return super()._forward_impl(*args)
        finally:
            pcp_overlap.reset(token)
            overlap.wait()  # Drain on errors between launching and entering the indexer.

    def _sync_pcp_kv_cache(self, kv_cache, attn_metadata):
        overlap = pcp_overlap.get()
        if overlap is None or overlap.indexer is not getattr(self.indexer, "impl", None):
            return super()._sync_pcp_kv_cache(kv_cache, attn_metadata)
        local_slots = attn_metadata.pcp_prolog_local_slots
        global_slots = attn_metadata.pcp_prolog_global_slots
        assert local_slots is not None and global_slots is not None
        # Pure prefill has no replicated decode prefix. Keep C8 rows byte-exact.
        main_cache = kv_cache[0].view(torch.int8)
        packed = copy_pcp_kv_cache(kv_cache[:1], local_slots)
        gathered, work = all_gather_async(packed, get_pcp_group())
        scatter = partial(_write_paged_cache, main_cache, gathered, global_slots)
        overlap.pending = packed, work, scatter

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
        if (
            isinstance(attn_metadata, Glm53SFAMetadata)
            and attn_metadata.qsfa is not None
            and not self._is_mtp_layer
            and block_table is None
            and actual_seq_lengths_query is attn_metadata.cum_query_lens
            and actual_seq_lengths_key is attn_metadata.seq_lens
        ):
            output = attn_metadata.qsfa.run(ql_nope, q_pe, kv_cache[0], topk_indices, self.scale)
            if output is not None:
                logger.info_once("FlashInfer QSFA executed via flashinfer.glm_v5.quant_sparse_flash_attention.")
                return output
            logger.warning_once("FlashInfer QSFA received incompatible layer inputs. Using native SFA.")
        return super()._execute_sparse_flash_attention_process(
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
        )
