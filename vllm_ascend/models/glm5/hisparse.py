# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 decode kernels sharing the native HiSparse cache and resolver."""

from collections.abc import Callable
from copy import copy

import torch
from vllm.logger import logger

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.glm5 import env_enabled
from vllm_ascend.models.glm5.qsfa import get_qsfa_kernel
from vllm_ascend.models.glm5.sfa import Glm53MLAPrologMixin, Glm53SFABackend
from vllm_ascend.models.glm54 import catlass


class Glm53HiSparseImpl(Glm53MLAPrologMixin, AscendHiSparseImpl):
    """Keep HiSparse's resident writes, logical selection and refill ordering."""

    _qsfa_op: Callable | None = None
    _qsfa_gather: catlass.QSFAGather | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mx_indexer = self.vllm_config.kernel_config.sparse_indexer_topk_backend == "flashinfer"
        # The resolver supplies physical rows regardless of how the indexer
        # selected them. Only the fused QLIH path owns its own Copy-SFA.
        if (
            self._fused_enabled
            or not self.enable_sparse_sfa_c8
            or not self.is_kv_consumer
            or self.is_kv_producer
            or self.c8_cache_dtype != torch.float8_e4m3fn
            or self.num_heads not in (8, 64)
            or self.topk != 2048
            or not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
        ):
            return
        # Keep native overlap on leaders without requesting an extended
        # plan. Followers consume fully resident rows after their swap event.
        if (
            self.index_group_index == 0
            and self.ascend_hisparse_cache_handle is not None
            and env_enabled("GLM53_FI_NATIVE_LEADER")
        ):
            logger.info_once("GLM-5.3 HiSparse native leader overlap, CATLASS followers.")
            return
        # Both GLMs use the same FP8 C8 row and TopK width. Request the
        # resolver's extended plan before the common workspace is allocated.
        self._qsfa_op = get_qsfa_kernel()
        if self.index_group_index == 0 and self.ascend_hisparse_cache_handle is not None:
            gather = catlass.load_op("mixed_qsfa_gather")
            if gather is not None:
                self.ascend_hisparse_cache_handle.enable_gather_plan()
                self._qsfa_gather = catlass.QSFAGather(gather)

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        # MX owns the remapped table. Keep native selection and the optional
        # LIM hook independent of the attention kernel.
        if not self._mx_indexer:
            super()._prepare_indexer_metadata(indexer_metadata, attn_metadata)

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        if (
            (self._qsfa_op is not None or self._qsfa_gather is not None)
            and self.index_group_index == 0
            and attn_metadata is not None
            and attn_metadata.c8_overlap
            and (self._qsfa_gather is None or attn_metadata.num_prefills)
        ):
            # A paged launch needs the refill to finish first. Keep other
            # groups' metadata intact when switching this group to that path.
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
        # Only the decode branch supplies lengths. A pending leader plan
        # must either refill in Gather+QSFA or be consumed by native overlap.
        if overlap_inputs is not None and self._qsfa_gather is not None:
            plan, host = overlap_inputs
            if indices_are_mapped and lengths is not None:
                result = self._qsfa_gather(query, query_rope, packed_cache, physical_topk, plan, host, self.scale)
                if result is not None:
                    logger.info_once("GLM-5.3 FlashInfer HiSparse Gather+QSFA executed.")
                    return result
            overlap_inputs = catlass.native_plan(plan, physical_topk.shape[1]), host
        if (
            self._qsfa_op is not None
            and lengths is not None
            and (overlap_inputs is None or self.index_group_index != 0)
        ):
            result = catlass.try_qsfa(
                self._qsfa_op,
                query,
                query_rope,
                packed_cache,
                physical_topk,
                indices_are_mapped,
                self.scale,
                fuse_indices=True,
            )
            if result is not None:
                logger.info_once("GLM-5.3 FlashInfer HiSparse paged QSFA executed.")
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


class Glm53HiSparseSFABackend(Glm53SFABackend):
    @staticmethod
    def get_builder_cls():
        return AscendHiSparseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Glm53HiSparseImpl
