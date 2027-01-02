# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the physical KV metadata used by the native V4.1 FlashMLA backend."""

from math import prod

import torch

from vllm_ascend.attention.context_parallel.dsa_v41_cp import AscendDSAV41PCPMetadataBuilder
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41AttentionMetadataBuilder,
    AscendDSAV41IndexerMetadataBuilder,
    AscendDSAV41MetadataBuilder,
    AscendDSAV41StateMetadataBuilder,
    AscendDSAV41SWAMetadataBuilder,
    DecodeReplayPrefixViews,
    DeepseekV41AttentionBackend,
    DeepseekV41CacheBackend,
    DeepseekV41CacheLayer,
    DeepseekV41SWABackend,
)
from vllm_ascend.attention.utils import is_pcp_enabled
from vllm_ascend.models.deepseek_v41.cache_config import FLASHMLA_LONG_BYTES
from vllm_ascend.models.deepseek_v41.flashmla_kv.batch_swa import SWAGroup, can_batch
from vllm_ascend.models.deepseek_v41.flashmla_kv.decode_metadata import (
    allocate_swa_rows,
    build_row_owner,
    build_swa_rows,
)
from vllm_ascend.utils import get_config_value


class _FlashMLASWAMetadata(AscendDSAV41MetadataBuilder):
    def _build_flashmla_decode_rows(
        self,
        req,
        *,
        full_graph: bool,
        swa_groups: list[SWAGroup] | None = None,
        packed_slot_groups: list | None = None,
    ) -> None:
        req.flashmla_decode_rows = req.flashmla_write_slots = None
        req.flashmla_long_topk = 0
        if (
            getattr(self.kv_cache_spec, "cache_dtype_str", None) != "dsv41_flashmla_swa_fp8_e8m0"
            or not self._supports_device_ops
            or (req.causal and req.num_prefills and not full_graph)
            or req.ori_sparse_indices is None
            or req.positions is None
            or not req.num_input_tokens
            or not req.num_reqs
        ):
            return

        req.flashmla_long_topk = int(get_config_value(self.vllm_config.model_config.hf_text_config, "index_topk", 0))
        indices = req.ori_sparse_indices
        width = prod(indices.shape[1:])
        tensors = (
            req.block_table,
            req.query_start_loc,
            req.flat_slot_mapping,
            req.positions,
            indices,
            req.ori_topk_length,
        )
        key = (
            "flashmla_decode_rows",
            req.flashmla_long_topk,
            req.storage_block_size,
            req.num_input_tokens,
            tuple(None if t is None else (t.data_ptr(), t.shape, t.stride()) for t in tensors),
        )
        prepared = self.common_v41_metadata.get(key)
        if prepared is None:
            # Replay reads the same addresses while the builder refreshes the rows each step.
            if not hasattr(self, "_flashmla_swa_rows"):
                self._flashmla_swa_rows: dict[int, tuple[torch.Tensor, ...]] = {}
                self._flashmla_swa_replay_views = DecodeReplayPrefixViews()
                self._flashmla_write_slots = req.positions.new_empty(self._max_tokens, dtype=torch.int32)
            if width not in self._flashmla_swa_rows:
                self._flashmla_swa_rows[width] = allocate_swa_rows(req.positions, width, self._max_tokens)
            buffers = self._flashmla_swa_rows[width]
            batch_swa = req.flat_slot_mapping is not None and swa_groups is not None and can_batch(req, self)
            views = self._flashmla_swa_replay_views.get((*buffers, self._flashmla_write_slots), req.num_input_tokens)
            rows, write_slots = views[:-1], views[-1] if req.flat_slot_mapping is not None else None
            if batch_swa:
                assert swa_groups is not None and write_slots is not None
                swa_groups.append((self, req, rows, write_slots))
            else:
                if packed_slot_groups:
                    from vllm_ascend.ops.triton.packed_cache_slot_mapping import flush_packed_cache_slot_mappings

                    # The immediate SWA fallback reads the flat slot buffer.
                    flush_packed_cache_slot_mappings(packed_slot_groups)
                build_swa_rows(
                    req,
                    indices,
                    req.ori_topk_length,
                    req.positions,
                    req.flashmla_long_topk,
                    rows,
                    write_slots=write_slots,
                )
            prepared = (rows, write_slots)
            self.common_v41_metadata[key] = prepared
        req.flashmla_decode_rows, req.flashmla_write_slots = prepared


class _FlashMLAQueryMetadata:
    def _build_smla_metadata(self, common, req, max_ori_seq_len, **kwargs):
        # FlashMLA consumes sparse indices directly.
        pass


class FlashMLASWAMetadataBuilder(_FlashMLASWAMetadata, _FlashMLAQueryMetadata, AscendDSAV41SWAMetadataBuilder):
    def build_req_metadata(self, common, num_actual_reqs, *, build_query=True, update_cache=True, **kwargs):
        req = super().build_req_metadata(
            common, num_actual_reqs, build_query=build_query, update_cache=update_cache, **kwargs
        )
        req.flashmla_decode_rows = req.flashmla_write_slots = None
        req.flashmla_long_topk = 0
        if self._build_query_metadata and build_query:
            self._build_flashmla_decode_rows(
                req,
                full_graph=kwargs.get("full_graph_mode", False),
                swa_groups=kwargs.get("flashmla_swa_groups"),
                packed_slot_groups=kwargs.get("packed_slot_groups"),
            )
        return req


class FlashMLALongMetadataBuilder(_FlashMLAQueryMetadata, AscendDSAV41AttentionMetadataBuilder):
    def build_req_metadata(self, common, num_actual_reqs, **kwargs):
        req = super().build_req_metadata(common, num_actual_reqs, **kwargs)
        req.flashmla_row_owner = None
        if (
            self._build_query_metadata
            and req.cache_kind == "long_kv"
            and self._supports_device_ops
            and self._uses_a5_packed_cache
            and self.kv_cache_spec.head_size == FLASHMLA_LONG_BYTES
            and (kwargs.get("full_graph_mode", False) or not req.num_prefills)
        ):
            self._build_flashmla_row_owner(req)
        return req

    def _build_flashmla_row_owner(self, req) -> None:
        starts = req.query_start_loc
        key = ("flashmla_row_owner", starts.data_ptr(), starts.shape, starts.stride(), req.num_input_tokens)
        owners = self.common_v41_batch_metadata.get(key)
        if owners is None:
            if not hasattr(self, "_flashmla_row_owner"):
                self._flashmla_row_owner = starts.new_empty(self._max_tokens, dtype=torch.int32)
                self._flashmla_row_owner_views = DecodeReplayPrefixViews()
            (owners,) = self._flashmla_row_owner_views.get((self._flashmla_row_owner,), req.num_input_tokens)
            build_row_owner(starts, owners)
            self.common_v41_batch_metadata[key] = owners
        req.flashmla_row_owner = owners


class FlashMLADraftMetadataBuilder(_FlashMLASWAMetadata):
    def build_req_metadata(
        self, common, num_actual_reqs: int, *, build_query: bool = True, update_cache: bool = True, **kwargs
    ):
        req = self._new_req_metadata(common, num_actual_reqs)
        # The draft query block is non-causal and never carries prefill rows, but
        # the shared counters stay zero because only ``build()`` counts requests.
        # Publish the real classification so ``_pure_decode`` drives both the
        # fused projection and the packed attention input without per-lane rules.
        req.num_prefills = 0
        req.num_decodes = req.num_reqs
        self._prepare_cache_lengths(common, req, **kwargs)
        self._build_cache_slots(common, req, **kwargs)
        self._prepare_rope(common, req, **kwargs)
        self._prepare_query_inputs(common, req, **kwargs)
        if self._build_query_metadata:
            AscendDSAV41IndexerMetadataBuilder._build_qli_metadata(self, common, req, **kwargs)
        AscendDSAV41StateMetadataBuilder._build_compressor_cache(self, common, req, **kwargs)
        if req.cache_kind == "swa" and not req.causal:
            self._build_flashmla_decode_rows(req, full_graph=kwargs.get("full_graph_mode", False))
        return req


class FlashMLAPCPSWAMetadataBuilder(AscendDSAV41PCPMetadataBuilder, FlashMLASWAMetadataBuilder):
    _global_metadata_builder_cls = FlashMLASWAMetadataBuilder


class FlashMLAPCPLongMetadataBuilder(AscendDSAV41PCPMetadataBuilder, FlashMLALongMetadataBuilder):
    _global_metadata_builder_cls = FlashMLALongMetadataBuilder


class FlashMLASWABackend(DeepseekV41SWABackend):
    @staticmethod
    def get_builder_cls():
        return FlashMLAPCPSWAMetadataBuilder if is_pcp_enabled() else FlashMLASWAMetadataBuilder


class FlashMLALongBackend(DeepseekV41AttentionBackend):
    @staticmethod
    def get_builder_cls():
        return FlashMLAPCPLongMetadataBuilder if is_pcp_enabled() else FlashMLALongMetadataBuilder


class FlashMLADraftBackend(DeepseekV41CacheBackend):
    @staticmethod
    def get_builder_cls():
        # Target warmup also builds the draft cache groups with up to two
        # local segments per request. Only the tagged DSpark pass consumes
        # the replicated, noncausal draft query block.
        return FlashMLAPCPSWAMetadataBuilder if is_pcp_enabled() else FlashMLADraftMetadataBuilder


class FlashMLALongCacheLayer(DeepseekV41CacheLayer):
    def get_attn_backend(self):
        return FlashMLALongBackend
