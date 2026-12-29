# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project.

"""Distribute Mistral Large 4's replicated FP8 prefill indexer over TP8."""

from dataclasses import replace

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group

from vllm_ascend.attention.indexer import (
    INDEXER_K_CACHE_SLOT,
    INDEXER_SCALE_CACHE_SLOT,
    AscendSFAIndexerMetadataBuilder,
    QLIMetadataConfig,
    get_qli_metadata,
)
from vllm_ascend.device.device_op import DeviceOperator

_TP_SIZE = 8
_PREFILL_ROWS = 8192
_QLI_CONFIG = QLIMetadataConfig(num_heads_q=32, head_dim=128, quant_mode=1, topk=2048)


class MistralQLIMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    """Build each rank's causal metadata once for the current prefill step."""

    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs):
        metadata = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        qli_inputs = metadata.qli_inputs
        graph_mode = self.vllm_config.compilation_config.cudagraph_mode
        if (
            not self._track_fp8_decode_tokens
            or self.vllm_config.parallel_config.tensor_parallel_size != _TP_SIZE
            or graph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
            or common_attn_metadata.num_reqs != 1
            or common_attn_metadata.num_actual_tokens != _PREFILL_ROWS
            or common_attn_metadata.num_input_tokens != _PREFILL_ROWS
            or common_attn_metadata.max_query_len != _PREFILL_ROWS
            or metadata.num_decode_tokens
            or metadata.pcp_partitioned
            or metadata.qli_dcp_args is not None
            or metadata.topk_selector is not None
            or qli_inputs is None
            or qli_inputs.config != _QLI_CONFIG
        ):
            return metadata

        group = get_tp_group()
        if group.world_size != _TP_SIZE:
            return metadata
        rows = _PREFILL_ROWS // _TP_SIZE
        end = (group.rank_in_group + 1) * rows
        # The query shard ends earlier than the full chunk on every rank but the last.
        query_ends = qli_inputs.query_start_loc.new_full((1,), rows)
        key_lengths = qli_inputs.seq_lens - (_PREFILL_ROWS - end)
        local_inputs = get_qli_metadata(
            None, qli_inputs.config, query_ends, key_lengths, DeviceOperator.get_indexer_metadata_op()
        )
        local_metadata = replace(
            metadata, actual_seq_lengths_query=query_ends, actual_seq_lengths_key=key_lengths, qli_inputs=local_inputs
        )
        shard = slice(end - rows, end)

        def select_topk(query, weights, indexer, full_metadata, query_scale):
            query = query.reshape(_PREFILL_ROWS, indexer.n_head, indexer.head_dim)
            use_shard = query.dtype == torch.float8_e4m3fn and query_scale is not None
            if use_shard:
                query_scale = query_scale.reshape(query.shape[:-1])[shard]
                query, weights = query[shard], weights[shard]
            active = local_metadata if use_shard else full_metadata
            indices = DeviceOperator.indexer_select_post_process(
                query,
                query_scale,
                query.shape,
                weights,
                indexer.k_cache.kv_cache,
                INDEXER_K_CACHE_SLOT,
                INDEXER_SCALE_CACHE_SLOT,
                active,
                active.actual_seq_lengths_query,
                active.actual_seq_lengths_key,
                indexer.enable_sparse_li_c8,
                indexer.enable_sparse_li_c4,
                indexer.use_torch_npu_lightning_indexer,
                topk=indexer.topk_tokens,
            )
            if not use_shard:
                return indices
            output = indices.new_empty((_PREFILL_ROWS, *indices.shape[1:]))
            torch.distributed.all_gather_into_tensor(output, indices.contiguous(), group=group.device_group)
            return output

        metadata.topk_selector = select_topk
        return metadata
