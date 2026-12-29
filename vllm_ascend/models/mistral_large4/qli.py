# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project.

"""Distribute Mistral Large 4's replicated FP8 prefill indexer across TP ranks."""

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

_TP_SIZES = (2, 4, 8)
_MAX_PREFILL_ROWS = 8192
_QLI_CONFIG = QLIMetadataConfig(num_heads_q=32, head_dim=128, quant_mode=1, topk=2048)


class MistralQLIMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    """Build each rank's causal metadata once for the current prefill step."""

    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs):
        metadata = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        qli_inputs = metadata.qli_inputs
        graph_mode = self.vllm_config.compilation_config.cudagraph_mode
        parallel = self.vllm_config.parallel_config
        tp_size = parallel.tensor_parallel_size
        tokens = common_attn_metadata.num_actual_tokens
        if (
            tp_size not in _TP_SIZES
            or parallel.decode_context_parallel_size != 1
            or graph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
            or not 2048 <= tokens <= _MAX_PREFILL_ROWS
            or tokens != common_attn_metadata.num_input_tokens
            or tokens % tp_size
            or metadata.num_decode_tokens
            or metadata.qli_dcp_args is not None
            or metadata.topk_selector is not None
            or qli_inputs is None
            or qli_inputs.config != _QLI_CONFIG
        ):
            return metadata

        if metadata.pcp_partitioned:
            pcp_context = common_attn_metadata.pcp_context
            if (
                parallel.prefill_context_parallel_size != 2
                or pcp_context is None
                or pcp_context.global_batch.num_reqs != 1
                or common_attn_metadata.num_reqs != 2
                or tp_size % 2
                or common_attn_metadata.query_start_loc_cpu[:3].tolist() != [0, tokens // 2, tokens]
            ):
                return metadata
            segments = 2
        else:
            if parallel.prefill_context_parallel_size != 1 or common_attn_metadata.num_reqs != 1:
                return metadata
            segments = 1
        if qli_inputs.seq_lens.numel() != segments:
            return metadata

        group = get_tp_group()
        if group.world_size != tp_size:
            return metadata
        rows = tokens // tp_size
        rank = group.rank_in_group
        ranks_per_segment = tp_size // segments
        segment, rank_in_segment = divmod(rank, ranks_per_segment)
        # Each PCP segment has its own causal KV end and block-table row.
        query_ends = qli_inputs.query_start_loc.new_full((1,), rows)
        trailing = (ranks_per_segment - rank_in_segment - 1) * rows
        key_lengths = qli_inputs.seq_lens[segment : segment + 1] - trailing
        local_inputs = get_qli_metadata(
            None, qli_inputs.config, query_ends, key_lengths, DeviceOperator.get_indexer_metadata_op()
        )
        local_metadata = replace(
            metadata,
            block_table=metadata.block_table[segment : segment + 1],
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_key=key_lengths,
            qli_inputs=local_inputs,
        )
        shard = slice(rank * rows, (rank + 1) * rows)

        def select_topk(query, weights, indexer, full_metadata, query_scale):
            query = query.reshape(tokens, indexer.n_head, indexer.head_dim)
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
            output = indices.new_empty((tokens, *indices.shape[1:]))
            torch.distributed.all_gather_into_tensor(output, indices.contiguous(), group=group.device_group)
            return output

        metadata.topk_selector = select_topk
        return metadata
