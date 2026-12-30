# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project.

"""Distribute Mistral Large 4's replicated FP8 prefill indexer across TP ranks."""

from dataclasses import replace
from functools import partial
from typing import cast

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group

from vllm_ascend.attention.indexer import (
    INDEXER_K_CACHE_SLOT,
    INDEXER_SCALE_CACHE_SLOT,
    AscendSFAIndexerMetadataBuilder,
    QLIMetadata,
    QLIMetadataConfig,
    get_qli_metadata,
)
from vllm_ascend.device.device_op import DeviceOperator

_TP_SIZES = (2, 4, 8)
_MAX_PREFILL_ROWS = 8192
_QLI_CONFIG = QLIMetadataConfig(num_heads_q=32, head_dim=128, quant_mode=1, topk=2048)


class MistralQLIMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    """Build each rank's causal metadata once for the current prefill step."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel = vllm_config.parallel_config
        graph_mode = vllm_config.compilation_config.cudagraph_mode
        buffers = self._qli_metadata_buffers
        self._prefill_hook = None
        # PCP already shards the query rows across ranks. Keep PCP4 and PCP8
        # on the native indexer path; only PCP2 uses the additional TP split.
        pcp_size = parallel.prefill_context_parallel_size
        if (
            parallel.tensor_parallel_size in _TP_SIZES
            and pcp_size in (1, 2)
            and parallel.decode_context_parallel_size == 1
            and graph_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
            and buffers is not None
            and buffers.config == _QLI_CONFIG
        ):
            self._prefill_hook = partial(self._partition_prefill, get_tp_group(), pcp_size == 2)

    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs):
        metadata = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        if self._prefill_hook is not None:
            self._prefill_hook(common_attn_metadata, metadata)
        return metadata

    def _partition_prefill(self, group, use_pcp, common, metadata):
        tokens = common.num_actual_tokens
        tp_size = group.world_size
        if (
            not 2048 <= tokens <= _MAX_PREFILL_ROWS
            or tokens != common.num_input_tokens
            or tokens % tp_size
            or metadata.num_decode_tokens
            or metadata.pcp_partitioned != use_pcp
        ):
            return

        if use_pcp:
            pcp_context = common.pcp_context
            if (
                pcp_context is None
                or pcp_context.global_batch.num_reqs != 1
                or common.num_reqs != 2
                or common.query_start_loc_cpu[:3].tolist() != [0, tokens // 2, tokens]
            ):
                return
        elif common.num_reqs != 1:
            return

        # Registration requires QLI buffers. The base builder fills them for nonempty batches.
        qli_inputs = cast(QLIMetadata, metadata.qli_inputs)
        rows = tokens // tp_size
        rank = group.rank_in_group
        # DualChunkSwap produces two local segments regardless of PCP group size.
        ranks_per_segment = tp_size // common.num_reqs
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
