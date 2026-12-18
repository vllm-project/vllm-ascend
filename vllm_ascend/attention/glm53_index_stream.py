# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

from functools import cache, partial

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, PreprocessType
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    notify_kv_cache_written,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.ops.mla import IndexerWrapper
from vllm_ascend.utils import npu_stream_switch


@cache
def _indexer_stream(device: int) -> torch.npu.Stream:
    return torch.npu.Stream(device=device)


def bind_kpool_index_stream(impl: AscendSFAImpl) -> None:
    indexer = impl.indexer
    if type(indexer) is not IndexerWrapper or type(indexer.impl) is not Glm5NextKPoolIndexerBackend:
        return

    # Model construction runs on the worker's selected device before graph
    # capture. All eligible layers on that device share the same stream.
    try:
        indexer_stream = _indexer_stream(torch.npu.current_device())
    except RuntimeError as exc:
        logger.warning_once("Could not initialize SFA overlap streams: %s", str(exc))
        return

    impl.forward = partial(_forward, impl, impl.forward, indexer_stream)


def _forward(
    impl,
    forward,
    indexer_stream,
    layer_name,
    hidden_states,
    kv_cache,
    attn_metadata,
    output=None,
    input_is_sequence_parallel=False,
    output_scale=1.0,
):
    # Only this bound forward checks eligibility. Keep the common forward
    # intact so disabled SFA pays no extra dispatch or feature checks.
    if (
        attn_metadata is None
        or input_is_sequence_parallel
        or impl.skip_topk
        or impl.preprocess_type is not PreprocessType.NATIVE
        or attn_metadata.attn_state not in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        or attn_metadata.num_prefills
        or not attn_metadata.num_actual_tokens
    ):
        return forward(
            layer_name, hidden_states, kv_cache, attn_metadata, output, input_is_sequence_parallel, output_scale
        )

    indexer_metadata = impl._get_indexer_attn_metadata()
    if indexer_metadata.query_metadata is not None:
        return forward(
            layer_name, hidden_states, kv_cache, attn_metadata, output, input_is_sequence_parallel, output_scale
        )

    assert output is not None, "Output tensor must be provided."
    slots = impl._get_sfa_kv_slot_mapping(attn_metadata)
    num_tokens = min(hidden_states.shape[0], slots.shape[0])
    if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL:
        num_tokens = min(num_tokens, attn_metadata.num_actual_tokens)
    if not num_tokens:
        return impl._forward_dummy(hidden_states, output)
    hidden_states = hidden_states[:num_tokens]
    kv_cache = impl._compose_sfa_kv_cache(kv_cache)
    assert kv_cache is not None

    qkv_lora = impl.fused_qkv_a_proj(hidden_states)[0]
    q_c, kv_no_split = qkv_lora.split([impl.q_lora_rank, impl.kv_lora_rank], dim=-1)
    q_c = impl.q_a_layernorm(q_c)
    wait_for_kv_layer_from_connector(layer_name)
    if impl.layerwise_kv_cache_hook is not None:
        impl.layerwise_kv_cache_hook.wait_for_layer(layer_name)

    main_stream = torch.npu.current_stream()
    cos, sin = attn_metadata.cos, attn_metadata.sin
    try:
        inputs_ready = main_stream.record_event()
        hidden_states.record_stream(indexer_stream)
        q_c.record_stream(indexer_stream)

        with npu_stream_switch(indexer_stream):
            indexer_stream.wait_event(inputs_ready)
            topk_indices = impl.indexer(hidden_states, q_c, hidden_states, indexer_metadata)
            indexer_done = indexer_stream.record_event()
        # KPool can return a view of the shared IndexCache buffer. Join before
        # any cache update or consumer, regardless of who owns the result.
        topk_indices.record_stream(main_stream)

        k_pe, k_nope, knope_scale = impl.exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        ql_nope, q_pe = impl._q_proj_and_k_up_proj(q_c)
        impl._store_parallel_kv(k_pe, k_nope, knope_scale, None, [], kv_cache, slots, attn_metadata, False)

        main_stream.wait_event(indexer_done)
    except BaseException:
        main_stream.wait_stream(indexer_stream)
        raise

    if impl.use_index_cache:
        impl._update_indexcache_topk_indices(topk_indices)
    notify_kv_cache_written(impl.layer_name or "")
    with attention_transfer_window():
        attn_output = impl._execute_sparse_flash_attention_process(
            ql_nope, q_pe, kv_cache, topk_indices, attn_metadata, attn_metadata.cum_query_lens, attn_metadata.seq_lens
        )
    attn_output = impl._v_up_proj(attn_output)
    if impl.g_proj is not None:
        attn_output.mul_(torch.sigmoid(impl.g_proj(hidden_states.contiguous())[0]))
    impl._finalize_o_proj(attn_output, output[:num_tokens], False)
    maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
    return output
