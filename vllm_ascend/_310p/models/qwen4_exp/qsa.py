# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Eager paged GQA for the QSA range where every visible token is selected."""

import torch

from .qsa_inputs import DenseDecodeInputs, SparseDecodeBatch


def project_mtp_qkv_gate(
    layer,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    gate_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from vllm_ascend.models.qwen4_exp.qsa import apply_qsa_rope

    # 310P draft runs outside target position preparation. Gather
    # the draft layer's own rotary cache instead of target cos/sin.
    q_width = layer.q_size * (2 if layer.attn_output_gate else 1)
    q, k, v = qkv.split((q_width, layer.kv_size, layer.kv_size), dim=-1)
    q = q.reshape(-1, layer.num_heads, q_width // layer.num_heads)
    gate = None
    if layer.attn_output_gate:
        q, gate = q.chunk(2, dim=-1)
        gate = gate.flatten(-2)
    q = apply_qsa_rope(layer.rotary_emb, positions, layer.q_norm(q))
    k = k.reshape(-1, layer.num_kv_heads, layer.head_dim)
    k = apply_qsa_rope(layer.rotary_emb, positions, layer.k_norm(k))
    if gate_out is not None and gate is not None:
        gate_out.copy_(gate.view_as(gate_out))
        gate = gate_out.view(gate.shape)
    return q.flatten(-2), k.flatten(-2), v, gate


def dense_paged_qsa(
    query,
    key,
    value,
    cache,
    output,
    metadata,
    index_metadata,
    scale,
    token_budget,
):
    num_tokens = metadata.num_actual_tokens
    requests = index_metadata.token_to_req[:num_tokens].cpu().tolist()
    positions = index_metadata.logical_positions[:num_tokens].cpu().tolist()
    if any(pos >= token_budget for pos in positions):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    key_cache, value_cache = cache
    page_size = key_cache.shape[1]
    slots = metadata.slot_mapping[:num_tokens].long()
    rows = (slots >= 0).nonzero().flatten()
    live_slots = slots.index_select(0, rows)
    pages, offsets = live_slots // page_size, live_slots % page_size
    key_cache[pages, offsets] = key.index_select(0, rows)
    value_cache[pages, offsets] = value.index_select(0, rows)

    output.zero_()
    first = 0
    while first < num_tokens:
        request = requests[first]
        last = first + 1
        while last < num_tokens and requests[last] == request:
            last += 1
        if request >= 0:
            _dense_request(
                query,
                output,
                key_cache,
                value_cache,
                metadata.block_table[request],
                page_size,
                positions,
                first,
                last,
                scale,
            )
        first = last


def _dense_request(query, output, key_cache, value_cache, table, page_size, positions, first, last, scale):
    """Share one paged K/V gather across a block of queries from the same request."""
    for start in range(first, last, 64):
        end = min(start + 64, last)
        row_positions = positions[start:end]
        width = max(row_positions) + 1
        if not width:
            continue
        columns = torch.arange(width, device=query.device)
        pages = table[columns // page_size].long()
        offsets = columns % page_size
        keys = key_cache[pages, offsets].transpose(0, 1)
        values = value_cache[pages, offsets].transpose(0, 1)
        row_pos = torch.tensor(row_positions, dtype=torch.int32, device=query.device)
        allowed = columns[None, :] <= row_pos[:, None]
        _shared_key_attention(query[start:end], keys, values, allowed, output[start:end], scale)
        if min(row_positions) < 0:
            output[start:end].masked_fill_(row_pos[:, None, None] < 0, 0)


def _shared_key_attention(query, keys, values, allowed, output, scale):
    rows, _, dim = query.shape
    kv_heads = keys.shape[0]
    queries = query.reshape(rows, kv_heads, -1, dim).transpose(0, 1).flatten(1, 2)
    scores = torch.bmm(queries * scale, keys.transpose(1, 2)).float()
    scores = scores.reshape(kv_heads, rows, -1, keys.shape[1])
    scores.masked_fill_(~allowed[None, :, None, :], torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).to(values.dtype).flatten(1, 2)
    attended = torch.bmm(weights, values).reshape(kv_heads, rows, -1, dim)
    output.copy_(attended.transpose(0, 1).reshape_as(output))


def graph_paged_qsa(query, key, value, cache, output, inputs, scale):
    """Fixed decode batch with GQA and a causal mask per request."""
    slots, indices, visible = inputs.slots, inputs.indices, inputs.visible
    key_cache, value_cache = (tensor.flatten(0, 1) for tensor in cache)
    key_cache.index_copy_(0, slots, key)
    value_cache.index_copy_(0, slots, value)
    # The batch dimension is fixed by the captured descriptor. Keep each
    # gather small so scratch memory scales with one context window at a time.
    for row in range(query.shape[0]):
        keys = key_cache.index_select(0, indices[row]).transpose(0, 1)
        values = value_cache.index_select(0, indices[row]).transpose(0, 1)
        q = query[row].reshape(keys.shape[0], -1, keys.shape[-1])
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        scores = scores.masked_fill(~visible[row], float("-inf"))
        result = torch.bmm(scores.softmax(dim=-1).to(values.dtype), values)
        output[row].copy_(result.reshape_as(output[row]))


def use_native_qsa_decode(vllm_config):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.ascend_config import get_ascend_config

    model = vllm_config.model_config
    return (
        get_ascend_config().enable_native_sparse_attention
        and not model.enforce_eager
        and model.dtype == torch.float16
        and vllm_config.speculative_config is None
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )


def configure_paged_qsa(self, vllm_config):
    from .patch_metadata import install_qsa_metadata_patch

    install_qsa_metadata_patch()

    self._dense_qsa_budget = vllm_config.model_config.hf_text_config.indexer_budget
    self._native_qsa_decode_310 = use_native_qsa_decode(vllm_config)
    speculative = vllm_config.speculative_config
    self._requires_sparse_qsa_310 = vllm_config.model_config.max_model_len > self._dense_qsa_budget
    # The upstream projections validate TP, and vLLM sizes the KV cache
    # for the requested context. The Torch path uses the local head counts.
    parallel = vllm_config.parallel_config
    single_replica_and_stage = parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
    supported_spec = speculative is None or (speculative.method == "mtp" and speculative.num_speculative_tokens == 1)
    if self._requires_sparse_qsa_310 and (
        vllm_config.model_config.dtype != torch.float16 or speculative is not None or not single_replica_and_stage
    ):
        raise ValueError("310P long QSA requires FP16, DP1, PP1, and MTP disabled.")
    from vllm.config.compilation import CUDAGraphMode

    graph_decode = (
        vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY and single_replica_and_stage
    )
    if (
        vllm_config.cache_config.cache_dtype not in ("auto", "float16")
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not supported_spec
        or (not vllm_config.model_config.enforce_eager and not graph_decode)
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(
            "310P Qwen4 requires local KV without prefix cache. Long QSA requires MTP disabled. "
            "Use FULL_DECODE_ONLY without MTP or with one MTP draft token."
        )


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    if query is None or key is None or value is None:
        raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
    decode_inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if isinstance(decode_inputs, SparseDecodeBatch):
        from .qsa_long import graph_sparse_paged_qsa

        graph_sparse_paged_qsa(
            self.indexer,
            hidden_states,
            positions,
            query,
            key,
            value,
            self.kv_cache,
            output,
            decode_inputs,
            self.impl.scale,
            self._dense_qsa_budget,
        )
        return
    if isinstance(decode_inputs, DenseDecodeInputs):
        graph_paged_qsa(query, key, value, self.kv_cache, output, decode_inputs, self.impl.scale)
        return
    if self._requires_sparse_qsa_310 or self._native_qsa_decode_310:
        from .qsa_long import sparse_paged_qsa

        compressed_metadata = metadata[self.indexer.compressed_key_cache.prefix]
        sparse_paged_qsa(
            self.indexer,
            hidden_states,
            positions,
            query,
            key,
            value,
            self.kv_cache,
            output,
            main_metadata,
            side_metadata,
            compressed_metadata,
            self.impl.scale,
            self._dense_qsa_budget,
        )
        return
    dense_paged_qsa(
        query,
        key,
        value,
        self.kv_cache,
        output,
        main_metadata,
        side_metadata,
        self.impl.scale,
        self._dense_qsa_budget,
    )
    return
