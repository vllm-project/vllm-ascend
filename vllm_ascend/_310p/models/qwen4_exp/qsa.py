# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Eager paged GQA for the QSA range where every visible token is selected."""

import torch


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
    *,
    share_request_kv=False,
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
    if share_request_kv:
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

        return

    repeats = query.shape[1] // key_cache.shape[2]
    for row, (request, position) in enumerate(zip(requests, positions, strict=True)):
        if request < 0 or position < 0:
            continue
        indices = torch.arange(position + 1, device=query.device)
        pages = metadata.block_table[request, indices // page_size].long()
        offsets = indices % page_size
        keys = key_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        values = value_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        q = query[row].unsqueeze(1)
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        probabilities = scores.softmax(dim=-1).to(values.dtype)
        output[row].copy_(torch.bmm(probabilities, values).squeeze(1))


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
    slots, indices, visible = inputs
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


def configure_paged_qsa(self, vllm_config):
    from .patch_metadata import install_qsa_metadata_patch

    install_qsa_metadata_patch()

    # Limit the shared gather path to single-sequence deployments.
    self._qsa_share_request_kv = vllm_config.scheduler_config.max_num_seqs == 1
    self._dense_qsa_budget = vllm_config.model_config.hf_text_config.indexer_budget
    speculative = vllm_config.speculative_config
    self._long_qsa_310 = vllm_config.model_config.max_model_len > self._dense_qsa_budget
    # The upstream projections validate TP, and vLLM sizes the KV cache
    # for the requested context. The Torch path uses the local head counts.
    if self._long_qsa_310 and (
        vllm_config.model_config.dtype != torch.float16
        or speculative is not None
        or vllm_config.parallel_config.data_parallel_size != 1
        or vllm_config.parallel_config.pipeline_parallel_size != 1
    ):
        raise ValueError("310P long QSA requires FP16, DP1, PP1, and MTP disabled.")
    from vllm.config.compilation import CUDAGraphMode

    compilation = vllm_config.compilation_config
    graph_decode = (
        compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and (speculative is None or vllm_config.scheduler_config.max_num_seqs <= 2)
        and (speculative is None or (speculative.method == "mtp" and speculative.num_speculative_tokens == 1))
        and vllm_config.parallel_config.data_parallel_size == 1
        and vllm_config.parallel_config.pipeline_parallel_size == 1
    )
    supported_spec = speculative is None or (speculative.method == "mtp" and speculative.num_speculative_tokens == 1)
    if (
        vllm_config.cache_config.cache_dtype not in ("auto", "float16")
        or vllm_config.parallel_config.prefill_context_parallel_size != 1
        or vllm_config.parallel_config.decode_context_parallel_size != 1
        or not supported_spec
        or (not vllm_config.model_config.enforce_eager and not graph_decode)
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(
            "310P Qwen4 requires local KV without prefix cache. Long QSA requires MTP disabled. "
            "Use FULL_DECODE_ONLY without MTP, "
            "or up to two requests with one MTP draft."
        )


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    if query is None or key is None or value is None:
        raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
    long_inputs = getattr(main_metadata, "qsa_310_long_graph_inputs", None)
    if long_inputs is not None:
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
            long_inputs,
            self.impl.scale,
            self._dense_qsa_budget,
        )
        return
    graph_inputs = getattr(main_metadata, "qsa_310_graph_inputs", None)
    if graph_inputs is not None:
        graph_paged_qsa(query, key, value, self.kv_cache, output, graph_inputs, self.impl.scale)
        return
    if self._long_qsa_310:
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
        share_request_kv=self._qsa_share_request_kv,
    )
    return
