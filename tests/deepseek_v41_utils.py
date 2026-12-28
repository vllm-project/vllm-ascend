# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch references and static fixtures for DeepSeek V4.1 tests."""

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    STATE_RING_ROWS,
    get_deepseek_v41_kv_cache_config,
    group_cache_specs,
    make_cache_groups,
)
from vllm_ascend.models.deepseek_v41.model import build_layer_plan


def build_v41_cache_specs(config: Any, vllm_config: Any, prefix: str = "model"):
    """Describe the source-shared cache graph for allocation tests."""
    block_size = vllm_config.cache_config.block_size
    if block_size <= 0 or block_size % 2:
        raise ValueError("V4.1 logical block_size must be a positive multiple of two")
    width = config.head_dim
    index_width = config.index_head_dim
    window = config.sliding_window
    specs = {}
    for role in build_layer_plan(config).layers:
        attn_prefix = f"{prefix}.layers.{role.layer_idx}.self_attn"
        specs[f"{attn_prefix}.swa_cache"] = AscendSlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=width,
            dtype=torch.bfloat16,
            sliding_window=window,
            model_version="deepseek_v41",
        )
        if not role.is_kv_source:
            continue
        specs[f"{attn_prefix}.long_kv_cache"] = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=width,
            dtype=torch.bfloat16,
            tokens_per_state=role.compress_ratio,
            model_version="deepseek_v41",
        )
        specs[f"{attn_prefix}.indexer.k_cache"] = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=index_width,
            dtype=torch.int8,
            tokens_per_state=role.compress_ratio,
            model_version="deepseek_v41",
            scale_dim=1,
            scale_dtype=torch.float16,
        )
        if role.compress_ratio == 2:
            specs[f"{attn_prefix}.compressor.state_cache"] = CircularBufferSpec(
                block_size=STATE_RING_ROWS,
                num_kv_heads=1,
                head_size=2 * width,
                dtype=torch.float32,
                head_size_v=0,
            )
    return specs


def scatter_cache(cache: torch.Tensor, slots: torch.Tensor, values: torch.Tensor) -> None:
    """PyTorch reference for writing flat slots into a paged cache."""
    cache = cache.squeeze(-2)
    slots = slots[: values.shape[0]].long()
    valid = slots >= 0
    physical = slots.clamp_min(0)
    pages = torch.div(physical, cache.shape[1], rounding_mode="floor")
    rows = physical.remainder(cache.shape[1])
    write_values = torch.where(
        valid.view((-1,) + (1,) * (values.ndim - 1)),
        values,
        torch.zeros_like(values),
    )
    cache[pages, rows] = write_values.to(cache.dtype)


def gather_cache_rows(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """PyTorch reference for reading rows from a block-strided cache view."""
    cache = cache.squeeze(-2)
    slots = slots.long()
    pages = torch.div(slots, cache.shape[1], rounding_mode="floor")
    rows = slots.remainder(cache.shape[1])
    return cache[pages, rows]


def paged_prefix(cache, block_table, length, block_size):
    """Materialize one request's logical prefix from a paged cache."""
    if length <= 0:
        return cache.new_empty((0, cache.shape[-1]))
    blocks = (length + block_size - 1) // block_size
    page_ids = block_table[:blocks].long()
    return cache.squeeze(-2).index_select(0, page_ids).flatten(0, 1)[:length]


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """PyTorch reference for level-one candidate block selection."""
    width = logits.shape[-1]
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(-1)
    num_blocks = scores.shape[-1]
    if not torch.is_tensor(compress_lens):
        compress_lens = torch.tensor(compress_lens, device=logits.device)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last,
        torch.inf,
    )
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def select_index_topk(logits, compress_lens, index_topk):
    """PyTorch reference for chronological level-two position TopK."""
    width = logits.shape[-1]
    if width == 0:
        return torch.empty((*logits.shape[:-1], 0), dtype=torch.int32, device=logits.device)
    topk = min(index_topk, width)
    indices = logits.topk(topk, dim=-1, sorted=False).indices.sort(-1).values
    return torch.where(indices < compress_lens, indices, -1).int()


def small_op_attention(
    q,
    positions,
    swa_cache,
    swa_metadata,
    *,
    source_cache=None,
    source_metadata=None,
    compress_ratio=0,
    window_size=128,
    index_topk=512,
    compressed_indices=None,
    sinks=None,
    softmax_scale=1.0,
):
    """PyTorch reference for SWA plus selected compressed KV attention."""
    query_starts = swa_metadata.query_start_loc.tolist()
    seq_lens = swa_metadata.seq_lens.tolist()
    outputs = []
    for req_idx, (q_start, q_end) in enumerate(zip(query_starts[:-1], query_starts[1:])):
        seq_len = int(seq_lens[req_idx])
        local = paged_prefix(
            swa_cache,
            swa_metadata.block_table[req_idx],
            seq_len,
            swa_metadata.storage_block_size,
        )
        compressed = None
        if source_cache is not None:
            compressed_len = int(source_metadata.cache_seq_lens[req_idx])
            compressed = paged_prefix(
                source_cache,
                source_metadata.block_table[req_idx],
                compressed_len,
                source_metadata.storage_block_size,
            )
        for token_idx in range(q_start, q_end):
            position = int(positions[token_idx])
            local_start = max(0, position - window_size + 1)
            keys = local[local_start : position + 1]
            if compressed is not None:
                visible = (position + 1) // compress_ratio
                if compressed_indices is None:
                    selected = compressed[max(0, visible - index_topk) : visible]
                else:
                    indices = compressed_indices[token_idx].long()
                    indices = indices[(indices >= 0) & (indices < visible)]
                    selected = compressed.index_select(0, indices)
                keys = torch.cat((keys, selected))
            logits = torch.einsum("hd,kd->hk", q[token_idx].float(), keys.float())
            logits *= softmax_scale
            if sinks is not None:
                logits = torch.cat((logits, sinks.float().unsqueeze(-1)), -1)
                probs = logits.softmax(-1)[..., :-1]
            else:
                probs = logits.softmax(-1)
            outputs.append(torch.einsum("hk,kd->hd", probs, keys.float()))
    return torch.stack(outputs).to(q.dtype)


def compressor_ratio2_reference(compressor, x, start_pos: int, state_cache, state_block_table):
    """Reference ratio-2 compressor over one request's private FP32 ring."""
    if start_pos < 0 or x.ndim != 2:
        raise ValueError("Expected nonnegative start_pos and [tokens, hidden] input")
    if (
        state_cache is None
        or state_cache.ndim != 3
        or state_cache.shape[-1] != 2 * compressor.width
        or state_cache.dtype != torch.float32
    ):
        raise ValueError("Ratio2 requires paged FP32 [pages, block_size, 2*head_dim] state")
    if not isinstance(state_block_table, (list, tuple)):
        raise ValueError("Reference compressor requires a host list/tuple state_block_table")
    block_size = state_cache.shape[1]
    if block_size != STATE_RING_ROWS or len(state_block_table) != 1:
        raise ValueError("State requires one 32-row ring block per request")

    def state_row(position):
        offset = position % block_size
        physical_block = state_block_table[0]
        if not isinstance(physical_block, int) or not 0 < physical_block < state_cache.shape[0]:
            raise ValueError("Compressor state refers to an absent/null/out-of-range page")
        return state_cache[physical_block, offset]

    if x.shape[0]:
        first = start_pos - start_pos % compressor.ratio
        for position in range(first, start_pos + x.shape[0]):
            state_row(position)
    kv = compressor.wkv(x.float())
    score = compressor.wgate(x.float())
    completed = []
    for token in range(x.shape[0]):
        position = start_pos + token
        row = state_row(position)
        row[: compressor.width] = kv[token]
        row[compressor.width :] = score[token]
        if (position + 1) % compressor.ratio == 0:
            group = torch.stack([state_row(position - 1), row])
            pooled = (group[:, : compressor.width] * group[:, compressor.width :].softmax(dim=0)).sum(dim=0)
            completed.append(pooled)
    latent = torch.stack(completed).to(x.dtype) if completed else x.new_empty((0, compressor.width))
    return compressor.norm(latent)


def hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base):
    """Reference mHC coefficient construction."""
    x_float = x.float()
    flat = x_float.flatten(-2)
    mixes = F.linear(flat, hc_fn)
    mixes *= torch.rsqrt(flat.square().mean(-1, keepdim=True) + layer.norm_eps)
    pre, post, comb = mixes.split([layer.hc_mult, layer.hc_mult, layer.hc_mult * layer.hc_mult], -1)
    pre = torch.sigmoid(pre * hc_scale[0] + hc_base[: layer.hc_mult]) + layer.hc_eps
    post = 2 * torch.sigmoid(post * hc_scale[1] + hc_base[layer.hc_mult : 2 * layer.hc_mult])
    comb = comb.unflatten(-1, (layer.hc_mult, layer.hc_mult))
    comb = comb * hc_scale[2] + hc_base[2 * layer.hc_mult :].view(layer.hc_mult, layer.hc_mult)
    comb = comb.softmax(-1) + layer.hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + layer.hc_eps)
    for _ in range(layer.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + layer.hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + layer.hc_eps)
    return pre, post, comb


def hc_post_reference(x, residual, post, comb):
    """Reference mHC residual expansion."""
    y = post.unsqueeze(-1) * x.unsqueeze(-2)
    y += (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(-3)
    return y.to(x.dtype)


def make_engram_pp_config(monkeypatch, block, *, engram_layer, encoding, model_path):
    """Run the middle PP stage with the Engram table on the specified layer."""
    from vllm.config import CompilationMode

    from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig, normalize_engram_config
    from vllm_ascend.models.deepseek_v41 import model

    hf = SimpleNamespace(
        num_hidden_layers=3,
        num_attention_heads=1,
        vocab_size=32,
        hc_mult=1,
        n_routed_experts=0,
        index_topk=1,
        compress_ratios=[0] * 3,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        candidate_source_layer_id=0,
        candidate_topk_blocks=1,
        candidate_block_size=1,
        engram_layer_ids=[engram_layer],
        engram_num_embeddings=[9],
        engram_head_dim=256,
        engram_vocab_size=3,
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_compressed_vocab_size=32,
        engram_pad_token_id=0,
    )
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, model=model_path, head_dtype=None),
        additional_config={
            "engram_config": {"cpu_offload": True, "dp_shared_memory": False, "host_encoding": encoding}
        },
        engram_config=None,
        quant_config=None,
        speculative_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False, use_ubatching=False, tensor_parallel_size=1, pipeline_parallel_size=3
        ),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0, mode=CompilationMode.NONE),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=6),
        attention_config=SimpleNamespace(backend=None),
    )
    normalize_engram_config(vc)
    config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), **vc.additional_config)
    monkeypatch.setattr(model, "get_ascend_config", lambda: config)

    layers = torch.nn.ModuleList([model.PPMissingLayer(), block, model.PPMissingLayer()])
    monkeypatch.setattr(model, "make_layers", lambda *args, **kwargs: (1, 2, layers))
    monkeypatch.setattr(model, "select_moe_comm_method", lambda *args: model.MoECommType.MC2)
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False))
    monkeypatch.setattr(model, "make_pp_cache_transport", lambda *args: None)
    return vc


def make_cache_config(num_blocks, *, block_size=128, head_size=512, index_size=128, draft_layers=0):
    config = SimpleNamespace(
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        candidate_topk_blocks=64,
        candidate_block_size=8,
        index_topk=512,
        engram_layer_ids=[1, 14],
        sliding_window=128,
        head_dim=head_size,
        index_head_dim=index_size,
    )
    runtime = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=block_size,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        )
    )
    specs = build_v41_cache_specs(config, runtime)
    for stage in range(draft_layers):
        specs[f"mtp.{stage}.self_attn.swa_cache"] = AscendSlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.bfloat16,
            sliding_window=config.sliding_window,
            cache_dtype_str="bfloat16",
            model_version="deepseek_v41",
        )
    groups = make_cache_groups(group_cache_specs(specs))
    return get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=num_blocks)


def allocate_cache_views(config, device="cpu"):
    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
    from vllm_ascend.worker.v2.attn_utils import (
        _get_cache_attention_groups,
        create_kv_cache_runtime_views,
    )

    specs = {name: spec for group in config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()}
    context = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    layers = {name: DeepseekV41CacheLayer(context, name, spec) for name, spec in specs.items()}
    raw = torch.zeros(config.kv_cache_tensors[0].size, dtype=torch.int8, device=device)
    caches = create_kv_cache_runtime_views(
        config,
        raw,
        _get_cache_attention_groups(config, layers, {}),
        [get_group_layout(group).block_size for group in config.kv_cache_groups],
        {},
    )
    for name, cache in caches.items():
        layers[name].bind_kv_cache(cache)
    return [raw], {name: layer.kv_cache for name, layer in layers.items()}
