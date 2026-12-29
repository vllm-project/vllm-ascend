"""Local SFA A/B adapter for the pinned Mistral Large 4 runtime."""

import torch


TOPK = 2048
TILE_ROWS = 1024


def tiled_sparse_attention(native, **kwargs):
    query = kwargs["query"]
    key = kwargs["key"]
    indices = kwargs["sparse_indices"]
    query_lengths = kwargs["actual_seq_lengths_query"]
    kv_lengths = kwargs["actual_seq_lengths_kv"]
    if (
        tuple(query.shape) != (8192, 8, 576)
        or query.dtype != torch.bfloat16
        or key.dtype != torch.float8_e4m3fn
        or key.shape[1:] != (128, 1, 656)
        or tuple(indices.shape) != (8192, 1, TOPK)
        or tuple(query_lengths.shape) != (1,)
        or tuple(kv_lengths.shape) != (1,)
        or kwargs["layout_query"] != "TND"
        or kwargs["layout_kv"] != "PA_BSND"
        or kwargs["sparse_mode"] != 3
        or kwargs["sparse_block_size"] != 1
        or kwargs["attention_mode"] != 2
        or kwargs["quant_scale_repo_mode"] != 1
        or kwargs["tile_size"] != 128
        or kwargs["key_quant_mode"] != 2
        or kwargs["value_quant_mode"] != 2
        or kwargs["rope_head_dim"] != 64
    ):
        return native(**kwargs)
    offsets = torch.arange(8192 - TILE_ROWS, -1, -TILE_ROWS, device=query.device, dtype=torch.int32)
    lengths = kv_lengths - offsets
    tile_query_lengths = torch.full_like(query_lengths, TILE_ROWS)
    outputs = []
    for tile, begin in enumerate(range(0, 8192, TILE_ROWS)):
        end = begin + TILE_ROWS
        outputs.append(native(**dict(
            kwargs,
            query=query[begin:end],
            sparse_indices=indices[begin:end],
            actual_seq_lengths_query=tile_query_lengths,
            actual_seq_lengths_kv=lengths[tile : tile + 1],
        )))
    return torch.cat(outputs)
