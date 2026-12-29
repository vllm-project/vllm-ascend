"""Isolated Mistral TP8 prefill experiment with replicated indexer and KV."""

import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm_ascend.attention.indexer import get_qli_metadata

from .serving_candidate import TOPK


ROWS = 8192
PARTITIONS = 8
TILE = ROWS // PARTITIONS
VALIDATE = Path(os.environ.get("MISTRAL_TP8_VALIDATE", ""))
logger = logging.getLogger(__name__)
validated = set()


def check_sample(label, lengths, candidate, reference):
    if not VALIDATE.is_file():
        return
    context = int(lengths.item())
    if context <= 16384:
        phase = "early"
    elif context >= 120000:
        phase = "late"
    else:
        return
    if (label, phase) in validated:
        return
    mismatch = int((candidate.cpu() != reference().cpu()).sum().item())
    logger.warning(
        "Mistral TP8 %s %s rank=%d kv=%d mismatched_elements=%d",
        label, phase, dist.get_rank(), context, mismatch,
    )
    validated.add((label, phase))
    if mismatch:
        raise RuntimeError(f"Mistral TP8 {label} failed bitwise validation")


def exchange(tensor, group):
    output = torch.empty_like(tensor)
    dist.all_to_all_single(output, tensor, group=group)
    return output


def select_tp8_qli(native, metadata_op, config, attention_metadata, **kwargs):
    query = kwargs["query"]
    lens_q = kwargs["cu_seqlens_q"]
    lens_k = kwargs["seqused_k"]
    if (
        tuple(query.shape) != (ROWS, 32, 128)
        or query.dtype != torch.float8_e4m3fn
        or kwargs["key"].dtype != torch.float8_e4m3fn
        or tuple(lens_q.shape) != (2,)
        or tuple(lens_k.shape) != (1,)
        or attention_metadata.num_actual_tokens != ROWS
        or attention_metadata.num_decode_tokens
        or attention_metadata.pcp_partitioned
        or attention_metadata.qli_dcp_args is not None
        or kwargs["topk"] != TOPK
        or kwargs["quant_mode"] != 1
        or kwargs["mask_mode"] != 3
        or kwargs["cmp_ratio"] != 1
        or kwargs["return_value"] != 0
        or kwargs["layout_q"] != "TND"
        or kwargs["layout_k"] != "PA_BBND"
    ):
        return native(**kwargs)
    tp = get_tp_group()
    if tp.world_size != PARTITIONS:
        return native(**kwargs)
    rank = tp.rank_in_group
    begin = rank * TILE
    end = begin + TILE
    plan = getattr(attention_metadata, "_mistral_tp8_qli_plan", None)
    if plan is None:
        local_q = torch.full((1,), TILE, dtype=torch.int32, device=query.device)
        local_k = lens_k - (ROWS - end)
        plan = get_qli_metadata(None, config, local_q, local_k, metadata_op)
        attention_metadata._mistral_tp8_qli_plan = plan
    part, scores = native(**dict(
        kwargs,
        query=query[begin:end],
        weights=kwargs["weights"][begin:end],
        query_dequant_scale=kwargs["query_dequant_scale"][begin:end],
        cu_seqlens_q=plan.query_start_loc,
        seqused_k=plan.seq_lens,
        metadata=plan.metadata,
    ))
    indices = part.new_empty((ROWS, *part.shape[1:]))
    dist.all_gather_into_tensor(indices, part.contiguous(), group=tp.device_group)
    check_sample("QLI", lens_k, indices, lambda: native(**kwargs)[0])
    return indices, scores


def tp8_sparse_attention(native, **kwargs):
    query = kwargs["query"]
    key = kwargs["key"]
    indices = kwargs["sparse_indices"]
    q_len = kwargs["actual_seq_lengths_query"]
    kv_len = kwargs["actual_seq_lengths_kv"]
    if (
        tuple(query.shape) != (ROWS, 8, 576)
        or query.dtype != torch.bfloat16
        or key.dtype != torch.float8_e4m3fn
        or key.shape[1:] != (128, 1, 656)
        or tuple(indices.shape) != (ROWS, 1, TOPK)
        or tuple(q_len.shape) != (1,)
        or tuple(kv_len.shape) != (1,)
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
    tp = get_tp_group()
    if tp.world_size != PARTITIONS:
        return native(**kwargs)
    rank = tp.rank_in_group
    group = tp.device_group
    heads, dims = query.shape[1:]
    begin = rank * TILE
    end = begin + TILE
    packed = exchange(query, group).view(PARTITIONS, TILE, heads, dims)
    packed = packed.transpose(0, 1).reshape(TILE, PARTITIONS * heads, dims).contiguous()
    output = native(**dict(
        kwargs,
        query=packed,
        sparse_indices=indices[begin:end],
        actual_seq_lengths_query=torch.full_like(q_len, TILE),
        actual_seq_lengths_kv=kv_len - (ROWS - end),
    ))
    output = output.reshape(TILE, PARTITIONS, heads, -1).transpose(0, 1).contiguous()
    output = exchange(output, group).reshape(ROWS, heads, -1)
    check_sample("SFA", kv_len, output, lambda: native(**kwargs))
    return output
