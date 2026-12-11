# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash compressed indexer projections and LightningIndexer selection."""

from functools import lru_cache

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as triton_ops
from vllm_ascend.ops.triton.hy_v4_flash import indexpool_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import (
    MAX_FUSED_INDEXPOOL_ROWS,
    is_decode_batch,
    native_indexpool_rope,
    reuse_prefill_metadata,
)
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_ops import BUDGET, INDEX_DIM, RATIO
from vllm_ascend.ops.triton.hy_v4_flash.rope import apply_indexpool_rope_factors, make_indexpool_rope_factors

from .attention_metadata import get_flash_attention_metadata

logger = init_logger_ascend(__name__)


@lru_cache(maxsize=16)
def _indexpool_hadamard_basis(device, stream_handle):
    # The input FP8 bins are defined by the unnormalized Sylvester transform.
    basis = torch.ones((1, 1), dtype=torch.bfloat16, device="cpu")
    while basis.shape[0] < INDEX_DIM:
        upper = torch.cat((basis, basis), dim=1)
        lower = torch.cat((basis, -basis), dim=1)
        basis = torch.cat((upper, lower))
    return basis.to(device)


def _encode_prefill_indexpool_fp8(vectors, *, output_dtype=torch.float32):
    stream = torch.npu.current_stream(vectors.device)
    basis = _indexpool_hadamard_basis(vectors.device, stream.npu_stream)
    transformed = torch.mm(vectors.view(-1, INDEX_DIM), basis, out_dtype=torch.float32)
    return indexpool_ops.round_prefill_fp8_rows(transformed, output_dtype=output_dtype).view_as(vectors)


class FlashIndexPool(nn.Module):
    _decode_inverse_frequency: torch.Tensor | None
    _decode_rope_axis: torch.Tensor | None
    metadata_layer_name: str | None = None

    def __init__(
        self,
        config,
        quant_config,
        rope_parameters,
        prefix,
        *,
        fuse_fp8_encoding=False,
        fp8_encoder=triton_ops.encode_indexpool_fp8,
        use_eager_fp8_encoding=False,
        metadata_layer_name: str | None = None,
    ):
        super().__init__()
        self.metadata_layer_name = metadata_layer_name
        self.fuse_decode_rope_layout = True
        self.fuse_fp8_encoding = fuse_fp8_encoding
        self.fp8_encoder = fp8_encoder
        self.use_eager_fp8_encoding = use_eager_fp8_encoding
        self.ratio = config.compressed_indexer_compress_ratio
        self.budget = config.compressed_indexer_group_topk - 1
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.rope_dim = config.qk_rope_head_dim
        self.theta = rope_parameters.get("rope_theta", 10000.0)
        self.sections = rope_parameters.get("mrope_section")
        self.interleaved = rope_parameters.get("mrope_interleaved", True)
        self.eps = config.rms_norm_eps
        if rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("HYV4 Flash IndexPool requires default RoPE")
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * INDEX_DIM),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, INDEX_DIM),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps)
        self.register_buffer("_decode_inverse_frequency", None, persistent=False)
        self.register_buffer("_decode_rope_axis", None, persistent=False)
        self.key_projection = MergedColumnParallelLinear(
            INDEX_DIM,
            [INDEX_DIM, INDEX_DIM],
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.key_projection",
            return_bias=False,
            disable_tp=True,
        )
        # IndexPool kernels consume contiguous FP32 rows in checkpoint shard order.
        self.key_projection.skip_weight_nz_conversion = True
        self.key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32))

    def rotate(
        self,
        vectors,
        positions,
        *,
        shared_positions=None,
        position_start=0,
        position_step=1,
        eager_prefill=False,
        group_map=None,
        history_context_key=None,
        normalization=None,
    ):
        if (
            eager_prefill
            and self.use_eager_fp8_encoding
            and vectors.device.type == "npu"
            and (vectors.dtype == torch.bfloat16 or normalization is not None)
            and vectors.is_contiguous()
            and vectors.shape[-1] == INDEX_DIM == 128
            and self.rope_dim == 64
            and 0 < vectors.shape[0] <= 4096
            and positions.ndim in (1, 2)
            and (positions.ndim == 1 or (positions.shape[0] == 3 and self.sections))
        ):
            stream = torch.npu.current_stream(vectors.device).npu_stream
            sections = tuple(self.sections) if self.sections else None
            if shared_positions is None:
                factors = make_indexpool_rope_factors(
                    positions, self.theta, self.rope_dim, sections, self.interleaved, stream
                )
                return apply_indexpool_rope_factors(vectors, factors, normalization=normalization)
            cache = get_forward_context().additional_kwargs.setdefault("hy4_index_pool_rope", {})
            key = (id(shared_positions), self.theta, self.rope_dim, sections, self.interleaved, vectors.device, stream)
            if key not in cache:
                factors = make_indexpool_rope_factors(
                    shared_positions, self.theta, self.rope_dim, sections, self.interleaved, stream
                )
                cache[key] = (shared_positions, factors)
            if group_map is not None:
                # Negative entries refer to groups that started on a cached page.
                # Rotate those keys at their original positions across the chunk boundary.
                history_factors = None
                if positions.shape[-1]:

                    def make_history_factors():
                        return make_indexpool_rope_factors(
                            positions, self.theta, self.rope_dim, sections, self.interleaved, stream
                        )

                    if history_context_key is None:
                        history_factors = make_history_factors()
                    else:
                        history_factors = reuse_prefill_metadata(
                            vectors.device, ("index_pool_history_rope", key, history_context_key), make_history_factors
                        )
                return apply_indexpool_rope_factors(
                    vectors,
                    cache[key][1],
                    group_map=group_map,
                    history_factors=history_factors,
                    normalization=normalization,
                )
            return apply_indexpool_rope_factors(
                vectors, cache[key][1], position_start, position_step, normalization=normalization
            )

        if normalization is not None:
            weight, multiplier = normalization
            vectors = ((vectors * multiplier[:, None]) * weight).bfloat16()
        decode = is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
        inverse = self._decode_inverse_frequency if decode else None
        if inverse is None:
            inverse = self.theta ** (
                -torch.arange(0, self.rope_dim, 2, device=vectors.device, dtype=torch.float32) / self.rope_dim
            )
            if decode:
                self._decode_inverse_frequency = inverse
        phase = positions.float().unsqueeze(-1) * inverse
        if positions.ndim == 2:
            if self.interleaved and decode:
                axis = self._decode_rope_axis
                if axis is None:
                    dims = torch.arange(self.rope_dim // 2, device=vectors.device)
                    axis = torch.zeros_like(dims)
                    axis = torch.where((dims % 3 == 1) & (dims < 3 * self.sections[1]), 1, axis)
                    axis = torch.where((dims % 3 == 2) & (dims < 3 * self.sections[2]), 2, axis)
                    self._decode_rope_axis = axis
                phase = torch.gather(phase, 0, axis.view(1, 1, -1).expand(1, phase.shape[1], -1)).squeeze(0)
            elif self.interleaved:
                from vllm.model_executor.layers.rotary_embedding.mrope import (
                    apply_interleaved_rope,
                )

                phase = apply_interleaved_rope(phase, self.sections)
            else:
                parts = phase.split(self.sections, dim=-1)
                phase = torch.cat([part[axis] for axis, part in enumerate(parts)], dim=-1)
        if vectors.ndim == 3:
            phase = phase.unsqueeze(1)
        nope, rotary = vectors.split((INDEX_DIM - self.rope_dim, self.rope_dim), dim=-1)
        rotary_fp32 = rotary.float()
        even, odd = rotary_fp32[..., ::2], rotary_fp32[..., 1::2]
        cos, sin = phase.cos(), phase.sin()
        if (
            is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
            and vectors.device.type == "npu"
            and is_950()
        ):
            return native_indexpool_rope(
                nope,
                even,
                odd,
                cos,
                sin,
                vectors.dtype,
                fuse_layout=getattr(self, "fuse_decode_rope_layout", False),
            )
        return torch.cat(
            (
                nope,
                (even * cos - odd * sin).to(vectors.dtype),
                (odd * cos + even * sin).to(vectors.dtype),
            ),
            dim=-1,
        )

    def _encode_fp8(self, vectors, *, full_graph, output_dtype=torch.float32):
        if is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name)):
            return indexpool_ops.encode_indexpool_fp8_fused(vectors)
        if (
            self.use_eager_fp8_encoding
            and not full_graph
            and vectors.device.type == "npu"
            and vectors.dtype == torch.bfloat16
            and vectors.is_contiguous()
            and vectors.shape[-1] == INDEX_DIM
            and 512 * INDEX_DIM <= vectors.numel() <= 65536 * INDEX_DIM
        ):
            return _encode_prefill_indexpool_fp8(vectors, output_dtype=output_dtype)
        if (
            full_graph
            and self.fuse_fp8_encoding
            and vectors.device.type == "npu"
            and vectors.dtype == torch.bfloat16
            and vectors.is_contiguous()
            and 0 < vectors.numel() <= MAX_FUSED_INDEXPOOL_ROWS * INDEX_DIM
        ):
            return self.fp8_encoder(vectors)
        return indexpool_ops.indexpool_fp8(vectors)

    def project_queries(self, hidden, q_c):
        query = self.query_projection(q_c)[0].reshape(-1, self.num_heads, INDEX_DIM)
        weight = self.head_weight_projection(hidden)[0].float() * (self.num_heads * INDEX_DIM) ** -0.5
        return query, weight

    def encode_queries(
        self,
        hidden,
        q_c,
        positions,
        *,
        full_graph=False,
        shared_positions=None,
        output_dtype=torch.float32,
        projected=None,
    ):
        query, weight = self.project_queries(hidden, q_c) if projected is None else projected
        rotated = self.rotate(
            query, positions, shared_positions=shared_positions, eager_prefill=shared_positions is not None
        )
        return self._encode_fp8(rotated, full_graph=full_graph, output_dtype=output_dtype), weight

    def encode_keys(
        self,
        raw,
        positions,
        *,
        full_graph=False,
        eager_prefill=False,
        shared_positions=None,
        position_start=0,
        group_map=None,
        history_context_key=None,
    ):
        groups = raw.shape[0] // self.ratio
        raw = raw[: groups * self.ratio].reshape(groups, self.ratio, INDEX_DIM)
        if not groups:
            return raw.new_empty((0, INDEX_DIM), dtype=torch.float32)
        decode_pool = is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
        if decode_pool:
            pooled = indexpool_ops.pool_norm(
                raw,
                self.key_projection.weight,
                self.intra_group_ape,
                self.key_norm.weight,
                self.eps,
            )
        else:
            value_weight, gate_weight = self.key_projection.weight.split(INDEX_DIM, dim=0)
        normalization = None
        if (
            not decode_pool
            and HAS_TRITON
            and eager_prefill
            and self.use_eager_fp8_encoding
            and not full_graph
            and (group_map is not None or raw.dtype == torch.bfloat16)
            and self.ratio == 4
            and self.rope_dim == 64
            and raw.device.type == "npu"
            and raw.dtype in (torch.bfloat16, torch.float32)
            and self.key_norm.weight.dtype == torch.float32
            and self.key_norm.weight.is_contiguous()
            and 128 <= groups <= 1024
        ):
            raw_fp32 = raw.float()
            values = F.linear(raw_fp32, value_weight)
            probabilities = (F.linear(raw_fp32, gate_weight) + self.intra_group_ape).softmax(dim=1)
            if values.is_contiguous() and probabilities.is_contiguous():
                pooled, inverse_norm = indexpool_ops.pool_with_inverse_norm(values, probabilities, self.eps)
                normalization = (self.key_norm.weight, inverse_norm)
        if not decode_pool and normalization is None:
            # Both projections consume the same FP32 input. Materialize it once in prefill.
            pooled = indexpool_ops.pooled_keys(
                raw.float() if eager_prefill else raw,
                value_weight,
                gate_weight,
                self.intra_group_ape,
                self.key_norm.weight,
                self.eps,
            ).to(torch.bfloat16 if group_map is not None else raw.dtype)
        if group_map is None:
            positions = positions[..., : groups * self.ratio : self.ratio]
        pooled = self.rotate(
            pooled,
            positions,
            eager_prefill=eager_prefill,
            group_map=group_map,
            shared_positions=shared_positions,
            position_start=position_start,
            position_step=self.ratio,
            history_context_key=history_context_key,
            normalization=normalization,
        )
        return self._encode_fp8(pooled, full_graph=full_graph)


def expand_blocks(groups, offsets, ratio):
    return torch.add(offsets, groups[..., None], alpha=ratio)


def current_tail(positions, offsets, ratio):
    positions = positions.to(torch.int32)
    tail = expand_blocks(positions // ratio, offsets, ratio)
    return tail.masked_fill_(tail > positions[:, None], -1)


def merge_group_rows(groups, sentinel, offsets, tail, ratio, *, consume_groups=False):
    use_fused = (
        HAS_TRITON
        and groups.device.type == "npu"
        and is_950()
        and groups.dtype == tail.dtype == torch.int32
        and groups.ndim == 2
        and groups.shape[1] == 511
        and (16 <= groups.shape[0] <= 512 or (consume_groups and 768 <= groups.shape[0] <= 4096))
        and groups.is_contiguous()
        and tail.device == groups.device
        and tail.shape == (groups.shape[0], 4)
        and tail.is_contiguous()
        and ratio == 4
    )
    use_float_sort = (
        groups.device.type == "npu"
        and is_950()
        and groups.dtype == torch.int32
        and groups.ndim == 2
        and groups.shape[1] == 511
        and groups.shape[0] >= 1872
        and 0 <= sentinel <= 2**24
    )
    if use_float_sort:
        # Legal LI group IDs are below sentinel and remain exact in FP32.
        if HAS_TRITON and groups.is_contiguous():
            sortable = indexpool_ops.mask_group_ids(groups, sentinel, torch.float32)
        else:
            sortable = groups.masked_fill(groups < 0, sentinel).float()
        ordered = sortable.sort(dim=-1).values
    elif consume_groups and groups.device.type == "npu" and is_950() and 768 <= groups.shape[0] < 1872:
        # LI returns private group IDs. The out-of-place mask first clones them.
        ordered = groups.masked_fill_(groups < 0, sentinel).sort(dim=-1).values
    else:
        ordered = groups.masked_fill(groups < 0, sentinel).sort(dim=-1).values
    if use_fused:
        return indexpool_ops.expand_sorted_group_ids(ordered, sentinel, tail)
    history = expand_blocks(ordered.to(groups.dtype), offsets, ratio)
    history.masked_fill_(ordered[..., None] == sentinel, -1)
    return torch.cat((history.flatten(1), tail), dim=-1)


BATCH_ROWS = 4096
C8_BATCH_ROWS = 8192
SCORE_ROWS = 64
WIDE_SCORE_ROWS = 512
TP_SHARD_MIN_QUERIES = 2048
C8_TP_SHARD_MIN_QUERIES = 4096
TP_SHARD_MIN_KEYS = 8192


HEADS = 16
LAYOUT = "BSND"


def eligible(query, weights, pool, visible_len, chunk, ratio, budget):
    return (
        ratio == RATIO
        and budget == BUDGET
        and chunk == 16
        and visible_len - chunk >= (BUDGET + 1) * RATIO
        and tuple(query.shape) == (chunk, HEADS, INDEX_DIM)
        and weights.dtype == torch.float32
        and weights.shape == (chunk, HEADS)
        and pool.ndim == 2
        and pool.shape[1] == INDEX_DIM
        and 0 < (visible_len - 1) // RATIO <= pool.shape[0]
    )


@lru_cache(maxsize=2048)
def metadata_for_shape(device, stream_handle, query_rows, used_k, remainder):
    import cann_ops_transformer  # noqa: F401 - registers the paired ACLNN V2 operators

    # Fill on the current stream so a cache miss does not synchronize it
    # to copy two host scalars before the metadata launch.
    lens = torch.full((1,), used_k, dtype=torch.int32, device=device)
    residual = torch.full_like(lens, remainder)
    offsets = offsets_for_stream(device, stream_handle)
    metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        HEADS,
        1,
        INDEX_DIM,
        BUDGET,
        seqused_k=lens,
        cmp_residual_k=residual,
        batch_size=1,
        max_seqlen_q=query_rows,
        max_seqlen_k=used_k,
        layout_q=LAYOUT,
        layout_k=LAYOUT,
        mask_mode=3,
        cmp_ratio=RATIO,
    )
    return lens, residual, metadata, offsets


@lru_cache(maxsize=32)
def offsets_for_stream(device, stream_handle, ratio=RATIO):
    return torch.arange(ratio, dtype=torch.int32, device=device)


def prepare_tail(positions, ratio=RATIO):
    if (
        ratio == RATIO
        and HAS_TRITON
        and is_950()
        and positions.numel()
        and positions.device.type == "npu"
        and positions.ndim == 1
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
    ):
        return indexpool_ops.build_li_tail(positions)
    stream = torch.npu.current_stream(positions.device)
    offsets = offsets_for_stream(positions.device, stream.npu_stream, ratio)
    return current_tail(positions, offsets, ratio)


def _score_chunk(query_bf16, weights, pool_bf16, visible_len, stream):
    query_rows = query_bf16.shape[0]
    used_k, remainder = divmod(visible_len - 1, RATIO)
    lens, residual, metadata, offsets = metadata_for_shape(
        query_bf16.device, stream.npu_stream, query_rows, used_k, remainder
    )
    group_ids, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query_bf16.unsqueeze(0),
        pool_bf16[:used_k].view(1, used_k, 1, INDEX_DIM),
        weights.contiguous().unsqueeze(0),
        BUDGET,
        seqused_k=lens,
        cmp_residual_k=residual,
        metadata=metadata,
        max_seqlen_q=query_rows,
        layout_q=LAYOUT,
        layout_k=LAYOUT,
        mask_mode=3,
        cmp_ratio=RATIO,
        return_value=0,
    )
    return group_ids.view(query_rows, BUDGET), used_k, offsets


def _prefill_query_shard(query_rows, first_visible, enabled, *, min_queries, ratio=RATIO):
    minimum_keys = (first_visible - 1) // ratio
    if not enabled or query_rows < min_queries or query_rows % SCORE_ROWS or minimum_keys < TP_SHARD_MIN_KEYS:
        return None
    tp = get_tp_group()
    if tp.world_size not in (2, 4) or tp.device_group is None:
        return None
    shard_rows = query_rows // tp.world_size
    lo = shard_rows * tp.rank_in_group
    return tp.device_group, slice(lo, lo + shard_rows)


def _gather_prefill_groups(local_ids, query_rows, group):
    # Exchange only the selected group IDs. The packed Key/scale stay local.
    group_ids = torch.empty((query_rows, local_ids.shape[-1]), dtype=local_ids.dtype, device=local_ids.device)
    dist.all_gather_into_tensor(group_ids, local_ids.contiguous(), group=group)
    return group_ids


def select_many(query, weights, pool_bf16, first_visible, *, tail, tp_shard=False):
    """Score Prefill rows, with TP sharding enabled by the caller for all-Prefill batches."""
    stream = torch.npu.current_stream(query.device)
    query_bf16 = query.to(torch.bfloat16).contiguous()
    weights = weights.contiguous()
    query_rows = query_bf16.shape[0]
    shard = _prefill_query_shard(query_rows, first_visible, tp_shard, min_queries=TP_SHARD_MIN_QUERIES)
    if shard is not None:
        group, slots = shard
        local_ids, _, offsets = _score_chunk(
            query_bf16[slots], weights[slots], pool_bf16, first_visible + slots.stop - 16, stream
        )
        group_ids = _gather_prefill_groups(local_ids, query_rows, group)
        used_k = (first_visible + query_rows - 17) // RATIO
        return merge_group_rows(group_ids, used_k, offsets, tail, RATIO, consume_groups=True)
    chunks = []
    lo = 0
    while lo < query.shape[0]:
        remaining = query.shape[0] - lo
        if remaining >= 2 * WIDE_SCORE_ROWS:
            # This range already satisfies the full-group causal mask. Reuse
            # the wide CANN launch for short histories as well.
            rows = remaining // WIDE_SCORE_ROWS * WIDE_SCORE_ROWS
        elif remaining >= WIDE_SCORE_ROWS:
            rows = WIDE_SCORE_ROWS
        else:
            rows = SCORE_ROWS if remaining >= SCORE_ROWS else 16
        hi = lo + rows
        # The right-down causal mask aligns the block's last query to its visible length.
        visible = first_visible + hi - 16
        groups, used_k, offsets = _score_chunk(query_bf16[lo:hi], weights[lo:hi], pool_bf16, visible, stream)
        chunks.append(groups)
        lo = hi
    # Each legal ID is smaller than its chunk's used_k, hence also smaller than the last used_k.
    group_ids = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return merge_group_rows(group_ids, used_k, offsets, tail, RATIO, consume_groups=True)


def pack_c8_li_rows(rows):
    """Recover E4M3 payload and per-row power-of-two scales from the HY4 IndexPool rows."""
    maxima = rows.abs().amax(dim=-1).float().clamp_min(indexpool_ops._MIN_AMAX)
    scales = torch.exp2(torch.ceil(torch.log2(maxima / indexpool_ops.FP8_MAX)))
    encoded = (rows.float() / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return encoded, scales


@lru_cache(maxsize=2048)
def c8_li_metadata(device, stream_handle, rows, used_k, residual, num_heads, head_dim, ratio, budget):
    from cann_ops_transformer.ops import quant_lightning_indexer_metadata

    lens = torch.full((1,), used_k, dtype=torch.int32, device=device)
    remainder = torch.full_like(lens, residual) if ratio != 1 else None
    plan = quant_lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        budget,
        1,
        seqused_k=lens,
        cmp_residual_k=remainder,
        batch_size=1,
        max_seqlen_q=rows,
        max_seqlen_k=used_k,
        layout_q=LAYOUT,
        layout_k=LAYOUT,
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return lens, remainder, plan


def _score_c8_chunk(query, weights, packed_pool, visible, stream, ratio, budget):
    from cann_ops_transformer.ops import quant_lightning_indexer

    rows = query.shape[0]
    num_heads, head_dim = query.shape[-2:]
    used_k, residual = divmod(visible - 1, ratio)
    lens, remainder, plan = c8_li_metadata(
        query.device, stream.npu_stream, rows, used_k, residual, num_heads, head_dim, ratio, budget
    )
    query_c8, query_scales = pack_c8_li_rows(query.to(torch.bfloat16))
    pool_c8, pool_scales = packed_pool
    groups, _ = quant_lightning_indexer(
        query_c8.unsqueeze(0),
        pool_c8[:used_k].view(1, used_k, 1, head_dim),
        weights.contiguous().unsqueeze(0),
        query_scales.unsqueeze(0),
        pool_scales[:used_k].view(1, used_k, 1),
        budget,
        1,
        seqused_k=lens,
        cmp_residual_k=remainder,
        metadata=plan,
        max_seqlen_q=rows,
        layout_q=LAYOUT,
        layout_k=LAYOUT,
        mask_mode=3,
        cmp_ratio=ratio,
    )
    offsets = offsets_for_stream(query.device, stream.npu_stream, ratio)
    return groups.view(rows, budget), used_k, offsets


def select_many_c8(query, weights, packed_pool, first_visible, *, tail, tp_shard=False, ratio=RATIO, budget=BUDGET):
    rows = query.shape[0]
    visible = first_visible + rows - 16
    stream = torch.npu.current_stream(query.device)
    # For shorter C8 chunks the collective can cost more than the saved QLI work.
    shard = _prefill_query_shard(rows, first_visible, tp_shard, min_queries=C8_TP_SHARD_MIN_QUERIES, ratio=ratio)
    if shard is None:
        groups, used_k, offsets = _score_c8_chunk(query, weights, packed_pool, visible, stream, ratio, budget)
    else:
        group, slots = shard
        local_ids, _, offsets = _score_c8_chunk(
            query[slots], weights[slots], packed_pool, first_visible + slots.stop - 16, stream, ratio, budget
        )
        groups = _gather_prefill_groups(local_ids, rows, group)
        used_k = (visible - 1) // ratio
        logger.info_once("HYV4 Prefill splits C8 LightningIndexer queries across TP ranks.")
    return merge_group_rows(groups, used_k, offsets, tail, ratio, consume_groups=True)


def select(query, weights, pool_bf16, visible_len, *, tail):
    group_ids, used_k, offsets = _score_chunk(
        query.to(torch.bfloat16).contiguous(),
        weights,
        pool_bf16,
        visible_len,
        torch.npu.current_stream(query.device),
    )
    return merge_group_rows(group_ids, used_k, offsets, tail, RATIO, consume_groups=True)
