# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 projections and IndexPool on the native paged attention backend."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast

import torch
import torch.distributed as dist
import torch_npu
from torch import nn
from torch.nn import functional as F
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION
from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, MLAAttentionSpec

from vllm_ascend import envs as ascend_envs
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm_ascend.models.hy_v4_flash.attention_utils import HY4MLACacheMixin
from vllm_ascend.models.hy_v4_flash.config import (
    PACKED_CACHE_FORMAT,
    PackedSlidingWindowSpec,
    has_cann_prefill_operators,
    is_decode_consumer,
    uses_decode_fusions,
    uses_eager_prefill_fusions,
    uses_prefill_ops,
)
from vllm_ascend.models.hy_v4_flash.hy4_keypool import keypool_enabled, pool_complete_groups, supports_decode_keypool
from vllm_ascend.ops.triton.hy_v4_flash import attention_geometry as indexpool_geometry_ops
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as triton_ops
from vllm_ascend.ops.triton.hy_v4_flash import build_indexpool_candidates as build_indexpool_candidates_ops
from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as encode_indexpool_fp8_ops
from vllm_ascend.ops.triton.hy_v4_flash import pool_norm as pool_norm_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import (
    ACL_FORMAT_ND,
    BATCH_VERIFY_MAX_QUERIES,
    BF16_QUERY_PROJECTION_LAYER,
    BUDGET,
    INDEX_DIM,
    MAX_FUSED_C8_READ_ROWS,
    MAX_FUSED_C8_WRITE_TOKENS,
    MAX_FUSED_INDEXPOOL_ROWS,
    POSITION_LANES,
    RATIO,
)
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import (
    is_decode_batch,
    is_prefill_batch,
    mla_attention_probs,
    mla_context,
    native_indexpool_rope,
    native_rms_norm,
    reuse_prefill_metadata,
)
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import PackedC8KV, dequantize_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import supports_paged_cache_copy
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import apply_indexpool_rope_factors, make_indexpool_rope_factors
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import head_bmm as _head_bmm
from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_packed_cache_rows
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.base import PreparedLinearInput as _PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg
from vllm_ascend.utils import attention_calculation_stream, maybe_trans_nz, npu_stream_switch

from .attention_backend import FlashAttentionBackend, FlashAttentionImpl, get_flash_attention_metadata
from .attention_backend import FlashAttentionMetadata as FlashAttentionMetadata
from .attention_backend import FlashMetadataBuilder as FlashMetadataBuilder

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
    return encode_indexpool_fp8_ops.round_prefill_fp8_rows(transformed, output_dtype=output_dtype).view_as(vectors)


def _compact_group_factors(factors, history, segments, ratio, count):
    """Pack first-token factors in assemble_index_pool_groups order, or decline inconsistent spans."""
    if ratio <= 0:
        return None
    parts = ([], [])
    width = factors[0].shape[0]
    history_rows = 0 if history is None else history[0].shape[0]
    used = total = 0
    for _, _, past, start, rows in segments:
        if rows <= 0 or rows % ratio or not 0 <= past < ratio or start < 0 or start + rows - past > width:
            return None
        total += rows // ratio
        end = start + rows - past
        if past:
            # A group crossing the chunk boundary starts at history[used], encoded as -1-used.
            if history is None or used >= history_rows:
                return None
            for dst, src in zip(parts, history):
                dst.append(src[used : used + 1])
            used += 1
            start += ratio - past
        if start < end:
            for dst, src in zip(parts, factors):
                dst.append(src[start:end:ratio])
    if not total or total != count or used != history_rows:
        return None
    return torch.cat(parts[0] + parts[1]).view(2, total, -1).unbind(0)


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
        decode_factor_cache=None,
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
                # The group starts are fixed by the block table and segment spans for this forward.
                # Reuse only the factors, never pooled vectors or cached KV from another layer.
                if (
                    history_context_key is not None
                    and vectors.ndim == 2
                    and group_map.numel() == vectors.shape[0]
                    and self.ratio == 4
                    and history_factors is not None
                    and is_950()
                ):
                    selected = reuse_prefill_metadata(
                        vectors.device,
                        ("index_pool_grouped_rope", key, history_context_key, self.ratio),
                        lambda: _compact_group_factors(
                            cache[key][1], history_factors, history_context_key[2], self.ratio, group_map.numel()
                        ),
                    )
                    if selected is not None:
                        logger.info_once("HYV4 Prefill reuses compact IndexPool RoPE tables.")
                        return apply_indexpool_rope_factors(vectors, selected, normalization=normalization)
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
        cos, sin = self._get_position_factors(positions, vectors.ndim == 3, decode, decode_factor_cache)
        nope, rotary = vectors.split((INDEX_DIM - self.rope_dim, self.rope_dim), dim=-1)
        rotary_fp32 = rotary.float()
        even, odd = rotary_fp32[..., ::2], rotary_fp32[..., 1::2]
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

    def _get_position_factors(self, positions, head_axis, decode, decode_factor_cache):
        if decode_factor_cache is None:
            return self._position_factors(positions, head_axis, decode)

        cache, selection = decode_factor_cache
        # The cache is local to the forward and stream. Key positions also depend on the request tile.
        decode_key = (
            "indexer_rope",
            selection,
            self.theta,
            self.rope_dim,
            tuple(self.sections or ()),
            self.interleaved,
            self.ratio,
            positions.shape,
            head_axis,
        )
        factor_table = cache.get("indexer_factors", cache)
        factors = factor_table.get(decode_key)
        if factors is None:
            factors = self._position_factors(positions, head_axis, decode)
            factor_table[decode_key] = factors
        else:
            logger.info_once("HY4 indexer factors reused")
        return factors

    def _position_factors(self, positions, head_axis, decode):
        inverse = self._decode_inverse_frequency if decode else None
        if inverse is None:
            inverse = self.theta ** (
                -torch.arange(0, self.rope_dim, 2, device=positions.device, dtype=torch.float32) / self.rope_dim
            )
            if decode:
                self._decode_inverse_frequency = inverse
        phase = positions.float().unsqueeze(-1) * inverse
        if positions.ndim == 2:
            if self.interleaved and decode:
                axis = self._decode_rope_axis
                if axis is None:
                    dims = torch.arange(self.rope_dim // 2, device=positions.device)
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
        if head_axis:
            phase = phase.unsqueeze(1)
        return phase.cos(), phase.sin()

    def _encode_fp8(self, vectors, *, full_graph, output_dtype=torch.float32):
        if is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name)):
            return encode_indexpool_fp8_ops.encode_indexpool_fp8_fused(vectors)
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
        return encode_indexpool_fp8_ops.indexpool_fp8(vectors)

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
        decode_factor_cache=None,
    ):
        query, weight = self.project_queries(hidden, q_c) if projected is None else projected
        rotated = self.rotate(
            query,
            positions,
            shared_positions=shared_positions,
            eager_prefill=shared_positions is not None,
            decode_factor_cache=decode_factor_cache,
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
        decode_factor_cache=None,
    ):
        groups = raw.shape[0] // self.ratio
        raw = raw[: groups * self.ratio].reshape(groups, self.ratio, INDEX_DIM)
        if not groups:
            return raw.new_empty((0, INDEX_DIM), dtype=torch.float32)
        decode_pool = is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
        if decode_pool:
            if (
                self.rope_dim == 64
                and group_map is None
                and supports_decode_keypool(raw, self.key_projection.weight, self.intra_group_ape, self.key_norm.weight)
            ):
                # Each completed group uses its first token's position, including all MRoPE axes.
                group_positions = positions[..., : groups * self.ratio : self.ratio]
                factors = self._get_position_factors(
                    group_positions, head_axis=False, decode=True, decode_factor_cache=decode_factor_cache
                )
                wk, gate = self.key_projection.weight.split(INDEX_DIM, dim=0)
                pooled = pool_complete_groups(
                    raw, wk, gate, self.intra_group_ape, gamma=self.key_norm.weight, eps=self.eps, rope=factors
                )
                return self._encode_fp8(pooled, full_graph=full_graph)
            pooled = pool_norm_ops.pool_norm(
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
            if (
                keypool_enabled()
                and is_950()
                and value_weight.is_contiguous()
                and gate_weight.is_contiguous()
                and self.intra_group_ape.is_contiguous()
            ):
                pooled = pool_complete_groups(raw, value_weight, gate_weight, self.intra_group_ape)
                inverse_norm = pool_norm_ops.token_key_norm_inverse(pooled, self.eps)
                normalization = (self.key_norm.weight, inverse_norm)
            else:
                raw_fp32 = raw.float()
                values = F.linear(raw_fp32, value_weight)
                probabilities = (F.linear(raw_fp32, gate_weight) + self.intra_group_ape).softmax(dim=1)
                if values.is_contiguous() and probabilities.is_contiguous():
                    pooled, inverse_norm = pool_norm_ops.pool_with_inverse_norm(values, probabilities, self.eps)
                    normalization = (self.key_norm.weight, inverse_norm)
        if not decode_pool and normalization is None:
            # Both projections consume the same FP32 input. Materialize it once in prefill.
            pooled = pool_norm_ops.pooled_keys(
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
            decode_factor_cache=decode_factor_cache,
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
            sortable = build_indexpool_candidates_ops.mask_group_ids(groups, sentinel, torch.float32)
        else:
            sortable = groups.masked_fill(groups < 0, sentinel).float()
        ordered = sortable.sort(dim=-1).values
    elif consume_groups and groups.device.type == "npu" and is_950() and 768 <= groups.shape[0] < 1872:
        # LI returns private group IDs. The out-of-place mask first clones them.
        ordered = groups.masked_fill_(groups < 0, sentinel).sort(dim=-1).values
    else:
        ordered = groups.masked_fill(groups < 0, sentinel).sort(dim=-1).values
    if use_fused:
        return build_indexpool_candidates_ops.expand_sorted_group_ids(ordered, sentinel, tail)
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
        return build_indexpool_candidates_ops.build_li_tail(positions)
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
    maxima = rows.abs().amax(dim=-1).float().clamp_min(indexpool_geometry_ops._MIN_AMAX)
    scales = torch.exp2(torch.ceil(torch.log2(maxima / indexpool_geometry_ops.FP8_MAX)))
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


logger = init_logger_ascend(__name__)

MAX_NATIVE_PREFILL_ROTARY_ROWS = 16384


@lru_cache(maxsize=8)
def _prefill_index_projection_stream(device):
    return torch.npu.Stream(device=device)


@lru_cache(maxsize=8)
def _prefill_output_gate_stream(device):
    return torch.npu.Stream(device=device)


class AscendHYV4FlashAttention(HY4MLACacheMixin, nn.Module, AttentionLayerBase):
    supports_dcp = False
    ops: Any
    _decode_key_projection: torch.Tensor | None

    def __init__(self, vllm_config, config, layer_idx, prefix, *, reuse_target=False):
        super().__init__()
        if config.kv_lora_rank != 512 or config.qk_rope_head_dim != config.swa_qk_rope_head_dim:
            raise ValueError("HY4 Flash requires latent512 and matching sparse/window rotary widths")
        if not (config.learnable_sink and config.gated_mla and config.gating_type == "elementwise"):
            raise ValueError("HY4 Flash requires learned sinks and elementwise MLA gates")
        if any(getattr(config, name, None) is not None for name in ("gate_lora_rank", "o_lora_rank")) or (
            config.gate_groups != 1 or config.o_groups != 1 or config.full_nope or not config.qk_norm
        ):
            raise ValueError("HY4 Flash requires normalized, ungrouped direct gate/output projections")
        self.use_cann_prefill = uses_prefill_ops(vllm_config) and not reuse_target
        self.use_eager_prefill_fusions = self.use_cann_prefill and uses_eager_prefill_fusions(vllm_config)
        self._prefill_input_projection = None
        self._prefill_shared_input_schemes = None
        self.use_pd_decode = is_decode_consumer(vllm_config)
        self._hy4_quant_prolog = None
        self.native_decode_attention = not reuse_target and uses_decode_fusions(vllm_config)
        self.decode_data_fusions = self.native_decode_attention and HAS_TRITON
        self.decode_index_pages = None
        self.decode_index_scales = None
        self.ops = cast(Any, triton_ops.PrefillAttentionOps if self.use_cann_prefill else triton_ops)
        self.layer_name = f"{prefix}.attn"
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.window = config.sliding_window
        self.max_model_len = vllm_config.model_config.max_model_len
        dim_prefix = "swa_" if self.is_window_layer else ""
        heads = getattr(config, f"{dim_prefix}num_attention_heads")
        self.local_heads = heads // get_tensor_model_parallel_world_size()
        self.nope_dim = getattr(config, f"{dim_prefix}qk_nope_head_dim")
        self.rope_dim = getattr(config, f"{dim_prefix}qk_rope_head_dim")
        self.v_dim = getattr(config, f"{dim_prefix}v_head_dim")
        self.latent_dim = config.kv_lora_rank
        self.scale = (self.nope_dim + self.rope_dim) ** -0.5
        self.kv_width = self.latent_dim + self.rope_dim
        self.use_fp8_cache = vllm_config.cache_config.cache_dtype == "fp8"
        has_fused_ops = self.use_cann_prefill or HAS_TRITON
        is_a5 = get_ascend_device_type() is AscendDeviceType.A5
        use_a5_c8 = has_fused_ops and self.use_fp8_cache and is_a5
        parallel = vllm_config.parallel_config
        tp2_pipeline_li = (
            parallel.tensor_parallel_size == 2
            and parallel.pipeline_parallel_size == 2
            and parallel.use_sequence_parallel_moe
        )
        tp4_li = (
            parallel.tensor_parallel_size == 4
            and not parallel.use_sequence_parallel_moe
            and not vllm_config.additional_config.get("enable_flashcomm1", False)
        )
        self.shard_prefill_li = (
            self.use_cann_prefill
            and use_a5_c8
            and vllm_config.model_config.enforce_eager
            and parallel.prefill_context_parallel_size == 1
            and (tp2_pipeline_li or tp4_li)
        )
        self.fuse_c8_write = use_a5_c8
        self.fuse_c8_qk = use_a5_c8 and not reuse_target and (self.latent_dim, self.rope_dim) == (512, 64)
        self.fuse_c8_prefill_window = self.use_cann_prefill and self.fuse_c8_qk
        index_ratio = config.compressed_indexer_compress_ratio
        index_budget = config.compressed_indexer_group_topk - 1
        c8_index_geometry = (
            0 < index_ratio <= 128 and (index_ratio & (index_ratio - 1)) == 0 and 0 < index_budget <= 2048
        )
        self.use_c8_prefill_li = (
            self.use_cann_prefill
            and is_a5
            and not self.is_window_layer
            and c8_index_geometry
            # IndexPool projections and its complete key history are replicated
            # across TP ranks. The main attention's local head count is separate.
            and (parallel.tensor_parallel_size == 1 or parallel.prefill_context_parallel_size == 1)
            and vllm_config.attention_config.indexer_kv_dtype in ("fp8", "fp8_e4m3")
            and has_cann_prefill_operators("quant_lightning_indexer", "quant_lightning_indexer_metadata")
        )
        self.use_expanded_window_prefill = (
            self.fuse_c8_prefill_window
            and self.is_window_layer
            and vllm_config.model_config.enforce_eager
            and self.window == 512
            and (self.local_heads, self.nope_dim, self.rope_dim, self.v_dim) == (64, 192, 64, 256)
            and has_cann_prefill_operators("flash_attn", "flash_attn_metadata")
        )
        self.reuse_window_query = self.use_expanded_window_prefill and ascend_envs.VLLM_ASCEND_HY4_REUSE_WINDOW_QUERY
        self.fuse_indexpool_select = use_a5_c8 and not reuse_target
        self.share_swa_c8_reads = use_a5_c8
        self.fuse_swa_q_norm = (
            self.is_window_layer
            and not reuse_target
            and get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION)
            and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        )
        self.fuse_attn_output_gate = (
            not reuse_target and has_fused_ops and get_ascend_device_type() is AscendDeviceType.A5
        )
        self.overlap_attn_output_gate = not reuse_target and get_ascend_device_type() is AscendDeviceType.A5
        self.use_eager_prefill_rotary = (
            self.use_cann_prefill
            and use_a5_c8
            and vllm_config.model_config.enforce_eager
            and hasattr(torch_npu, "npu_apply_rotary_pos_emb")
        )
        self.batch_verify_attention = use_a5_c8
        self.use_flashmla_window = (
            self.use_pd_decode
            and self.native_decode_attention
            and use_a5_c8
            and self.is_window_layer
            and self.window == 512
            and (self.local_heads, self.latent_dim, self.rope_dim) == (64, 512, 64)
            and vllm_config.cache_config.block_size in (64, 128)
            and 1 <= vllm_config.uniform_decode_query_len <= BATCH_VERIFY_MAX_QUERIES
            and not getattr(getattr(vllm_config, "scheduler_config", None), "disable_hybrid_kv_cache_manager", True)
            and has_cann_prefill_operators("flash_mla", "flash_mla_metadata")
        )
        self.flashmla_cache = None
        if self.use_flashmla_window:
            self._flashmla_capacity = vllm_config.scheduler_config.max_num_seqs
        self.kv_storage_width = C8_ROW_BYTES if self.use_fp8_cache else self.kv_width
        # Indexer keys and position lanes remain BF16 in either layout.
        index_element_width = 2 if self.use_fp8_cache else 1
        index_width = INDEX_DIM + POSITION_LANES
        self.token_storage_width = self.kv_storage_width + index_width * index_element_width
        ratio = config.compressed_indexer_compress_ratio
        # Use the same page size for SWA and sparse layers in this cache group.
        self.incremental_index_pool = (
            has_fused_ops and ratio > 0 and INDEX_DIM % ratio == 0 and vllm_config.cache_config.block_size % ratio == 0
        )
        self.cache_width = self.token_storage_width
        if self.incremental_index_pool:
            self.cache_width += INDEX_DIM // ratio * index_element_width
        self.kv_cache = torch.empty(0)
        self.topk_snapshot = None
        if not reuse_target:
            cache_layers = vllm_config.compilation_config.static_forward_context
            if self.layer_name in cache_layers:
                raise ValueError(f"Duplicate HYV4 Flash cache layer {self.layer_name}")
            cache_layers[self.layer_name] = self

        quant = vllm_config.quant_config
        hidden = config.hidden_size
        self.q_a_proj = ReplicatedLinear(
            hidden,
            config.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden,
            self.kv_width,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.latent_dim, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            config.q_lora_rank,
            heads * (self.nope_dim + self.rope_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        if not reuse_target and layer_idx == BF16_QUERY_PROJECTION_LAYER:
            # Keep the BF16 reconstruction from the checkpoint's block scales.
            self.q_b_proj.keep_block_fp8_weight_dense = True
        self.kv_b_proj = ColumnParallelLinear(
            self.latent_dim,
            heads * (self.nope_dim + self.v_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        # Absorbed MLA reads this projection's weight directly, as in DSV4.1 wo_a.
        self.kv_b_proj.skip_weight_nz_conversion = True
        self._expanded_window_kv_projection = None
        self.register_buffer("_decode_key_projection", None, persistent=False)
        self.register_buffer("_decode_value_projection", None, persistent=False)
        self.linear_gate = ColumnParallelLinear(
            hidden,
            heads * self.v_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            heads * self.v_dim,
            hidden,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.sequence_parallel_output = False
        rope_parameters = config.rope_parameters if reuse_target else config.rope_for_layer(layer_idx)
        self.rotary_emb = get_rope(
            self.rope_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters=rope_parameters,
            is_neox_style=False,
        )
        self._mrope_channel_bits = None
        if self.use_eager_prefill_rotary and HAS_TRITON and getattr(self.rotary_emb, "mrope_interleaved", False):
            from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import mrope_channel_bits

            self._mrope_channel_bits = mrope_channel_bits(self.rotary_emb.mrope_section)
        self.indexer = (
            None
            if self.is_window_layer or reuse_target
            else FlashIndexPool(
                config,
                quant,
                rope_parameters,
                f"{prefix}.indexer",
                metadata_layer_name=self.layer_name,
                fuse_fp8_encoding=use_a5_c8,
                fp8_encoder=self.ops.encode_indexpool_fp8,
                use_eager_fp8_encoding=(self.use_cann_prefill and use_a5_c8 and vllm_config.model_config.enforce_eager),
            )
        )
        requested_decode_li = (
            self.use_pd_decode
            and self.indexer is not None
            and vllm_config.attention_config.indexer_kv_dtype in ("fp8", "fp8_e4m3")
        )
        self.use_c8_decode_li = (
            requested_decode_li
            and is_a5
            and self.native_decode_attention
            and HAS_TRITON
            and self.incremental_index_pool
            and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            and c8_index_geometry
            and has_cann_prefill_operators("quant_lightning_indexer", "quant_lightning_indexer_metadata")
        )
        if requested_decode_li and not self.use_c8_decode_li:
            logger.info_once("HYV4 Flash Decode LIC8 requires the A5 IndexPool geometry, CP=1 and CANN QLI V2.")
        self.learnable_sink_param = make_attention_sink(self.local_heads, torch.float32)
        self.post_proj_norm = (
            RMSNorm(hidden, config.rms_norm_eps)
            if config.sandwich_norm and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )

    def get_attn_backend(self):
        return FlashAttentionBackend

    def bind_kv_cache(self, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        if isinstance(kv_cache, tuple) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        self.kv_cache = kv_cache

    def decode_index_cache_geometry(self, block_size: int) -> tuple[torch.dtype, int, torch.dtype | None] | None:
        """Return the decode index page dtype, compression ratio, and scale dtype."""
        indexer = getattr(self, "indexer", None)
        if (
            not getattr(self, "use_pd_decode", False)
            or indexer is None
            or not getattr(self, "incremental_index_pool", False)
        ):
            return None
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import supports_c8_page_layout

        ratio = indexer.ratio
        use_c8_index_pages = getattr(self, "use_c8_decode_li", False) and supports_c8_page_layout(block_size, ratio)
        if getattr(self, "use_c8_decode_li", False) and not use_c8_index_pages:
            logger.info_once(
                "HYV4 Flash falls back from paged LIC8 for page size %d and compression ratio %d.",
                block_size,
                ratio,
            )
        if not (
            use_c8_index_pages
            or (
                block_size == 64
                and getattr(self, "use_fp8_cache", False)
                and getattr(self, "fuse_indexpool_select", False)
                and (indexer.num_heads, ratio, indexer.budget) == (16, 4, 511)
            )
        ):
            return None
        pages_dtype = torch.float8_e4m3fn if use_c8_index_pages else torch.bfloat16
        scales_dtype = torch.float32 if use_c8_index_pages else None
        return pages_dtype, ratio, scales_dtype

    def get_kv_cache_config(self, vllm_config):
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

        geometry = dict(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.cache_width,
            dtype=torch.uint8 if self.use_fp8_cache else torch.bfloat16,
        )
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            return FullAttentionManager.layer_config(HiddenStateCacheSpec(**geometry))
        if self.is_window_layer:
            spec = PackedSlidingWindowSpec(
                **geometry,
                cache_dtype_str=PACKED_CACHE_FORMAT,
                sliding_window=self.window,
                extra_retained_tokens=int(vllm_config.kv_transfer_config is not None),
            )
            return SlidingWindowManager.layer_config(
                spec,
                sliding_window=self.window,
                # A P/D consumer can replay the final prefill token.
                extra_retained_tokens=spec.extra_retained_tokens,
            )
        return FullAttentionManager.layer_config(MLAAttentionSpec(**geometry, cache_dtype_str=PACKED_CACHE_FORMAT))

    def _project_query(self, hidden_states, q_a=None):
        if q_a is None:
            q_a = self.q_a_proj(hidden_states)[0]
        scheme = getattr(self.q_b_proj.quant_method, "quant_method", None)
        norm = self.q_a_layernorm
        if (
            isinstance(scheme, AscendFp8BlockLinearMethod)
            and scheme.use_mxfp8
            and scheme.mxfp8_method.group_size == 32
            and not any(getattr(self.q_b_proj, "mxfp8_tp_padding", (0, 0)))
            and q_a.device.type == "npu"
            and q_a.dtype == norm.weight.dtype == torch.bfloat16
        ):
            decode = (
                is_decode_batch(get_flash_attention_metadata(self.layer_name))
                and is_950()
                and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
            )
            if decode or (
                self.fuse_swa_q_norm
                and q_a.ndim == 2
                and q_a.numel() > 0
                and q_a.is_contiguous()
                and q_a.shape[-1] % 64 == 0
                and (getattr(norm, "bias", None) is None or not getattr(norm, "bias_loaded", True))
            ):
                if not decode:
                    logger.info_once("HYV4 Flash uses fused SWA query RMSNorm and MXFP8 activation quantization.")
                quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                    q_a,
                    norm.weight,
                    epsilon=norm.variance_epsilon,
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=scheme.mxfp8_method.dynamic_mx_quant_scale_alg,
                )
                q_c = None
                if (
                    decode
                    and self.indexer is not None
                    and not getattr(self, "_short_indexpool_capture", False)
                    and self.max_model_len > (self.indexer.budget + 1) * self.indexer.ratio
                ):
                    q_c = torch_npu.npu_rms_norm(q_a, norm.weight, norm.variance_epsilon)[0]
                return self.q_b_proj(PreparedLinearInput(quantized, scale, q_a.dtype))[0], q_c

        q_c = self.q_a_layernorm(q_a)
        return self.q_b_proj(q_c)[0], q_c

    def _can_fuse_output_gate(self, value: torch.Tensor) -> bool:
        scheme = getattr(self.o_proj.quant_method, "quant_method", None)
        return (
            isinstance(scheme, AscendFp8BlockLinearMethod)
            and scheme.use_mxfp8
            and scheme.mxfp8_method.group_size == 32
            and scheme.mxfp8_method.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.MAX_EXPONENT
            and not any(getattr(self.o_proj, "mxfp8_tp_padding", (0, 0)))
            and self.o_proj.input_is_parallel
            and getattr(self.o_proj, "custom_op", None) is None
            and value.device.type == "npu"
            and value.dtype == torch.bfloat16
            and value.ndim == 2
            and value.numel() > 0
            and value.shape[-1] % 64 == 0
        )

    def _project_output_gate(self, hidden_states: torch.Tensor, fuse_gate: bool) -> torch.Tensor:
        logits = self.linear_gate(hidden_states)[0]
        return logits if fuse_gate else logits.sigmoid()

    def _rotate_qk(self, positions, q_pe, k_pe):
        rope = self.rotary_emb
        if (
            self.use_eager_prefill_rotary
            and positions.ndim == 2
            and positions.shape[0] == 3
            and getattr(rope, "mrope_interleaved", False)
            and not rope.is_neox_style
            and rope.head_size == rope.rotary_dim == self.rope_dim == 64
            and q_pe.device.type == "npu"
            and q_pe.dtype == k_pe.dtype == torch.bfloat16
            and q_pe.shape[1] == self.local_heads * 64
            and k_pe.shape[1] == 64
            and 512 <= q_pe.shape[0] <= MAX_NATIVE_PREFILL_ROTARY_ROWS
            and positions.shape[1] == q_pe.shape[0]
        ):
            context = get_forward_context()
            metadata = context.attn_metadata
            batch = metadata.get(self.layer_name) if isinstance(metadata, dict) else None
            if is_prefill_batch(batch):
                stream = torch.npu.current_stream(q_pe.device)
                cache = context.additional_kwargs.setdefault("hy4_prefill_rotary", {})
                key = (rope, id(positions), q_pe.device, q_pe.dtype, stream.npu_stream)
                factors = cache.get(key)
                rows = q_pe.shape[0]
                if factors is None:
                    rotary_cache = rope._match_cos_sin_cache_dtype(q_pe)
                    if (
                        self._mrope_channel_bits is not None
                        and rotary_cache.is_contiguous()
                        and rotary_cache.shape[-1] == 64
                        and positions.dtype == torch.int64
                    ):
                        from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import gather_mrope_factors

                        cos, sin = gather_mrope_factors(rotary_cache, positions, self._mrope_channel_bits)
                    else:
                        from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope

                        cos, sin = rotary_cache[positions].chunk(2, dim=-1)
                        cos = apply_interleaved_rope(cos, rope.mrope_section)
                        sin = apply_interleaved_rope(sin, rope.mrope_section)
                        cos = cos.repeat_interleave(2, dim=-1).view(1, rows, 1, 64)
                        sin = sin.repeat_interleave(2, dim=-1).view(1, rows, 1, 64)
                    factors = (positions, cos, sin)
                    cache[key] = factors
                q, k = torch_npu.npu_apply_rotary_pos_emb(
                    q_pe.view(1, rows, self.local_heads, 64),
                    k_pe.view(1, rows, 1, 64),
                    factors[1],
                    factors[2],
                    layout="BSND",
                    rotary_mode="interleave",
                )
                return q.reshape_as(q_pe), k.reshape_as(k_pe)
        return rope(positions, q_pe, k_pe)

    def _can_reuse_window_query(self, q, *inputs):
        """Only reuse the fresh, unshared output of the inference-only Q projection."""
        # Keep the same large-batch regime as output-gate overlap.
        if not self.overlap_attn_output_gate or self.sequence_parallel_output or q.shape[0] < 2048:
            return False
        # Only these exact MXFP8 implementations produce a fresh, unpadded Q.
        projection = self.q_b_proj
        method = getattr(projection, "quant_method", None)
        if type(method) is not AscendLinearMethod:
            return False
        scheme = method.quant_method
        if type(scheme) is AscendFp8BlockLinearMethod:
            if not scheme.use_mxfp8:
                return False
            scheme = scheme.mxfp8_method
        if (
            type(scheme) is not AscendW8A8MXFP8DynamicLinearMethod
            or scheme.group_size != 32
            or any(getattr(projection, "mxfp8_tp_padding", (0, 0)))
            or getattr(projection, "custom_op", None) is not None
            or getattr(projection, "tp_size", 1) != 1
        ):
            return False
        # Hooks can retain the original projection. Never mutate it during capture or training.
        if (
            getattr(projection, "_forward_hooks", None)
            or getattr(nn.modules.module, "_global_forward_hooks", None)
            or self.topk_snapshot is not None
            or torch.is_grad_enabled()
            or q.requires_grad
            or torch.npu.is_current_stream_capturing()
            or not q.is_contiguous()
            or q.storage_offset() != 0
            or torch_npu.get_npu_format(q) != ACL_FORMAT_ND
        ):
            return False
        # A contiguous slice can still share a larger backing allocation.
        storage = q.untyped_storage()
        if storage.nbytes() != q.numel() * q.element_size():
            return False
        address = storage.data_ptr()
        return all(
            t is None or (isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() != address) for t in inputs
        )

    def forward(self, positions, hidden_states):
        """Project and rotate Q/K, then run paged attention and the output gate."""
        needs_meta = self.use_cann_prefill or self.fuse_attn_output_gate or self.overlap_attn_output_gate
        meta = get_flash_attention_metadata(self.layer_name) if needs_meta else None
        graph_decode = meta is not None and meta.decode_seq_lens is not None
        full_prefill = (
            self.use_cann_prefill
            and meta is not None
            and not graph_decode
            and is_prefill_batch(meta)
            and meta.query_start_loc[0] == 0
        )
        window_query = None
        quant_prolog = getattr(self, "_hy4_quant_prolog", None)
        if (
            quant_prolog is not None
            and graph_decode
            and hidden_states.dtype == torch.bfloat16
            and 0 < hidden_states.shape[0] <= quant_prolog["slots"].numel()
        ):
            from .quant_mla_prolog import project

            q_nope, q_pe, kv_c, k_pe = project(self, hidden_states)
            q_c = None
            logger.info_once("HY4 quant prolog active")
            q = q_nope
        else:
            q_a = None
            kv = None
            if full_prefill and hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16:
                if self._prefill_input_projection is not None:
                    q_a, kv = self._project_prefill_input(hidden_states, self._prefill_input_projection)
                elif self._prefill_shared_input_schemes is not None:
                    q_a, kv = self._project_prefill_shared_input(hidden_states)
            q, q_c = self._project_query(hidden_states) if q_a is None else self._project_query(hidden_states, q_a=q_a)
            if kv is None:
                kv = self.kv_a_proj_with_mqa(hidden_states)[0]
            q = q.reshape(-1, self.local_heads, self.nope_dim + self.rope_dim)
            if (
                full_prefill
                and cast(FlashAttentionMetadata, meta).query_start_loc[-1] == q.shape[0] > 0
                and self.use_eager_prefill_rotary
                and HAS_TRITON
                and q.device.type == "npu"
                and q.dtype == kv.dtype == torch.bfloat16
                and q.is_contiguous()
                and kv.is_contiguous()
                and 512 <= q.shape[0] <= MAX_NATIVE_PREFILL_ROTARY_ROWS
                and (self.nope_dim, self.latent_dim, self.rope_dim) == (192, 512, 64)
            ):
                if self.reuse_window_query and self._can_reuse_window_query(q, hidden_states, q_a, q_c, kv):
                    # Leave the non-rotary columns in place. RoPE still needs contiguous inputs.
                    window_query = q
                    q_nope = q[..., : self.nope_dim]
                    q_pe = q[..., self.nope_dim :].contiguous()
                    kv_c = kv[:, : self.latent_dim].contiguous()
                    k_pe = kv[:, self.latent_dim :].contiguous()
                else:
                    q_nope, q_pe, kv_c, k_pe = triton_ops.pack_attention_projections(q, kv, self.rope_dim)
            else:
                kv_c, k_pe = kv.split((self.latent_dim, self.rope_dim), -1)
                q_nope, q_pe = q.split((self.nope_dim, self.rope_dim), dim=-1)
            kv_c = self.kv_a_layernorm(kv_c)
        from vllm_ascend.ops.triton.hy_v4_flash.pack_attention_projections import pack_decode_rotary_inputs

        rotary_inputs = (
            pack_decode_rotary_inputs(q_pe, k_pe)
            if getattr(self, "decode_data_fusions", False) and graph_decode and torch.npu.is_current_stream_capturing()
            else None
        )
        if rotary_inputs is None:
            rotary_inputs = q_pe.reshape(q.shape[0], -1).contiguous(), k_pe.contiguous()
        q_pe, k_pe = self._rotate_qk(positions, *rotary_inputs)
        q_pe = q_pe.reshape(-1, self.local_heads, self.rope_dim)
        out_shape = (q.shape[0], self.local_heads * self.v_dim)
        out = hidden_states.new_empty(out_shape) if full_prefill else hidden_states.new_zeros(out_shape)
        fuse_gate = self.fuse_attn_output_gate and graph_decode and self._can_fuse_output_gate(out)
        prefill_overlap = self.use_cann_prefill and full_prefill and q.shape[0] >= 2048
        overlap_gate = (
            self.overlap_attn_output_gate and (graph_decode or prefill_overlap) and not self.sequence_parallel_output
        )
        if overlap_gate:
            if prefill_overlap:
                logger.info_once("HYV4 Prefill overlaps the output gate projection with paged attention.")
            else:
                logger.info_once("HYV4 Flash overlaps the output gate projection with paged decode attention.")
            main_stream = torch.npu.current_stream(hidden_states.device)
            gate_stream = (
                _prefill_output_gate_stream(hidden_states.device) if prefill_overlap else attention_calculation_stream()
            )
            gate_stream.wait_stream(main_stream)
            with npu_stream_switch(gate_stream, enabled=True):
                hidden_states.record_stream(gate_stream)
                gate = self._project_output_gate(hidden_states, fuse_gate)

        out = self._forward_paged(
            hidden_states,
            q_c,
            q_nope,
            q_pe,
            kv_c,
            k_pe,
            positions,
            out,
            reuse_prefill_output=full_prefill,
            window_query=window_query,
        )
        if overlap_gate:
            main_stream.wait_stream(gate_stream)
            gate.record_stream(main_stream)
        else:
            gate = self._project_output_gate(hidden_states, fuse_gate)

        if fuse_gate:
            native_decode = self.native_decode_attention and is_decode_batch(meta)
            gated = self._gate_quantized_input(out, gate, native_decode=native_decode)
        else:
            gated = out * gate
        output = self.o_proj(gated)[0]
        if self.sequence_parallel_output:
            output = sp_reduce_scatter(output)
        return self.post_proj_norm(output) if self.post_proj_norm is not None else output

    def _gate_quantized_input(self, value, logits, *, native_decode):
        """Prepare input for an MXFP8 output projection after gate fusion was selected."""
        if native_decode:
            logits = torch_npu.npu_format_cast(logits, ACL_FORMAT_ND).contiguous()
        elif (
            logits.dtype != value.dtype
            or not logits.is_contiguous()
            or torch_npu.get_npu_format(logits) != ACL_FORMAT_ND
        ):
            return value * logits.sigmoid()
        elif self.use_cann_prefill:
            logger.info_once("HYV4 Flash uses CANN DynamicMXQuant after the output gate.")
        else:
            logger.info_once("HYV4 Flash fuses the output gate and MXFP8 input quantization.")
        quantized, scale = self.ops.gate_dynamic_mx_quant(value, logits)
        return PreparedLinearInput(quantized, scale, value.dtype)

    def _forward_paged(
        self,
        hidden,
        q_c,
        q_nope,
        q_pe,
        kv_c,
        k_pe,
        positions,
        out,
        *,
        reuse_prefill_output=False,
        window_query=None,
    ):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or self.layer_name not in metadata:
            return out
        wait_for_kv_layer_from_connector(self.layer_name)
        output = FlashAttentionImpl.forward_paged(
            self,
            metadata[self.layer_name],
            hidden,
            q_c,
            q_nope,
            q_pe,
            kv_c,
            k_pe,
            positions,
            out,
            reuse_prefill_output=reuse_prefill_output,
            window_query=window_query,
        )
        # The single packed tensor includes IndexPool and position state.
        maybe_save_kv_layer_to_connector(self.layer_name, [self.kv_cache])
        return output

    def _write_cache_rows(self, cache, meta, hidden, kv_c, k_pe, positions, num_tokens, *, full_graph):
        slots = meta.slot_mapping[:num_tokens]
        use_fused_write = (
            self.fuse_c8_write
            and cache.device.type == "npu"
            and self.cache_width % torch.int32.itemsize == 0
            and (
                num_tokens <= MAX_FUSED_C8_WRITE_TOKENS
                or (not full_graph and meta.prefill_reqs and any(meta.prefill_reqs))
            )
        )
        keys = index_norm = None
        if self.indexer is not None:
            keys = self.indexer.token_key_projection(hidden[:num_tokens])[0]
            norm = self.indexer.token_key_norm
            if (
                HAS_TRITON
                and use_fused_write
                and self.use_cann_prefill
                and self.indexer.use_eager_fp8_encoding
                and not full_graph
                and is_prefill_batch(meta)
                and cache.is_contiguous()
                and keys.dtype == norm.weight.dtype == torch.bfloat16
                and keys.is_contiguous()
                and norm.weight.is_contiguous()
                and keys.shape == (num_tokens, INDEX_DIM)
                and 512 <= num_tokens <= 4096
            ):
                from vllm_ascend.ops.triton.hy_v4_flash.pool_norm import token_key_norm_inverse

                index_norm = (norm.weight, token_key_norm_inverse(keys, norm.eps))
            else:
                keys = (native_rms_norm(keys, norm) if is_decode_batch(meta) else norm(keys)).bfloat16()
        if use_fused_write:
            payload, scales = self._quantize_c8(kv_c[:num_tokens])
            if (
                full_graph
                and getattr(self, "flashmla_cache", None) is not None
                and meta.flashmla_request_slots is not None
            ):
                from .flashmla import write_cache

                write_cache(self, meta, payload, k_pe[:num_tokens], scales)
            if index_norm is not None:
                return self.ops.write_c8_rows(
                    cache,
                    slots,
                    payload,
                    k_pe[:num_tokens],
                    scales,
                    keys,
                    positions[..., :num_tokens],
                    index_norm=index_norm,
                )
            # Slot writes are independent. Keep the kernel's tile bound when
            # the scheduler gives this rank a larger prefill batch.
            for start in range(0, num_tokens, MAX_FUSED_C8_WRITE_TOKENS):
                stop = min(start + MAX_FUSED_C8_WRITE_TOKENS, num_tokens)
                self.ops.write_c8_rows(
                    cache,
                    slots[start:stop],
                    payload[start:stop],
                    k_pe[start:stop],
                    scales[start:stop],
                    None if keys is None else keys[start:stop],
                    positions[..., start:stop],
                )
        else:
            kv = self._pack_kv(kv_c[:num_tokens], k_pe[:num_tokens])
            write_packed_cache_rows(cache, slots, kv, keys, positions)
            if (
                full_graph
                and getattr(self, "flashmla_cache", None) is not None
                and meta.flashmla_request_slots is not None
            ):
                from .flashmla import write_packed

                write_packed(self, meta, kv)
        return keys

    def attend_paged_c8(self, query, cache, table, block_size, selected, seq_lens):
        """Read 656-byte records directly from IndexPool pages or defer to compact attention."""
        if not (
            self.use_pd_decode and self.native_decode_attention and self.use_fp8_cache and self.indexer is not None
        ):
            return None
        sink = self.learnable_sink_param
        if selected.ndim != 3 or not (64 <= block_size <= 4096 and block_size % 64 == 0) or not is_950():
            return None
        batch, slots, width = selected.shape
        if not (
            slots in (1, 6)
            and 0 < batch * slots <= 768
            and width == 2048
            and query.shape == (batch * slots, 32, 576)
            and query.dtype == torch.bfloat16
            and query.device.type == "npu"
            and cache.ndim == 2
            and cache.shape[1] == 1000
            and cache.shape[0] % block_size == 0
            and 0 < cache.shape[0] <= 2**31 - 1
            and cache.dtype == torch.uint8
            and cache.is_contiguous()
            and selected.dtype in (torch.int32, torch.int64)
            and table.ndim == 2
            and table.shape[0] == batch
            and 0 < table.shape[1] <= 16384
            and table.dtype == torch.int32
            and sink is not None
            and sink.shape == (32,)
            and sink.dtype == torch.float32
            and query.device == cache.device == table.device == selected.device == sink.device
        ):
            return None
        # select_pages already encoded causal visibility and padding in the IDs. Passing
        # sequence lengths as compact lengths would incorrectly discard live slots after holes.
        if selected.dtype == torch.int64:  # Legacy selection only. PKI already returns INT32.
            selected = selected.int()
        context = torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
            query.reshape(batch, slots, 32, 576),
            cache.view(-1, block_size, 1, 1000),
            selected.unsqueeze(2),
            sink,
            self.scale,
            None,
            block_table=table.contiguous(),
        )
        return context.view(batch * slots, 32, 512)

    def _gather_attention_rows(self, cache, block_table, block_size, positions, *, mask_padding=False):
        # Keep small reads fused, including shared sliding-window histories.
        # Large decode reads use the existing bulk path; negative indices still
        # go through its clamp-and-mask handling below.
        use_bulk_decode_read = (
            cache.device.type == "npu"
            and self.use_pd_decode
            and self.ops is triton_ops
            and positions.numel() > MAX_FUSED_C8_READ_ROWS
        )
        if (
            self.use_fp8_cache
            and (self.use_cann_prefill or HAS_TRITON)
            and cache.device.type == "npu"
            and cache.shape[-1] % 4 == 0
            and (mask_padding or positions.numel() <= MAX_FUSED_C8_READ_ROWS)
            and not use_bulk_decode_read
        ):
            return self.ops.gather_c8_rows(cache, block_table, block_size, positions)
        logical = positions.clamp_min(0) if mask_padding else positions
        rows = self._gather(cache, block_table, block_size, logical, slice(self.kv_storage_width))
        rows = dequantize_c8_rows(rows) if self.use_fp8_cache else rows
        return rows.masked_fill(positions[..., None] < 0, 0) if mask_padding else rows

    def _read_index_rows(self, cache, block_table, block_size, logical, position_ndim):
        index_columns = slice(self.kv_storage_width, self.token_storage_width)
        rows = self._gather(cache, block_table, block_size, logical, index_columns).flatten(0, -2)
        if self.use_fp8_cache:
            rows = rows.view(torch.bfloat16)
        coords = rows[:, INDEX_DIM:].contiguous().view(torch.int64)
        return rows[:, :INDEX_DIM], coords[:, 0] if position_ndim == 1 else coords.T

    def _read_partial_index_group(
        self,
        cache,
        table,
        block_size,
        first_token,
        end_token,
        position_ndim,
        *,
        prefill,
    ):
        if (
            prefill
            and self.use_cann_prefill
            and self.use_fp8_cache
            and 0 <= first_token < end_token <= table.numel() * block_size
        ):
            from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import read_index_history

            if supports_paged_cache_copy(cache, table, block_size):
                return read_index_history(
                    cache,
                    table,
                    block_size,
                    first_token,
                    end_token - first_token,
                    self.kv_storage_width,
                    position_ndim,
                )
        logical = torch.arange(first_token, end_token, device=cache.device)
        return self._read_index_rows(cache, table, block_size, logical, position_ndim)

    def _update_index_pool(self, cache, block_size, meta, keys, positions):
        indexer = cast(FlashIndexPool, self.indexer)
        ratio = indexer.ratio
        segments = []
        eager_prefill = self.use_cann_prefill and is_prefill_batch(meta)
        for request, seq_len in enumerate(meta.seq_lens):
            start, stop = meta.query_start_loc[request : request + 2]
            if start == stop:
                continue
            context_len = seq_len - (stop - start)
            first_group, end_group = context_len // ratio, seq_len // ratio
            if first_group == end_group:
                continue
            # A partial group starts in the cache and ends in the current batch.
            first_token = first_group * ratio
            past = max(0, context_len - first_token)
            first_new = start + max(0, first_token - context_len)
            segments.append((request, first_token, past, first_new, (end_group - first_group) * ratio))
        if not segments:
            return

        _, _, first_past, first_new, _ = segments[0]
        shared = eager_prefill and len(segments) == 1 and first_past == 0
        if (
            # Limit the mapped path to partial groups. Computing a full shared
            # factor table on a cache miss can add latency to a no-history batch.
            eager_prefill
            and any(past for _, _, past, _, _ in segments)
            and indexer.use_eager_fp8_encoding
            and self.use_fp8_cache
            and ratio == 4
            and indexer.rope_dim == 64
            and keys.shape[1] == INDEX_DIM == 128
            and keys.dtype is torch.bfloat16
            and keys.is_contiguous()
            and keys.device == cache.device == positions.device
            and positions.dtype == torch.int64
            and positions.ndim in (1, 2)
            and (positions.ndim == 1 or (positions.shape[0] == 3 and indexer.sections))
            and sum(count // ratio for _, _, _, _, count in segments) <= 4096
            and self.kv_storage_width % 8 == 0
            and cache.storage_offset() % 8 == 0
            and all(
                new + count - past <= min(keys.shape[0], positions.shape[-1])
                and (not past or first + past <= meta.block_table.shape[-1] * block_size)
                for _, first, past, new, count in segments
            )
        ):
            assemble = supports_paged_cache_copy(cache, meta.block_table[segments[0][0]], block_size)
        else:
            assemble = False

        if assemble:
            from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import assemble_index_pool_groups

            raw, group_map, history_positions = assemble_index_pool_groups(
                cache,
                meta.block_table,
                block_size,
                self.kv_storage_width,
                keys,
                positions.ndim,
                segments,
            )
            pooled = indexer.encode_keys(
                raw,
                history_positions,
                eager_prefill=True,
                shared_positions=positions,
                group_map=group_map,
                # Layer sidecars record identical positions for these request
                # tokens within the same KV cache group and forward step.
                history_context_key=(id(meta.block_table), block_size, tuple(segments)),
            )
        else:
            raw_keys, key_positions = [], []
            for request, first_token, past, new, rows in segments:
                end = new + rows - past
                current_keys, current_positions = keys[new:end], positions[..., new:end]
                if past:
                    previous_keys, previous_positions = self._read_partial_index_group(
                        cache,
                        meta.block_table[request],
                        block_size,
                        first_token,
                        first_token + past,
                        positions.ndim,
                        prefill=eager_prefill,
                    )
                    current_keys = torch.cat((previous_keys, current_keys), dim=0)
                    current_positions = torch.cat((previous_positions, current_positions), dim=-1)
                raw_keys.append(current_keys)
                key_positions.append(current_positions)
            if eager_prefill:
                raw = raw_keys[0] if len(raw_keys) == 1 else torch.cat(raw_keys)
                key_pos = key_positions[0] if len(key_positions) == 1 else torch.cat(key_positions, dim=-1)
                pooled = indexer.encode_keys(
                    raw,
                    key_pos,
                    eager_prefill=True,
                    shared_positions=positions if shared else None,
                    position_start=first_new if shared else 0,
                )
            else:
                pooled = indexer.encode_keys(torch.cat(raw_keys), torch.cat(key_positions, dim=-1))

        offset = 0
        for request, first_token, _, _, rows in segments:
            count = rows // ratio
            group_keys = pooled[offset : offset + count]
            table = meta.block_table[request]
            first_group = first_token // ratio
            # The eager Prefill replay seeds all received pages afterwards.
            sidecar = (
                {"c8_pages": (self.decode_index_pages, self.decode_index_scales)}
                if self.decode_index_scales is not None and meta.prefill_reqs and not meta.prefill_reqs[request]
                else {}
            )
            self.ops.copy_pool_keys(
                cache,
                table,
                group_keys,
                first_group,
                block_size,
                ratio,
                write=True,
                **sidecar,
            )
            offset += count

    def _prepare_prefill_input_projection(self):
        query, kv = self.q_a_proj, self.kv_a_proj_with_mqa

        def mx_scheme(layer):
            scheme = getattr(layer.quant_method, "quant_method", None)
            if isinstance(scheme, AscendFp8BlockLinearMethod):
                return scheme.mxfp8_method if scheme.use_mxfp8 else None
            return scheme

        schemes = mx_scheme(query), mx_scheme(kv)
        if not all(
            isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod)
            and scheme.group_size == 32
            and layer.bias is None
            and layer.weight.device.type == "npu"
            and layer.weight.ndim == 2
            and layer.weight.dtype == torch.float8_e4m3fn
            and layer.weight_scale.dtype == torch.uint8
            for layer, scheme in zip((query, kv), schemes)
        ):
            return None, None

        q_scheme, kv_scheme = schemes
        if (
            q_scheme.dynamic_mx_quant_scale_alg != kv_scheme.dynamic_mx_quant_scale_alg
            or query.weight.shape[0] != kv.weight.shape[0]
        ):
            return None, None

        q_padding = getattr(query, "mxfp8_tp_padding", (0, 0))
        kv_padding = getattr(kv, "mxfp8_tp_padding", (0, 0))
        if q_padding != kv_padding:
            return None, None
        if any(q_padding):
            # Keep each projection's weight layout and reuse only the identically padded activation.
            if any(getattr(layer, "custom_op", None) is not None for layer in (query, kv)):
                return None, None
            return None, schemes

        weights = (
            weight
            if torch_npu.get_npu_format(weight) == ACL_FORMAT_ND
            else torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
            for weight in (query.weight, kv.weight)
        )
        packed = torch.cat(tuple(weight.view(torch.uint8) for weight in weights), dim=1).view(torch.float8_e4m3fn)
        packed = maybe_trans_nz(packed, customize_dtype=torch.float8_e4m3fn)
        scale = torch.cat((query.weight_scale, kv.weight_scale), dim=1)
        logger.info_once("HYV4 Flash uses one MXFP8 Prefill projection for Q and KV inputs.")
        return (packed, scale, q_scheme.dynamic_mx_quant_scale_alg, (query.output_size, kv.output_size)), None

    def _project_prefill_shared_input(self, hidden_states):
        q_scheme, kv_scheme = cast(tuple[Any, Any], self._prefill_shared_input_schemes)
        query, kv = self.q_a_proj, self.kv_a_proj_with_mqa
        prepared = q_scheme.prepare_input_for_overlap(query, hidden_states)
        assert prepared is not None
        return q_scheme.apply(query, prepared), kv_scheme.apply(kv, prepared)

    @staticmethod
    def _project_prefill_input(hidden_states, prepared):
        weight, weight_scale, scale_alg, sizes = prepared
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg
        )
        combined = torch_npu.npu_quant_matmul(
            quantized,
            weight,
            weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=hidden_states.dtype,
            group_sizes=[1, 1, 32],
        )
        q_a, kv = combined.split(sizes, dim=1)
        return q_a.contiguous(), kv.contiguous()

    def process_weights_after_loading(self):
        if self.use_flashmla_window and self.kv_b_proj.weight.device.type == "npu":
            from .flashmla import initialize_cache

            initialize_cache(self, self._flashmla_capacity, self.kv_b_proj.weight.device)
        if self.use_eager_prefill_fusions:
            self._prefill_input_projection, self._prefill_shared_input_schemes = (
                self._prepare_prefill_input_projection()
            )
        if not (self.use_pd_decode or self.use_cann_prefill) or self.kv_b_proj.weight.device.type != "npu":
            return
        wk, wv = self._kv_b_weights()
        if self.use_expanded_window_prefill and wk.dtype == wv.dtype == torch.bfloat16:
            # Project straight into the FlashAttn K and V layouts. The final
            # 64 K channels are filled with the position features at runtime.
            key_weight = torch.nn.functional.pad(wk, (0, 0, 0, self.rope_dim))
            self._expanded_window_kv_projection = (key_weight.flatten(0, 1), wv.contiguous().flatten(0, 1))
        wv = wv.transpose(1, 2)
        if self._decode_key_projection is None:
            self._decode_key_projection = wk.contiguous()
            self._decode_value_projection = wv.contiguous()
            logger.info_once("HYV4 Flash prepacked KV projection weights.")
        else:
            # Captured graphs retain these addresses across weight reloads.
            assert self._decode_value_projection is not None
            self._decode_key_projection.copy_(wk)
            self._decode_value_projection.copy_(wv)
        if self.use_pd_decode and self.native_decode_attention and self.is_window_layer and is_950():
            from .quant_mla_prolog import prepare

            self._hy4_quant_prolog = prepare(self, self._hy4_quant_prolog)
            if self._hy4_quant_prolog is not None:
                logger.info_once("Quant MLA SWA prepared")

    def _attend(self, query, selected, kv_selected, wv, out):
        if self.use_fp8_cache:
            kv_selected = dequantize_c8_rows(kv_selected)
        self._attend_decoded(query, selected, kv_selected, wv, out)

    def _attend_decoded(
        self,
        query,
        selected,
        kv_selected,
        wv,
        out=None,
        *,
        split_pv=False,
        scores=None,
        query_fp32=None,
        fuse_prefill_logits=False,
    ):
        if isinstance(kv_selected, (PackedC8KV, tuple)):
            context = mla_context(
                query,
                selected,
                kv_selected,
                self.learnable_sink_param,
                self.scale,
                scores=scores,
                query_fp32=query_fp32,
            )
            value = _head_bmm(context, wv)
            if out is None:
                return value
            out.copy_(value.reshape_as(out))
            return
        attention_query = query if query_fp32 is None else query_fp32
        if fuse_prefill_logits:
            from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import build_mla_logits

            scores = torch.bmm(attention_query.float(), kv_selected.float().transpose(1, 2))
            if torch_npu.get_npu_format(scores) != ACL_FORMAT_ND:
                scores = torch_npu.npu_format_cast(scores, ACL_FORMAT_ND)
            logits = build_mla_logits(scores, selected, self.learnable_sink_param, self.scale)
            # Keep the same FP32 softmax and PV reductions as the eager path.
            probs = logits.softmax(dim=-1)[..., :-1]
        elif scores is not None:
            logits = self.ops.build_mla_logits(scores, selected, self.learnable_sink_param, self.scale)
            # Use the reference FP32 softmax reduction before discarding the sink.
            probs = logits.softmax(dim=-1)[..., :-1]
        else:
            probs = mla_attention_probs(
                attention_query,
                kv_selected,
                selected,
                self.learnable_sink_param,
                self.scale,
            )
        values = kv_selected[..., : self.latent_dim].float()
        if split_pv:
            # The batched FP32 PV kernel changes the 2048-wide reduction order.
            context = torch.cat([torch.bmm(p, v) for p, v in zip(probs.split(1), values.split(1))])
        else:
            context = torch.bmm(probs, values)
        context = context.to(query.dtype)
        value = _head_bmm(context, wv)
        if out is None:
            return value
        out.copy_(value.reshape_as(out))


class PreparedLinearInput(_PreparedLinearInput):
    """Keep HY4's prepared activation/scale pair intact in upstream linears."""

    @property
    def ndim(self):
        return self.quantized.ndim

    def is_contiguous(self):
        return False
