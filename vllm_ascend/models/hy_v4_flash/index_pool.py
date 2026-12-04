# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash IndexPool projections and key encoding."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950

from . import attention_ops as triton_ops
from .attention_metadata import get_flash_attention_metadata
from .attention_ops import MAX_FUSED_INDEXPOOL_ROWS, is_decode_batch, native_indexpool_rope, reuse_prefill_metadata
from .indexer import FP8_MAX, INDEX_DIM


def indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Hadamard transform and E4M3 row rounding."""
    x = vectors.float()
    width = x.shape[-1]
    stride = 1
    while stride < width:
        left, right = x.reshape(-1, 2, stride).unbind(1)
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * width**-0.5
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-4) / FP8_MAX)))
    magnitude = (x / scale).abs().clamp_max(FP8_MAX)
    # E4M3FN has three mantissa bits and subnormals spaced at 2**-9.
    unit = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
    return (magnitude / unit).round() * unit * x.sign() * scale


def pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps):
    values = F.linear(raw.float(), value_weight)
    gates = F.linear(raw.float(), gate_weight)
    pooled = (values * (gates + ape).softmax(dim=1)).sum(dim=1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight, eps).to(raw.dtype)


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
    from .indexer_prefill import round_prefill_fp8_rows

    stream = torch.npu.current_stream(vectors.device)
    basis = _indexpool_hadamard_basis(vectors.device, stream.npu_stream)
    transformed = torch.mm(vectors.view(-1, INDEX_DIM), basis, out_dtype=torch.float32)
    return round_prefill_fp8_rows(transformed, output_dtype=output_dtype).view_as(vectors)


class FlashIndexPool(nn.Module):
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
        self.key_value_projection = nn.Linear(INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32)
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
            from .indexer_prefill import apply_factors, make_factors

            stream = torch.npu.current_stream(vectors.device).npu_stream
            sections = tuple(self.sections) if self.sections else None
            if shared_positions is None:
                factors = make_factors(positions, self.theta, self.rope_dim, sections, self.interleaved, stream)
                return apply_factors(vectors, factors, normalization=normalization)
            cache = get_forward_context().additional_kwargs.setdefault("hy4_index_pool_rope", {})
            key = (id(shared_positions), self.theta, self.rope_dim, sections, self.interleaved, vectors.device, stream)
            if key not in cache:
                factors = make_factors(shared_positions, self.theta, self.rope_dim, sections, self.interleaved, stream)
                cache[key] = (shared_positions, factors)
            if group_map is not None:
                history_factors = None
                if positions.shape[-1]:

                    def make_history_factors():
                        return make_factors(positions, self.theta, self.rope_dim, sections, self.interleaved, stream)

                    if history_context_key is None:
                        history_factors = make_history_factors()
                    else:
                        history_factors = reuse_prefill_metadata(
                            vectors.device, ("index_pool_history_rope", key, history_context_key), make_history_factors
                        )
                return apply_factors(
                    vectors,
                    cache[key][1],
                    group_map=group_map,
                    history_factors=history_factors,
                    normalization=normalization,
                )
            return apply_factors(vectors, cache[key][1], position_start, position_step, normalization=normalization)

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
            from .indexer import encode_indexpool_fp8_fused

            return encode_indexpool_fp8_fused(vectors)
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
        return indexpool_fp8(vectors)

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
            from .indexer import pool_norm

            if not hasattr(self, "_decode_pool_projection"):
                self._decode_pool_projection = torch.cat(
                    (self.key_value_projection.weight, self.key_gate_projection.weight),
                    0,
                ).contiguous()
            pooled = pool_norm(
                raw,
                self._decode_pool_projection,
                self.intra_group_ape,
                self.key_norm.weight,
                self.eps,
            )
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
            from .indexer_prefill import pool_with_inverse_norm

            raw_fp32 = raw.float()
            values = self.key_value_projection(raw_fp32)
            probabilities = (self.key_gate_projection(raw_fp32) + self.intra_group_ape).softmax(dim=1)
            if values.is_contiguous() and probabilities.is_contiguous():
                pooled, inverse_norm = pool_with_inverse_norm(values, probabilities, self.eps)
                normalization = (self.key_norm.weight, inverse_norm)
        if not decode_pool and normalization is None:
            # Both projections consume the same FP32 input. Materialize it once in prefill.
            pooled = pooled_keys(
                raw.float() if eager_prefill else raw,
                self.key_value_projection.weight,
                self.key_gate_projection.weight,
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
