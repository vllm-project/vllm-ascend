# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Projected HYV4 sparse MLA. The model owns Q, RoPE, the gate and O projections."""

from dataclasses import replace

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadata
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionMetadataBuilder, MLAAttentionImpl
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.shardq import build_shardq_split, get_shardq_settings
from vllm.v1.kv_cache_interface import compute_layer_kv_cache_shape_bytes

# One FP32 scale per E4M3 block, followed by the unquantized BF16 RoPE vector.
_FP8_BLOCK = 128
_LATENT_DIM = 512
_ROPE_DIM = 64
_ROPE_OFFSET = _LATENT_DIM + (_LATENT_DIM // _FP8_BLOCK) * 4
_ROW_BYTES = _ROPE_OFFSET + _ROPE_DIM * 2
_MQA_CHUNK_SIZE = 32


def _pow2(exponent: torch.Tensor) -> torch.Tensor:
    # TODO(vllm-project/vllm-ascend#26725): A2 lacks native FP8 casts and
    # exp2 is approximate even for integers. Drop the software codec once
    # the device casts reproduce E4M3FN tie rounding and scale bytes.
    return ((exponent.to(torch.int32) + 127) * (1 << 23)).view(torch.float32)


def quantize_e4m3(x: torch.Tensor, *, indexer: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode finite values on A2, which lacks native float8 casts. One scale per 128 entries."""
    group = x.float().unflatten(-1, (-1, _FP8_BLOCK))
    amax = group.abs().amax(-1, keepdim=True)
    peak = amax.clamp_min(1e-4 if indexer else 448e-4)
    scale = _pow2(torch.round(torch.log2(peak / 448)))
    scale = torch.where(peak > 448 * scale, 2 * scale, scale)
    values = (group.abs() / scale).clamp_max(448)
    exponent = torch.round(torch.log2(values.clamp_min(2**-6)))
    exponent = (exponent - (values < _pow2(exponent)).float()).clamp_min(-6)
    # Round before packing, including subnormal values and mantissa carry.
    code = torch.round(values * _pow2(3 - exponent)) + (exponent + 6) * 8
    packed = (code + torch.signbit(group).float() * 128).to(torch.uint8)
    return packed.flatten(-2), scale.squeeze(-1)


def dequantize_e4m3(code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    bits = code.float()
    magnitude = bits.remainder(128)
    exponent = (magnitude / 8).floor().clamp_min(1)
    value = (magnitude - (exponent - 1) * 8) * _pow2(exponent - 10)
    value = torch.where(bits >= 128, -value, value)
    return (value.unflatten(-1, (-1, _FP8_BLOCK)) * scale.unsqueeze(-1)).flatten(-2)


def pack_cache(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    codes, scales = quantize_e4m3(latent)
    return torch.cat(
        (codes, scales.contiguous().view(torch.uint8), rope.reshape(len(latent), -1).contiguous().view(torch.uint8)), -1
    )


def unpack_cache(rows: torch.Tensor) -> torch.Tensor:
    latent = dequantize_e4m3(
        rows[..., :_LATENT_DIM], rows[..., _LATENT_DIM:_ROPE_OFFSET].contiguous().view(torch.float32)
    )
    return torch.cat((latent.bfloat16(), rows[..., _ROPE_OFFSET:].contiguous().view(torch.bfloat16)), -1)


def cache_tensor(cache):
    return cache[0] if isinstance(cache, tuple) else cache


def write_rows(cache, slots, rows):
    cache = cache_tensor(cache)
    slots = slots.flatten()[: len(rows)]
    # BlockPool reserves block zero as the null block. Keep padding writes
    # shape-static for graph replay, preserving the contents of its first row.
    ids = slots.clamp_min(0).long()
    values = torch.where((slots < 0)[:, None], cache[0, 0], rows[: len(slots)])
    # Keep the outer page stride: a hybrid cache may pad the pages.
    cache[ids // cache.shape[1], ids % cache.shape[1]] = values


def read_context(cache, metadata):
    cache = cache_tensor(cache)
    pages = (metadata.max_seq_len + metadata.block_size - 1) // metadata.block_size
    table = metadata.block_table[: metadata.num_reqs, :pages].long()
    return cache.index_select(0, table.clamp(0, cache.shape[0] - 1).flatten()).view(
        metadata.num_reqs, -1, cache.shape[-1]
    )[:, : metadata.max_seq_len]


def sparse_mqa(q, kv, topk, req, scale, sinks):
    # Limit the temporary gathered KV to a small slice of queries.
    result = []
    for start in range(0, q.shape[0], _MQA_CHUNK_SIZE):
        sl = slice(start, start + _MQA_CHUNK_SIZE)
        index = topk[sl]
        selected = kv[req[sl, None].long(), index.clamp_min(0).long()]
        scores = torch.bmm(q[sl], selected.transpose(1, 2)).float() * scale
        scores.masked_fill_(index[:, None, :] < 0, -torch.inf)
        if sinks is not None:
            scores = torch.cat((scores, sinks.view(1, -1, 1).expand(len(scores), -1, 1)), -1)
        probs = scores.softmax(-1)[..., : index.size(1)].nan_to_num()
        result.append(torch.bmm(probs.to(q.dtype), selected[..., :_LATENT_DIM]))
    return torch.cat(result)


class HYV4MetadataBuilder(AttentionMetadataBuilder[SparseMLACommonMetadata]):
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.topk = vllm_config.model_config.hf_text_config.index_topk
        layers = vllm_config.compilation_config.static_forward_context
        self.shard, _ = get_shardq_settings([layers[name] for name in layer_names])
        self._init_reorder_batch_threshold(1)
        # A captured graph keeps the address after per-step metadata expires.
        # Single-token decode uses the same row-to-request map at every replay.
        self._decode_req_ids = torch.arange(vllm_config.scheduler_config.max_num_seqs, dtype=torch.int32, device=device)

    def build_for_cudagraph_capture(self, common_attn_metadata):
        m = self.build(0, common_attn_metadata)
        if m.max_query_len != 1 or m.num_reqs != m.num_actual_tokens:
            raise NotImplementedError("HYV4 graph capture requires one token per request.")
        m.req_id_per_token = self._decode_req_ids[: m.num_reqs]
        # Capture once for a fixed number of one-token queries. The page
        # table, slot mapping and device sequence lengths change on replay.
        m.max_seq_len = min(
            self.vllm_config.model_config.max_model_len,
            m.block_size * m.block_table.shape[1],
        )
        return m

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        m = common_attn_metadata
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(m, decode_threshold=1)
        offsets = m.query_start_loc[: m.num_reqs + 1]
        rows = torch.arange(m.num_actual_tokens, device=self.device)
        req = (rows[:, None] >= offsets[None, 1:]).sum(1).int()
        result = SparseMLACommonMetadata(
            num_reqs=m.num_reqs,
            max_query_len=m.max_query_len,
            max_seq_len=m.max_seq_len,
            num_actual_tokens=m.num_actual_tokens,
            query_start_loc=offsets,
            slot_mapping=m.slot_mapping,
            block_table=m.block_table_tensor,
            req_id_per_token=req,
            seq_lens=m.seq_lens,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
        )
        split = build_shardq_split(m, self.vllm_config) if self.shard else None
        if split is not None:
            # The indexer keeps decode rows first and compacts this rank's
            # prefill top-k rows directly after them, as in sparse MLA.
            start = split.num_decode_tokens
            split.attn_metadata = replace(
                result,
                num_decodes=0,
                num_decode_tokens=0,
                req_id_per_token=req[split.local_token_ids + start],
                topk_start=start,
            )
            result.shardq = split
        return result


def select_hyv4_backend(selector) -> str | None:
    # The upstream model computes Q, RoPE, the gate and O itself. Shared SFA
    # owns those projections and does not implement projected forward_mqa.
    if (
        selector.dtype == torch.bfloat16
        and selector.kv_cache_dtype == "fp8_ds_mla"
        and not selector.use_dcp
        and not selector.use_hisparse
    ):
        return f"{HYV4Backend.__module__}.{HYV4Backend.__name__}"
    return None


class HYV4Backend(AttentionBackend):
    supported_kv_cache_dtypes = ["fp8_ds_mla"]

    @staticmethod
    def get_name():
        return "ASCEND_HYV4_SPARSE"

    @staticmethod
    def get_builder_cls():
        return HYV4MetadataBuilder

    @staticmethod
    def get_impl_cls():
        return HYV4Impl

    @classmethod
    def supports_sink(cls):
        return True

    @classmethod
    def is_mla(cls):
        return True

    @classmethod
    def is_sparse(cls):
        return True

    @staticmethod
    def get_runtime_shapes_and_dtypes(spec, num_blocks, *, layout, kernel_block_size):
        blocks, heads, tokens, width = compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
        if heads != 1 or tokens != spec.block_size:
            raise NotImplementedError("HYV4 cache needs one KV head and unsplit pages.")
        return ((blocks, tokens, width),), (torch.uint8,)

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):
        return num_blocks, block_size, _ROW_BYTES if cache_dtype_str == "fp8_ds_mla" else head_size


class HYV4IndexerBackend(HYV4Backend):
    @staticmethod
    def get_name():
        return "ASCEND_HYV4_INDEXER"


class HYV4Impl(MLAAttentionImpl):
    is_sparse = True
    supports_shardq = True
    supports_dense_mha_prefill = False
    supports_quant_query_input = False

    def __init__(
        self,
        num_heads,
        scale,
        kv_cache_dtype,
        kv_lora_rank,
        qk_rope_head_dim,
        topk_indices_buffer,
        sinks=None,
        **kwargs,
    ):
        if kv_cache_dtype != "fp8_ds_mla" or (kv_lora_rank, qk_rope_head_dim) != (_LATENT_DIM, _ROPE_DIM):
            raise NotImplementedError("HYV4 projected MLA requires fp8_ds_mla with a 512+64 cache.")
        config = get_current_vllm_config()
        self.scale = scale
        self.num_heads = num_heads
        self.sinks = sinks
        self.topk_indices_buffer = topk_indices_buffer
        self.use_shardq = bool(
            config.attention_config.sparse_mla_shard_q and config.parallel_config.tensor_parallel_size > 1
        )

    def record_logical_topk_ready(self):
        # Indexer writes the logical indices on the current stream.
        pass

    def do_kv_cache_update(self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale, skip_scale=False):
        if cache_tensor(kv_cache).numel():
            write_rows(kv_cache, slot_mapping, pack_cache(kv_c_normed, k_pe))

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        m = attn_metadata
        kv = unpack_cache(read_context(kv_c_and_k_pe_cache, m))
        indices = self.topk_indices_buffer[m.topk_start : m.topk_start + len(q)]
        sinks = self.sinks
        if sinks is not None and q.size(1) != self.num_heads:
            sinks = get_tp_group().all_gather(sinks.contiguous(), dim=0)
        output = sparse_mqa(q, kv, indices, m.req_id_per_token[: len(q)], self.scale, sinks)
        return output, None
