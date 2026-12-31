# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Projected HYV4 sparse MLA. The model owns Q, RoPE, the gate and O projections."""

from contextlib import contextmanager
from dataclasses import replace
from math import gcd

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.attention import sparse_mla_attention
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadata
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionMetadataBuilder, MLAAttentionImpl
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.shardq import build_shardq_split
from vllm.v1.kv_cache_interface import KVCacheSpecKind, compute_layer_kv_cache_shape_bytes

from vllm_ascend.attention.backend_selector import register_sparse_mla_selector

# One FP32 scale per E4M3 block, followed by the unquantized BF16 RoPE vector.
_FP8_BLOCK = 128
_LATENT_DIM = 512
_ROPE_DIM = 64
_ROPE_OFFSET = _LATENT_DIM + (_LATENT_DIM // _FP8_BLOCK) * 4
_ROW_BYTES = _ROPE_OFFSET + _ROPE_DIM * 2
_MQA_CHUNK_SIZE = 32
_INDEXER_QUERY_CHUNK = 32
_INDEXER_KEY_CHUNK = 4096
# Bound the FP32 score matrix to 16 MiB up to 128K context. The query
# quantizer also bounds its workspace independently at short lengths.
_INDEXER_SCORE_ELEMENTS = 4 * 1024 * 1024
_INDEXER_PREFILL_CHUNK = 1024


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


def _padded_segments(cache, blocks, offsets):
    # TODO(vllm-project/vllm-ascend#26725): A2 indexing of strided pages can
    # copy the entire pool. Drop segment addressing when the NPU kernels
    # handle both strided reads and updates without materializing the pool.
    pages, tokens, width = cache.shape
    page_stride, row_stride, byte_stride = cache.stride()
    if byte_stride != 1:
        raise NotImplementedError("HYV4 cache bytes must be contiguous within a row.")
    unit = gcd(page_stride, row_stride, width)
    span = (pages - 1) * page_stride + (tokens - 1) * row_stride + width
    storage = cache.as_strided((span // unit, unit), (unit, 1))
    first = blocks * (page_stride // unit) + offsets * (row_stride // unit)
    return storage, first[..., None] + torch.arange(width // unit, device=cache.device)


def write_rows(cache, slots, rows):
    cache = cache_tensor(cache)
    slots = slots.flatten()[: len(rows)]
    # BlockPool reserves block zero as the null block. Keep padding writes
    # shape-static for graph replay, preserving the contents of its first row.
    ids = slots.clamp_min(0).long()
    values = torch.where((slots < 0)[:, None], cache[0, 0], rows[: len(slots)])
    blocks, offsets = ids // cache.shape[1], ids % cache.shape[1]
    if cache.is_contiguous():
        cache[blocks, offsets] = values
    else:
        storage, indices = _padded_segments(cache, blocks, offsets)
        storage[indices] = values.unflatten(-1, (-1, storage.size(1)))


def gather_rows(cache, metadata, req, positions):
    """Map logical positions through the live page table, preserving padded page strides."""
    cache = cache_tensor(cache)
    page, offset = positions // metadata.block_size, positions % metadata.block_size
    blocks = metadata.block_table[req[:, None], page].long()
    blocks = blocks.clamp(0, cache.shape[0] - 1)
    if cache.is_contiguous():
        return cache[blocks, offset]
    storage, indices = _padded_segments(cache, blocks, offset)
    return storage[indices].flatten(-2)


def _index_keys(cache, metadata, req, columns):
    rows = gather_rows(cache, metadata, req, columns)
    return dequantize_e4m3(rows[..., :_FP8_BLOCK], rows[..., _FP8_BLOCK:].contiguous().view(torch.float32)).bfloat16()


def indexer_topk(q, weights, cache, metadata, out):
    """Score paged keys in tiles. One top-k per query preserves the original tie handling."""
    count = len(q)
    req = metadata.req_id_per_token[:count].long()
    length = metadata.seq_lens[req] - metadata.query_start_loc[req + 1] + torch.arange(count, device=q.device) + 1
    columns = torch.arange(metadata.max_seq_len, device=q.device)
    width = min(len(columns), out.size(1))
    out.fill_(-1)
    # A page of keys belongs to a request, not to an individual query.
    # Decode it once per score window, including contexts spanning many
    # tiles. Decode-only batches already have one request per query.
    requests = None
    window = _INDEXER_QUERY_CHUNK
    if metadata.num_reqs < count and metadata.num_reqs <= _INDEXER_QUERY_CHUNK:
        requests = torch.arange(metadata.num_reqs, device=q.device)
        capacity = _INDEXER_SCORE_ELEMENTS // max(1, len(columns))
        window = min(_INDEXER_PREFILL_CHUNK, max(1, capacity // window) * window)
    for start in range(0, count, window):
        sl = slice(start, start + window)
        query = dequantize_e4m3(*quantize_e4m3(q[sl], indexer=True)).bfloat16()
        scores = torch.empty((len(query), len(columns)), dtype=torch.float32, device=q.device)
        for first in range(0, len(columns), _INDEXER_KEY_CHUNK):
            tile = slice(first, first + _INDEXER_KEY_CHUNK)
            keys = _index_keys(cache, metadata, req[sl] if requests is None else requests, columns[tile])
            for offset in range(0, len(query), _INDEXER_QUERY_CHUNK):
                rows = slice(offset, offset + _INDEXER_QUERY_CHUNK)
                selected = keys if requests is None else keys[req[sl][rows]]
                dots = torch.bmm(query[rows], selected.transpose(1, 2))
                scores[rows, tile] = (dots.float().relu() * weights[sl][rows, :, None]).sum(1)
        scores.masked_fill_(columns >= length[sl, None], -torch.inf)
        ids = scores.topk(width, dim=-1).indices
        out[sl, :width] = ids.masked_fill(ids >= length[sl, None], -1).int()


def sparse_mqa(q, cache, topk, metadata, scale, sinks):
    # Gather only selected rows before unpacking. The graph's max_seq_len
    # can be the model limit even for a batch of short decode requests.
    result = []
    for start in range(0, q.shape[0], _MQA_CHUNK_SIZE):
        sl = slice(start, start + _MQA_CHUNK_SIZE)
        index = topk[sl]
        req = metadata.req_id_per_token[: len(q)][sl].long()
        rows = gather_rows(cache, metadata, req, index.clamp_min(0).long())
        selected = unpack_cache(rows).masked_fill_((index < 0).unsqueeze(-1), 0)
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
        self.shard = any(getattr(layers[name], "use_shardq", False) for name in layer_names)
        self._init_reorder_batch_threshold(1)
        # A captured graph keeps the address after per-step metadata expires.
        # Single-token decode uses the same row-to-request map at every replay.
        self._decode_req_ids = torch.arange(vllm_config.scheduler_config.max_num_seqs, dtype=torch.int32, device=device)
        self._token_to_req = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens, dtype=torch.int32, device=device
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        m = self.build(0, common_attn_metadata)
        if m.max_query_len != 1 or m.num_reqs != m.num_actual_tokens:
            raise NotImplementedError("HYV4 graph capture requires one token per request.")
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
        # Keep the identity mapping stable on graph capture. Prefill and
        # mixed batches share vLLM's device-side request mapping.
        if m.max_query_len == 1 and m.num_reqs == m.num_actual_tokens:
            req = self._decode_req_ids[: m.num_reqs]
        else:
            req = m.token_to_req_indices(self._token_to_req)
        offsets = m.query_start_loc[: m.num_reqs + 1]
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
            # TODO(vllm-project/vllm-ascend#26725): Drop this conversion once
            # all supported vLLM versions return device metadata directly.
            convert = getattr(sparse_mla_attention, "build_shardq_metadata", None)
            if convert is not None:
                result.shardq = convert(split, result, self.device)
                return result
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


# The enum is the cache discriminator, independent of the current thread.
_HYV4_BACKEND = AttentionBackendEnum.register(
    HYV4Backend.get_name(), f"{HYV4Backend.__module__}.{HYV4Backend.__name__}"
)
register_sparse_mla_selector(_HYV4_BACKEND, select_hyv4_backend)


@contextmanager
def use_hyv4_backend(attention_config):
    # TODO(vllm-project/vllm-ascend#26725): The upstream decoder hardcodes
    # HYV4MLAAttention. Pass the backend directly once it exposes a factory.
    previous = attention_config.backend_per_kind
    kind = KVCacheSpecKind.MLA_ATTENTION.value
    attention_config.backend_per_kind = {kind: _HYV4_BACKEND, **previous}
    try:
        yield
    finally:
        attention_config.backend_per_kind = previous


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
        indices = self.topk_indices_buffer[m.topk_start : m.topk_start + len(q)]
        sinks = self.sinks
        if sinks is not None and q.size(1) != self.num_heads:
            sinks = get_tp_group().all_gather(sinks.contiguous(), dim=0)
        output = sparse_mqa(q, kv_c_and_k_pe_cache, indices, m, self.scale, sinks)
        return output, None
