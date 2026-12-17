# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV 2-bit attention with paged K/V vector quantization."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import regex as re
import torch
from vllm import envs
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType, MultipleOf

from vllm_ascend.ascend_config import NovaKVConfig
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.compilation.updatable_graph import get_capture_resource
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.nova_kv import nova_prefill_attention, nova_quant_cache
from vllm_ascend.ops.nova_kv_prefill import bounded_fia_prefill, tiled_fia_prefill
from vllm_ascend.ops.triton.nova_kv.cache import merge_attention_segments, planar_cache_views
from vllm_ascend.ops.triton.nova_kv.encode import encode_decode_cache, prepare_encoder
from vllm_ascend.ops.triton.nova_kv.query import prepare_query_projection, project_query
from vllm_ascend.quantization.methods.kv_cache.nova_kv import DECODE_QUERY_TILE, MAX_DECODE_REQUESTS
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import NovaCodec, cache_views, packet_bytes

_ENCODE_GROUP = 1
_PREFILL_KV_TOKENS = 32768
_SHORT_PREFILL_TOKENS = 16
_TILED_PREFILL_TOKENS = 1024
_LONG_CONTEXT_FIA_KV_TILE = 131072
_LONG_CONTEXT_SPLIT_TOKENS = 4096
_LONG_CONTEXT_MIN_TOKENS = 65536


@triton.jit
def _compressed_bounds(SEQ, TOKEN_SLOTS, STARTS, ENDS):
    row = tl.program_id(0)
    valid = tl.load(TOKEN_SLOTS + row) >= 0
    tl.store(STARTS + row, 0)
    tl.store(ENDS + row, tl.where(valid, tl.maximum(tl.load(SEQ + row), 0), 0))


@triton.jit
def _prepare_verification(
    QUERY,
    SEQ,
    SLOTS,
    FP32_QUERY,
    STARTS,
    ENDS,
    QUERY_ENDS,
    BATCH: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
    DIM: tl.constexpr,
):
    request, token, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    channels = tl.arange(0, DIM)
    for group in range(GROUPS):
        source = ((((request * WIDTH + token) * HEADS + head) * GROUPS) + group) * DIM + channels
        target = ((((head * BATCH + request) * WIDTH + token) * GROUPS) + group) * DIM + channels
        tl.store(FP32_QUERY + target, tl.load(QUERY + source).to(tl.float32))
    if (token == 0) & (head == 0):
        row = tl.arange(0, TILE)
        position = row // GROUPS
        length = tl.load(SEQ + request)
        slot = tl.load(SLOTS + request * WIDTH + position, position < WIDTH, other=-1)
        end = tl.where(slot >= 0, tl.maximum(length - (WIDTH - 1 - position), 0), 0)
        tl.store(STARTS + request, 0)
        tl.store(ENDS + request, tl.max(end, 0))
        tl.store(QUERY_ENDS + request * TILE + row, end)


@dataclass
class NovaMetadata(AscendMetadata):
    is_prefilling: list[bool] | None = None
    graph_verify_query_len: int = 0


class NovaMetadataBuilder(AscendAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    metadata_cls = NovaMetadata

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        spec = vllm_config.speculative_config
        if spec is not None and spec.method == "mtp":
            return AttentionCGSupport.UNIFORM_BATCH
        return cls._cudagraph_support

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        metadata.slot_mapping = common_attn_metadata.slot_mapping
        if self.speculative_config is not None and common_attn_metadata.is_prefilling is not None:
            metadata.is_prefilling = common_attn_metadata.is_prefilling[: common_attn_metadata.num_reqs].tolist()
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        query_len = metadata.max_query_len or 1
        if self.speculative_config is not None and query_len > 1:
            # MRV2 also builds capture metadata for the warmup. Keep the same
            # kernel shapes in both calls, even when dummy slot IDs are invalid.
            metadata.graph_verify_query_len = query_len
        return metadata


class NovaAttentionBackend(AscendAttentionBackend):
    # Both code planes and the scales share the same padded page allocation.
    supports_unified_kv_cache = False
    uses_nova_kv_cache = True

    @staticmethod
    def get_impl_cls():
        return NovaAttentionImpl

    @staticmethod
    def reshape_cache(raw, spec, kernel_block_size):
        return cache_views(raw, spec, kernel_block_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(128)]

    @classmethod
    def customize_spec(cls, spec):
        return replace(spec, dtype=torch.uint8, state_content_bytes=packet_bytes(spec.head_size))

    @staticmethod
    def get_builder_cls():
        return NovaMetadataBuilder


class NovaAttentionImpl(AscendAttentionBackendImpl):
    """Encode each historical token once and attend directly to compressed pages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._initialize_nova_state(self.vllm_config)

    def _initialize_nova_state(self, config):
        if not is_950():
            raise ValueError("NOVA-KV currently requires Ascend 950")
        self._options = NovaKVConfig(**config.additional_config["nova_kv"])
        block_size = config.cache_config.block_size
        if block_size < 128 or block_size % 128:
            raise ValueError("NOVA-KV requires cache block_size divisible by 128")
        if self.head_size != 256 or not 1 <= self.num_queries_per_kv <= 6:
            raise ValueError("NOVA-KV requires head_size=256 and <=6 query groups")
        if self.sliding_window is not None or self.alibi_slopes is not None or self.sinks is not None:
            raise ValueError("NOVA-KV does not support sliding windows, ALiBi or attention sinks")
        if self.attn_type != AttentionType.DECODER or self.kv_sharing_target_layer_name is not None:
            raise ValueError("NOVA-KV requires full decoder attention without cross-layer KV sharing")
        self.nova_codec = self._causal_mask = None
        self._prefill_kv_tile = _PREFILL_KV_TOKENS

    def _codec(self, layer, device):
        if self.nova_codec is None:
            layer_id = int(re.search(r"layers\.(\d+)", layer.layer_name).group(1))
            self.nova_codec = NovaCodec.load(
                str(Path(self._options.artifact_path) / f"layer_{layer_id:02d}.pt"),
                device,
                get_tensor_model_parallel_rank(),
                get_tensor_model_parallel_world_size(),
                self.num_kv_heads,
            )
        codec = self.nova_codec
        if codec.key_mean.shape != (self.num_kv_heads, self.head_size):
            raise ValueError("NOVA-KV artifact head size does not match the attention layer")
        if not hasattr(codec, "_decode_books"):
            codec._decode_books = torch.cat((codec.codebooks, codec.value_codebooks), dim=0)
        prepare_encoder(codec)
        prepare_query_projection(codec)
        return codec

    def _ensure_runtime(self, device):
        if self._causal_mask is None:
            self._causal_mask = torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)

    def _decode_compressed(self, query, views, metadata, output, codec):
        batch = len(metadata.seq_lens_list)
        if not 1 <= batch <= MAX_DECODE_REQUESTS:
            raise ValueError("invalid NOVA compressed decode batch")
        max_tokens = self.vllm_config.model_config.max_model_len
        starts, ends = get_capture_resource(
            ("nova_compressed_bounds", batch, query.device),
            lambda: tuple(torch.empty(batch, device=query.device, dtype=torch.int32) for _ in range(2)),
        )
        _compressed_bounds[(batch,)](metadata.seq_lens_gpu, metadata.slot_mapping, starts, ends)
        grouped = query[:batch].reshape(batch, self.num_kv_heads, -1, self.head_size).float().contiguous()
        cold, _ = self._attend_cold(grouped, codec, views, metadata.block_tables[:batch], starts, ends, max_tokens)
        result = torch.einsum("bhgd,hde->bhge", cold, codec.value_transform.transpose(-1, -2))
        output[:batch].copy_(result.reshape_as(output[:batch]).to(output.dtype))
        return output

    def _verify_packed(self, query, codec, views, table, seq_lens, slots, query_len, output):
        batch = seq_lens.numel()
        heads = self.num_kv_heads
        query_groups = self.num_heads // heads
        groups = query_groups * query_len
        tile = 2 * DECODE_QUERY_TILE

        def allocate():
            starts = torch.empty_like(seq_lens, dtype=torch.int32)
            ends = torch.empty_like(starts)
            row_ends = torch.empty((batch, tile), device=query.device, dtype=torch.int32)
            fp32_query = torch.empty((heads, batch, groups, self.head_size), device=query.device, dtype=torch.float32)
            return starts, ends, row_ends, fp32_query

        starts, ends, row_ends, fp32_query = get_capture_resource(
            ("nova_verify_packed", batch, heads, groups, query.device), allocate
        )
        _prepare_verification[(batch, query_len, heads)](
            query,
            seq_lens,
            slots,
            fp32_query,
            starts,
            ends,
            row_ends,
            batch,
            heads,
            query_len,
            query_groups,
            tile,
            self.head_size,
            compile_mode="simd",
            num_stages=1,
            enable_auto_bind_sub_block=False,
        )
        rotated, _ = self._attend_cold(
            fp32_query.transpose(0, 1),
            codec,
            views,
            table,
            starts,
            ends,
            self.vllm_config.model_config.max_model_len,
            query_ends=row_ends,
            query_tile=tile,
            packed_projection=True,
        )
        result = torch.einsum("bhgd,hde->bhge", rotated, codec.value_transform.transpose(-1, -2))
        result = result.reshape(batch, heads, query_len, query_groups, self.head_size).transpose(1, 2)
        output.view_as(result).copy_(result)
        return output

    def _verify_compressed(self, query, codec, views, table, seq_lens, slots, query_len, output):
        # A verify row must have the same cache precision and causal visibility
        # as the corresponding sequential decode, including its own K/V.
        count = query.shape[0]
        batch = seq_lens.numel()
        if (
            self.num_heads == 6 * self.num_kv_heads
            and query_len == 4
            and 1 <= batch <= MAX_DECODE_REQUESTS
            and query.is_contiguous()
            and seq_lens.is_contiguous()
            and slots.is_contiguous()
            and output.is_contiguous()
        ):
            return self._verify_packed(query, codec, views, table, seq_lens, slots, query_len, output)
        offsets = torch.arange(query_len - 1, -1, -1, dtype=torch.int32, device=query.device)
        lengths = (seq_lens[:, None] - offsets).clamp_min_(0)
        ends = torch.where(slots.reshape(batch, query_len) >= 0, lengths, 0)
        max_tokens = self.vllm_config.model_config.max_model_len
        inverse = codec.value_transform.transpose(-1, -2)

        # The attention backend supplies TND query tensors. The last axis is
        # head_size, while each KV head covers num_heads / num_kv_heads rows.
        query_groups = self.num_heads // self.num_kv_heads
        queries_per_kernel = (2 * DECODE_QUERY_TILE) // query_groups
        if query_len > 1 and queries_per_kernel >= 2 and batch <= MAX_DECODE_REQUESTS:
            all_queries = query.reshape(batch, query_len, self.num_kv_heads, query_groups, self.head_size)
            starts = torch.zeros(batch, dtype=torch.int32, device=query.device)
            output_chunks = []
            for query_start in range(0, query_len, queries_per_kernel):
                query_stop = min(query_start + queries_per_kernel, query_len)
                chunk_queries = query_stop - query_start
                chunk_groups = chunk_queries * query_groups
                query_tile = DECODE_QUERY_TILE if chunk_groups <= DECODE_QUERY_TILE else 2 * DECODE_QUERY_TILE
                grouped = (
                    all_queries[:, query_start:query_stop]
                    .permute(0, 2, 1, 3, 4)
                    .reshape(batch, self.num_kv_heads, chunk_groups, self.head_size)
                )
                query_ends = torch.zeros((batch, query_tile), dtype=torch.int32, device=query.device)
                query_ends[:, :chunk_groups].copy_(
                    ends[:, query_start:query_stop].repeat_interleave(query_groups, dim=1)
                )
                max_ends = ends[:, query_start:query_stop].amax(dim=1)
                cold, _ = self._attend_cold(
                    grouped.float().contiguous(),
                    codec,
                    views,
                    table,
                    starts,
                    max_ends,
                    max_tokens,
                    query_ends=query_ends,
                    query_tile=query_tile,
                )
                result = torch.einsum("bhgd,hde->bhge", cold, inverse)
                result = result.reshape(batch, self.num_kv_heads, chunk_queries, query_groups, self.head_size).permute(
                    0, 2, 1, 3, 4
                )
                output_chunks.append(result)
            output.copy_(torch.cat(output_chunks, dim=1).reshape_as(output).to(output.dtype))
            return output

        flat_ends = ends.reshape(count)
        starts = torch.zeros_like(flat_ends)
        tables = table[:, None, :].expand(-1, query_len, -1).reshape(count, table.shape[1]).contiguous()
        for start in range(0, count, MAX_DECODE_REQUESTS):
            stop = min(start + MAX_DECODE_REQUESTS, count)
            grouped = query[start:stop].reshape(stop - start, self.num_kv_heads, -1, self.head_size)
            cold, _ = self._attend_cold(
                grouped.float().contiguous(),
                codec,
                views,
                tables[start:stop],
                starts[start:stop],
                flat_ends[start:stop],
                max_tokens,
            )
            result = torch.einsum("bhgd,hde->bhge", cold, inverse)
            output[start:stop].copy_(result.reshape_as(output[start:stop]).to(output.dtype))
        return output

    def _short_prefill(self, query, key, value, codec, views, table, old_length, max_tokens):
        _, heads, groups, dim = query.shape
        starts = torch.zeros(1, device=query.device, dtype=torch.int32)
        ends = torch.full_like(starts, old_length)
        history_out, history_lse = [], []
        for tile in query.split(DECODE_QUERY_TILE // groups):
            packed = tile.transpose(0, 1).reshape(1, heads, -1, dim).float().contiguous()
            cold, lse = self._attend_cold(packed, codec, views, table, starts, ends, max_tokens)
            cold = torch.einsum("bhgd,hde->bhge", cold, codec.value_transform.transpose(-1, -2))
            history_out.append(cold.reshape(heads, tile.shape[0], groups, dim).transpose(0, 1))
            history_lse.append(lse.reshape(heads, tile.shape[0], groups).transpose(0, 1).clone())

        # Only the new segment needs masking. The complete cached prefix is
        # visible to every query in this segment.
        current, current_lse = bounded_fia_prefill(query, key, value, 0, None, scale=self.scale)
        output, _ = merge_attention_segments(
            torch.cat(history_out), torch.cat(history_lse), current.float(), current_lse.float()
        )
        return output

    def _forward_compressed(self, layer, query, key, value, kv_cache, metadata, output):
        codec = self._codec(layer, query.device)
        self._ensure_runtime(query.device)
        views = planar_cache_views(kv_cache)
        graph_verify_query_len = getattr(metadata, "graph_verify_query_len", 0)
        if graph_verify_query_len:
            # The graph has fixed query geometry. Device sequence lengths,
            # page tables and write slots are refreshed before each replay.
            count = query.shape[0]
            seq_lens = metadata.seq_lens_gpu
            slots = metadata.slot_mapping[:count]
            if seq_lens.numel() * graph_verify_query_len != count or slots.numel() != count:
                raise ValueError("NOVA-KV MTP graph requires uniform, padded decode inputs")
            nova_quant_cache(key[:count], value[:count], codec, views, slots, chunk_size=self._options.codec_batch_size)
            return self._verify_compressed(
                query,
                codec,
                views,
                metadata.block_tables[: seq_lens.numel()],
                seq_lens,
                slots,
                graph_verify_query_len,
                output,
            )
        decoding = (
            metadata.attn_state == AscendAttentionState.DecodeOnly
            and (getattr(metadata, "max_query_len", None) or 1) == 1
        )
        count = len(metadata.seq_lens_list) if decoding else metadata.num_actual_tokens
        output.zero_()
        slots = metadata.slot_mapping[:count]
        # Decode reads the current compressed token too. Keep encoding and
        # attention on the same stream so no partial packet can be observed.
        if decoding and count in (1, 4):
            encode_decode_cache(key[:count], value[:count], codec, views, slots, groups=_ENCODE_GROUP)
        else:
            nova_quant_cache(key[:count], value[:count], codec, views, slots, chunk_size=self._options.codec_batch_size)
        if decoding:
            return self._decode_compressed(query, views, metadata, output, codec)
        max_tokens = self.vllm_config.model_config.max_model_len
        prefilling = getattr(metadata, "is_prefilling", None)
        start = 0
        for request, end in enumerate(metadata.actual_seq_lengths_q):
            end = min(end, count)
            size = end - start
            old_length = metadata.seq_lens_list[request] - size
            if size > 0 and old_length >= 0:
                if size == 1 and old_length > 0:
                    decode_metadata = SimpleNamespace(
                        seq_lens_list=[metadata.seq_lens_list[request]],
                        seq_lens_gpu=metadata.seq_lens_gpu[request : request + 1],
                        block_tables=metadata.block_tables[request : request + 1],
                        slot_mapping=slots[start:end],
                    )
                    self._decode_compressed(query[start:end], views, decode_metadata, output[start:end], codec)
                elif (prefilling is not None and not prefilling[request]) or (
                    prefilling is None and metadata.attn_state == AscendAttentionState.SpecDecoding
                ):
                    self._verify_compressed(
                        query[start:end],
                        codec,
                        views,
                        metadata.block_tables[request : request + 1],
                        metadata.seq_lens_gpu[request : request + 1],
                        slots[start:end],
                        size,
                        output[start:end],
                    )
                elif (
                    old_length > 0
                    and size <= _SHORT_PREFILL_TOKENS
                    and self.num_heads <= self.num_kv_heads * DECODE_QUERY_TILE
                ):
                    result = self._short_prefill(
                        query[start:end].reshape(size, self.num_kv_heads, -1, self.head_size),
                        key[start:end],
                        value[start:end],
                        codec,
                        views,
                        metadata.block_tables[request : request + 1],
                        old_length,
                        max_tokens,
                    )
                    output[start:end].copy_(result.reshape_as(output[start:end]).to(output.dtype))
                elif old_length >= _LONG_CONTEXT_MIN_TOKENS and size <= _TILED_PREFILL_TOKENS:
                    result, _ = tiled_fia_prefill(
                        query[start:end].reshape(size, self.num_kv_heads, -1, self.head_size),
                        key[start:end],
                        value[start:end],
                        old_length,
                        views,
                        metadata.block_tables[request],
                        codec,
                        _LONG_CONTEXT_FIA_KV_TILE,
                        self.scale,
                    )
                    output[start:end].copy_(result.reshape_as(output[start:end]))
                else:
                    result, _ = nova_prefill_attention(
                        query[start:end].reshape(size, self.num_kv_heads, -1, self.head_size),
                        codec,
                        views,
                        metadata.block_tables[request],
                        self.scale,
                        key=key[start:end],
                        value=value[start:end],
                        old_length=old_length,
                        causal_mask=self._causal_mask,
                        kv_tile=self._prefill_kv_tile,
                    )
                    output[start:end].copy_(result.reshape_as(output[start:end]).to(output.dtype))
            start = end
        return output

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        if attn_metadata is not None:
            if output is None or output_scale is not None or output_block_scale is not None:
                raise ValueError("NOVA-KV requires an unquantized output buffer")
            if key is None or value is None:
                raise ValueError("NOVA-KV requires current K/V")
            return self._forward_compressed(layer, query, key, value, kv_cache, attn_metadata, output)
        if output is None or output_scale is not None or output_block_scale is not None:
            raise ValueError("NOVA-KV warmup requires an unquantized output buffer")
        codec = self._codec(layer, query.device)
        self._ensure_runtime(query.device)
        if key is not None and value is not None:
            codec.encode(key, value, chunk_size=self._options.codec_batch_size)
        return output.zero_()

    def _attend_cold(
        self,
        grouped,
        codec,
        views,
        table,
        starts,
        ends,
        max_tokens,
        *,
        query_ends=None,
        query_tile=DECODE_QUERY_TILE,
        packed_projection=False,
    ):
        from vllm_ascend.ops.tilelang.nova_kv_decode import NovaDecodeKernel

        batch = grouped.shape[0]
        groups = grouped.shape[2]
        # Splits change the FP16 probability scaling and FP32 reduction order.
        # In batch-invariant mode mixed eager batches and padded graph batches
        # must use the same split size for a given context limit.
        split_batch = batch
        if query_ends is not None:
            # Keep the split size used when verification tokens were separate rows.
            split_batch *= groups // (self.num_heads // self.num_kv_heads)
        wide_splits = max_tokens >= _LONG_CONTEXT_MIN_TOKENS and (split_batch >= 4 or envs.VLLM_BATCH_INVARIANT)
        if packed_projection:
            by_head = grouped.transpose(0, 1).reshape(self.num_kv_heads, batch * groups, self.head_size)
            transformed = torch.bmm(by_head, codec._query_projection)
            mean = None
        else:
            transformed, mean = project_query(grouped, codec, fuse_outputs=True)
        work = get_capture_resource(
            (
                "nova_decode",
                batch,
                max_tokens,
                self.num_kv_heads,
                groups,
                views[0].shape,
                views[0].stride(),
                views[2].stride(),
                table.shape[1],
                query_tile,
                query_ends is not None,
                packed_projection,
                grouped.device,
            ),
            lambda: NovaDecodeKernel(
                max_tokens,
                self.num_kv_heads,
                groups,
                views,
                table,
                grouped.device,
                batch=batch,
                split_tokens=_LONG_CONTEXT_SPLIT_TOKENS if wide_splits else 1024,
                query_tile=query_tile,
                use_query_ends=query_ends is not None,
                packed_projection=packed_projection,
                scale=self.scale,
            ),
        )
        return work(transformed, mean, views, codec._decode_books, table, starts, ends, query_ends)
