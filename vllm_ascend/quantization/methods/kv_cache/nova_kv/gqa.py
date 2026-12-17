# SPDX-License-Identifier: Apache-2.0
"""GQA integration for the NOVA-KV dual-vector cache."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import SimpleNamespace

import regex as re
import torch
import torch_npu
from vllm import envs
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.compilation.updatable_graph import get_capture_resource
from vllm_ascend.ops.triton.nova_kv.cache import read_history, write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.ops.triton.nova_kv.metadata import compute_decode_bounds, prepare_verification
from vllm_ascend.ops.triton.nova_kv.prefill import merge_history
from vllm_ascend.ops.triton.nova_kv.query import project_query, restore_output
from vllm_ascend.quantization.methods.kv_cache.nova_kv import DECODE_QUERY_TILE, MAX_DECODE_REQUESTS
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks
from vllm_ascend.quantization.methods.kv_cache.nova_kv.config import artifact_directory

_PREFILL_KV_TOKENS = 8192
_SHORT_PREFILL_TOKENS = 16
_LONG_CONTEXT_SPLIT_TOKENS = 4096
_LONG_CONTEXT_MIN_TOKENS = 65536


class _PrefillWrites:
    """Keep only the most recent layer's staging tensors until its write has joined."""

    def __init__(self):
        self.stream = None
        self.inputs = None

    def join(self):
        if self.inputs is not None:
            torch.npu.current_stream().wait_stream(self.stream)
            self.inputs = None

    def submit(self, key, value, books, views, slots):
        self.join()
        if self.stream is None:
            self.stream = _prefill_stream(key.device)
        # The producing stream owns the copies. They cannot be recycled before
        # the next join, even if the runner reuses the original input buffers.
        k, v, slot_ids = key.clone(), value.clone(), slots.clone()
        self.inputs = (k, v, slot_ids)
        self.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.stream):
            encode_and_store_kv(k, v, books, views, slot_ids)


_PENDING_WRITES: ContextVar[_PrefillWrites | None] = ContextVar("nova_pending_writes", default=None)


@contextmanager
def prefill_writes():
    """Bound write overlap to one model step. Join on both success and failure."""
    pending = _PrefillWrites()
    token = _PENDING_WRITES.set(pending)
    try:
        yield
    finally:
        _PENDING_WRITES.reset(token)
        pending.join()


@lru_cache(maxsize=8)
def _prefill_stream(device):
    return torch.npu.Stream(device=device)


def encode_and_store_kv(key, value, books, views, slots):
    if key.shape != value.shape:
        raise ValueError("NOVA-KV requires matching K/V geometry")
    for index, (x, vector) in enumerate(((key, books.key), (value, books.value))):
        codes, rms = encode_vector(x, vector.transform, vector.centers, vector.mean)
        if views is not None:
            write_vector(views[index], views[2], slots, codes, rms, index, clear_last=index == 1)


def merge_attention_segments(history, history_lse, current, current_lse):
    """Combine normalized segment outputs, including empty/padded requests."""
    maximum = torch.maximum(history_lse, current_lse)
    finite = torch.isfinite(maximum)
    safe_maximum = torch.where(finite, maximum, torch.zeros_like(maximum))
    history_weight = torch.exp(history_lse - safe_maximum)
    current_weight = torch.exp(current_lse - safe_maximum)
    total = (history_weight + current_weight).clamp_min(torch.finfo(torch.float32).tiny)
    out = (history * history_weight[..., None] + current * current_weight[..., None]) / total[..., None]
    lse = torch.where(finite, safe_maximum + total.log(), -torch.inf)
    return out, lse


@lru_cache(maxsize=8)
def get_causal_mask(device):
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)


def tiled_fia_prefill(query, key, value, history_tokens, views, block_table, books, kv_tile, scale):
    """Attend to history tiles in the transformed space and to the current chunk in BF16."""
    count, heads, groups, dim = query.shape
    if history_tokens < 0 or kv_tile < 1:
        raise ValueError("Invalid NOVA-KV prefill interval")
    codes, payloads, scales = views
    if not history_tokens:
        return current_attention(query, key, value, scale)
    projected, mean = project_query(query, books)
    history_query = projected.reshape(count, heads * groups, dim).to(query.dtype)
    history = None
    for start in range(0, history_tokens, kv_tile):
        stop = min(start + kv_tile, history_tokens)
        rotated_key = read_history(codes, scales, block_table, books.key.centers, 0, start, stop)
        rotated_value = read_history(payloads, scales, block_table, books.value.centers, 1, start, stop)
        result, lse = torch_npu.npu_fused_infer_attention_score(
            history_query,
            rotated_key,
            rotated_value,
            input_layout="TND",
            actual_seq_lengths=[count],
            actual_seq_lengths_kv=[stop - start],
            num_heads=heads * groups,
            num_key_value_heads=heads,
            scale=scale,
            sparse_mode=0,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            inner_precise=1,
            softmax_lse_flag=True,
        )
        # FIA, history merges and output projection share token-major storage.
        if history is None:
            history = result, lse
        else:
            history = merge_history(*history, result, lse)

    current, current_lse = current_attention(query, key, value, scale)
    assert history is not None
    history_output = history[0].reshape(count, heads, groups, dim).float()
    history_lse = history[1].reshape(count, heads, groups).float()
    return merge_history(restore_output(history_output, books), history_lse + mean * scale, current, current_lse)


def current_attention(query, new_key, new_value, scale):
    count, heads, groups, dim = query.shape
    q = query.reshape(count, heads * groups, dim).contiguous()
    k = new_key.contiguous()
    v = new_value.contiguous()
    mask = get_causal_mask(q.device) if count > 1 else None
    part, part_lse = torch_npu.npu_fused_infer_attention_score(
        q,
        k,
        v,
        atten_mask=mask,
        input_layout="TND",
        actual_seq_lengths=[count],
        actual_seq_lengths_kv=[count],
        num_key_value_heads=heads,
        num_heads=heads * groups,
        scale=scale,
        sparse_mode=3 if mask is not None else 0,
        pre_tokens=2147483647,
        next_tokens=0,
        inner_precise=1,
        softmax_lse_flag=True,
    )
    return (
        part.reshape(count, heads, groups, dim),
        part_lse.reshape(count, heads, groups),
    )


class NovaKVGQA:
    """Per-layer strategy. Request data lives in the runner's paged tensors."""

    def __init__(self, impl, logits_soft_cap):
        if logits_soft_cap not in (None, 0):
            raise ValueError("NOVA-KV does not support attention logits soft capping")
        self.num_heads = impl.num_heads
        self.num_kv_heads = impl.num_kv_heads
        self.head_size = impl.head_size
        self.scale = impl.scale
        self.vllm_config = impl.vllm_config
        self._artifact_dir = artifact_directory(impl.vllm_config.model_config)
        self.books = None
        self._decode_planes = None
        block_size = self.vllm_config.cache_config.block_size
        if block_size < 128 or block_size % 128:
            raise ValueError("NOVA-KV requires cache block_size divisible by 128")
        if self.head_size != 256 or not 1 <= impl.num_queries_per_kv <= 6:
            raise ValueError("NOVA-KV requires head_size=256 and <=6 query groups")
        if impl.sliding_window is not None or impl.alibi_slopes is not None or impl.sinks is not None:
            raise ValueError("NOVA-KV does not support sliding windows, ALiBi or attention sinks")
        if impl.attn_type != AttentionType.DECODER or impl.kv_sharing_target_layer_name is not None:
            raise ValueError("NOVA-KV requires full decoder attention without cross-layer KV sharing")

    def _load_books(self, layer, device):
        if self.books is None:
            match = re.search(r"layers\.(\d+)", layer.layer_name)
            if match is None:
                raise ValueError(f"Cannot identify NOVA-KV layer {layer.layer_name}")
            layer_id = int(match.group(1))
            self.books = GQACodebooks.load(
                str(self._artifact_dir / f"layer_{layer_id:02d}.pt"),
                device,
                get_tensor_model_parallel_rank(),
                get_tensor_model_parallel_world_size(),
                self.num_kv_heads,
            )
            if self.books.key.mean is None or self.books.key.mean.shape != (self.num_kv_heads, self.head_size):
                raise ValueError("NOVA-KV artifact head size does not match the attention layer")
            # Pack once during model warmup. Dynamic partitioning depends on the
            # batch shape and cannot preserve batch-invariant reduction order.
            if (
                self.num_heads == 6 * self.num_kv_heads
                and not envs.VLLM_BATCH_INVARIANT
                and self.vllm_config.speculative_config is None
            ):
                self._decode_planes = self.books.pack_decode_planes()
        return self.books

    def _decode_compressed(self, query, views, metadata, output, books):
        batch = len(metadata.seq_lens_list)
        if not 1 <= batch <= MAX_DECODE_REQUESTS:
            raise ValueError("invalid NOVA compressed decode batch")
        max_tokens = self.vllm_config.model_config.max_model_len
        starts, ends = get_capture_resource(
            ("nova_compressed_bounds", batch, query.device),
            lambda: tuple(torch.empty(batch, device=query.device, dtype=torch.int32) for _ in range(2)),
        )
        compute_decode_bounds(metadata.seq_lens_gpu, metadata.slot_mapping, starts, ends)
        grouped = query[:batch].reshape(batch, self.num_kv_heads, -1, self.head_size).float().contiguous()
        history, _ = self._attend_history(
            grouped, books, views, metadata.block_tables[:batch], starts, ends, max_tokens, single_token=True
        )
        result = restore_output(history, books)
        output[:batch].copy_(result.reshape_as(output[:batch]).to(output.dtype))
        return output

    def _verify_packed(self, query, books, views, table, seq_lens, slots, query_len, output):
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
        prepare_verification(query, seq_lens, slots, fp32_query, starts, ends, row_ends, query_len)
        rotated, _ = self._attend_history(
            fp32_query.transpose(0, 1),
            books,
            views,
            table,
            starts,
            ends,
            self.vllm_config.model_config.max_model_len,
            query_ends=row_ends,
            query_tile=tile,
        )
        result = restore_output(rotated, books)
        result = result.reshape(batch, heads, query_len, query_groups, self.head_size).transpose(1, 2)
        output.view_as(result).copy_(result)
        return output

    def _verify_compressed(self, query, books, views, table, seq_lens, slots, query_len, output):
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
            return self._verify_packed(query, books, views, table, seq_lens, slots, query_len, output)
        offsets = torch.arange(query_len - 1, -1, -1, dtype=torch.int32, device=query.device)
        lengths = (seq_lens[:, None] - offsets).clamp_min_(0)
        ends = torch.where(slots.reshape(batch, query_len) >= 0, lengths, 0)
        max_tokens = self.vllm_config.model_config.max_model_len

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
                history, _ = self._attend_history(
                    grouped.float().contiguous(),
                    books,
                    views,
                    table,
                    starts,
                    max_ends,
                    max_tokens,
                    query_ends=query_ends,
                    query_tile=query_tile,
                )
                result = restore_output(history, books)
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
            history, _ = self._attend_history(
                grouped.float().contiguous(),
                books,
                views,
                tables[start:stop],
                starts[start:stop],
                flat_ends[start:stop],
                max_tokens,
            )
            result = restore_output(history, books)
            output[start:stop].copy_(result.reshape_as(output[start:stop]).to(output.dtype))
        return output

    def _short_prefill(self, query, key, value, books, views, table, old_length, max_tokens):
        _, heads, groups, dim = query.shape
        starts = torch.zeros(1, device=query.device, dtype=torch.int32)
        ends = torch.full_like(starts, old_length)
        history_out, history_lse = [], []
        for tile in query.split(DECODE_QUERY_TILE // groups):
            packed = tile.transpose(0, 1).reshape(1, heads, -1, dim).float().contiguous()
            history, lse = self._attend_history(packed, books, views, table, starts, ends, max_tokens)
            history = restore_output(history, books)
            history_out.append(history.reshape(heads, tile.shape[0], groups, dim).transpose(0, 1))
            history_lse.append(lse.reshape(heads, tile.shape[0], groups).transpose(0, 1).clone())

        # Only the new segment needs masking. The complete cached prefix is
        # visible to every query in this segment.
        current, current_lse = current_attention(query, key, value, self.scale)
        output, _ = merge_attention_segments(
            torch.cat(history_out), torch.cat(history_lse), current.float(), current_lse.float()
        )
        return output

    def _forward_compressed(self, layer, query, key, value, kv_cache, metadata, output):
        books = self._load_books(layer, query.device)
        views = kv_cache
        graph_verify_query_len = getattr(metadata, "graph_verify_query_len", 0)
        if graph_verify_query_len:
            # The graph has fixed query geometry. Device sequence lengths,
            # page tables and write slots are refreshed before each replay.
            count = query.shape[0]
            seq_lens = metadata.seq_lens_gpu
            slots = metadata.slot_mapping[:count]
            if seq_lens.numel() * graph_verify_query_len != count or slots.numel() != count:
                raise ValueError("NOVA-KV MTP graph requires uniform, padded decode inputs")
            encode_and_store_kv(key[:count], value[:count], books, views, slots)
            return self._verify_compressed(
                query,
                books,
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
        # Only the current dense chunk is consumed directly. The page reader
        # must not access positions written by the auxiliary stream.
        pending = _PENDING_WRITES.get()
        if (
            pending is not None
            and count >= 512
            and metadata.attn_state
            in (
                AscendAttentionState.PrefillNoCache,
                AscendAttentionState.PrefillCacheHit,
                AscendAttentionState.ChunkedPrefill,
            )
            and len(metadata.seq_lens_list) == 1
            and len(metadata.actual_seq_lengths_q) == 1
            and metadata.actual_seq_lengths_q[0] == count
            and (metadata.seq_lens_list[0] - count) % 128 == 0
            and self.vllm_config.speculative_config is None
            and not torch.npu.is_current_stream_capturing()
        ):
            pending.submit(key[:count], value[:count], books, views, slots)
        else:
            encode_and_store_kv(key[:count], value[:count], books, views, slots)
        if decoding:
            return self._decode_compressed(query, views, metadata, output, books)
        return self._run_requests(query, key, value, views, metadata, output, books, count)

    def _run_requests(self, query, key, value, views, metadata, output, books, count):
        slots = metadata.slot_mapping[:count]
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
                    self._decode_compressed(query[start:end], views, decode_metadata, output[start:end], books)
                elif (prefilling is not None and not prefilling[request]) or (
                    prefilling is None and metadata.attn_state == AscendAttentionState.SpecDecoding
                ):
                    self._verify_compressed(
                        query[start:end],
                        books,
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
                        books,
                        views,
                        metadata.block_tables[request : request + 1],
                        old_length,
                        max_tokens,
                    )
                    output[start:end].copy_(result.reshape_as(output[start:end]).to(output.dtype))
                else:
                    result, _ = tiled_fia_prefill(
                        query[start:end].reshape(size, self.num_kv_heads, -1, self.head_size),
                        key[start:end],
                        value[start:end],
                        old_length,
                        views,
                        metadata.block_tables[request],
                        books,
                        _PREFILL_KV_TOKENS,
                        self.scale,
                    )
                    output[start:end].copy_(result.reshape_as(output[start:end]))
            start = end
        return output

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
        if attn_metadata is not None:
            if key is None or value is None:
                raise ValueError("NOVA-KV requires current K/V")
            return self._forward_compressed(layer, query, key, value, kv_cache, attn_metadata, output)
        books = self._load_books(layer, query.device)
        get_causal_mask(query.device)
        if key is not None and value is not None:
            encode_and_store_kv(key, value, books, None, None)
        return output.zero_()

    def _attend_history(
        self,
        grouped,
        books,
        views,
        table,
        starts,
        ends,
        max_tokens,
        *,
        query_ends=None,
        query_tile=DECODE_QUERY_TILE,
        single_token=False,
    ):
        from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecodeKernel

        batch = grouped.shape[0]
        groups = grouped.shape[2]
        pipelined = (
            single_token
            and self._decode_planes is not None
            and batch * self.num_kv_heads <= 32
            and table.is_contiguous()
        )
        # Splits change the FP16 probability scaling and FP32 reduction order.
        # In batch-invariant mode mixed eager batches and padded graph batches
        # must use the same split size for a given context limit.
        split_batch = batch
        if query_ends is not None:
            # Keep the split size used when verification tokens were separate rows.
            split_batch *= groups // (self.num_heads // self.num_kv_heads)
        wide_splits = max_tokens >= _LONG_CONTEXT_MIN_TOKENS and (split_batch >= 4 or envs.VLLM_BATCH_INVARIANT)
        transformed, mean = project_query(grouped, books)
        work = get_capture_resource(
            (
                "nova_decode",
                pipelined,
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
                grouped.device,
            ),
            lambda: NovaKVDecodeKernel(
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
                pipelined=pipelined,
                scale=self.scale,
            ),
        )
        centers = self._decode_planes if pipelined else books.decode_books
        return work(transformed, mean, views, centers, table, starts, ends, query_ends)
