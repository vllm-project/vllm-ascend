# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Windowless dual vector quantization, prefill and causal verification for GQA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from vllm import envs
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ops.triton.nova_kv.cache import read_history, write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.ops.triton.nova_kv.metadata import compute_decode_bounds
from vllm_ascend.ops.triton.nova_kv.prefill import merge_history
from vllm_ascend.ops.triton.nova_kv.query import project_query, restore_output
from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    DECODE_QUERY_TILE,
    HEAD_DIM,
    NOVA_KV_CACHE_DTYPE,
    PREFILL_TILE_TOKENS,
)
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import (
    GQACodebooks,
    artifact_directory,
    full_attention_layers,
    layer_filename,
)
from vllm_ascend.quantization.methods.kv_cache.nova_kv.config import decode_capture_sizes, verification_width

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.attention_v1 import AscendMetadata
    from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode


CacheViews = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class NovaKVGQA:
    """Use the same per-head FP16 centers for encoding and reconstruction."""

    books: GQACodebooks

    def store(
        self, key: torch.Tensor, value: torch.Tensor, views: CacheViews | None, slots: torch.Tensor | None
    ) -> None:
        """Encode each side separately. Profiling runs the encoder without cache pages."""
        if key.shape != value.shape:
            raise ValueError("NOVA-KV requires matching K/V geometry")
        for index, (x, vector) in enumerate(((key, self.books.key), (value, self.books.value))):
            for start in range(0, len(x), PREFILL_TILE_TOKENS):
                tile = slice(start, start + PREFILL_TILE_TOKENS)
                codes, rms = encode_vector(x[tile], vector.transform, vector.centers, vector.mean)
                if views is not None:
                    assert slots is not None
                    write_vector(views[index], views[2], slots[tile], codes, rms, index, clear_last=index == 1)

    def read(self, views: CacheViews, table: torch.Tensor, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct a bounded history interval in the transformed K/V spaces."""
        keys, values, scales = views
        return (
            read_history(keys, scales, table, self.books.key.centers, 0, start, stop),
            read_history(values, scales, table, self.books.value.centers, 1, start, stop),
        )

    def project_query(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return transformed queries and the dot product with the key mean."""
        return project_query(query, self.books)

    def restore_output(self, output: torch.Tensor) -> torch.Tensor:
        return restore_output(output, self.books)


def validate_nova_kv_attention(
    *,
    attn_type: str,
    kv_sharing_target_layer_name: str | None,
    sliding_window: int | None,
    alibi_slopes: list[float] | None,
    sinks: torch.Tensor | None,
    logits_soft_cap: float | None,
    head_size: int,
    num_queries_per_kv: int,
) -> None:
    """Check the effective per-layer attention settings before allocating device tensors."""
    if attn_type != AttentionType.DECODER or kv_sharing_target_layer_name is not None:
        raise ValueError("NOVA-KV requires full decoder attention without cross-layer KV sharing")
    if sliding_window is not None or alibi_slopes is not None or sinks is not None or logits_soft_cap:
        raise ValueError("NOVA-KV does not support sliding windows, ALiBi, sinks or logits soft capping")
    if head_size != HEAD_DIM or not 1 <= num_queries_per_kv <= 6:
        raise ValueError("NOVA-KV requires D256 with 1 to 6 query heads per KV head")


def _bounds(device: torch.device, capacity: int, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    # Each execution slot owns its buffers. Graph replay updates both on device.
    if not 1 <= batch <= capacity:
        raise ValueError(f"Invalid NOVA-KV decode batch size {batch}")
    buf = current_workspace_manager().get_persistent_resource(
        ("nova_kv_bounds", device, capacity),
        lambda: torch.empty((2, capacity), device=device, dtype=torch.int32),
    )
    return buf[0, :batch], buf[1, :batch]


def prepare_nova_kv(layers: Mapping[str, Any], config: VllmConfig, device: torch.device) -> None:
    """Load codebooks and reserve per-device decode storage before memory profiling."""
    from vllm.model_executor.models.utils import extract_layer_index

    from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode

    model = config.model_config
    owners = {}
    for name, layer in layers.items():
        impl = getattr(layer, "impl", None)
        if not getattr(impl, "_uses_nova_kv", False):
            continue
        index = extract_layer_index(name)
        if index in owners or layer.kv_cache_dtype != NOVA_KV_CACHE_DTYPE:
            raise ValueError(f"Invalid NOVA-KV full-attention owner {name}")
        owners[index] = impl
    if owners.keys() != full_attention_layers(model.hf_text_config):
        raise ValueError(f"NOVA-KV layer coverage does not match the model: found {sorted(owners)}")

    directory = artifact_directory(model)
    total_heads = model.get_total_num_kv_heads()
    rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    width = verification_width(config)
    capacity = max((config.scheduler_config.max_num_seqs, *decode_capture_sizes(config))) * width
    _bounds(device, capacity)
    decoders = {}
    for index, impl in owners.items():
        heads, groups, scale = impl.num_kv_heads, impl.num_queries_per_kv, impl.scale
        books = GQACodebooks.load(
            str(directory / layer_filename(index)), device, rank, tp_size, heads, total_heads=total_heads
        )
        layout = heads, groups, scale
        if layout not in decoders:
            decoders[layout] = NovaKVDecode(
                model.max_model_len, capacity, heads, groups, device, scale, batch_invariant=envs.VLLM_BATCH_INVARIANT
            )
        impl.nova_gqa = NovaKVAttention(NovaKVGQA(books), decoders[layout], heads, groups, scale, width)


def register_nova_kv(layers: Mapping[str, Any], capture_sizes: Sequence[int]) -> None:
    """Register the final bound cache shapes and strides in the active warmup window."""
    for layer in layers.values():
        owner = getattr(getattr(layer, "impl", None), "nova_gqa", None)
        if isinstance(owner, NovaKVAttention):
            sizes = tuple(n * owner.width for n in capture_sizes)
            owner.decoder.register_warmup(layer.kv_cache, sizes)


def _fia(query, key, value, scale, mask=None):
    """Use token-major FIA for both history and the causal current chunk."""
    count, heads, groups, dim = query.shape
    return torch_npu.npu_fused_infer_attention_score(
        query.reshape(count, heads * groups, dim).contiguous(),
        key.contiguous(),
        value.contiguous(),
        atten_mask=mask,
        input_layout="TND",
        actual_seq_lengths=[count],
        actual_seq_lengths_kv=[key.shape[0]],
        num_key_value_heads=heads,
        num_heads=heads * groups,
        scale=scale,
        sparse_mode=3 if mask is not None else 0,
        pre_tokens=2147483647,
        next_tokens=0 if mask is not None else 2147483647,
        inner_precise=1,
        softmax_lse_flag=True,
    )


@dataclass(frozen=True)
class NovaKVAttention:
    """Bind a layer's codebooks to a shared decode operator. The runner owns all KV pages."""

    codec: NovaKVGQA
    decoder: NovaKVDecode
    heads: int
    groups: int
    scale: float
    width: int = 1

    def _attend(self, query, views, table, starts, ends):
        projected, mean = self.codec.project_query(query)
        history, lse = self.decoder(projected, mean, views, self.codec.books.decode_books, table, starts, ends)
        return self.codec.restore_output(history), lse

    def _decode(self, query, views, table, seq_lens, slots):
        batch = query.shape[0]
        if seq_lens.shape != (batch,) or slots.shape != (batch,) or not seq_lens.is_contiguous():
            raise ValueError("NOVA-KV requires one sequence length and slot per decode request")
        starts, ends = _bounds(query.device, self.decoder.max_batch, batch)
        compute_decode_bounds(seq_lens, slots, starts, ends)
        return self._attend(query.float(), views, table, starts, ends)[0]

    def _verify(self, query, views, table, seq_lens, slots, width):
        """Verify a uniform MTP batch using per-query causal bounds on device."""
        count = len(query)
        if count != len(seq_lens) * width or width > self.width or len(table) != len(seq_lens):
            raise ValueError("NOVA-KV requires uniform MTP verification rows")
        starts, ends = _bounds(query.device, self.decoder.max_batch, count)
        compute_decode_bounds(seq_lens, slots, starts, ends, width)
        tables = table[:, None, :].expand(-1, width, -1).reshape(count, table.shape[1])
        return self._attend(query.float(), views, tables, starts, ends)[0]

    def _short_history(self, query, views, table, length):
        # All queries see the whole prefix. Only the current chunk needs a causal mask.
        starts, ends = _bounds(query.device, self.decoder.max_batch)
        starts.zero_()
        ends.fill_(length)
        outputs, lses = [], []
        for tile in query.split(DECODE_QUERY_TILE // self.groups):
            packed = tile.transpose(0, 1).reshape(1, self.heads, -1, query.shape[-1]).float()
            history, lse = self._attend(packed, views, table, starts, ends)
            outputs.append(history.reshape(self.heads, len(tile), self.groups, -1).transpose(0, 1))
            # Decode reuses its LSE buffer for the next tile.
            lses.append(lse.reshape(self.heads, len(tile), self.groups).transpose(0, 1).clone())
        return torch.cat(outputs), torch.cat(lses)

    def _tiled_history(self, query, views, table, length):
        projected, mean = self.codec.project_query(query)
        history_query = projected.to(query.dtype)
        history = None
        for start in range(0, length, PREFILL_TILE_TOKENS):
            stop = min(start + PREFILL_TILE_TOKENS, length)
            key, value = self.codec.read(views, table, start, stop)
            result, lse = _fia(history_query, key, value, self.scale)
            history = (result, lse) if history is None else merge_history(*history, result, lse)

        # Centering keys shifts all historical logits equally. Restore that
        # shift in the log-normalizer before combining with the current chunk.
        assert history is not None
        output = self.codec.restore_output(history[0].reshape_as(query).float())
        return output, history[1].reshape_as(mean).float() + mean * self.scale

    def _prefill(self, query, key, value, views, table, length, mask):
        """Bound FIA calls while keeping the entire scheduled chunk in its original precision."""
        tile = PREFILL_TILE_TOKENS
        if len(query) <= tile:
            return self._prefill_tile(query, key, value, views, table, length, mask)
        output = torch.empty_like(query)
        for start in range(0, len(query), tile):
            stop = start + tile
            # Sparse mode 3 aligns the causal diagonal to the right edge of K/V.
            output[start:stop] = self._prefill_tile(
                query[start:stop], key[:stop], value[:stop], views, table, length, mask
            )
        return output

    def _prefill_tile(self, query, key, value, views, table, length, mask):
        if len(query) > 1 and mask is None:
            raise ValueError("NOVA-KV prefill requires the causal attention mask")
        result, lse = _fia(query, key, value, self.scale, mask if len(query) > 1 else None)
        current = result.reshape_as(query)
        if length == 0:
            return current
        if len(query) <= DECODE_QUERY_TILE:
            history = self._short_history(query, views, table, length)
        else:
            history = self._tiled_history(query, views, table[0], length)
        return merge_history(*history, current, lse.reshape(query.shape[:-1]))[0]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        views: tuple[torch.Tensor, ...],
        metadata: AscendMetadata | None,
        output: torch.Tensor,
        *,
        decode_only: bool,
    ) -> torch.Tensor:
        """Write the compressed rows once, then run a decode bucket or an eager mixed batch."""
        if metadata is None:
            if key is not None and value is not None:
                self.codec.store(key, value, None, None)
            return output.zero_()
        if key is None or value is None or not metadata.causal:
            raise ValueError("NOVA-KV requires causal decoder attention with current K/V")
        if len(views) != 3:
            raise ValueError("NOVA-KV requires K codes, V codes and scale views")
        # Native FIA can append a synthetic request to the CPU list for
        # tensor-parallel padding. Decode only the worker's device rows.
        verify_width = getattr(metadata, "nova_verify_width", 0)
        count = len(metadata.seq_lens_gpu) if decode_only else metadata.num_actual_tokens
        if verify_width:
            count = len(metadata.seq_lens_gpu) * verify_width
        if count > len(query) or count > len(metadata.slot_mapping):
            raise ValueError("NOVA-KV requires a query and slot for each scheduled token")
        slots = metadata.slot_mapping[:count]
        self.codec.store(key[:count], value[:count], views, slots)
        grouped = query[:count].reshape(count, self.heads, self.groups, query.shape[-1])
        output.zero_()
        if verify_width:
            tables = metadata.block_tables[: len(metadata.seq_lens_gpu)]
            verified = self._verify(grouped, views, tables, metadata.seq_lens_gpu, slots, verify_width)
            output[:count].copy_(verified.reshape_as(output[:count]))
            return output
        if decode_only:
            decoded = self._decode(grouped, views, metadata.block_tables[:count], metadata.seq_lens_gpu, slots)
            output[:count].copy_(decoded.reshape_as(output[:count]))
            return output

        prefilling = getattr(metadata, "nova_is_prefilling", None)
        start = 0
        for request, end in enumerate(metadata.actual_seq_lengths_q):
            end = min(end, count)
            if end <= start:
                continue
            width = end - start
            table = metadata.block_tables[request : request + 1]
            length = metadata.seq_lens_list[request] - width
            # Asynchronous rejection sampling can change committed lengths
            # after the CPU metadata has been built. Read decode lengths on device.
            decoding = not prefilling[request] if prefilling is not None else width == 1 and length > 0
            if decoding and width <= self.width:
                seq_lens = metadata.seq_lens_gpu[request : request + 1]
                if width == 1:
                    result = self._decode(grouped[start:end], views, table, seq_lens, slots[start:end])
                else:
                    result = self._verify(grouped[start:end], views, table, seq_lens, slots[start:end], width)
            else:
                if length < 0:
                    raise ValueError("NOVA-KV query length exceeds the request's sequence length")
                result = self._prefill(
                    grouped[start:end], key[start:end], value[start:end], views, table, length, metadata.attn_mask
                )
            output[start:end].copy_(result.reshape_as(output[start:end]))
            start = end
        return output
