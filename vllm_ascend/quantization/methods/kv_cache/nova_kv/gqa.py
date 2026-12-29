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
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ops.tilelang.nova_kv.cache_io import read_history, write_vector
from vllm_ascend.ops.tilelang.nova_kv.decode_bounds import compute_decode_bounds
from vllm_ascend.ops.tilelang.nova_kv.decode_prepare import (
    can_fuse_decode,
    prepare_decode,
    register_codec,
    reserve_codec,
)
from vllm_ascend.ops.tilelang.nova_kv.encode import encode_vector
from vllm_ascend.ops.tilelang.nova_kv.prefill import merge_history
from vllm_ascend.ops.tilelang.nova_kv.schedule import PIPELINE_GROUPS
from vllm_ascend.ops.tilelang.nova_kv.transform import project_query, restore_output
from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    DECODE_QUERY_TILE,
    HEAD_DIM,
    NOVA_KV_CACHE_DTYPE,
    PREFILL_TILE_TOKENS,
)
from vllm_ascend.quantization.methods.kv_cache.nova_kv.artifact import full_attention_layers, open_artifact
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks
from vllm_ascend.quantization.methods.kv_cache.nova_kv.config import decode_capture_sizes, verification_width

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.attention_nova_kv import AscendNovaKVMetadata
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
                codes, rms = encode_vector(
                    x[tile], vector.transform, vector.centers, vector.mean, prefill_transform=vector.prefill_transform
                )
                if views is not None:
                    assert slots is not None
                    write_vector(views[index], views[2], slots[tile], codes, rms, index)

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


def pack_decode_planes(books: torch.Tensor) -> torch.Tensor:
    """Keep all FP16 bits while splitting each of four components into two 256-byte lookup planes."""
    heads = books.shape[0] // 2
    components = books.view(2, heads, 64, 256, 4).transpose(3, 4).contiguous()
    planes = components.view(torch.uint8).reshape(2, heads, 64, 4, 256, 2).transpose(-1, -2).contiguous()
    return planes.view(torch.float16)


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

    total_heads = model.get_total_num_kv_heads()
    rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    width = verification_width(config)
    capacity = max((config.scheduler_config.max_num_seqs, *decode_capture_sizes(config))) * width
    _bounds(device, capacity)
    decoders = {}
    with open_artifact(model) as reader:
        for index, impl in owners.items():
            heads, groups, scale = impl.num_kv_heads, impl.num_queries_per_kv, impl.scale
            try:
                books = GQACodebooks.from_global_tensors(
                    reader.layer(index), device, rank, tp_size, heads, total_heads=total_heads
                )
            except ValueError as exc:
                raise ValueError(f"Invalid NOVA-KV layer {index}: {exc}") from exc
            layout = heads, groups, scale
            if layout not in decoders:
                if groups in PIPELINE_GROUPS and width == 1 and not envs.VLLM_BATCH_INVARIANT:
                    reserve_codec(books.decode_books.device, heads, capacity)
                decoders[layout] = NovaKVDecode(
                    model.max_model_len,
                    capacity,
                    heads,
                    groups,
                    device,
                    scale,
                    batch_invariant=envs.VLLM_BATCH_INVARIANT,
                )
            # Keep the existing prepacked FP16 views for decode and share them with warmup.
            planes = None
            if device.type == "npu" and groups in PIPELINE_GROUPS and width == 1 and not envs.VLLM_BATCH_INVARIANT:
                planes = pack_decode_planes(books.decode_books)
            packed = books.decode_books.transpose(-1, -2).contiguous() if planes is not None else None
            impl.nova_gqa = NovaKVAttention(
                NovaKVGQA(books), decoders[layout], heads, groups, scale, width, planes, packed
            )
    logger.info(
        "NOVA-KV validated and loaded %d full-attention layers, %d global KV heads, TP rank %d/%d",
        len(owners),
        total_heads,
        rank,
        tp_size,
    )


def register_nova_kv(layers: Mapping[str, Any], capture_sizes: Sequence[int]) -> None:
    """Register the final bound cache shapes and strides in the active warmup window."""
    registered = set()
    for layer in layers.values():
        owner = getattr(getattr(layer, "impl", None), "nova_gqa", None)
        if isinstance(owner, NovaKVAttention):
            sizes = tuple(n * owner.width for n in capture_sizes)
            views = layer.kv_cache
            geometry = (
                owner.groups,
                owner.width,
                owner.packed is not None,
                tuple((t.device, t.shape, t.stride()) for t in views),
            )
            if geometry not in registered:
                register_codec(views, sizes, owner.width, owner.groups, owner.packed is not None)
                registered.add(geometry)
            if owner.planes is None:
                owner.decoder.register_warmup(layer.kv_cache, sizes, width=owner.width)
            else:
                owner.decoder.register_warmup(layer.kv_cache, sizes, pipelined=True)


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
    planes: torch.Tensor | None = None
    packed: torch.Tensor | None = None

    def _attend(self, query, views, table, starts, ends, *, width: int = 1, planes=None):
        projected, mean = self.codec.project_query(query)
        history, lse = self.decoder(
            projected, mean, views, self.codec.books.decode_books, table, starts, ends, width=width, planes=planes
        )
        return self.codec.restore_output(history), lse

    def _decode(self, query, views, table, seq_lens, slots):
        batch = query.shape[0]
        if seq_lens.shape != (batch,) or slots.shape != (batch,) or not seq_lens.is_contiguous():
            raise ValueError("NOVA-KV requires one sequence length and slot per decode request")
        starts, ends = _bounds(query.device, self.decoder.max_batch, batch)
        compute_decode_bounds(seq_lens, slots, starts, ends, slot_capacity=views[0].shape[0] * views[0].shape[-1])
        if self.planes is None:
            return self._attend(query.float(), views, table, starts, ends)[0]
        return self._attend(query.float(), views, table, starts, ends, planes=self.planes)[0]

    def _verify(self, query, views, table, seq_lens, slots, width):
        """Verify a uniform MTP batch using per-query causal bounds on device."""
        count = len(query)
        if count != len(seq_lens) * width or width > self.width or len(table) != len(seq_lens):
            raise ValueError("NOVA-KV requires uniform MTP verification rows")
        starts, ends = _bounds(query.device, self.decoder.max_batch, count)
        compute_decode_bounds(
            seq_lens, slots, starts, ends, width, slot_capacity=views[0].shape[0] * views[0].shape[-1]
        )
        return self._attend(query.float(), views, table, starts, ends, width=width)[0]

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
        history_query, mean = self.codec.project_query(query)
        history_query = history_query.to(query.dtype)
        history = None
        for start in range(0, length, PREFILL_TILE_TOKENS):
            stop = min(start + PREFILL_TILE_TOKENS, length)
            key, value = self.codec.read(views, table, start, stop)
            result, lse = _fia(history_query, key, value, self.scale)
            # Release the reconstructed tile before allocating the merge output.
            del key, value
            history = (result, lse) if history is None else merge_history(*history, result, lse)
            del result, lse
        del history_query

        # Centering keys shifts all historical logits equally. Restore that
        # shift in the log-normalizer before combining with the current chunk.
        assert history is not None
        output = self.codec.restore_output(history[0].reshape_as(query).float())
        return output, history[1].reshape_as(mean).float() + mean * self.scale

    def _prefill(self, query, key, value, views, table, length, mask, *, output=None):
        """Bound FIA calls while keeping the entire scheduled chunk in its original precision."""
        tile = PREFILL_TILE_TOKENS
        if len(query) <= tile:
            return self._prefill_tile(query, key, value, views, table, length, mask, output=output)
        if output is None:
            output = torch.empty_like(query)
        for start in range(0, len(query), tile):
            stop = start + tile
            # Sparse mode 3 aligns the causal diagonal to the right edge of K/V.
            self._prefill_tile(
                query[start:stop], key[:stop], value[:stop], views, table, length, mask, output=output[start:stop]
            )
        return output

    def _prefill_tile(self, query, key, value, views, table, length, mask, *, output=None):
        if len(query) > 1 and mask is None:
            raise ValueError("NOVA-KV prefill requires the causal attention mask")
        result, lse = _fia(query, key, value, self.scale, mask if len(query) > 1 else None)
        current = result.reshape_as(query)
        if length == 0:
            return current if output is None else output.copy_(current)
        if len(query) <= DECODE_QUERY_TILE:
            history = self._short_history(query, views, table, length)
        else:
            history = self._tiled_history(query, views, table[0], length)
        current_lse = lse.reshape(query.shape[:-1])
        if output is not None and output.dtype == torch.bfloat16 and output.is_contiguous():
            return merge_history(*history, current, current_lse, out=output)[0]
        merged = merge_history(*history, current, current_lse)[0]
        return merged if output is None else output.copy_(merged)

    def _validate_batch(self, query, key, value, output, metadata, page_size, decode_only, verify_width) -> int:
        """Check host-visible extents before either writer can change a cache page."""
        lengths, slots, tables = metadata.seq_lens_gpu, metadata.slot_mapping, metadata.block_tables
        requests = decode_requests = 0
        if decode_only or verify_width:
            # FIA can append a synthetic request on the CPU for TP padding.
            if lengths is None or lengths.ndim != 1 or not 0 <= verify_width <= self.width:
                raise ValueError("Invalid NOVA-KV decode lengths or verification width")
            requests = decode_requests = len(lengths)
            count = requests * (verify_width or 1)
            if not 1 <= count <= self.decoder.max_batch:
                raise ValueError("Invalid NOVA-KV decode batch size")
        else:
            count = metadata.num_actual_tokens
            # Pure prefill needs no device lengths. Mixed batches index them by request.
            for req, rows, width in metadata.request_batches:
                requests = req.stop
                size = rows.stop - rows.start
                if width:
                    decode_requests = requests
                    if width > self.width or size > self.decoder.max_batch:
                        raise ValueError("NOVA-KV decode group exceeds the configured capacity")
                elif metadata.seq_lens_list is None or req.start >= len(metadata.seq_lens_list):
                    raise ValueError("NOVA-KV requires a sequence length for each prefill request")
                elif metadata.seq_lens_list[req.start] < size:
                    raise ValueError("NOVA-KV query length exceeds the request's sequence length")
                elif size > 1 and metadata.attn_mask is None:
                    raise ValueError("NOVA-KV prefill requires the causal attention mask")
        if (
            query.shape[1:] not in ((self.heads * self.groups, HEAD_DIM), (self.heads, self.groups, HEAD_DIM))
            or key.shape[1:] != (self.heads, HEAD_DIM)
            or value.shape[1:] != key.shape[1:]
            or output.ndim < 2
            or output.numel() != len(output) * self.heads * self.groups * HEAD_DIM
            or count < 0
            or min(len(query), len(key), len(value), len(output)) < count
            or any(t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in (query, key, value))
            or any(t.device != query.device for t in (key, value, output))
        ):
            raise ValueError("NOVA-KV requires matching Q/K/V and output rows for every scheduled token")
        for tensor, required in ((slots, count), (lengths, decode_requests)):
            if required and (
                tensor is None
                or tensor.ndim != 1
                or len(tensor) < required
                or tensor.dtype not in (torch.int32, torch.int64)
                or tensor.device != query.device
                or (decode_requests and not tensor.is_contiguous())
            ):
                raise ValueError("NOVA-KV requires contiguous integer slots and decode lengths")
        if (
            tables is None
            or tables.ndim != 2
            or len(tables) < requests
            or tables.device != query.device
            or tables.dtype != torch.int32
            or tables.shape[1] * page_size < self.decoder.max_tokens
        ):
            raise ValueError("NOVA-KV block table does not cover the scheduled requests and decode context")
        return count

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        views: tuple[torch.Tensor, ...],
        metadata: AscendNovaKVMetadata | None,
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
        verify_width = getattr(metadata, "nova_verify_width", 0)
        count = self._validate_batch(query, key, value, output, metadata, views[0].shape[-1], decode_only, verify_width)
        slots = metadata.slot_mapping[:count]
        if (
            decode_only
            and not verify_width
            and self.planes is not None
            and self.packed is not None
            and can_fuse_decode(
                query[:count], key[:count], value[:count], views, slots, metadata.seq_lens_gpu, output[:count]
            )
        ):
            starts, ends = _bounds(query.device, self.decoder.max_batch, count)
            projected, mean = prepare_decode(
                query[:count],
                key[:count],
                value[:count],
                views,
                slots,
                metadata.seq_lens_gpu,
                starts,
                ends,
                self.codec.books,
                packed=self.packed,
            )
            history, _ = self.decoder(
                projected,
                mean,
                views,
                self.codec.books.decode_books,
                metadata.block_tables[:count],
                starts,
                ends,
                planes=self.planes,
            )
            output[:count].copy_(self.codec.restore_output(history).reshape_as(output[:count]))
            if count < len(output):
                output[count:].zero_()
            return output
        self.codec.store(key[:count], value[:count], views, slots)
        grouped = query[:count].reshape(count, self.heads, self.groups, query.shape[-1])
        # Real requests cover a contiguous prefix. The runner may append
        # padding, which is the only part that attention does not overwrite.
        written = count
        if not (verify_width or decode_only):
            batches = metadata.request_batches
            written = batches[-1][1].stop if batches else 0
        if written < len(output):
            output[written:].zero_()
        if verify_width:
            tables = metadata.block_tables[: len(metadata.seq_lens_gpu)]
            verified = self._verify(grouped, views, tables, metadata.seq_lens_gpu, slots, verify_width)
            output[:count].copy_(verified.reshape_as(output[:count]))
            return output
        if decode_only:
            decoded = self._decode(grouped, views, metadata.block_tables[:count], metadata.seq_lens_gpu, slots)
            output[:count].copy_(decoded.reshape_as(output[:count]))
            return output

        for requests, rows, width in metadata.request_batches:
            table = metadata.block_tables[requests]
            if width:
                # Asynchronous rejection sampling can change committed lengths
                # after the CPU metadata has been built. Use device lengths.
                seq_lens = metadata.seq_lens_gpu[requests]
                if width == 1:
                    result = self._decode(grouped[rows], views, table, seq_lens, slots[rows])
                else:
                    result = self._verify(grouped[rows], views, table, seq_lens, slots[rows], width)
            else:
                length = metadata.seq_lens_list[requests.start] - len(grouped[rows])
                chunk = grouped[rows]
                args = (chunk, key[rows], value[rows], views, table, length, metadata.attn_mask)
                target = output[rows]
                if target.dtype == chunk.dtype == torch.bfloat16 and target.is_contiguous():
                    self._prefill(*args, output=target.view_as(chunk))
                    continue
                result = self._prefill(*args)
            output[rows].copy_(result.reshape_as(output[rows]))
        return output
