# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp-only preparation moved out of the captured model forward.

The common MRV2 runner intentionally remains unaware of QSA.  This adapter is
owned by :class:`AscendQwen4ExpModelState` and prepares fixed-address inputs for
the three Qwen-specific operators that otherwise run once per layer/replay:
GBSA tiling metadata, LightningIndexerV2 tiling metadata and the fused QSA
MRoPE cache gather.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import qli_padded_query_heads

from .c8_formats import QSAIndexerFormat, QSAKVCacheFormat, layer_kv_format
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, resolve_qsa_kv_layout
from .lightning_indexer import can_pair_mxfp4_indexer_pages, request_batched_decode_width
from .qsa_quantization import INDEXER_HEAD_DIM, INDEXER_METADATA_FIELDS, indexer_quant_mode

_QLI_READ64_MANAGER_TOKENS = 1792


def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[object, ...]:
    """Identify the exact tensor view that supplies dynamic metadata values."""
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


def _layer_indexer_quant_mode(layer: Any) -> int:
    fmt = getattr(layer.indexer, "qsa_indexer_format", None)
    if isinstance(fmt, QSAIndexerFormat):
        return fmt.quant_mode
    compressed_cache = getattr(layer.indexer, "compressed_key_cache", None)
    dtype = getattr(compressed_cache, "dtype", None)
    return indexer_quant_mode(dtype, getattr(compressed_cache, "head_size", INDEXER_HEAD_DIM + 4))


class _GrowableRopeWorkspace:
    """Reusable packed and split rotary buffers for eager shapes.

    Eager model forwards consume the gathered rows immediately, so different
    prefill lengths can share one grow-on-demand allocation.  Only shapes
    registered by graph capture keep fixed per-shape addresses.
    """

    def __init__(self) -> None:
        self._packed: torch.Tensor | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._capacity_rows = 0

    def buffers(
        self,
        positions_shape: tuple[int, ...],
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        rows = math.prod(positions_shape)
        if self._packed is None or rows > self._capacity_rows:
            capacity = max(rows, self._capacity_rows * 2)
            packed = torch.empty((capacity, width), dtype=dtype, device=device)
            cos: torch.Tensor | None = None
            sin: torch.Tensor | None = None
            if width % 2 == 0:
                half_width = width // 2
                cos = torch.empty((capacity, half_width), dtype=dtype, device=device)
                sin = torch.empty_like(cos)
            self._packed = packed
            self._cos = cos
            self._sin = sin
            self._capacity_rows = capacity
        packed = self._packed
        cos = self._cos
        sin = self._sin
        assert packed is not None
        packed_view = packed[:rows].view(*positions_shape, width)
        if cos is None or sin is None:
            return packed_view, None, None
        half_width = width // 2
        return (
            packed_view,
            cos[:rows].view(*positions_shape, half_width),
            sin[:rows].view(*positions_shape, half_width),
        )


class _Qwen4ExpPreparedRotaryEmbedding(torch.nn.Module):
    """Consume prepared RoPE rows without replacing upstream QKV projection."""

    def __init__(self, delegate: torch.nn.Module) -> None:
        super().__init__()
        self.delegate = delegate
        self._prepared_cos_sin: torch.Tensor | None = None
        self._prepared_cos: torch.Tensor | None = None
        self._prepared_sin: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            delegate = super().__getattr__("delegate")
            return getattr(delegate, name)

    def set_prepared_cos_sin(self, cos_sin: torch.Tensor) -> None:
        self._prepared_cos_sin = cos_sin
        self._prepared_cos = None
        self._prepared_sin = None

    def set_prepared_cos_sin_pair(self, cos: torch.Tensor, sin: torch.Tensor) -> None:
        self._prepared_cos = cos
        self._prepared_sin = sin

    def _can_use_prepared(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None,
    ) -> bool:
        from vllm.triton_utils import HAS_TRITON

        prepared = self._prepared_cos_sin
        if not HAS_TRITON or prepared is None or key is None or offsets is not None:
            return False
        if positions.ndim not in (1, 2):
            return False
        if positions.ndim == 2 and (
            not getattr(self.delegate, "mrope_interleaved", False)
            or getattr(self.delegate, "mrope_section", None) is None
        ):
            return False
        expected_shape = (*positions.shape, self.delegate.cos_sin_cache.shape[-1])
        num_tokens = positions.shape[-1]
        return bool(
            tuple(prepared.shape) == expected_shape
            and prepared.device == query.device
            and prepared.dtype == query.dtype
            and key.device == query.device
            and key.dtype == query.dtype
            and query.shape[0] == num_tokens
            and key.shape[0] == num_tokens
        )

    def _forward_prepared(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self._prepared_cos
        sin = self._prepared_sin
        if cos is None or sin is None:
            prepared = self._prepared_cos_sin
            if prepared is None:
                raise RuntimeError("Qwen4Exp prepared RoPE rows are unavailable")
            cos, sin = prepared.chunk(2, dim=-1)
            if positions.ndim == 2:
                cos = cos.contiguous()
                sin = sin.contiguous()
        query_shape = query.shape
        key_shape = key.shape
        if positions.ndim == 2:
            from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

            query, key = triton_mrope(
                query,
                key,
                cos,
                sin,
                self.delegate.mrope_section,
                self.delegate.head_size,
                self.delegate.rotary_dim,
                self.delegate.mrope_interleaved,
                self.delegate.is_neox_style,
            )
        else:
            from vllm_ascend.ops.triton.rope import rope_forward_triton

            num_tokens = positions.shape[0]
            query, key = rope_forward_triton(
                query.view(num_tokens, -1, self.delegate.head_size),
                key.view(num_tokens, -1, self.delegate.head_size),
                cos=cos,
                sin=sin,
                rope_dim=self.delegate.rotary_dim,
                is_neox_style=self.delegate.is_neox_style,
            )
        return query.reshape(query_shape), key.reshape(key_shape)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._can_use_prepared(positions, query, key, offsets):
            if key is None:
                raise RuntimeError("Qwen4Exp prepared RoPE requires a key tensor")
            return self._forward_prepared(positions, query, key)
        if offsets is None:
            return self.delegate(positions, query, key)
        return self.delegate(positions, query, key, offsets)


class Qwen4ExpPreparedInputAdapter:
    """Prepare model-specific replay inputs without changing public MRV2."""

    def __init__(self, layers: Iterable[torch.nn.Module]) -> None:
        self._layers: tuple[Any, ...] = ()
        self._prepare_rope_cache_npu: Any = None
        # Fixed-address buffers registered during graph capture.
        self._rope_buffers: dict[tuple[int, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}
        self._rope_pair_buffers: dict[
            tuple[int, tuple[int, ...], torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._rope_workspaces: dict[tuple[int, int, torch.dtype, torch.device], _GrowableRopeWorkspace] = {}
        self._graph_query_offsets: dict[tuple[torch.device, int, int], torch.Tensor] = {}
        self._metadata_buffers: dict[tuple[object, ...], torch.Tensor] = {}
        self.register_layers(layers)

    def _stable_rope_buffers(
        self,
        cache: torch.Tensor,
        positions_shape: tuple[int, ...],
        positions_ndim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        width = int(cache.shape[-1])
        key = (cache.data_ptr(), (*positions_shape, width), dtype, device)
        buffer = self._rope_buffers.get(key)
        if buffer is None:
            buffer = torch.empty((*positions_shape, width), dtype=dtype, device=device)
            torch._dynamo.maybe_mark_dynamic(buffer, positions_ndim - 1)
            self._rope_buffers[key] = buffer
        pair = self._rope_pair_buffers.get(key) if width % 2 == 0 else None
        if width % 2 == 0 and pair is None:
            half_width = width // 2
            cos_buffer = torch.empty((*positions_shape, half_width), dtype=dtype, device=device)
            sin_buffer = torch.empty_like(cos_buffer)
            torch._dynamo.maybe_mark_dynamic(cos_buffer, positions_ndim - 1)
            torch._dynamo.maybe_mark_dynamic(sin_buffer, positions_ndim - 1)
            pair = (cos_buffer, sin_buffer)
            self._rope_pair_buffers[key] = pair
        cos_buffer, sin_buffer = pair if pair is not None else (None, None)
        return buffer, cos_buffer, sin_buffer

    def register_layers(self, layers: Iterable[torch.nn.Module], *, is_draft: bool = False) -> None:
        """Include QSA attention layers from the target or MTP draft model."""
        known_ids = {id(layer) for layer in self._layers}
        added = tuple(layer for layer in layers if id(layer) not in known_ids)
        if not added:
            return
        self._layers = (*self._layers, *added)
        for layer in added:
            layer.is_mtp_qsa = is_draft or getattr(layer, "is_mtp_qsa", False) or layer.layer_name.startswith("mtp.")
            rotary = layer.rotary_emb
            if (
                not layer.is_mtp_qsa
                and isinstance(rotary, torch.nn.Module)
                and not isinstance(rotary, _Qwen4ExpPreparedRotaryEmbedding)
            ):
                layer.rotary_emb = _Qwen4ExpPreparedRotaryEmbedding(rotary)

    def prepare_inputs(self, input_batch: Any) -> None:
        """Gather QSA MRoPE rows into graph-stable buffers before forward."""
        self.prepare_positions(
            input_batch.positions,
            input_batch.num_tokens_after_padding,
        )

    def prepare_positions(
        self,
        positions: torch.Tensor,
        num_tokens: int,
        *,
        for_capture: bool = False,
    ) -> None:
        """Prepare one- or three-axis MRoPE positions for capture/replay.

        Shapes registered during graph capture keep fixed-address buffers for
        replay. Eager shapes share one growable workspace per cache instead of
        retaining an allocation per distinct prefill length.
        """
        if positions.ndim == 1:
            positions = positions[:num_tokens]
        elif positions.ndim == 2:
            positions = positions[:, :num_tokens]
        else:
            raise ValueError("QSA positions must be one- or two-dimensional")
        positions_shape = tuple(positions.shape)
        prepared_by_cache: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
        for layer in self._layers:
            if getattr(layer, "is_mtp_qsa", False) or layer.layer_name.startswith("mtp."):
                continue
            cache = layer.rotary_emb.cos_sin_cache
            target_dtype = layer.q_norm.weight.dtype
            target_device = layer.q_norm.weight.device
            cache_key = (
                cache.data_ptr(),
                positions_shape,
                target_dtype,
                target_device,
            )
            prepared = prepared_by_cache.get(cache_key)
            if prepared is None:
                width = int(cache.shape[-1])
                half_width = width // 2
                key = (cache.data_ptr(), (*positions_shape, width), target_dtype, target_device)
                if for_capture or key in self._rope_buffers:
                    buffer, cos_buffer, sin_buffer = self._stable_rope_buffers(
                        cache, positions_shape, positions.ndim, target_dtype, target_device
                    )
                else:
                    workspace_key = (cache.data_ptr(), width, target_dtype, target_device)
                    workspace = self._rope_workspaces.get(workspace_key)
                    if workspace is None:
                        workspace = _GrowableRopeWorkspace()
                        self._rope_workspaces[workspace_key] = workspace
                    buffer, cos_buffer, sin_buffer = workspace.buffers(
                        positions_shape, width, target_dtype, target_device
                    )
                    torch._dynamo.maybe_mark_dynamic(buffer, positions.ndim - 1)
                    if cos_buffer is not None and sin_buffer is not None:
                        torch._dynamo.maybe_mark_dynamic(cos_buffer, positions.ndim - 1)
                        torch._dynamo.maybe_mark_dynamic(sin_buffer, positions.ndim - 1)
                fused = False
                # Gather packed and split rotary rows in one NPU launch; CPU
                # tensors and unsupported layouts keep the eager fallback below.
                if (
                    positions.device.type == "npu"
                    and cache.device.type == "npu"
                    and positions.device == cache.device
                    and cache.dtype == buffer.dtype
                    and cache.device == buffer.device
                    and buffer.is_contiguous()
                    and cos_buffer is not None
                    and sin_buffer is not None
                ):
                    if self._prepare_rope_cache_npu is None:
                        from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_rope_cache import (
                            prepare_qsa_rope_cache_npu,
                        )

                        self._prepare_rope_cache_npu = prepare_qsa_rope_cache_npu
                    fused = self._prepare_rope_cache_npu(positions, cache, buffer, cos_buffer, sin_buffer)
                if not fused:
                    safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
                    gathered = cache[safe_positions]
                    if gathered.device != target_device:
                        gathered = gathered.to(target_device)
                    if gathered.dtype != target_dtype:
                        gathered = gathered.to(target_dtype)
                    buffer.copy_(gathered)
                    if cos_buffer is not None and sin_buffer is not None:
                        cos_buffer.copy_(gathered[..., :half_width])
                        sin_buffer.copy_(gathered[..., half_width:])
                prepared = (buffer, cos_buffer, sin_buffer)
                prepared_by_cache[cache_key] = prepared
            buffer, cos_buffer, sin_buffer = prepared
            if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                layer.rotary_emb.set_prepared_cos_sin(buffer)
                if cos_buffer is not None and sin_buffer is not None:
                    layer.rotary_emb.set_prepared_cos_sin_pair(cos_buffer, sin_buffer)
            else:
                layer._qsa_prepared_cos_sin = buffer

    def prepare_attention_metadata(
        self,
        metadata: dict[str, Any],
        *,
        full_graph: bool,
    ) -> None:
        """Attach QSA schedules to model metadata before graph replay."""
        prepared_this_step: dict[tuple[object, ...], Any] = {}
        for layer in self._layers:
            main = metadata.get(layer.layer_name)
            raw = metadata.get(layer.indexer.raw_key_cache.prefix)
            compressed = metadata.get(layer.indexer.compressed_key_cache.prefix)
            if main is None or raw is None or compressed is None:
                continue
            if getattr(main, "qsa_dcp_batches", None) is not None:
                # Each gathered view uses its own request boundaries and page table.
                continue
            if getattr(layer.indexer, "use_qli_read64", False):
                compressed.qsa_qli_read_block_table = self._prepare_qli_read_table(
                    layer, main, compressed, prepared_this_step
                )
            self._prepare_lightning(
                layer,
                compressed,
                full_graph=full_graph,
                prepared_this_step=prepared_this_step,
            )
            # Mixed Prefill/Decode dispatch slices GBSA rows dynamically.  Keep
            # its existing per-span fallback; the hot decode-only path has no
            # host request plan and can safely reuse one prepared schedule.
            # HiSparse prepares GBSA against the pages produced by the connector.
            if (
                getattr(main, "qsa_request_plan", None) is None
                and getattr(main, "c8_prefill_kv_length", None) is None
                and getattr(layer, "hisparse_cache", None) is None
            ):
                self._prepare_gbsa(
                    layer,
                    main,
                    raw,
                    full_graph=full_graph,
                    kv_format=layer_kv_format(layer),
                    prepared_this_step=prepared_this_step,
                )

    def _prepare_qli_read_table(
        self, layer: Any, main: Any, compressed: Any, prepared_this_step: dict[tuple[object, ...], Any]
    ) -> torch.Tensor | None:
        indexer = layer.indexer
        plan = getattr(main, "qsa_request_plan", None)
        if getattr(indexer, "qli_read64_prefill", False):
            # Only the producer's complete prefill suffixes can opt in.
            # Dummy DP steps and batches with any decode span keep 32 states.
            if not getattr(main, "qsa_packed_prefill", False) or plan is None or plan.decode_spans:
                return None
        elif not getattr(main, "qsa_qli_decode", False) or plan is not None or main.max_query_len not in (1, 4):
            return None
        cache = indexer.compressed_key_cache
        table = compressed.block_table
        pages_per_manager = _QLI_READ64_MANAGER_TOKENS // GBSA_PAGE_SIZE
        if (
            indexer.index_n_heads != 4
            or indexer.compress_ratio != GBSA_COMPRESS_RATIO
            or cache.cache_config.block_size != _QLI_READ64_MANAGER_TOKENS
            or table.ndim != 2
            or not all(table.shape)
            or table.shape[1] % pages_per_manager
            or table.dtype != torch.int32
            or not can_pair_mxfp4_indexer_pages(cache.kv_cache)
            or table.device != cache.kv_cache[0].device
            or cache.kv_cache[0].shape[0] % pages_per_manager
        ):
            return None

        # AttnGroup maps each manager ID b to b * 14 + [0..13]. Pairing
        # adjacent pages therefore never crosses an allocation boundary.
        # Capture and replay both take this stable view before layer forward.
        signature = ("qli_read64", *_tensor_storage_signature(table))
        if (prepared := prepared_this_step.get(signature)) is None:
            paired_columns = table[:, ::2]
            prepared = self._metadata_buffers.get(signature)
            if prepared is None:
                prepared = torch.empty(paired_columns.shape, dtype=table.dtype, device=table.device)
                self._metadata_buffers[signature] = prepared
            torch.div(paired_columns, 2, rounding_mode="floor", out=prepared)
            prepared_this_step[signature] = prepared
        return prepared

    def _persistent_metadata(
        self,
        signature: tuple[object, ...],
        generated: torch.Tensor,
    ) -> torch.Tensor:
        kind = str(signature[0]) if signature else "operator"
        key = (*signature, generated.dtype, generated.device)
        buffer = self._metadata_buffers.get(key)
        if buffer is None:
            buffer = torch.empty_like(generated)
            self._metadata_buffers[key] = buffer
        elif buffer.shape != generated.shape:
            raise RuntimeError(f"QSA {kind} metadata shape changed for a fixed graph signature")
        buffer.copy_(generated)
        return buffer

    def _prepare_int8_lightning(
        self,
        layer: Any,
        metadata: Any,
        *,
        full_graph: bool,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        live_rows = int(getattr(metadata, "num_actual_tokens", 0) or 0)
        token_to_req = getattr(metadata, "token_to_req", None)
        graph_rows = (
            int(token_to_req.shape[0])
            if full_graph and isinstance(token_to_req, torch.Tensor) and token_to_req.ndim >= 1
            else live_rows
        )
        head_dim = int(layer.indexer.index_head_dim)
        if head_dim != 128:
            raise ValueError("QSA INT8 prepared metadata requires head_dim 128")
        if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO:
            raise ValueError("QSA prepared metadata requires compression ratio 4")
        width = request_batched_decode_width(metadata, live_rows)
        block_table = getattr(metadata, "block_table", None)
        if width < 1 or not isinstance(block_table, torch.Tensor) or block_table.ndim != 2 or not block_table.shape[1]:
            return
        compressed_cache = getattr(layer.indexer, "compressed_key_cache", None)
        kv_cache = getattr(compressed_cache, "kv_cache", None)
        states = (
            int(kv_cache.shape[1])
            if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 2
            else int(getattr(metadata, "storage_block_size", GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO))
        )
        max_seqlen_k = int(block_table.shape[1] * states)
        num_heads_q = qli_padded_query_heads(int(layer.indexer.index_n_heads))
        block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        requests = int(metadata.seq_lens.shape[0])
        lengths = metadata.seq_lens[:requests]
        query_start_loc = metadata.query_start_loc[: requests + 1]
        mode = QSAIndexerFormat.INT8_DYNAMIC.quant_mode
        field = INDEXER_METADATA_FIELDS[mode]
        buf_key: tuple[object, ...] = (
            field,
            num_heads_q,
            head_dim,
            block_topk,
            requests,
            live_rows,
            graph_rows,
            width,
            max_seqlen_k,
        )
        signature = (
            *buf_key,
            _tensor_storage_signature(lengths),
            _tensor_storage_signature(query_start_loc),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            setattr(metadata, field, prepared)
            metadata.qsa_c8_qli_inputs = prepared_this_step.get(("qli_inputs", *signature))
            return

        import cann_ops_transformer  # noqa: F401

        cu_q_clamped = query_start_loc.clamp_max(live_rows)
        compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
        residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
        generated = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
            num_heads_q,
            1,
            head_dim,
            block_topk,
            batch_size=requests,
            quant_mode=mode,
            max_seqlen_q=width,
            max_seqlen_k=max_seqlen_k,
            cu_seqlens_q=cu_q_clamped,
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        if full_graph:
            prepared = self._persistent_metadata(buf_key, generated)
            qli_inputs = (
                self._persistent_metadata(("qli_cu_q", graph_rows, requests), cu_q_clamped),
                self._persistent_metadata(("qli_seq_k", graph_rows, requests), compressed_lengths),
                self._persistent_metadata(("qli_res_k", graph_rows, requests), residual_lengths),
            )
        else:
            prepared = self._persistent_metadata(signature, generated)
            qli_inputs = (cu_q_clamped, compressed_lengths, residual_lengths)
        setattr(metadata, field, prepared)
        metadata.qsa_c8_qli_inputs = qli_inputs
        prepared_this_step[signature] = prepared
        prepared_this_step[("qli_inputs", *signature)] = qli_inputs

    def _prepare_lightning(
        self,
        layer: Any,
        metadata: Any,
        *,
        full_graph: bool = True,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        mode = _layer_indexer_quant_mode(layer)
        if mode == QSAIndexerFormat.INT8_DYNAMIC.quant_mode:
            self._prepare_int8_lightning(
                layer,
                metadata,
                full_graph=full_graph,
                prepared_this_step=prepared_this_step,
            )
            return
        field = INDEXER_METADATA_FIELDS[mode]
        # QSA forward slices query rows to this existing metadata field.
        # Keep padded request capacity and use the same device boundaries as LI.
        rows = int(getattr(metadata, "qsa_num_live_tokens", metadata.num_actual_tokens))
        requests = metadata.seq_lens.shape[0]
        lengths = metadata.seq_lens[:requests]
        query_start_loc = metadata.query_start_loc[: requests + 1]
        head_dim = int(layer.indexer.index_head_dim)
        block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO:
            raise ValueError("QSA prepared metadata requires compression ratio 4")
        graph_rows = int(metadata.num_actual_tokens) if full_graph else rows
        signature = (
            field,
            int(layer.indexer.index_n_heads),
            head_dim,
            block_topk,
            requests,
            graph_rows,
            _tensor_storage_signature(lengths),
            _tensor_storage_signature(query_start_loc),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            setattr(metadata, field, prepared)
            return
        compressed_lengths = getattr(metadata, "qsa_compressed_lengths", None)
        residual_lengths = getattr(metadata, "qsa_residual_lengths", None)
        cu_seqlens_q = getattr(metadata, "qsa_cu_seqlens_q", None)
        if compressed_lengths is None or residual_lengths is None or cu_seqlens_q is None:
            compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
            residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
            cu_seqlens_q = query_start_loc.clamp_max(rows)
        else:
            compressed_lengths = compressed_lengths[:requests]
            residual_lengths = residual_lengths[:requests]
            cu_seqlens_q = cu_seqlens_q[: requests + 1]
        common: dict[str, Any] = dict(
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        import cann_ops_transformer  # noqa: F401

        ops = torch.ops.cann_ops_transformer
        metadata_op = ops.quant_lightning_indexer_metadata if mode else ops.lightning_indexer_metadata
        if mode:
            common["quant_mode"] = mode
        generated = metadata_op(
            layer.indexer.index_n_heads,
            1,
            head_dim,
            block_topk,
            batch_size=requests,
            **common,
        )
        prepared = self._persistent_metadata(
            signature,
            generated,
        )
        setattr(metadata, field, prepared)
        prepared_this_step[signature] = prepared

    def _prepare_gbsa(
        self,
        layer: Any,
        main: Any,
        raw: Any,
        *,
        full_graph: bool,
        kv_format: QSAKVCacheFormat | None = None,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        if kv_format is None:
            kv_format = layer_kv_format(layer)
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
        if rows == 0:
            # Sharded PCP can leave a rank without local query rows.
            main.qsa_gbsa_metadata = None
            main.qsa_mxfp8_gbsa_metadata = None
            main.qsa_mxfp4_gbsa_metadata = None
            main.qsa_c8_gbsa_metadata = None
            return
        requests = int(raw.seq_lens.shape[0])
        token_to_req = raw.token_to_req[:rows]
        positions = raw.logical_positions[:rows]
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        field, mode = kv_format.gbsa_metadata
        is_int8 = kv_format is QSAKVCacheFormat.INT8_C8
        is_quantized = kv_format is not QSAKVCacheFormat.BF16
        graph_offsets = getattr(main, "qsa_graph_query_offsets", None)
        graph_cu_q: torch.Tensor | None = None
        fixed_width = 0
        if graph_offsets is not None:
            graph_offsets = graph_offsets[: requests + 1]
        if (
            graph_offsets is not None
            and requests > 0
            and main.block_table.shape[0] == requests
            and graph_offsets.shape == (requests + 1,)
        ):
            # A uniform decode graph pads every request slot to its capture width.
            # Keep its boundaries immutable and separate from explicit offsets.
            width = int(main.max_query_len)
            fixed_width = width if width > 0 and rows == requests * width else 0
            key = (graph_offsets.device, requests, fixed_width)
            graph_cu_q = self._graph_query_offsets.get(key)
            if graph_cu_q is None:
                if fixed_width:
                    graph_cu_q = torch.arange(0, rows + 1, fixed_width, dtype=torch.int64, device=graph_offsets.device)
                else:
                    graph_cu_q = torch.empty(requests + 1, dtype=torch.int64, device=graph_offsets.device)
                self._graph_query_offsets[key] = graph_cu_q
            main.qsa_request_cu_q = graph_cu_q
        elif full_graph or graph_offsets is not None:
            main.qsa_request_cu_q = None
        cu_q: torch.Tensor | None = getattr(main, "qsa_request_cu_q", None)
        request_layout = cu_q is not None
        if is_quantized and getattr(layer.indexer, "skip_topk", False):
            # The saved LI-v2 selection determines the draft step's schedule.
            # Populate persistent offsets before leaving the prepared path.
            if graph_cu_q is not None and graph_offsets is not None and not fixed_width:
                graph_cu_q.copy_(graph_offsets)
            return
        max_query_len = max(int(main.max_query_len), 1) if request_layout else 1
        # Match dispatch even when target and draft bind different cache layouts.
        num_kv_heads, layout_kv = resolve_qsa_kv_layout(layer.kv_cache[0])
        signature = (
            field,
            layout_kv,
            max_query_len if graph_cu_q is None else None,
            _tensor_storage_signature(cu_q) if cu_q is not None else None,
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            max_groups,
            requests,
            rows,
            int(main.block_table.shape[1]),
            _tensor_storage_signature(token_to_req),
            _tensor_storage_signature(positions),
            _tensor_storage_signature(raw.seq_lens),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            setattr(main, field, prepared)
            if is_int8:
                main.qsa_c8_gbsa_rows = rows
                main.qsa_c8_used_q = prepared_this_step.get(("gbsa_used_q", *signature))
                main.qsa_c8_has_visible = prepared_this_step.get(("gbsa_has_visible", *signature))
            return
        if graph_cu_q is not None and graph_offsets is not None and not fixed_width:
            graph_cu_q.copy_(graph_offsets)
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        req_i64 = token_to_req.to(torch.int64)
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[req_i64],
        ).to(torch.int32)
        # GBSA handles the incomplete group implicitly, outside the indexer's top-k budget.
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO).clamp_max(max_groups)
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
        sparse_idx = torch.zeros(
            (num_kv_heads, rows, max_groups),
            dtype=torch.int32,
            device=positions.device,
        )
        if cu_q is None:
            cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
            kv_lengths = visible
        else:
            kv_lengths = raw.seq_lens
        # FULL graph slots can reserve more queries than a padded request has KV.
        # Keep storage offsets for indexing and pass the usable causal span separately.
        used_q = torch.minimum(cu_q.diff().to(torch.int32), kv_lengths) if is_quantized and request_layout else None
        common = dict(
            seqused_q=used_q,
            cu_seqlens_q=cu_q,
            seqused_kv=kv_lengths,
            layout_q="TND",
            layout_kv=layout_kv,
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=mode,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        generated = generic_block_sparse_attention_metadata(
            sparse_idx,
            sparse_count,
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=max_query_len,
            max_seqlen_kv=int(main.block_table.shape[1] * GBSA_PAGE_SIZE),
            **common,
        )
        # Eager prefill lengths vary per step; only graph replay needs persistent storage.
        if request_layout and graph_cu_q is None:
            prepared = generated
        elif is_int8 and full_graph:
            buf_key = (
                "gbsa",
                field,
                layout_kv,
                max_query_len if graph_cu_q is None else None,
                int(layer.num_heads),
                num_kv_heads,
                int(layer.head_dim),
                max_groups,
                rows,
                int(main.block_table.shape[1]),
            )
            prepared = self._persistent_metadata(buf_key, generated)
        else:
            prepared = self._persistent_metadata(signature, generated)
        setattr(main, field, prepared)
        if is_int8:
            main.qsa_c8_gbsa_rows = rows
            cached_used_q = (
                self._persistent_metadata(("gbsa_used_q", rows, requests), used_q)
                if (full_graph and used_q is not None)
                else used_q
            )
            if request_layout:
                req_idx = torch.where(req_i64 < 0, req_i64 + requests, req_i64)
                has_visible = ((positions >= 0) & (kv_lengths[req_idx] > 0)).view(-1, 1, 1)
            else:
                has_visible = (visible > 0).view(-1, 1, 1)
            cached_has_visible = (
                self._persistent_metadata(("gbsa_has_visible", rows), has_visible) if full_graph else has_visible
            )
            main.qsa_c8_used_q = cached_used_q
            main.qsa_c8_has_visible = cached_has_visible
            prepared_this_step[("gbsa_used_q", *signature)] = cached_used_q
            prepared_this_step[("gbsa_has_visible", *signature)] = cached_has_visible
        prepared_this_step[signature] = prepared


__all__ = ["Qwen4ExpPreparedInputAdapter"]
