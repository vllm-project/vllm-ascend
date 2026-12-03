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

from typing import Any

import torch

from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata

from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE

_QLI_V2_QUERY_HEADS = 32
_QLI_V2_MAX_QUERY_HEADS = 64
_GBSA_INT8_QUANT_MODE = 7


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


class _Qwen4ExpPreparedRotaryEmbedding(torch.nn.Module):
    """Consume prepared RoPE rows without replacing upstream QKV projection."""

    def __init__(self, delegate: torch.nn.Module) -> None:
        super().__init__()
        self.delegate = delegate
        self._prepared_cos_sin: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            delegate = super().__getattr__("delegate")
            return getattr(delegate, name)

    def set_prepared_cos_sin(self, cos_sin: torch.Tensor) -> None:
        self._prepared_cos_sin = cos_sin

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
        prepared = self._prepared_cos_sin
        if prepared is None:
            raise RuntimeError("Qwen4Exp prepared RoPE rows are unavailable")
        cos, sin = prepared.chunk(2, dim=-1)
        query_shape = query.shape
        key_shape = key.shape
        if positions.ndim == 2:
            from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

            query, key = triton_mrope(
                query,
                key,
                cos.contiguous(),
                sin.contiguous(),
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

    def __init__(self, model: torch.nn.Module) -> None:
        self._layers: tuple[Any, ...] = ()
        self._rope_buffers: dict[tuple[int, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}
        self._metadata_buffers: dict[tuple[object, ...], torch.Tensor] = {}
        self._graph_query_offsets: dict[tuple[torch.device, int, int], torch.Tensor] = {}
        self.register_model(model)

    def register_model(self, model: torch.nn.Module) -> None:
        """Register QSA attention layers from the target or MTP draft model."""
        known = {id(layer) for layer in self._layers}
        added = tuple(
            module
            for module in model.modules()
            if module.__class__.__name__ == "AscendQwen4ExpQSAAttention" and id(module) not in known
        )
        if not added:
            return
        for layer in added:
            rotary = layer.rotary_emb
            if (
                not layer.layer_name.startswith("mtp.")
                and isinstance(rotary, torch.nn.Module)
                and not isinstance(rotary, _Qwen4ExpPreparedRotaryEmbedding)
            ):
                layer.rotary_emb = _Qwen4ExpPreparedRotaryEmbedding(rotary)
        self._layers = (*self._layers, *added)

    def prepare_inputs(self, input_batch: Any) -> None:
        """Gather QSA MRoPE rows into graph-stable buffers before forward."""
        self.prepare_positions(
            input_batch.positions,
            input_batch.num_tokens_after_padding,
        )

    def prepare_positions(self, positions: torch.Tensor, num_tokens: int) -> None:
        """Prepare one- or three-axis MRoPE positions for capture/replay."""
        if positions.ndim == 1:
            positions = positions[:num_tokens]
        elif positions.ndim == 2:
            positions = positions[:, :num_tokens]
        else:
            raise ValueError("QSA positions must be one- or two-dimensional")
        prepared_by_cache: dict[tuple[object, ...], torch.Tensor] = {}
        for layer in self._layers:
            if layer.layer_name.startswith("mtp."):
                continue
            cache = layer.rotary_emb.cos_sin_cache
            cache_key = (
                cache.data_ptr(),
                tuple(positions.shape),
                layer.q_norm.weight.dtype,
                layer.q_norm.weight.device,
            )
            prepared = prepared_by_cache.get(cache_key)
            if prepared is not None:
                if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                    layer.rotary_emb.set_prepared_cos_sin(prepared)
                else:
                    layer._qsa_prepared_cos_sin = prepared
                continue
            safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
            gathered = cache[safe_positions]
            target_dtype = layer.q_norm.weight.dtype
            if gathered.device != layer.q_norm.weight.device:
                gathered = gathered.to(layer.q_norm.weight.device)
            if gathered.dtype != target_dtype:
                gathered = gathered.to(target_dtype)
            key = (cache.data_ptr(), tuple(gathered.shape), gathered.dtype, gathered.device)
            buffer = self._rope_buffers.get(key)
            if buffer is None:
                buffer = torch.empty_like(gathered)
                # Match the model's dynamic position axis during compilation.
                # Each capture size still owns a fixed-address replay buffer.
                torch._dynamo.maybe_mark_dynamic(buffer, positions.ndim - 1)
                self._rope_buffers[key] = buffer
            buffer.copy_(gathered)
            if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                layer.rotary_emb.set_prepared_cos_sin(buffer)
            else:
                layer._qsa_prepared_cos_sin = buffer
            prepared_by_cache[cache_key] = buffer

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
            self._prepare_lightning(
                layer,
                compressed,
                full_graph=full_graph,
                quantized=bool(layer.indexer.c8_enabled),
                prepared_this_step=prepared_this_step,
            )
            if layer.c8_enabled:
                if getattr(main, "c8_prefill_kv_length", None) is None and not getattr(
                    main, "qsa_c8_prefill_union", False
                ):
                    self._prepare_gbsa(
                        layer,
                        main,
                        raw,
                        full_graph=full_graph,
                        quant_mode=_GBSA_INT8_QUANT_MODE,
                        prepared_this_step=prepared_this_step,
                    )
            elif getattr(main, "qsa_request_plan", None) is None:
                self._prepare_gbsa(
                    layer,
                    main,
                    raw,
                    full_graph=full_graph,
                    quant_mode=0,
                    prepared_this_step=prepared_this_step,
                )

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

    def _prepare_lightning(
        self,
        layer: Any,
        metadata: Any,
        *,
        full_graph: bool = True,
        quantized: bool = False,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        head_dim = int(layer.indexer.index_head_dim)
        block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO or (quantized and head_dim != 128):
            raise ValueError("QSA prepared metadata requires compression ratio 4")
        live_rows = int(getattr(metadata, "num_actual_tokens", 0) or 0)
        token_to_req = getattr(metadata, "token_to_req", None)
        graph_rows = (
            int(token_to_req.shape[0])
            if full_graph and isinstance(token_to_req, torch.Tensor) and token_to_req.ndim >= 1
            else live_rows
        )
        if quantized:
            from vllm_ascend.models.qwen4_exp.lightning_indexer import request_batched_decode_width

            width = request_batched_decode_width(metadata, live_rows)
            block_table = getattr(metadata, "block_table", None)
            if (
                width < 1
                or not isinstance(block_table, torch.Tensor)
                or block_table.ndim != 2
                or not block_table.shape[1]
            ):
                return
            kv_cache = getattr(layer.indexer.compressed_key_cache, "kv_cache", None)
            states = (
                int(kv_cache.shape[1])
                if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 2
                else int(getattr(metadata, "storage_block_size", GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO))
            )
            max_seqlen_k = int(block_table.shape[1] * states)
            heads = int(layer.indexer.index_n_heads)
            num_heads_q = _QLI_V2_QUERY_HEADS if heads <= _QLI_V2_QUERY_HEADS else _QLI_V2_MAX_QUERY_HEADS
            attr = "qsa_c8_lightning_v2_metadata"
            extra_sig: tuple[object, ...] = (width, max_seqlen_k)
        else:
            num_heads_q = int(layer.indexer.index_n_heads)
            attr = "qsa_lightning_v2_metadata"
            extra_sig = ()
        requests = int(metadata.seq_lens.shape[0])
        lengths = metadata.seq_lens[:requests]
        query_start_loc = metadata.query_start_loc[: requests + 1]
        step_signature = (
            attr,
            num_heads_q,
            head_dim,
            block_topk,
            requests,
            live_rows,
            graph_rows,
            *extra_sig,
            _tensor_storage_signature(lengths),
            _tensor_storage_signature(query_start_loc),
        )
        prepared = prepared_this_step.get(step_signature)
        if prepared is not None:
            setattr(metadata, attr, prepared)
            if quantized:
                cached_inputs = prepared_this_step.get(("qli_inputs", *step_signature))
                if cached_inputs is not None:
                    metadata.qsa_c8_qli_inputs = cached_inputs
            return
        cu_q_clamped = query_start_loc.clamp_max(live_rows)
        seqused_k = lengths.floor_divide(GBSA_COMPRESS_RATIO)
        cmp_residual_k = lengths.remainder(GBSA_COMPRESS_RATIO)
        common = dict(
            cu_seqlens_q=cu_q_clamped,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        if quantized:
            generated = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                num_heads_q=num_heads_q,
                num_heads_k=1,
                head_dim=head_dim,
                topk=block_topk,
                batch_size=requests,
                max_seqlen_q=width,
                max_seqlen_k=max_seqlen_k,
                quant_mode=2,
                **common,
            )
            if full_graph:
                qli_inputs = (
                    self._persistent_metadata(("qli_cu_q", graph_rows, requests), cu_q_clamped),
                    self._persistent_metadata(("qli_seq_k", graph_rows, requests), seqused_k),
                    self._persistent_metadata(("qli_res_k", graph_rows, requests), cmp_residual_k),
                )
            else:
                qli_inputs = (cu_q_clamped, seqused_k, cmp_residual_k)
            metadata.qsa_c8_qli_inputs = qli_inputs
            prepared_this_step[("qli_inputs", *step_signature)] = qli_inputs
        else:
            import cann_ops_transformer  # noqa: F401

            generated = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                num_heads_q,
                1,
                head_dim,
                block_topk,
                batch_size=requests,
                **common,
            )
        if full_graph:
            # Capture and padded replay share a fixed graph geometry even when
            # live `requests`, `num_actual_tokens`, or input tensor storage
            # pointers differ.
            buffer_key = (attr, num_heads_q, head_dim, block_topk, graph_rows, *extra_sig)
            result = self._persistent_metadata(buffer_key, generated)
        else:
            result = generated
        setattr(metadata, attr, result)
        prepared_this_step[step_signature] = result

    def _prepare_gbsa(
        self,
        layer: Any,
        main: Any,
        raw: Any,
        *,
        full_graph: bool,
        quant_mode: int = 0,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
        requests = int(raw.seq_lens.shape[0])
        is_c8 = quant_mode == _GBSA_INT8_QUANT_MODE
        graph_offsets = getattr(main, "qsa_graph_query_offsets", None)
        if graph_offsets is None and is_c8 and full_graph:
            graph_offsets = getattr(raw, "query_start_loc", None)
        graph_cu_q: torch.Tensor | None = None
        if (
            isinstance(graph_offsets, torch.Tensor)
            and graph_offsets.ndim == 1
            and requests > 0
            and int(main.block_table.shape[0]) == requests
            and int(graph_offsets.shape[0]) >= requests + 1
        ):
            graph_offsets = graph_offsets[: requests + 1]
            # Capture and replay use the same int64 buffer. Key by `(device, rows, requests)`
            # so main (rows=4*requests) and MTP draft (rows=requests) never alias buffers.
            key = (graph_offsets.device, rows, requests)
            graph_cu_q = self._graph_query_offsets.get(key)
            if graph_cu_q is None:
                graph_cu_q = torch.empty(requests + 1, dtype=torch.int64, device=graph_offsets.device)
                self._graph_query_offsets[key] = graph_cu_q
            main.qsa_request_cu_q = graph_cu_q
        elif full_graph or graph_offsets is not None:
            main.qsa_request_cu_q = None
        cu_q_candidate: torch.Tensor | None = getattr(main, "qsa_request_cu_q", None)
        request_layout = cu_q_candidate is not None
        max_query_len = (
            max(int(getattr(main, "max_query_len", 0) or getattr(raw, "max_query_len", 0) or 1), 1)
            if request_layout
            else 1
        )
        if getattr(layer.indexer, "skip_topk", False):
            if graph_cu_q is not None and isinstance(graph_offsets, torch.Tensor):
                if max_query_len == 1 and rows == requests:
                    torch.arange(requests + 1, out=graph_cu_q)
                else:
                    graph_cu_q.copy_(graph_offsets)
            if is_c8:
                return
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        positions = raw.logical_positions[:rows]
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        counts = counts.clamp_max(max_groups)
        num_kv_heads = int(layer.num_kv_heads)
        step_signature = (
            "gbsa",
            quant_mode,
            max_query_len if graph_cu_q is None else None,
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            max_groups,
            requests,
            rows,
            int(main.block_table.shape[1]),
            _tensor_storage_signature(raw.token_to_req[:rows]),
            _tensor_storage_signature(positions),
            _tensor_storage_signature(raw.seq_lens),
            _tensor_storage_signature(cu_q_candidate) if cu_q_candidate is not None else None,
        )
        attr_name = "qsa_c8_gbsa_metadata" if is_c8 else "qsa_gbsa_metadata"
        prepared = prepared_this_step.get(step_signature)
        if prepared is not None:
            setattr(main, attr_name, prepared)
            if is_c8:
                main.qsa_c8_gbsa_rows = rows
                main.qsa_c8_used_q = prepared_this_step.get(("gbsa_used_q", *step_signature))
                main.qsa_c8_has_visible = prepared_this_step.get(("gbsa_has_visible", *step_signature))
            return
        if graph_cu_q is not None and isinstance(graph_offsets, torch.Tensor):
            if max_query_len == 1 and rows == requests:
                torch.arange(requests + 1, out=graph_cu_q)
            else:
                graph_cu_q.copy_(graph_offsets)
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
        # Metadata generation consumes the GBSA geometry and counts.  Selected
        # indices are produced later by LI and passed to the attention operator.
        sparse_idx = torch.zeros(
            (num_kv_heads, rows, max_groups),
            dtype=torch.int32,
            device=positions.device,
        )
        if cu_q_candidate is None:
            cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
            kv_lengths = visible
            used_q = None
        else:
            cu_q = cu_q_candidate
            kv_lengths = raw.seq_lens
            used_q = torch.minimum(cu_q.diff().to(torch.int32), kv_lengths) if is_c8 else None
        common = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=kv_lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=quant_mode,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        if used_q is not None:
            common["seqused_q"] = used_q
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
        if full_graph:
            # Capture and padded replay share a fixed graph geometry (rows and
            # block_table width) even when live `requests` or input tensor
            # storage pointers differ from capture time.
            buffer_key = (
                "gbsa",
                quant_mode,
                max_query_len if graph_cu_q is None else None,
                int(layer.num_heads),
                num_kv_heads,
                int(layer.head_dim),
                max_groups,
                rows,
                int(main.block_table.shape[1]),
            )
            result = self._persistent_metadata(buffer_key, generated)
        else:
            result = generated
        setattr(main, attr_name, result)
        if is_c8:
            main.qsa_c8_gbsa_rows = rows
            if used_q is not None:
                cached_used_q = (
                    self._persistent_metadata(("gbsa_used_q", rows, requests), used_q) if full_graph else used_q
                )
            else:
                cached_used_q = None
            if cu_q_candidate is not None:
                req_idx = torch.where(token_to_req < 0, token_to_req + requests, token_to_req)
                has_visible = ((positions >= 0) & (kv_lengths[req_idx] > 0)).view(-1, 1, 1)
            else:
                has_visible = (visible > 0).view(-1, 1, 1)
            cached_has_visible = (
                self._persistent_metadata(("gbsa_has_visible", rows), has_visible) if full_graph else has_visible
            )
            main.qsa_c8_used_q = cached_used_q
            main.qsa_c8_has_visible = cached_has_visible
            prepared_this_step[("gbsa_used_q", *step_signature)] = cached_used_q
            prepared_this_step[("gbsa_has_visible", *step_signature)] = cached_has_visible
        prepared_this_step[step_signature] = result


__all__ = ["Qwen4ExpPreparedInputAdapter"]
