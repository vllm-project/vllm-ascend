# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 index projections, MQA and cross-layer candidate selection."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
import torch_npu
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41CacheLayer,
    DeepseekV41FoldedIndexBackend,
    DeepseekV41IndexerBackend,
    scatter_cache_sk,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v41.cache_config import (
    make_folded_index_cache_spec,
    make_index_cache_spec,
    uses_a5_packed_cache,
)
from vllm_ascend.ops.triton.fold_indexer_cache import INDEX_KEY_BYTES, INDEX_SCALE_BYTES
from vllm_ascend.ops.triton.paged_mqa_rows import build_mqa_rows
from vllm_ascend.ops.triton.prepare_indexer_indices import (
    prepare_indexer_indices,
    register_indexer_warmup,
)
from vllm_ascend.ops.triton.quantize_indexer_query import (
    _QUANTIZE_INDEXER_QUERY_KERNEL,
    quantize_indexer_query,
)
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import quantize_mxfp4_indexer
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, MQA_PAGE_ROWS, supports_mqa_heads
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    wait_for_device_metadata,
)

_QW_FLASH_SHAPE = (5120, 1280, 32, 128, 64)
_logger = logging.getLogger(__name__)
_audited = set()
_observed = set()


class DeepseekV41Indexer(nn.Module):
    """Small side attention that selects compressed KV positions.

    All index heads are replicated on each TP rank for the correctness path,
    so every rank produces identical sparse indices without an all-reduce.
    """

    def __init__(
        self,
        config,
        owns_k,
        vllm_config,
        prefix,
        compress_ratio,
        quant_config=None,
        is_candidate_source=False,
        *,
        main_q_projection,
    ):
        super().__init__()
        self.owns_k = owns_k
        self.packed_cache_ops = DeviceOperator.get_dsv41_packed_cache_ops()
        self.compress_ratio = compress_ratio
        self.mqa_context = vllm_config.model_config.max_model_len
        self.n_heads = int(config.index_n_heads)
        self.width = int(config.index_head_dim)
        self.rope_width = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        # Declarative JIT warmup for both indexer kernels; the model runner
        # holds the registry window open during model construction.
        register_indexer_warmup(self.index_topk, compress_ratio, vllm_config)
        _QUANTIZE_INDEXER_QUERY_KERNEL.register_warmup(vllm_config)
        self.softmax_scale = self.width**-0.5
        self.weights_scale = self.softmax_scale * self.n_heads**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.width,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
            return_bias=False,
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
            return_bias=False,
        )
        self.fused_prologue_qw = None
        shape = (config.hidden_size, config.q_lora_rank, self.n_heads, self.width, self.rope_width)
        # The QW kernel is specialized for this Flash shape and transposes
        # wq_b/weights_proj into a QW-only layout at load time, bypassing LoRA.
        if (
            self.packed_cache_ops is not None
            and shape == _QW_FLASH_SHAPE
            and self.weights_proj.weight.dtype == torch.bfloat16
            and main_q_projection.can_share_mxfp8_input(self.wq_b, group_size=32)
            and getattr(vllm_config, "lora_config", None) is None
        ):
            from ops.indexer_prologue_qw_vllm import indexer_prologue_qw  # type: ignore[import-not-found]

            self.fused_prologue_qw = indexer_prologue_qw
        if owns_k:
            self.wk = nn.Linear(
                config.head_dim,
                self.width,
                bias=False,
                dtype=torch.bfloat16,
            )
            self.k_norm = RMSNorm(self.width, eps=config.rms_norm_eps, dtype=torch.bfloat16)
            self.k_cache = DeepseekV41CacheLayer(
                vllm_config,
                f"{prefix}.k_cache",
                FullAttentionManager.layer_config(
                    make_index_cache_spec(
                        block_size=vllm_config.cache_config.block_size,
                        head_size=self.width,
                        compress_ratio=compress_ratio,
                    )
                ),
                DeepseekV41IndexerBackend,
            )
            self.k_cache_folded = (
                DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.k_cache_folded",
                    FullAttentionManager.layer_config(
                        make_folded_index_cache_spec(block_size=vllm_config.cache_config.block_size)
                    ),
                    DeepseekV41FoldedIndexBackend,
                )
                if is_candidate_source and uses_a5_packed_cache()
                else None
            )

    def process_weights_after_loading(self):
        if self.fused_prologue_qw is None:
            return
        weight = self.wq_b.weight
        scale = self.wq_b.weight_scale
        # The MXFP8 linear method puts K first. QW needs output channels first
        # for both tensors, including when finalization runs again after a reload.
        if scale.shape[0] != self.n_heads * self.width:
            weight.data = torch_npu.npu_format_cast(weight.data.T, ACL_FORMAT_FRACTAL_NZ)
            scale.data = scale.data.transpose(0, 1)
        head_weight = self.weights_proj.weight
        head_weight.data = torch_npu.npu_format_cast(head_weight.data, ACL_FORMAT_FRACTAL_NZ)

    @staticmethod
    def _output(linear, value):
        output = linear(value)
        return output[0] if isinstance(output, tuple) else output

    def update_keys(self, latent, slots, cos, sin, *, dense_query=None):
        """Publish source-owned index K before latent is RoPE'd as long KV."""
        if not self.owns_k or latent.shape[0] == 0:
            return
        key = self.k_norm(self.wk(latent)).view(-1, 1, self.width)
        DeviceOperator.apply_partial_rotary_inplace(key, cos, sin, start=self.width - self.rope_width, end=self.width)
        key = key.squeeze(1)
        k_cache, scale_cache = self.k_cache.kv_cache
        if self.packed_cache_ops is not None:
            folded = None
            if self.k_cache_folded is not None:
                folded = self.k_cache_folded.kv_cache
            if folded is None and dense_query is None:
                return self.packed_cache_ops.write_index_cache((k_cache, scale_cache), slots, key)
            return self.packed_cache_ops.write_index_cache(
                (k_cache, scale_cache),
                slots,
                key,
                dense_query=dense_query,
                folded=folded,
            )
        quantized, scale = torch_npu.npu_dynamic_quant(key, dst_type=torch.int8)
        scatter_cache_sk(k_cache, slots, quantized)
        scatter_cache_sk(
            scale_cache,
            slots,
            scale.unsqueeze(-1).to(torch.float16),
        )

    def select(
        self,
        hidden_states,
        qr,
        positions,
        cos,
        sin,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
    ):
        """Score index K, optionally filter blocks, then return position TopK."""
        query = self.project_query(qr)
        self.apply_query_rope(query, cos, sin)
        weights = self.project_weights(hidden_states)

        return self.select_projected(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=is_candidate_source,
            uses_candidate_filter=uses_candidate_filter,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            candidates=candidates,
            candidate_lengths=candidate_lengths,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
        )

    def project_query(self, qr):
        return self._output(self.wq_b, qr).unflatten(-1, (self.n_heads, self.width))

    def project_fused(self, hidden_states, quantized_qr, qr_scale, cos, sin):
        """Reuse the main Q projection's MXFP8 inputs, with no second quantize."""
        prologue = cast(Callable[..., tuple[torch.Tensor, ...]], self.fused_prologue_qw)
        return prologue(
            hidden_states,
            quantized_qr,
            self.wq_b.weight.data,
            self.weights_proj.weight.data,
            qr_scale,
            self.wq_b.weight_scale.data,
            sin.view(-1, self.rope_width),
            cos.view(-1, self.rope_width),
            softmax_scale=self.weights_scale,
        )

    def apply_query_rope(self, query, cos, sin):
        DeviceOperator.apply_partial_rotary_inplace(query, cos, sin, start=self.width - self.rope_width, end=self.width)

    def project_weights(self, hidden_states):
        return self._output(self.weights_proj, hidden_states).float() * self.weights_scale

    def quantize_query(self, query):
        if self.packed_cache_ops is not None:
            return quantize_mxfp4_indexer(query)
        return quantize_indexer_query(query)

    def _select_tree(self, query, weights, positions, cache, metadata, **options):
        """Score committed prefix and private emitting ancestors independently."""
        from vllm_ascend.ops import packaged_attention as ops
        from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import merge_a5_tree_indexer_topk

        plan = metadata.tree_plan
        q = options["quantized_query"]
        qs = options["query_scale"].view(q.shape[0], q.shape[1], 2, 2)
        weights = weights.float().contiguous()
        topk = options["topk"]
        ratio = options["compress_ratio"]
        candidates = options["candidates"]
        lengths = options["candidate_lengths"]
        selected = options["indices_output"]
        selected_lengths = options["topk_lengths"]
        producer = options["is_candidate_source"]
        consumer = options["uses_candidate_filter"]
        block_size = options["candidate_block_size"]
        if metadata.qli_metadata is not None:
            wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(metadata.qli_metadata))

        # Ordinary prompt chunks retain causal QLI/QSLI and linear writes.
        # Preserve their candidates before merging the tree rows below.
        if plan["mixed"]:
            _, linear_candidates = self.packed_cache_ops.run_a5_indexer(
                query, weights, positions, cache, metadata, **options
            )
            if producer:
                candidates.copy_(linear_candidates)
        live = plan["req_valid"][:, None]
        used = (plan["prefix"] // ratio).int().contiguous()
        common = dict(
            cu_seqlens_q=plan["query_start_loc"].int().contiguous(),
            seqused_k=used,
            cmp_residual_k=None,
            mask_mode=0,
            cmp_ratio=ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            max_seqlen_q=-1,
        )
        geometry = dict(
            batch_size=plan["n_req"], max_seqlen_k=-1, num_heads_q=q.shape[1], num_heads_k=1, head_dim=128, topk=topk
        )
        if consumer:
            if len(cache) != 3 or block_size != 8:
                raise ValueError("A5 QSLI requires folded 8-row candidate blocks")
            # The linear pass needs its original candidate lengths on every
            # consumer. Only the prefix pass excludes prefill and empty prefixes.
            # Keep zero-prefix tree rows live for the private ancestor merge.
            prefix_lengths = torch.where(live & (plan["start"][:, None] >= ratio), lengths, 0).contiguous()
            op_meta = ops.quant_sparse_lightning_indexer_metadata(
                prefix_lengths, **common, **geometry, quant_mode=1, candidate_block_size=block_size
            )
            ids, values = ops.quant_sparse_lightning_indexer(
                q,
                cache[2].squeeze(2),
                weights,
                qs,
                candidates,
                prefix_lengths,
                topk,
                1,
                block_size,
                **common,
                block_table=metadata.block_table,
                metadata=op_meta,
                return_value=True,
            )
        else:
            candidate_args = dict(
                candidate_topk_blocks=options["candidate_topk_blocks"] if producer else -1,
                candidate_block_size=block_size if producer else -1,
            )
            op_meta = ops.quant_lightning_indexer_metadata(**common, **geometry, **candidate_args)
            # The packaged dispatcher views both scales as E8M0 for CANN.
            ids, values, blocks, counts = ops.quant_lightning_indexer(
                q,
                cache[0],
                weights,
                qs,
                cache[1].unflatten(-1, (2, 2)),
                topk,
                5,
                **common,
                **candidate_args,
                block_table=metadata.block_table,
                metadata=op_meta,
                return_value=True,
            )
            if producer:
                blocks = torch.where(live[:, :, None], blocks, candidates if plan["mixed"] else -1)
                counts = torch.where(live, counts, lengths if plan["mixed"] else 0)
                candidates.copy_(blocks)
                lengths.copy_(counts)
        joint, sizes = merge_a5_tree_indexer_topk(
            plan,
            ratio,
            metadata.block_table.shape[1],
            metadata.tree_scratch,
            ids,
            values,
            q,
            qs,
            weights,
            cache[0],
            cache[1],
            topk=topk,
        )
        winners = joint.squeeze(1)
        if plan["mixed"]:
            winners = torch.where(live, winners, selected)
            sizes = torch.where(live, sizes, selected_lengths)
        selected.copy_(winners)
        selected_lengths.copy_(sizes)
        return selected, candidates

    def select_projected(
        self,
        query,
        weights,
        positions,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
        quantized_query=None,
        query_scale=None,
    ):
        """Run QLI V2 on paged INT8 K; candidates are block IDs, not positions.

        Source and consumer share [tokens, 1, candidate_topk_blocks] INT32
        block IDs only within this forward. Query quantization and position
        ordering stay outside the native QLI/candidate operator.
        """
        candidate_shape = (query.shape[0], 1, candidate_topk_blocks)
        topk = self.index_topk
        if query.shape[0] == 0:
            selected = (
                torch.full((0, topk), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates
        if getattr(source_metadata, "tree_plan", None) is not None:
            if quantized_query is None:
                quantized_query, query_scale = self.quantize_query(query)
            return self._select_tree(
                query,
                weights,
                positions,
                source_cache,
                source_metadata,
                topk=topk,
                compress_ratio=self.compress_ratio,
                is_candidate_source=is_candidate_source,
                uses_candidate_filter=uses_candidate_filter,
                candidate_topk_blocks=candidate_topk_blocks,
                candidate_block_size=candidate_block_size,
                candidates=candidates,
                candidate_lengths=candidate_lengths,
                topk_lengths=topk_lengths,
                indices_output=indices_output,
                quantized_query=quantized_query,
                query_scale=query_scale,
            )
        if source_metadata.max_cache_seq_len == 0:
            if indices_output is not None:
                indices_output.fill_(-1)
            if topk_lengths is not None:
                topk_lengths.zero_()
            if is_candidate_source and candidate_lengths is not None:
                candidate_lengths.zero_()
            selected = (
                torch.full((query.shape[0], 0), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates

        if self.packed_cache_ops is not None:
            return self.packed_cache_ops.run_a5_indexer(
                query,
                weights,
                positions,
                source_cache,
                source_metadata,
                topk=topk,
                compress_ratio=self.compress_ratio,
                is_candidate_source=is_candidate_source,
                uses_candidate_filter=uses_candidate_filter,
                candidate_topk_blocks=candidate_topk_blocks,
                candidate_block_size=candidate_block_size,
                candidates=candidates,
                candidate_lengths=candidate_lengths,
                topk_lengths=topk_lengths,
                indices_output=indices_output,
                quantized_query=quantized_query,
                query_scale=query_scale,
            )

        if quantized_query is None:
            quantized_query, query_scale = self.quantize_query(query)
        weights = weights.to(torch.float16)
        key, key_scale = source_cache
        key_scale = key_scale.squeeze(-1)  # Preserve the Hybrid cache page stride.
        cu_seqlens_q = source_metadata.query_start_loc
        seqused_k = source_metadata.cache_seq_lens
        residual = source_metadata.cmp_residual
        common = dict(
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            cmp_residual_k=residual,
            max_seqlen_q=source_metadata.max_query_len,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=self.compress_ratio,
        )
        # Sequence metadata may be staged on another stream. Candidate lengths
        # are produced by the source in this forward and must be consumed on the
        # current stream, including during ACL graph capture/replay.
        op_metadata = source_metadata.qli_metadata
        wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(op_metadata))
        mode = 1 if is_candidate_source else 2 if uses_candidate_filter else 3
        candidate_block_length = candidate_lengths if uses_candidate_filter else None
        if uses_candidate_filter:
            if candidate_block_length is None:
                raise ValueError("A3 QSLI consumer requires source candidate lengths")
            op_metadata = torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata(
                quantized_query.shape[1],
                key.shape[2],
                quantized_query.shape[2],
                topk,
                2,
                candidate_block_length=candidate_block_length,
                batch_size=seqused_k.numel(),
                max_seqlen_k=source_metadata.max_cache_seq_len,
                **common,
            )
        selected, _, candidate_out, candidate_len = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            quantized_query,
            key,
            weights,
            query_scale,
            key_scale,
            topk,
            2,
            block_table=source_metadata.block_table,
            metadata=op_metadata,
            candidate_topk_index=candidates if uses_candidate_filter else None,
            candidate_block_length=candidate_block_length,
            candidate_mode=mode,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            **common,
        )
        if is_candidate_source and candidate_lengths is not None:
            candidate_lengths.copy_(candidate_len)
        selected = prepare_indexer_indices(
            selected.squeeze(1),
            positions,
            self.compress_ratio,
            indices_output=indices_output,
            lengths_output=topk_lengths,
            max_model_len=getattr(self, "mqa_context", None),
        )
        return selected, candidate_out if is_candidate_source else candidates


def page_view(cache, page_rows):
    if not isinstance(cache, (tuple, list)) or len(cache) != 2:
        raise ValueError("expected a pair of index K and E8M0 views")
    key, scale = cache
    if key.dtype != torch.uint8 or scale.dtype != torch.uint8 or key.device != scale.device:
        raise ValueError("expected uint8 K and E8M0 on the same device")
    if key.ndim != 4:
        raise ValueError(f"unexpected index K shape {key.shape}")
    pages, rows, heads, width = key.shape
    if pages == 0 or rows != page_rows or rows not in MQA_PAGE_ROWS or heads != 1 or width != INDEX_KEY_BYTES:
        raise ValueError(f"unexpected index K shape {key.shape} for {page_rows} physical rows per page")
    if scale.shape == (pages, rows, 1, 2, 2):
        if scale.stride()[-2:] != (2, 1):
            raise ValueError("expected densely packed E8M0 pairs")
        scale = scale.view(pages, rows, 1, INDEX_SCALE_BYTES)
    if scale.shape != (pages, rows, 1, INDEX_SCALE_BYTES):
        raise ValueError(f"unexpected index scale shape {scale.shape}")
    stride = key.stride(0)
    row_bytes = INDEX_KEY_BYTES + INDEX_SCALE_BYTES
    if (
        stride < rows * row_bytes
        or stride % INDEX_SCALE_BYTES
        or key.stride()[1:] != (INDEX_KEY_BYTES, INDEX_KEY_BYTES, 1)
        or scale.stride() != (stride, INDEX_SCALE_BYTES, INDEX_SCALE_BYTES, 1)
        or key.untyped_storage().data_ptr() != scale.untyped_storage().data_ptr()
        or scale.storage_offset() - key.storage_offset() != rows * INDEX_KEY_BYTES
    ):
        raise ValueError("index pages must contain dense K followed by dense E8M0 in the same storage")
    return key.as_strided((pages, rows, 1, row_bytes), (stride, row_bytes, row_bytes, 1), key.storage_offset())


def audited_page_view(cache, source, page_rows):
    try:
        view = page_view(cache, page_rows)
    except ValueError as exc:
        marker = (source, False)
        if marker not in _audited:
            _audited.add(marker)
            _logger.warning("Index KV zero-copy rejected for %s: %s", source, exc)
        return None
    marker = (source, True)
    if marker not in _audited:
        _audited.add(marker)
        key, scales = cache
        _logger.info(
            "Index KV zero-copy for %s: view=%s stride=%s K/SF gap=%d bytes",
            source,
            tuple(view.shape),
            view.stride(),
            scales.data_ptr() - key.data_ptr(),
        )
    return view


def supports_paged_inputs(query, scale, weights, positions, slots, metadata, *, dense=True):
    tokens, heads, width = query.shape
    return (
        width == INDEX_KEY_BYTES
        and query.is_contiguous()
        and query.dtype in (torch.int8, torch.uint8)
        and tokens > 0
        and positions.numel() == tokens
        and (slots is None or (slots.numel() >= tokens and slots.is_contiguous()))
        and (
            (
                scale.shape in ((tokens, heads, INDEX_SCALE_BYTES), (tokens, heads, 2, 2))
                and scale.is_contiguous()
                and scale.dtype == torch.uint8
            )
            or (
                dense
                and scale.shape == (tokens * heads, 2)
                and scale.stride() == (1, tokens * heads)
                and scale.dtype == torch.int16
            )
        )
        and supports_mqa_heads(heads, dense=dense)
        and weights.shape == (tokens, heads)
        and metadata.block_table.dtype == torch.int32
        and metadata.block_table.stride(1) == 1
        and metadata.num_reqs > 0
        and positions.is_contiguous()
        and all(t is not None and t.is_contiguous() for t in (metadata.query_start_loc, metadata.cache_seq_lens))
    )


@dataclass
class DenseMQAPlan:
    group_id: int
    inputs: tuple | None = None
    topk_lengths: torch.Tensor | None = None


def prepare_mqa_sources(attn_metadata, group_id, heads, topk):
    # Each capture gets its own holders. The captured producer refreshes the
    # actual values on every replay, even when all tensor addresses stay fixed.
    planes = {}
    for name, index in attn_metadata.items():
        if not name.endswith(".indexer.k_cache"):
            continue
        swa = attn_metadata.get(name.removesuffix(".indexer.k_cache") + ".swa_cache")
        if swa is None or swa.positions is None:
            continue
        if (
            index.global_metadata is not None
            or index.cache_seq_lens is None
            or not index.num_reqs
            or not index.num_input_tokens
        ):
            continue
        slots = swa.flat_slot_mapping
        positions = swa.positions[: index.num_input_tokens]
        if (
            positions.numel() != index.num_input_tokens
            or slots is None
            or slots.numel() < positions.numel()
            or not positions.is_contiguous()
            or not slots.is_contiguous()
        ):
            continue
        # The sign of the original SWA slot defines a live query. A real C2
        # query can have no compressed write slot on this token.
        row_key = (
            positions.data_ptr(),
            positions.numel(),
            slots.data_ptr(),
            index.query_start_loc.data_ptr(),
            index.num_reqs,
            index.cache_seq_lens.data_ptr(),
            index.compress_ratio,
        )
        table = index.block_table
        plane_key = row_key, table.data_ptr(), table.shape, table.stride(), index.storage_block_size
        if plane_key not in planes:
            planes[plane_key] = (DenseMQAPlan(group_id), positions, slots, index)
        if swa.flashmla_mqa_plans is None:
            swa.flashmla_mqa_plans = {}
        swa.flashmla_mqa_plans[name] = planes[plane_key][0]

    if not planes:
        return None

    def prepare():
        from vllm_ascend.third_party.deepgemm import load_deepgemm

        deep_gemm = load_deepgemm()
        schedules = {}
        for key, (plan, positions, slots, index) in planes.items():
            lengths = torch.empty_like(positions, dtype=torch.int32)
            visible, owners, pages = build_mqa_rows(
                positions, slots, index, topk, lengths, index.compress_ratio, index.storage_block_size
            )
            row_key = key[0]
            if row_key not in schedules:
                schedules[row_key] = deep_gemm.get_paged_mqa_logits_metadata(visible.unsqueeze(1), heads, owners)
            plan.inputs = visible, owners, pages, schedules[row_key]
            plan.topk_lengths = lengths

    return prepare


def _paged_logits(
    views,
    query,
    scale,
    weights,
    positions,
    slots,
    metadata,
    max_context,
    topk,
    lengths,
    *,
    ratio=2,
    return_rows=False,
    plan=None,
    row_offset=0,
):
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    deep_gemm = load_deepgemm()
    tokens, heads, _ = query.shape
    if plan is None:
        visible, owners, table = build_mqa_rows(
            positions, slots, metadata, topk, lengths, ratio, views.shape[1], row_offset=row_offset
        )
        schedule = deep_gemm.get_paged_mqa_logits_metadata(visible.unsqueeze(1), heads, owners)
    else:
        visible, owners, table, schedule = plan.inputs
        if lengths is not None:
            lengths.copy_(plan.topk_lengths.view_as(lengths))
    bounds = visible.unsqueeze(1)
    packed_scale = (
        scale if scale.dtype == torch.int16 else scale.view(torch.int16).view(tokens * heads, 2).t().contiguous().t()
    )
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(
        (query.view(torch.int8).unsqueeze(1), packed_scale),
        views,
        weights.to(torch.bfloat16).contiguous(),
        bounds,
        table,
        schedule,
        max_context,
        owners,
        False,
    )
    return (scores, visible, owners, table) if return_rows else (scores, visible)


_MQA_PREFILL_LOGITS_BYTES = 1024 * 1024 * 1024
_MQA_PREFILL_MAX_ROWS = 4096
_MQA_LOGITS_ALIGNMENT_BYTES = 1024


def _mqa_chunk_size(tokens, max_context):
    """Limit temporary logits for eager Prefill only."""
    row_bytes = max_context * torch.bfloat16.itemsize
    alignment = _MQA_LOGITS_ALIGNMENT_BYTES
    row_bytes = (row_bytes + alignment - 1) // alignment * alignment
    # The paged scheduler also needs per-query UB scratch, even for narrow logits.
    # Align split starts to 32 bytes for int32 metadata. Keep the final tail intact.
    limit = min(_MQA_PREFILL_MAX_ROWS, _MQA_PREFILL_LOGITS_BYTES // row_bytes)
    if tokens <= limit:
        return tokens
    return max(1, limit // 8 * 8)


def _slice_query_scale(scale, chunk, heads):
    if scale.dtype == torch.int16:
        return scale[chunk.start * heads : chunk.stop * heads]
    return scale[chunk]


_C2_GATHER_BYTES = 128 * 1024 * 1024


def _c2_prefill_pitch(tokens, metadata, max_context):
    # Amortize the copy over long queries. Bound the padded buffer without reading device lengths.
    if tokens < 4096 or tokens < metadata.num_reqs * 512:
        return 0
    width = metadata.max_cache_seq_len
    pitch = (width + 511) // 512 * 512
    if (
        width <= 0
        or width > max_context
        or pitch * metadata.num_reqs * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES) > _C2_GATHER_BYTES
    ):
        return 0
    return pitch


def _select_contiguous_c2(views, query, scale, weights, positions, metadata, pitch, output, lengths):
    from vllm_ascend.ops.triton.paged_mqa_rows import gather_c2_prefill
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    gathered = gather_c2_prefill(views, positions, metadata, pitch, output.shape[1], lengths)
    if gathered is None:
        return None
    kv, starts, stops, visible = gathered
    deep_gemm = load_deepgemm()
    tokens, heads, _ = query.shape
    chunk_size = _mqa_chunk_size(tokens, pitch)
    for first in range(0, tokens, chunk_size):
        chunk = slice(first, min(first + chunk_size, tokens))
        sf = _slice_query_scale(scale, chunk, heads)
        if sf.dtype != torch.int16:
            sf = sf.view(torch.int16).view(-1, 2)
        scores = deep_gemm.fp8_fp4_mqa_logits(
            (query[chunk].view(torch.int8), sf),
            kv,
            weights[chunk].to(torch.bfloat16).contiguous(),
            starts[chunk],
            stops[chunk],
            max_seqlen_k=pitch,
        )
        # DeepGEMM stores each row relative to its start. DeepSelect returns request-local indices.
        _topk(scores, visible[chunk], output[chunk])
        del scores
    return output


def select_c2_mqa(views, query, scale, weights, positions, slots, metadata, max_context, output, lengths, *, plan=None):
    import deep_select  # type: ignore[import-not-found]

    topk = output.shape[1]
    out_alignment = deep_select.get_stride_requirement()[1]
    if (
        output.dtype != torch.int32
        or output.stride(1) != 1
        or output.stride(0) * output.element_size() % out_alignment
        or not supports_paged_inputs(query, scale, weights, positions, slots, metadata)
    ):
        return None
    if slots is not None or plan is not None:
        scores, visible = _paged_logits(
            views, query, scale, weights, positions, slots, metadata, max_context, topk, lengths, plan=plan
        )
        _topk(scores, visible, output)
        return output

    tokens, heads, _ = query.shape
    pitch = _c2_prefill_pitch(tokens, metadata, max_context)
    if (
        pitch >= topk
        and views.storage_offset() % 32 == 0
        and views.stride(0) % 32 == 0
        and metadata.max_cache_seq_len <= metadata.block_table.shape[1] * views.shape[1]
    ):
        selected = _select_contiguous_c2(views, query, scale, weights, positions, metadata, pitch, output, lengths)
        if selected is not None:
            return selected
    chunk_size = _mqa_chunk_size(tokens, max_context)
    for first in range(0, tokens, chunk_size):
        chunk = slice(first, min(first + chunk_size, tokens))
        scores, visible = _paged_logits(
            views,
            query[chunk],
            _slice_query_scale(scale, chunk, heads),
            weights[chunk],
            positions[chunk],
            None,
            metadata,
            max_context,
            topk,
            None if lengths is None else lengths[chunk],
            row_offset=first,
        )
        _topk(scores, visible, output[chunk])
        del scores
    return output


def _topk(scores, valid, output, *, sorted_index=False):
    import deep_select  # type: ignore[import-not-found]

    deep_select.topk(
        scores,
        output.shape[1],
        end=valid,
        sorted_index=sorted_index,
        indices_type=torch.int32,
        idx_oob_fill_value=-1,
        return_value=False,
        output_idx=output,
    )


def _select_candidates(scores, visible, candidates, block_size):
    from vllm_ascend.ops.tilelang.candidate_block_max import candidate_block_max

    block_scores, block_counts = candidate_block_max(scores, visible, block_size)
    _topk(block_scores, block_counts, candidates, sorted_index=True)


def _sparse_select(view, query, scale, weights, candidates, plan, block_size, output, lengths):
    from vllm_ascend.ops.tilelang.restore_candidate_indices import restore_candidate_indices_
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    deep_gemm = load_deepgemm()

    visible, owners, pages, compact, schedule = plan
    packed_scale = scale.view(torch.int16).view(-1, 2)
    if schedule is None:
        schedule = deep_gemm.get_paged_sparse_mqa_logits_metadata(
            visible,
            pages,
            owners,
            view.shape[1],
            candidates,
            torch.int8,
            block_size,
        )
    logits = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (query.view(torch.int8).unsqueeze(1), packed_scale),
        view,
        weights.to(torch.bfloat16).contiguous(),
        schedule,
        candidates.shape[1],
        block_size,
    )
    _topk(logits, compact, output)
    restore_candidate_indices_(output, candidates, compact, block_size)
    if lengths is not None:
        torch.clamp(compact, max=output.shape[1], out=lengths.view_as(compact))
    return visible, owners, pages, compact, schedule


def select_c1_mqa(
    source_cache,
    source,
    layer,
    produce,
    block_size,
    query,
    scale,
    weights,
    positions,
    slots,
    metadata,
    max_context,
    shared,
    *,
    plan=None,
):
    import deep_select  # type: ignore[import-not-found]

    from vllm_ascend.ops.tilelang.candidate_compact_lengths import candidate_compact_lengths

    tokens = positions.numel()
    if produce:
        shared.flashmla_c1_plan = None
    view = audited_page_view(source_cache[:2], source, metadata.storage_block_size)
    if view is None or not supports_paged_inputs(query, scale, weights, positions, slots, metadata, dense=produce):
        return None
    candidates = shared.candidates[:tokens, 0, :]
    output = shared.topk_indices[:tokens]
    lengths = None if shared.topk_lengths is None else shared.topk_lengths[:tokens]
    alignment = deep_select.get_stride_requirement()[1]
    if any(t.stride(0) * t.element_size() % alignment for t in (candidates, output)):
        return None
    key = (view.data_ptr(), metadata.block_table.data_ptr(), metadata.cache_seq_lens.data_ptr(), tokens)
    sparse_plan = None
    if not produce:
        state = shared.flashmla_c1_plan
        if state is None:
            return None
        producer_key, sparse_plan = state
        if producer_key != key:
            raise RuntimeError("C1 candidate producer and consumers must share the same index K and page table")

    # Decode shares the producer's full row table and the first consumer's
    # schedule across layers, including eager steps without a graph plan.
    chunk_size = tokens
    if slots is None and plan is None and sparse_plan is None:
        # Sparse consumers only score candidate blocks and may fit in one launch.
        width = max_context if produce else candidates.shape[1] * block_size
        chunk_size = _mqa_chunk_size(tokens, width)
    keep_plan = chunk_size == tokens
    topk = output.shape[1]
    for first in range(0, tokens, chunk_size):
        if keep_plan:
            q, sf, w, pos = query, scale, weights, positions
            blocks, out, chunk_lengths = candidates, output, lengths
        else:
            chunk = slice(first, min(first + chunk_size, tokens))
            q, w, pos = query[chunk], weights[chunk], positions[chunk]
            sf = _slice_query_scale(scale, chunk, query.shape[1])
            blocks, out = candidates[chunk], output[chunk]
            chunk_lengths = None if lengths is None else lengths[chunk]
        if produce:
            scores, visible, owners, pages = _paged_logits(
                view,
                q,
                sf,
                w,
                pos,
                slots,
                metadata,
                max_context,
                topk,
                chunk_lengths,
                ratio=1,
                return_rows=True,
                plan=plan,
                row_offset=first,
            )
            _select_candidates(scores, visible, blocks, block_size)
            _topk(scores, visible, out)
            del scores
            if keep_plan:
                compact = candidate_compact_lengths(blocks, visible, block_size)
                sparse_plan = visible, owners, pages, compact, None
        else:
            # For split batches, retain candidate IDs and regenerate only the
            # current chunk's row table and sparse schedule in each consumer.
            chunk_plan = sparse_plan
            if chunk_plan is None:
                visible, owners, pages = build_mqa_rows(
                    pos, slots, metadata, topk, None, 1, view.shape[1], row_offset=first
                )
                compact = candidate_compact_lengths(blocks, visible, block_size)
                chunk_plan = visible, owners, pages, compact, None
            selected_plan = _sparse_select(view, q, sf, w, blocks, chunk_plan, block_size, out, chunk_lengths)
            if keep_plan:
                sparse_plan = selected_plan
    shared.flashmla_c1_plan = key, sparse_plan
    if layer not in _observed:
        _observed.add(layer)
        _logger.info(
            "C1 %s MQA + DeepSelect selected for layer %s: %s page=%s candidates=%s",
            "dense producer" if produce else "sparse consumer",
            layer,
            tuple(query.shape),
            tuple(view.shape),
            tuple(candidates.shape),
        )
    return output
