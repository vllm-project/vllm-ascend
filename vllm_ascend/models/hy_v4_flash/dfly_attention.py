# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly query projection, paged attention and C8 dispatch."""

from collections.abc import Callable
from typing import TYPE_CHECKING
from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.triton_utils import HAS_TRITON, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash.attention_utils import HY4MLACacheMixin
from vllm_ascend.models.hy_v4_flash.dfly_cache import ATTENTION_BATCH_CHUNK
from vllm_ascend.models.hy_v4_flash.dfly_mla_prolog import DFlyMlaProlog, PrologInputs
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.ops.triton.hy_v4_flash.compact_draft_c8_rows import compact_draft_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.merge_paged_c8_partitions import merge_paged_c8_partitions
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    c8_sparse_attention as c8_sparse_attention,
)
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    dequantize_c8_rows as dequantize_c8_rows,
)
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    head_bmm as head_bmm,
)
from vllm_ascend.ops.triton.hy_v4_flash.prepare_paged_c8_metadata import prepare_paged_c8_metadata
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod

if TYPE_CHECKING:
    from vllm.transformers_utils.configs.hy_v4 import HYV4Config

    from vllm_ascend.worker.v2.spec_decode.dfly.target_reuse import DFlyTargetAttention

FP8 = torch.float8_e4m3fn
_QUANT_PER_TILE, _SPARSE_INDICES_ONLY, _MLA_ABSORB, _COMBINED_SCALE = 2, 0, 2, 1


def draft_c8_attention(
    query: torch.Tensor,
    rows: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    block_size: int,
) -> torch.Tensor:
    """Attend to gathered byte C8 rows, retaining causal draft selections.

    Query is [B*Q, H, 576], selections are [B, Q, K], and rows hold one
    shared history per request [B, K, 656]. Return [B*Q, H, 512], keeping
    empty queries zero. Inputs remain read-only, including packed target KV.
    """
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected)
    batch, width = rows.shape[:2]
    # Page the compacted staging buffer so each query shares physical rows.
    pages_per_req = triton.cdiv(width, block_size)
    rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
    packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
    block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
    block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)


def draft_paged_c8_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    scratch_first_page: int,
    payload: torch.Tensor,
    rope: torch.Tensor,
    scales: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    write_cache: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """Read target pages and temporary draft rows with one partitioned QSFA.

    The target supplies its existing C8 writer; only the reserved scratch pages
    are writable through write_cache(slots, payload, rope, scales). Historical
    pages and every other input stay read-only. Query is [B*Q, H, 576], the
    cache has byte rows [capacity, 656], and the return is [B*Q, H, 512].
    """
    # Geometry/dtypes come from the DFly constructor, quantizer and compact
    # mirror allocator. Retain the dynamic scratch bound before any writes.
    batch = selected.shape[0]
    end_row = (scratch_first_page + batch) * block_size
    if scratch_first_page < 0 or end_row > cache.shape[0]:
        raise ValueError("HY4 DFly C8 scratch pages exceed the cache allocation")
    indices, tables, lengths, partition_live, slots = prepare_paged_c8_metadata(
        selected, positions, block_table, block_size, scratch_first_page, index_alignment=SFA_QSFA_TILE_SIZE
    )
    write_cache(slots, payload, rope, scales)
    packed = cache[:end_row].view(-1, block_size, 1, cache.shape[-1]).view(payload.dtype)
    context, maximum, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=torch.cat((query, query))[:, None],
        key=packed,
        value=packed,
        sparse_indices=indices,
        scale_value=scale,
        key_quant_mode=_QUANT_PER_TILE,
        value_quant_mode=_QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)


def mla_attention_probs(
    query: torch.Tensor, latent: torch.Tensor, candidates: torch.Tensor, sink: torch.Tensor, scale: float
) -> torch.Tensor:
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs


def get_mxfp8_scale_alg(linear: nn.Module, x: torch.Tensor) -> int | None:
    """Both 950 fusion kernels process pairs of 32-element MXFP8 groups."""
    scheme = getattr(linear.quant_method, "quant_method", None)
    if (
        isinstance(scheme, AscendFp8BlockLinearMethod)
        and scheme.use_mxfp8
        and scheme.mxfp8_method.group_size == 32
        and not any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
        and is_950()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.numel() > 0
        and x.shape[-1] % 64 == 0
    ):
        return scheme.mxfp8_method.dynamic_mx_quant_scale_alg
    return None


class DFlyAttention(HY4MLACacheMixin, nn.Module):
    def __init__(self, vllm_config: VllmConfig, config: "HYV4Config", prefix: str) -> None:
        super().__init__()
        if config.kv_lora_rank != 512 or config.qk_rope_head_dim != 64:
            raise ValueError("HY4 DFly requires a 512-wide MLA latent and 64 rotary dimensions")
        self.layer_name = f"{prefix}.attn"
        self.latent_dim, self.rope_dim = config.kv_lora_rank, config.qk_rope_head_dim
        self.nope_dim, self.v_dim = config.qk_nope_head_dim, config.v_head_dim
        self.kv_width = self.latent_dim + self.rope_dim
        self.local_heads = config.num_attention_heads // get_tensor_model_parallel_world_size()
        self.scale = (self.nope_dim + self.rope_dim) ** -0.5
        self.use_fp8_cache = vllm_config.cache_config.cache_dtype == "fp8"
        quant, hidden = vllm_config.quant_config, config.hidden_size
        self.q_a_proj = ReplicatedLinear(
            hidden, config.q_lora_rank, bias=False, quant_config=quant, prefix=f"{prefix}.q_a_proj"
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden, self.kv_width, bias=False, quant_config=quant, prefix=f"{prefix}.kv_a_proj_with_mqa"
        )
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.latent_dim, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            config.q_lora_rank,
            config.num_attention_heads * (self.nope_dim + self.rope_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.latent_dim,
            config.num_attention_heads * (self.nope_dim + self.v_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.kv_b_proj.skip_weight_nz_conversion = True
        self.linear_gate = ColumnParallelLinear(
            hidden,
            config.num_attention_heads * self.v_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.v_dim, hidden, bias=False, quant_config=quant, prefix=f"{prefix}.o_proj"
        )
        self.rotary_emb = get_rope(
            self.rope_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )
        self.learnable_sink_param = make_attention_sink(self.local_heads, torch.float32)
        self.register_buffer("_decode_key_projection", None, persistent=False)
        self.register_buffer("_decode_value_projection", None, persistent=False)
        self.fuse_q_norm = hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        self.fuse_output_gate = is_950() and HAS_TRITON and vllm_config.model_config.dtype == torch.bfloat16
        if self.fuse_output_gate:
            register_flash_attention_gate_warmup(vllm_config.model_config.dtype, self.local_heads * self.v_dim)
        self.target_attention: ref[DFlyTargetAttention] | None = None
        self.mla_prolog: DFlyMlaProlog | None = None
        self.context: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.post_proj_norm = RMSNorm(hidden, config.rms_norm_eps) if config.attn_post_proj_norm is not False else None

    def _project_query(self, hidden: torch.Tensor) -> torch.Tensor:
        query = self.q_a_proj(hidden)[0]
        norm = self.q_a_layernorm
        scale_alg = get_mxfp8_scale_alg(self.q_b_proj, query)
        if (
            scale_alg is not None
            and self.fuse_q_norm
            and norm.weight.dtype == query.dtype
            and query.is_contiguous()
            and (getattr(norm, "bias", None) is None or not getattr(norm, "bias_loaded", True))
        ):
            quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                query,
                norm.weight,
                epsilon=norm.variance_epsilon,
                dst_type=torch.float8_e4m3fn,
                scale_alg=scale_alg,
            )
            return self.q_b_proj(PreparedLinearInput(quantized, scale, query.dtype))[0]
        return self.q_b_proj(norm(query))[0]

    def _project_qkv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self._project_query(hidden_states).view(-1, self.local_heads, self.nope_dim + self.rope_dim)
        latent, rope = self.kv_a_proj_with_mqa(hidden_states)[0].split((self.latent_dim, self.rope_dim), -1)
        latent = self.kv_a_layernorm(latent)
        q_nope, q_rope = query.split((self.nope_dim, self.rope_dim), -1)
        q_rope, k_rope = self.rotary_emb(positions, q_rope.flatten(1).contiguous(), rope.contiguous())
        q_rope = q_rope.view(-1, self.local_heads, self.rope_dim)
        return q_nope, q_rope, latent, k_rope

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, prolog_inputs: PrologInputs | None = None
    ) -> torch.Tensor:
        absorbed = False
        if prolog_inputs is not None and self.mla_prolog is not None and self.context is not None:
            q_nope, q_rope, latent, k_rope = self.mla_prolog(self, hidden_states, prolog_inputs, self.context[0])
            absorbed = True
        else:
            q_nope, q_rope, latent, k_rope = self._project_qkv(positions, hidden_states)
        output = hidden_states.new_zeros((hidden_states.shape[0], self.local_heads * self.v_dim))
        self._forward_paged(q_nope, q_rope, latent, k_rope, output, absorbed=absorbed)
        gate = self.linear_gate(hidden_states)[0]
        if self.fuse_output_gate and output.device.type == "npu":
            # output is fresh local storage; the public fusion preserves the
            # BF16 sigmoid boundary while removing its temporary and a launch.
            flash_attention_gate(output, gate)
        else:
            output = output * gate.sigmoid()
        output = self.o_proj(output)[0]
        return self.post_proj_norm(output) if self.post_proj_norm is not None else output

    def process_weights_after_loading(self) -> None:
        if self.kv_b_proj.weight.device.type != "npu":
            return
        wk, wv = self._kv_b_weights()
        wv = wv.transpose(1, 2)
        if self._decode_key_projection is None or self._decode_value_projection is None:
            self._decode_key_projection = wk.contiguous()
            self._decode_value_projection = wv.contiguous()
        else:
            # ACLGraph replays must keep the original addresses on reload.
            self._decode_key_projection.copy_(wk)
            self._decode_value_projection.copy_(wv)

    def bind_target(self, source: "DFlyTargetAttention") -> None:
        # Weak ownership: registering the target as a submodule would make it
        # part of draft weight traversal and post-processing.
        self.target_attention = ref(source)

    def _forward_paged(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        out: torch.Tensor,
        *,
        absorbed: bool = False,
    ) -> torch.Tensor:
        if self.context is None:
            return out
        block_size, block_table, indices, query_positions = self.context
        source = self.target_attention() if self.target_attention is not None else None
        assert source is not None
        cache = source.kv_cache.view(-1, source.cache_width)
        batch, width = query_positions.shape
        if absorbed:
            # Prolog already applied the key projection to the non-rotary query.
            query = torch.cat((q_nope, q_pe), dim=-1)
            wv = self._decode_value_projection
            assert wv is not None
        else:
            query, wv = self._absorb_query(q_nope, q_pe)
        mirror = getattr(source, "dfly_c8_mirror", None)
        if mirror is not None and mirror.first_page and 1 < width <= block_size and width < indices.shape[-1]:
            # Both projection paths supply an absorbed query and unquantized draft KV.
            payload, scales = self._quantize_c8(kv_c)
            for first in range(0, batch, ATTENTION_BATCH_CHUNK):
                last = min(first + ATTENTION_BATCH_CHUNK, batch)
                requests = slice(first, last)
                tokens = slice(first * width, last * width)
                context = draft_paged_c8_attention(
                    query[tokens],
                    mirror.cache,
                    block_table[requests],
                    block_size,
                    mirror.first_page,
                    payload[tokens],
                    k_pe[tokens],
                    scales[tokens],
                    query_positions[requests],
                    indices[requests],
                    self.learnable_sink_param,
                    self.scale,
                    write_cache=mirror.write,
                )
                out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
            return out

        query_kv = self._pack_kv(kv_c, k_pe).reshape(batch, width, -1)
        share_history = (
            is_950()
            and query.device.type == "npu"
            and self.use_fp8_cache
            and cache.dtype == torch.uint8
            and source.kv_storage_width == query_kv.shape[-1] == C8_ROW_BYTES
            and 1 < width < indices.shape[-1]
        )
        for first in range(0, batch, ATTENTION_BATCH_CHUNK):
            last = min(first + ATTENTION_BATCH_CHUNK, batch)
            requests = slice(first, last)
            tokens = slice(first * width, last * width)
            selected = indices[requests]
            table = block_table[requests]
            if share_history:
                context = self._forward_c8_shared_history(
                    query[tokens], query_kv[requests], selected, cache, table, block_size
                )
            else:
                context = self._forward_reference(
                    query[tokens],
                    query_kv[requests],
                    selected,
                    cache,
                    table,
                    block_size,
                    query_positions[requests, :1, None],
                )
            out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
        return out

    def _forward_c8_shared_history(
        self,
        query: torch.Tensor,
        query_kv: torch.Tensor,
        selected: torch.Tensor,
        cache: torch.Tensor,
        table: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        # Top-K history is identical for all queries. Only the causal tail varies.
        history = selected[:, 0, : -query_kv.shape[1]].clamp_min(0)
        rows = self._gather(cache, table, block_size, history, slice(C8_ROW_BYTES))
        return draft_c8_attention(
            query,
            torch.cat((rows, query_kv), dim=1),
            selected,
            self.learnable_sink_param,
            self.scale,
            block_size=block_size,
        )

    def _forward_reference(
        self,
        query: torch.Tensor,
        query_kv: torch.Tensor,
        selected: torch.Tensor,
        cache: torch.Tensor,
        table: torch.Tensor,
        block_size: int,
        start: torch.Tensor,
    ) -> torch.Tensor:
        # Replace speculative positions with chunk-local KV, leaving target pages untouched.
        batch, width, row_size = query_kv.shape
        is_query = selected >= start
        history = selected.masked_fill(is_query, 0).clamp_min(0)
        rows = self._gather(cache, table, block_size, history.flatten(1), slice(row_size))
        offsets = (selected - start).clamp(0, width - 1)
        offsets += torch.arange(0, batch * width, width, device=selected.device)[:, None, None]
        local_rows = query_kv.flatten(0, 1).index_select(0, offsets.flatten()).view_as(rows)
        rows = torch.where(is_query.flatten(1).unsqueeze(-1), local_rows, rows).view(-1, selected.shape[-1], row_size)
        if self.use_fp8_cache:
            rows = dequantize_c8_rows(rows)
        probs = mla_attention_probs(query, rows, selected.flatten(0, 1), self.learnable_sink_param, self.scale)
        return torch.bmm(probs, rows[..., : self.latent_dim].float()).to(query.dtype)
