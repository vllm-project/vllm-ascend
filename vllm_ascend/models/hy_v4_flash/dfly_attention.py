# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly query projection, paged attention and C8 dispatch."""

from typing import TYPE_CHECKING
from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash.attention_utils import HY4MLACacheMixin
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import cache_slots, dequantize_c8_rows, head_bmm
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod

if TYPE_CHECKING:
    from vllm.transformers_utils.configs.hy_v4 import HYV4Config

    from vllm_ascend.worker.v2.spec_decode.dfly.attention_metadata import DFlyAttentionMetadata
    from vllm_ascend.worker.v2.spec_decode.dfly.target_reuse import DFlyTargetAttention

FP8 = torch.float8_e4m3fn
# Bound DFly slot staging independently of the QSFA query limit and the eager path's expanded KV.
_MAX_QSFA_ROWS = 768
_HY4_QSFA_LOCAL_HEADS = (4, 8, 16, 32)
ATTENTION_BATCH_CHUNK = 8
_HISTORY_TOPK = 2048
_LOCAL_TILE = 128


def dfly_physical_slots(
    shared_history: torch.Tensor, local_offsets: torch.Tensor, block_table: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Map shared [batch, history] positions once and retain each query's local offsets."""
    batch, width, _ = local_offsets.shape
    slots = cache_slots(block_table, block_size, shared_history.clamp_min(0))
    slots = slots.masked_fill(shared_history < 0, -1).int()
    local = F.pad(local_offsets.int(), (0, _LOCAL_TILE - local_offsets.shape[-1]), value=-1)
    return torch.cat((local, slots[:, None].expand(batch, width, -1)), dim=-1).unsqueeze(2)


def draft_c8_attention(query, cache, query_kv, slots, sink, scale):
    """Attend to the target's strided C8 payload and the draft's own KV in one softmax."""
    batch, width, _ = query_kv.shape
    return torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
        query.unflatten(0, (batch, width)),
        cache.view(FP8).view(1, cache.shape[0], 1, -1),
        slots,
        sink,
        scale,
        dfly_kv=query_kv.view(FP8),
    ).flatten(0, 1)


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
        self.context: DFlyAttentionMetadata | None = None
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

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        query = self._project_query(hidden_states).view(-1, self.local_heads, self.nope_dim + self.rope_dim)
        latent, rope = self.kv_a_proj_with_mqa(hidden_states)[0].split((self.latent_dim, self.rope_dim), -1)
        latent = self.kv_a_layernorm(latent)
        q_nope, q_rope = query.split((self.nope_dim, self.rope_dim), -1)
        q_rope, k_rope = self.rotary_emb(positions, q_rope.flatten(1).contiguous(), rope.contiguous())
        q_rope = q_rope.view(-1, self.local_heads, self.rope_dim)
        output = hidden_states.new_zeros((hidden_states.shape[0], self.local_heads * self.v_dim))
        self._forward_paged(q_nope, q_rope, latent, k_rope, output)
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
        self, q_nope: torch.Tensor, q_pe: torch.Tensor, kv_c: torch.Tensor, k_pe: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        if self.context is None:
            return out
        block_size, block_table, indices, query_positions, shared_history = self.context
        source = self.target_attention() if self.target_attention is not None else None
        assert source is not None
        cache = source.kv_cache.view(-1, source.cache_width)
        batch, width = query_positions.shape
        query, wv = self._absorb_query(q_nope, q_pe)
        query_kv = self._pack_kv(kv_c, k_pe).reshape(batch, width, -1)
        use_qsfa = (
            is_950()
            and query.device.type == "npu"
            and self.use_fp8_cache
            and cache.dtype == torch.uint8
            and source.kv_storage_width == query_kv.shape[-1] == C8_ROW_BYTES
            and query.dtype == torch.bfloat16
            and self.local_heads in _HY4_QSFA_LOCAL_HEADS
            # This builder supplies a full causal tail, with one local slot per draft token.
            and 0 < width <= _LOCAL_TILE
            and hasattr(torch.ops._C_ascend, "npu_hy4_kv_quant_sparse_flash_attention")
        )
        if use_qsfa and shared_history.shape[-1] != _HISTORY_TOPK:
            logger.warning_once(
                "HY4 DFly QSFA requires %d history candidates, got %d. Using FP32 reference attention.",
                _HISTORY_TOPK,
                shared_history.shape[-1],
            )
            use_qsfa = False
        chunk = _MAX_QSFA_ROWS // width if use_qsfa else ATTENTION_BATCH_CHUNK
        for first in range(0, batch, chunk):
            last = min(first + chunk, batch)
            requests = slice(first, last)
            tokens = slice(first * width, last * width)
            selected = indices[requests]
            table = block_table[requests]
            start = query_positions[requests, :1, None]
            if use_qsfa:
                local_positions = selected[..., -width:]
                local_offsets = (local_positions - start).masked_fill(local_positions < 0, -1)
                slots = dfly_physical_slots(shared_history[requests], local_offsets, table, block_size)
                context = draft_c8_attention(
                    query[tokens],
                    cache,
                    query_kv[requests],
                    slots,
                    self.learnable_sink_param,
                    self.scale,
                )
            else:
                context = self._forward_reference(
                    query[tokens],
                    query_kv[requests],
                    selected,
                    cache,
                    table,
                    block_size,
                    start,
                )
            out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
        return out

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
