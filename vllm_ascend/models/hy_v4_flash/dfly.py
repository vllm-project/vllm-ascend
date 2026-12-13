# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import Protocol, cast
from weakref import ref

import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyForCausalLM, HYV4DFlyFusion, HYV4DFlyHiddenCorrection
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.dfly_attention import (
    ATTENTION_BATCH_CHUNK,
    FP8,
    cache_slots,
    dequantize_c8_rows,
    draft_c8_attention,
    draft_paged_c8_attention,
    head_bmm,
    mla_attention_probs,
)
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.ops.triton.hy_v4_flash.gated_residual import gated_residual
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm
from vllm_ascend.ops.triton.step5.fused_add_rms_norm import rounded_add_rms_norm
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod

logger = init_logger_ascend(__name__)

CHECKPOINT_PREFIX = HYV4DFlyForCausalLM.checkpoint_prefix
MODEL_PREFIX = "dfly"
ACL_FORMAT_ND = 2
# Bound the temporary gathered KV and FP32 value tensors for wide draft graphs.


def _dual_rms_concat(a: torch.Tensor, b: torch.Tensor, norm_a, norm_b) -> torch.Tensor:
    """Normalize strided [T, H] inputs and return a fresh [T, 2H] tensor.

    Each norm supplies a contiguous weight [H] and variance_epsilon. Both
    halves are stored in a.dtype, without mutating inputs or norm weights.
    """
    return fused_eh_norm(
        None,
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        norm_a.variance_epsilon,
        hidden_eps=norm_b.variance_epsilon,
        enable_fp_fusion=False,
    )


def _draft_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm.weight, norm.variance_epsilon)


class DFlyTargetAttention(Protocol):
    """Read-only target cache/index contract; owned by the target model PR."""

    layer_name: str
    kv_cache: torch.Tensor
    cache_width: int
    kv_storage_width: int
    indexer: object | None
    topk_snapshot: torch.Tensor | None


class PagedC8TargetAttention(DFlyTargetAttention, Protocol):
    """Optional compact mirror maintained by the native target cache writer."""

    dfly_c8_scratch_pages: int
    dfly_c8_cache: torch.Tensor | None

    def write_dfly_c8_cache(self, slots, payload, rope, scales) -> None: ...


def target_attention_layers(target_model, config):
    """Validate the narrow target contract without importing its implementation."""
    target = getattr(target_model, "language_model", target_model)
    if not hasattr(getattr(target, "model", None), "layers"):
        raise ValueError("HY4 DFly requires an Ascend HY4 target with paged KV and Top-K reuse")
    layers = target.model.layers
    indices = tuple(layers[i].self_attn for i in config.target_index_layer)
    caches = tuple(layers[i].self_attn for i in config.target_kv_layers)
    if any(getattr(layer, "indexer", None) is None for layer in indices):
        raise ValueError("HY4 DFly target index layers must produce sparse Top-K selections")
    for layer in caches:
        if not all(hasattr(layer, field) for field in ("layer_name", "kv_cache", "cache_width", "kv_storage_width")):
            raise ValueError("HY4 DFly requires the Ascend target's paged KV reuse interface")
    return target, indices, caches


def is_decode_consumer(vllm_config):
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_consumer"


class DFlyAttention(nn.Module):
    _decode_key_projection: torch.Tensor | None
    _decode_value_projection: torch.Tensor | None

    def __init__(self, vllm_config, config, layer_idx, prefix):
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
        self.use_pd_decode = is_decode_consumer(vllm_config)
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
        self.fuse_swa_q_norm = is_950() and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        self.fuse_output_gate = is_950() and HAS_TRITON and vllm_config.model_config.dtype == torch.bfloat16
        if self.fuse_output_gate:
            register_flash_attention_gate_warmup(vllm_config.model_config.dtype, self.local_heads * self.v_dim)
        self.target_attention = cast(ref[DFlyTargetAttention], None)
        self.context = None
        self._decode_index_constants = {}
        self.post_proj_norm = RMSNorm(hidden, config.rms_norm_eps) if config.attn_post_proj_norm is not False else None

    def _project_query(self, hidden):
        query = self.q_a_proj(hidden)[0]
        scheme = getattr(self.q_b_proj.quant_method, "quant_method", None)
        norm = self.q_a_layernorm
        if (
            self.fuse_swa_q_norm
            and isinstance(scheme, AscendFp8BlockLinearMethod)
            and scheme.use_mxfp8
            and scheme.mxfp8_method.group_size == 32
            and not any(getattr(self.q_b_proj, "mxfp8_tp_padding", (0, 0)))
            and query.device.type == "npu"
            and query.dtype == norm.weight.dtype == torch.bfloat16
            and query.ndim == 2
            and query.numel() > 0
            and query.is_contiguous()
            and query.shape[-1] % 64 == 0
            and (getattr(norm, "bias", None) is None or not getattr(norm, "bias_loaded", True))
        ):
            quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                query,
                norm.weight,
                epsilon=norm.variance_epsilon,
                dst_type=torch.float8_e4m3fn,
                scale_alg=scheme.mxfp8_method.dynamic_mx_quant_scale_alg,
            )
            return self.q_b_proj(PreparedLinearInput(quantized, scale, query.dtype))[0]
        return self.q_b_proj(norm(query))[0]

    def forward(self, positions, hidden_states):
        query = self._project_query(hidden_states).view(-1, self.local_heads, self.nope_dim + self.rope_dim)
        latent, rope = self.kv_a_proj_with_mqa(hidden_states)[0].split((self.latent_dim, self.rope_dim), -1)
        latent = self.kv_a_layernorm(latent)
        q_nope, q_rope = query.split((self.nope_dim, self.rope_dim), -1)
        q_rope, k_rope = self.rotary_emb(positions, q_rope.flatten(1).contiguous(), rope.contiguous())
        q_rope = q_rope.view(-1, self.local_heads, self.rope_dim)
        output = hidden_states.new_zeros((hidden_states.shape[0], self.local_heads * self.v_dim))
        self._forward_paged(hidden_states, None, q_nope, q_rope, latent, k_rope, positions, output)
        gate = self.linear_gate(hidden_states)[0]
        if self.fuse_output_gate and output.device.type == "npu":
            # output is fresh local storage; the public fusion preserves the
            # BF16 sigmoid boundary while removing its temporary and a launch.
            flash_attention_gate(output, gate)
        else:
            output = output * gate.sigmoid()
        output = self.o_proj(output)[0]
        return self.post_proj_norm(output) if self.post_proj_norm is not None else output

    def process_weights_after_loading(self):
        if not self.use_pd_decode or self.kv_b_proj.weight.device.type != "npu":
            return
        wk, wv = self._kv_b_weights()
        wv = wv.transpose(1, 2)
        if self._decode_key_projection is None:
            self._decode_key_projection, self._decode_value_projection = wk.contiguous(), wv.contiguous()
        else:
            assert self._decode_value_projection is not None
            self._decode_key_projection.copy_(wk)
            self._decode_value_projection.copy_(wv)

    def _attend(self, query, selected, kv_selected, wv, out):
        if self.use_fp8_cache:
            kv_selected = dequantize_c8_rows(kv_selected)
        probabilities = mla_attention_probs(query, kv_selected, selected, self.learnable_sink_param, self.scale)
        context = torch.bmm(probabilities, kv_selected[..., : self.latent_dim].float()).to(query.dtype)
        out.copy_(head_bmm(context, wv).reshape_as(out))

    def _pack_kv(self, latent, rope):
        if not self.use_fp8_cache:
            return torch.cat((latent, rope), dim=-1)
        payload, scales = self._quantize_c8(latent)
        return pack_c8_components(payload, rope.contiguous(), scales)

    @staticmethod
    def _quantize_c8(latent):
        return torch_npu.npu_dynamic_block_quant(
            latent.contiguous().unsqueeze(1),
            dst_type=torch.float8_e4m3fn,
            row_block_size=1,
            col_block_size=SFA_QSFA_TILE_SIZE,
        )

    def _kv_b_weights(self):
        weight = self.kv_b_proj.weight.data
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_ND:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
        return weight.reshape(self.local_heads, self.nope_dim + self.v_dim, self.latent_dim).split(
            (self.nope_dim, self.v_dim), dim=1
        )

    def _absorb_query(self, q_nope, q_pe):
        wk = self._decode_key_projection
        wv = self._decode_value_projection
        if wk is None:
            wk, wv = self._kv_b_weights()
            wk = wk.contiguous()
            wv = wv.transpose(1, 2).contiguous()
        q_latent = head_bmm(q_nope, wk)
        return torch.cat((q_latent, q_pe), dim=-1), wv

    @staticmethod
    def _gather(cache, block_table, block_size, positions, columns: slice):
        start, end, step = columns.indices(cache.shape[-1])
        if (
            HAS_TRITON
            and cache.device.type == "npu"
            and cache.dtype == torch.uint8
            and cache.ndim == 2
            and cache.is_contiguous()
            and cache.storage_offset() % 4 == 0
            and cache.shape[-1] % 4 == 0
            and step == 1
            and 0 < end - start <= 1024
            and start % 4 == end % 4 == 0
            and positions.device == block_table.device == cache.device
            and positions.dtype in (torch.int32, torch.int64)
            and block_table.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and block_table.ndim in (1, 2)
            and block_table.stride(-1) == 1
            and (block_table.ndim == 1 or (positions.ndim == 2 and positions.shape[0] <= block_table.shape[0]))
        ):
            return gather_paged_field(cache, block_table, positions, block_size, start, end)
        # Gather from dense rows before slicing fields. A column slice of the
        # full cache can cause torch-npu to materialize every page for each read.
        slots = cache_slots(block_table, block_size, positions)
        rows = cache.index_select(0, slots.flatten())[:, columns].contiguous()
        return rows.view(*positions.shape, rows.shape[-1])

    def bind_target(self, source):
        # Weak ownership: registering the target as a submodule would make it
        # part of draft weight traversal and post-processing.
        self.target_attention = ref(source)

    def _forward_paged(self, hidden, q_c, q_nope, q_pe, kv_c, k_pe, positions, out, *, reuse_prefill_output=False):
        if self.context is None:
            return out
        block_size, block_table, indices, query_positions = self.context
        source = self.target_attention()
        assert source is not None
        cache = source.kv_cache
        cache = cache.view(-1, source.cache_width)
        batch, width = query_positions.shape
        query, wv = self._absorb_query(q_nope, q_pe)
        draft_cache = getattr(source, "dfly_c8_cache", None)
        if draft_cache is not None and 1 < width <= block_size and width < indices.shape[-1]:
            paged_source = cast(PagedC8TargetAttention, source)
            if min(batch, ATTENTION_BATCH_CHUNK) > paged_source.dfly_c8_scratch_pages:
                raise ValueError("HY4 DFly draft batch exceeds the reserved C8 scratch pages")
            payload, scales = self._quantize_c8(kv_c)
            scratch_first_page = cache.shape[0] // block_size
            for first in range(0, batch, ATTENTION_BATCH_CHUNK):
                last = min(first + ATTENTION_BATCH_CHUNK, batch)
                tokens = slice(first * width, last * width)
                context = draft_paged_c8_attention(
                    query[tokens],
                    draft_cache,
                    block_table[first:last],
                    block_size,
                    scratch_first_page,
                    payload[tokens],
                    k_pe[tokens],
                    scales[tokens],
                    query_positions[first:last],
                    indices[first:last],
                    self.learnable_sink_param,
                    self.scale,
                    write_cache=paged_source.write_dfly_c8_cache,
                )
                out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
            return out
        query_kv = self._pack_kv(kv_c, k_pe).reshape(batch, width, -1)
        flat_query_kv = query_kv.flatten(0, 1)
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
            selected = indices[first:last]
            tokens = slice(first * width, last * width)
            if share_history:
                # Draft metadata shares history across queries in both deployment
                # modes. Only the causal tail changes for each query.
                history = selected[:, 0, :-width].clamp_min(0)
                history_rows = self._gather(cache, block_table[first:last], block_size, history, slice(C8_ROW_BYTES))
                rows = torch.cat((history_rows, query_kv[first:last]), dim=1)
                context = draft_c8_attention(
                    query[tokens], rows, selected, self.learnable_sink_param, self.scale, block_size=block_size
                )
                out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
                continue
            start = query_positions[first:last, :1, None]
            is_query = selected >= start
            # Substitute temporary draft rows for causal queries after reading
            # the rest of the candidates from the target's cache.
            histories = selected.masked_fill(is_query, 0).clamp_min(0)
            rows = self._gather(
                cache, block_table[first:last], block_size, histories.flatten(1), slice(source.kv_storage_width)
            )
            rows = rows.view(*selected.shape, source.kv_storage_width)
            offsets = (selected - start).clamp(0, width - 1)
            row_key = ("draft_rows", first, last, width, indices.device)
            row_offsets = self._decode_index_constants.get(row_key)
            if row_offsets is None:
                row_offsets = torch.arange(first * width, last * width, width, device=indices.device)[:, None, None]
                self._decode_index_constants[row_key] = row_offsets
            local = row_offsets + offsets
            draft_rows = flat_query_kv.index_select(0, local.flatten()).reshape_as(rows)
            rows = torch.where(is_query[..., None], draft_rows, rows)
            if not (
                is_950() and query.device.type == "npu" and rows.dtype == torch.uint8 and rows.shape[-1] == C8_ROW_BYTES
            ):
                self._attend(query[tokens], selected.flatten(0, 1), rows.flatten(0, 1), wv, out[tokens])
                continue
            context = draft_c8_attention(
                query[tokens],
                rows.flatten(0, 1),
                selected.flatten(0, 1),
                self.learnable_sink_param,
                self.scale,
            )
            out[tokens].copy_(head_bmm(context, wv).reshape_as(out[tokens]))
        return out


class DFlyFeedForward(HYV4FeedForward):
    """Dense draft FFN with fused activation and MXFP8 quantization."""

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        scheme = getattr(self.down_proj.quant_method, "quant_method", None)
        if not (
            is_950()
            and gate_up.device.type == "npu"
            and gate_up.dtype == torch.bfloat16
            and gate_up.ndim == 2
            and gate_up.shape[-1] % 64 == 0
            and isinstance(scheme, AscendFp8BlockLinearMethod)
            and scheme.use_mxfp8
            and scheme.mxfp8_method.group_size == 32
            and not any(getattr(self.down_proj, "mxfp8_tp_padding", (0, 0)))
        ):
            return self.down_proj(self.act_fn(gate_up))[0]
        quantized, scale = torch_npu.npu_swiglu_mx_quant(
            gate_up,
            activate_left=True,
            swiglu_mode=0,
            dst_type=torch.float8_e4m3fn,
            scale_alg=scheme.mxfp8_method.dynamic_mx_quant_scale_alg,
        )
        return self.down_proj(PreparedLinearInput(quantized, scale, gate_up.dtype))[0]


class DFlyLayer(HYV4DecoderLayer):
    def __init__(self, vllm_config, config, index):
        nn.Module.__init__(self)
        prefix = f"{MODEL_PREFIX}.layers.{index}"
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.enable_ihc = False
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.self_attn = DFlyAttention(vllm_config, config, index, f"{prefix}.self_attn")
        self.mlp = cast(nn.Module, None)

    def _forward_normal(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = _draft_add_rms_norm(hidden_states, residual, self.input_layernorm)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = _draft_add_rms_norm(hidden_states, residual, self.post_attention_layernorm)
        return self.mlp(hidden_states), residual

    def materialize_mlp(self, config, quant_config, index, width):
        self.mlp = DFlyFeedForward(
            config.hidden_size, width, config.hidden_act, quant_config, prefix=f"{MODEL_PREFIX}.layers.{index}.mlp"
        )


class DFlyFusion(HYV4DFlyFusion):
    def forward(self, anchor, hidden):
        fused, _ = self.eh_proj(_dual_rms_concat(anchor, hidden, self.enorm, self.hnorm))
        return gated_residual(anchor, fused, self.gate)


class DFlyHiddenCorrection(HYV4DFlyHiddenCorrection):
    def forward(self, hidden, previous_embed):
        combined = _dual_rms_concat(hidden, previous_embed, self.hidden_norm, self.embed_norm)
        gate_up, _ = self.gate_up_proj(combined)
        correction, _ = self.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))
        return hidden + correction


class FlashDFlyDraft(nn.Module):
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    weight_mapper = WeightsMapper(
        orig_to_new_stacked={".gate_proj.": (".gate_up_proj.", 0), ".up_proj.": (".gate_up_proj.", 1)}
    )

    def __init__(self, vllm_config):
        super().__init__()
        self.config = config = vllm_config.model_config.hf_text_config
        self.query_width = vllm_config.speculative_config.num_speculative_tokens + 1
        self.quant_config = vllm_config.quant_config
        self.layers = nn.ModuleList(DFlyLayer(vllm_config, config, i) for i in range(config.num_hidden_layers))
        logger.info("HYV4 DFly always uses residual AddRMSNorm for %d layers and final norm", len(self.layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mtp_fusion = DFlyFusion(config, prefix=f"{MODEL_PREFIX}.mtp_fusion")
        self.hidden_correction = DFlyHiddenCorrection(config, prefix=f"{MODEL_PREFIX}.hidden_correction")
        self._lm_head = None
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.logits_processor.use_all_gather = True
        self.logits_processor.use_npu_fp32_head = is_decode_consumer(vllm_config) and is_950()
        self.ffn_width = None

    def bind_lm_head(self, head: nn.Module) -> None:
        self._lm_head = ref(head)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self._lm_head() if self._lm_head is not None else None
        if head is None:
            raise RuntimeError("HY4 Flash DFly target LM head is not bound.")
        return self.logits_processor(head, hidden_states)

    def forward(self, embeddings, positions):
        hidden, residual = embeddings, None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return _draft_add_rms_norm(hidden, residual, self.norm)[0]

    @staticmethod
    def is_unused_checkpoint_weight(name):
        return HYV4DFlyForCausalLM.is_unused_checkpoint_weight(name)

    def _materialize_mlp(self, width):
        if width < 1 or width % get_tensor_model_parallel_world_size():
            raise ValueError("DFly FFN width must be positive and divisible by TP")
        if self.config.dfly_intermediate_size not in (None, width) or self.ffn_width not in (None, width):
            raise ValueError("Inconsistent DFly FFN width")
        if self.ffn_width is None:
            with torch.device(self.norm.weight.device), set_default_torch_dtype(self.norm.weight.dtype):
                for i, layer in enumerate(self.layers):
                    layer.materialize_mlp(self.config, self.quant_config, i, width)
            self.ffn_width = width

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        draft_weights = {}
        for name, tensor in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            name = name.removeprefix(CHECKPOINT_PREFIX)
            if name.split(".", 1)[0].isdigit():
                name = f"layers.{name}"
            elif name.startswith("final_norm."):
                name = f"norm.{name.removeprefix('final_norm.')}"
            if name in draft_weights:
                raise ValueError(f"Duplicate DFly tensor {name}")
            draft_weights[name] = tensor

        norm_names = {f"layers.{i}.self_attn.post_proj_norm.weight" for i in range(len(self.layers))}
        norms = norm_names & draft_weights.keys()
        if norms and norms != norm_names:
            raise ValueError("DFly requires consistent attention post-projection norms")
        if not norms and self.config.attn_post_proj_norm is None:
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None

        for i in range(len(self.layers)):
            prefix = f"layers.{i}"
            for projection in ("gate_proj", "up_proj", "down_proj"):
                name = f"{prefix}.mlp.{projection}.weight"
                weight = draft_weights[name]
                shape = weight.shape if projection != "down_proj" else weight.T.shape
                if len(shape) != 2 or shape[1] != self.config.hidden_size:
                    raise ValueError(f"Invalid DFly FFN weight shape: {name} {tuple(weight.shape)}")
                self._materialize_mlp(shape[0])

        expected = {}
        for name, parameter in self.named_parameters():
            names = [name]
            if ".gate_up_proj." in name:
                names = [name.replace(".gate_up_proj.", f".{proj}.") for proj in ("gate_proj", "up_proj")]
            for source in names:
                expected[source] = parameter.dtype
        missing = expected.keys() - draft_weights.keys()
        extra = draft_weights.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"DFly checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
        for name, dtype in expected.items():
            tensor = draft_weights[name]
            if (dtype == FP8) != (tensor.dtype == FP8):
                raise ValueError(f"DFly FP8 storage mismatch for {name}: {tensor.dtype} vs {dtype}")
        return AutoWeightsLoader(self).load_weights(draft_weights.items(), mapper=self.weight_mapper)


class FlashDFlyQueryAdapter(nn.Module):
    """Present the upstream query-model interface without registering the target."""

    def __init__(self, draft, target):
        super().__init__()
        self.model = draft
        self._target = ref(target)

    def embed_input_ids(self, ids):
        target = self._target()
        if target is None:
            raise RuntimeError("HY4 Flash DFly target embedding is not bound")
        return target.embed_input_ids(ids)

    def apply_hidden_correction(self, hidden, previous):
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous))

    def forward(self, input_ids, positions, inputs_embeds):
        return self.model(inputs_embeds, positions)
