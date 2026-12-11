# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import cast
from weakref import ref

import torch
import torch_npu
from torch import nn
from torch.nn import functional as F
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyForCausalLM, HYV4DFlyFusion, HYV4DFlyHiddenCorrection
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod

from .attention import AscendHYV4FlashAttention
from .attention_ops import _head_bmm, c8_sparse_attention
from .config import is_decode_consumer

logger = init_logger_ascend(__name__)

CHECKPOINT_PREFIX = HYV4DFlyForCausalLM.checkpoint_prefix
MODEL_PREFIX = "dfly"
FP8 = torch.float8_e4m3fn
# Bound the temporary gathered KV and FP32 value tensors for wide draft graphs.
ATTENTION_BATCH_CHUNK = 8
RESIDUAL_BLOCK = 1024


@triton.jit
def _compact_c8_indices_kernel(
    selected,
    order,
    indices,
    lengths,
    active,
    queries: tl.constexpr,
    candidates: tl.constexpr,
    block: tl.constexpr,
    share_history: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < candidates
    selected_row = row * queries + queries - 1 if share_history else row
    valid = live & (tl.load(selected + selected_row * candidates + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # Select complete C8 rows from flattened [batch, candidates, row_bytes].
    base = (row if share_history else row // queries) * candidates
    tl.store(order + row * candidates + rank, base + col, valid)
    tl.store(order + row * candidates + col, base, live & (col >= count))
    # The final query contains the history followed by the entire causal block.
    # Earlier queries use shorter prefixes of that same packed row.
    first = row * queries if share_history else row
    num_queries: tl.constexpr = queries if share_history else 1
    history_count = tl.maximum(count - queries, 0) if share_history else count
    for query in tl.static_range(num_queries):
        query_count = tl.minimum(history_count + query + 1, count)
        output = first + query
        native_index = tl.where(col < tl.maximum(query_count, 1), col, -1)
        tl.store(indices + output * candidates + col, native_index, live)
        tl.store(lengths + output, tl.maximum(query_count, 1))
        tl.store(active + output, query_count > 0)


def compact_draft_c8_rows(rows, selected, *, share_history=False):
    """Pack valid candidate rows before calling the native sparse attention API."""
    batch, candidates, row_bytes = rows.shape
    queries = selected.shape[1] if selected.ndim == 3 else 1
    count = batch * queries
    packed_rows = batch if share_history else count
    order = torch.empty(packed_rows * candidates, device=rows.device, dtype=torch.int32)
    indices = torch.empty((count, candidates), device=rows.device, dtype=torch.int32)
    lengths = torch.empty(count, device=rows.device, dtype=torch.int32)
    active = torch.empty(count, device=rows.device, dtype=torch.bool)
    _compact_c8_indices_kernel[(packed_rows,)](
        selected.contiguous(),
        order,
        indices,
        lengths,
        active,
        queries,
        candidates,
        triton.next_power_of_2(candidates),
        share_history,
    )
    packed = rows.flatten(0, 1).index_select(0, order).view(packed_rows, candidates, row_bytes)
    return packed, indices[:, None, None, :], lengths, active


@triton.jit
def _dual_rms_concat_kernel(
    a,
    b,
    wa,
    wb,
    out,
    a_stride: tl.constexpr,
    b_stride: tl.constexpr,
    a_col: tl.constexpr,
    b_col: tl.constexpr,
    width: tl.constexpr,
    eps_a: tl.constexpr,
    eps_b: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, block)
    if side == 0:
        x = tl.load(a + row * a_stride + col * a_col, col < width, 0).to(tl.float32)
        weight = tl.load(wa + col, col < width, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / width + eps_a)
    else:
        x = tl.load(b + row * b_stride + col * b_col, col < width, 0).to(tl.float32)
        weight = tl.load(wb + col, col < width, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / width + eps_b)
    value = (x * inverse) * weight
    tl.store(out + row * (2 * width) + side * width + col, value, col < width)


@triton.jit
def _gated_residual_kernel(
    anchor,
    branch,
    gate,
    out,
    count: tl.constexpr,
    width: tl.constexpr,
    anchor_row: tl.constexpr,
    anchor_col: tl.constexpr,
    branch_row: tl.constexpr,
    branch_col: tl.constexpr,
    gate_stride: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    live = index < count
    row = index // width
    col = index % width
    x = tl.load(anchor + row * anchor_row + col * anchor_col, live, 0).to(tl.float32)
    y = tl.load(branch + row * branch_row + col * branch_col, live, 0).to(tl.float32)
    gain = tl.load(gate + col * gate_stride, live, 0).to(tl.float32)
    update = (gain * y).to(branch.dtype.element_ty).to(tl.float32)
    tl.store(out + index, x + update, live)


def dual_rms_concat(a, b, norm_a, norm_b):
    rows, width = a.shape
    output = torch.empty((rows, 2 * width), device=a.device, dtype=a.dtype)
    _dual_rms_concat_kernel[(rows, 2)](
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        output,
        a.stride(0),
        b.stride(0),
        a.stride(1),
        b.stride(1),
        width,
        norm_a.variance_epsilon,
        norm_b.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


def gated_residual(anchor, branch, gate):
    output = torch.empty(anchor.shape, device=anchor.device, dtype=anchor.dtype)
    _gated_residual_kernel[(triton.cdiv(anchor.numel(), RESIDUAL_BLOCK),)](
        anchor,
        branch,
        gate,
        output,
        anchor.numel(),
        anchor.shape[-1],
        anchor.stride(0),
        anchor.stride(1),
        branch.stride(0),
        branch.stride(1),
        gate.stride(0),
        RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _rounded_add_rms_kernel(
    hidden,
    residual,
    gamma,
    normalized,
    updated,
    width: tl.constexpr,
    hs0: tl.constexpr,
    hs1: tl.constexpr,
    rs0: tl.constexpr,
    rs1: tl.constexpr,
    epsilon: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < width
    h = tl.load(hidden + row * hs0 + col * hs1, live, 0).to(tl.float32)
    r = tl.load(residual + row * rs0 + col * rs1, live, 0).to(tl.float32)
    value = (h + r).to(hidden.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / width + epsilon)
    weight = tl.load(gamma + col, live, 0).to(tl.float32)
    tl.store(updated + row * width + col, value, live)
    tl.store(normalized + row * width + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden, residual, norm):
    rows, width = hidden.shape
    normalized = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    updated = torch.empty_like(normalized)
    _rounded_add_rms_kernel[(rows,)](
        hidden,
        residual,
        norm.weight,
        normalized,
        updated,
        width,
        hidden.stride(0),
        hidden.stride(1),
        residual.stride(0),
        residual.stride(1),
        norm.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return normalized, updated


def draft_swiglu_quant(gate_up, scale_alg):
    return torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scale_alg,
    )


def draft_c8_attention(query, rows, selected, sink, scale, *, block_size=None):
    """Fuse packed C8 dequantization and attention on gathered draft candidates."""
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=block_size is not None)
    batch, width = rows.shape[:2]
    if block_size is None:
        packed = rows.view(batch, width, 1, C8_ROW_BYTES)
        block_table = None
        layout_kv = "BSND"
    else:
        # The original KV pages include sidecars. Page the compacted staging
        # buffer so every query in the request reads the same physical rows.
        pages_per_req = triton.cdiv(width, block_size)
        rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
        packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
        block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
        block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
        layout_kv = "PA_BSND"
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv=layout_kv,
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)


def draft_add_rms_norm(hidden, residual, norm):
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        not is_950()
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm)


class DFlyAttention(AscendHYV4FlashAttention):
    def __init__(self, vllm_config, config, layer_idx, prefix):
        super().__init__(vllm_config, config, layer_idx, prefix, reuse_target=True)
        self.fuse_swa_q_norm = is_950() and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        self.target_attention = cast(ref[AscendHYV4FlashAttention], None)
        self.context = None
        self._decode_index_constants = {}
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps) if config.attn_post_proj_norm is not False else None
        )
        logger.info("DFly layer %d uses fused Q normalization and C8 attention", layer_idx)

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
                out[tokens].copy_(_head_bmm(context, wv).reshape_as(out[tokens]))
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
            out[tokens].copy_(_head_bmm(context, wv).reshape_as(out[tokens]))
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
        quantized, scale = draft_swiglu_quant(gate_up, scheme.mxfp8_method.dynamic_mx_quant_scale_alg)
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
            hidden_states, residual = draft_add_rms_norm(hidden_states, residual, self.input_layernorm)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = draft_add_rms_norm(hidden_states, residual, self.post_attention_layernorm)
        return self.mlp(hidden_states), residual

    def materialize_mlp(self, config, quant_config, index, width):
        self.mlp = DFlyFeedForward(
            config.hidden_size, width, config.hidden_act, quant_config, prefix=f"{MODEL_PREFIX}.layers.{index}.mlp"
        )


class DFlyFusion(HYV4DFlyFusion):
    def forward(self, anchor, hidden):
        fused, _ = self.eh_proj(dual_rms_concat(anchor, hidden, self.enorm, self.hnorm))
        return gated_residual(anchor, fused, self.gate)


class DFlyHiddenCorrection(HYV4DFlyHiddenCorrection):
    def forward(self, hidden, previous_embed):
        combined = dual_rms_concat(hidden, previous_embed, self.hidden_norm, self.embed_norm)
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
        return draft_add_rms_norm(hidden, residual, self.norm)[0]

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
