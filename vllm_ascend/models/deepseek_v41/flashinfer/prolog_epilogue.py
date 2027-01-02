# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend 950 projections. Construct one adapter per loaded attention layer."""

from importlib import import_module
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg
from vllm_ascend.utils import oproj_tp_enable

from ..operator_backend import PrologResult

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import DeepseekV41LayerMetadata


def _nd(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    if torch_npu.get_npu_format(tensor) != 2:
        tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor


def _projection(layer) -> tuple[torch.Tensor, torch.Tensor]:
    """Undo the linear loader's [K,N] and [K/64,N,2] transforms once."""
    weight = _nd(layer.weight)
    scale = _nd(layer.weight_scale)
    if weight.ndim not in (2, 3) or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected a single or grouped E4M3 projection")
    k, n = weight.shape[-2:]
    if k % 64 or scale.shape != (*weight.shape[:-2], k // 64, n, 2):
        raise ValueError("Expected a pair of MX scales per 64 input channels")
    if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("Expected E8M0 weight scales")
    # Transpose byte views so the bridge never requantizes or casts scale payloads.
    paired = scale.view(torch.uint8).transpose(-3, -2).contiguous().view(-1, k // 64, 2)
    matrix = weight.view(torch.uint8).transpose(-1, -2).contiguous().view(-1, k)
    return _nd(matrix.view(torch.float8_e4m3fn)), _nd(paired.view(torch.float8_e8m0fnu))


def _weights(previous: tuple[torch.Tensor, ...] | None, *layers) -> tuple[torch.Tensor, ...]:
    """Refresh one projection at a time without rebinding captured graph inputs."""
    if previous is None:
        matrices, scales = zip(*(_projection(layer) for layer in layers))
        return (*matrices, *scales)
    for i, layer in enumerate(layers):
        matrix, scale = _projection(layer)
        previous[i].copy_(matrix)
        previous[i + len(layers)].copy_(scale)
    return previous


def _scale_alg(layer) -> DynamicMXQuantScaleAlg | None:
    """Read the loaded linear scheme, including the AscendLinearMethod wrapper."""
    method = getattr(layer, "quant_method", None)
    scheme = getattr(method, "quant_method", method)
    alg = getattr(scheme, "dynamic_mx_quant_scale_alg", None)
    if getattr(scheme, "group_size", None) != 32 or alg not in (
        DynamicMXQuantScaleAlg.MAX_EXPONENT,
        DynamicMXQuantScaleAlg.CEIL,
    ):
        return None
    return DynamicMXQuantScaleAlg(alg)


def _mx_input(x, scale_alg):
    quantized, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)
    return quantized, scales.view(torch.float8_e8m0fnu).view(x.shape[0], -1, 2)


def _optional_op(ops, name):
    """Resolve each stage before capture. Never retry a kernel after a cache write."""
    op = getattr(ops, name, None)
    if callable(op):
        return op
    logger.warning_once("Missing flashinfer.deepseek_v4_1.%s, using the native implementation.", name)
    return None


class FlashInferProjections:
    def __init__(self, role, ops=None, *, enable_c2: bool):
        self.role = role
        self.input_scale_alg: DynamicMXQuantScaleAlg | None = None
        self.prolog_weights: tuple[torch.Tensor, ...] | None = None
        self.epilogue_weights: tuple[torch.Tensor, ...] | None = None
        if ops is None:
            ops = import_module("flashinfer.deepseek_v4_1")
        self.prolog = _optional_op(ops, "mla_prolog_950")
        self.epilogue = _optional_op(ops, "mla_epilogue_950")
        self.compressor = _optional_op(ops, "compressor") if enable_c2 else None

    def process_weights_after_loading(self, attn):
        """Refresh cached ND views after each model load, before graph capture."""
        if self.compressor is not None and attn.compressor is not None and attn.compressor.ratio == 2:
            attn.compressor.refresh_c2_projection_weight()
        self.input_scale_alg = None
        source = self.role.has_long_context and self.role.is_index_source
        if (
            self.prolog is not None
            and attn.wq_b.weight.dtype == torch.float8_e4m3fn
            and attn.wq_b.weight.numel() == 64 * 512 * 1280
            and (not source or attn.indexer.fused_prologue_qw is not None)
        ):
            qa, kv = _scale_alg(attn.wq_a), _scale_alg(attn.wkv)
            if qa is not None and qa == kv:
                self.input_scale_alg = qa
        if self.input_scale_alg is None:
            self.prolog_weights = None
        else:
            self.prolog_weights = _weights(self.prolog_weights, attn.wq_a, attn.wq_b, attn.wkv)
        groups, remainder = divmod(attn.wo_a.weight.numel(), 1024 * 4096)
        if (
            self.epilogue is not None
            and not remainder
            and groups in (1, 2, 8)
            and attn.wo_a.weight.dtype == attn.wo_b.weight.dtype == torch.float8_e4m3fn
            and getattr(attn, "output_token_shard_size", 1) == 1
            and not oproj_tp_enable()
            and attn.wo_b.weight.numel() == 5120 * groups * 1024
        ):
            self.epilogue_weights = _weights(self.epilogue_weights, attn.wo_a, attn.wo_b)
        else:
            self.epilogue_weights = None

        if self.prolog is not None and self.prolog_weights is None:
            logger.warning_once("Unsupported FlashInfer input projection or indexer, using native Prolog.")
        if self.epilogue is not None and self.epilogue_weights is None:
            logger.warning_once("Unsupported FlashInfer WoA/WoB partition, using native output projection.")

    def run_prolog(
        self, attn, hidden_states, positions: torch.Tensor | None, kv_cache, metadata: "DeepseekV41LayerMetadata"
    ) -> PrologResult | None:
        """Consume token-aligned RoPE tables and flattened SWA slots supplied by the backend."""
        rows = hidden_states.shape[0]
        if not rows or hidden_states.shape != (rows, 5120) or self.prolog_weights is None:
            return None
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            return None
        source = self.role.has_long_context and self.role.is_index_source
        slots = metadata.swa.flat_slot_mapping
        if slots is None:
            return None
        if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise ValueError("Expected byte-packed SWA cache")
        slots = slots[:rows]
        # Batched SWA metadata exposes group views. FI requires offset-zero indices.
        if slots.storage_offset():
            slots = slots.clone()
        cos, sin = metadata.rope(attn.rotary_emb.layername, rows)
        sin = sin.reshape(rows, 1, 1, 64).float().contiguous()
        cos = cos.reshape(rows, 1, 1, 64).float().contiguous()
        q, qr, scale = self.prolog(
            *_mx_input(hidden_states, self.input_scale_alg),
            *self.prolog_weights,
            attn.q_norm.weight.detach(),
            attn.kv_norm.weight.detach(),
            sin,
            cos,
            slots,
            kv_cache.view(torch.float8_e4m3fn),
            norm_eps=attn.norm_eps,
        )
        if not source:
            return PrologResult(q[..., :448], q[..., 448:], q_full=q)
        # FI uses CEIL internally. Forward the same K32 blocks consumed by WqB.
        if qr.dtype != torch.float8_e4m3fn or qr.shape != (rows, 1280):
            raise ValueError("Expected FP8 QR [T,1280] from mla_prolog_950")
        if scale is None or scale.dtype != torch.float8_e8m0fnu or scale.shape != (rows, 40):
            raise ValueError("Expected E8M0 QR scales [T,40] from mla_prolog_950")
        return PrologResult(
            q[..., :448], q[..., 448:], qr_fp8=qr, qr_scale=scale.view(torch.uint8).view(rows, -1, 2), q_full=q
        )

    def run_epilogue(self, attn, attn_out, positions: torch.Tensor | None, metadata: "DeepseekV41LayerMetadata"):
        """The kernel applies inverse RoPE before grouped WoA and local WoB."""
        if attn_out.ndim != 3:
            return None
        rows = attn_out.shape[0]
        if (
            self.epilogue_weights is None
            or attn_out.dtype != torch.bfloat16
            or attn_out.shape[2] != 512
            or not 1 <= rows <= 65536
        ):
            return None
        if attn_out.shape[1] != self.epilogue_weights[0].shape[0] // 1024 * 8:
            return None
        cos, sin = metadata.rope(attn.rotary_emb.layername, rows)
        return self.epilogue(
            _nd(attn_out.contiguous()),
            *self.epilogue_weights,
            _nd(sin.reshape(rows, 64).float().contiguous()),
            _nd(cos.reshape(rows, 64).float().contiguous()),
        )

    def run_compressor(self, attn, hidden_states: torch.Tensor, state_metadata) -> torch.Tensor | None:
        """Use the C2 projection ring, with no writes to the native cache on fallback."""
        compressor = attn.compressor
        if self.compressor is None or compressor is None or compressor.ratio != 2 or not hidden_states.shape[0]:
            return None
        if compressor.c2_projection_weight is None or compressor.c2_projection_weight.shape != (1024, 5120):
            return None
        if state_metadata is None or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[1:] != (5120,):
            return None
        ring = state_metadata.c2_ring_metadata
        if ring is None or not state_metadata.num_reqs:
            return None
        state = compressor.state_cache.kv_cache
        if state.dtype != torch.float32 or state.shape[-1] != 2 * compressor.width:
            return None
        # Borrow the producer buffers so replay observes updates at the same addresses.
        starts, used, _, _, blocks = ring.unbind(0)
        gate, kv = compressor.c2_projection_weight.chunk(2)
        outputs = self.compressor(
            hidden_states,
            kv,
            gate,
            state.squeeze(-2),
            compressor.norm.weight.detach(),
            state_block_table=blocks,
            cu_seqlens=state_metadata.query_start_loc[: state_metadata.num_reqs + 1],
            seqused=used,
            start_pos=starts,
            cmp_ratio=2,
            cache_mode=2,
        )
        return outputs[0]
