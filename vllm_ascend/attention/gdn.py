#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from functools import lru_cache, partial, wraps
from inspect import signature

import torch
import torch_npu
from einops import rearrange
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    recurrent_gated_delta_rule,
)
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_pcp_group
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.utils import replace_parameter
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.triton_utils import triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata  # type: ignore
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.attention.gdn_attn_builder import AscendGDNFusedAttentionBackend, AscendGDNPCPBackend
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMAttentionBackend
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.ops.gdn_checkpoint import ensure_gdn_checkpoint_workspace, run_gdn_checkpoint_prefill
from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import gdn_recoverssm_verify, uses_tilelang_gdn_recovery
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import fused_gdn_prepare as fla_fused_gdn_prepare
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import supports_gdn_prepare
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen, extract_last_width
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare
from vllm_ascend.ops.triton.qwen4_exp.gdn_layer_norm_scatter import gdn_layer_norm_scatter_npu
from vllm_ascend.utils import npu_stream_switch


_QWEN4_RL_ALIGNMENT = __import__("os").environ.get("QWEN4_RL_ALIGNMENT") == "1"

_PACKED_CONV_WEIGHT_NAME = "ascend_conv1d_weight"
_GDN_BA_STREAM: torch.npu.Stream | None = None


def _gdn_ba_stream() -> torch.npu.Stream:
    """Share one persistent auxiliary projection stream across GDN layers."""
    global _GDN_BA_STREAM
    if _GDN_BA_STREAM is None:
        _GDN_BA_STREAM = torch_npu.npu.Stream()
    return _GDN_BA_STREAM


@lru_cache(maxsize=1)
def _get_fla_gdn_prefill_op():
    # FLA availability is independent of chunk32 hardware support.
    try:
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd  # type: ignore[import-not-found]
    except ImportError:
        return None
    if (
        get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32)
        and "output_beta_eff" in signature(chunk_gated_delta_rule_fwd).parameters
    ):
        return partial(chunk_gated_delta_rule_fwd, output_beta_eff=False)
    return chunk_gated_delta_rule_fwd


def _get_base_conv1d(layer: nn.Module) -> nn.Module:
    """Return the convolution module owning the base weight.

    LoRA replaces ``conv1d`` with a wrapper while retaining the original
    linear layer in ``base_layer``. The packed parameter must stay on that base
    module so layerwise reload materializes source and derived state together.
    """
    conv1d = layer.conv1d
    return getattr(conv1d, "base_layer", conv1d)


@torch.no_grad()
def _pack_conv_weights(conv1d: nn.Module) -> None:
    """Pack ``[D, 1, W]`` weights into the kernel's ``[W, D]`` layout."""
    source_weight = conv1d.weight
    if source_weight.is_meta:
        return

    packed_param = conv1d.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    packed_weight = (
        source_weight.view(source_weight.size(0), source_weight.size(2))
        .transpose(0, 1)
        .to(device=packed_param.device, dtype=packed_param.dtype)
        .contiguous()
    )
    # replace_parameter preserves the parameter object on both supported versions.
    replace_parameter(
        conv1d,
        _PACKED_CONV_WEIGHT_NAME,
        packed_weight,
    )


@torch.no_grad()
def _refresh_recurrent_gate_bias(layer: nn.Module) -> None:
    """Refresh the FP32 gate constant after loading, never during decode."""
    bias = getattr(layer, "_recurrent_dt_bias_fp32", None)
    if bias is not None and not layer.dt_bias.is_meta:
        if bias.device != layer.dt_bias.device or bias.shape != layer.dt_bias.shape:
            # Initial loading may materialize meta weights or replace them with PCP shards.
            # Same-device, same-shape reloads keep graph-captured buffer addresses.
            bias = torch.empty_like(layer.dt_bias, dtype=torch.float32)
            layer._recurrent_dt_bias_fp32 = bias
        bias.copy_(layer.dt_bias)


def refresh_recurrent_gate_biases(model: nn.Module) -> None:
    """Refresh derived gate constants after a completed weight update.

    Copy into the existing buffers to preserve addresses captured by NPU graphs.
    Kernel-format reloads bypass the per-layer postprocessing hook.
    """
    for layer in model.modules():
        _refresh_recurrent_gate_bias(layer)


def initialize_packed_conv_weight(layer: nn.Module) -> None:
    """Register the packed weight and repack it after every source load."""
    conv1d = _get_base_conv1d(layer)
    source_weight = conv1d.weight
    if _PACKED_CONV_WEIGHT_NAME not in conv1d._parameters:
        conv1d.register_parameter(
            _PACKED_CONV_WEIGHT_NAME,
            nn.Parameter(
                torch.empty(
                    source_weight.size(2),
                    source_weight.size(0),
                    dtype=layer.model_config.dtype,
                    device=source_weight.device,
                ),
                requires_grad=False,
            ),
        )

    if (
        isinstance(layer, nn.Module)
        and getattr(layer, "head_k_dim", None) == 128
        and getattr(layer, "head_v_dim", None) == 128
        and get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_RECURRENT_FUSION)
        and not hasattr(layer, "_recurrent_dt_bias_fp32")
    ):
        # TODO: Add recurrentGDN API support for BF16 self.dt_bias so the original
        # parameter can be passed directly without this derived FP32 buffer.
        layer.register_buffer(
            "_recurrent_dt_bias_fp32",
            torch.empty_like(layer.dt_bias, dtype=torch.float32),
            persistent=False,
        )

    quant_method = getattr(conv1d, "quant_method", None)
    if quant_method is None:
        return
    process_weights_after_loading = getattr(quant_method, "process_weights_after_loading", None)
    if process_weights_after_loading is None:
        return

    @wraps(process_weights_after_loading)
    def process_weights_and_pack(*args, **kwargs):
        result = process_weights_after_loading(*args, **kwargs)
        _pack_conv_weights(conv1d)
        _refresh_recurrent_gate_bias(layer)
        return result

    quant_method.process_weights_after_loading = process_weights_and_pack


def _get_packed_conv_weights(layer: nn.Module) -> torch.Tensor:
    """Return the registered, kernel-layout convolution parameter."""
    return _get_base_conv1d(layer).get_parameter(_PACKED_CONV_WEIGHT_NAME)


def shard_gdn_heads_over_pcp(
    layer: nn.Module, parallel_config, *, head_parallel_group: GroupCoordinator | None = None
) -> None:
    """Configure the Qwen4Exp GDN layer before checkpoint weights are loaded."""
    from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader

    from vllm_ascend.ops.head_parallel import (
        HeadParallelColumnLinear,
        HeadParallelMergedColumnLinear,
        HeadParallelRowLinear,
        get_head_parallel_rank,
        get_head_parallel_size,
    )

    layer.tp_size = get_head_parallel_size(parallel_config)
    layer.tp_rank = get_head_parallel_rank()
    prefix = layer.prefix
    qkv_sizes = [layer.key_dim, layer.key_dim, layer.value_dim]
    layer.conv1d = HeadParallelColumnLinear(
        layer.conv_kernel_size, sum(qkv_sizes), bias=False, prefix=f"{prefix}.conv1d"
    )
    layer.conv1d.weight.data = layer.conv1d.weight.data.unsqueeze(1)
    layer.conv1d.weight.weight_loader = mamba_v2_sharded_weight_loader(
        [(size, 0, False) for size in qkv_sizes], layer.tp_size, layer.tp_rank
    )
    initialize_packed_conv_weight(layer)
    layer.in_proj_qkvz = HeadParallelMergedColumnLinear(
        layer.hidden_size,
        [*qkv_sizes, layer.value_dim],
        bias=False,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.in_proj_qkvz",
    )
    layer.in_proj_ba = HeadParallelMergedColumnLinear(
        layer.hidden_size,
        [layer.num_v_heads] * 2,
        bias=False,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.in_proj_ba",
    )
    loader = mamba_v2_sharded_weight_loader([(layer.num_v_heads, 0, False)], layer.tp_size, layer.tp_rank)
    local_heads = layer.num_v_heads // layer.tp_size
    for name in ("dt_bias", "A_log"):
        param = nn.Parameter(getattr(layer, name).new_empty(local_heads))
        param.weight_loader = loader
        setattr(layer, name, param)
    layer.out_proj = HeadParallelRowLinear(
        layer.value_dim,
        layer.hidden_size,
        bias=False,
        input_is_parallel=True,
        reduce_results=layer.out_proj.reduce_results,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.out_proj",
        head_parallel_group=head_parallel_group,
    )


def _normalize_causal_cache_indices(cache_indices: torch.Tensor) -> torch.Tensor:
    """Normalize 1D or 2D GDN cache indices to one index per request."""
    if cache_indices.dim() == 1:
        return cache_indices.contiguous()
    if cache_indices.dim() == 2:
        return cache_indices[:, 0].contiguous()
    raise ValueError(f"GDN causal cache_indices must be 1D or 2D, got shape={tuple(cache_indices.shape)}")


@lru_cache(maxsize=1)
def _supports_fused_recurrent_gdn() -> bool:
    """Probe the installed FLA API once, without reading NPU tensor values."""
    if not get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_RECURRENT_FUSION):
        return False
    required = {"use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "A_log", "dt_bias"}
    # Hybrid wheels retain the old public wrapper signature while dispatching
    # to the new stable backend. Inspect that selected backend once.
    try:
        from fla_npu.ops import ascendc

        resolver = getattr(ascendc, "_get_direct_op", None)
        op = resolver("npu_recurrent_gated_delta_rule") if resolver is not None else recurrent_gated_delta_rule
        return callable(op) and required.issubset(signature(op).parameters)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # An unavailable or uninspectable optional API must not enable fusion.
        return False


def _flatten_recurrent_state_indices(
    state_indices: torch.Tensor,
    total_tokens: int,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce state indices to exactly one entry per recurrent token.

    ``torch_npu.npu_recurrent_gated_delta_rule`` requires
    ``len(ssm_state_indices) == T`` where T is the number of q/k/v rows.
    Block-table-derived index tensors carry one entry per request row, which
    also covers FIA/graph padding rows and requests scheduled with zero
    tokens, while speculative rows carry one entry per draft slot, including
    slots left unused when a sequence capped at max_model_len carries fewer
    than ``num_spec + 1`` query tokens. 1D indices follow the live-rows-first
    convention; 2D indices keep the first ``query_len`` slots of each row.
    """
    if state_indices.ndim == 1:
        # Plain slice: zero device work. The block-table column view is
        # strided and the kernel accepted strided input here before the fix,
        # so forcing contiguity would add a per-layer copy on the hot path.
        return state_indices[:total_tokens]
    num_seqs, num_slots = state_indices.shape
    if total_tokens == num_seqs * num_slots:
        return state_indices.reshape(-1).contiguous()
    if query_start_loc is None:
        raise ValueError("query_start_loc is required to flatten non-uniform speculative state indices")
    # Variable-length speculative sequences: map each token to its
    # (sequence, slot) pair on device. The output length is host-known
    # (total_tokens), so this path stays sync-free, unlike masked_select or
    # a CPU compaction whose output shape depends on device data.
    qsl = query_start_loc[: num_seqs + 1]
    lens = (qsl[1:] - qsl[:-1]).clamp_(min=0, max=num_slots)
    bounds = lens.cumsum(0)
    starts = bounds - lens
    token_ids = torch.arange(total_tokens, device=state_indices.device, dtype=qsl.dtype)
    seq_ids = torch.searchsorted(bounds, token_ids, right=True).clamp_(max=num_seqs - 1)
    slot_ids = (token_ids - starts[seq_ids]).clamp_(min=0, max=num_slots - 1)
    return state_indices[seq_ids, slot_ids].contiguous()


_MAX_RECURRENT_GDN_DMA_GAP_BYTES = (1 << 32) - 1


def _split_head_first_conv_output(
    output: torch.Tensor, num_k_heads: int, num_v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose FLA's [H, T, D] convolution output as sequence-major Q/K/V.

    Keep the common attention interface [1, T, H, D] for mixed batches,
    the A5 BSND kernel, and fallback backends. These are views, not copies.
    """
    total_heads = 2 * num_k_heads + num_v_heads
    if output.ndim != 3 or output.shape[0] != total_heads:
        raise ValueError(f"Expected convolution output [{total_heads}, T, D], got {tuple(output.shape)}")

    # ``torch.split`` lowers to three Slice kernels on NPU.  These outputs
    # only alias contiguous head ranges, so expose them as storage views.
    stride = output.stride()
    base_offset = output.storage_offset()

    def head_view(start: int, count: int) -> torch.Tensor:
        part = output.as_strided(
            (count, output.shape[1], output.shape[2]),
            stride,
            base_offset + start * stride[0],
        )
        return part.transpose(0, 1).unsqueeze(0)

    return (
        head_view(0, num_k_heads),
        head_view(num_k_heads, num_k_heads),
        head_view(2 * num_k_heads, num_v_heads),
    )


def _rearrange_decode_qkv(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    allow_strided: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split decode QKV, preserving views for fused recurrent and RecoverSSM kernels.

    Packed rows may have padding and a storage offset. The native API accepts
    those views when each head is contiguous and the DMA row gap fits uint32.
    Other backends and unsupported layouts retain the contiguous contract.
    """
    num_tokens = mixed_qkv.shape[0]
    query, key, value = mixed_qkv.split((key_dim, key_dim, value_dim), dim=-1)
    if (
        allow_strided
        and num_tokens > 0
        and mixed_qkv.dtype == torch.bfloat16
        and head_k_dim == head_v_dim == 128
        and key_dim > 0
        and key_dim % head_k_dim == 0
        and value_dim % key_dim == 0
        and 1 <= value_dim // key_dim <= 16
        and mixed_qkv.stride(-1) == 1
        and mixed_qkv.stride(0) >= 2 * key_dim + value_dim
        and (mixed_qkv.stride(0) - head_k_dim) * mixed_qkv.element_size() <= _MAX_RECURRENT_GDN_DMA_GAP_BYTES
    ):
        return (
            query.view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
            key.view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
            value.view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
        )
    return (
        query.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        key.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        value.contiguous().view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
    )


class AscendGatedDeltaNetAttention(GatedDeltaNetAttention):
    @torch.no_grad()
    def _pack_conv_weights(self) -> None:
        """Refresh the kernel-layout convolution parameter in place."""
        _pack_conv_weights(_get_base_conv1d(self))
        _refresh_recurrent_gate_bias(self)

    # Cached fused-op availability probe result, shared across all layers so the
    # smoke call runs at most once per process.
    _fused_chunk_available: bool | None = None

    @classmethod
    def _probe_fused_chunk(cls) -> bool:
        """Whether ``torch_npu.npu_chunk_gated_delta_rule`` can actually be used.

        The interface must exist AND a minimal smoke call must succeed (the op is
        unavailable on some CANN builds / devices). Any failure disables the
        fused path so we fall back to the Triton pipeline. The result is cached
        on the class, so only the first layer runs the smoke call.
        """
        if cls._fused_chunk_available is not None:
            return cls._fused_chunk_available

        if not hasattr(torch_npu, "npu_chunk_gated_delta_rule"):
            cls._fused_chunk_available = False
            return False

        # TODO(2026/8/6): The A5‑specific implementation is not available in the official release.
        # Invoking npu_chunk_gated_delta_rule will result in errors.
        # Remove this conditional block after the new A5 CANN package is released.
        try:
            # Minimal smoke call matching the op constraints (Dk == Dv == 128,
            # Nv % Nk == 0). B=1, one short sequence.
            device = torch.npu.current_device()
            dk = dv = 128
            nk, nv, seqlen = 1, 1, 64
            q = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            k = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            v = torch.zeros((seqlen, nv, dv), dtype=torch.bfloat16, device=device)
            beta = torch.full((seqlen, nv), 0.5, dtype=torch.bfloat16, device=device)
            g = torch.full((seqlen, nv), -0.1, dtype=torch.float32, device=device)
            initial_state = torch.zeros((1, nv, dv, dk), dtype=torch.bfloat16, device=device)
            actual_seq_lengths = torch.tensor([seqlen], dtype=torch.int32, device=device)
            torch_npu.npu_chunk_gated_delta_rule(
                q,
                k,
                v,
                beta=beta,
                initial_state=initial_state,
                actual_seq_lengths=actual_seq_lengths,
                scale=dk**-0.5,
                g=g,
            )
            torch.npu.synchronize()
            cls._fused_chunk_available = True
        except Exception:
            cls._fused_chunk_available = False
        return cls._fused_chunk_available

    @classmethod
    def _supports_host_metadata_prefill(cls) -> bool:
        """Whether an available fused prefill path only needs host metadata."""
        use_fla_gdn_prefill = get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL)
        if use_fla_gdn_prefill and _get_fla_gdn_prefill_op() is not None:
            return True
        return cls._probe_fused_chunk()

    @staticmethod
    def _chunk_gated_delta_rule_fused(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused prefill path using ``torch_npu.npu_chunk_gated_delta_rule``.

        Drop-in replacement for the Triton ``chunk_gated_delta_rule`` pipeline
        (chunk_scaled_dot_kkt_fwd + solve_tril + recompute_w_u_fwd + ...).
        The fused CANN operator expects TND layout and does NOT apply q/k L2 norm
        or the chunk-local cumsum of ``g`` internally, so q/k are normalized here
        and the raw ``g`` is passed through.

        Args:
            q, k: ``[1, T, Nk, Dk]``   v: ``[1, T, Nv, Dv]``
            g, beta: ``[1, T, Nv]``    g is fp32 (<=0), beta is (0, 1).
            initial_state: ``[N, Nv, Dv, Dk]`` — same layout as ``ssm_state``,
                no transpose required.
            cu_seqlens: cumulative prefill query start locations ``[N+1]``.
            scale: query scaling factor (``Dk ** -0.5``).

        Returns:
            o: ``[1, T, Nv, Dv]`` and final_state: ``[N, Nv, Dv, Dk]``.
        """
        # TND layout: drop the leading batch dim (batch size is always 1 here).
        q = l2norm_fwd(q.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        k = l2norm_fwd(k.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        v = v.squeeze(0).contiguous()  # [T, Nv, Dv]
        g = g.squeeze(0).to(torch.float32).contiguous()  # [T, Nv]
        beta = beta.squeeze(0).to(v.dtype).contiguous()  # [T, Nv]

        # The fused op only supports a bfloat16 initial_state, while ssm_state may
        # be float32 (the recurrent path keeps fp32 state). Cast to bf16 here.
        initial_state = initial_state.to(torch.bfloat16).contiguous()

        # actual_seq_lengths is per-batch sequence length [N] (per the interface
        # doc), derived from the cumulative query_start_loc.
        actual_seq_lengths = torch.diff(cu_seqlens).to(torch.int32)

        o, final_state = torch_npu.npu_chunk_gated_delta_rule(
            q,
            k,
            v,
            beta=beta,
            initial_state=initial_state,
            actual_seq_lengths=actual_seq_lengths,
            scale=scale,
            g=g,
        )
        return o.unsqueeze(0), final_state

    def _split_ba_for_tp(self, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "split_ba"):
            return self.split_ba(ba)
        return ba.chunk(2, dim=-1)

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )
        if getattr(self, "use_gdn_recoverssm", False):
            return (
                *shapes,
                (self.num_v_heads // self.tp_size, self.num_spec + 1, self.head_v_dim + self.head_k_dim + 1),
            )
        return shapes

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        dtypes = GatedDeltaNetAttention.get_state_dtype(self)
        return (*dtypes, torch.float32) if getattr(self, "use_gdn_recoverssm", False) else dtypes

    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        return

    def _warmup_prefill_kernels_v0202(self, mixed_qkv: torch.Tensor) -> None:
        return

    def get_attn_backend(self) -> type[AttentionBackend]:
        if getattr(self, "use_gdn_recoverssm", False):
            return AscendGDNRecoverSSMAttentionBackend
        if hasattr(getattr(self, "out_proj", None), "pcp_group"):
            return AscendGDNPCPBackend
        return AscendGDNFusedAttentionBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor = None,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        pcp_group = getattr(self.out_proj, "pcp_group", None)
        metadata = (get_forward_context().attn_metadata or {}).get(self.prefix)
        # Qwen4Exp sets reduce_results=False when the decoder expects HC sequence shards.
        use_combined_scatter = (
            pcp_group is not None
            and metadata is not None
            and not self.out_proj.reduce_results
            and metadata.pcp_local_idx.numel() % self.out_proj.tp_group.world_size == 0
            and self.out_proj.can_reduce_scatter_rows(metadata.pcp_scatter_idx.numel())
        )
        if pcp_group is not None:
            hidden_states = torch.ops.vllm.pcp_gather_tokens(hidden_states, pcp_group.world_size, self.prefix)
        num_tokens = hidden_states.size(0)
        core_attn_out = None
        input_is_scatter_ordered = False
        packed_qkvz = None
        packed_ba = None
        if hasattr(self, "in_proj_qkv"):
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = self._split_ba_for_tp(ba)
            b = b.contiguous()
            a = a.contiguous()
        else:
            if not self.gqa_interleaved_layout and getattr(self, "use_packed_gdn", False):
                if torch.compiler.is_compiling():
                    # Stream/event lifetime operations are eager-only and cannot
                    # be represented in the FX graph used for ACLGraph capture.
                    packed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                    packed_ba, _ = self.in_proj_ba(hidden_states)
                else:
                    main_stream = torch.npu.current_stream()
                    ba_stream = _gdn_ba_stream()
                    hidden_ready = main_stream.record_event()
                    hidden_states.record_stream(ba_stream)
                    with npu_stream_switch(ba_stream):
                        ba_stream.wait_event(hidden_ready)
                        packed_ba, _ = self.in_proj_ba(hidden_states)
                        ba_ready = ba_stream.record_event()
                    packed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                    packed_ba.record_stream(main_stream)
                    main_stream.wait_event(ba_ready)
                num_tokens = packed_qkvz.size(0)
            elif not self.gqa_interleaved_layout:
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                num_tokens = mixed_qkvz.size(0)
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                ba, _ = self.in_proj_ba(hidden_states)
                local_v_heads = self.num_v_heads // self.tp_size
                # A single token already provides contiguous QKV/B/A views.
                if (
                    num_tokens > 1
                    and mixed_qkvz.dtype == hidden_states.dtype
                    and supports_gdn_prepare(mixed_qkvz, ba, qkv_size, local_v_heads, self.head_v_dim)
                ):
                    mixed_qkv, z, b, a, core_attn_out = fla_fused_gdn_prepare(
                        mixed_qkvz, ba, qkv_size, local_v_heads, self.head_v_dim
                    )
                else:
                    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                    z = z.reshape(num_tokens, -1, self.head_v_dim)
                    b, a = self._split_ba_for_tp(ba)
                    b = b.contiguous()
                    a = a.contiguous()
            else:
                projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
                projected_states_ba, _ = self.in_proj_ba(hidden_states)
                num_tokens = projected_states_qkvz.size(0)

                mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
                    projected_states_qkvz,
                    projected_states_ba,
                    triton.cdiv(self.num_k_heads, self.tp_size),
                    triton.cdiv(self.num_v_heads, self.tp_size),
                    self.head_k_dim,
                    self.head_v_dim,
                )

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        if packed_qkvz is not None:
            assert packed_ba is not None
            # The packed custom op initializes every row in this buffer before
            # recurrent GDN writes the live rows, so graph padding remains
            # deterministic without a separate zero-fill launch.
            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if use_combined_scatter:
                assert metadata is not None
                scattered_core_attn_out = torch.empty(
                    (
                        metadata.pcp_scatter_idx.numel(),
                        self.num_v_heads // self.tp_size,
                        self.head_v_dim,
                    ),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                torch.ops.vllm.qwen_gdn_packed_attention_core_norm_scatter_with_output(
                    packed_qkvz,
                    packed_ba,
                    core_attn_out,
                    scattered_core_attn_out,
                    metadata.pcp_scatter_idx,
                    metadata.pcp_scatter_mask,
                    self.prefix,
                    False,
                )
                core_attn_out = scattered_core_attn_out
                input_is_scatter_ordered = True
            else:
                torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(
                    packed_qkvz,
                    packed_ba,
                    core_attn_out,
                    self.prefix,
                    False,
                )
        else:
            if core_attn_out is None:
                core_attn_out = torch.zeros(
                    (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            torch.ops.vllm.qwen_gdn_attention_core_norm_with_output(
                mixed_qkv,
                b,
                a,
                z,
                core_attn_out,
                self.prefix,
                False,
            )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        core_attn_out = core_attn_out.reshape(
            core_attn_out.shape[0],
            self.num_v_heads // self.tp_size,
            self.head_v_dim,
        )
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        if input_is_scatter_ordered:
            out, _ = self.out_proj(core_attn_out, input_is_scatter_ordered=True)
        elif use_combined_scatter:
            assert metadata is not None
            out, _ = self.out_proj(
                core_attn_out,
                scatter_idx=metadata.pcp_scatter_idx,
                scatter_mask=metadata.pcp_scatter_mask,
            )
        else:
            out, _ = self.out_proj(core_attn_out)
            if pcp_group is not None:
                out = torch.ops.vllm.pcp_scatter_tokens(out, pcp_group.world_size, self.prefix)
        if output is not None:
            output[: out.shape[0]] = out
        return out

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        z: torch.Tensor | None = None,
        norm_scatter_out: torch.Tensor | None = None,
        norm_scatter_idx: torch.Tensor | None = None,
        norm_scatter_mask: torch.Tensor | None = None,
    ):
        """
        Core attention computation (called by custom op).
        """
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if getattr(self, "_ascend_internal_checkpoint_enabled", False):
            ensure_gdn_checkpoint_workspace(self, mixed_qkv)

        if attn_metadata is None:
            # V1 profile run
            return
        head_sharded_pcp = hasattr(getattr(self, "out_proj", None), "pcp_group")
        if head_sharded_pcp and self.prefix not in attn_metadata:
            # MRV2 profiling may omit the recurrent layers from the metadata.
            return

        # Layerwise KV pool hooks must stay inside the custom op body: the
        # forward() caller region is traced by Dynamo in fullgraph mode, and
        # these side effects (thread locks, connector waits) would break the
        # graph. Waiting here still orders the deferred mamba state copy and
        # the layer load before conv/attention kernels touch mamba state.
        wait_for_kv_layer_from_connector(self.prefix)

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        has_spec_decode = attn_metadata.num_spec_decodes > 0
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # Select the input layout before splitting QKV. The original Triton
        # path keeps contiguous heads and a separate output buffer.
        use_recoverssm = has_spec_decode and getattr(self, "use_gdn_recoverssm", False)
        use_tilelang = use_recoverssm and uses_tilelang_gdn_recovery(getattr(self, "vllm_config", None))
        use_upstream_recurrent = has_spec_decode and attn_metadata.spec_decode_metadata.use_upstream_recurrent
        recurrent_dt_bias = getattr(self, "_recurrent_dt_bias_fp32", self.dt_bias)
        fuse_recurrent = (
            # The upstream fallback consumes preprocessed gate/beta and Q/K.
            not use_upstream_recurrent
            and not use_recoverssm
            and mixed_qkv.dtype == torch.bfloat16
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.A_log.dtype == torch.float32
            and recurrent_dt_bias is not None
            and recurrent_dt_bias.dtype == torch.float32
            and _supports_fused_recurrent_gdn()
        )

        # 1. Convolution sequence transformation
        conv_weights_T = _get_packed_conv_weights(self)
        if has_spec_decode:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        checkpoint = attn_metadata.checkpoint
        raw_prefill_qkv = None
        if checkpoint is not None:
            assert mixed_qkv_non_spec is not None
            # Keep the pre-convolution input alive for export; FLA writes a separate output.
            raw_prefill_qkv = mixed_qkv_non_spec[attn_metadata.num_decode_tokens :]

        # FLA's head-first convolution requires one common Q/K/V head width.
        # Other models retain the existing flat-output path.
        conv_head_num = 0
        if self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
            conv_head_num = (2 * self.num_k_heads + self.num_v_heads) // self.tp_size

        # 1.1: Process the multi-query part
        if has_spec_decode:
            spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
            spec_query_start_loc_device = spec_causal_conv1d_meta.query_start_loc
            output_spec = torch.empty_like(mixed_qkv_spec)
            conv_update = (
                causal_conv1d_update_varlen
                if attn_metadata.spec_decode_metadata.use_upstream_conv
                else causal_conv1d_update
            )
            output_spec = conv_update(
                mixed_qkv_spec,
                self_kv_cache[0],
                conv_weights_T,
                bias=self.conv1d.bias,
                activation="silu" if self.activation else None,
                conv_state_indices=_normalize_causal_cache_indices(spec_causal_conv1d_meta.cache_indices),
                num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                query_start_loc=spec_query_start_loc_device,
                max_query_len=self.num_spec + 1,
                null_block_id=0,
                out=output_spec,
            )
            mixed_qkv_spec = output_spec

        # A head-sharded layer already sees every request in causal order.
        exchange_conv_state = get_pcp_group().world_size > 1 and not head_sharded_pcp
        split_conv = (
            not has_spec_decode
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
            and not exchange_conv_state
        )
        decode_conv_qkv = None

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
                query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
                cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
                initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
                if exchange_conv_state:
                    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                    assert non_spec_query_start_loc is not None
                    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
                    width = self.conv_kernel_size
                    state_len = width - 1
                    num_seqs = non_spec_query_start_loc.shape[0] - 1
                    prefill_seq_offset = max(0, num_seqs - attn_metadata.num_prefills)
                    prefill_cache_indices = non_spec_state_indices_tensor[prefill_seq_offset:]
                    mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                    last_width_prefill_x = extract_last_width(
                        mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                    )
                    pcp_rank = get_pcp_group().rank_in_group
                    all_last_width_prefill_x = get_pcp_group().all_gather(
                        last_width_prefill_x.unsqueeze(0).contiguous(), 0
                    )
                    if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            pcp_rank - 1, ...
                        ].transpose(-1, -2)
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
                    if prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            -1, ...
                        ].transpose(-1, -2)
                else:
                    if split_conv:
                        num_decodes = attn_metadata.num_decodes
                        num_decode_tokens = attn_metadata.num_decode_tokens
                        decode_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
                        decode_input = mixed_qkv_non_spec[:num_decode_tokens]
                        decode_output = causal_conv1d_update(
                            decode_input,
                            self_kv_cache[0],
                            conv_weights_T,
                            bias=self.conv1d.bias,
                            activation="silu" if self.activation else None,
                            conv_state_indices=_normalize_causal_cache_indices(decode_meta.cache_indices[:num_decodes]),
                            query_start_loc=decode_meta.query_start_loc[: num_decodes + 1],
                            max_query_len=1,
                            null_block_id=0,
                            out=torch.empty_like(decode_input),
                        )
                        decode_conv_qkv = _rearrange_decode_qkv(
                            decode_output,
                            self.key_dim // self.tp_size,
                            self.value_dim // self.tp_size,
                            self.head_k_dim,
                            self.head_v_dim,
                            allow_strided=fuse_recurrent,
                        )
                        mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens:]
                        prefill_starts = attn_metadata.prefill_query_start_loc
                        if prefill_starts.numel() != query_start_loc_opt.numel() - num_decodes:
                            # Convolution retains rows omitted by the recurrence.
                            query_start_loc_opt = query_start_loc_opt[num_decodes:] - num_decode_tokens
                        else:
                            query_start_loc_opt = prefill_starts
                        cache_indices_opt = cache_indices_opt[num_decodes:]
                        if initial_state_mode_opt is not None:
                            initial_state_mode_opt = initial_state_mode_opt[num_decodes:]
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
        elif attn_metadata.num_decodes > 0:
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
            non_spec_query_start_loc_device = non_spec_causal_conv1d_meta.query_start_loc
            output_non_spec = torch.empty_like(mixed_qkv_non_spec)
            output_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                self_kv_cache[0],
                conv_weights_T,
                bias=self.conv1d.bias,
                activation="silu" if self.activation else None,
                conv_state_indices=_normalize_causal_cache_indices(non_spec_causal_conv1d_meta.cache_indices),
                query_start_loc=non_spec_query_start_loc_device,
                max_query_len=1,
                null_block_id=0,
                out=output_non_spec,
            )
            mixed_qkv_non_spec = output_non_spec
        else:
            mixed_qkv_non_spec = None

        if mixed_qkv_spec is not None:
            query_spec, key_spec, value_spec = _rearrange_decode_qkv(
                mixed_qkv_spec,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
                allow_strided=fuse_recurrent or use_tilelang,
            )
        else:
            query_spec, key_spec, value_spec = None, None, None
        if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
            query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
                mixed_qkv_non_spec,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
            )
        elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:
            query_non_spec, key_non_spec, value_non_spec = _rearrange_decode_qkv(
                mixed_qkv_non_spec,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
                allow_strided=fuse_recurrent,
            )
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # 2. Recurrent attention. RecoverSSM keeps its own preprocessing;
        # native recurrent fusion consumes raw projections for decode.
        recurrent_fusion_kwargs = {}
        if fuse_recurrent:
            recurrent_fusion_kwargs = {
                "use_qk_l2norm_in_kernel": True,
                "use_gate_in_kernel": True,
                "use_beta_sigmoid_in_kernel": True,
                "A_log": self.A_log,
                "dt_bias": recurrent_dt_bias,
            }
        has_non_spec_tokens = attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0
        is_mixed_batch = has_spec_decode and has_non_spec_tokens

        if has_spec_decode:
            if is_mixed_batch:
                a_non_spec = a.index_select(0, non_spec_token_indx)
                b_non_spec = b.index_select(0, non_spec_token_indx)
            else:
                a_non_spec = b_non_spec = None
        else:
            a_non_spec, b_non_spec = a, b

        a_spec = b_spec = None
        g_spec = beta_spec = None
        g_non_spec = beta_non_spec = None

        if use_recoverssm:
            # Verify computes its own gates from the raw projections.
            a_spec, b_spec = a, b
            if is_mixed_batch:
                a_spec = a.index_select(0, spec_token_indx)
                b_spec = b.index_select(0, spec_token_indx)
                g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                    self.A_log,
                    a.index_select(0, non_spec_token_indx),
                    b.index_select(0, non_spec_token_indx),
                    self.dt_bias,
                )
        elif has_spec_decode or attn_metadata.num_decodes > 0:
            if fuse_recurrent:
                g, beta = a.unsqueeze(0), b.unsqueeze(0)
            else:
                g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if is_mixed_batch:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
            elif has_spec_decode:
                g_spec, beta_spec = g, beta
            else:
                g_non_spec, beta_non_spec = g, beta

        split_non_spec = not has_spec_decode and attn_metadata.num_prefills > 0 and attn_metadata.num_decodes > 0
        num_decode_tokens = attn_metadata.num_decode_tokens

        # 2.1: Process the multi-query part
        verify_out: torch.Tensor | None = None
        if has_spec_decode:
            if use_recoverssm:
                assert a_spec is not None
                assert b_spec is not None
                assert value_spec is not None
                # With gated normalization, the final buffer must not alias its input.
                if use_tilelang and not is_mixed_batch and z is None:
                    verify_out = core_attn_out[:num_actual_tokens].unsqueeze(0)
                core_attn_out_spec = gdn_recoverssm_verify(
                    self.A_log,
                    a_spec,
                    b_spec,
                    self.dt_bias,
                    query_spec,
                    key_spec,
                    value_spec,
                    checkpoint_state=ssm_state,
                    replay_cache=self_kv_cache[2],
                    query_start_loc=spec_causal_conv1d_meta.query_start_loc,
                    state_indices=spec_state_indices_tensor[:, 0],
                    spec_query_len=self.num_spec + 1,
                    use_tilelang=use_tilelang,
                    out=verify_out,
                )
            else:
                assert g_spec is not None
                assert beta_spec is not None
                if not fuse_recurrent:
                    query_spec = l2norm_fwd(query_spec)
                    key_spec = l2norm_fwd(key_spec)
                if use_upstream_recurrent:
                    # The native packed-index API bounds accepted_prev by the
                    # current query length. Reuse vLLM's strided state-table API
                    # for adaptive graphs, whose next query may be only one token.
                    core_attn_out_spec, _ = fused_recurrent_gated_delta_rule(
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        g=g_spec,
                        beta=beta_spec,
                        scale=key_spec.shape[-1] ** -0.5,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_causal_conv1d_meta.query_start_loc,
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                    )
                else:
                    actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
                    core_attn_out_spec = recurrent_gated_delta_rule(
                        query_spec.squeeze(0),
                        key_spec.squeeze(0),
                        value_spec.squeeze(0),
                        ssm_state,
                        g=g_spec.squeeze(0),
                        beta=beta_spec.squeeze(0),
                        scale=key_spec.shape[-1] ** -0.5,
                        actual_seq_lengths=actual_seq_lengths,
                        ssm_state_indices=(
                            spec_state_indices_tensor
                            if attn_metadata.spec_decode_metadata.use_native_2d_state_indices
                            else _flatten_recurrent_state_indices(
                                spec_state_indices_tensor,
                                query_spec.shape[1],
                                spec_causal_conv1d_meta.query_start_loc,
                            )
                        ),
                        num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
                        **recurrent_fusion_kwargs,
                    ).unsqueeze(0)
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process non-spec-decode part in mixed non-spec batches
        if split_non_spec:
            assert g_non_spec is not None
            assert beta_non_spec is not None
            if split_conv:
                assert decode_conv_qkv is not None
                query_decode, key_decode, value_decode = decode_conv_qkv
            else:
                query_decode = query_non_spec[:, :num_decode_tokens]
                key_decode = key_non_spec[:, :num_decode_tokens]
                value_decode = value_non_spec[:, :num_decode_tokens]
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            if not fuse_recurrent:
                query_decode = l2norm_fwd(query_decode.contiguous())
                key_decode = l2norm_fwd(key_decode.contiguous())
            core_attn_out_decode = recurrent_gated_delta_rule(
                query_decode.squeeze(0),
                key_decode.squeeze(0),
                value_decode.squeeze(0),
                ssm_state,
                g=g_non_spec[:, :num_decode_tokens].squeeze(0),
                beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
                scale=key_decode.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    non_spec_state_indices_tensor,
                    num_decode_tokens,
                ),
                **recurrent_fusion_kwargs,
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        # 2.3: Process the remaining part
        if _QWEN4_RL_ALIGNMENT:
            if attn_metadata.num_prefills > 0:
                prefill_query_start_loc = attn_metadata.prefill_query_start_loc
                prefill_state_indices = attn_metadata.prefill_state_indices
                prefill_has_initial_state = attn_metadata.prefill_has_initial_state
                assert prefill_query_start_loc is not None
                assert prefill_state_indices is not None
                assert prefill_has_initial_state is not None
                assert a_non_spec is not None
                assert b_non_spec is not None
                if split_non_spec:
                    if not split_conv:
                        query_non_spec = query_non_spec[:, num_decode_tokens:]
                        key_non_spec = key_non_spec[:, num_decode_tokens:]
                        value_non_spec = value_non_spec[:, num_decode_tokens:]
                    a_non_spec = a_non_spec[num_decode_tokens:]
                    b_non_spec = b_non_spec[num_decode_tokens:]
                core_attn_out_non_spec = qwen4_gdn_packet_forward(
                    query_non_spec, key_non_spec, value_non_spec, a_non_spec, b_non_spec,
                    prefill_query_start_loc, prefill_state_indices, prefill_has_initial_state,
                    ssm_state, recurrent_fusion_kwargs, self, getattr(attn_metadata, 'q4_recur_layout', None),
                    getattr(attn_metadata, 'q4_phase_plan', None),
                )
                if split_non_spec:
                    core_attn_out_non_spec = torch.cat(
                        [core_attn_out_decode, core_attn_out_non_spec],
                        dim=1,
                    )
            elif attn_metadata.num_decodes > 0:
                actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
                if not fuse_recurrent:
                    query_non_spec = l2norm_fwd(query_non_spec)
                    key_non_spec = l2norm_fwd(key_non_spec)
                core_attn_out_non_spec = recurrent_gated_delta_rule(
                    query_non_spec.squeeze(0),
                    key_non_spec.squeeze(0),
                    value_non_spec.squeeze(0),
                    ssm_state,
                    g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                    beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=_flatten_recurrent_state_indices(
                        non_spec_state_indices_tensor,
                        num_decode_tokens,
                    ),
                    **recurrent_fusion_kwargs,
                ).unsqueeze(0)
            else:
                core_attn_out_non_spec, last_recurrent_state = None, None
        else:
            if attn_metadata.num_prefills > 0:
                prefill_query_start_loc = attn_metadata.prefill_query_start_loc
                prefill_state_indices = attn_metadata.prefill_state_indices
                prefill_has_initial_state = attn_metadata.prefill_has_initial_state
                assert prefill_query_start_loc is not None
                assert prefill_state_indices is not None
                assert prefill_has_initial_state is not None
                assert a_non_spec is not None
                assert b_non_spec is not None
                if split_non_spec:
                    if not split_conv:
                        query_non_spec = query_non_spec[:, num_decode_tokens:]
                        key_non_spec = key_non_spec[:, num_decode_tokens:]
                        value_non_spec = value_non_spec[:, num_decode_tokens:]
                    a_non_spec = a_non_spec[num_decode_tokens:]
                    b_non_spec = b_non_spec[num_decode_tokens:]

                # Both fused prefill kernels (torch_npu.npu_chunk_gated_delta_rule and
                # fla_npu's chunk_gated_delta_rule_fwd) only support bfloat16 inputs.
                # Gate on the model dtype so fp16 models (e.g. ColQwen3.5) fall back
                # to the Triton pipeline instead of hitting an aclnn dtype error.
                use_checkpoint_prefill = (
                    getattr(self, "_ascend_internal_checkpoint_enabled", False) and self._exports_checkpoints
                )
                supports_fused_prefill = (
                    query_non_spec.dtype == torch.bfloat16
                    and not use_checkpoint_prefill
                    and (head_sharded_pcp or get_pcp_group().world_size == 1)
                )
                use_fla_gdn_prefill = supports_fused_prefill and get_current_hardware_profile().supports(
                    HardwareCapability.FLA_GDN_PREFILL
                )
                fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
                use_chunk32 = fla_gdn_prefill_op is not None and get_current_hardware_profile().supports(
                    HardwareCapability.FLA_GDN_PREFILL_CHUNK32
                )
                if not use_chunk32 and (use_recoverssm or (split_non_spec and not fuse_recurrent)):
                    # RecoverSSM already prepared the non-spec gates. Without spec
                    # decode, prefill reuses the suffix of the ordinary gates.
                    assert g_non_spec is not None and beta_non_spec is not None
                    if split_non_spec:
                        g_non_spec = g_non_spec[:, num_decode_tokens:]
                        beta_non_spec = beta_non_spec[:, num_decode_tokens:]
                else:
                    g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                        self.A_log,
                        a_non_spec.contiguous(),
                        b_non_spec.contiguous(),
                        self.dt_bias,
                        # Chunk32 applies sigmoid internally.
                        output_raw_beta=use_chunk32,
                    )
                # The built-in fused operator is NPU-only. Keep CPU/unit-test
                # dispatch on the Triton-compatible path even when its availability
                # probe was cached globally.
                use_fused_chunk = (
                    fla_gdn_prefill_op is None
                    and supports_fused_prefill
                    and query_non_spec.device.type != "cpu"
                    and AscendGatedDeltaNetAttention._probe_fused_chunk()
                )
                # Keep the same numerical recurrence on cold requests and
                # cache-hit tails, even when the tail creates no new checkpoint.
                if use_checkpoint_prefill:
                    initial_state = gather_ssm_states(ssm_state, prefill_state_indices, prefill_has_initial_state)
                    core_attn_out_non_spec, last_recurrent_state = run_gdn_checkpoint_prefill(
                        self,
                        attn_metadata,
                        raw_prefill_qkv,
                        query_non_spec,
                        key_non_spec,
                        value_non_spec,
                        g_non_spec,
                        beta_non_spec,
                        initial_state,
                    )
                    scatter_ssm_states_(ssm_state, prefill_state_indices, last_recurrent_state.to(ssm_state.dtype))
                elif fla_gdn_prefill_op is not None:
                    initial_state = gather_ssm_states(
                        ssm_state,
                        prefill_state_indices,
                        prefill_has_initial_state,
                    )
                    (core_attn_out_non_spec, last_recurrent_state) = DeviceOperator.fla_gdn_prefill(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state,
                        scale=key_non_spec.shape[-1] ** -0.5,
                        prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                        fused_fwd=fla_gdn_prefill_op,
                    )
                    scatter_ssm_states_(
                        ssm_state,
                        prefill_state_indices,
                        last_recurrent_state.to(ssm_state.dtype).contiguous(),
                    )
                elif use_fused_chunk:
                    # Gather only the selected rows. Generic advanced indexing first
                    # materializes the complete cache when ssm_state has a padded
                    # batch stride under the hybrid KV-cache manager.
                    initial_state = gather_ssm_states(
                        ssm_state,
                        prefill_state_indices,
                        prefill_has_initial_state,
                        output_dtype=torch.bfloat16,
                    )
                    core_attn_out_non_spec, last_recurrent_state = (
                        AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                            q=query_non_spec,
                            k=key_non_spec,
                            v=value_non_spec,
                            g=g_non_spec,
                            beta=beta_non_spec,
                            initial_state=initial_state,
                            cu_seqlens=prefill_query_start_loc,
                            scale=key_non_spec.shape[-1] ** -0.5,
                        )
                    )
                    scatter_ssm_states_(
                        ssm_state,
                        prefill_state_indices,
                        last_recurrent_state,
                    )
                else:
                    # Under the hybrid KV-cache manager the state cache is a view
                    # over padded physical pages, so ``ssm_state[indices]`` would
                    # first copy the entire cache on NPU. Gather only the selected
                    # rows there; a packed contiguous cache keeps the plain index.
                    padded_state = ssm_state.stride(0) != ssm_state[0].numel()
                    if padded_state:
                        initial_state = gather_ssm_states(
                            ssm_state,
                            prefill_state_indices,
                            prefill_has_initial_state,
                        )
                    else:
                        initial_state = ssm_state[prefill_state_indices]
                        clear_ssm_states(initial_state, prefill_has_initial_state)
                    (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state.transpose(-1, -2).contiguous(),
                        output_final_state=True,
                        cu_seqlens=prefill_query_start_loc,
                        prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                        head_first=False,
                        use_qk_l2norm_in_kernel=True,
                    )
                    final_state = last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
                    if padded_state:
                        scatter_ssm_states_(ssm_state, prefill_state_indices, final_state)
                    else:
                        ssm_state[prefill_state_indices] = final_state
                if split_non_spec:
                    core_attn_out_non_spec = torch.cat(
                        [core_attn_out_decode, core_attn_out_non_spec],
                        dim=1,
                    )
            elif attn_metadata.num_decodes > 0:
                actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
                if not fuse_recurrent:
                    query_non_spec = l2norm_fwd(query_non_spec)
                    key_non_spec = l2norm_fwd(key_non_spec)
                core_attn_out_non_spec = recurrent_gated_delta_rule(
                    query_non_spec.squeeze(0),
                    key_non_spec.squeeze(0),
                    value_non_spec.squeeze(0),
                    ssm_state,
                    g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                    beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=_flatten_recurrent_state_indices(
                        non_spec_state_indices_tensor,
                        num_decode_tokens,
                    ),
                    **recurrent_fusion_kwargs,
                ).unsqueeze(0)
            else:
                core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if has_spec_decode and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            recurrent_out = merged_out.squeeze(0)
        elif has_spec_decode:
            recurrent_out = core_attn_out_spec.squeeze(0)
        else:
            recurrent_out = core_attn_out_non_spec.squeeze(0)
        if z is None:
            if verify_out is None or core_attn_out_spec is not verify_out:
                core_attn_out[:num_actual_tokens] = recurrent_out
        elif norm_scatter_out is not None:
            if norm_scatter_idx is None or norm_scatter_mask is None:
                raise ValueError("GDN norm-scatter output requires scatter indices and validity")
            gdn_layer_norm_scatter_npu(
                recurrent_out,
                z[:num_actual_tokens],
                self.norm.weight.contiguous(),
                self.norm.eps,
                norm_scatter_idx,
                norm_scatter_mask,
                activation=self.norm.activation,
                out=norm_scatter_out,
            )
        else:
            # Write the final gated RMSNorm result directly into the stable
            # graph output. This removes the recurrent-output materialization
            # while retaining the zero-filled padded tail.
            self.norm.forward_oot(
                recurrent_out,
                z[:num_actual_tokens],
                out=core_attn_out[:num_actual_tokens],
            )
        maybe_save_kv_layer_to_connector(self.prefix, [])


@eager_break_during_capture
def qwen_gdn_attention_core_norm_with_output(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    layer._forward_core(mixed_qkv, b, a, core_attn_out, z=z)


def qwen_gdn_attention_core_norm_with_output_fake(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    return None


@eager_break_during_capture
def qwen_gdn_packed_attention_core_norm_scatter_with_output(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    norm_scatter_out: torch.Tensor,
    scatter_idx: torch.Tensor,
    scatter_mask: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    qkv_width = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
    mixed_qkv, z, b, a, _ = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        layer.num_v_heads // layer.tp_size,
        layer.head_v_dim,
        core_attn_out=core_attn_out,
    )
    layer._forward_core(
        mixed_qkv,
        b,
        a,
        core_attn_out,
        z=z,
        norm_scatter_out=norm_scatter_out,
        norm_scatter_idx=scatter_idx,
        norm_scatter_mask=scatter_mask,
    )


def qwen_gdn_packed_attention_core_norm_scatter_with_output_fake(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    norm_scatter_out: torch.Tensor,
    scatter_idx: torch.Tensor,
    scatter_mask: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    return None


@eager_break_during_capture
def qwen_gdn_packed_attention_core_norm_with_output(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    qkv_width = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
    mixed_qkv, z, b, a, _ = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        layer.num_v_heads // layer.tp_size,
        layer.head_v_dim,
        core_attn_out=core_attn_out,
    )
    layer._forward_core(mixed_qkv, b, a, core_attn_out, z=z)


def qwen_gdn_packed_attention_core_norm_with_output_fake(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
    is_prefill: bool,
) -> None:
    return None


direct_register_custom_op(
    op_name="qwen_gdn_attention_core_norm_with_output",
    op_func=qwen_gdn_attention_core_norm_with_output,
    fake_impl=qwen_gdn_attention_core_norm_with_output_fake,
    mutates_args=["core_attn_out"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="qwen_gdn_packed_attention_core_norm_scatter_with_output",
    op_func=qwen_gdn_packed_attention_core_norm_scatter_with_output,
    fake_impl=qwen_gdn_packed_attention_core_norm_scatter_with_output_fake,
    mutates_args=["core_attn_out", "norm_scatter_out"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="qwen_gdn_packed_attention_core_norm_with_output",
    op_func=qwen_gdn_packed_attention_core_norm_with_output,
    fake_impl=qwen_gdn_packed_attention_core_norm_with_output_fake,
    mutates_args=["core_attn_out"],
    dispatch_key="PrivateUse1",
)


if _QWEN4_RL_ALIGNMENT:

    def qwen4_prefill_layout(starts, rows):
        if starts.numel() == 2:
            lengths = starts.to(torch.int32).contiguous()
            indices = torch.ones(rows, dtype=torch.int32, device=starts.device)
        else:
            lengths = torch.cat((starts[:1], starts[1:] - starts[:-1])).to(torch.int32).contiguous()
            sequence = torch.arange(rows, dtype=starts.dtype, device=starts.device)
            indices = torch.bucketize(sequence, starts[1:].contiguous(), right=True).int() + 1
        return lengths, indices

    def qwen4_q4_recur_prefill(
        query, key, value, raw_a, raw_b, starts, slots, has_state, state, params, layer, layout=None
    ):
        from fla_npu.ops.ascendc import recurrent_gated_delta_rule
        from vllm_ascend.ops.triton.mamba.state_index import (
            gather_ssm_states,
            scatter_ssm_states_,
        )

        q, k, v = (x.squeeze(0).contiguous() for x in (query, key, value))
        if q.shape[0] == 0:
            return v.unsqueeze(0)
        if params:
            g, beta = raw_a.contiguous(), raw_b.contiguous()
        else:
            from vllm_ascend.attention.gdn import l2norm_fwd
            from vllm_ascend.device.device_op import DeviceOperator

            g, beta = DeviceOperator.fused_gdn_gating(
                layer.A_log, raw_a.contiguous(), raw_b.contiguous(), layer.dt_bias
            )
            g, beta = g.squeeze(0).contiguous(), beta.squeeze(0).contiguous()
            q, k = [l2norm_fwd(x.unsqueeze(0)).squeeze(0) for x in (q, k)]
        initial = gather_ssm_states(state, slots, has_state).contiguous()
        scratch = torch.cat((torch.zeros_like(initial[:1]), initial))
        # The A5 FLA arch35 kernel reads the leading offset, then individual lengths.
        # The caller provides cumulative token boundaries and persistent state slots.
        lengths, indices = layout if layout is not None else qwen4_prefill_layout(starts, len(q))
        out = recurrent_gated_delta_rule(
            q,
            k,
            v,
            scratch,
            g=g,
            beta=beta,
            scale=k.shape[-1] ** -0.5,
            actual_seq_lengths=lengths,
            ssm_state_indices=indices,
            **params,
        )
        scatter_ssm_states_(state, slots, scratch[1:])
        return out.unsqueeze(0)

    @lru_cache(maxsize=64)
    def qwen4_gdn_layout(lengths):
        offsets, chunks = [0], []
        for i, length in enumerate(lengths):
            if length <= 0 or length % 32:
                raise ValueError(f"Unaligned GDN prefix span: {length}")
            offsets.append(offsets[-1] + length)
            for j in range(length // 32):
                chunks.extend((i, j))
        return tuple(offsets), tuple(chunks)

    def qwen4_gdn_prefix_forward(q, k, v, a, b, alog, bias, state, lengths):
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd
        from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        init_device_properties_triton()
        offsets, chunks = qwen4_gdn_layout(tuple(lengths))
        gate, beta = fused_gdn_gating_patch(alog, a.contiguous(), b.contiguous(), bias, output_raw_beta=True)
        out, end, *_ = chunk_gated_delta_rule_fwd(
            q.contiguous().unsqueeze(0),
            k.contiguous().unsqueeze(0),
            v.contiguous().unsqueeze(0),
            gate.reshape(1, len(q), -1).float().contiguous(),
            beta.reshape(1, len(q), -1).to(v.dtype).contiguous(),
            initial_state=state.contiguous(),
            output_final_state=True,
            chunk_size=32,
            cu_seqlens=offsets,
            chunk_indices=chunks,
            scale=k.shape[-1] ** -0.5,
            layout="BSND",
            use_exp2=False,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            disable_recompute=False,
            state_v_first=True,
        )
        return out.reshape_as(v), end

    def make_qwen4_gdn_plan(spans, lengths, num_decodes, starts):
        if spans is None:
            return None
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        rows = spans[num_decodes : num_decodes + len(lengths)]
        if len(rows) < len(lengths) and not any(lengths[len(rows) :]):
            rows = (*rows, *((0, 0, 0),) * (len(lengths) - len(rows)))
        if len(rows) != len(lengths) or any(
            count != length for (_, count, _), length in zip(rows, lengths, strict=True)
        ):
            raise ValueError(f"GDN scheduler and attention layouts differ: {rows}, {lengths}")
        cuts = [max(0, min(count, end - start)) for start, count, end in rows]
        if not any(cuts):
            return None
        if any(cut and (cut % 32 or start % 32) for cut, (start, _, _) in zip(cuts, rows, strict=True)):
            raise ValueError(f"A scheduled chunk crosses the agreed 32-token boundary: {rows}")

        def group(part):
            indexes, tokens, sizes = [], [], []
            for i, (begin, cut, length) in enumerate(zip(bounds[:-1], cuts, lengths, strict=True)):
                lo, hi = (begin, begin + cut) if part == "prefix" else (begin + cut, begin + length)
                if hi > lo:
                    indexes.append(i)
                    tokens.extend(range(lo, hi))
                    sizes.append(hi - lo)
            size = len(tokens)
            if size == 0:
                return None
            if size == bounds[-1]:
                selection = None
            elif tokens[-1] - tokens[0] + 1 == size:
                selection = slice(tokens[0], tokens[-1] + 1)
            else:
                selection = torch.tensor(tokens, device=starts.device, dtype=torch.long)
            states = (
                None
                if len(indexes) == len(lengths)
                else torch.tensor(indexes, device=starts.device, dtype=torch.long)
            )
            head = (tuple(sizes), selection, states)
            if part == "prefix":
                return head

            offsets = torch.tensor([0, *sizes], device=starts.device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            return (*head, qwen4_prefill_layout(offsets, size))

        return group("prefix"), group("tail")

    def qwen4_gdn_packet_forward(
        query, key, value, a, b, starts, slots, has_state, state, params, layer, normal_layout, plan
    ):

        if plan is None:
            return qwen4_q4_recur_prefill(
                query, key, value, a, b, starts, slots, has_state, state, params, layer, normal_layout
            )
        from fla_npu.ops.ascendc import recurrent_gated_delta_rule
        from vllm_ascend.ops.triton.mamba.state_index import (
            gather_ssm_states,
            scatter_ssm_states_,
        )

        q, k, v = (t.squeeze(0) for t in (query, key, value))
        buffers = (q, k, v, a, b)
        initial = gather_ssm_states(state, slots, has_state).contiguous()
        output = torch.empty_like(v)
        for chunk, group in enumerate(plan):
            if group is None:
                continue
            sizes, selection, states = group[:3]
            if isinstance(selection, slice):
                qq, kk, vv, aa, bb = (t[selection] for t in buffers)
            else:
                qq, kk, vv, aa, bb = (
                    t.index_select(0, selection) if selection is not None else t for t in buffers
                )
            h = initial.index_select(0, states) if states is not None else initial
            if chunk == 0:
                y, new = qwen4_gdn_prefix_forward(qq, kk, vv, aa, bb, layer.A_log, layer.dt_bias, h, sizes)
            else:
                scratch = torch.cat((torch.zeros_like(h[:1]), h))
                cu, ids = group[3]
                # Both phase paths consume raw gate and beta, including mixed packets.
                args = dict(
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    A_log=layer.A_log.float().contiguous(),
                    dt_bias=layer.dt_bias.float().contiguous(),
                )
                y = recurrent_gated_delta_rule(
                    qq.contiguous(),
                    kk.contiguous(),
                    vv.contiguous(),
                    scratch,
                    g=aa.contiguous(),
                    beta=bb.contiguous(),
                    scale=kk.shape[-1] ** -0.5,
                    actual_seq_lengths=cu,
                    ssm_state_indices=ids,
                    **args,
                )
                new = scratch[1:]
            if states is None:
                initial = new
            else:
                initial.index_copy_(0, states, new)
            if selection is None:
                output = y.reshape_as(v)
            elif isinstance(selection, slice):
                output[selection].copy_(y.reshape_as(vv))
            else:
                output.index_copy_(0, selection, y.reshape_as(vv))
        scatter_ssm_states_(state, slots, initial)
        return output.unsqueeze(0)
