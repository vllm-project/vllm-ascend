# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from typing import Any

import torch
import torch_npu
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.hy_v4_flash.nvidia.moe import HYV4FlashMoE
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.fused_moe.moe_mlp import _unified_apply_activation
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list, maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import is_decode_batch, is_prefill_batch
from vllm_ascend.ops.triton.hy_v4_flash.moe import mask_local_experts
from vllm_ascend.quantization.methods.base import AscendMoEScheme
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod

from .attention_backend import get_flash_attention_metadata
from .config import uses_decode_fusions, uses_eager_prefill_fusions, uses_prefill_ops

ROUTER_TILE_ROWS = 64


MAX_SWIGLU_MX_QUANT_GROUPS = 256


class _ClampedMXFP4MoE(AscendMoEScheme):
    """HY4 pre-SiLU clipping over the shared weight, GMM and quantization methods."""

    group_size: int
    act_quant_type: torch.dtype

    def __init__(self):
        super().__init__()
        config = get_current_vllm_config()
        self.fuse_clamp = self.group_size == 32 and (
            uses_prefill_ops(config) or (self.act_quant_type == torch.float8_e4m3fn and uses_decode_fusions(config))
        )

    def supports_fused_activation(self, activation):
        if activation == MoEActivation.SILU:
            return self.fuse_clamp
        return super().supports_fused_activation(activation)

    def apply_gmm1_act_quant(self, inputs):
        if inputs.activation != MoEActivation.SILU or inputs.swiglu_limit <= 0:
            return super().apply_gmm1_act_quant(inputs)
        hidden = self.apply_gmm1(inputs)
        if inputs.group_list_type not in (0, 1) or inputs.group_list.shape[0] > MAX_SWIGLU_MX_QUANT_GROUPS:
            return self.apply_act_quant(inputs, _unified_apply_activation(inputs, hidden, self))
        # CANN mode 2 consumes contiguous [gate | up], clipping both before SiLU.
        hidden, scale = torch_npu.npu_swiglu_mx_quant(
            hidden,
            group_index=cumsum_group_list(inputs.group_list, inputs.group_list_type, 1),
            group_mode=0,
            activate_left=True,
            dst_type=self.act_quant_type,
            scale_alg=0,
            swiglu_mode=2,
            clamp_limit=inputs.swiglu_limit,
            glu_alpha=1.0,
            glu_bias=0.0,
        )
        return hidden, maybe_normalize_mxfp_scale_layout(scale)


class _ClampedW4A4MoE(_ClampedMXFP4MoE, AscendW4A4MXFP4DynamicFusedMoEMethod):
    pass


class _ClampedW4A8MoE(_ClampedMXFP4MoE, AscendW4A8MXFPDynamicFusedMoEMethod):
    pass


class _ClampedMXFP8MoE(AscendW8A8MXFP8DynamicFusedMoEMethod):
    def apply_gmm1_act_quant(self, inputs):
        if inputs.activation == MoEActivation.SILU and inputs.swiglu_limit > 0:
            # The existing mode-2 path has the same gate/up layout and pre-SiLU
            # clamp with alpha=1, beta=0. HY4 SILU weights are not OAI-repacked.
            inputs = replace(inputs, activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE, swiglu_alpha=1.0, swiglu_beta=0.0)
        return super().apply_gmm1_act_quant(inputs)


def _use_clamped_experts(routed):
    method = routed.quant_method
    scheme = getattr(method, "quant_method", None)
    if isinstance(scheme, AscendFp8BlockFusedMoEMethod):
        scheme.mxfp8_method = _ClampedMXFP8MoE()
    elif isinstance(scheme, AscendW4A8MXFPDynamicFusedMoEMethod):
        method.quant_method = _ClampedW4A8MoE()
    elif isinstance(scheme, AscendW4A4MXFP4DynamicFusedMoEMethod):
        method.quant_method = _ClampedW4A4MoE()
    elif isinstance(scheme, AscendW8A8MXFP8DynamicFusedMoEMethod):
        method.quant_method = _ClampedMXFP8MoE()


class _RouterWeightPreparation(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        weight_fp32 = layer.weight.detach()
        weight_bf16 = weight_fp32.to(torch.bfloat16).contiguous()
        # Keep the checkpoint's precision when it contains genuine FP32 weights.
        if torch.equal(weight_bf16.float(), weight_fp32):
            layer.prefill_router_weight = weight_bf16
        else:
            layer.prefill_router_weight = None
        super().process_weights_after_loading(layer)


class _FlashRouterLinearMethod(_RouterWeightPreparation, UnquantizedLinearMethod):
    pass


class _AscendFlashRouterLinearMethod(_RouterWeightPreparation, AscendUnquantizedLinearMethod):
    pass


class FlashGateLinear(GateLinear):
    quant_method: Any
    metadata_layer_name: str | None = None
    mixed_serving = False

    def enable_prefill_router(self, *, mixed_serving: bool = False):
        method = type(self.quant_method)
        if method is UnquantizedLinearMethod:
            self.quant_method = _FlashRouterLinearMethod()
        elif method is AscendUnquantizedLinearMethod:
            self.quant_method = _AscendFlashRouterLinearMethod()
        else:
            return
        self.mixed_serving = mixed_serving
        self.register_buffer("prefill_router_weight", None, persistent=False)

    def forward(self, x: torch.Tensor):
        batch = get_flash_attention_metadata(self.metadata_layer_name)
        weight = getattr(self, "prefill_router_weight", None)
        if (
            weight is not None
            and x.ndim == 2
            and (
                batch is not None and any(batch.prefill_reqs)
                if self.mixed_serving
                else is_prefill_batch(batch) and x.shape[0] >= 128
            )
            and x.dtype == torch.bfloat16
            and x.device.type == "npu"
            and weight.device == x.device
            and self.bias is None
            and self.out_dtype == torch.float32
        ):
            # The FP32 router GEMM on Ascend 950 can round the same input
            # differently at different packed rows. BF16 checkpoint weights
            # and activations can use the BF16 GEMM with FP32 output directly.
            return torch.mm(x, weight.t(), out_dtype=torch.float32), None
        if batch is None or len(batch.precise_decode_reqs) < 2 or not all(batch.precise_decode_reqs):
            return super().forward(x)

        # Keep the FP32 router GEMM shape fixed across ordinary decode and
        # speculative verification. Strip padded logits before expert routing.
        logits = []
        for tile in x.split(ROUTER_TILE_ROWS, dim=0):
            rows = tile.shape[0]
            padded = torch.nn.functional.pad(tile, (0, 0, 0, ROUTER_TILE_ROWS - rows))
            scores, bias = super().forward(padded)
            logits.append(scores[:rows])
        return (logits[0] if len(logits) == 1 else torch.cat(logits, dim=0)), bias


class AscendFlashMoE(HYV4FlashMoE):
    metadata_layer_name: str | None = None

    def __init__(self, config, quant_config, prefix):
        vllm_config = get_current_vllm_config()
        super().__init__(config, quant_config, prefix)
        self.gate = FlashGateLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        mixed_serving = vllm_config.kv_transfer_config is None
        eager_producer = uses_prefill_ops(vllm_config) and vllm_config.model_config.enforce_eager
        if (mixed_serving or eager_producer) and is_950() and not envs.VLLM_BATCH_INVARIANT:
            self.gate.enable_prefill_router(mixed_serving=mixed_serving)

        runner = self.experts
        routed = runner.routed_experts
        if (getattr(config, "swiglu_limit", None) or 0) > 0:
            _use_clamped_experts(routed)
        if HAS_TRITON and is_950() and uses_prefill_ops(vllm_config):
            routed.local_expert_weight_mask = _FlashLocalExpertWeightMask()
        if uses_eager_prefill_fusions(vllm_config):
            ascend_config = get_ascend_config()
            parallel = vllm_config.parallel_config
            routed.use_dp_local_topk = (
                vllm_config.lora_config is None
                and not parallel.enable_eplb
                and not parallel.enable_dbo
                and not ascend_config.enable_force_eplb
                and not routed.mix_placement
            )
            moe_config = runner.moe_config
            if (
                runner.ascend_shared_experts is not None
                and moe_config.dp_group.world_size > 1
                and moe_config.pcp_size == 1
                and not moe_config.is_sequence_parallel
                and not parallel.enable_dbo
            ):
                runner.should_overlap_shared_activation = _is_pure_prefill

    def forward(self, hidden_states):
        if (
            not is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
            or not is_950()
            or self.combine_output_norm is None
        ):
            return super().forward(hidden_states)
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        router_logits, _ = self.gate(flat)
        # The runner combines the expert branches and performs any required TP
        # reduction before normalization. Keep the BF16 expert-sum boundary.
        combined = self.experts(hidden_states=flat, router_logits=router_logits)
        norm = self.combine_output_norm
        result = torch_npu.npu_rms_norm(combined, norm.weight, norm.variance_epsilon)[0]
        return result.view(original_shape)


def _is_pure_prefill():
    return is_prefill_batch(get_flash_attention_metadata())


class _FlashLocalExpertWeightMask:
    @staticmethod
    def supports(expert_map, ids, weights):
        return (
            ids.device.type == "npu"
            and ids.dtype == expert_map.dtype == torch.int32
            and weights.dtype == torch.float32
            and ids.ndim == 2
            and ids.shape == weights.shape
            and ids.shape[0] >= 512
            and ids.shape[1] == 16
            and expert_map.ndim == 1
            and expert_map.numel() == 512
            and ids.is_contiguous()
            and weights.is_contiguous()
            and expert_map.is_contiguous()
        )

    @staticmethod
    def apply(expert_map, ids, weights, *, dtype):
        return mask_local_experts(expert_map, ids, weights, dtype=dtype)
