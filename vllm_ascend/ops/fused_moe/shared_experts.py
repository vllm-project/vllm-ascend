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
import math
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import wraps
from typing import TypeAlias

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_gather, tensor_model_parallel_reduce_scatter
from vllm.logger import logger
from vllm.model_executor.layers.activation import (
    SiluAndMul,
    SiluAndMulWithClamp,
    SituAndMul,
    SwigluOAIAndMul,
)
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEMethodBase

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, use_cann_megamoe
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_shared_expert_tp_group
from vllm_ascend.lora.fused_moe import has_lora, has_wrapped_shared_expert_lora
from vllm_ascend.ops.activation import AscendSiluAndMul, AscendSiluAndMulWithClamp
from vllm_ascend.ops.fused_moe import moe_utils
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MegamoeSharedExpertFusion, MegamoeSharedWeights
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import (
    PreparedSharedExpertInput,
    RoutedMoEMilestones,
)
from vllm_ascend.ops.fused_moe.moe_utils import _pad_tokens_with_cat, maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.linear_op import (
    SharedExpertColumnParallelOp,
    SharedExpertRowParallelOp,
)
from vllm_ascend.ops.triton.pad_rows import pad_rows
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    dispose_tensor,
    is_rl_weight_update_enabled,
    npu_stream_switch,
    shared_expert_tp_enable,
    shared_experts_calculation_stream,
)

# CANN uses 36 to select FP8 E4M3FN output for situ_mx_quant.
SITU_MX_DST_TYPE_E4M3FN = 36
MXFP8_ACTIVATION_GROUP_SIZE = 32
# SwiGLU halves the input width; MX scales are stored in pairs of groups.
SWIGLU_MX_INPUT_ALIGNMENT = 4 * MXFP8_ACTIVATION_GROUP_SIZE
BLOCK_FP8_SWIGLU_MX_MAX_TOKENS = 8
SWIGLU_MX_QUANT_MODE = 2
# CANN dequant_swiglu_quant DSK tiling (dequant_swiglu_quant_tiling.cpp)
# requires inDimy % 64 == 0, and DynamicQuant WholeReduceMax
# (dequant_swiglu_quant.h) reduces a fixed 64 values per row with repeat
# stride UbFactorDimy / BLOCK_ELEM, so inDimy >= 128 (outDimy >= 64) is
# required to keep each reduction within a single output row.
DEQUANT_SWIGLU_QUANT_DSK_ALIGNMENT = 64
DEQUANT_SWIGLU_QUANT_DSK_MIN_WIDTH = 128


def can_fuse_clipped_swiglu_mxfp8(
    gate_up: torch.Tensor,
    act_fn: torch.nn.Module | None,
    down_proj: torch.nn.Module,
    gate_up_proj: torch.nn.Module | None = None,
) -> bool:
    """Check whether clamped SwiGLU + MXFP8 quant can fuse via npu_swiglu_mx_quant."""
    if not isinstance(act_fn, AscendSiluAndMulWithClamp):
        return False
    if getattr(down_proj, "requires_unquantized_input", False):
        return False
    if gate_up_proj is not None:
        if getattr(gate_up_proj, "requires_unquantized_input", False):
            return False
        gate_up_method = getattr(gate_up_proj, "quant_method", None)
        gate_up_scheme = getattr(gate_up_method, "quant_method", gate_up_method)
        if getattr(gate_up_scheme, "quant_type", None) is not QuantType.W8A8MXFP:
            return False
    limit = getattr(act_fn, "swiglu_limit", None)
    alpha = getattr(act_fn, "alpha", 1.0)
    beta = getattr(act_fn, "beta", 0.0)
    if (
        not isinstance(limit, (int, float))
        or isinstance(limit, bool)
        or not math.isfinite(limit)
        or limit <= 0.0
        or not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not math.isfinite(alpha)
        or not isinstance(beta, (int, float))
        or isinstance(beta, bool)
        or not math.isfinite(beta)
        or not hasattr(torch_npu, "npu_swiglu_mx_quant")
    ):
        return False

    # Lazy import: the quantization module imports routed/shared MoE code.
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
        AscendW8A8MXFP8DSDynamicLinearMethod,
        AscendW8A8MXFP8DynamicLinearMethod,
    )

    scheme = getattr(getattr(down_proj, "quant_method", None), "quant_method", None)
    return (
        type(scheme) in (AscendW8A8MXFP8DynamicLinearMethod, AscendW8A8MXFP8DSDynamicLinearMethod)
        and scheme.dynamic_mx_quant_scale_alg in (0, 1)
        and scheme.group_size == MXFP8_ACTIVATION_GROUP_SIZE
        and not any(getattr(down_proj, "mxfp8_tp_padding", (0, 0)))
        and getattr(down_proj, "input_is_parallel", False)
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and gate_up.is_contiguous()
        and gate_up.shape[0] > 0
        and gate_up.shape[-1] > 0
        and gate_up.shape[-1] % SWIGLU_MX_INPUT_ALIGNMENT == 0
    )


def prepare_clipped_swiglu_mxfp8_input(
    gate_up: torch.Tensor,
    act_fn: torch.nn.Module,
    down_proj: torch.nn.Module,
) -> PreparedLinearInput:
    """Execute fused clamped SwiGLU + MXFP8 quantization (swiglu_mode=2)."""
    scheme = down_proj.quant_method.quant_method
    quantized_x, scale = torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=2,
        clamp_limit=float(act_fn.swiglu_limit),
        glu_alpha=float(getattr(act_fn, "alpha", 1.0)),
        glu_bias=float(getattr(act_fn, "beta", 0.0)),
        dst_type=torch.float8_e4m3fn,
        scale_alg=scheme.dynamic_mx_quant_scale_alg,
    )
    scale = maybe_normalize_mxfp_scale_layout(scale)
    return PreparedLinearInput(quantized_x, scale, gate_up.dtype)


class SharedExpertParallelMode(Enum):
    """Effective activation and weight layout for a shared-expert forward."""

    TENSOR_PARALLEL = auto()  # Full activations, TP-sharded weights.
    SHARED_EXPERT_DATA_PARALLEL_ONLY = auto()  # Full activations, replicated weights (DP only).
    SEQUENCE_PARALLEL_ONLY = auto()  # Sharded activations, TP-sharded weights (SP only).
    SEQUENCE_PARALLEL_SEDP = auto()  # Sharded activations, replicated weights (SP + DP).
    FINE_GRAINED_TENSOR_PARALLEL = auto()  # DP-local tokens, DP-axis weight shards.


def shared_expert_gate_add_is_local(mode: SharedExpertParallelMode, tp_size: int) -> bool:
    """Whether shared and routed outputs already have the same local tokens."""
    return mode is SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP or (
        mode is SharedExpertParallelMode.TENSOR_PARALLEL and tp_size == 1
    )


def shared_expert_gate_add_can_shard(mode: SharedExpertParallelMode, routed_is_reduced: bool) -> bool:
    """Only replicated weights plus a fully reduced routed tensor can join before gather."""
    return mode is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY and routed_is_reduced


def validate_shared_gate_add_shard_layout(
    original_rows: int, pad_rows: int, tp_size: int, rank: int, shared_rows: int, routed_rows: int
) -> None:
    """Validate the same contiguous split used by _prepare_local_dp_input.

    Routed output may retain the global TP padding or have it removed.
    Only the final shard may extend beyond the unpadded routed tensor; those
    padding rows are masked by the kernel and discarded after all-gather.
    """
    if tp_size <= 0 or not 0 <= rank < tp_size or original_rows < 0:
        raise ValueError("Invalid shared-expert TP shard metadata")
    expected_padding = (-original_rows) % tp_size
    expected_shard_rows = (original_rows + expected_padding) // tp_size
    if pad_rows != expected_padding or shared_rows != expected_shard_rows:
        raise ValueError("Shared-expert rows do not match the prepared TP split")
    if routed_rows not in (original_rows, original_rows + expected_padding):
        raise ValueError("Routed rows do not match the shared-expert global token layout")


class SharedExpertMLPPath(Enum):
    """Shared MLP implementation selected for a quantization scenario."""

    A8_INT_FUSED = auto()  # W8A8/W4A8: explicit A8 quant + fused activation quant.
    A8_MXFP_FUSED = auto()  # W4A8MXFP: explicit MXFP8 activation pipeline.
    W8A8_MXFP_LINEAR = auto()  # Preserve linears; fuse activation quant when supported.
    LINEAR_WRAPPER = auto()  # Dense, other quant schemes, or any active LoRA.


LinearInput: TypeAlias = torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor]
PendingRoutedOutput: TypeAlias = tuple[torch.Tensor, torch.npu.Event]


@dataclass(frozen=True)
class PreparedSharedExpertExecution:
    """Shared MLP input preparation submitted before the router matmul.

    ``gate_up_input`` may contain scheme-owned activation quantization that is
    already queued on the shared-expert stream. Gate-Up consumes it immediately
    after ``router_output_ready``; activation and Down are appended after the
    routed path exposes its stage milestones.
    """

    hidden_states: torch.Tensor
    gate_up_input: LinearInput
    local_dp_metadata: tuple[int, int] | None


@dataclass(frozen=True)
class SubmittedSharedExpertGateUp:
    """Gate-Up work already submitted on the shared-expert stream."""

    hidden_states: torch.Tensor
    gate_up: torch.Tensor
    gate_up_input_scale: torch.Tensor | None
    local_dp_metadata: tuple[int, int] | None
    path: SharedExpertMLPPath
    routed_output: PendingRoutedOutput | None = None


class AscendSharedExperts:
    """Ascend-owned shared expert executor.

    Keep the original shared expert module registered on ``AscendMoERunner``
    for checkpoint compatibility while moving split/overlap execution details
    out of the runner.
    """

    _megamoe_shared_weights_disposed: bool = False
    _a8_int_fused_activation_supported: bool | None = None

    def __init__(
        self,
        layer: torch.nn.Module,
        moe_config: FusedMoEConfig,
        quant_type: QuantType,
        quant_method: FusedMoEMethodBase,
    ):
        """`quant_type` is the ROUTED experts' quant type: it gates whether
        the routed MegaMoe path supports stacking the shared-expert fusion.
        The shared expert's own quant type is read from its linear scheme at
        weight-collection time and may differ (mixed quantization)."""
        self.layer = layer
        self.moe_config = moe_config
        self.hidden_size = moe_config.hidden_dim
        self.shared_expert_input_size = getattr(
            layer.gate_up_proj,
            "input_size",
            self.hidden_size,
        )
        self.in_dtype = moe_config.in_dtype
        self.swiglu_limit = 0.0 if moe_config.swiglu_limit is None else moe_config.swiglu_limit
        self.swiglu_alpha = 1.0 if moe_config.swiglu_alpha is None else moe_config.swiglu_alpha
        self.swiglu_beta = 0.0 if moe_config.swiglu_beta is None else moe_config.swiglu_beta
        self.is_sequence_parallel = moe_config.is_sequence_parallel
        self.situ_activation = layer.act_fn if isinstance(layer.act_fn, SituAndMul) else None
        if (
            self.situ_activation is None
            and self.swiglu_limit == 0.0
            and get_current_hardware_profile().supports(HardwareCapability.FUSED_SWIGLU_REQUIRES_POSITIVE_CLAMP)
        ):
            # Import locally to avoid a cycle. method_adapters loads this module
            # via ops.fused_moe before defining the base classes used by methods.online.
            from vllm_ascend.quantization.methods.online.int8 import AscendInt8PerChannelOnlineLinearMethod

            # Shared linears can use a different recipe from the routed experts.
            # Use contiguous [gate, up] for online INT8 and leave checkpoint layouts untouched.
            if all(
                isinstance(getattr(proj, "quant_method", None), AscendInt8PerChannelOnlineLinearMethod)
                for proj in (layer.gate_up_proj, layer.down_proj)
            ):
                mode = 0 if self.swiglu_alpha == 1.0 and self.swiglu_beta == 0.0 else 1
                # TODO: Remove the finite bound once all supported aclnn V2 builds accept
                # zero as "no clipping" in both modes (EZ0026 on Ascend 950).
                self._online_int8_swiglu = (mode, torch.finfo(torch.float32).max)
        self.quant_type = quant_type
        self.lora_context = None
        ascend_config = get_ascend_config()
        self.multistream_overlap = ascend_config.multistream_overlap_shared_expert
        self.enable_block_fp8_swiglu_mx = False
        self.weights_replicated = ascend_config.enable_shared_expert_dp
        self.finegrained_tp_group = None
        if shared_expert_tp_enable():
            if not isinstance(
                getattr(layer.gate_up_proj, "custom_op", None), SharedExpertColumnParallelOp
            ) or not isinstance(getattr(layer.down_proj, "custom_op", None), SharedExpertRowParallelOp):
                raise ValueError("Shared-expert fine-grained TP requires sharded gate_up_proj and down_proj linears.")
            if layer.gate_up_proj.gather_output or not layer.down_proj.input_is_parallel:
                raise ValueError(
                    "Shared-expert fine-grained TP requires local gate/up output and partitioned down input."
                )
            self.finegrained_tp_group = get_shared_expert_tp_group()

        # Shared-expert fusion into the MegaMoe operator: disabled until the
        # setup below proves the configuration is supported, then armed once
        # both shared linears have been processed into the MegaMoe layout.
        self.megamoe_shared_weights_ready = False
        self._megamoe_shared_fusion_disabled = False
        self._megamoe_shared_parts: dict[str, torch.Tensor] = {}
        self._megamoe_shared_quant_type = QuantType.NONE
        self._megamoe_shared_weights_disposed = False
        # Payload family the routed MegaMoe layer consumes on this machine:
        # "MXFP" on A5, "INT8" on arch22 (A2/A3). Assigned by
        # _setup_megamoe_shared_fusion once the configuration is accepted.
        self._megamoe_shared_payload_family: str | None = None
        # Handed out by megamoe_shared_fusion() and filled in place once the
        # shared linears are rebuilt; see MegamoeSharedExpertFusion.
        self._megamoe_shared_fusion = MegamoeSharedExpertFusion()

        if self.multistream_overlap:
            # Wrap the quant_method's process_weights_after_loading to validate that
            # splitting shared expert computation (gate_up projection, activation,
            # then down projection) yields identical results to integrated
            # computation after weight loading.
            original_process_weights = quant_method.process_weights_after_loading

            @wraps(original_process_weights)
            def wrapped_process_weights(*args, **kwargs):
                result = original_process_weights(*args, **kwargs)
                self.validate_consistency()
                return result

            quant_method.process_weights_after_loading = wrapped_process_weights  # type: ignore

        self._setup_megamoe_shared_fusion()

    def _setup_megamoe_shared_fusion(self) -> None:
        """Fuse the shared expert into the MegaMoe operator when supported.

        When active, each shared linear's ``process_weights_after_loading`` is
        wrapped to rebuild the weight into the MegaMoe layout; the rebuilt
        payload is exposed through ``megamoe_shared_fusion()`` and installed on
        the routed-expert layer by ``AscendMoERunner``, then forwarded to the
        operator as ``shared_l1_weights``/``shared_l2_weights``. The runner
        then skips the separate shared-expert forward whenever the step
        dispatches to MegaMoe. Any unsupported configuration keeps the
        standalone shared-expert execution unchanged.
        """
        # MegaMoe's fused shared ABI does not own the DP-axis AG/RS.
        if getattr(self, "finegrained_tp_group", None) is not None:
            if getattr(self.moe_config, "deepgemm_mega_moe", False) is True:
                raise ValueError("DeepGEMM requires replicated shared weights for fused shared experts")
            return
        if getattr(self.moe_config, "deepgemm_mega_moe", False) is True:
            if reason := self._megamoe_shared_incompatibility():
                raise ValueError(f"DeepGEMM cannot fuse this shared expert: {reason}")
            # The routed layer's post-load hook packs both FP8 linears directly
            # from their checkpoint tensors. Keep the normal mode-3 forward.
            self._wrap_linear_for_megamoe_fusion(self.layer.gate_up_proj, "w1", preserve_checkpoint=True)
            self._wrap_linear_for_megamoe_fusion(self.layer.down_proj, "w2", preserve_checkpoint=True)
            return
        if not use_cann_megamoe(get_current_vllm_config()):
            return
        # Only enable_fused_mc2=3 opts into fusing the shared expert into the
        # MegaMoe operator; =2 keeps the separate shared-expert forward.
        if not get_ascend_config().megamoe_shared_expert_fusion:
            return
        hardware_profile = get_current_hardware_profile()
        if not hardware_profile.supports(HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION):
            return
        # The payload family follows the machine's routed MegaMoe contract rather
        # than a separate capability: A5 keeps the MXFP layouts, arch22 (A2/A3)
        # the INT8 A8W8 one. The arch22 kernel consumes shared_l1/l2 when the
        # INT8 payload uses the routed (in, out) FRACTAL_NZ layout: a per-expert
        # list of 2-D int8 weights plus a 1-D per-output-channel uint64 scale,
        # matching the routed-expert INT8 descriptor contract.
        supports_mxfp_fusion = hardware_profile.supports(HardwareCapability.CANN_MEGAMOE_MXFP)
        self._megamoe_shared_payload_family = "MXFP" if supports_mxfp_fusion else "INT8"
        # On arch22 (A2/A3) the routed experts can be W8A8 or W4A8, while the shared
        # linears must supply W8A8 weights.
        supported_quant_types = (
            (QuantType.W8A8MXFP, QuantType.W4A4MXFP, QuantType.W4A8MXFP)
            if supports_mxfp_fusion
            else (QuantType.W8A8, QuantType.W4A8)
        )
        if self.quant_type not in supported_quant_types:
            self._disable_megamoe_shared_fusion(
                f"quant type {self.quant_type} is not supported by the "
                f"{self._megamoe_shared_payload_family} MegaMoe shared-expert payload"
            )
            return
        if self.quant_type == QuantType.W4A8 and not moe_utils.supports_cann_mega_moe_mixed_int_shared():
            self._disable_megamoe_shared_fusion(
                "the CANN MegaMoe interface cannot describe W4A8 routed and W8A8 shared experts independently"
            )
            return
        if reason := self._megamoe_shared_incompatibility():
            self._disable_megamoe_shared_fusion(reason)
            return
        # The operator accumulates the shared-expert output into the local
        # token accumulator with no cross-rank reduction, so fusion is only
        # correct when every rank holds the full shared weights. That holds
        # when the physical TP group is trivial (weights are inherently full)
        # or when enable_shared_expert_dp replicates them; sharded layouts â€”
        # plain TP, or SP without SEDP â€” rely on split/gather reductions that
        # the fused operator does not reproduce. Fall back to the separate
        # shared-expert forward.
        if self.moe_config.tp_group.world_size > 1 and not self.weights_replicated:
            self._disable_megamoe_shared_fusion(
                "shared-expert weights are sharded across the TP group; set "
                "enable_shared_expert_dp=true to enable MegaMoe shared-expert fusion"
            )
            return

        logger.info_once(
            "MegaMoe shared-expert fusion gate passed (%s payload): routed quant type %s, "
            "fusing the shared expert into the MegaMoe operator (enable_fused_mc2=3).",
            self._megamoe_shared_payload_family,
            self.quant_type,
        )
        for linear, slot in (
            (self.layer.gate_up_proj, "w1"),
            (self.layer.down_proj, "w2"),
        ):
            self._wrap_linear_for_megamoe_fusion(linear, slot)

    def _megamoe_shared_incompatibility(self) -> str | None:
        if getattr(self.layer, "expert_gate", None) is not None:
            return "the fused shared expert cannot apply an output gate"
        if any(getattr(linear, "bias", None) is not None for linear in (self.layer.gate_up_proj, self.layer.down_proj)):
            return "the fused shared expert does not consume linear biases"
        # One activation and one parameter set apply to both sides of the kernel.
        shared = self._shared_megamoe_activation_signature()
        routed = self._routed_megamoe_activation_signature()
        if shared is None or shared != routed:
            return f"shared activation {shared} does not match the routed activation {routed}"
        return None

    def _routed_megamoe_activation_signature(self) -> tuple[str, dict[str, float]] | None:
        """Canonical ``(name, params)`` of the activation the operator executes.

        Mirrors :func:`select_mega_moe_activation_kwargs`: whatever kwargs this
        builds are the ones actually bound into the CANN MegaMoe call, so this
        â€” not the raw ``FusedMoEConfig.activation`` tag â€” is the function the
        shared experts must equal. ``None`` marks an activation the operator
        cannot represent (GELU variants, swiglustep, ...), which always keeps
        the separate shared-expert forward.
        """
        moe_config = self.moe_config
        activation = getattr(moe_config, "activation", "silu")
        name = str(getattr(activation, "value", activation)).lower()
        clamp = moe_config.swiglu_limit if (moe_config.swiglu_limit or 0.0) > 0 else None
        if name == "situ":
            params = {"beta": 1.0 if moe_config.activation_situ_beta is None else moe_config.activation_situ_beta}
            if moe_config.activation_situ_linear_beta is not None:
                params["linear_beta"] = moe_config.activation_situ_linear_beta
            return ("situglu", params)
        if name in ("swigluoai", "swigluoai_uninterleave"):
            params = {
                "alpha": 1.0 if moe_config.swiglu_alpha is None else moe_config.swiglu_alpha,
                "beta": 0.0 if moe_config.swiglu_beta is None else moe_config.swiglu_beta,
            }
            if clamp is not None:
                params["clamp"] = clamp
            return ("swigluoai", params)
        if name == "silu":
            params = {"alpha": 1.0, "beta": 0.0}
            if clamp is not None:
                params["clamp"] = clamp
            return ("silu", params)
        return None

    def _shared_megamoe_activation_signature(self) -> tuple[str, dict[str, float]] | None:
        """Canonical ``(name, params)`` of the shared expert's activation module.

        ``None`` when the activation has no MegaMoe counterpart (GELU variants,
        unknown custom activations) or its standalone Ascend semantics cannot
        be reproduced by the operator's single global activation.
        """
        act_fn = self.layer.act_fn
        if isinstance(act_fn, SituAndMul):
            params = {"beta": act_fn.beta}
            if act_fn.linear_beta is not None:
                params["linear_beta"] = act_fn.linear_beta
            return ("situglu", params)
        if isinstance(act_fn, SiluAndMulWithClamp):
            params = {"alpha": getattr(act_fn, "alpha", 1.0), "beta": getattr(act_fn, "beta", 0.0)}
            limit = getattr(act_fn, "swiglu_limit", None)
            if limit is not None and limit > 0:
                params["clamp"] = limit
            return ("silu", params)
        if isinstance(act_fn, SiluAndMul):
            return ("silu", {"alpha": 1.0, "beta": 0.0})
        # vLLM's SwigluOAIAndMul hardcodes (up + 1); model-private look-alike
        # classes (e.g. MiniMaxM3SwiGLUOAI) carry alpha/beta/limit as attributes.
        if isinstance(act_fn, SwigluOAIAndMul) or (hasattr(act_fn, "alpha") and hasattr(act_fn, "limit")):
            params = {
                "alpha": act_fn.alpha,
                "beta": getattr(act_fn, "beta", 1.0),
            }
            limit = getattr(act_fn, "limit", None)
            if limit is not None and limit > 0:
                params["clamp"] = limit
            return ("swigluoai", params)
        return None

    def _wrap_linear_for_megamoe_fusion(
        self, linear: torch.nn.Module, slot: str, *, preserve_checkpoint: bool = False
    ) -> None:
        """Rebuild the shared weight right after its linear is processed.

        The wrapper is attached to the linear's own quant-method instance and
        ignores calls for other layers, so a shared quant-method instance
        stays safe.
        """
        quant_method = getattr(linear, "quant_method", None)
        original = getattr(quant_method, "process_weights_after_loading", None)
        if original is None:
            if preserve_checkpoint:
                return  # No linear post-load conversion to bypass.
            self._disable_megamoe_shared_fusion(
                f"shared linear {type(linear).__name__} has no process_weights_after_loading"
            )
            return

        @wraps(original)
        def wrapped_megamoe_collect(layer, *args, **kwargs):
            if layer is linear and preserve_checkpoint:
                return None
            result = original(layer, *args, **kwargs)
            if layer is linear:
                self._collect_megamoe_shared_weight(slot, linear)
            return result

        quant_method.process_weights_after_loading = wrapped_megamoe_collect  # type: ignore

    def _collect_megamoe_shared_weight(self, slot: str, linear: torch.nn.Module) -> None:
        """Collect one processed shared linear for MegaMoe.

        On A3, the shared W8A8 linear and MegaMoe both consume an (in, out)
        INT8 FRACTAL_NZ weight, so they can share its storage.

        On A5, MegaMoe expects (out, in) tensors while the processed linear
        buffer is (in, out) ND, so a transpose+contiguous materializes the correct ND
        layout; the per-group scale becomes (n, k//2, 2), matching the routed
        per-expert scale shape. Mixed-quantization models may quantize the
        shared expert differently from the routed experts (e.g. W8A8MXFP
        routed + W4A8MXFP shared), so the shared quant type is read off the
        shared linear's own quant method; the weight layout follows the shared
        weight dtype: MXFP8 stores one fp8 per element, packed MXFP4 (both the
        W4A4MXFP and W4A8MXFP shared experts) stores two fp4 per uint8 byte.
        Packed MXFP4 additionally applies the same format casts as the routed
        experts in the W4A4 MoE method: w1 stays FRACTAL_NZ and w2 is rebuilt
        as FRACTAL_NZ_C0_32 on an fp8 carrier, and the byte-stored E8M0 scales
        are viewed with their semantic dtype.
        """
        if self._megamoe_shared_fusion_disabled:
            return
        # The family is assigned by the gate that wraps these linears, so it is
        # set whenever collection can run. Assert that invariant instead of
        # letting a None fall through to one of the two layout branches.
        payload_family = self._megamoe_shared_payload_family
        if payload_family is None:
            self._disable_megamoe_shared_fusion(
                "the MegaMoe payload family was not resolved before the shared weight was collected"
            )
            return
        weight = linear.weight.data
        weight_dtype = weight.dtype
        is_int8 = weight_dtype == torch.int8
        self._megamoe_shared_weight_dtype = weight_dtype
        # The routed layer already fixed this machine's MegaMoe payload family:
        # A5 accepts the MXFP layouts only, arch22 (A2/A3) accepts the INT8 one.
        # A checkpoint that quantizes the shared expert into the other family
        # cannot be expressed by the operator, and publishing it would also
        # skip the standalone forward, so fall back before rebuilding anything.
        # Compare against "MXFP" rather than "INT8": an unrecognized family must
        # fall into the INT8 branch and be rejected there, not be treated as MXFP.
        is_mxfp_payload = payload_family == "MXFP"
        if weight_dtype in (torch.uint8, torch.float8_e4m3fn) and not is_mxfp_payload:
            self._disable_megamoe_shared_fusion(
                f"shared-expert weight dtype {weight_dtype} is an MXFP payload, but the "
                f"routed MegaMoe layer consumes the INT8 family",
            )
            return
        if is_int8 and is_mxfp_payload:
            self._disable_megamoe_shared_fusion(
                f"shared-expert weight dtype {weight_dtype} is an arch22 INT8 payload, but "
                f"the routed MegaMoe layer consumes the MXFP family",
            )
            return
        # The MXFP padding attributes describe block_128/block_32 shard
        # padding. INT8 weights keep the plain (in, out) shape, so skip the
        # block_128-based inference there; a stale hint would otherwise
        # spuriously disable the INT8 fusion.
        if not is_int8:
            padding = getattr(linear, "mxfp8_tp_padding", getattr(linear, "mxfp4_tp_padding", (0, 0)))
            if any(padding):
                self._disable_megamoe_shared_fusion(
                    f"padded shared-expert weights {padding} do not match the routed "
                    "intermediate size required by the MegaMoe layout"
                )
                return
        if weight_dtype == torch.uint8:
            # Packed MXFP4 shared expert: two logical K values per byte.
            packed_fp4 = True
        elif weight_dtype == torch.float8_e4m3fn:
            packed_fp4 = False
        elif weight_dtype == torch.int8:
            # A3 INT8 (A8W8 / A8W4) shared expert: one int8 per element.
            packed_fp4 = False
        else:
            self._disable_megamoe_shared_fusion(
                f"shared-expert weight dtype {weight_dtype} is not "
                "supported by MegaMoe fusion (expected MXFP8 fp8_e4m3fn, packed "
                "MXFP4 uint8, or INT8 int8); keeping the separate shared-expert forward."
            )
            return
        # Resolve the shared expert's own quant type. The packed weight bytes
        # alone cannot tell an A4 from an A8 shared activation, so prefer the
        # type declared by the shared linear's quant method (mixed-quantization
        # checkpoints rely on it: W4A8MXFP shared under W8A8MXFP routed runs the
        # shared GMM in A8W4-FP mode). Fall back to the weight-dtype heuristic
        # when the method declares nothing.
        shared_quant_type = getattr(getattr(linear, "quant_method", None), "quant_type", QuantType.NONE)
        if is_int8:
            # The A3 INT8 shared payload is validated for W8A8 only. A W4A8
            # shared linear materializes int32 packed weights and is rejected by
            # the dtype check above, so W4A8 declared on an int8 buffer does not
            # match: keep the separate shared forward.
            if shared_quant_type == QuantType.W4A8:
                self._disable_megamoe_shared_fusion(
                    "shared quant type W4A8 is not supported by the A3 INT8 shared payload (W8A8 only)"
                )
                return
            if shared_quant_type != QuantType.W8A8:
                # Undeclared: an int8 buffer with no quant type is the W8A8 path.
                shared_quant_type = QuantType.W8A8
        elif shared_quant_type in (QuantType.W4A4MXFP, QuantType.W4A8MXFP):
            if not packed_fp4:
                self._disable_megamoe_shared_fusion(
                    f"shared quant type {shared_quant_type} expects packed MXFP4 "
                    f"weights but the shared linear holds {weight_dtype}"
                )
                return
        elif shared_quant_type == QuantType.W8A8MXFP:
            if packed_fp4:
                self._disable_megamoe_shared_fusion(
                    "shared quant type W8A8MXFP expects MXFP8 weights but the shared linear holds packed MXFP4"
                )
                return
        else:
            shared_quant_type = QuantType.W4A4MXFP if packed_fp4 else QuantType.W8A8MXFP
        self._megamoe_shared_quant_type = shared_quant_type
        if packed_fp4:
            # Packed FP4 stores two logical K values per byte.
            expected_weight_shape = (
                (
                    2 * self.moe_config.intermediate_size_per_partition,
                    self.moe_config.hidden_dim // 2,
                )
                if slot == "w1"
                else (
                    self.moe_config.hidden_dim,
                    self.moe_config.intermediate_size_per_partition // 2,
                )
            )
        elif is_int8:
            # A3 INT8: the processed W8A8 own-linear weight already stores the
            # logical (in, out) orientation the MegaMoe INT8 GMM expects
            # (w1 (H, 2I), w2 (I, H)); never transpose it.
            expected_weight_shape = (
                (
                    self.moe_config.hidden_dim,
                    2 * self.moe_config.intermediate_size_per_partition,
                )
                if slot == "w1"
                else (
                    self.moe_config.intermediate_size_per_partition,
                    self.moe_config.hidden_dim,
                )
            )
        else:
            expected_weight_shape = (
                (
                    2 * self.moe_config.intermediate_size_per_partition,
                    self.moe_config.hidden_dim,
                )
                if slot == "w1"
                else (
                    self.moe_config.hidden_dim,
                    self.moe_config.intermediate_size_per_partition,
                )
            )
        try:
            if not is_int8:
                # Aclnn-only firmware requires ND for contiguous materialization.
                weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_ND)
                # A5 MXFP descriptors are (out, in); flip them to (in, out). A3
                # INT8 weights are already (in, out) and must never be transposed
                # (the operator requires shared_weight2 = (I, H)).
                weight = weight.transpose(0, 1).contiguous()
                # MXFP scales follow the transposed weight; the INT8 scale is
                # rebuilt from the flattened per-channel buffer further down.
                raw_scale = linear.weight_scale.data
                if raw_scale.dim() == 1:
                    scale = raw_scale.reshape(-1, 1).contiguous()
                else:
                    scale = raw_scale.transpose(0, 1).contiguous()
        finally:
            torch.npu.config.allow_internal_format = True
        if tuple(weight.shape) != expected_weight_shape:
            self._disable_megamoe_shared_fusion(
                f"shared-expert weight shape {tuple(weight.shape)} does not match the "
                f"routed expert layout {expected_weight_shape}"
            )
            return
        if packed_fp4:
            # Mirror the routed-expert weight rebuild: gate/up (w1) is cast to
            # FRACTAL_NZ directly, down (w2) goes through the packed-FP4 â†’
            # fp8-carrier FRACTAL_NZ_C0_32 conversion.
            if slot == "w1":
                weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
            else:
                weight = torch_npu.npu_format_cast(
                    weight,
                    ACL_FORMAT_FRACTAL_NZ,
                    customize_dtype=torch.float8_e4m3fn,
                    input_dtype=torch_npu.float4_e2m1fn_x2,
                )
        # Checkpoint E8M0 scales are stored as bytes; the MegaMoe A5 input
        # check requires their semantic dtype for routed and shared experts
        # alike (the storage is unchanged, only the dtype is reinterpreted).
        if is_int8:
            # A3 INT8 shared GMM: feed exactly the routed-expert contract -- a
            # per-expert list of 2-D int8 weights in the (in, out) FRACTAL_NZ
            # layout plus a 1-D per-output-channel scale whose fp32 bits are
            # packed in an int64 (mega_moe_arch22.h: ScaleType =
            # GemmType<uint64_t, VectorLayout>). The int64 container matches the
            # routed fused scale lists (scale_from_float_to_int64), because a
            # bf16/fp32 scale would be silently misread.
            # Already-NZ weights are returned unchanged, sharing the linear's storage.
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
            base_scale = linear.weight_scale.data
            scale = base_scale.reshape(-1).to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
            # The arch22 epilogue reads one scale per output channel. A
            # per-group W8A8 checkpoint would flatten to out * groups values and
            # be silently misread, so reject anything but the exact length.
            expected_scale_len = (
                2 * self.moe_config.intermediate_size_per_partition if slot == "w1" else self.moe_config.hidden_dim
            )
            if scale.numel() != expected_scale_len:
                self._disable_megamoe_shared_fusion(
                    f"shared-expert scale length {scale.numel()} does not match the "
                    f"per-output-channel contract {expected_scale_len}"
                )
                return
            logger.info_once(
                "A3 MegaMoe INT8 shared payload: orientation=(in,out) "
                "weight=%s dtype=%s format=FRACTAL_NZ scale=%s dtype=uint64",
                tuple(weight.shape),
                weight.dtype,
                tuple(scale.shape),
            )
        else:
            scale = scale.view(torch.float8_e8m0fnu)
        self._megamoe_shared_parts[slot] = weight
        self._megamoe_shared_parts[slot + "_scale"] = scale
        self._publish_megamoe_shared_fusion()

    def megamoe_shared_fusion(self) -> MegamoeSharedExpertFusion:
        """Payload the routed layer needs to run the shared expert in MegaMoe.

        Returned once, right after construction, so ``AscendMoERunner`` can
        install it explicitly on the routed-expert layer. Weight loading runs
        later, hence the returned object is live: this class fills its fields
        as the shared linears are rebuilt, and consumers treat ``weights is
        None`` as "fusion inactive".
        """
        return self._megamoe_shared_fusion

    def _publish_megamoe_shared_fusion(self) -> None:
        """Fill the live payload once both shared linears are rebuilt.

        Re-publishing keeps RL weight reloads pointing at the fresh tensors.
        """
        if self._megamoe_shared_fusion_disabled:
            return
        needed = ("w1", "w2", "w1_scale", "w2_scale")
        if not all(name in self._megamoe_shared_parts for name in needed):
            return
        weights = MegamoeSharedWeights(
            w1=[self._megamoe_shared_parts["w1"]],
            w2=[self._megamoe_shared_parts["w2"]],
            w1_scale=[self._megamoe_shared_parts["w1_scale"]],
            w2_scale=[self._megamoe_shared_parts["w2_scale"]],
        )
        # Record the shared expert's own quant settings so the operator call
        # can declare them explicitly. The routed and shared experts may
        # differ (W4A4C8: MXFP4 routed + MXFP8 shared; W8A8 routed +
        # W4A8MXFP shared): the shared GMM then runs in A4W4-FP / A8W4-FP /
        # A8W8-FP mode against the routed experts' mode. Mixed quantization
        # is only supported on the operator's MTE topology (topo_type=0);
        # Layered topologies reject the mixed descriptors at call time.
        # Values are the ACL dtype ints the MegaMoe wrapper accepts, matching
        # _get_cann_mega_moe_quant_settings.
        shared_quant_type = self._megamoe_shared_quant_type
        _, shared_quant_out_dtype, shared_weight_type = moe_utils._get_cann_mega_moe_quant_settings(shared_quant_type)
        fusion = self._megamoe_shared_fusion
        fusion.weights = weights
        fusion.quant_out_dtype = shared_quant_out_dtype
        fusion.weight_type = shared_weight_type
        if not self.megamoe_shared_weights_ready:
            self.megamoe_shared_weights_ready = True
            logger.info_once(
                "Fused the shared expert into the MegaMoe operator (%s payload, "
                "enable_fused_mc2=3, shared quant type %s, shared weight dtype %s).",
                self._megamoe_shared_payload_family,
                self._megamoe_shared_quant_type,
                self._megamoe_shared_weight_dtype,
            )
        self._release_megamoe_redundant_shared_linear_weights()

    def _release_megamoe_redundant_shared_linear_weights(self) -> None:
        """Release standalone A5 shared linear weights once fused into MegaMoe."""
        if self._megamoe_shared_weights_disposed or self.multistream_overlap:
            return
        vllm_config = get_current_vllm_config()
        if (
            not use_cann_megamoe(vllm_config)
            or not get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP)
            or getattr(vllm_config.model_config, "runner_type", None) != "generate"
            or is_rl_weight_update_enabled(vllm_config)
        ):
            return

        protected_storages = {
            t.untyped_storage().data_ptr()
            for t in self._megamoe_shared_parts.values()
            if isinstance(t, torch.Tensor) and t.numel() > 0
        }
        released_any = False
        for linear in (self.layer.gate_up_proj, self.layer.down_proj):
            for attr_name, remove_attr in (
                ("weight", False),
                ("weight_scale", False),
                ("_mxfp8_weight_buf", True),
                ("_mxfp8_scale_buf", True),
            ):
                tensor = getattr(linear, attr_name, None)
                if not isinstance(tensor, torch.Tensor):
                    continue
                if tensor.numel() > 0 and tensor.untyped_storage().data_ptr() in protected_storages:
                    continue
                if tensor.numel() > 0:
                    dispose_tensor(tensor)
                    released_any = True
                if remove_attr:
                    delattr(linear, attr_name)
        if released_any:
            self._megamoe_shared_weights_disposed = True
            torch.npu.empty_cache()
            logger.info_once("Released redundant shared-expert linear weights after MegaMoe fusion.")

    def _disable_megamoe_shared_fusion(self, reason: str) -> None:
        if not self._megamoe_shared_fusion_disabled:
            logger.info_once(
                "Disabling MegaMoe shared-expert fusion: %s; keeping the separate shared-expert forward.",
                reason,
            )
        self._megamoe_shared_fusion_disabled = True
        self._megamoe_shared_parts.clear()
        self._megamoe_shared_fusion.weights = None

    @property
    def _force_lora_linear_path(self) -> bool:
        """Keep wrapped shared-expert linears on ``LINEAR_WRAPPER`` for base/LoRA numeric parity."""
        return has_wrapped_shared_expert_lora(getattr(self, "layer", None))

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context

    def validate_consistency(self):
        """Validate that split shared expert computation matches integrated computation."""
        test_input = (
            torch.rand(
                10,
                self.shared_expert_input_size,
                device="npu",
                dtype=self.in_dtype,
            )
            * 2
            - 1
        )  # Random input for testing, scoped to [-1, 1]

        integrated_out = self.layer(test_input)
        part1_out = self.part1(test_input)
        if self._select_mlp_path() is SharedExpertMLPPath.W8A8_MXFP_LINEAR:
            down_input = self._prepare_w8a8_mxfp_down_input(part1_out)
        else:
            down_input = self.apply_activation(part1_out)
        split_out = self.part2(test_input, down_input)

        if not torch.allclose(integrated_out, split_out):
            # On 310P, split-K rounding can shift the FP16 gate by one ULP before sigmoid.
            if (
                self.in_dtype == torch.float16
                and integrated_out.dtype == split_out.dtype == torch.float16
                and getattr(self.layer, "expert_gate", None) is not None
                and get_current_hardware_profile().supports(HardwareCapability.FUSED_MOE_COMPATIBILITY)
                and torch.allclose(integrated_out, split_out, rtol=1e-3, atol=8e-6)
            ):
                logger.warning_once(
                    "310P FP16 shared expert validation passed only with relaxed tolerances (rtol=1e-3, atol=8e-6)."
                )
                return
            diff = (integrated_out - split_out).abs()
            logger.error(
                "[fused_moe/layer] Shared expert split computation validation failed."
                " The split-path computation does not match the integrated-path result."
                " max_abs_diff=%s, integrated_sum=%s, integrated_norm=%s,"
                " split_sum=%s, split_norm=%s, hidden_size=%s, dtype=%s.",
                diff.max().item(),
                integrated_out.sum().item(),
                integrated_out.norm().item(),
                split_out.sum().item(),
                split_out.norm().item(),
                self.shared_expert_input_size,
                self.in_dtype,
            )
            raise ValueError("FusedMoE shared experts split computation does not match the integrated computation.")
        logger.info_once(
            "[fused_moe/layer] Shared expert split computation validation passed."
            " Integrated and split-path results are consistent."
        )

    def part1(
        self,
        hidden_states: LinearInput,
    ):
        shared_gate_up, _ = self.layer.gate_up_proj(hidden_states)  # type: ignore
        return shared_gate_up

    def apply_activation(self, shared_gate_up: torch.Tensor):
        return self.layer.act_fn(shared_gate_up)  # type: ignore

    def part2(
        self,
        hidden_states: torch.Tensor,
        down_input: LinearInput,
        routed_output: PendingRoutedOutput | None = None,
    ):
        shared_out, _ = self.layer.down_proj(down_input)  # type: ignore
        return self._apply_output_gate(
            hidden_states, shared_out, **({"routed_output": routed_output} if routed_output is not None else {})
        )

    def _apply_output_gate(
        self, hidden_states: torch.Tensor, shared_out: torch.Tensor, routed_output: PendingRoutedOutput | None = None
    ) -> torch.Tensor:
        # Qwen3-Next specific gating mechanism
        if hasattr(self.layer, "expert_gate") and self.layer.expert_gate is not None:
            gate_out, _ = self.layer.expert_gate(hidden_states)  # type: ignore
            if routed_output is not None:
                # Lazy loading avoids initializing Triton for models without
                # gated shared experts. The runner has checked reductions.
                from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add

                routed_tensor, ready = routed_output
                # Only the tail reads routed output. Keep activation, Down
                # and gate projection overlapped with routed execution.
                torch.npu.current_stream().wait_event(ready)
                if self.parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
                    row_offset = self.moe_config.tp_group.rank_in_group * shared_out.shape[0]
                    return shared_expert_gate_add(shared_out, gate_out, routed_tensor, row_offset)
                return shared_expert_gate_add(shared_out, gate_out, routed_tensor)
            shared_out = F.sigmoid(gate_out) * shared_out
        return shared_out

    def parallel_mode(self) -> SharedExpertParallelMode:
        """Resolve the effective activation/weight layout for this forward."""
        if getattr(self, "finegrained_tp_group", None) is not None:
            return SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
        # EP rewrites FusedMoEParallelConfig.tp_size to 1 because each routed
        # expert is local. Shared-expert linears still span the physical TP
        # group, so their layout must be derived from that group instead.
        tp_size = self.moe_config.tp_group.world_size
        if tp_size <= 1:
            return SharedExpertParallelMode.TENSOR_PARALLEL

        if self.weights_replicated:
            if getattr(self, "_force_lora_linear_path", False):
                raise NotImplementedError(
                    "Ascend shared-expert LoRA does not yet support enable_shared_expert_dp=true. "
                    "Disable enable_shared_expert_dp or exclude shared-expert projections from --lora-target-modules."
                )
            if self.moe_config.is_sequence_parallel:
                # SP has already sharded the token dimension before entering the
                # runner. Replicated weights (SP+DP) compute directly on the shard.
                return SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP
            return SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
        if self.moe_config.is_sequence_parallel:
            # TP-sharded weights (SP-only) gather the shard first and
            # reduce-scatter the output back.
            return SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY
        return SharedExpertParallelMode.TENSOR_PARALLEL

    def _prepare_local_dp_input(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        original_num_tokens = hidden_states.shape[0]
        # See parallel_mode(): moe_config.tp_size describes routed experts in
        # EP, while this token split follows the shared-expert TP group.
        tp_group = self.moe_config.tp_group
        tp_size = tp_group.world_size
        pad_size = (tp_size - original_num_tokens % tp_size) % tp_size
        if pad_size > 0:
            hidden_states = _pad_tokens_with_cat(hidden_states, original_num_tokens + pad_size)
        hidden_states = torch.tensor_split(
            hidden_states,
            tp_size,
            dim=0,
        )[tp_group.rank_in_group]
        return hidden_states, (original_num_tokens, pad_size)

    def _finalize_local_dp_output(
        self,
        shared_out: torch.Tensor,
        metadata: tuple[int, int],
    ) -> torch.Tensor:
        original_num_tokens, pad_size = metadata
        shared_out = self.moe_config.tp_group.all_gather(shared_out, dim=0)
        if pad_size > 0:
            shared_out = shared_out[:original_num_tokens]
        return shared_out

    def _gather_sp_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Gather SP-sharded activations to the full sequence via TP all-gather + unpad.

        SP shards the token dimension across the TP group as [ceil(T/TP), H]
        per rank (``sequence_parallel_chunk`` pads T to a multiple of TP).
        TP-sharded shared-expert weights need the full activations, so
        all-gather the shards back to [T_padded, H] and drop the padding rows.
        """
        finegrained_tp_group = getattr(self, "finegrained_tp_group", None)
        if finegrained_tp_group is not None:
            # These are different DP requests, not SP slices of num_tokens.
            return finegrained_tp_group.all_gather(hidden_states, dim=0)
        gathered = tensor_model_parallel_all_gather(hidden_states, dim=0)
        return gathered[: _EXTRA_CTX.num_tokens]

    def _pad_and_reduce_scatter(self, shared_out: torch.Tensor) -> torch.Tensor:
        """Pad the full output to a TP multiple, then reduce-scatter to the SP shard.

        Called on exit of the SP-only path (TP-sharded weights) to convert the
        full [T, H] output back to this rank's SP shard [ceil(T/TP), H]. The
        reduce-scatter also sums the TP-partial down-projection results
        (down_proj is built with reduce_results=False), replacing the usual
        TP all-reduce.
        """
        finegrained_tp_group = getattr(self, "finegrained_tp_group", None)
        if finegrained_tp_group is not None:
            return finegrained_tp_group.reduce_scatter(shared_out, dim=0)
        tp_size = self.moe_config.tp_group.world_size
        original_num_tokens = shared_out.shape[0]
        pad_size = (tp_size - original_num_tokens % tp_size) % tp_size
        if pad_size > 0:
            shared_out = pad_rows(shared_out, pad_size)
        return tensor_model_parallel_reduce_scatter(shared_out, dim=0)

    def prepare_input_async(
        self,
        hidden_states: torch.Tensor,
        *,
        input_ready: torch.npu.Event | None = None,
    ) -> PreparedSharedExpertInput:
        """Start the SP-only input all-gather on the shared-expert stream.

        The caller must wait for ``ready_event`` before enqueueing routed-path
        collectives.  This method is intended to overlap the gather only with
        a routed input transform such as Kimi-K3's latent projection.
        """
        if not (
            self.multistream_overlap
            and self.parallel_mode()
            in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL)
        ):
            return PreparedSharedExpertInput(hidden_states=hidden_states)

        if input_ready is None:
            input_ready = torch.npu.current_stream().record_event()
        with npu_stream_switch(shared_experts_calculation_stream(), enabled=True):
            torch.npu.current_stream().wait_event(input_ready)
            # Keep TP padding across the custom-op boundary; the shared MLP
            # trims it before computation.
            if self.parallel_mode() is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL:
                hidden_states = self._gather_sp_input(hidden_states)
            else:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, dim=0)
            all_gather_done = torch.npu.current_stream().record_event()
        return PreparedSharedExpertInput(
            hidden_states=hidden_states,
            is_gathered=True,
            ready_event=all_gather_done,
        )

    def prepare_input_before_routed(
        self,
        hidden_states: torch.Tensor,
    ) -> PreparedSharedExpertInput:
        """Prepare SP-only input on the calling stream before routed MoE.

        The TP all-gather deliberately stays on the default/routed stream.
        Running it on the shared-expert stream while routed EP collectives run
        on the default stream can deadlock HCCL when ranks make different
        progress across the two process groups.
        """
        if not (
            self.multistream_overlap
            and self.parallel_mode()
            in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL)
        ):
            return PreparedSharedExpertInput(hidden_states=hidden_states)

        # Keep TP padding across the custom-op boundary; the shared MLP trims
        # it before computation. The caller records shared_input_ready after
        # this returns, handing the gathered tensor to the auxiliary stream.
        hidden_states = (
            self._gather_sp_input(hidden_states)
            if self.parallel_mode() is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
            else tensor_model_parallel_all_gather(hidden_states, dim=0)
        )
        return PreparedSharedExpertInput(
            hidden_states=hidden_states,
            is_gathered=True,
        )

    def _wait_for_milestone(
        self,
        event: torch.npu.Event | None,
        name: str,
    ) -> None:
        """Wait for a required routed milestone when multistream is enabled."""
        if not self.multistream_overlap:
            return
        if event is None:
            raise RuntimeError(f"Missing {name} event while shared-expert multistream is enabled.")
        torch.npu.current_stream().wait_event(event)

    def _wait_for_routed_stage(
        self,
        milestones: RoutedMoEMilestones,
        event: torch.npu.Event | None,
        name: str,
    ) -> None:
        """Wait when the routed implementation exposes stage boundaries.

        Fused routed implementations such as FusedMC2 execute their stages in
        one operator and therefore cannot provide intermediate events. Shared
        experts remain independent and run as one concurrent auxiliary-stream
        workload in that case.
        """
        if milestones.has_fine_grained_stage_events:
            self._wait_for_milestone(event, name)

    def _prepare_execution_input(
        self,
        prepared_input: PreparedSharedExpertInput,
        milestones: RoutedMoEMilestones,
        mode: SharedExpertParallelMode,
    ) -> tuple[torch.Tensor, tuple[int, int] | None]:
        self._wait_for_milestone(
            milestones.shared_input_ready,
            "shared_input_ready",
        )
        hidden_states = prepared_input.hidden_states
        local_dp_metadata = None
        if mode is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
            # Full activations + replicated weights: shard tokens locally,
            # run the MLP, then gather its complete output.
            hidden_states, local_dp_metadata = self._prepare_local_dp_input(hidden_states)
        elif (
            mode
            in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL)
            and not prepared_input.is_gathered
        ):
            # TP-sharded weights require full activations. Multistream starts
            # this gather before the routed path; the serial path does it here.
            hidden_states = self._gather_sp_input(hidden_states)
        elif mode is SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY:
            # An early gather keeps padding across the custom-op boundary so
            # tracing sees the explicit gathered dependency. The MLP consumes
            # only the original tokens.
            hidden_states = hidden_states[: _EXTRA_CTX.num_tokens]
        return hidden_states, local_dp_metadata

    def prepare_for_router_overlap(
        self,
        prepared_input: PreparedSharedExpertInput,
        shared_input_ready: torch.npu.Event,
    ) -> PreparedSharedExpertExecution | None:
        """Queue Gate-Up input preparation before the router matmul.

        Recording an event before the router is insufficient by itself: if the
        auxiliary-stream work is submitted only after routed MoE, device-side
        execution still starts late. This method is called immediately after
        ``shared_input_ready`` is recorded, so Vector/AIV activation
        preparation can run concurrently with the Cube-heavy router matmul.

        Unsupported wrappers return the unmodified tensor as ``gate_up_input``;
        their complete registered linear is still ordered after
        ``router_output_ready`` and is submitted before routed TopK/dispatch.
        """
        if not self.multistream_overlap:
            return None

        mode = self.parallel_mode()
        milestones = RoutedMoEMilestones(shared_input_ready=shared_input_ready)
        with npu_stream_switch(shared_experts_calculation_stream(), enabled=True):
            hidden_states, local_dp_metadata = self._prepare_execution_input(
                prepared_input,
                milestones,
                mode,
            )
            gate_up_input = self._prepare_gate_up_input(hidden_states)
        return PreparedSharedExpertExecution(
            hidden_states=hidden_states,
            gate_up_input=gate_up_input,
            local_dp_metadata=local_dp_metadata,
        )

    def _prepare_gate_up_input(self, hidden_states: torch.Tensor) -> LinearInput:
        """Prepare the selected Gate-Up path without running its matmul."""
        path = self._select_mlp_path()
        if path is SharedExpertMLPPath.A8_INT_FUSED:
            return torch_npu.npu_dynamic_quant(hidden_states)
        if path is SharedExpertMLPPath.A8_MXFP_FUSED:
            return torch_npu.npu_dynamic_mx_quant(
                hidden_states,
                dst_type=torch.float8_e4m3fn,
            )
        return self._prepare_linear_input_for_overlap(self.layer.gate_up_proj, hidden_states)

    def _prepare_linear_input_for_overlap(
        self,
        layer: torch.nn.Module,
        hidden_states: LinearInput,
    ) -> LinearInput:
        """Run scheme-owned Vector/AIV preparation before a stage barrier."""
        if (
            not self.multistream_overlap
            or has_lora(self.lora_context)
            or getattr(self, "_force_lora_linear_path", False)
            or getattr(layer, "requires_unquantized_input", False)
        ):
            return hidden_states
        if not isinstance(hidden_states, torch.Tensor):
            # Activation may have already quantized the Down input and scale.
            return hidden_states

        linear_method = getattr(layer, "quant_method", None)
        quant_scheme = getattr(linear_method, "quant_method", linear_method)
        prepare_input = getattr(quant_scheme, "prepare_input_for_overlap", None)
        if prepare_input is None:
            return hidden_states

        prepared_input = prepare_input(layer, hidden_states)
        return hidden_states if prepared_input is None else prepared_input

    def enqueue_gate_up_after_router(
        self,
        prepared_execution: PreparedSharedExpertExecution,
        router_output_ready: torch.npu.Event | None,
    ) -> SubmittedSharedExpertGateUp:
        """Submit Gate-Up before routed TopK/dispatch are enqueued.

        Gate-Up remains ordered after the router through ``router_output_ready``
        but is placed on the auxiliary stream immediately, allowing its Cube
        work to cover routed TopK and dispatch instead of missing that window
        because of host-side submission order.
        """
        path = self._select_mlp_path()
        gate_up_input_scale = None
        with npu_stream_switch(shared_experts_calculation_stream(), enabled=self.multistream_overlap):
            self._wait_for_milestone(router_output_ready, "router_output_ready")
            if path is SharedExpertMLPPath.A8_INT_FUSED:
                # W8A8/W4A8: INT8 activations with INT8 or INT4 weights.
                assert isinstance(prepared_execution.gate_up_input, tuple)
                quantized_x, gate_up_input_scale = prepared_execution.gate_up_input
                gate_up = torch_npu.npu_quant_matmul(
                    quantized_x,
                    self.layer.gate_up_proj.weight,
                    self.layer.gate_up_proj.weight_scale,
                    pertoken_scale=None,
                    bias=None,
                    output_dtype=torch.int32,
                )
            elif path is SharedExpertMLPPath.A8_MXFP_FUSED:
                # W4A8MXFP only: MXFP8 activations with MXFP4 weights.
                # W8A8MXFP remains on the registered linear-wrapper path.
                assert isinstance(prepared_execution.gate_up_input, tuple)
                quantized_x, pertoken_scale = prepared_execution.gate_up_input
                gate_up = self.layer.gate_up_proj((quantized_x, pertoken_scale))[0]
            else:
                gate_up = self.part1(prepared_execution.gate_up_input)

        return SubmittedSharedExpertGateUp(
            hidden_states=prepared_execution.hidden_states,
            gate_up=gate_up,
            gate_up_input_scale=gate_up_input_scale,
            local_dp_metadata=prepared_execution.local_dp_metadata,
            path=path,
        )

    def _run_a8_int_mlp(
        self,
        submitted_gate_up: SubmittedSharedExpertGateUp,
        milestones: RoutedMoEMilestones,
    ) -> torch.Tensor:
        """Finish the fused W8A8/W4A8 INT-activation shared MLP.

        Both quantization modes use INT8 activations. W8A8 supplies INT8
        weights, while W4A8 supplies INT4 weights. Gate-Up has already been
        submitted before routed TopK/dispatch; this stage performs fused
        activation/requantization and the Down projection.
        """
        pertoken_scale = submitted_gate_up.gate_up_input_scale
        assert pertoken_scale is not None
        self._wait_for_routed_stage(
            milestones,
            milestones.shared_activation_overlap_start,
            "shared_activation_overlap_start",
        )
        if self.situ_activation is not None:
            quantized_x, swiglu_out_scale = torch.ops._C_ascend.dequant_situ_quant(
                x=submitted_gate_up.gate_up,
                weight_scale=self.layer.gate_up_proj.weight_scale_fp32,
                activation_scale=pertoken_scale,
                bias=None,
                quant_scale=None,
                quant_offset=None,
                group_index=None,
                beta=self.situ_activation.beta,
                linear_beta=self.situ_activation.linear_beta or 0.0,
                activate_left=True,
                quant_mode="dynamic",
            )
        else:
            mode, limit = getattr(self, "_online_int8_swiglu", (1, self.swiglu_limit))
            quantized_x, swiglu_out_scale = torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=submitted_gate_up.gate_up,
                weight_scale=self.layer.gate_up_proj.weight_scale_fp32,
                activation_scale=pertoken_scale,
                bias=None,
                quant_scale=None,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=1,
                swiglu_mode=mode,
                clamp_limit=limit,
                **(
                    {}
                    if not get_current_hardware_profile().supports(HardwareCapability.FUSED_SWIGLU_TUNING_ARGS)
                    else {"glu_alpha": self.swiglu_alpha, "glu_bias": self.swiglu_beta}
                ),
            )
        self._wait_for_routed_stage(
            milestones,
            milestones.routed_combine_start,
            "routed_combine_start",
        )
        shared_out = torch_npu.npu_quant_matmul(
            quantized_x,
            self.layer.down_proj.weight,
            self.layer.down_proj.weight_scale,
            pertoken_scale=swiglu_out_scale,
            bias=None,
            output_dtype=submitted_gate_up.hidden_states.dtype,
        )
        return self._apply_output_gate(
            submitted_gate_up.hidden_states,
            shared_out,
            **(
                {"routed_output": submitted_gate_up.routed_output}
                if submitted_gate_up.routed_output is not None
                else {}
            ),
        )

    def _run_a8_mxfp_mlp(
        self,
        submitted_gate_up: SubmittedSharedExpertGateUp,
        milestones: RoutedMoEMilestones,
    ) -> torch.Tensor:
        """Finish the fused W4A8MXFP shared MLP.

        This path means MXFP4 weights with MXFP8 activations. W8A8MXFP does
        not enter here; it keeps the registered linear wrapper so its scheme-
        owned padding, scale algorithm, and output dtype remain intact.
        Gate-Up has already been submitted before routed TopK/dispatch.
        """
        self._wait_for_routed_stage(
            milestones,
            milestones.shared_activation_overlap_start,
            "shared_activation_overlap_start",
        )
        if self.situ_activation is not None:
            from cann_ops_nn import situ_mx_quant

            quantized_x, swiglu_out_scale = situ_mx_quant(
                x=submitted_gate_up.gate_up,
                beta=self.situ_activation.beta,
                linear_beta=self.situ_activation.linear_beta or 0.0,
                activate_left=True,
                dst_type=SITU_MX_DST_TYPE_E4M3FN,
            )
        else:
            quantized_x, swiglu_out_scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
                submitted_gate_up.gate_up,
                topk_weight=None,
                group_index=None,
                dst_type=torch.float8_e4m3fn,
                quant_mode=2,
                clamp_value=self.swiglu_limit,
            )
        self._wait_for_routed_stage(
            milestones,
            milestones.routed_combine_start,
            "routed_combine_start",
        )
        return self.part2(
            submitted_gate_up.hidden_states,
            (quantized_x, swiglu_out_scale),
            **(
                {"routed_output": submitted_gate_up.routed_output}
                if submitted_gate_up.routed_output is not None
                else {}
            ),
        )

    def _block_fp8_down_mx_scheme(self):
        if not self.enable_block_fp8_swiglu_mx:
            return None
        # FP8 block quantization imports the MoE implementation.
        from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod

        scheme = getattr(getattr(self.layer.down_proj, "quant_method", None), "quant_method", None)
        return scheme.mxfp8_method if type(scheme) is AscendFp8BlockLinearMethod and scheme.use_mxfp8 else None

    def _can_fuse_w8a8_mxfp_activation(self, gate_up: torch.Tensor) -> bool:
        # Use the shared linears' recipe and include the opted-in block-FP8 path.
        if self._select_mlp_path() is not SharedExpertMLPPath.W8A8_MXFP_LINEAR:
            return False

        down_proj = self.layer.down_proj
        if getattr(down_proj, "requires_unquantized_input", False):
            return False
        block_mx = self._block_fp8_down_mx_scheme()
        if block_mx is None and can_fuse_clipped_swiglu_mxfp8(
            gate_up, self.layer.act_fn, down_proj, self.layer.gate_up_proj
        ):
            return True

        # Lazy import: the quantization module imports routed/shared MoE code.
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

        scheme = getattr(getattr(down_proj, "quant_method", None), "quant_method", None)
        if block_mx is not None:
            if (
                gate_up.ndim != 2
                or not 0 < gate_up.shape[0] <= BLOCK_FP8_SWIGLU_MX_MAX_TOKENS
                or not hasattr(torch_npu, "npu_swiglu_mx_quant")
            ):
                return False
            scheme = block_mx
        # Prepared input bypasses the scheme's input padding and quantization.
        # Limit fusion to the existing kernel's BF16/default-MX contract.
        return (
            type(scheme) is AscendW8A8MXFP8DynamicLinearMethod
            and type(self.layer.act_fn) is AscendSiluAndMul
            and self.swiglu_limit == 0.0
            and scheme.dynamic_mx_quant_scale_alg == 0
            and scheme.group_size == MXFP8_ACTIVATION_GROUP_SIZE
            and not any(getattr(down_proj, "mxfp8_tp_padding", (0, 0)))
            and getattr(down_proj, "input_is_parallel", False)
            and gate_up.dtype == torch.bfloat16
            and gate_up.ndim == 2
            and gate_up.shape[-1] > 0
            and gate_up.shape[-1] % SWIGLU_MX_INPUT_ALIGNMENT == 0
            and (block_mx is not None or hasattr(torch.ops._C_ascend, "npu_swiglu_group_quant"))
        )

    def _prepare_w8a8_mxfp_down_input(self, gate_up: torch.Tensor) -> LinearInput:
        """Try fused SwiGLU/MX quant, otherwise use the scheme's preparation."""
        if self._can_fuse_w8a8_mxfp_activation(gate_up):
            block_mx = self._block_fp8_down_mx_scheme()
            if block_mx is not None:
                quantized_x, scale = torch_npu.npu_swiglu_mx_quant(
                    gate_up,
                    activate_left=True,
                    swiglu_mode=0,
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=block_mx.dynamic_mx_quant_scale_alg,
                )
                logger.info_once("Block-FP8 shared expert SwiGLU MX fusion active")
                return PreparedLinearInput(quantized_x, scale, gate_up.dtype)
            act_fn = getattr(self.layer, "act_fn", None)
            if act_fn is not None and isinstance(act_fn, AscendSiluAndMulWithClamp):
                return prepare_clipped_swiglu_mxfp8_input(gate_up, act_fn, self.layer.down_proj)
            quantized_x, scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
                gate_up,
                topk_weight=None,
                group_index=None,
                dst_type=torch.float8_e4m3fn,
                quant_mode=SWIGLU_MX_QUANT_MODE,
                clamp_value=0.0,
            )
            return PreparedLinearInput(quantized_x, scale, gate_up.dtype)

        shared_act = self.apply_activation(gate_up)
        return self._prepare_linear_input_for_overlap(self.layer.down_proj, shared_act)

    def _finish_linear_wrapped_mlp(
        self,
        submitted_gate_up: SubmittedSharedExpertGateUp,
        milestones: RoutedMoEMilestones,
    ) -> torch.Tensor:
        self._wait_for_routed_stage(
            milestones,
            milestones.shared_activation_overlap_start,
            "shared_activation_overlap_start",
        )
        # All staged backends place activation/quantization alongside routed
        # GMM2. The Down matmul remains behind combine.
        if submitted_gate_up.path is SharedExpertMLPPath.W8A8_MXFP_LINEAR:
            down_input = self._prepare_w8a8_mxfp_down_input(submitted_gate_up.gate_up)
        else:
            shared_act = self.apply_activation(submitted_gate_up.gate_up)
            down_input = self._prepare_linear_input_for_overlap(self.layer.down_proj, shared_act)
        self._wait_for_routed_stage(
            milestones,
            milestones.routed_combine_start,
            "routed_combine_start",
        )
        return self.part2(
            submitted_gate_up.hidden_states,
            down_input,
            **(
                {"routed_output": submitted_gate_up.routed_output}
                if submitted_gate_up.routed_output is not None
                else {}
            ),
        )

    def _finish_shared_mlp(
        self,
        submitted_gate_up: SubmittedSharedExpertGateUp,
        milestones: RoutedMoEMilestones,
    ) -> torch.Tensor:
        if submitted_gate_up.path is SharedExpertMLPPath.A8_INT_FUSED:
            return self._run_a8_int_mlp(submitted_gate_up, milestones)
        if submitted_gate_up.path is SharedExpertMLPPath.A8_MXFP_FUSED:
            return self._run_a8_mxfp_mlp(submitted_gate_up, milestones)
        return self._finish_linear_wrapped_mlp(submitted_gate_up, milestones)

    def _supports_a8_int_fused_activation(self) -> bool:
        if self._a8_int_fused_activation_supported is not None:
            return self._a8_int_fused_activation_supported

        # SiTU uses dequant_situ_quant and does not require SwiGLU width alignment.
        if getattr(self, "situ_activation", None) is not None:
            self._a8_int_fused_activation_supported = True
            return True

        gate_up_proj = self.layer.gate_up_proj
        width = getattr(gate_up_proj, "output_size_per_partition", None)
        if width is None:
            partition_sizes = getattr(gate_up_proj, "output_partition_sizes", None)
            if (
                isinstance(partition_sizes, (list, tuple))
                and partition_sizes
                and all(isinstance(size, int) and not isinstance(size, bool) and size > 0 for size in partition_sizes)
            ):
                width = sum(partition_sizes)
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            logger.info_once(
                "Could not determine a valid local gate_up output width for shared expert; "
                "falling back to LINEAR_WRAPPER."
            )
            return False

        supported = width >= DEQUANT_SWIGLU_QUANT_DSK_MIN_WIDTH and width % DEQUANT_SWIGLU_QUANT_DSK_ALIGNMENT == 0
        if not supported:
            logger.info_once(
                "Shared-expert gate_up output width %d does not satisfy fused "
                "dequant_swiglu_quant requirements (>= %d and divisible by %d); "
                "falling back to LINEAR_WRAPPER.",
                width,
                DEQUANT_SWIGLU_QUANT_DSK_MIN_WIDTH,
                DEQUANT_SWIGLU_QUANT_DSK_ALIGNMENT,
            )
        self._a8_int_fused_activation_supported = supported
        return supported

    def _select_mlp_path(self) -> SharedExpertMLPPath:
        """Select a path without changing the quantization scheme's math.

        Only schemes with a proven split activation-quant pipeline bypass the
        registered linear wrappers. W8A8/W4A8 non-SiTU falls back when the
        local gate_up width does not satisfy dequant_swiglu_quant requirements.
        W8A8MXFP and opted-in block FP8 keep both linears and check
        activation-fusion compatibility after Gate-Up. Other schemes use
        the generic wrapper path. Active LoRA uses the wrapper path to
        preserve its adapters.
        """
        if has_lora(self.lora_context) or getattr(self, "_force_lora_linear_path", False):
            return SharedExpertMLPPath.LINEAR_WRAPPER
        has_quantized_shared = hasattr(self.layer.gate_up_proj, "weight_scale") and hasattr(
            self.layer.down_proj, "weight_scale"
        )
        # self.quant_type belongs to routed experts and also gates MegaMoe.
        # HY4 checkpoints can use W4A8MXFP/W4A4MXFP routed experts but W8A8MXFP
        # shared linears, so dispatch the shared MLP using its own recipe.
        # Legacy schemes without a declaration retain the routed type.
        # Keep self.quant_type unchanged for routed/MegaMoe dispatch; only the
        # shared MLP branches below use this locally resolved quantization type.
        shared_types = []
        for linear in (self.layer.gate_up_proj, self.layer.down_proj):
            method = getattr(linear, "quant_method", None)
            scheme = getattr(method, "quant_method", method)
            declared = getattr(scheme, "quant_type", None)
            shared_types.append(declared if isinstance(declared, QuantType) else self.quant_type)
        # A fused pipeline requires matching Gate-Up and Down recipes. If they
        # differ, keep each registered linear's own quantization via its wrapper.
        quant_type = shared_types[0] if shared_types[0] == shared_types[1] else QuantType.NONE
        # W8A8 and W4A8 share an INT8-activation implementation; A8 names
        # the activation width and does not imply that weights are INT8.
        if (
            has_quantized_shared
            and quant_type in (QuantType.W8A8, QuantType.W4A8)
            and self._supports_a8_int_fused_activation()
        ):
            return SharedExpertMLPPath.A8_INT_FUSED
        # This MXFP path currently represents W4A8MXFP only (MXFP4 weights
        # with MXFP8 activations).
        if has_quantized_shared and quant_type == QuantType.W4A8MXFP:
            return SharedExpertMLPPath.A8_MXFP_FUSED
        # Selecting this path does not guarantee fusion: tensor metadata and
        # the Down scheme are checked after the registered Gate-Up linear.
        if quant_type == QuantType.W8A8MXFP or self._block_fp8_down_mx_scheme() is not None:
            return SharedExpertMLPPath.W8A8_MXFP_LINEAR
        return SharedExpertMLPPath.LINEAR_WRAPPER

    def wait_for_output(self) -> None:
        """Join a deferred SP shared-output collective on the current stream."""
        # This join is intentionally stream-based. The shared forward executes
        # inside an opaque custom op for ACL Graph, so a Python-side Event
        # assigned inside that op is not available while its fake path traces.
        torch.npu.current_stream().wait_stream(shared_experts_calculation_stream())

    def forward(
        self,
        prepared_input: PreparedSharedExpertInput,
        milestones: RoutedMoEMilestones,
        defer_output_wait: bool = False,
        submitted_gate_up: SubmittedSharedExpertGateUp | None = None,
        early_reduce_scatter: bool = False,
        routed_output: torch.Tensor | None = None,
        routed_output_is_reduced: bool = False,
    ) -> torch.Tensor:
        if self._megamoe_shared_weights_disposed:
            raise RuntimeError(
                "AscendSharedExperts.forward() called after shared-expert linear weights "
                "were released for MegaMoe shared-expert fusion. Reload the weights and "
                "re-run process_weights_after_loading() before calling standalone forward."
            )
        mode = self.parallel_mode()
        if submitted_gate_up is None:
            with npu_stream_switch(shared_experts_calculation_stream(), enabled=self.multistream_overlap):
                hidden_states, local_dp_metadata = self._prepare_execution_input(
                    prepared_input,
                    milestones,
                    mode,
                )
                gate_up_input = self._prepare_gate_up_input(hidden_states)
            prepared_execution = PreparedSharedExpertExecution(
                hidden_states=hidden_states,
                gate_up_input=gate_up_input,
                local_dp_metadata=local_dp_metadata,
            )
            submitted_gate_up = self.enqueue_gate_up_after_router(
                prepared_execution,
                milestones.router_output_ready,
            )

        routed_ready = torch.npu.current_stream().record_event() if routed_output is not None else None
        if routed_output is not None:
            if not (
                shared_expert_gate_add_is_local(mode, self.moe_config.tp_group.world_size)
                or shared_expert_gate_add_can_shard(mode, routed_output_is_reduced)
            ):
                raise ValueError("Gate/add fusion requires complete token-local shared experts")
            if mode is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
                if submitted_gate_up.local_dp_metadata is None:
                    raise ValueError("Gate/add shard fusion requires prepared TP split metadata")
                original_rows, pad_rows = submitted_gate_up.local_dp_metadata
                validate_shared_gate_add_shard_layout(
                    original_rows,
                    pad_rows,
                    self.moe_config.tp_group.world_size,
                    self.moe_config.tp_group.rank_in_group,
                    submitted_gate_up.hidden_states.shape[0],
                    routed_output.shape[0],
                )
            submitted_gate_up = replace(submitted_gate_up, routed_output=(routed_output, routed_ready))
        local_dp_metadata = submitted_gate_up.local_dp_metadata
        with npu_stream_switch(shared_experts_calculation_stream(), enabled=self.multistream_overlap):
            shared_out = self._finish_shared_mlp(submitted_gate_up, milestones)
            if self.multistream_overlap and mode in (
                SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
                SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
            ):
                if not early_reduce_scatter:
                    self._wait_for_milestone(
                        milestones.routed_finalize_done,
                        "routed_finalize_done",
                    )
                shared_out = self._pad_and_reduce_scatter(shared_out)

        if self.multistream_overlap and (
            mode
            not in (
                SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
                SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
            )
            or not defer_output_wait
        ):
            self.wait_for_output()

        if mode is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
            assert local_dp_metadata is not None
            shared_out = self._finalize_local_dp_output(shared_out, local_dp_metadata)
        elif (
            mode
            in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL)
            and not self.multistream_overlap
        ):
            shared_out = self._pad_and_reduce_scatter(shared_out)
        return shared_out
