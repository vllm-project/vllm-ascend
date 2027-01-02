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
"""Abstract base classes for Ascend quantization schemes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
import torch_npu

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg
from vllm_ascend.weight_switch import (
    WeightLoadPartition,
    WeightSwitchConfig,
    WeightSwitchGatherPart,
    WeightSwitchGatherSpec,
    WeightSwitchMixin,
    WeightSwitchRepeatPart,
    WeightSwitchRepeatSpec,
    WeightSwitchState,
)

__all__ = [
    "AscendAttentionScheme",
    "AscendLinearScheme",
    "AscendMoEScheme",
    "PreparedLinearInput",
    "QuantType",
    "WeightLoadPartition",
    "WeightSwitchConfig",
    "WeightSwitchGatherPart",
    "WeightSwitchGatherSpec",
    "WeightSwitchRepeatPart",
    "WeightSwitchRepeatSpec",
    "WeightSwitchMixin",
    "WeightSwitchState",
    "clone_expert_weights",
    "require_mx_weight_format",
]

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput


def clone_expert_weights(layer: torch.nn.Module, tensor: torch.Tensor, *, fp32: bool = False) -> list[torch.Tensor]:
    """Keep a fixed kernel list width without allocating inactive cross-layer slots."""
    width = tensor.shape[0]
    # Never infer padding from a short slot dictionary. Other backends can
    # append shared experts, which must retain their own storage.
    routed = getattr(layer, "routed_experts", layer)
    padding = getattr(routed, "_cross_layer_padding", 0)
    active = width - padding
    if padding and (active <= 0 or len(routed._static_logical_to_local_slot) != active):
        raise ValueError("Cross-layer EPLB weight tensor does not match its active slots")
    # Unbind before slicing so FRACTAL_NZ weights use the standard clone path.
    weights = [weight.clone() for weight in tensor.data.unbind(dim=0)[:active]]
    if fp32:
        weights = [weight.to(torch.float32) for weight in weights]
    # Padding is never routed. Operators still expect valid read-only pointers.
    return weights + [weights[0]] * padding if padding else weights


def get_moe_num_logical_experts(
    layer: torch.nn.Module,
    num_experts: int,
    global_redundant_expert_num: int = 0,
    num_shared_experts: int = 0,
) -> int:
    moe_config = getattr(layer, "moe_config", None)
    num_logical_experts = getattr(moe_config, "num_logical_experts", None)
    if num_logical_experts is not None:
        return int(num_logical_experts)

    return int(num_experts - global_redundant_expert_num - num_shared_experts)


def require_mx_weight_format(weight_format: WeightFormat) -> None:
    """Reject an MXFP scheme on hardware that cannot execute the MX matmul.

    Every MXFP quant type (W8A8_MXFP8, W4A8_MXFP, W4A4_MXFP4, W4A16_MXFP4 and
    the MXFP8 KV-cache variants) quantizes with the A5 MX kernel, so A2/A3 can
    never execute such a checkpoint as published. Failing here, at scheme
    construction, keeps the failure visible before any weight is allocated or
    loaded; without it the same request surfaces deep inside weight loading as
    an obscure aclnn error (aclnnNpuFormatCast 161002) after the whole
    checkpoint has been read.
    """
    if get_current_hardware_profile().supports_weight_format(weight_format):
        return
    raise NotImplementedError(
        f"MXFP checkpoints requiring {weight_format.name} weights run on Ascend 950 only, and this "
        "device has no MX matmul. Re-quantize the checkpoint with ModelSlim (e.g. W8A8_DYNAMIC) "
        "or deploy on an Ascend 950 device."
    )


class AscendLinearScheme(WeightSwitchMixin, ABC):
    """Base class for all linear quantization schemes.

    Subclasses must implement get_weight() and apply() methods.
    Other methods have default implementations that return empty dicts
    or do nothing.
    """

    def validate_weight_shapes(
        self,
        layer: torch.nn.Module,
        input_size: int,
        output_size: int,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
    ) -> None:
        """Validate the partition shapes before allocating linear weights."""
        return None

    @abstractmethod
    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        """Return weight tensor specifications.

        Args:
            input_size: Input dimension of the linear layer.
            output_size: Output dimension of the linear layer.
            params_dtype: Data type for parameters.

        Returns:
            Dictionary mapping parameter names to empty tensors with
            the correct shape and dtype.
        """
        ...

    def get_pertensor_param(self, params_dtype: torch.dtype, **kwargs: Any) -> dict[str, Any]:
        """Return per-tensor parameter specifications (e.g., input_scale).

        Args:
            params_dtype: Data type for parameters.
            **kwargs: Additional keyword arguments for subclass extensions

        Returns:
            Dictionary mapping parameter names to empty tensors.
        """
        return {}

    def get_perchannel_param(self, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        """Return per-channel parameter specifications (e.g., weight_scale).

        Args:
            output_size: Output dimension of the linear layer.
            params_dtype: Data type for parameters.

        Returns:
            Dictionary mapping parameter names to empty tensors.
        """
        return {}

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        """Return per-group parameter specifications.

        Args:
            input_size: Input dimension of the linear layer.
            output_size: Output dimension of the linear layer.
            params_dtype: Data type for parameters.
            layer_type: Type of layer (e.g., "row" for RowParallelLinear).

        Returns:
            Dictionary mapping parameter names to empty tensors.
        """
        return {}

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        """Optionally prepare an input before a multistream scheduling barrier.

        The returned object must be accepted by this scheme's ``apply``
        method. Returning ``None`` keeps the original wrapped execution path.
        Schemes should opt in only when moving their input preprocessing does
        not change dtype, shape, padding, scale, or LoRA semantics.
        """
        return None

    @abstractmethod
    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None, tp_rank: int | None = 0
    ) -> torch.Tensor:
        """Forward computation.

        Args:
            layer: The linear layer module.
            x: Input tensor.
            bias: Optional bias tensor.
            tp_rank: Tensor parallel rank.

        Returns:
            Output tensor after quantized linear operation.
        """
        ...

    def apply_weight_shard(self, layer: torch.nn.Module, x: torch.Tensor, *, bias_rank: int) -> torch.Tensor:
        """Include complete quantized bias on just one parallel contributor."""
        return self.apply(layer, x, bias=None, tp_rank=bias_rank)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Post-loading weight processing (transpose, format conversion, etc.).

        Args:
            layer: The linear layer module.
        """
        return


class AscendAttentionScheme(ABC):
    """Base class for all attention quantization schemes.

    Subclasses must implement apply() method.
    Other methods have default implementations.
    """

    def create_weights(self, layer: torch.nn.Module) -> None:
        """Create weights for attention quantization.

        Args:
            layer: The attention layer module.
        """
        return

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Post-loading weight processing for attention layer.

        Args:
            layer: The attention layer module.
        """
        return

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        """Forward computation for attention layer.

        Args:
            layer: The attention layer module.
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            kv_cache: KV cache.
            attn_metadata: Attention metadata.
            attn_type: Attention type.
            scale: Scale factor.
            output: Output tensor.

        Returns:
            Output tensor after attention computation.
        """
        ...


class AscendMoEScheme(ABC):
    """Base class for all MoE quantization schemes.

    Subclasses must implement get_weight(), get_dynamic_quant_param(),
    and apply() methods.

    Attributes:
        quant_type: The quantization type for this scheme. Subclasses should
                   override this class attribute to declare their quant type.
    """

    # Default quant type - subclasses should override this
    quant_type: QuantType = QuantType.NONE
    # Activation quant dtype used by the MLP gmm hooks. Subclasses override it.
    act_quant_type: torch.dtype | None = None
    # Activations that this method implements through a fused gmm1+act+quant
    # path (``apply_gmm1_act_quant``). Stored as activation string values.
    fused_activations: frozenset[str] = frozenset()
    supported_non_gated_activations: frozenset[str] = frozenset()

    def validate_weight_shapes(self, layer: torch.nn.Module, intermediate_size_per_partition: int) -> None:
        """Validate the partition shapes before allocating expert weights."""
        return None

    @abstractmethod
    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        """Return weight tensor specifications for MoE layer.

        Args:
            num_experts: Number of experts.
            intermediate_size_per_partition: Intermediate size per partition.
            hidden_sizes: Hidden dimension size.
            params_dtype: Data type for parameters.

        Returns:
            Dictionary mapping parameter names to empty tensors.
        """
        ...

    @abstractmethod
    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        """Return dynamic quantization parameters for MoE layer.

        Args:
            num_experts: Number of experts.
            intermediate_size_per_partition: Intermediate size per partition.
            hidden_sizes: Hidden dimension size.
            params_dtype: Data type for parameters.

        Returns:
            Dictionary mapping parameter names to empty tensors.
        """
        ...

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Forward computation for MoE layer.

        Args:
            layer: The MoE layer module.
            x: Input hidden states.
            topk_weights: Router weights of shape (num_tokens, top_k).
            topk_ids: Selected expert ids of shape (num_tokens, top_k).

        Returns:
            Output tensor after MoE computation.
        """
        ...

    def get_eplb_weight_views(self, layer: torch.nn.Module) -> list[torch.Tensor]:
        """Return expert-first weight views consumed by upstream EPLB."""
        return []

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Post-loading weight processing for MoE layer.

        Args:
            layer: The MoE layer module.
        """
        return

    def _get_act_quant_scale_alg(self) -> int:
        scale_alg = getattr(self, "_act_quant_scale_alg", None)
        if scale_alg is None:
            scale_alg = get_dynamic_mx_quant_scale_alg(dst_type=self.act_quant_type)
            self._act_quant_scale_alg = scale_alg
        return scale_alg

    def _quant_hidden_states(
        self,
        hidden_states: torch.Tensor,
        dynamic_scale: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.quant_type in [QuantType.W4A16, QuantType.W4A16MXFP]:
            # A16 quantization doesn't need to quant hidden_states
            return hidden_states, None
        # Each quant method knows its own quant type, so the kernel is called
        # directly instead of going through a device-level wrapper:
        # MXFP types always quantize with the A5 MX kernel, all others with the
        # generic dynamic quant kernel.
        use_mxfp_quant = self.quant_type in (
            QuantType.W8A8MXFP,
            QuantType.W4A4MXFP,
            QuantType.W4A8MXFP,
            QuantType.W4A16MXFP,
        )
        if dynamic_scale is None:
            # When hidden_states haven't been quanted, we need to quant hidden_states.
            if use_mxfp_quant:
                hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
                    hidden_states,
                    dst_type=self.act_quant_type,
                    scale_alg=self._get_act_quant_scale_alg(),
                )
                return hidden_states, maybe_normalize_mxfp_scale_layout(dynamic_scale)
            return torch_npu.npu_dynamic_quant(hidden_states, dst_type=self.act_quant_type)
        # When hidden_states have been quanted, we don't need to quant hidden_states.
        if use_mxfp_quant:
            return hidden_states, maybe_normalize_mxfp_scale_layout(dynamic_scale)
        return hidden_states, dynamic_scale

    def supports_fused_activation(self, activation) -> bool:
        """Whether this method provides a fused gmm1+act+quant path for
        ``activation`` (an ``MoEActivation`` member or its string value)."""
        return getattr(activation, "value", activation) in self.fused_activations

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """gate/up projection (gmm1), returns the pre-activation output."""
        raise NotImplementedError(f"{type(self).__name__} does not implement apply_gmm1().")

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused gmm1 + activation + output quantization.

        Only called for activations listed in ``fused_activations``. Returns
        ``(hidden_states, act_out_scale)``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement apply_gmm1_act_quant().")

    def apply_act_quant(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(Re)quantize the activation output. A16 paths return
        ``(hidden_states, None)``."""
        raise NotImplementedError(f"{type(self).__name__} does not implement apply_act_quant().")

    def apply_gmm2(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
        act_out_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """down projection (gmm2)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement apply_gmm2().")

    def get_fused_mc2_weights(self, layer: torch.nn.Module) -> MoEWeights:
        """Build the normalized :class:`MoEWeights` payload from ``layer``.

        Used by the FUSED_MC2 communication path, which bypasses the MLP
        stage and needs the per-expert weight lists assembled per quant
        method.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement get_fused_mc2_weights().")

    def get_mlp_weights(self, layer: torch.nn.Module) -> MoEWeights:
        """Build the standard MLP-layout :class:`MoEWeights` payload.

        Used by the quantized MoE LoRA backend, which needs the base-expert
        weights in the same layout as the MLP gmm hooks (w1/w2 with their
        scales) now that weights are carried by the routed-expert layer.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement get_mlp_weights().")
