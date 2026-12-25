#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Platform-local online quantization for floating-point checkpoints."""

from functools import partial

import torch
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec, merge_quantization_config, quant_key_name
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kInt8StaticChannelSym, kMxfp8Static
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from vllm_ascend.device.hardware_profile import QuantizationBackendFamily, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods.online import DEFAULT_ACTIVATIONS, ONLINE_METHODS
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg


def _check_spec(spec: QuantSpec | None, where: str, *, moe: bool | None = None) -> type | None:
    if spec is None or spec.weight is None:
        return None
    if spec.hadamard_size is not None:
        raise NotImplementedError(f"Ascend online {where} does not support hadamard_size.")
    if envs.VLLM_RELOAD_MODE == "direct":
        if spec.weight != kMxfp8Static:
            raise NotImplementedError("Ascend direct online reload only supports MXFP8.")
        if not hasattr(OnlineQuantizationConfig, "get_checkpoint_method"):
            raise NotImplementedError("Direct online MXFP8 requires vLLM's get_checkpoint_method hook (vLLM #77732).")
        return None
    if spec.weight not in DEFAULT_ACTIVATIONS:
        supported = ", ".join(sorted(str(quant_key_name(key)) for key in DEFAULT_ACTIVATIONS))
        raise ValueError(
            f"Ascend online quantization does not support {where} weight={quant_key_name(spec.weight)}. "
            f"Supported weights: {supported}."
        )
    activation = spec.activation if "activation" in spec.fields_set else DEFAULT_ACTIVATIONS[spec.weight]
    methods = ONLINE_METHODS.get((spec.weight, activation))
    if methods is None:
        raise NotImplementedError(
            f"Unsupported Ascend online {where} recipe: weight={quant_key_name(spec.weight)}, "
            f"activation={quant_key_name(activation)}. Omit activation for the default recipe."
        )
    if moe is None:
        # A target pattern has no known layer kind until vLLM resolves a match.
        return None
    linear_method, moe_method = methods
    method = moe_method if moe else linear_method
    if method is None:
        raise NotImplementedError(f"Unsupported Ascend online {where} recipe: {spec}.")
    return method


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """vLLM's online quantization config with Ascend's validation and methods."""

    def __init__(self, args: QuantizationConfigArgs | None = None) -> None:
        if args is None:
            # `--quantization online` without a recipe: vLLM reaches this with a
            # bare `quant_cls()` call, so give the actionable message here.
            raise ValueError(
                "--quantization online needs an explicit --quantization-config, for example "
                "--quantization-config.moe int8_per_channel_static (experts only) or "
                "--quantization-config.linear int8_per_channel_static (dense layers only)."
            )
        if not isinstance(args, QuantizationConfigArgs):
            raise TypeError(
                f"online quantization on Ascend expects a QuantizationConfigArgs, got {type(args).__name__}."
            )
        if get_current_hardware_profile().quantization_backend_family is not QuantizationBackendFamily.STANDARD:
            raise NotImplementedError(
                "online quantization is not supported on this hardware profile: only the standard Ascend "
                "quantization backend (A2/A3/A5) supports online quantization."
            )
        # TODO: Use args.lm_head directly once the oldest supported vLLM exposes it (v0.36.0 does not).
        if getattr(args, "lm_head", None) is not None:
            raise NotImplementedError("Ascend online quantization does not support lm_head.")
        _check_spec(args.linear, "linear", moe=False)
        _check_spec(args.moe, "moe", moe=True)
        for pattern, spec in (args.targets or {}).items():
            if isinstance(spec, str):
                raise ValueError(f"Unsupported online shorthand {spec!r} for targets[{pattern}]. Use a weight spec.")
            _check_spec(spec, f"targets[{pattern}]")
        super().__init__(args)

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Ascend reports no CUDA-style capability tuple, so vLLM's check is
        # skipped; keep this callable for code that probes it unconditionally.
        return 0

    def _get_method_cls(
        self, spec: QuantSpec | None, table: dict[QuantKey, type], layer_cls: type[torch.nn.Module]
    ) -> type | None:
        # TODO: use a public backend method hook when vLLM exposes one.
        # Keep upstream target matching, packed-layer checks and coverage.
        if spec is None or spec.weight is None:
            return None
        if issubclass(layer_cls, ParallelLMHead):
            raise NotImplementedError("Ascend online quantization does not support lm_head.")
        if envs.VLLM_RELOAD_MODE == "direct":
            return super()._get_method_cls(spec, table, layer_cls)
        return _check_spec(spec, layer_cls.__name__, moe=issubclass(layer_cls, RoutedExperts))

    def resolve_quant_method_cls(self, layer_cls, prefix):
        resolved = super().resolve_quant_method_cls(layer_cls, prefix)
        # MLA/SFA splits kv_b_proj into W_UK and W_UV and needs the dense matrix.
        if resolved is not None and issubclass(layer_cls, LinearBase) and prefix.endswith("kv_b_proj"):
            pattern = resolved[2]
            if pattern and prefix.rsplit(".", 1)[-1] in pattern:
                raise ValueError(f"{prefix} is absorbed by attention and must remain in floating point.")
            return None
        return resolved

    def get_checkpoint_method(
        self, layer: torch.nn.Module, spec: QuantSpec, default: QuantKey | None
    ) -> QuantizeMethodBase | None:
        if spec.weight != kMxfp8Static or spec.activation != default or spec.hadamard_size is not None:
            return None

        from vllm.model_executor.layers.quantization.online.loading import quantize_on_load

        from ..method_adapters import AscendFusedMoEMethod, AscendLinearMethod
        from ..methods.w8a8.w8a8_mxfp8 import (
            AscendW8A8MXFP8DynamicFusedMoEMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
            quantize_mxfp8_weight,
        )

        if isinstance(layer, RoutedExperts):
            if layer.moe_config.has_bias or layer.moe_config.w13_num_shards != 2:
                raise NotImplementedError("Online Ascend MoE requires gated experts without bias.")
            method = AscendFusedMoEMethod(AscendW8A8MXFP8DynamicFusedMoEMethod(), layer.moe_config)
            names = ("w13_weight", "w2_weight")
        elif isinstance(layer, LinearBase):
            method = AscendLinearMethod(AscendW8A8MXFP8DynamicLinearMethod())
            names = ("weight",)
        else:
            return None

        # The transfer thread need not have the model construction context.
        quantize = partial(quantize_mxfp8_weight, scale_alg=get_dynamic_mx_quant_scale_alg(get_current_vllm_config()))
        create_weights = method.create_weights

        def create_weights_quantized_on_load(layer, *args, **kwargs):
            create_weights(layer, *args, **kwargs)
            for name in names:
                quantize_on_load(layer, name, quantize, f"{name}_scale")

        method.create_weights = create_weights_quantized_on_load
        return method

    def get_quant_method(self, layer, prefix):
        # Choose the NPU fallback before upstream instantiates a default
        # method, which can trigger non-Ascend MoE backend selection.
        if self.resolve_quant_method_cls(type(layer), prefix) is None:
            if isinstance(layer, LinearBase):
                return AscendUnquantizedLinearMethod()
            if isinstance(layer, RoutedExperts):
                return AscendUnquantizedFusedMoEMethod(moe=layer.moe_config)
            return None
        return super().get_quant_method(layer, prefix)


@register_quantization_config("int8_per_channel")
class AscendInt8PerChannelConfig(AscendOnlineQuantizationConfig):
    """Default to per-channel INT8 for both Linear layers and routed experts."""

    def __init__(self, args: QuantizationConfigArgs | None = None) -> None:
        # Explicit targets replace the global layer defaults, including for an empty mapping.
        if args is None or args.targets is None:
            defaults = QuantizationConfigArgs(
                linear=QuantSpec(weight=kInt8StaticChannelSym),
                moe=QuantSpec(weight=kInt8StaticChannelSym),
            )
            args = merge_quantization_config(defaults, args)
        super().__init__(args)
