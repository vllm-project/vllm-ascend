# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#


import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated

try:
    from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated
except ImportError:
    Mixer2RMSNormGated = None  # type: ignore[assignment,misc]

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.utils import enable_custom_op, vllm_version_is

# Scanning quant_description is O(number of quantized tensors) and every
# RMSNorm used to redo it. The answer is a property of the checkpoint, so
# cache it per quant_description object. The dict is kept in the entry so its
# id cannot be recycled by a later allocation, and the identity check makes a
# stale entry harmless either way.
_NORM_BIAS_IN_QUANT_DESCRIPTION: dict[int, tuple[dict, bool]] = {}


def _quant_description_has_norm_bias(quant_description: dict) -> bool:
    if not quant_description:
        return False
    cache_key = id(quant_description)
    cached = _NORM_BIAS_IN_QUANT_DESCRIPTION.get(cache_key)
    if cached is not None and cached[0] is quant_description:
        return cached[1]
    has_norm_bias = any("norm.bias" in name for name in quant_description)
    _NORM_BIAS_IN_QUANT_DESCRIPTION[cache_key] = (quant_description, has_norm_bias)
    return has_norm_bias


class AscendRMSNorm(RMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        var_hidden_size: int | None = None,
        has_weight: bool = True,
        dtype: torch.dtype | None = None,
        enforce_enable: bool = False,
    ) -> None:
        kwargs = {}
        if not vllm_version_is("0.36.0"):
            kwargs["enforce_enable"] = enforce_enable
        super().__init__(hidden_size, eps, var_hidden_size, has_weight, dtype, **kwargs)

        # Register weight tensors that are neither parameters nor buffers as buffers
        if not has_weight:
            weight = self.weight
            del self.weight
            self.register_buffer("weight", weight, persistent=False)

        vllm_config = get_current_vllm_config()
        self.bias = None
        self.bias_loaded = False

        quant_config = getattr(vllm_config, "quant_config", None)
        has_norm_bias = getattr(quant_config, "rms_norm_has_bias", None)
        if not isinstance(has_norm_bias, bool):
            quant_description = getattr(quant_config, "quant_description", None) or {}
            has_norm_bias = _quant_description_has_norm_bias(quant_description)
        if has_norm_bias:
            self.bias = torch.nn.Parameter(torch.zeros(hidden_size), requires_grad=False)
            self.bias.weight_loader = self._bias_weight_loader

    def _bias_weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
        if param.numel() == 1 and loaded_weight.numel() == 1:
            # Sometimes scalar values aren't considered tensors with shapes
            # so if both param and loaded_weight are a scalar,
            # "broadcast" instead of copy
            param.data.fill_(loaded_weight.item())
        else:
            assert param.size() == loaded_weight.size(), (
                f"Attempted to load weight ({loaded_weight.size()}) into parameter ({param.size()})"
            )

            param.data.copy_(loaded_weight)
        self.bias_loaded = True

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import torch_npu

        if residual is not None:
            if enable_custom_op():
                x, _, residual = torch.ops._C_ascend.npu_add_rms_norm_bias(
                    x, residual, self.weight, self.bias, self.variance_epsilon
                )
            else:
                # Under VLLM_BATCH_INVARIANT, batch_invariant.py patches npu_add_rms_norm
                # for bitwise batch invariance; bias is added elementwise below.
                x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
                if self.bias is not None:
                    x.add_(self.bias)
            return x, residual

        x, residual = torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
        if self.bias_loaded:
            x.add_(self.bias)

        return x


class AscendGemmaRMSNorm(GemmaRMSNorm):
    _residual_weight: torch.Tensor | None

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps)
        self.register_buffer("_residual_weight", None, persistent=False)
        self.register_load_state_dict_post_hook(self._after_state_dict_load)

    def _after_state_dict_load(self, module, incompatible_keys) -> None:
        self.process_weights_after_loading()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Casting (weight + 1) can round differently from adding after the cast.
        if self._residual_weight is not None:
            self.process_weights_after_loading()
        return self

    @torch.inference_mode()
    def process_weights_after_loading(self) -> None:
        """Prepare gamma for Ascend residual operators after each vLLM load or reload."""
        weight = self.weight
        if weight.is_meta:
            self._residual_weight = None
            return

        # Keep the address used by captured graphs on same-layout reloads.
        gamma = self._residual_weight
        if gamma is None or gamma.device != weight.device or gamma.dtype != weight.dtype or gamma.shape != weight.shape:
            # A later checkpoint load may run outside the initial inference context.
            with torch.inference_mode(False):
                gamma = torch.empty_like(weight)
            self._residual_weight = gamma
        torch.add(weight, 1.0, out=gamma)

    @property
    def residual_weight(self) -> torch.Tensor:
        # Loaders that skip finalization still need the offset. The standalone
        # Gemma operator consumes the original zero-centered parameter instead.
        if self._residual_weight is None:
            return 1.0 + self.weight
        return self._residual_weight

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import torch_npu

        if residual is not None:
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.residual_weight, self.variance_epsilon)
            return x, residual

        x = DeviceOperator.npu_gemma_rms_norm(x, self.weight, self.variance_epsilon)

        return x


class LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        bias,
        z=None,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=False,
        activation: str = "swish",
        out: torch.Tensor | None = None,
    ):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""

        x_shape_og = x.shape
        if out is not None and out.shape != x_shape_og:
            raise ValueError("RMSNormGated output must have the same shape as the input")
        # reshape input data into 2D tensor
        x = x.reshape(-1, x.shape[-1])
        if x.stride(-1) != 1:
            x = x.contiguous()
        if z is not None:
            assert z.shape == x_shape_og
            keep_3d_gate = out is not None and z.ndim == 3 and z.stride(-1) == 1
            if not keep_3d_gate:
                z = z.reshape(-1, z.shape[-1])
                if z.stride(-1) != 1:
                    z = z.contiguous()
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        # A view guarantees that the kernel writes into the caller's buffer.
        out_2d = out.view_as(x) if out is not None else None
        y, mean, rstd = layer_norm_fwd_npu(
            x,
            weight,
            bias,
            eps,
            z=z,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            is_rms_norm=is_rms_norm,
            activation=activation,
            out=out_2d,
        )
        if out is not None:
            ctx.mark_dirty(out)
            ctx.mark_non_differentiable(out)
            return out
        ctx.save_for_backward(x, weight, bias, mean, rstd, z)
        ctx.x_shape_og = x_shape_og
        ctx.eps = eps
        ctx.group_size = group_size
        ctx.norm_before_gate = norm_before_gate
        ctx.is_rms_norm = is_rms_norm
        return y.reshape(x_shape_og)


class AscendRMSNormGated(RMSNormGated):
    def __init__(
        self,
        hidden_size,
        eps: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        # `activation` was added in vLLM #40245 (Qwen3-Next/GDN). Accept and
        # forward it; older vllm versions did not pass this kwarg so the
        # default keeps existing behavior.
        activation: str = "swish",
    ):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            hidden_size,
            eps,
            group_size,
            norm_before_gate,
            device,
            dtype,
            activation=activation,
        )
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward_oot(self, x, z=None, out=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""
        return LayerNormFn.apply(
            x,
            self.weight,
            self.bias,
            z,
            self.eps,
            self.group_size,
            self.norm_before_gate,
            True,
            self.activation,
            out,
        )


def _mixer2_rms_norm_gated_forward_oot(
    self: Mixer2RMSNormGated,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Use Ascend's fused gated RMSNorm for local Mamba-2 groups on NPU."""
    if (
        not self.use_rms_norm
        or (self.n_groups % self.tp_size) != 0
        or x.device.type != "npu"
        # Kernel loads FP32 x and z tiles (8 bytes/elem); >8192 exceeds 192 KiB UB.
        or self.group_size > 8192
    ):
        return self.forward_native(x, gate)
    return LayerNormFn.apply(
        x,
        self.weight,
        None,
        gate,
        self.variance_epsilon,
        self.group_size,
        False,
        True,
        "swish",
        None,
    )


if Mixer2RMSNormGated is not None:

    class AscendMixer2RMSNormGated(Mixer2RMSNormGated):
        def forward_oot(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            return _mixer2_rms_norm_gated_forward_oot(self, x, gate)
else:
    AscendMixer2RMSNormGated = None  # type: ignore[assignment,misc]


def get_ascend_eka_mixer2_rms_norm_gated_cls() -> type | None:
    """Return the Ascend OOT subclass for EkaMixer2RMSNormGated when vLLM provides it."""
    if not hasattr(get_ascend_eka_mixer2_rms_norm_gated_cls, "_cached_cls"):
        try:
            from vllm.model_executor.models.eka_v1 import EkaMixer2RMSNormGated
        except ImportError:
            cached_cls = None
        else:

            class AscendEkaMixer2RMSNormGated(EkaMixer2RMSNormGated):
                def forward_oot(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                    return _mixer2_rms_norm_gated_forward_oot(self, x, gate)

            cached_cls = AscendEkaMixer2RMSNormGated
        get_ascend_eka_mixer2_rms_norm_gated_cls._cached_cls = cached_cls  # type: ignore[attr-defined]
    return get_ascend_eka_mixer2_rms_norm_gated_cls._cached_cls  # type: ignore[attr-defined]


def __getattr__(name: str):
    # Keep the existing class import available without loading FLA during
    # ordinary layernorm discovery. Python serializes the lazy module import.
    # TODO: Remove this lazy accessor when the class moves back here after
    # supported vLLM FLA or Triton Ascend versions fix import-time NPU init.
    if name == "AscendFusedRMSNormGated":
        from vllm_ascend.utils import register_ascend_fla_customop

        return register_ascend_fla_customop()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
