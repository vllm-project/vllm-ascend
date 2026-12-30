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
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen3_5_config import supports_dense_decode_optimizations
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_3d_npu, layer_norm_fwd_npu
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
    _gemma_weight_plus_one_cache: torch.Tensor | None

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps)
        # Only the A5 device adaptor uses the cached (1 + weight) tensor.
        # Other devices keep the original per-forward computation and loader.
        if not (
            getattr(DeviceOperator, "gemma_rms_norm_uses_weight_plus_one", False)
            and supports_dense_decode_optimizations(get_current_vllm_config_or_none())
        ):
            return
        self.register_buffer("_gemma_weight_plus_one_cache", None, persistent=False)
        # Layerwise reload restores the original non-persistent buffer after
        # the weight loader runs. Refresh it in place on each reloaded model.
        self.process_weights_after_loading = self._ascend_refresh_after_weight_update
        self._gemma_weight_plus_one_version: int | None = None
        self._gemma_weight_plus_one_ptr: int | None = None
        self._orig_gemma_weight_loader = getattr(self.weight, "weight_loader", None)
        # Wrap any existing weight_loader so checkpoint loading and weight
        # reloads refresh the cached (1.0 + weight) tensor in place before
        # eager or compiled forwards execute.
        self.weight.weight_loader = self._gemma_weight_loader  # type: ignore[attr-defined]

    def _gemma_weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        *args: object,
        **kwargs: object,
    ) -> object:
        if self._orig_gemma_weight_loader is not None:
            result = self._orig_gemma_weight_loader(param, loaded_weight, *args, **kwargs)
        else:
            result = default_weight_loader(param, loaded_weight)
        self._refresh_gemma_weight_plus_one()
        return result

    def _apply(self, fn, recurse: bool = True):
        # Clear cached tensor before device/dtype transforms so the next access
        # materializes a fresh buffer matching the moved weight.
        if hasattr(self, "_gemma_weight_plus_one_cache"):
            self._gemma_weight_plus_one_cache = None
            self._gemma_weight_plus_one_version = None
            self._gemma_weight_plus_one_ptr = None
        return super()._apply(fn, recurse)

    def _refresh_gemma_weight_plus_one(self) -> torch.Tensor | None:
        if not hasattr(self, "_gemma_weight_plus_one_cache"):
            return None
        weight = self.weight
        # Inference tensors have no version counter. Keep their add in the
        # graph so direct writes and graph replay always see current values.
        if weight is None or weight.is_meta or weight.numel() == 0 or torch.is_inference(weight):
            self._gemma_weight_plus_one_cache = None
            self._gemma_weight_plus_one_version = None
            self._gemma_weight_plus_one_ptr = None
            return None
        existing = self._gemma_weight_plus_one_cache
        with torch.no_grad():
            if (
                isinstance(existing, torch.Tensor)
                and existing.shape == weight.shape
                and existing.dtype == weight.dtype
                and existing.device == weight.device
                and existing.is_contiguous()
            ):
                # Update in place to keep data_ptr stable for ACLGraph / compiled replay.
                torch.add(weight.detach(), 1.0, out=existing)
                cached = existing
            else:
                # A lazy first forward can run under inference_mode, but later
                # checkpoint loads must still be able to update this buffer.
                with torch.inference_mode(False):
                    cached = (1.0 + weight.detach()).contiguous()
                self._gemma_weight_plus_one_cache = cached
        self._gemma_weight_plus_one_version = weight._version
        self._gemma_weight_plus_one_ptr = weight.data_ptr()
        return cached

    def _ascend_refresh_after_weight_update(self) -> None:
        # Kernel-format reloads bypass weight_loader and may write via .data.
        if getattr(self, "_gemma_weight_plus_one_cache", None) is not None:
            self._refresh_gemma_weight_plus_one()

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import torch_npu

        if residual is not None:
            weight_plus_one = gemma_weight_plus_one(self)
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, weight_plus_one, self.variance_epsilon)
            return x, residual

        if hasattr(self, "_gemma_weight_plus_one_cache"):
            # When the active device adaptor implements gemma RMSNorm via
            # npu_rms_norm(x, 1 + weight), reuse the cached (1 + weight) tensor
            # to avoid a per-forward scalar-add kernel.
            x, _ = torch_npu.npu_rms_norm(x, gemma_weight_plus_one(self), self.variance_epsilon)
            return x

        x = DeviceOperator.npu_gemma_rms_norm(x, self.weight, self.variance_epsilon)

        return x


def gemma_weight_plus_one(norm: nn.Module) -> torch.Tensor:
    """Return a cached ``(1.0 + weight)`` tensor for Gemma RMSNorm.

    Computing ``1.0 + weight`` once per weight load avoids an ``[hidden]``
    scalar-add kernel on every forward pass. Eager calls validate
    device/dtype/shape/version/data_ptr and refresh in place when the weight is
    updated; compiled forwards consume the already-materialized buffer directly.
    Other device adaptors compute ``1.0 + weight`` directly without caching.
    """
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Expected Tensor weight on {type(norm).__name__}, got {type(weight).__name__}")
    if not hasattr(norm, "_gemma_weight_plus_one_cache"):
        return 1.0 + weight
    cached = getattr(norm, "_gemma_weight_plus_one_cache", None)
    if torch.compiler.is_compiling():
        if isinstance(cached, torch.Tensor):
            return cached
        return 1.0 + weight
    if weight.is_meta or weight.numel() == 0 or torch.is_inference(weight):
        return 1.0 + weight
    if (
        not isinstance(cached, torch.Tensor)
        or cached.device != weight.device
        or cached.dtype != weight.dtype
        or cached.shape != weight.shape
        or getattr(norm, "_gemma_weight_plus_one_version", None) != weight._version
        or getattr(norm, "_gemma_weight_plus_one_ptr", None) != weight.data_ptr()
    ):
        refresh = getattr(norm, "_refresh_gemma_weight_plus_one", None)
        if callable(refresh):
            cached = refresh()
        else:
            return 1.0 + weight
    return cached if isinstance(cached, torch.Tensor) else 1.0 + weight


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
        # TODO: Enable the 3D Triton path on A2/A3 once their compilation and
        # numerical validation are available. Until then, unsupported profiles
        # use the existing 2D LayerNormFn path.
        self._use_3d_gated_norm = supports_dense_decode_optimizations(
            get_current_vllm_config_or_none()
        ) and get_current_hardware_profile().supports(HardwareCapability.GDN_GATED_RMSNORM_3D)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward_oot(self, x, z=None, out=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""
        # Use the 3D Triton kernel only when all layout preconditions hold:
        # bias-free RMSNorm, rank-3 unit-stride inputs, group norm over D,
        # optional same-shape z, contiguous preallocated out, and a supported
        # activation.
        if (
            self._use_3d_gated_norm
            and self.bias is None
            and x.ndim == 3
            and x.stride(-1) == 1
            and (self.group_size is None or self.group_size == x.shape[-1])
            and (z is None or (z.ndim == 3 and z.shape == x.shape and z.stride(-1) == 1))
            and (
                out is None or (out.ndim == 3 and out.shape == x.shape and out.stride(-1) == 1 and out.is_contiguous())
            )
            and self.activation in ("swish", "silu", "sigmoid")
        ):
            if out is not None:
                return layer_norm_fwd_3d_npu(
                    x,
                    self.weight,
                    self.eps,
                    z=z,
                    out=out,
                    norm_before_gate=self.norm_before_gate,
                    activation=self.activation,
                )
            return torch.ops.vllm.triton_layer_norm_gated_3d(
                x,
                self.weight,
                z,
                self.eps,
                self.norm_before_gate,
                self.activation,
            )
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


def __getattr__(name: str):
    # Keep the existing class import available without loading FLA during
    # ordinary layernorm discovery. Python serializes the lazy module import.
    # TODO: Remove this lazy accessor when the class moves back here after
    # supported vLLM FLA or Triton Ascend versions fix import-time NPU init.
    if name == "AscendFusedRMSNormGated":
        from vllm_ascend.utils import register_ascend_fla_customop

        return register_ascend_fla_customop()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
