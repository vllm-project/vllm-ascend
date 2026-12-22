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
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.utils import enable_custom_op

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
    ) -> None:
        super().__init__(hidden_size, eps, var_hidden_size, has_weight, dtype)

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
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import torch_npu

        if residual is not None:
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, 1.0 + self.weight, self.variance_epsilon)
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


def _gated_rms_inference(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, norm_before_gate: bool, activation: str
) -> torch.Tensor:
    # Hide Triton output buffers from graph functionalization to avoid
    # cloning both the output and unused training statistics.
    y, _, _ = layer_norm_fwd_npu(
        x.reshape(-1, x.shape[-1]),
        weight,
        None,
        eps,
        z=z.reshape(-1, z.shape[-1]),
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation=activation,
        save_rstd=False,
    )
    return y.reshape(x.shape)


def _gated_rms_fake(x, z, weight, eps, norm_before_gate, activation):
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ascend_gated_rms_inference",
    op_func=_gated_rms_inference,
    mutates_args=[],
    fake_impl=_gated_rms_fake,
    dispatch_key="PrivateUse1",
)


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
        if (
            not torch.is_grad_enabled()
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and x.shape[-1] == 128
            and self.group_size in (None, 128)
            and self.bias is None
            and z is not None
            and z.shape == x.shape
            and z.stride(-1) == 1
            and x.is_contiguous()
            and self.weight.is_contiguous()
        ):
            result = torch.ops.vllm.ascend_gated_rms_inference(
                x, z, self.weight, self.eps, self.norm_before_gate, self.activation
            )
            if out is not None:
                out.copy_(result)
                return out
            return result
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
