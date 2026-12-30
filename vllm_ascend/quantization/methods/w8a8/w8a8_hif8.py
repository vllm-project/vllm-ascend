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
"""W8A8 HiFloat8 linear and routed expert schemes for Ascend 950 (A5).

HiFloat8 is an Ascend-specific 8-bit float format. Neither torch nor
vllm-ascend has a ``torch.dtype`` for it: ``torch_npu.hifloat8`` is an ACL
dtype enum, so both the weight and the quantized activation travel as
``torch.uint8`` payloads and the matmul is told what they really hold through
``x1_dtype``/``x2_dtype``. This mirrors how the MXFP4 schemes pass packed
4-bit payloads.

The linear scheme deliberately derives from :class:`AscendLinearScheme` rather than
from ``AscendW8A8DynamicLinearMethod``, even though the two have a similar
shape. A dozen call sites (``ops/cv_linear.py``, ``attention/dsa_v1.py``,
``models/deepseek_v4/indexer.py`` and others) dispatch on
``isinstance(..., AscendW8A8DynamicLinearMethod)`` and then re-quantize with
the plain INT8 ``npu_dynamic_quant``; a subclass would be silently routed into
those INT8 paths.

Linear passes the FP32 per-channel weight scale directly to the matmul.
Dynamic quantization produces one activation scale per tensor. ND weights
use it directly. FRACTAL_NZ weights require the same scale in every row.
Routed experts fold the activation scale into the weight scale for each GMM.
"""

from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import is_internal_npu_format, maybe_trans_nz

from ..base import AscendLinearScheme, PreparedLinearInput
from ..registry import register_scheme
from .w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

# Checkpoint-level metadata keys, read from ``quant_model_description.json``
# next to ``kv_cache_type``/``fa_quant_type``. The activation recipe is a
# property of the checkpoint, so it is one value for the whole model rather
# than a per-layer entry.
HIF8_ACT_QUANT_MODE_KEY = "hif8_act_quant_mode"
HIF8_DST_TYPE_MAX_KEY = "hif8_dst_type_max"

# Only dynamic_pertensor produces an activation scale.
HIF8_ACT_QUANT_MODES = ("dynamic_pertensor", "cast")
DEFAULT_HIF8_ACT_QUANT_MODE = "dynamic_pertensor"

# ``dst_type_max`` rescales the activation into ``[-max, max]`` instead of
# HiFloat8's own maximum (which is far wider than any activation needs, so the
# format's low exponents go unused). Only meaningful for ``hifloat8``; 0.0 asks
# the kernel for the format maximum. 16 is the value the GLM-5.3-Flash recipe
# uses.
DEFAULT_HIF8_DST_TYPE_MAX = 16.0


def require_hif8_weight_format() -> None:
    """Reject unsupported devices before loading HiFloat8 weights."""
    if get_current_hardware_profile().supports_weight_format(WeightFormat.HIF8):
        return
    raise NotImplementedError(
        "W8A8_HIF8 checkpoints use the Ascend HiFloat8 matmul, which runs on Ascend 950PR/950DT "
        "only. Re-quantize the checkpoint with ModelSlim (e.g. W8A8_DYNAMIC) or deploy on an "
        "Ascend 950 device."
    )


def _resolve_hif8_options() -> tuple[str, float]:
    """Read the HiFloat8 activation recipe from the loaded checkpoint config."""
    quant_description: dict[str, Any] = {}
    vllm_config = get_current_vllm_config()
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is not None:
        quant_description = getattr(quant_config, "quant_description", None) or {}

    act_quant_mode = quant_description.get(HIF8_ACT_QUANT_MODE_KEY, DEFAULT_HIF8_ACT_QUANT_MODE)
    if act_quant_mode not in HIF8_ACT_QUANT_MODES:
        raise ValueError(
            f"Unsupported {HIF8_ACT_QUANT_MODE_KEY}={act_quant_mode!r} in the quantization "
            f"description. Supported values are {', '.join(HIF8_ACT_QUANT_MODES)}."
        )

    dst_type_max = quant_description.get(HIF8_DST_TYPE_MAX_KEY, DEFAULT_HIF8_DST_TYPE_MAX)
    try:
        dst_type_max = float(dst_type_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{HIF8_DST_TYPE_MAX_KEY}={dst_type_max!r} in the quantization description is not a number."
        ) from exc
    # aclnnDynamicQuantV4 accepts [0, 32768]; 0.0 means "use the HiFloat8 maximum".
    if not 0.0 <= dst_type_max <= 32768.0:
        raise ValueError(f"{HIF8_DST_TYPE_MAX_KEY}={dst_type_max} is outside the supported range [0, 32768].")

    logger.info_once(
        "[quantization] W8A8_HIF8 activations: mode=%s, dst_type_max=%s",
        act_quant_mode,
        dst_type_max,
    )
    return act_quant_mode, dst_type_max


class _HiF8Activation:
    """Share cast and per-tensor semantics across linear and grouped matmuls."""

    act_quant_type: torch.dtype = torch_npu.hifloat8
    act_quant_mode: str
    dst_type_max: float

    def _quantize_activation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Quantize ``x`` to HiFloat8 according to the configured mode.

        Returns the uint8 payload and a single-element dequantization scale,
        or ``None`` when the mode produces no scale. Both recipes are
        per-tensor, so the scale never carries a row dimension.
        """
        if self.act_quant_mode == "cast":
            return torch_npu.npu_dtype_cast(x, self.act_quant_type), None

        return torch_npu.npu_dynamic_quant(
            x,
            dst_type=self.act_quant_type,
            quant_mode="pertensor",
            dst_type_max=self.dst_type_max,
        )

    @staticmethod
    def _per_tensor_scale(act_scale: torch.Tensor) -> torch.Tensor:
        if act_scale.numel() != 1:
            raise ValueError(f"W8A8_HIF8 expected a per-tensor activation scale, got shape {tuple(act_scale.shape)}.")
        return act_scale.reshape(1)

    def _fold_activation_scale(self, weight_scale: torch.Tensor, act_scale: torch.Tensor | None) -> torch.Tensor:
        """Combine the activation and weight scales for a routed expert GMM."""
        if act_scale is None:
            return weight_scale
        return weight_scale * self._per_tensor_scale(act_scale).to(weight_scale.dtype)


@register_scheme("W8A8_HIF8", "linear")
class AscendW8A8HIF8LinearMethod(_HiF8Activation, AscendLinearScheme):
    """Linear method for Ascend W8A8_HIF8.

    HiFloat8 per-channel weights; the activation recipe is selected by the
    checkpoint's ``hif8_act_quant_mode``.
    """

    # Shared experts can use HiF8 even when the routed experts use INT8.
    quant_type: QuantType = QuantType.W8A8_HIF8

    # The weight-switch helpers gather/repeat named parameters; HiFloat8 has no
    # validated switch recipe yet, so leave it off rather than guess.
    supports_weight_switch = False

    def __init__(self) -> None:
        require_hif8_weight_format()
        self.act_quant_mode, self.dst_type_max = _resolve_hif8_options()
        self._weight_is_nz = False

    def _quantize_activation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Exclude graph padding from the per-tensor reduction. Padded rows may contain NaNs.
        if self.act_quant_mode == "dynamic_pertensor" and is_forward_context_available():
            pad = getattr(get_forward_context(), "is_padding", None)
            if pad is not None and pad.ndim == 1 and x.ndim == 2 and pad.shape[0] == x.shape[0]:
                x = x.masked_fill(pad[:, None], 0)
        return super()._quantize_activation(x)

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        # torch has no HiFloat8 dtype, so ``torch.empty`` cannot allocate one.
        # The payload is uint8 and the matmul is told the truth via x2_dtype.
        return {"weight": torch.empty(output_size, input_size, dtype=torch.uint8)}

    def get_perchannel_param(
        self,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        return {"weight_scale": torch.empty(output_size, 1, dtype=torch.float32)}

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        if x.dim() != 2 or x.dtype == torch.uint8:
            return None
        quantized_x, scale = self._quantize_activation(x)
        return PreparedLinearInput(quantized_x, scale, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        # A prepared input is always 2-D: prepare_input_for_overlap declines
        # anything else, so only the direct path has to flatten.
        batched_shape = None
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            act_scale = x.scale
            output_dtype = x.output_dtype
        else:
            output_dtype = x.dtype
            if x.dim() > 2:
                # npu_quant_matmul takes 2-D operands here; collapse the
                # leading dimensions and restore them on the output, as the
                # DeepSeek-V4.1 HiF8 prototype does on A5.
                batched_shape = x.shape
                x = x.reshape(-1, x.shape[-1])
            quantized_x, act_scale = self._quantize_activation(x)

        x1_scale = None
        if act_scale is not None:
            x1_scale = self._per_tensor_scale(act_scale).float()
            if self._weight_is_nz:
                # WeightNZ expects one scale per row here, so expand the per-tensor scale to [M].
                # TODO: Remove the expansion once WeightNZ supports dynamic T-C.
                # https://gitcode.com/cann/ops-nn/blob/9.3.0/matmul/quant_batch_matmul_v3/docs/aclnnQuantMatmulWeightNz.md#L548
                x1_scale = x1_scale.expand(quantized_x.shape[0]).contiguous()

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            pertoken_scale=x1_scale,
            bias=None,
            output_dtype=output_dtype,
            x1_dtype=self.act_quant_type,
            x2_dtype=self.act_quant_type,
        )
        if batched_shape is not None:
            output = output.view(*batched_shape[:-1], -1)
        # The bias is added outside the matmul, as the W8A8FP8_DYNAMIC scheme
        # does: npu_quant_matmul mishandles a bias on the 8-bit float paths
        # (see the TODO in w8a8fp8_dynamic.py). The DeepSeek-V4.1 HiF8
        # prototype does pass an FP32 bias into the kernel on A5, so this is a
        # deliberately conservative choice rather than a kernel restriction --
        # it costs one elementwise add and cannot be wrong.
        if bias is not None:
            output = (output + bias).to(output_dtype)
        return output

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The NZ cast runs on the loaded [out, in] codes and the transpose is
        # applied to its result. That is the order the DeepSeek-V4.1 HiF8
        # prototype validated on A5, and it asserts the same invariant as
        # below, because swapping the two changes the buffer npu_quant_matmul
        # actually receives.
        codes = layer.weight.data
        logical_shape = tuple(codes.shape)
        skip_nz = getattr(layer, "skip_weight_nz_conversion", False)
        weight = codes if skip_nz else maybe_trans_nz(codes)
        self._weight_is_nz = is_internal_npu_format(weight)
        if self._weight_is_nz:
            if tuple(weight.shape) != logical_shape:
                raise ValueError(
                    f"W8A8_HIF8: the FRACTAL_NZ cast changed the logical shape, {logical_shape} -> "
                    f"{tuple(weight.shape)}; the transposed view below assumes it does not."
                )
            # A transposed view over the NZ buffer. Calling .contiguous() here
            # would materialize it back into ND and undo the cast.
            layer.weight.data = weight.transpose(0, 1)
        else:
            # maybe_trans_nz declined -- weight_nz_mode=0, a k=1/n=1 shape, or
            # skip_weight_nz_conversion. Keep the plain contiguous ND buffer
            # that op-plugin's HiF8 tests use.
            layer.weight.data = weight.transpose(0, 1).contiguous()
        layer.weight_scale.data = layer.weight_scale.data.flatten()
        # Quantized shared experts read weight_scale_fp32 from gate_up_proj.
        layer.weight_scale_fp32 = layer.weight_scale.data.to(torch.float32)


@register_scheme("W8A8_HIF8", "moe")
class AscendW8A8HIF8FusedMoEMethod(_HiF8Activation, AscendW8A8DynamicFusedMoEMethod):
    """Stacked ND experts with independent rank-local scaling at each GMM."""

    quant_type = QuantType.W8A8_HIF8
    supports_eplb = False
    fused_activations = frozenset()

    def __init__(self):
        require_hif8_weight_format()
        super().__init__()
        config = get_ascend_config()
        if self.use_expert_weight_list or config.enable_fused_mc2 or config.combine_quant_mode:
            raise ValueError("HiF8 MoE requires stacked experts, non-fused MC2 and unquantized communication")
        self.act_quant_mode, self.dst_type_max = _resolve_hif8_options()

    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(num_experts, hidden_sizes, intermediate_size_per_partition, dtype=torch.uint8),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        params = {}
        for name, width in (("w13", 2 * intermediate_size_per_partition), ("w2", hidden_sizes)):
            params[f"{name}_weight_scale"] = torch.empty(num_experts, width, 1, dtype=torch.float32)
        return params

    def _quantize_moe_activation(
        self, inputs: MoEMlpComputeInput, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.act_quant_mode == "dynamic_pertensor":
            # MC2 and GMM1 may leave unused rows after the routed tokens.
            # Exclude even NaN padding from the reduction without a host sync.
            if inputs.group_list_type == 0:  # cumulative counts
                valid_rows = inputs.group_list[-1:]
            elif inputs.group_list_type == 1:  # per-expert counts
                valid_rows = inputs.group_list.sum(dim=0, keepdim=True)
            else:
                raise ValueError(f"Unsupported HiF8 group_list_type: {inputs.group_list_type}")
            padding = torch.arange(x.shape[0], device=x.device) >= valid_rows
            x = x.masked_fill(padding.unsqueeze(-1), 0)
        return self._quantize_activation(x)

    def _gmm(
        self,
        inputs: MoEMlpComputeInput,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        act_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            scale=[self._fold_activation_scale(scale, act_scale)],
            x_dtype=torch_npu.hifloat8,
            weight_dtype=torch_npu.hifloat8,
            group_list=inputs.group_list,
            group_list_type=inputs.group_list_type,
            split_item=2,
            group_type=0,
            output_dtype=self.in_dtype,
        )[0]

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        x = mlp_compute_input.hidden_states
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("HiF8 experts require unquantized BF16/FP16 dispatch")
        if x.shape[0] == 0:
            return x.new_empty((0, layer.w13_weight.shape[-1]))
        codes, scale = self._quantize_moe_activation(mlp_compute_input, x)
        return self._gmm(mlp_compute_input, codes, layer.w13_weight, layer.w13_weight_scale_fp32, scale)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        if hidden_states.shape[0] == 0:
            return hidden_states, None
        return self._quantize_moe_activation(mlp_compute_input, hidden_states)

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, layer.w2_weight.shape[-1]), dtype=self.in_dtype)
        return self._gmm(mlp_compute_input, hidden_states, layer.w2_weight, layer.w2_weight_scale, act_out_scale)
