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


from fnmatch import fnmatchcase
from typing import Any
from weakref import ref

import torch
import torch_npu
import vllm.envs as envs_vllm
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, use_cann_megamoe
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list, maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,  # noqa: F401
    EplbExpertTensorList,
)
from vllm_ascend.quantization.nz import NzCastSpec, fp4_packed_nz, fp4_semantic_nz
from vllm_ascend.utils import FP8_METHOD, dispose_tensor, is_deepseek_v41

from ..base import (
    AscendLinearScheme,
    AscendMoEScheme,
    PreparedLinearInput,
    QuantType,
    WeightSwitchGatherSpec,
    require_mx_weight_format,
)
from ..registry import register_scheme

# CANN uses 36 to select FP8 E4M3FN output for situ_mx_quant.
SITU_MX_DST_TYPE_E4M3FN = 36


@register_scheme("W4A8_MXFP", "linear")
class AscendW4A8MXFPDynamicLinearMethod(AscendLinearScheme):
    """Linear method for Ascend W4A8_MXFP (Microscaling) quantization."""

    # Declares the full scheme so consumers (e.g. the MegaMoe shared-expert
    # weight collection) can tell this linear method apart from the W4A4MXFP
    # one, whose packed weight bytes are indistinguishable.
    quant_type: QuantType = QuantType.W4A8MXFP

    weight_switch_gather_specs = (
        WeightSwitchGatherSpec("weight"),
        WeightSwitchGatherSpec("weight_scale"),
    )
    weight_switch_output_gather_specs = (
        WeightSwitchGatherSpec("weight", gather_dim=1),
        WeightSwitchGatherSpec("weight_scale", gather_dim=1),
    )
    supports_weight_switch = True

    def __init__(self):
        require_mx_weight_format(WeightFormat.MXFP4)
        vllm_config = get_current_vllm_config()
        self.group_size = vllm_config.quant_config.quant_description.get("group_size", 32)

    @staticmethod
    def get_weight(input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}
        return params_dict

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, input_size // self.group_size, dtype=torch.uint8)
        return params_dict

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        if x.dim() != 2:
            return None
        quantized_x, dynamic_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        return PreparedLinearInput(quantized_x, dynamic_scale, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            assert x.scale is not None
            dynamic_scale = x.scale
            output_dtype = x.output_dtype
        elif isinstance(x, tuple):
            quantized_x, dynamic_scale = x
            output_dtype = torch.bfloat16
        else:
            quantized_x, dynamic_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            output_dtype = x.dtype

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=dynamic_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=output_dtype,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            group_sizes=[0, 0, self.group_size],
        )

        return output

    def process_weights_after_loading(self, layer):
        """Cast the weight to NZ format and reshape its scale for NPU inference.

        Records the original shapes and marks the layer transformed so
        ``restore_weights_for_rl_loading`` can reverse it before an RL reload.
        """
        if getattr(layer, "_mxfp4_transformed", False):
            return
        if not hasattr(layer, "_mxfp4_original_shapes"):
            layer._mxfp4_original_shapes = {
                "weight": tuple(layer.weight.data.shape),
                "weight_scale": tuple(layer.weight_scale.data.shape),
            }
        layer.weight.data = fp4_packed_nz().cast(layer.weight.data)
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        n, k = layer.weight_scale.shape
        layer.weight_scale.data = layer.weight_scale.data.reshape(n, k // 2, 2).transpose(-3, -2)
        layer._mxfp4_transformed = True

    def restore_weights_for_rl_loading(self, layer):
        """Undo the NZ/scale transform so the weight loader can reload ND weights.

        Reverses the transpose, casts the weight back to ND (format 2), and
        restores the scale's original shape.
        """
        if not getattr(layer, "_mxfp4_transformed", False):
            return
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        layer.weight.data = torch_npu.npu_format_cast(layer.weight.data, 2)
        orig_scale_shape = layer._mxfp4_original_shapes["weight_scale"]
        layer.weight_scale.data = layer.weight_scale.data.transpose(-3, -2).reshape(orig_scale_shape)
        layer._mxfp4_transformed = False


@register_scheme("W4A8_MXFP", "moe")
class AscendW4A8MXFPDynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoe method for Ascend W4A8_DYNAMIC."""

    supports_eplb = True
    quant_type: QuantType = QuantType.W4A8MXFP
    act_quant_type: torch.dtype = torch.float8_e4m3fn
    fused_activations = frozenset({"silu", "situ"})
    _defer_expert_storage = False

    def __init__(self):
        require_mx_weight_format(WeightFormat.MXFP4)
        vllm_config = get_current_vllm_config()
        self.group_size = vllm_config.quant_config.quant_description.get("group_size", 32)
        self.use_expert_weight_list = vllm_config.parallel_config.enable_eplb is True
        self._defer_expert_storage = envs_vllm.VLLM_RELOAD_MODE == "auto" and vllm_config.weight_transfer_config is None
        model_config = getattr(vllm_config, "model_config", None)
        is_draft = getattr(model_config, "runner_type", None) == "draft" and vllm_config.speculative_config is not None
        self._sleep_prefix = "draft." if is_draft else ""
        self._sleep_config = vllm_config.speculative_config.target_model_config if is_draft else model_config
        # Avoid keeping the model alive through its registered MoE runners.
        self._compilation_config = ref(vllm_config.compilation_config) if self._defer_expert_storage else None
        text = getattr(model_config, "hf_text_config", None)
        # This adapter owns the checkpoint layout used by V4.1 target and DSpark.
        self.deepgemm_packed_weights = (
            DeepGemmPackedWeights(num_shared_experts=getattr(text, "n_shared_experts", None) or 0)
            if self.group_size == 32 and is_deepseek_v41(text)
            else None
        )

    def validate_weight_shapes(self, layer: torch.nn.Module, intermediate_size_per_partition: int) -> None:
        # With 32-channel MXFP groups, routed GMM2 requires a reduction width
        # divisible by 64. Both SILU and SiTU feed this down projection.
        if self.group_size == 32 and intermediate_size_per_partition % 64:
            raise ValueError(
                "W4A8-MXFP4 routed expert kernels require the per-rank intermediate size "
                f"to be divisible by 64 for group size 32, but got {intermediate_size_per_partition}. "
                "Use expert parallelism (--enable-expert-parallel) or choose a tensor parallel size "
                "that leaves an aligned routed expert shard."
            )

    @staticmethod
    def get_weight(
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
        )
        param_dict["w2_weight"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
        )
        return param_dict

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, hidden_sizes // self.group_size, dtype=torch.uint8
        )

        param_dict["w2_weight_scale"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.uint8
        )
        return param_dict

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=self.quant_type,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
                mxfp_act_quant_type=torch.float8_e4m3fn,
                mxfp_weight_quant_type=torch_npu.float4_e2m1fn_x2,
                mxfp_scale_dtype=torch_npu.float8_e8m0fnu,
                mxfp_per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                mxfp_use_bf16=(x.dtype in [torch.bfloat16, torch.float8_e4m3fn]),
            ),
            quant_method=self,
        )

    @staticmethod
    def _megamoe_views(layer, field, dtype):
        tensors = getattr(layer, field)
        if torch.compiler.is_compiling():
            return [tensor.view(dtype) for tensor in tensors]
        # Expert slots have fixed layout. EPLB copies into their backing storage.
        # A weight reload or a replaced slot must rebuild the corresponding views.
        key = "_ascend_mc2_views_" + field
        cached = vars(layer).get(key)
        if cached is not None:
            sources, views = cached
            if len(sources) == len(tensors) and all(
                x is src and x.data_ptr() == view.data_ptr()
                for x, src, view in zip(tensors, sources, views, strict=True)
            ):
                return views
        views = [tensor.view(dtype) for tensor in tensors]
        setattr(layer, key, (tuple(tensors), views))
        return views

    def get_fused_mc2_weights(self, layer: torch.nn.Module) -> MoEWeights:
        if self.use_expert_weight_list:
            if _EXTRA_CTX.use_mega_moe:
                # SiTU keeps semantic FP4 on w13; MegaMoe needs packed bytes.
                # The views preserve EPLB updates. w2 is already packed uint8.
                w1 = self._megamoe_views(layer, "w13_weight_list", torch.uint8)
                w2 = layer.w2_weight_list
                # Reinterpret checkpoint bytes without copying: EPLB updates
                # the same scale storage that MegaMoe consumes.
                w1_scale = self._megamoe_views(layer, "w13_weight_scale_list", torch.float8_e8m0fnu)
                w2_scale = self._megamoe_views(layer, "w2_weight_scale_list", torch.float8_e8m0fnu)
            else:
                w1, w1_scale, w2, w2_scale = self._get_mlp_weights(layer)
            shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None) if _EXTRA_CTX.use_mega_moe else None
            shared = shared_fusion.weights if shared_fusion is not None else None
            return MoEWeights(
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                w1_scale_bias=None,
                w2_scale_bias=None,
                shared_w1=shared.w1 if shared else None,
                shared_w2=shared.w2 if shared else None,
                shared_w1_scale=shared.w1_scale if shared else None,
                shared_w2_scale=shared.w2_scale if shared else None,
            )
        return MoEWeights(
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w1_scale_bias=None,
            w2_scale_bias=None,
        )

    @staticmethod
    def _is_situ(layer: torch.nn.Module) -> bool:
        return getattr(layer, "activation", None) in (MoEActivation.SITU, "situ")

    @classmethod
    def _w13_cast_spec(cls, layer: torch.nn.Module) -> NzCastSpec:
        # SiTU needs the semantic FP4 dtype; ordinary GMM takes torch_npu's.
        return fp4_semantic_nz() if cls._is_situ(layer) else fp4_packed_nz()

    @classmethod
    def get_eplb_weight_views(cls, layer: torch.nn.Module) -> list:
        if getattr(layer, "_deepgemm_mega_moe", None) is not None:
            return [layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale]
        if hasattr(layer, "w13_weight_list"):
            # The expert weights are cast with parameters, so EPLB cannot
            # rebuild them without the same cast. The scales stay ND.
            return [
                EplbExpertTensorList(layer.w13_weight_list, cls._w13_cast_spec(layer)),
                EplbExpertTensorList(layer.w2_weight_list, fp4_packed_nz()),
                layer.w13_weight_scale_list,
                layer.w2_weight_scale_list,
            ]
        return [
            layer.w13_weight.transpose(1, 2),
            layer.w2_weight.transpose(1, 2),
            layer.w13_weight_scale.transpose(1, 2),
            layer.w2_weight_scale.transpose(1, 2),
        ]

    def _expert_reload_prefixes(self, layer: "AscendRoutedExperts") -> list[str]:
        prefixes = [layer.layer_name]
        # Validators run one layer at a time. Deferred Direct must check later
        # split layers of the same checkpoint before allocating the first layer.
        ckpt = getattr(layer.w13_weight, "_ckpt", None)
        config = self._compilation_config() if self._compilation_config is not None else None
        if ckpt is None or config is None:
            return prefixes
        for runner in config.static_forward_context.values():
            other = getattr(runner, "routed_experts", None)
            if other is layer or not hasattr(other, "w13_weight_list") or not hasattr(other, "_mxfp4_original_shapes"):
                continue
            other_ckpt = getattr(other.w13_weight, "_ckpt", None)
            if other_ckpt is not None and other_ckpt[0] is ckpt[0]:
                prefixes.append(other.layer_name)
        return prefixes

    def validate_weight_reload(self, layer: "AscendRoutedExperts") -> None:
        if not hasattr(layer, "w13_weight_list"):
            return
        # This is the same mapping the per-expert checkpoint loader consults.
        # A migrated slot can have the right shape and address but the wrong expert.
        if (
            layer.moe_config.moe_parallel_config.enable_eplb
            and getattr(layer, "_static_logical_to_local_slot", None) is None
        ):
            raise RuntimeError(
                "W4A8 MXFP4 weight reload requires fixed expert placement. "
                "Use static EPLB with an expert placement file or disable EPLB."
            )

        # The sender skips preserved parameters, but repacking reads all four tensors.
        patterns = getattr(self._sleep_config, "sleep_preserve_parameter_names", ())
        if patterns:
            for prefix in self._expert_reload_prefixes(layer):
                for name in layer._mxfp4_original_shapes:
                    full_name = f"{self._sleep_prefix}{prefix}.routed_experts.{name}"
                    if any(fnmatchcase(full_name, pattern) for pattern in patterns):
                        raise RuntimeError(
                            "W4A8 MXFP4 expert reload requires a full update, but "
                            f"sleep_preserve_parameter_names matches {full_name}."
                        )

        if self._defer_expert_storage:
            # Direct checks storage capacity before restoring the checkpoint layout.
            # Allocate only for an actual update, keeping the registered parameters,
            # loaders and zero-length runtime views intact until begin_direct_reload.
            for name, shape in layer._mxfp4_original_shapes.items():
                param = getattr(layer, name)
                if hasattr(param, "_ckpt") and param.untyped_storage().nbytes() == 0:
                    param.data = param.new_empty(shape).view(-1)[:0]

    def _process_expert_lists(self, layer: torch.nn.Module, w13_scale: torch.Tensor, w2_scale: torch.Tensor) -> None:
        """Build the canonical N-major slots once and refresh them in place on reload."""
        is_situ = self._is_situ(layer)
        sources = {
            "w13_weight": layer.w13_weight.data,
            "w2_weight": layer.w2_weight.data,
            "w13_weight_scale": w13_scale,
            "w2_weight_scale": w2_scale,
        }
        casts = {"w13_weight": self._w13_cast_spec(layer), "w2_weight": fp4_packed_nz()}
        # Validate all four lists before modifying any graph-visible slot. A
        # broadcastable shape change would otherwise silently corrupt experts.
        reloading = any(hasattr(layer, f"{name}_list") for name in sources)
        if reloading:
            for name, source in sources.items():
                slots = getattr(layer, f"{name}_list", None)
                if slots is None or len(slots) != source.size(0):
                    raise ValueError(f"{name} changed expert count across weight reloads")
                dtype = torch.float4_e2m1fn_x2 if is_situ and name == "w13_weight" else source.dtype
                for slot in slots:
                    if slot.shape != source.shape[1:] or slot.dtype != dtype or slot.device != source.device:
                        raise ValueError(f"{name} changed tensor schema across weight reloads")

        for name, source in sources.items():
            slots = getattr(layer, f"{name}_list") if reloading else []
            cast = casts.get(name)
            for index, expert in enumerate(source.unbind(0)):
                # TODO: Drop the byte copies when aclnnInplaceCopy supports
                # semantic FP4. Clone before attaching the SiTU dtype.
                if cast is not None:
                    expert = expert.clone()
                    if is_situ and name == "w13_weight":
                        expert = expert.view(torch.float4_e2m1fn_x2)
                    expert = cast.cast(expert)
                if reloading:
                    target = slots[index]
                    if expert.dtype == torch.uint8:
                        target.copy_(expert)
                    else:
                        target.view(torch.uint8).copy_(expert.view(torch.uint8))
                else:
                    slots.append(expert if cast is not None else expert.clone())
            if not reloading:
                setattr(layer, f"{name}_list", slots)

            param = getattr(layer, name)
            if self._defer_expert_storage and hasattr(param, "_ckpt"):
                # These ND tensors are never read by a kernel. In ordinary auto
                # inference avoid keeping a second copy alongside the NZ slots.
                param.data = param.new_empty(0)
            else:
                replace_parameter(layer, name, param.new_empty(0))

    def process_weights_after_loading(self, layer):
        """Cast MoE weights to NZ format and reshape their scales for NPU inference.

        Batched weights can be restored manually. Expert lists use vLLM's
        native reload lifecycle and its resettable guard.
        """
        if getattr(layer, "_mxfp4_transformed", False):
            return
        moe_config = getattr(layer, "moe_config", None)
        if getattr(moe_config, "deepgemm_mega_moe", False) is True:
            from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

            # The native packer consumes the original checkpoint weights and scales.
            layer._deepgemm_mega_moe = DeepGemmExperts(layer)
            layer._mxfp4_transformed = True
            return
        # MegaMoe and EPLB share one canonical, non-transposed NZ list.
        # Evaluate after distributed initialization, when the EP group exists.
        self.use_expert_weight_list = self.use_expert_weight_list or use_cann_megamoe(get_current_vllm_config())
        if self.use_expert_weight_list and getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if not hasattr(layer, "_mxfp4_original_shapes"):
            layer._mxfp4_original_shapes = {
                "w13_weight": tuple(layer.w13_weight.data.shape),
                "w13_weight_scale": tuple(layer.w13_weight_scale.data.shape),
                "w2_weight": tuple(layer.w2_weight.data.shape),
                "w2_weight_scale": tuple(layer.w2_weight_scale.data.shape),
            }
        g, n, k = layer.w13_weight_scale.shape
        w13_scale = layer.w13_weight_scale.data.reshape(g, n, k // 2, 2)
        g, n, k = layer.w2_weight_scale.shape
        # Keep padding local so Direct can recover the unpadded checkpoint
        # from the original parameter storage when using expert lists.
        w2_scale = layer.w2_weight_scale.data
        if k % 2 != 0:
            # A TP shard can leave intermediate_size_per_partition // group_size odd
            # (e.g. moe_intermediate_size=2304, group_size=32, tp_size=8 -> 9 groups).
            # The runtime consumes scale groups in pairs, so append one zero group;
            # the weight columns it would correspond to are already out of range.
            w2_scale = torch.nn.functional.pad(w2_scale, (0, 1), mode="constant", value=0)
            k += 1
        w2_scale = w2_scale.reshape(g, n, k // 2, 2)

        if self.use_expert_weight_list:
            self._process_expert_lists(layer, w13_scale, w2_scale)
            layer._already_called_process_weights_after_loading = True
            torch.npu.empty_cache()

        else:
            # Non-mega path (npu_grouped_matmul): format-cast to FRACTAL_NZ and
            # transpose to (in, out) so the packed FP4 K is interpreted correctly.
            w13 = layer.w13_weight.data
            if self._is_situ(layer):
                # The native GMSQ schema requires FP4 semantic dtype metadata.
                w13 = w13.view(torch.float4_e2m1fn_x2)
            layer.w13_weight.data = self._w13_cast_spec(layer).cast(w13)
            layer.w2_weight.data = fp4_packed_nz().cast(layer.w2_weight.data)
            layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
            layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
            layer.w13_weight_scale.data = w13_scale.transpose(-3, -2)
            layer.w2_weight_scale.data = w2_scale.transpose(-3, -2)
            layer._mxfp4_transformed = True

    def restore_weights_for_rl_loading(self, layer):
        """Undo the NZ/scale transform so the weight loader can reload ND weights.

        Reverses the transpose, casts the expert weights back to ND (format 2),
        and restores the scales' original shapes.
        """
        if hasattr(layer, "w13_weight_list"):
            raise RuntimeError(
                "Manual RL weight reload cannot restore MXFP4 expert lists. Use vLLM's reload lifecycle."
            )
        if not getattr(layer, "_mxfp4_transformed", False):
            return
        if hasattr(layer, "_deepgemm_mega_moe"):
            raise RuntimeError("RL weight reload cannot restore packed DeepGEMM MXFP4 weights.")
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
        layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight.data, 2)
        if getattr(layer, "activation", None) in (MoEActivation.SITU, "situ"):
            layer.w13_weight.data = layer.w13_weight.data.view(torch.uint8)
        layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight.data, 2)
        orig_shapes = layer._mxfp4_original_shapes
        layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(-3, -2).reshape(
            orig_shapes["w13_weight_scale"]
        )
        orig_w2_scale_shape = orig_shapes["w2_weight_scale"]
        w2_scale = layer.w2_weight_scale.data.transpose(-3, -2).reshape(*orig_w2_scale_shape[:-1], -1)
        # process_weights_after_loading may have appended one zero scale group to
        # reach an even count (see the k % 2 != 0 branch above); drop it here so
        # the reloaded weight matches the checkpoint's real, possibly-odd shape.
        layer.w2_weight_scale.data = w2_scale[..., : orig_w2_scale_shape[-1]].contiguous()
        layer._mxfp4_transformed = False

    def _get_mlp_weights(self, layer):
        if self.use_expert_weight_list:
            return (
                [weight.transpose(0, 1) for weight in layer.w13_weight_list],
                [scale.transpose(0, 1) for scale in layer.w13_weight_scale_list],
                [weight.transpose(0, 1) for weight in layer.w2_weight_list],
                [scale.transpose(0, 1) for scale in layer.w2_weight_scale_list],
            )
        return (
            [layer.w13_weight],
            [layer.w13_weight_scale],
            [layer.w2_weight],
            [layer.w2_weight_scale],
        )

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        layer = mlp_compute_input.layer
        assert layer is not None
        if (
            mlp_compute_input.activation == MoEActivation.SITU
            and mlp_compute_input.group_list_type in (0, 1)
            and self.group_size == 32
            and (mlp_compute_input.activation_situ_linear_beta or 0.0) > 0.0
        ):
            if self.use_expert_weight_list:
                w1 = layer.w13_weight_list
                w1_scale = layer.w13_weight_scale_list
            else:
                w1 = layer.w13_weight
                w1_scale = layer.w13_weight_scale
            hidden_states, out_scale, _ = DeviceOperator.npu_grouped_matmul_situ_quant(
                x=hidden_states,
                weight=w1,
                weight_scale=w1_scale,
                x_scale=pertoken_scale,
                group_list=mlp_compute_input.group_list,
                group_list_type=mlp_compute_input.group_list_type,
                beta=(
                    1.0 if mlp_compute_input.activation_situ_beta is None else mlp_compute_input.activation_situ_beta
                ),
                linear_beta=mlp_compute_input.activation_situ_linear_beta or 0.0,
                mxfp_quant_dtype=self.quant_type,
            )
            dispose_tensor(mlp_compute_input.hidden_states)
            return hidden_states, maybe_normalize_mxfp_scale_layout(out_scale)
        w1, w1_scale, _, _ = self._get_mlp_weights(layer)
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w1,
            scale=None,
            antiquant_scale=w1_scale,
            scale_dtype=None,
            per_token_scale=[pertoken_scale],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=torch.bfloat16,
        )[0]
        dispose_tensor(mlp_compute_input.hidden_states)
        if mlp_compute_input.activation == MoEActivation.SITU:
            # SituAndMul: run the dequantized gmm1 first, then fuse the situ
            # activation with MXFP output quantization (Kimi K3 SITU activation).
            from cann_ops_nn import situ_mx_quant

            hidden_states, swiglu_out_scale = situ_mx_quant(
                x=hidden_states,
                beta=1.0 if mlp_compute_input.activation_situ_beta is None else mlp_compute_input.activation_situ_beta,
                linear_beta=mlp_compute_input.activation_situ_linear_beta or 0.0,
                activate_left=True,
                dst_type=SITU_MX_DST_TYPE_E4M3FN,
            )
            return hidden_states, maybe_normalize_mxfp_scale_layout(swiglu_out_scale)

        # The `group_index` input for the `npu_swiglu_group_quant` operator
        # currently only supports the `count` type. In the current version, the
        # `npu_swiglu_group_quant` operator performs a summation calculation on
        # `group_index`. Therefore, under the cumsum type, the last value is directly taken
        # and Avoid executing two small operators.
        if mlp_compute_input.group_list_type == 0:
            group_index = mlp_compute_input.group_list[-1:]
        else:
            group_index = cumsum_group_list(mlp_compute_input.group_list, mlp_compute_input.group_list_type, 1)
        hidden_states, out_scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
            hidden_states,
            topk_weight=None,
            group_index=group_index,
            dst_type=torch.float8_e4m3fn,
            quant_mode=2,
            clamp_value=mlp_compute_input.swiglu_limit,
        )
        return hidden_states, maybe_normalize_mxfp_scale_layout(out_scale)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        layer = mlp_compute_input.layer
        assert layer is not None
        w1, w1_scale, _, _ = self._get_mlp_weights(layer)
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w1,
            scale=None,
            antiquant_scale=w1_scale,
            per_token_scale=[pertoken_scale],
            bias=None,
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            output_dtype=torch.bfloat16,
            scale_dtype=None,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
        )[0]
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
        return hidden_states, maybe_normalize_mxfp_scale_layout(dynamic_scale)

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        _, _, w2, w2_scale = self._get_mlp_weights(layer)
        input_dtype = mlp_compute_input.hidden_states.dtype
        use_bf16 = input_dtype in [torch.bfloat16, torch.float8_e4m3fn]
        output_dtype = (
            input_dtype
            if input_dtype in [torch.bfloat16, torch.float16]
            else (torch.bfloat16 if use_bf16 else torch.float16)
        )
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w2,
            scale=None,
            antiquant_scale=w2_scale,
            bias=None,
            per_token_scale=[act_out_scale],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            output_dtype=output_dtype,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
        )[0]


@register_scheme(FP8_METHOD, "ds_w4a8_moe")
class AscendW4A8MXFPDSDynamicFusedMoEMethod(AscendW4A8MXFPDynamicFusedMoEMethod):
    """FusedMoe method for DS original w4a8 mxfp quantization."""

    model_dtype = None
    quant_type: QuantType = QuantType.W4A8MXFP

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_sizes // self.group_size,
            dtype=torch.float8_e8m0fnu,
        )

        param_dict["w2_weight_scale"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.float8_e8m0fnu
        )
        return param_dict
