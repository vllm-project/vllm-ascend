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

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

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
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    FP8_METHOD,
    dispose_tensor,
    is_deepseek_v41,
    is_internal_npu_format,
    maybe_trans_nz,
)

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
        """Prepare the packed linear weight and scale, respecting weight_nz_mode.

        Records the original shapes and marks the layer transformed so
        ``restore_weights_for_rl_loading`` can reverse it before an RL reload.
        """
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if not hasattr(layer, "_mxfp4_original_shapes"):
            layer._mxfp4_original_shapes = {
                "weight": tuple(layer.weight.data.shape),
                "weight_scale": tuple(layer.weight_scale.data.shape),
            }
        layer.weight.data = maybe_trans_nz(layer.weight.data, **fp4_packed_nz().cast_kwargs())
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        n, k = layer.weight_scale.shape
        layer.weight_scale.data = layer.weight_scale.data.reshape(n, k // 2, 2).transpose(-3, -2)
        layer._already_called_process_weights_after_loading = True

    def restore_weights_for_rl_loading(self, layer):
        """Restore the packed ND weight and scale to their checkpoint layouts."""
        if not getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        if is_internal_npu_format(layer.weight.data):
            layer.weight.data = torch_npu.npu_format_cast(layer.weight.data, ACL_FORMAT_FRACTAL_ND)
        orig_scale_shape = layer._mxfp4_original_shapes["weight_scale"]
        layer.weight_scale.data = layer.weight_scale.data.transpose(-3, -2).reshape(orig_scale_shape)
        layer._already_called_process_weights_after_loading = False


@register_scheme("W4A8_MXFP", "moe")
class AscendW4A8MXFPDynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoe method for Ascend W4A8_DYNAMIC."""

    supports_eplb = True
    quant_type: QuantType = QuantType.W4A8MXFP
    act_quant_type: torch.dtype = torch.float8_e4m3fn
    fused_activations = frozenset({"silu", "situ"})

    def __init__(self):
        require_mx_weight_format(WeightFormat.MXFP4)
        vllm_config = get_current_vllm_config()
        self.group_size = vllm_config.quant_config.quant_description.get("group_size", 32)
        self.use_expert_weight_list = vllm_config.parallel_config.enable_eplb is True
        text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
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
            w1=self._gmm_weight(layer.w13_weight),
            w2=self._gmm_weight(layer.w2_weight),
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w1_scale_bias=None,
            w2_scale_bias=None,
        )

    @staticmethod
    def _gmm_weight(weight: torch.Tensor) -> torch.Tensor:
        # Only direct reload has a stable NZ allocation behind an ND parameter.
        view = getattr(weight, "_mxfp4_gmm", None)
        return view if view is not None else weight.transpose(1, 2)

    @staticmethod
    def _is_situ(layer: torch.nn.Module) -> bool:
        return getattr(layer, "activation", None) in (MoEActivation.SITU, "situ")

    @classmethod
    def _w13_cast_spec(cls, layer: torch.nn.Module) -> NzCastSpec:
        # SiTU needs the semantic FP4 dtype; ordinary GMM takes torch_npu's.
        return fp4_semantic_nz() if cls._is_situ(layer) else fp4_packed_nz()

    @staticmethod
    def _prepare_batched_weight_layout(weight: torch.nn.Parameter, spec: NzCastSpec) -> None:
        """Keep contiguous NZ storage and, for direct reload, its checkpoint alias."""
        checkpoint = weight.data
        cast_input = checkpoint
        if spec.input_dtype == torch.float4_e2m1fn_x2:
            cast_input = checkpoint.view(torch.float4_e2m1fn_x2)
        nz_weight = spec.cast(cast_input)

        reload_target = getattr(weight, "_mxfp4_nz", None)
        if reload_target is not None:
            reload_target.copy_(nz_weight)
            return

        if hasattr(weight, "_ckpt"):
            # Direct reload writes expert shards through an ND view of the same storage on Ascend 950.
            nz_storage = nz_weight.untyped_storage()
            weight.data = checkpoint.new_empty(0).set_(
                nz_storage[: checkpoint.nbytes], 0, checkpoint.shape, checkpoint.stride()
            )
            weight._mxfp4_nz = nz_weight
            weight._mxfp4_gmm = nz_weight.transpose(1, 2)
        else:
            weight.data = nz_weight

    @staticmethod
    def _restore_batched_weight_layout(weight: torch.nn.Parameter) -> None:
        """Restore the packed ND checkpoint weight and discard its inference views."""
        nz_weight = getattr(weight, "_mxfp4_nz", weight.data)
        checkpoint = torch_npu.npu_format_cast(nz_weight, ACL_FORMAT_FRACTAL_ND)
        weight.data = checkpoint.view(torch.uint8)

        if hasattr(weight, "_mxfp4_nz"):
            del weight._mxfp4_nz
            del weight._mxfp4_gmm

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
            getattr(layer.w13_weight, "_mxfp4_nz", layer.w13_weight),
            getattr(layer.w2_weight, "_mxfp4_nz", layer.w2_weight),
            layer.w13_weight_scale.transpose(1, 2),
            layer.w2_weight_scale.transpose(1, 2),
        ]

    def process_weights_after_loading(self, layer):
        """Cast MoE weights to NZ format and reshape their scales for NPU inference.

        vLLM restores checkpoint metadata and clears the guard on reload.
        Callers managing the load themselves use ``restore_weights_for_rl_loading``.
        Expert-list weights are intentionally not reversible for RL reload.
        """
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        moe_config = getattr(layer, "moe_config", None)
        if getattr(moe_config, "deepgemm_mega_moe", False) is True:
            from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

            # The native packer consumes the original checkpoint weights and scales.
            layer._deepgemm_mega_moe = DeepGemmExperts(layer)
            layer._already_called_process_weights_after_loading = True
            return
        # MegaMoe and EPLB share one canonical, non-transposed NZ list.
        # Evaluate after distributed initialization, when the EP group exists.
        self.use_expert_weight_list = self.use_expert_weight_list or use_cann_megamoe(get_current_vllm_config())
        if not hasattr(layer, "_mxfp4_original_shapes"):
            layer._mxfp4_original_shapes = {
                "w13_weight": tuple(layer.w13_weight.data.shape),
                "w13_weight_scale": tuple(layer.w13_weight_scale.data.shape),
                "w2_weight": tuple(layer.w2_weight.data.shape),
                "w2_weight_scale": tuple(layer.w2_weight_scale.data.shape),
            }
        if not self.use_expert_weight_list and hasattr(layer.w13_weight, "_ckpt"):
            # Direct reload would repack preserved NZ bytes as checkpoint data.
            for pattern in get_current_vllm_config().model_config.sleep_preserve_parameter_names:
                if any(
                    fnmatchcase(f"{layer.layer_name}.routed_experts.{name}", pattern)
                    for name in layer._mxfp4_original_shapes
                ):
                    raise AssertionError(f"MXFP4 direct reload cannot preserve expert parameters matching {pattern!r}.")
        g, n, k = layer.w13_weight_scale.shape
        layer.w13_weight_scale.data = layer.w13_weight_scale.data.reshape(g, n, k // 2, 2)
        g, n, k = layer.w2_weight_scale.shape
        if k % 2 != 0:
            # A TP shard can leave intermediate_size_per_partition // group_size odd
            # (e.g. moe_intermediate_size=2304, group_size=32, tp_size=8 -> 9 groups).
            # The runtime consumes scale groups in pairs, so append one zero group;
            # the weight columns it would correspond to are already out of range.
            layer.w2_weight_scale.data = torch.nn.functional.pad(
                layer.w2_weight_scale.data, (0, 1), mode="constant", value=0
            )
            k += 1
        layer.w2_weight_scale.data = layer.w2_weight_scale.data.reshape(g, n, k // 2, 2)

        if self.use_expert_weight_list:
            is_situ = self._is_situ(layer)
            # One definition behind both the cast and what get_eplb_weight_views
            # reports, so the two cannot drift apart.
            w13_cast_spec = self._w13_cast_spec(layer)

            layer.w13_weight_list = []
            for weight in layer.w13_weight.data.unbind(dim=0):
                # aclnnInplaceCopy does not support DT_FLOAT4_E2M1. Clone the
                # packed bytes while the tensor is still uint8, then attach
                # the semantic FP4 dtype required by the SiTU operator.
                expert_weight = weight.clone()
                if is_situ:
                    expert_weight = expert_weight.view(torch.float4_e2m1fn_x2)

                layer.w13_weight_list.append(w13_cast_spec.cast(expert_weight))
            layer.w2_weight_list = [
                fp4_packed_nz().cast(weight.clone()) for weight in layer.w2_weight.data.unbind(dim=0)
            ]
            # GMM-SiTU consumes contiguous N-major expert lists. Ordinary GMM
            # gets zero-copy transposed views from _get_mlp_weights.
            layer.w13_weight_scale_list = [scale.clone() for scale in layer.w13_weight_scale.data.unbind(dim=0)]
            layer.w2_weight_scale_list = [scale.clone() for scale in layer.w2_weight_scale.data.unbind(dim=0)]
            del layer.w13_weight
            del layer.w2_weight
            del layer.w13_weight_scale
            del layer.w2_weight_scale
            torch.npu.empty_cache()

        else:
            self._prepare_batched_weight_layout(layer.w13_weight, self._w13_cast_spec(layer))
            self._prepare_batched_weight_layout(layer.w2_weight, fp4_packed_nz())
            layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(-3, -2)
            layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(-3, -2)
        layer._already_called_process_weights_after_loading = True

    def restore_weights_for_rl_loading(self, layer):
        """Undo the NZ/scale transform so the weight loader can reload ND weights.

        Casts the expert weights back to ND, reverses the scale transpose,
        and restores the scales' original shapes.
        """
        if not getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if hasattr(layer, "_deepgemm_mega_moe"):
            raise RuntimeError("RL weight reload cannot restore packed DeepGEMM MXFP4 weights.")
        if self.use_expert_weight_list:
            raise RuntimeError("RL weight reload is not supported with W4A8-MXFP expert lists (EPLB or MegaMoe).")

        self._restore_batched_weight_layout(layer.w13_weight)
        self._restore_batched_weight_layout(layer.w2_weight)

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
        layer._already_called_process_weights_after_loading = False

    def _get_mlp_weights(self, layer):
        if self.use_expert_weight_list:
            return (
                [weight.transpose(0, 1) for weight in layer.w13_weight_list],
                [scale.transpose(0, 1) for scale in layer.w13_weight_scale_list],
                [weight.transpose(0, 1) for weight in layer.w2_weight_list],
                [scale.transpose(0, 1) for scale in layer.w2_weight_scale_list],
            )
        return (
            [self._gmm_weight(layer.w13_weight)],
            [layer.w13_weight_scale],
            [self._gmm_weight(layer.w2_weight)],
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
                w1 = self._gmm_weight(layer.w13_weight)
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
