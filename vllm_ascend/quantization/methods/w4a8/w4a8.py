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

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_config import AscendFusionConfig, get_ascend_config
from vllm_ascend.ascend_forward_context import (
    _EXTRA_CTX,
    draft_megamoe_requires_mxfp,
    get_mrv2_draft_routing_config,
    use_cann_megamoe,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts  # noqa: F401
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    ASCEND_QUANTIZATION_METHOD,
    COMPRESSED_TENSORS_METHOD,
    dispose_tensor,
    maybe_trans_nz,
    transpose_expert_weight_last_two_dims,
)

from ..base import AscendLinearScheme, AscendMoEScheme, PreparedLinearInput, QuantType
from ..registry import register_scheme

ACL_FORMAT_FRACTAL_NZ_C0_16 = 50
_MODELSLIM_SCALE_BIAS_PARTITIONS = 16
_INT4_VALUES_PER_BYTE = 2
_INT4_VALUES_PER_INT32 = 8
_INT4_NZ_OUTPUT_ALIGNMENT = 64
_INT4_NZ_INPUT_ALIGNMENT = 16


def _is_cann17_gmm1_model(model_config) -> bool:
    hf = getattr(model_config, "hf_config", None)
    architectures = getattr(hf, "architectures", None)
    if not isinstance(architectures, (list, tuple)) or len(architectures) != 1:
        return False
    text = getattr(hf, "text_config", None) or getattr(model_config, "hf_text_config", None)
    model_types = (getattr(hf, "model_type", None), getattr(text, "model_type", None))
    dimensions = (
        getattr(text, "hidden_size", None),
        getattr(text, "moe_intermediate_size", None),
        getattr(text, "num_experts", None),
    )
    exp_types = ("qwen4_exp", "qwen4_exp_text")
    if architectures[0] == "Qwen4MoeForConditionalGeneration":
        # The compatibility loader normalizes Qwen4 MoE to Exp but keeps its architecture.
        return dimensions == (2048, 512, 256) and model_types in (("qwen4_moe", "qwen4_moe_text"), exp_types)
    # Qwen3.8 Flash-Next uses the Exp architecture, including its SHARED-AWQ checkpoint.
    return (
        architectures[0] == "Qwen4ExpForConditionalGeneration"
        and model_types == exp_types
        and dimensions == (2560, 640, 512)
    )


def _check_cann17_w13(layer) -> None:
    weight, scale = layer.w13_weight, layer.w13_weight_scale
    if weight.dtype != torch.int32 or weight.ndim != 3 or weight.storage_offset() != 0 or not weight.is_contiguous():
        raise ValueError("expected contiguous packed int32 w13 [E, K, N/8] with zero offset")
    if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ:
        raise ValueError("w13 must be FRACTAL_NZ")
    experts, k, packed_n = weight.shape
    n = packed_n * _INT4_VALUES_PER_INT32
    if min(experts, k, n) <= 0 or k % _INT4_NZ_INPUT_ALIGNMENT or n % _INT4_NZ_OUTPUT_ALIGNMENT:
        raise ValueError(f"invalid w13 shard E={experts}, K={k}, N={n}, require K % 16 == 0 and N % 64 == 0")
    # The C++ adapter reinterprets the int64 scale bits as ACL UINT64.
    if (
        scale.device != weight.device
        or scale.dtype != torch.int64
        or scale.shape != (experts, n)
        or not scale.is_contiguous()
    ):
        raise ValueError("expected contiguous int64 w13_weight_scale [E, N]")
    assist = getattr(layer, "w13_scale_bias", None)
    # Both supported A8W4 loaders provide the MSD correction. An empty first
    # batch cannot establish that subsequent nonempty calls can omit it.
    if (
        not isinstance(assist, torch.Tensor)
        or assist.device != weight.device
        or assist.dtype != torch.float32
        or assist.shape != (experts, n)
        or not assist.is_contiguous()
    ):
        raise ValueError(
            "Unsupported A8W4 input: weight_assist_matrix requires contiguous float32 w13_scale_bias [E, N]. "
            "The legacy operator may also reject missing or invalid assist at execution."
        )


@register_scheme("W4A8_DYNAMIC", "moe")
class AscendW4A8DynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoE method for Ascend W4A8_DYNAMIC.

    This method supports two MoE weight formats: one generated by
    msModelSlim and one generated by LLM-Compressor. Only per-channel weight quantization
    is supported; per-group quantization is rejected at init time.

    The names below use ``L`` for the layer index, ``E`` for the expert
    index, ``num_experts`` for the routed expert count, ``hidden_sizes``
    for the hidden dimension, ``moe_intermediate_size`` for the expert
    intermediate dimension, and ``tp_size`` for tensor parallel size.

    Original MoE layer weights generated by msModelSlim:

    - ``model.layers.L.mlp.experts.E.gate_proj.weight``:
      ``torch.int8``, ``[moe_intermediate_size // 2, hidden_sizes]``.
      Each int8 element stores two packed 4-bit weight values along the
      output dimension.
    - ``model.layers.L.mlp.experts.E.up_proj.weight``:
      ``torch.int8``, ``[moe_intermediate_size // 2, hidden_sizes]``.
    - ``model.layers.L.mlp.experts.E.down_proj.weight``:
      ``torch.int8``, ``[hidden_sizes // 2, moe_intermediate_size]``.
    - Each linear also has ``weight_scale`` and ``weight_offset``:
      ``torch.float32``, ``[out_features, 1]``.
    - Each linear also has ``scale_bias``: ``torch.float32``,
      ``[moe_intermediate_size, 1]`` for ``gate_proj`` and ``up_proj``,
      and ``[hidden_sizes, 16 // tp_size]`` for ``down_proj``.

    Original MoE layer weights generated by LLM-Compressor:

    - ``model.layers.L.mlp.experts.E.gate_proj.weight``:
      ``torch.int8``, ``[moe_intermediate_size, hidden_sizes]``.
    - ``model.layers.L.mlp.experts.E.up_proj.weight``:
      ``torch.int8``, ``[moe_intermediate_size, hidden_sizes]``.
    - ``model.layers.L.mlp.experts.E.down_proj.weight``:
      ``torch.int8``, ``[hidden_sizes, moe_intermediate_size]``.
    - Each linear also has ``weight_scale``: ``torch.bfloat16``,
      ``[out_features, 1]``.

    During loading, ``gate_proj`` and ``up_proj`` are fused into ``w13``
    and ``down_proj`` is loaded as ``w2``. Before
    :meth:`process_weights_after_loading`, their logical shapes are:

    - msModelSlim: ``w13_weight`` ``torch.int8``,
      ``[num_experts, moe_intermediate_size, hidden_sizes]``; and
      ``w2_weight`` ``torch.int8``,
      ``[num_experts, hidden_sizes // 2, moe_intermediate_size]``.
    - LLM-Compressor: ``w13_weight`` ``torch.int8``,
      ``[num_experts, 2 * moe_intermediate_size, hidden_sizes]``; and
      ``w2_weight`` ``torch.int8``,
      ``[num_experts, hidden_sizes, moe_intermediate_size]``.

    After processing, ``apply`` passes these tensors to the fused MoE
    operator:

    - ``w13_weight``: ``torch.int32``,
      ``[num_experts, hidden_sizes, moe_intermediate_size // 4]``.
    - ``w2_weight``: ``torch.int32``,
      ``[num_experts, moe_intermediate_size, hidden_sizes // 8]``.
    - ``w13_scale_bias``: ``torch.float32``,
      ``[num_experts, 2 * moe_intermediate_size]``.
    - ``w2_scale_bias``: ``torch.float32``,
      ``[num_experts, hidden_sizes]``.
    - ``w13_weight_scale``: ``torch.int64``,
      ``[num_experts, 2 * moe_intermediate_size]``.
    - ``w2_weight_scale``: ``torch.int64``,
      ``[num_experts, 1, hidden_sizes]``.
    """

    supports_eplb = True
    # Declare the quantization type for this scheme
    quant_type: QuantType = QuantType.W4A8
    act_quant_type: torch.dtype = torch.int8
    fused_activations = frozenset({"silu", "situ"})
    # Weight-only reload helpers can skip __init__ and have no model owner.
    _gmm1_backend = "custom18"
    _gmm1_fusion_enabled = False
    _cann17_gmm1: Callable | None = None

    def __init__(self):
        vllm_config = get_current_vllm_config()
        # MRV2 loads draft experts under the target VllmConfig. Bind the owner
        # now so later weight processing and graph capture cannot switch models.
        owner = get_mrv2_draft_routing_config() or vllm_config
        fusion = AscendFusionConfig.from_vllm_config(owner)
        self._gmm1_backend = fusion.resolved_gmm1_backend
        # Selection and SiLU dispatch must agree even when another model populated the global fusion cache.
        self._gmm1_fusion_enabled = fusion.fusion_ops_gmmswigluquant
        if self._gmm1_backend == "auto" and not _is_cann17_gmm1_model(getattr(owner, "model_config", None)):
            self._gmm1_backend = "custom18"

        group_size = vllm_config.quant_config.quant_description.get("group_size", 0)
        if group_size > 0:
            raise ValueError(
                "The current weights use Per‑Group quantization, which is no longer supported. Please "
                "switch to Per‑Channel quantized weights."
            )

        # Only per-channel W4A8 is supported, this parameter will be removed soon.
        self.is_per_channel_weight = True
        self.quant_method = vllm_config.quant_config.get_name()
        parallel_config = vllm_config.parallel_config
        if parallel_config.enable_expert_parallel:
            self.tp_size = 1
        else:
            self.tp_size = (
                get_tensor_model_parallel_world_size()
                * parallel_config.data_parallel_size
                * parallel_config.prefill_context_parallel_size
            )
        self.use_expert_weight_list = vllm_config.parallel_config.enable_eplb is True
        if self.quant_method == ASCEND_QUANTIZATION_METHOD:
            if self.tp_size > _MODELSLIM_SCALE_BIAS_PARTITIONS:
                raise ValueError(f"The current weight does not support moe part tp>{_MODELSLIM_SCALE_BIAS_PARTITIONS}.")
            if _MODELSLIM_SCALE_BIAS_PARTITIONS % self.tp_size != 0:
                raise ValueError(
                    f"ModelSlim W4A8 MoE TP size ({self.tp_size}) must divide {_MODELSLIM_SCALE_BIAS_PARTITIONS}."
                )

        try:
            device_group = get_mc2_group().device_group
            # TODO: Try local_rank = ep_group.rank_in_group
            local_rank = torch.distributed.get_rank(group=device_group)
            backend = device_group._get_backend(torch.device("npu"))
            self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
        except AttributeError:
            self.moe_all_to_all_group_name = ""

    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        # Note: compressed‑tensors: one int4 per int8; modelslim: packs two int4 into one int8
        if self.quant_method == COMPRESSED_TENSORS_METHOD:
            w13_output_size = 2 * intermediate_size_per_partition
            w2_output_size = hidden_sizes
        else:
            w13_output_size = intermediate_size_per_partition
            w2_output_size = hidden_sizes // _INT4_VALUES_PER_BYTE
        param_dict["w13_weight"] = torch.empty(num_experts, w13_output_size, hidden_sizes, dtype=torch.int8)
        param_dict["w2_weight"] = torch.empty(
            num_experts, w2_output_size, intermediate_size_per_partition, dtype=torch.int8
        )
        return param_dict

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        if self.quant_method == COMPRESSED_TENSORS_METHOD:
            return self.get_dynamic_quant_param_compressed_tensors(
                num_experts, intermediate_size_per_partition, hidden_sizes
            )
        else:
            return self.get_dynamic_quant_param_modelslim(num_experts, intermediate_size_per_partition, hidden_sizes)

    def get_dynamic_quant_param_compressed_tensors(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.bfloat16
        )
        param_dict["w2_weight_scale"] = torch.empty(num_experts, hidden_sizes, 1, dtype=torch.bfloat16)
        return param_dict

    def get_dynamic_quant_param_modelslim(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
        )
        param_dict["w13_weight_offset"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
        )
        param_dict["w2_weight_scale"] = torch.empty(num_experts, hidden_sizes, 1, dtype=torch.float32)
        param_dict["w2_weight_offset"] = torch.empty(num_experts, hidden_sizes, 1, dtype=torch.float32)
        param_dict["w13_scale_bias"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
        )
        param_dict["w2_scale_bias"] = torch.empty(
            num_experts, hidden_sizes, _MODELSLIM_SCALE_BIAS_PARTITIONS // self.tp_size, dtype=torch.float32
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
                is_per_channel_weight=self.is_per_channel_weight,
            ),
            quant_method=self,
        )

    @staticmethod
    def get_eplb_weight_views(layer: torch.nn.Module) -> list:
        if hasattr(layer, "w13_weight_list"):
            weights = [
                layer.w13_weight_list,
                layer.w2_weight_list,
                layer.w13_weight_scale_list,
                layer.w2_weight_scale_list,
            ]
            w13_scale_bias = layer.w13_scale_bias_list
            w2_scale_bias = layer.w2_scale_bias_list
            if (w13_scale_bias is None) != (w2_scale_bias is None):
                raise RuntimeError(
                    "W4A8 EPLB requires w13_scale_bias_list and w2_scale_bias_list to be present or absent together."
                )
            if w13_scale_bias is not None:
                weights.extend([w13_scale_bias, w2_scale_bias])
            return weights

        weights = [
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        ]
        w13_scale_bias = getattr(layer, "w13_scale_bias", None)
        w2_scale_bias = getattr(layer, "w2_scale_bias", None)
        if (w13_scale_bias is None) != (w2_scale_bias is None):
            raise RuntimeError("W4A8 EPLB requires w13_scale_bias and w2_scale_bias to be present or absent together.")
        if w13_scale_bias is not None:
            weights.extend([w13_scale_bias, w2_scale_bias])
        return weights

    @staticmethod
    def reduce_scale_bias_modelslim(scale_bias: torch.Tensor) -> torch.Tensor:
        """Sum modelslim's per-group scale_bias into one value per output channel."""
        return scale_bias.transpose(-2, -1).contiguous().sum(-2)

    @staticmethod
    def _process_scale(scale: torch.Tensor) -> torch.Tensor:
        """Convert a checkpoint scale into the transposed int64 bit pattern npu_grouped_matmul reads (CPU)."""
        scale_np = scale.transpose(-2, -1).to(torch.float32).contiguous().cpu().numpy()
        scale_np.dtype = np.uint32
        return torch.from_numpy(scale_np.astype(np.int64))

    @staticmethod
    def w13_scale_to_runtime(scale: torch.Tensor) -> torch.Tensor:
        """Convert w13's per-channel scale into flat int64 bits with the group dim squeezed (CPU)."""
        scale = AscendW4A8DynamicFusedMoEMethod._process_scale(scale)
        if scale.dim() > 1 and scale.shape[1] == 1:
            scale = scale.squeeze(1)
        return scale

    def _pack_to_int32(self, weight: torch.Tensor):
        # pack 4 int8(int4*2) to int32, because in pytorch, we need to use int32 to represent int4
        packed_bytes_per_int32 = _INT4_VALUES_PER_INT32 // _INT4_VALUES_PER_BYTE
        assert weight.shape[-1] % packed_bytes_per_int32 == 0, (
            f"the last dim of weight needs to be divided by {packed_bytes_per_int32} but got shape {weight.shape}"
        )
        return weight.view(torch.int32).contiguous()

    def _pack_int4_to_int8(self, weight: torch.Tensor) -> torch.Tensor:
        shape = weight.shape
        weight = weight.reshape(-1, _INT4_VALUES_PER_BYTE)
        weight0 = weight[:, :1]
        weight1 = weight[:, 1:]
        weight1_4 = torch.bitwise_left_shift(weight1, 4)
        weight2_4 = weight0 & 0b00001111
        weight_add = torch.bitwise_or(weight1_4, weight2_4)
        # The clone() call is used to break the view chain
        return weight_add.reshape(shape[:-1] + (shape[-1] // _INT4_VALUES_PER_BYTE,)).clone()

    def process_weights_after_loading(self, layer):
        if self.quant_method == COMPRESSED_TENSORS_METHOD:
            self.process_weights_after_loading_compressed_tensors(layer)
        else:
            self.process_weights_after_loading_modelslim(layer)
        # The W4A8 MoE kernels require NZ, including in batch-invariant mode.
        # Keep this operator requirement local; other weights retain their policy.
        layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight.data, ACL_FORMAT_FRACTAL_NZ)
        layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight.data, ACL_FORMAT_FRACTAL_NZ)
        tensor_names = (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_scale_bias",
            "w2_scale_bias",
        )
        vllm_config = get_current_vllm_config()
        use_mega_moe = not draft_megamoe_requires_mxfp() and use_cann_megamoe(vllm_config)
        if self.use_expert_weight_list:
            for tensor_name in tensor_names:
                tensor = getattr(layer, tensor_name)
                expert_list = [expert.clone() for expert in tensor.data.unbind(dim=0)]
                if tensor_name in ("w13_scale_bias", "w2_scale_bias") and use_mega_moe:
                    expert_list = [expert.to(torch.float32) for expert in expert_list]
                setattr(layer, f"{tensor_name}_list", expert_list)
                delattr(layer, tensor_name)
        elif use_mega_moe:
            # The non-fused prefill path reads the stacked weights; the
            # per-expert lists are views over the same storage.
            layer.cann_mega_moe_w13_weight_list = list(layer.w13_weight.data.unbind(dim=0))
            layer.cann_mega_moe_w2_weight_list = list(layer.w2_weight.data.unbind(dim=0))

            layer.cann_mega_moe_w13_weight_scale_list = [
                t.reshape(-1) for t in layer.w13_weight_scale.data.unbind(dim=0)
            ]
            layer.cann_mega_moe_w2_weight_scale_list = [t.reshape(-1) for t in layer.w2_weight_scale.data.unbind(dim=0)]
            layer.cann_mega_moe_w13_scale_bias_list = [
                t.reshape(-1).to(torch.float32) for t in layer.w13_scale_bias.data.unbind(dim=0)
            ]
            layer.cann_mega_moe_w2_scale_bias_list = [
                t.reshape(-1).to(torch.float32) for t in layer.w2_scale_bias.data.unbind(dim=0)
            ]
            # Same storage as the int8 views, only the dtype differs.
            layer.w13_weight.data = self._pack_to_int32(layer.w13_weight.data)
            layer.w2_weight.data = self._pack_to_int32(layer.w2_weight.data)
        else:
            layer.w13_weight.data = self._pack_to_int32(layer.w13_weight.data)
            layer.w2_weight.data = self._pack_to_int32(layer.w2_weight.data)

        self._cann17_gmm1 = self._select_cann17_gmm1(layer)

    def _select_cann17_gmm1(self, layer) -> Callable | None:
        """Resolve once per weight load, before eager execution or ACL graph capture."""
        backend = self._gmm1_backend
        if backend == "custom18":
            return None

        try:
            # Keep the sharded SiLU correctness guard in supports_fused_activation (#25901).
            if not self._gmm1_fusion_enabled or self.tp_size != 1:
                raise ValueError("requires MoE TP=1 and fusion_ops_gmmswigluquant enabled")
            if self.use_expert_weight_list:
                raise ValueError("EPLB weight lists are unsupported")
            # Active LoRA batches return from apply_moe_mlp before the fused activation branch.
            if getattr(layer.moe_config, "is_lora_enabled", False):
                raise ValueError("standalone GMM1 requires MoE LoRA disabled")
            # Fused MC2 can bypass apply_moe_mlp altogether, depending on the batch.
            if getattr(layer.moe_config, "ep_size", 1) > 1 and get_ascend_config().enable_fused_mc2:
                raise ValueError("multi-rank EP requires enable_fused_mc2=0 for standalone GMM1")
            if layer.activation not in (MoEActivation.SILU, "silu") or (layer.moe_config.swiglu_limit or 0.0) != 0:
                raise ValueError("requires SiLU with swiglu_limit=0")
            _check_cann17_w13(layer)
            op = torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz_v2_cann
            probe = torch.ops._C_ascend.is_cann17_weight_nz_v2_available
            if not callable(op) or not callable(probe):
                raise RuntimeError("CANN 17-argument GMM1 bindings are not callable")
            if not probe():
                raise RuntimeError("CANN 17-argument WeightNzV2 symbols unavailable")
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            if backend == "cann17":
                raise RuntimeError(f"gmm1_backend=cann17 cannot be used: {exc}") from exc
            logger.warning_once("W4A8 GMM1 keeping existing dispatch: %s", str(exc))
            return None

        logger.info_once("Selected CANN 17-argument WeightNzV2 for W4A8 GMM1")
        return op

    def process_weights_after_loading_compressed_tensors(self, layer):
        layer.w13_weight.data = transpose_expert_weight_last_two_dims(layer.w13_weight.data)
        layer.w2_weight.data = transpose_expert_weight_last_two_dims(layer.w2_weight.data)

        def update_bias_compressed_tensors(weight: torch.Tensor, scale: torch.Tensor):
            group_num, k, n = weight.shape
            scale = scale.transpose(1, 2).contiguous()
            scale = scale.reshape(group_num, -1, n)
            bias = 8 * (weight.to(torch.float32) * scale).sum(axis=1)
            return bias

        w13_bias = update_bias_compressed_tensors(layer.w13_weight.data, layer.w13_weight_scale.data)
        w2_bias = update_bias_compressed_tensors(layer.w2_weight.data, layer.w2_weight_scale.data)
        replace_parameter(layer, "w13_scale_bias", w13_bias)
        replace_parameter(layer, "w2_scale_bias", w2_bias)

        # Keep w2's scale unsqueezed for npu_grouped_matmul.
        layer.w13_weight_scale.data = self.w13_scale_to_runtime(layer.w13_weight_scale.data).npu()
        layer.w2_weight_scale.data = self._process_scale(layer.w2_weight_scale.data).npu()

        # Packs 2 int4 into 1 int8 on-the-fly to mirror the modelslim path
        layer.w13_weight.data = self._pack_int4_to_int8(layer.w13_weight.data)
        layer.w2_weight.data = self._pack_int4_to_int8(layer.w2_weight.data)

    def _get_mlp_weights(self, layer):
        """Return (w1, w1_scale, w2, w2_scale) in the standard MLP layout."""
        if self.use_expert_weight_list:
            return (
                [w.view(torch.int32) for w in layer.w13_weight_list],
                layer.w13_weight_scale_list,
                [w.view(torch.int32) for w in layer.w2_weight_list],
                layer.w2_weight_scale_list,
            )
        return (
            [layer.w13_weight],
            [layer.w13_weight_scale],
            [layer.w2_weight],
            [layer.w2_weight_scale],
        )

    def _get_mlp_scale_bias(self, layer):
        if self.use_expert_weight_list:
            return layer.w13_scale_bias_list, layer.w2_scale_bias_list
        w1_scale_bias = getattr(layer, "w13_scale_bias", None)
        w2_scale_bias = getattr(layer, "w2_scale_bias", None)
        if w1_scale_bias is not None:
            w1_scale_bias = [w1_scale_bias]
        if w2_scale_bias is not None:
            w2_scale_bias = [w2_scale_bias]
        return w1_scale_bias, w2_scale_bias

    def _maybe_convert_group_list(self, mlp_compute_input):
        """scale_bias prelude: group_list 0->1 conversion and output dtype."""
        group_list = mlp_compute_input.group_list
        group_list_type = mlp_compute_input.group_list_type
        if group_list_type == 0:
            group_list = torch.cat([group_list[:1], torch.diff(group_list, dim=0)])
            group_list_type = 1
        return group_list, group_list_type

    def get_fused_mc2_weights(self, layer):
        """Normalized weight payload for the FUSED_MC2 comm path."""
        use_mega_moe = _EXTRA_CTX.use_mega_moe
        shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None) if use_mega_moe else None
        shared = shared_fusion.weights if shared_fusion is not None else None

        if self.use_expert_weight_list:
            if use_mega_moe:
                return MoEWeights(
                    w1=layer.w13_weight_list,
                    w2=layer.w2_weight_list,
                    w1_scale=[t.reshape(-1) for t in layer.w13_weight_scale_list],
                    w2_scale=[t.reshape(-1) for t in layer.w2_weight_scale_list],
                    w1_scale_bias=[t.reshape(-1) for t in layer.w13_scale_bias_list],
                    w2_scale_bias=[t.reshape(-1) for t in layer.w2_scale_bias_list],
                    shared_w1=shared.w1 if shared is not None else None,
                    shared_w2=shared.w2 if shared is not None else None,
                    shared_w1_scale=shared.w1_scale if shared is not None else None,
                    shared_w2_scale=shared.w2_scale if shared is not None else None,
                )
            else:
                return MoEWeights(
                    w1=[w.view(torch.int32) for w in layer.w13_weight_list],
                    w2=[w.view(torch.int32) for w in layer.w2_weight_list],
                    w1_scale=layer.w13_weight_scale_list,
                    w2_scale=layer.w2_weight_scale_list,
                    w1_scale_bias=layer.w13_scale_bias_list,
                    w2_scale_bias=layer.w2_scale_bias_list,
                )
        if use_mega_moe:
            return MoEWeights(
                w1=layer.cann_mega_moe_w13_weight_list,
                w1_scale=layer.cann_mega_moe_w13_weight_scale_list,
                w2=layer.cann_mega_moe_w2_weight_list,
                w2_scale=layer.cann_mega_moe_w2_weight_scale_list,
                w1_scale_bias=layer.cann_mega_moe_w13_scale_bias_list,
                w2_scale_bias=layer.cann_mega_moe_w2_scale_bias_list,
                shared_w1=shared.w1 if shared is not None else None,
                shared_w2=shared.w2 if shared is not None else None,
                shared_w1_scale=shared.w1_scale if shared is not None else None,
                shared_w2_scale=shared.w2_scale if shared is not None else None,
            )
        return MoEWeights(
            w1=[layer.w13_weight],
            w2=[layer.w2_weight],
            w1_scale=[layer.w13_weight_scale],
            w2_scale=[layer.w2_weight_scale],
            w1_scale_bias=[layer.w13_scale_bias.detach()] if hasattr(layer, "w13_scale_bias") else None,
            w2_scale_bias=[layer.w2_scale_bias.detach()] if hasattr(layer, "w2_scale_bias") else None,
        )

    @staticmethod
    def _apply_gmm1_situ_quant(
        *,
        x: torch.Tensor,
        weight: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        group_list: torch.Tensor,
        group_list_type: int,
        weight_scale: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        x_scale: torch.Tensor,
        beta: float,
        linear_beta: float,
        weight_assist_matrix: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ):
        first_weight = weight[0] if isinstance(weight, (list, tuple)) else weight
        # Both native NZ storage tags (FRACTAL_NZ and FRACTAL_NZ_C0_16) use the NZ entry.
        op = (
            torch.ops._C_ascend.gmm1_situ_quant_weight_nz
            if torch_npu.get_npu_format(first_weight) in (ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_FRACTAL_NZ_C0_16)
            else torch.ops._C_ascend.gmm1_situ_quant
        )
        if isinstance(weight, (list, tuple)):
            op = op.list
        return op(
            x=x,
            weight=weight,
            weight_scale=weight_scale,
            weight_assist_matrix=weight_assist_matrix,
            bias=None,
            x_scale=x_scale,
            smooth_scale=None,
            group_list=group_list.to(torch.int64),
            dequant_mode=0,
            dequant_dtype=0,
            quant_mode=0,
            group_list_type=group_list_type,
            tuning_config=None,
            beta=beta,
            linear_beta=linear_beta,
        )

    def supports_fused_activation(self, activation: MoEActivation | str) -> bool:
        if not super().supports_fused_activation(activation):
            return False
        activation = MoEActivation(activation)
        if activation == MoEActivation.SILU:
            return self._gmm1_fusion_enabled and self.tp_size <= 1
        if activation == MoEActivation.SITU:
            return get_current_hardware_profile().supports(HardwareCapability.GMM1_SITU_QUANT_MSD)
        return True

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        layer = mlp_compute_input.layer
        w1, w1_scale, _, _ = self._get_mlp_weights(layer)
        bias1, _ = self._get_mlp_scale_bias(layer)
        group_list, group_list_type = self._maybe_convert_group_list(mlp_compute_input)

        if mlp_compute_input.activation == MoEActivation.SITU:
            hidden_states, out_scale = self._apply_gmm1_situ_quant(
                x=hidden_states,
                weight=w1 if self.use_expert_weight_list else w1[0],
                weight_scale=w1_scale if self.use_expert_weight_list else w1_scale[0],
                weight_assist_matrix=bias1[0] if bias1 is not None and not self.use_expert_weight_list else bias1,
                x_scale=pertoken_scale,
                group_list=group_list,
                group_list_type=group_list_type,
                beta=1.0 if mlp_compute_input.activation_situ_beta is None else mlp_compute_input.activation_situ_beta,
                linear_beta=mlp_compute_input.activation_situ_linear_beta or 0.0,
            )
            dispose_tensor(mlp_compute_input.hidden_states)
            return hidden_states, out_scale

        if self._cann17_gmm1 is not None:
            if group_list_type != 1:
                raise ValueError("CANN 17-argument GMM1 requires per-expert counts (group_list_type=1)")
            hidden_states, swiglu_out_scale = self._cann17_gmm1(
                x=hidden_states,
                weight=w1,
                weight_scale=w1_scale,
                weight_assist_matrix=bias1,
                bias=None,
                x_scale=pertoken_scale,
                smooth_scale=None,
                group_list=group_list.to(torch.int64),
                dequant_mode=0,
                dequant_dtype=0,
                quant_mode=0,
                quant_dtype=0,
                group_list_type=group_list_type,
                tuning_config=None,
            )
        else:
            hidden_states, swiglu_out_scale = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
                x=hidden_states,
                weight=w1,
                weight_scale=w1_scale,
                x_scale=pertoken_scale,
                group_list=group_list,
                weight_assist_matrix=bias1,
                dequant_mode=0,
                group_list_type=group_list_type,
                swiglu_limit=mlp_compute_input.swiglu_limit,
            )
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states, swiglu_out_scale

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        layer = mlp_compute_input.layer
        w1, w1_scale, _, _ = self._get_mlp_weights(layer)
        bias1, _ = self._get_mlp_scale_bias(layer)
        group_list, group_list_type = self._maybe_convert_group_list(mlp_compute_input)
        # W4A8 only supports per-channel weights (is_per_channel_weight is
        # always True), so the A8W4 gmm scale must always be in [E, 1, N]
        # layout (unsqueeze -2); otherwise the kernel tiling treats the
        # flattened per-channel scale as the quant group count and computes
        # out-of-bounds memory addresses. The scale dtype is already unified
        # by _process_scale() at load time, so unsqueeze(-2) (a zero-copy
        # view) is the only runtime work needed here.
        scale = [item.unsqueeze(-2) for item in w1_scale]
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w1 if isinstance(w1, list) else [w1],
            scale=scale,
            bias=bias1,
            per_token_scale=[pertoken_scale],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=torch.bfloat16,
        )[0]
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return torch_npu.npu_dynamic_quant(hidden_states, dst_type=torch.int8)

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        _, _, w2, w2_scale = self._get_mlp_weights(mlp_compute_input.layer)
        _, bias2 = self._get_mlp_scale_bias(mlp_compute_input.layer)
        group_list, group_list_type = self._maybe_convert_group_list(mlp_compute_input)
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w2,
            scale=w2_scale,
            bias=bias2,
            per_token_scale=[act_out_scale],
            split_item=2,
            group_list_type=group_list_type,
            group_type=0,
            group_list=group_list,
            output_dtype=torch.bfloat16,
        )[0]

    def process_weights_after_loading_modelslim(self, layer):
        layer.w13_weight.data = transpose_expert_weight_last_two_dims(layer.w13_weight.data)
        layer.w2_weight.data = transpose_expert_weight_last_two_dims(layer.w2_weight.data)

        # Keep w2's scale unsqueezed for npu_grouped_matmul.
        layer.w13_weight_scale.data = self.w13_scale_to_runtime(layer.w13_weight_scale.data).npu()
        layer.w2_weight_scale.data = self._process_scale(layer.w2_weight_scale.data).npu()

        if getattr(layer, "w13_scale_bias", None) is not None:
            layer.w13_scale_bias.data = self.reduce_scale_bias_modelslim(layer.w13_scale_bias.data)
        layer.w2_scale_bias.data = self.reduce_scale_bias_modelslim(layer.w2_scale_bias.data)


@register_scheme("W4A8_DYNAMIC", "linear")
class AscendW4A8DynamicLinearMethod(AscendLinearScheme):
    """ModelSlim symmetric INT4 weights and dynamic per-token INT8 inputs.

    Checkpoints pack two output channels into each INT8 element, giving
    weight [N / 2, K], FP32 scales/offsets [N, 1], and scale_bias [N, 1].
    Row-parallel layers store 16 partial scale_bias sums along K. The
    existing Linear adapter shards these partial sums before post-loading.
    """

    act_quant_type: torch.dtype = torch.int8

    def __init__(self):
        quant_config = get_current_vllm_config().quant_config
        if quant_config.get_name() != ASCEND_QUANTIZATION_METHOD:
            raise ValueError("W4A8 INT Linear currently requires ModelSlim checkpoints.")
        if quant_config.quant_description.get("group_size", 0) > 0:
            raise ValueError("W4A8 INT Linear supports per-channel weights, not per-group weights.")

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        if output_size % _INT4_VALUES_PER_INT32:
            raise ValueError("W4A8 INT Linear output partition size must be divisible by 8.")
        return {
            "weight": torch.empty(output_size // _INT4_VALUES_PER_BYTE, input_size, dtype=torch.int8),
            "_packed_dim": 0,
            "_packed_factor": _INT4_VALUES_PER_BYTE,
        }

    def get_perchannel_param(self, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return {
            "weight_scale": torch.empty(output_size, 1, dtype=torch.float32),
            "weight_offset": torch.empty(output_size, 1, dtype=torch.float32),
        }

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        if layer_type == "row":
            tp_size = get_tensor_model_parallel_world_size()
            if _MODELSLIM_SCALE_BIAS_PARTITIONS % tp_size:
                raise ValueError("ModelSlim W4A8 INT RowParallel Linear TP size must divide 16.")
            return {
                "scale_bias": torch.empty(
                    output_size, _MODELSLIM_SCALE_BIAS_PARTITIONS // tp_size, dtype=torch.float32
                ),
                "_input_dim": 1,
            }
        return {"scale_bias": torch.empty(output_size, 1, dtype=torch.float32)}

    def prepare_input_for_overlap(self, layer: torch.nn.Module, x: torch.Tensor) -> PreparedLinearInput | None:
        if x.dim() != 2:
            return None
        quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)
        return PreparedLinearInput(quantized_x, pertoken_scale, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        if isinstance(x, PreparedLinearInput):
            assert x.scale is not None
            input_shape = x.quantized.shape
            output_dtype = x.output_dtype
            # CANN A8W4 rewrites its INT8 input. Shared prepared inputs must
            # survive multiple projections and repeated graph executions.
            quantized_x = x.quantized.reshape(-1, input_shape[-1]).clone()
            pertoken_scale = x.scale.reshape(-1)
        else:
            input_shape = x.shape
            output_dtype = x.dtype
            if x.numel() == 0:
                return x.new_empty((*input_shape[:-1], layer.weight_scale.numel()))
            quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(
                x.reshape(-1, input_shape[-1]), dst_type=self.act_quant_type
            )

        output_shape = (*input_shape[:-1], layer.weight_scale.numel())
        if quantized_x.numel() == 0:
            return torch.empty(output_shape, dtype=output_dtype, device=quantized_x.device)
        # Use the per-channel A8W4 GMM interface for a single Linear group.
        # The current quant_matmul fake implementation assumes per-group A8W4 scales.
        group_list = torch.full((1,), quantized_x.shape[0], dtype=torch.int64, device=quantized_x.device)
        output = torch_npu.npu_grouped_matmul(
            x=[quantized_x],
            weight=[layer.weight],
            scale=[layer.weight_scale.reshape(1, 1, -1)],
            bias=[layer.scale_bias.reshape(1, -1)],
            per_token_scale=[pertoken_scale],
            group_list=group_list,
            group_list_type=1,
            group_type=0,
            split_item=2,
            output_dtype=output_dtype,
        )[0]
        # The GMM bias compensates the A8W4 activation shift; a model bias is
        # independent of the per-token scale and must be added afterwards.
        if bias is not None:
            output.add_(bias)
        return output.reshape(output_shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.device.type == "meta":
            return
        weight_offset = layer.weight_offset.detach().cpu()
        if torch.any(weight_offset != 0).item():
            raise ValueError("W4A8 INT Linear only supports symmetric weight offsets.")
        # Materialize the 3D single-group tensor before NZ conversion. A view
        # retains the 2D storage descriptor and triggers an unsupported TransData.
        packed_weight = layer.weight.data.transpose(0, 1).unsqueeze(0).contiguous()
        # INT4 NZ requires K divisible by 16 and N divisible by 64. Keep ND
        # for smaller TP partitions, such as the QSA indexer (N=80 at TP8).
        if (
            packed_weight.shape[1] % _INT4_NZ_INPUT_ALIGNMENT == 0
            and layer.weight_scale.numel() % _INT4_NZ_OUTPUT_ALIGNMENT == 0
        ):
            packed_weight = maybe_trans_nz(packed_weight)
        layer.weight.data = packed_weight.view(torch.int32)
        layer.weight_scale_fp32 = layer.weight_scale.data.flatten().to(torch.float32).contiguous()
        # CANN A8W4 consumes the FP32 scale bits in the low half of INT64.
        layer.weight_scale.data = layer.weight_scale_fp32.view(torch.int32).to(torch.int64)
        layer.weight_offset.data = layer.weight_offset.data.flatten()
        layer.scale_bias.data = layer.scale_bias.data.sum(dim=1).contiguous()
