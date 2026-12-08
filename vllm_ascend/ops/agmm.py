# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic W8A8 column projection owning its sequence AllGather."""

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.forward_context import is_forward_context_available
from vllm.logger import logger

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather
from vllm_ascend.ops.linear_op import CustomColumnParallelOp
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


class SequenceParallelW8A8AllGatherMMOp(CustomColumnParallelOp):
    """Return full, padded token rows on both fused and fallback paths.

    Per-token quantization operates on complete hidden rows, so quantizing
    the local SP shard before AllGather is equivalent to quantizing after
    gathering. The native AIV operator gathers the local token scales too.
    The weight stays column-sharded: every rank uses its own [K, N] INT8
    weight and per-channel scale. The model installs this op only on full-
    attention QKV and trims padding after projection. FFN uses plain AllGather.

    The model supplies a minimum global M (the gathered, padded row count).
    Dispatch depends on tensor shapes, including during graph capture, so a
    captured graph replays the same path. Small batches gather before the
    original quantized projection, regardless of their scheduling phase.
    """

    SUPPORTED_TP_SIZES = (2, 4)
    MIN_K = 256
    MAX_K = 65535

    def __init__(self, layer, attention_layer_name: str, *, min_tokens: int = 1):
        super().__init__(layer)
        self.update_attrs()
        self.attention_layer_name = attention_layer_name
        self.min_tokens = min_tokens
        self._static_reason = self._find_static_reason()
        self.hcom = None
        if self._static_reason is None:
            backend = self.comm_group.device_group._get_backend(torch.device("npu"))
            self.hcom = backend.get_hccl_comm_name(self.tp_rank)
            logger.info_once("Layer W8A8 AGMM enabled for %s", self.prefix)
        else:
            logger.info_once("Layer W8A8 AGMM disabled for %s: %s", self.prefix, self._static_reason)

    @staticmethod
    def supports_quant_method(method) -> bool:
        scheme = getattr(method, "quant_method", None)
        return isinstance(scheme, AscendW8A8DynamicLinearMethod) and scheme.act_quant_type == torch.int8

    @staticmethod
    def _int8_interface_available() -> bool:
        if not callable(getattr(torch_npu, "npu_all_gather_base_mm", None)):
            return False
        try:
            schema = torch.ops.npu.npu_all_gather_base_mm.default._schema
        except AttributeError:
            return False
        names = {arg.name for arg in schema.arguments}
        return {"x1_scale", "x2_scale", "gather_output", "output_dtype", "comm_mode"} <= names

    def _find_static_reason(self) -> str | None:
        if self.layer.custom_op is not None:
            raise ValueError("AGMM must not replace an existing custom column op")
        if self.gather_output or self.layer.disable_tp:
            raise ValueError("AGMM requires a TP column projection without output gather")
        if not self.supports_quant_method(self.quant_method):
            return "requires dynamic per-token W8A8 INT8 quantization"
        if self.bias is not None:
            return "only bias-free projections are supported"
        if self.tp_size not in self.SUPPORTED_TP_SIZES:
            return "requires TP size 2 or 4"
        if not self._int8_interface_available():
            return "the torch_npu AGMM interface does not expose INT8 scale parameters"
        if not get_current_hardware_profile().supports(HardwareCapability.ALL_GATHER_MM_INT8):
            return "hardware does not support INT8 AllGather Matmul"
        config = get_current_vllm_config()
        if config.lora_config is not None:
            return "LoRA owns the projection weights"
        if (
            config.parallel_config.prefill_context_parallel_size != 1
            or config.parallel_config.decode_context_parallel_size != 1
        ):
            return "context parallelism owns the TP group"
        return None

    @torch.compiler.assume_constant_result
    def _get_weight_format(self) -> int:
        """Specialize compiled graphs to the loaded weight's storage format."""
        return int(torch_npu.get_npu_format(self.layer.weight))

    def _can_fuse(self, x: torch.Tensor) -> bool:
        if self._static_reason is not None or not is_forward_context_available():
            return False
        if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16) or x.shape[0] == 0:
            return False
        if x.shape[0] * self.tp_size < self.min_tokens:
            return False
        if not self.MIN_K <= x.shape[1] < self.MAX_K:
            return False
        weight, scale = self.layer.weight, self.layer.weight_scale
        local_n = self.layer.output_size_per_partition
        return (
            weight.ndim == 2
            and weight.dtype == torch.int8
            and tuple(weight.shape) == (x.shape[1], local_n)
            and local_n > 0
            and weight.is_contiguous()
            and self._get_weight_format() in (ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ)
            and tuple(scale.shape) in ((local_n,), (1, local_n))
            and scale.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    def apply_impl(self, input_: torch.Tensor):
        assert self.quant_method is not None
        if not self._can_fuse(input_):
            gathered = sp_all_gather(input_)
            bias = None if self.skip_bias_add else self.layer.bias
            output = self.quant_method.apply(self.layer, gathered, bias)
        else:
            prepared = self.quant_method.quant_method.prepare_input_for_overlap(self.layer, input_)
            assert prepared is not None and prepared.scale is not None
            logger.info_once("Layer W8A8 AGMM fused path active for %s", self.prefix)
            # AIV requires gather_output=True even though these two callers
            # only consume the projected result. Do not retry a failed collective.
            output, _ = DeviceOperator.npu_all_gather_base_mm(
                prepared.quantized.contiguous(),
                self.layer.weight,
                self.hcom,
                self.tp_size,
                x1_scale=prepared.scale.reshape(-1, 1).contiguous(),
                x2_scale=self.layer.weight_scale.float().reshape(1, -1).contiguous(),
                output_dtype=prepared.output_dtype,
                gather_output=True,
                comm_mode="aiv",
            )
        return output, self.layer.bias if self.skip_bias_add else None
