# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend backends for upstream fused collective + GEMM layers."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import torch_npu
from vllm.distributed import get_tp_group
from vllm.logger import logger
from vllm.model_executor.kernels.linear.mmrs import MMRSFactory, MMRSKernel
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.model_executor.layers.linear import RowParallelLinear


class AscendMMReduceScatterMMRSKernel(MMRSKernel):
    """Fused BF16 GEMM + reduce-scatter on `npu_mm_reduce_scatter_base`."""

    SUPPORTED_TP_SIZES = (2, 4, 8)
    MIN_K = 256
    MAX_K = 65535

    def __init__(
        self,
        *,
        min_tokens: int = 256,
        max_tokens: int = 16384,
        attention_layer_name: str | None = None,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        # A model with per-layer attention metadata can register a subclass
        # that supplies its metadata key without changing the layer dispatch.
        self.attention_layer_name = attention_layer_name

    @classmethod
    def can_implement(cls, layer: "RowParallelLinear", vllm_config: "VllmConfig") -> bool:
        if layer.reduce_results or not layer.input_is_parallel or layer.disable_tp:
            return False
        if layer.bias is not None or layer.tp_size not in cls.SUPPORTED_TP_SIZES:
            return False
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            return False
        weight = getattr(layer, "weight", None)
        if (
            weight is None
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or weight.shape[0] != layer.output_size
            or layer.output_size <= 0
            or not cls.MIN_K <= weight.shape[1] < cls.MAX_K
        ):
            return False
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return False
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_BF16):
            return False

        transfer = vllm_config.kv_transfer_config
        if transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer:
            # A pure decode node never runs an eligible prefill batch.
            return False
        if vllm_config.lora_config is not None:
            return False
        parallel = vllm_config.parallel_config
        return parallel.prefill_context_parallel_size == 1 and parallel.decode_context_parallel_size == 1

    def initialize(self, layer: "RowParallelLinear", vllm_config: "VllmConfig") -> bool:
        # Weight loading and format conversion finish after layer construction,
        # so should_run reads the live weight rather than caching its layout.
        self._layer = layer
        if self.attention_layer_name is None and layer.prefix.endswith(".o_proj"):
            self.attention_layer_name = layer.prefix.removesuffix("o_proj") + "attn"
        return True

    def should_run(self, x: torch.Tensor, forward_context: "ForwardContext | None") -> bool:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[0] == 0
            or not self.min_tokens <= x.shape[0] < self.max_tokens
        ):
            return False
        if forward_context is None:
            return False
        metadata = forward_context.attn_metadata
        if isinstance(metadata, dict):
            if self.attention_layer_name is None:
                return False
            metadata = metadata.get(self.attention_layer_name)
        # Missing metadata includes dummy/profile runs. Decode and mixed
        # batches stay on the unfused path, including FULL_DECODE_ONLY capture.
        if metadata is None or getattr(metadata, "num_prefills", 0) <= 0 or getattr(metadata, "num_decodes", None) != 0:
            return False
        return self._weight_supported(x)

    def _weight_supported(self, x: torch.Tensor) -> bool:
        weight = self._layer.weight
        return (
            weight.ndim == 2
            and weight.dtype == torch.bfloat16
            and weight.shape == (self._layer.output_size, x.shape[1])
            and weight.is_contiguous()
            and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND
        )

    def __call__(self, x: torch.Tensor, layer: "RowParallelLinear") -> torch.Tensor:
        logger.info_once("Layer MMRS fused path active")
        # Padding bias-free input rows produces the same shard as padding the
        # GEMM result before a regular sequence-parallel reduce-scatter. Keep
        # that padded shard; SP callers track its tail rows until unsharding.
        padding = (-x.shape[0]) % layer.tp_size
        if padding:
            x = F.pad(x, (0, 0, 0, padding))
        # The native op accepts a transposed x2 view. initialize precedes weight
        # loading and format conversion, so recreate it from the live weight.
        return DeviceOperator.npu_mm_reduce_scatter_base(
            x.contiguous(),
            layer.weight.t(),
            self._hcom(),
            layer.tp_size,
            reduce_op="sum",
        )

    @staticmethod
    def _hcom() -> str:
        """Read the current communicator in case the TP group was restored."""
        tp_group = get_tp_group()
        backend = tp_group.device_group._get_backend(torch.device("npu"))
        hcom: str = backend.get_hccl_comm_name(tp_group.rank_in_group)
        return hcom


MMRSFactory.register(AscendMMReduceScatterMMRSKernel)
