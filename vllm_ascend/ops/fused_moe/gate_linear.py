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

from __future__ import annotations

import torch
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.linear import AscendReplicatedLinear

_TINY_M_GEMV_MAX_M = 16
_TINY_M_GEMV_MIN_K = 256
_TINY_M_GEMV_MAX_K = 12288


def _use_ascendc_tiny_m_gemv() -> bool:
    """Use direct AscendC Cube GEMV for tiny-M BF16->FP32 routing on A2/A3."""
    if is_950():
        return False
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    return ops_ns is not None and hasattr(ops_ns, "tiny_m_bf16_gemv")


def _ascend_gate_linear_bf16_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        1 <= x.shape[0] <= _TINY_M_GEMV_MAX_M
        and x.is_contiguous()
        and weight.is_contiguous()
        and _use_ascendc_tiny_m_gemv()
    ):
        return torch.ops._C_ascend.tiny_m_bf16_gemv(x, weight, True)
    return torch.mm(x, weight.t(), out_dtype=torch.float32)


def _ascend_gate_linear_bf16_fp32_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=torch.float32, device=x.device)


direct_register_custom_op(
    op_name="ascend_gate_linear_bf16_fp32",
    op_func=_ascend_gate_linear_bf16_fp32,
    fake_impl=_ascend_gate_linear_bf16_fp32_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class AscendGateLinear(GateLinear):
    """Ascend GateLinear: NPU counterpart of upstream's GEMM dispatch.

    Upstream tiers 1-3 are CUDA/ROCm cuteDSL kernels (unavailable on NPU);
    this override adds an NPU AscendC tiny-M Cube tier and keeps tier 4 and
    the tier 5 fallback:

    - Tier 1 (A2/A3): direct AscendC pure-AIC Cube GEMV/GEMM
      (``_C_ascend.tiny_m_bf16_gemv`` with ``out_fp32=True``) for tiny decode
      batches (``1 <= M <= 16``) with contiguous BF16 weights
      (``256 <= K <= 12288``, ``K % 256 == 0``, ``N % 16 == 0``), wrapped in a
      custom op so dynamic-M ``torch.compile`` graphs do not specialize on M.
    - Tier 4: bf16 x bf16 with fp32 accumulation via torch.mm's out_dtype
      epilogue (aclnnMm MatMulV3 on NPU, cf. the cuBLAS/hipBLASLt epilogue
      upstream dispatches to). Each bf16 x bf16 product has at most 16
      significant bits and is exact in the fp32 accumulator, so for
      bf16-origin operands this is numerically equivalent to the fp32
      upcast path, and ~6x faster at decode-time router shapes (e.g.
      K=7168 / N=896 on Kimi K3).
    - Tier 5: the ReplicatedLinear fallback with upstream's dtype
      semantics: for unquantized gates, cast x to the weight dtype,
      compute, cast the output to out_dtype. Quantized gates keep the
      activation dtype: their weight is stored packed (uint8 for MXFP4,
      int8 for W8A8), and their quant method does the activation
      quantization itself.

    ``out_dtype`` defaults to fp32 on NPU when the model passes None
    (upstream leaves None and computes natively): the fp32-logits
    contract keeps downstream NPU topk kernels on their validated path
    and lets bf16-weight models (upstream DeepSeek-V2 / GLM5Next wiring)
    take tier 4 directly.

    A forced fp32 router stays fp32: models opt in explicitly via
    params_dtype=torch.float32 or force_fp32_compute (e.g. MiniMax-M3).
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        out_dtype: torch.dtype | None = None,
        params_dtype: torch.dtype | None = None,
        force_fp32_compute: bool = False,
        skip_bias_add: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        return_bias: bool = True,
    ):
        # Mirror upstream GateLinear.__init__: with no NPU specialized
        # kernel available, force_fp32_compute means storing the weight in
        # fp32 so the fallback tier computes in fp32.
        if force_fp32_compute:
            params_dtype = torch.float32
        AscendReplicatedLinear.__init__(
            self,
            input_size,
            output_size,
            bias=bias,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
        )
        # Quantized gates store their weight in a packed dtype (uint8 for
        # MXFP4, int8 for W8A8) instead of the activation dtype, so the
        # tier-5 cast below is only valid for unquantized gates. This
        # mirrors the guard in upstream GateLinear's ReplicatedLinear
        # fallback. AscendUnquantizedLinearMethod subclasses the upstream
        # UnquantizedLinearMethod, so this also covers layers that stay
        # unquantized because the checkpoint has no entry for them.
        self.is_unquantized = isinstance(self.quant_method, UnquantizedLinearMethod)
        # NPU default: fp32 logits when out_dtype is None (see class
        # docstring); out_dtype is immutable afterwards.
        self.out_dtype = out_dtype if out_dtype is not None else torch.float32

    def forward(self, x: torch.Tensor):
        # Tier 1 / Tier 4: bf16 x bf16 -> fp32 accumulation. Eligibility mirrors
        # upstream: bf16 weight (i.e. no fp32 upcast requested), fp32
        # out_dtype, no bias (torch.mm has no bias term).
        if (
            self.weight.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
            and self.bias is None
        ):
            if (
                _use_ascendc_tiny_m_gemv()
                and x.device.type == "npu"
                and self.weight.device == x.device
                and x.ndim == 2
                and self.weight.ndim == 2
                and x.shape[1] == self.weight.shape[1]
                and _TINY_M_GEMV_MIN_K <= self.weight.shape[1] <= _TINY_M_GEMV_MAX_K
                and self.weight.shape[1] % 256 == 0
                and self.weight.shape[0] >= 16
                and self.weight.shape[0] % 16 == 0
            ):
                output = torch.ops.vllm.ascend_gate_linear_bf16_fp32(x, self.weight)
            else:
                output = torch.mm(x, self.weight.t(), out_dtype=torch.float32)
            return output if not self.return_bias else (output, None)
        # Tier 5: cast x to the weight dtype, compute, cast the output to
        # out_dtype (upstream fallback semantics; out_dtype is always set
        # after __init__). Quantized gates must keep the activation dtype:
        # their weight dtype is the packed storage dtype, not a compute
        # dtype, and the quant method quantizes the activation itself.
        if self.is_unquantized and x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        base_output = ReplicatedLinear.forward(self, x)
        output_bias = None
        if isinstance(base_output, tuple):
            output, output_bias = base_output
        else:
            output = base_output
        if output.dtype != self.out_dtype:
            output = output.to(self.out_dtype)
        return output if not self.return_bias else (output, output_bias)
