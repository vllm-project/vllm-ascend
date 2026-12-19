# SPDX-License-Identifier: Apache-2.0
"""A5 expert-range GEMM1 kernels; no device work is done at module import."""

from __future__ import annotations

import torch


class HomeGmmRange:
    """Launch selected experts into their original rows of one shared output.

    Counts remain on device. The native kernels derive global input, scale and
    output offsets from all preceding groups, including unselected ones.
    """

    def __init__(self):
        self.cores = torch.ops._C_ascend.moonep_home_gmm_core_count()

    @staticmethod
    def _check_inputs(x, weight, counts, out, begin, end):
        if x.device.type not in ("npu", "privateuseone"):
            raise ValueError("Range GEMM requires NPU tensors")
        if x.ndim != 2 or out.ndim != 2 or weight.ndim != 3:
            raise ValueError("Expected X[M,K], W[E,...], output[M,N]")
        if counts.dtype != torch.int64 or counts.ndim != 1 or not counts.is_contiguous():
            raise ValueError("Counts must be a contiguous device int64 vector")
        if counts.numel() != weight.shape[0] or not 0 <= begin <= end <= counts.numel():
            raise ValueError("Invalid expert range or count/weight group mismatch")
        if any(t.device != x.device for t in (weight, counts, out)):
            raise ValueError("Range GEMM tensors must be on the same device")
        if out.dtype != torch.bfloat16 or not x.is_contiguous() or not out.is_contiguous():
            raise ValueError("Expected contiguous X and BF16 output")
        if out.shape[0] != x.shape[0]:
            raise ValueError("Output must preserve the complete dispatched row capacity")

    def mxfp4(self, x, weight, weight_scale, x_scale, counts, out, begin, end):
        import torch_npu  # Lazy: import/module inspection must not initialize NPU.

        self._check_inputs(x, weight, counts, out, begin, end)
        k, n, groups = x.shape[1], out.shape[1], counts.numel()
        if x.dtype != torch.float8_e4m3fn or weight.dtype != torch.uint8:
            raise ValueError("MXFP4 range requires FP8 activations and packed uint8 FP4 weights")
        if torch_npu.get_npu_format(weight) != 50 or k % 128 or n % 128:
            raise ValueError("MXFP4 range requires aligned A5 NZ weights")
        if weight.numel() != groups * k * n // 2:
            raise ValueError("Packed FP4 weight size does not match K,N")
        if weight_scale.numel() * weight_scale.element_size() != groups * n * (k // 32):
            raise ValueError("Weight MX scale payload size mismatch")
        if x_scale.numel() * x_scale.element_size() != x.shape[0] * (k // 32):
            raise ValueError("Activation MX scale payload size mismatch")
        if weight_scale.device != x.device or x_scale.device != x.device:
            raise ValueError("MX scales must be on the same NPU")
        # CANN's MX basic block consumes raw [N,K/32] weight-scale bytes.
        # DSV4 exposes those bytes as a transposed [K/64,N,2] ND view; do not
        # silently accept a materialized transpose with a different byte order.
        expected_shape = (groups, k // 64, n, 2)
        expected_stride = (n * (k // 32), 2, k // 32, 1)
        if (
            tuple(weight_scale.shape) != expected_shape
            or tuple(weight_scale.stride()) != expected_stride
            or weight_scale.element_size() != 1
        ):
            raise ValueError("Expected DSV4 raw N-major MX weight scales")
        if not x_scale.is_contiguous() or x_scale.element_size() != 1:
            raise ValueError("Expected contiguous byte-sized token MX scales")
        if begin != end:
            config = (k, n, groups, begin, end, self.cores)
            torch.ops._C_ascend.moonep_home_gmm(x, weight, weight_scale, x_scale, counts, config, False, False, out)

    def bf16(self, x, weight, counts, out, begin, end):
        import torch_npu

        self._check_inputs(x, weight, counts, out, begin, end)
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("BF16 range requires BF16 input and weights")
        k, n = x.shape[1], out.shape[1]
        if weight.numel() != counts.numel() * k * n or k % 16 or n % 16:
            raise ValueError("BF16 weight size/alignment mismatch")
        fmt = torch_npu.get_npu_format(weight)
        if fmt not in (0, 2, 29):
            raise ValueError(f"Unsupported BF16 weight format: {fmt}")
        transposed = weight.stride(-2) == 1
        expected_stride = (k * n, 1, k) if transposed else (k * n, n, 1)
        if tuple(weight.shape) != (counts.numel(), k, n) or tuple(weight.stride()) != expected_stride:
            raise ValueError("BF16 range requires a dense matrix or its transposed view")
        if begin != end:
            config = (k, n, counts.numel(), begin, end, self.cores)
            torch.ops._C_ascend.moonep_home_gmm(x, weight, None, None, counts, config, transposed, fmt == 29, out)
