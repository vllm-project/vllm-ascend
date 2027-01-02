# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch


def shared_linear(layer, x, bias):
    # Only replace the local GEMM. Linear wrappers still own TP synchronization.
    if (
        bias is not None
        or not isinstance(x, torch.Tensor)
        or not getattr(layer, "prefix", "").endswith(".shared_expert.gate_up_proj")
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not 0 < x.size(0) <= 4096
    ):
        return None
    w = layer.weight
    if (
        w.ndim != 2
        or w.dtype != x.dtype
        or w.device != x.device
        or not w.is_contiguous()
        or w.size(1) != x.size(1)
        or w.size(0) % 128
        or w.size(1) % 128
    ):
        return None
    import torch_npu

    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (x, w)):
        return None
    import decode_gemm as dg

    out = x.new_empty((x.size(0), w.size(0)))

    dg._C.shared_nt(x, w, out)
    return out
