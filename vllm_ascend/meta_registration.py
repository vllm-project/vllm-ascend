import math

import torch
from torch.library import Library

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# This file provides a template and registration utilities for writing "meta" implementations
# of custom operators in Python for the vllm_ascend project.
#
# We offer two ways to implement meta implementations for custom ops:
#   1. Python meta implementation (as shown in this file): Write a Python function that
#      takes the same arguments as your operator and returns empty tensors with the correct
#      shapes and dtypes. This is useful for rapid prototyping and for ops that are only
#      used in Python.
#   2. C++ meta implementation: You can also implement the meta function in C++ for better
#      performance or to match the C++ op logic more closely. See `torch_binding_meta.cpp`
#      for examples of C++ meta implementations and how to register them.
#
# Both approaches enable tracing, export, and shape inference in PyTorch and vLLM, which
# is essential for supporting `torch.compile` and aclgraph.

# How to add a new meta implementation in Python:
# -------------------------------------
# 1. Write a Python function that takes the same arguments as your operator, and returns
#    empty tensors (using torch.empty_like, torch.empty, etc.) with the correct shapes and dtypes.
#    Do NOT perform any real computation or allocate device memory.
#
# 2. Register your meta function using `register_meta_if_necessary`, providing:
#    - The namespace (usually "_C_ascend" for custom ops)
#    - The operator name (as registered in C++)
#    - The Python meta function
#    - (Optional) The overload name, if your op has overloads
#
# 3. The registration utility will check if a meta implementation already exists for your op,
#    and only register if necessary. This avoids duplicate registrations.
#
# 4. When developing new custom ops, always provide a meta implementation to enable tracing,
#    export, and shape inference in PyTorch and vLLM to enable the capture of `torch.compile`
#    and aclgraph.
#
# For more details, see: https://pytorch.org/docs/stable/notes/extending.html#meta-tensors

lib = Library("_C_ascend", "IMPL")


def register_meta_if_necessary(ns: str, op_name: str, fn, overload: str = ""):
    if overload != "":
        op_name = op_name + "." + overload
    schema_to_find = ns + "::" + op_name
    meta_impl_list = torch._C._dispatch_get_registrations_for_dispatch_key("Meta")
    if schema_to_find in meta_impl_list:
        return
    # The op may not be compiled into the extension for the current SoC
    # (e.g. direct kernels are excluded on ascend950); skip in that case.
    if not hasattr(getattr(torch.ops, ns), op_name.split(".")[0]):
        return
    lib.impl(op_name, fn, "Meta")


def bgmv_expand_meta(
    x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor, y: torch.Tensor, slice_offset: int, slice_size: int
):
    y_out = torch.empty_like(y)
    return y_out


def sgmv_expand_meta(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
):
    y_out = torch.empty_like(y)
    return y_out


if get_current_hardware_profile().supports(HardwareCapability.BGMV_SGMV_META_REGISTRATION):
    register_meta_if_necessary("_C_ascend", "bgmv_expand", bgmv_expand_meta)
    register_meta_if_necessary("_C_ascend", "sgmv_expand", sgmv_expand_meta)


def quant_batch_matmul_v3_meta(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor | None = None,
    pertoken_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    group_size: int = 0,
) -> torch.Tensor:
    shared_weight_rows = (
        x1.ndim != 2 and x2.ndim == 2 and pertoken_scale is not None and not transpose_x1 and not transpose_x2
    )
    torch._check(
        x2.ndim >= 2 and (x1.ndim >= 2 or (x1.ndim == 1 and shared_weight_rows)),
        lambda: (
            "quant_batch_matmul_v3: expected matrix operands, or a token vector with shared weight and pertoken_scale"
        ),
    )
    if shared_weight_rows:
        torch._check(
            pertoken_scale.numel() == math.prod(x1.shape[:-1]),
            lambda: "quant_batch_matmul_v3: expected one pertoken_scale per row",
        )
    n = x2.size(-2) if transpose_x2 else x2.size(-1)
    if x1.ndim == 1:
        return torch.empty((n,), dtype=torch.float16, device=x1.device)
    m = x1.size(-1) if transpose_x1 else x1.size(-2)
    return torch.empty(list(x1.shape[:-2]) + [m, n], dtype=torch.float16, device=x1.device)


register_meta_if_necessary("_C_ascend", "quant_batch_matmul_v3", quant_batch_matmul_v3_meta)
