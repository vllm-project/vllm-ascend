# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Input gather and MXFP8 preparation for the complete W2A8 FFN."""

import torch

MX_GROUP = 32
# Conservative single-program decode specialization. Larger graph capacities
# keep multicore preparation/reduction; this is not a model batch-size limit.
SMALL_QUANTIZED_MAX_ROWS = 32
SMALL_QUANTIZED_MAX_WIDTH = 4096
MAX_QUANTIZED_EXPERTS = 256


def prepare_activation(hidden, *, source_rows=None, route_flags=None, route_metadata=None, initialize_padding=True):
    # Lazy worker loading keeps CPU contract tests independent of Triton/NPU.
    from vllm_ascend.ops.triton.activation.w2a8 import prepare_activation as launch

    return launch(
        hidden,
        source_rows=source_rows,
        route_flags=route_flags,
        route_metadata=route_metadata,
        initialize_padding=initialize_padding,
    )


def _require_npu_tensor(tensor, name):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "npu" or tensor.device.index is None:
        raise ValueError(f"{name} requires an explicit NPU device; CPU execution is unsupported.")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous.")


def _require_disjoint_in_place_inputs(tensors):
    """Host-only storage checks for sanitized data/scales and read-only metadata."""
    ranges = [
        (name, tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size())
        for name, tensor in tensors.items()
    ]
    for writable in ("hidden", "scales"):
        _, start, end = next(entry for entry in ranges if entry[0] == writable)
        if any(name != writable and start < other_end and other_start < end for name, other_start, other_end in ranges):
            raise ValueError("W2A8 in-place hidden/scales must not overlap other preparation tensors.")


def _validate_prepare(hidden, *, source_rows=None, route_flags=None, route_metadata=None):
    tensors = {"hidden": hidden}
    if source_rows is not None:
        tensors["source_rows"] = source_rows
    if route_flags is not None:
        tensors["route_flags"] = route_flags
    if route_metadata is not None:
        tensors["route_metadata"] = route_metadata
        if source_rows is not None:
            raise ValueError("W2A8 identity route_metadata and source_rows are mutually exclusive.")
    for name, tensor in tensors.items():
        _require_npu_tensor(tensor, name)
        if tensor.device != hidden.device:
            raise ValueError("W2A8 input preparation tensors must share the same device.")
    if hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[1] < MX_GROUP or hidden.shape[1] % MX_GROUP:
        raise ValueError("W2A8 input preparation requires BF16 [M,K] with positive K divisible by 32.")
    rows, width = hidden.shape
    if source_rows is not None and (source_rows.dtype != torch.int64 or source_rows.shape != (rows,)):
        raise ValueError("W2A8 input preparation source_rows must be int64 [M].")
    if route_flags is not None and (route_flags.dtype != torch.int32 or route_flags.shape != (1,)):
        raise ValueError("W2A8 input preparation route_flags must be int32 [1].")
    if route_metadata is not None and (route_metadata.dtype != torch.int64 or route_metadata.shape != (2,)):
        raise ValueError("W2A8 identity route_metadata must be int64 [2].")
    return rows, width


def prepare_unchecked(hidden, *, source_rows=None, route_flags=None, route_metadata=None, initialize_padding=True):
    """Return MXFP8 bytes, scales, and per-row validity for standalone callers.

    Invalid input values are replaced by zero before quantization.
    Optional source_rows gathers logical inputs into physical expert order;
    -1 denotes inactive padding, while other invalid indices fail validity.
    Identity route_metadata instead contains [live_rows, valid]; padding never
    reads hidden, even if unused input rows contain NaN or Inf.
    initialize_padding=False requires identity metadata and a capacity-aware
    consumer: excluded bytes/scales/flags are unspecified and must not be read.
    """
    rows, width = _validate_prepare(
        hidden, source_rows=source_rows, route_flags=route_flags, route_metadata=route_metadata
    )
    if type(initialize_padding) is not bool or (not initialize_padding and route_metadata is None):
        raise ValueError("Skipping W2A8 padding initialization requires identity route metadata and a bool option.")
    with torch.npu.device(hidden.device):
        if rows == 0:
            return (
                hidden.new_empty((0, width), dtype=torch.uint8),
                hidden.new_empty((0, width // MX_GROUP), dtype=torch.uint8),
                hidden.new_empty((0,), dtype=torch.int32),
            )
        options = {} if route_metadata is None else {"route_metadata": route_metadata}
        if not initialize_padding:
            options["initialize_padding"] = False
        return prepare_activation(hidden, source_rows=source_rows, route_flags=route_flags, **options)


def prepare_quantized(hidden, scales, *, route_flags, route_metadata, initialize_padding=True, in_place=False):
    """Validate and sanitize live fused routing output without requantizing it.

    By default excluded rows receive zero data and neutral E8M0 scales. The
    capacity-aware FFN may skip this initialization: it only reads the live
    prefix. The FFN clears the excluded output rows.
    When in_place=True (requires initialize_padding=False), finite live inputs
    are read-only and nonfinite bytes/scales are sanitized without writing status flags.
    """
    for name, tensor in (
        ("hidden", hidden),
        ("scales", scales),
        ("route_flags", route_flags),
        ("route_metadata", route_metadata),
    ):
        _require_npu_tensor(tensor, name)
        if tensor.device != hidden.device:
            raise ValueError("W2A8 quantized routing tensors must share the same device.")
    if hidden.dtype != torch.float8_e4m3fn or hidden.ndim != 2 or hidden.shape[1] % MX_GROUP:
        raise ValueError("W2A8 quantized routing requires E4M3 [M,K], with K divisible by 32.")
    if scales.element_size() != 1 or scales.numel() != hidden.numel() // MX_GROUP:
        raise ValueError("W2A8 quantized routing requires one E8M0 scale per 32 values.")
    if route_flags.dtype != torch.int32 or route_flags.shape != (1,):
        raise ValueError("W2A8 route_flags must be int32 [1].")
    if route_metadata.dtype != torch.int64 or route_metadata.shape != (2,):
        raise ValueError("W2A8 route_metadata must be int64 [2].")
    if type(initialize_padding) is not bool:
        raise ValueError("W2A8 initialize_padding must be a bool.")
    if type(in_place) is not bool or (in_place and initialize_padding):
        raise ValueError("W2A8 in_place quantized preparation requires a bool and initialize_padding=False.")
    if in_place:
        _require_disjoint_in_place_inputs(
            {"hidden": hidden, "scales": scales, "route_flags": route_flags, "route_metadata": route_metadata}
        )
    from vllm_ascend.ops.triton.activation.w2a8 import prepare_routed_quantized

    with torch.npu.device(hidden.device):
        options = {"in_place": True} if in_place else {}
        return prepare_routed_quantized(
            hidden, scales, route_flags, route_metadata, initialize_padding=initialize_padding, **options
        )


def use_fused_quantized_prepare(hidden, *, output_width=None):
    return (
        hidden.ndim == 2
        and 0 < hidden.shape[0] <= SMALL_QUANTIZED_MAX_ROWS
        and MX_GROUP <= hidden.shape[1] <= SMALL_QUANTIZED_MAX_WIDTH
        and hidden.shape[1] % MX_GROUP == 0
        and (output_width is None or 0 < output_width <= SMALL_QUANTIZED_MAX_WIDTH)
    )


def prepare_quantized_identity(hidden, scales, group_list, group_type, *, allow_padding=False, in_place=False):
    """Fuse small routed FP8 preparation and counts validation on the device.

    Returns bytes, E8M0 scales, scalar input validity, safe counts, route flag
    and [live_rows, route_valid]. In-place preparation omits both status flags.
    Excluded input capacity remains unspecified.
    """
    for name, tensor in (("hidden", hidden), ("scales", scales), ("group_list", group_list)):
        _require_npu_tensor(tensor, name)
        if tensor.device != hidden.device:
            raise ValueError("W2A8 fused preparation tensors must share the same NPU.")
    if (
        not use_fused_quantized_prepare(hidden)
        or hidden.dtype != torch.float8_e4m3fn
        or hidden.shape[1] < MX_GROUP
        or hidden.shape[1] % MX_GROUP
    ):
        raise ValueError("W2A8 fused preparation requires small E4M3 [M,K] with positive K divisible by 32.")
    if scales.element_size() != 1 or scales.numel() != hidden.numel() // MX_GROUP:
        raise ValueError("W2A8 fused preparation requires one E8M0 scale per 32 values.")
    if type(group_type) is not int or group_type not in (0, 1) or type(allow_padding) is not bool:
        raise ValueError("W2A8 fused preparation requires group_type 0/1 and boolean allow_padding.")
    if type(in_place) is not bool:
        raise ValueError("W2A8 fused preparation in_place must be a bool.")
    if (
        group_list.dtype not in (torch.int32, torch.int64)
        or group_list.ndim != 1
        or not 1 <= group_list.numel() <= MAX_QUANTIZED_EXPERTS
    ):
        raise ValueError("W2A8 fused preparation requires int32/int64 counts for 1..256 experts.")
    if in_place:
        _require_disjoint_in_place_inputs({"hidden": hidden, "scales": scales, "group_list": group_list})
    from vllm_ascend.ops.triton.activation.w2a8_routes import prepare_quantized_identity as launch

    with torch.npu.device(hidden.device):
        options = {"in_place": True} if in_place else {}
        return launch(hidden, scales, group_list, group_type, allow_padding=allow_padding, **options)


def finish_full_ffn(
    output,
    input_flags,
    route_flags,
    route_metadata,
    validity,
    *,
    input_flags_live_only=False,
    input_flags_scalar=False,
):
    """Sanitize live outputs and record their status for standalone validation.

    Check input/route validity and finite live outputs. Excluded rows are
    zeroed without reading their output, including stale graph storage.
    The single-output native ABI cannot expose intermediate nonfinite values
    that become finite after internal clipping or quantization.
    Returns scratch block flags (or the existing validity tensor for an
    unaligned-width serial fallback) that the graph owner retains until release.
    input_flags_scalar=True accepts the aggregate flag from fused small-M
    preparation; aligned decode rows are checked in parallel before reducing
    independent 32-byte status slots into final validity.
    input_flags_live_only=True permits unspecified excluded input flags from
    the capacity-aware preparation path; route validity is still mandatory.
    """
    from vllm_ascend.ops.triton.activation.w2a8 import finish_full_ffn as launch

    tensors = {
        "output": output,
        "input_flags": input_flags,
        "route_flags": route_flags,
        "route_metadata": route_metadata,
        "validity": validity,
    }
    for name, tensor in tensors.items():
        _require_npu_tensor(tensor, name)
        if tensor.device != output.device:
            raise ValueError("W2A8 full FFN validity tensors must share the same device.")
    if output.dtype != torch.bfloat16 or output.ndim != 2 or min(output.shape) < 1:
        raise ValueError("W2A8 full FFN validity requires positive BF16 output [R,D].")
    rows = output.shape[0]
    if type(input_flags_scalar) is not bool:
        raise ValueError("W2A8 input_flags_scalar must be a bool.")
    if input_flags_scalar and (rows > SMALL_QUANTIZED_MAX_ROWS or output.shape[1] > SMALL_QUANTIZED_MAX_WIDTH):
        raise ValueError("W2A8 scalar input validity requires the small-capacity finish path.")
    for name, shape in (("input_flags", (1,) if input_flags_scalar else (rows,)), ("route_flags", (1,))):
        if tensors[name].dtype != torch.int32 or tensors[name].shape != shape:
            raise ValueError(f"W2A8 full FFN {name} must be int32 {shape}.")
    if route_metadata.dtype != torch.int64 or route_metadata.shape != (2,):
        raise ValueError("W2A8 full FFN route_metadata must be int64 [2].")
    if validity.dtype != torch.bool or validity.shape != ():
        raise ValueError("W2A8 full FFN validity must be a boolean scalar.")
    if type(input_flags_live_only) is not bool:
        raise ValueError("W2A8 input_flags_live_only must be a bool.")
    # Output/status writes must not overwrite any of the inputs being checked.
    # Only inspect host storage metadata here; no device synchronization.
    ranges = [
        (name, tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size())
        for name, tensor in tensors.items()
    ]
    for writable in ("output", "validity"):
        _, start, end = next(entry for entry in ranges if entry[0] == writable)
        if any(name != writable and start < other_end and other_start < end for name, other_start, other_end in ranges):
            raise ValueError("W2A8 full FFN output/validity must not overlap other tensors.")
    with torch.npu.device(output.device):
        return launch(
            output,
            input_flags,
            route_flags,
            route_metadata,
            validity,
            input_flags_live_only=input_flags_live_only,
            input_flags_scalar=input_flags_scalar,
        )


def clear_output_padding(output, route_metadata):
    """Define the excluded suffix without scanning live output or producing diagnostic flags."""
    from vllm_ascend.ops.triton.activation.w2a8 import clear_output_padding as launch

    with torch.npu.device(output.device):
        launch(output, route_metadata)
