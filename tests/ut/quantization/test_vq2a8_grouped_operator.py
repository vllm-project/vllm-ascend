# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard grouped operator registration checks, without loading an NPU runtime."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.vq2a8_gs32_runtime import OPERATOR_NAME, OPERATOR_SCHEMA, verify_registered_operator


@pytest.mark.parametrize("fault", [None, "missing", "old_single_output", "missing_device", "missing_meta"])
def test_grouped_operator_requires_the_complete_schema_and_dispatch(fault):
    calls = []

    def schema(name, overload):
        assert name == OPERATOR_NAME and overload == ""
        if fault == "missing":
            raise RuntimeError("operator missing")
        value = OPERATOR_SCHEMA
        if fault == "old_single_output":
            value = value.replace("(Tensor output, Tensor intermediate_scale)", "Tensor")
        return SimpleNamespace(schema=lambda: value)

    def dispatch(name, key):
        calls.append((name, key))
        return not ((fault == "missing_device" and key == "PrivateUse1") or (fault == "missing_meta" and key == "Meta"))

    torch = SimpleNamespace(
        _C=SimpleNamespace(_dispatch_find_schema_or_throw=schema, _dispatch_has_kernel_for_dispatch_key=dispatch)
    )
    if fault:
        with pytest.raises(RuntimeError, match="registered|schema mismatch|implementation"):
            verify_registered_operator(torch)
    else:
        assert verify_registered_operator(torch) == OPERATOR_SCHEMA
        assert calls == [(OPERATOR_NAME, "PrivateUse1"), (OPERATOR_NAME, "Meta")]


@pytest.mark.parametrize("rows", [1, 64])
def test_framework_adapter_reinterprets_bytes_and_preserves_grouped_tensor_identity(rows):
    from vllm_ascend.ops.fused_moe.vq2a8_gs32 import _GroupedFullFFNOps

    data = torch.arange(rows * 128).remainder(256).to(torch.uint8).reshape(rows, 128)
    scales = torch.full((rows, 4), 127, dtype=torch.uint8)
    counts = torch.tensor([rows, 0], dtype=torch.int64)
    bank = {
        "fields": {
            "gate_weight": torch.ones(32, dtype=torch.uint8),
            "gate_table": torch.ones(64, dtype=torch.uint8),
            "gate_row_scale": torch.full((2, 128), 0x3F800000, dtype=torch.int64),
            "down_weight": torch.ones(32, dtype=torch.uint8),
            "down_table": torch.ones(64, dtype=torch.uint8),
            "down_row_scale": torch.full((2, 128), 0x3F800000, dtype=torch.int64),
        },
        "gate_w4": torch.tensor([2], dtype=torch.uint32),
        "down_w4": torch.tensor([3], dtype=torch.uint32),
        "swiglu_variant": 1,
    }
    output, middle_scales = object(), object()

    def operator(*args):
        x, gate_weight, gate_aux, gate_norm, down_weight, down_aux, down_norm, x_scale, routed, gate, down, variant = (
            args
        )
        assert x.dtype == torch.float8_e4m3fn and x.data_ptr() == data.data_ptr()
        assert torch.equal(x.view(torch.uint8), data)
        assert x_scale.dtype == torch.float8_e8m0fnu and x_scale.shape == (rows, 2, 2)
        assert x_scale.data_ptr() == scales.data_ptr()
        assert torch.equal(x_scale.view(torch.uint8).reshape_as(scales), scales)
        fields = bank["fields"]
        assert gate_weight is fields["gate_weight"] and gate_aux is fields["gate_table"]
        assert down_weight is fields["down_weight"] and down_aux is fields["down_table"]
        assert gate_norm.dtype == down_norm.dtype == torch.uint64
        assert gate_norm.data_ptr() == fields["gate_row_scale"].data_ptr()
        assert down_norm.data_ptr() == fields["down_row_scale"].data_ptr()
        assert routed is counts and gate is bank["gate_w4"] and down is bank["down_w4"] and variant == 1
        return output, middle_scales

    adapter = object.__new__(_GroupedFullFFNOps)
    adapter.operator = operator
    actual, actual_scales = adapter.full_ffn(data, scales, counts, bank)
    assert actual is output and actual_scales is middle_scales
