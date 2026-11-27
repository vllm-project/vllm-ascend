# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in NPU coverage for packed tensor ownership and standard grouped outputs."""

import gc
import math

import pytest

from tests.e2e.nightly.test_vq2a8_gs32_full_ffn import FULL_FFN_PAIRS, load_runtime, selected_paths
from tests.e2e.nightly.vq2a8_gs32_full_ffn_helpers import select_fusion_expert
from tests.e2e.nightly.vq2a8_gs32_helpers import checkpoint_inventory


@pytest.mark.parametrize("rows,experts", ((1, 1), (128, 2), (129, 2)))
@pytest.mark.parametrize("offset_view", (False, True), ids=("dense", "offset_view"))
@pytest.mark.parametrize("padding_rows", (0, 3))
@pytest.mark.parametrize("weight_w4", (False, True), ids=("w2", "w4"))
def test_grouped_operator_dense_nd_descriptors(request, rows, experts, offset_view, padding_rows, weight_w4):
    # Use the existing explicit NPU opt-in, but do not load checkpoint weights:
    # this regression exercises the actual Torch -> ACLNN -> inferShape path.
    if not request.config.getoption("--vq2a8-model", default=None):
        pytest.skip("Pass --vq2a8-model to opt into Ascend950 grouped operator execution.")

    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend.ops.fused_moe.vq2a8_gs32_activation import finish_full_ffn
    from vllm_ascend.quantization.vq2a8_gs32_runtime import OPERATOR_NAME, load_grouped_operator

    assert torch.npu.is_available(), "Explicit grouped operator tests require a real Ascend NPU."
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    load_grouped_operator(torch)
    operator = getattr(torch.ops._C_ascend, OPERATOR_NAME.split("::", 1)[1])
    columns, gate_rows, output_columns = 64, 128, 32
    hidden_columns = gate_rows // 2
    alignment_bytes = 32
    one_bits, zero_mx_scale = 0x3F800000, 127
    capacity = rows + padding_rows

    def buffer(shape, dtype, value):
        elements = math.prod(shape)
        padding = alignment_bytes // torch.empty((), dtype=dtype).element_size() if offset_view else 0
        backing = torch.full((elements + 2 * padding,), value, dtype=dtype, device=device)
        return backing[padding : padding + elements].reshape(shape)

    counts = buffer((experts,), torch.int64, rows // experts)
    counts[-1] += rows % experts
    data = buffer((capacity, columns), torch.uint8, 0)
    scales = buffer((capacity, columns // 64, 2), torch.uint8, zero_mx_scale)
    # Prepare intentionally leaves excluded rows untouched. Poison them to
    # verify that native GM reads use actual rows for both W2 and W4 weights.
    data[rows:] = 127
    scales[rows:] = 255
    weight_divisor = 2 if weight_w4 else 4
    bitmap = (1 << experts) - 1 if weight_w4 else 0
    output, middle_scales = operator(
        data.view(torch.float8_e4m3fn),
        buffer((experts * gate_rows * columns // weight_divisor,), torch.uint8, 0),
        buffer((experts * gate_rows * columns // 32,), torch.uint8, 0),
        buffer((experts, gate_rows), torch.int64, one_bits).view(torch.uint64),
        buffer((experts * output_columns * hidden_columns // weight_divisor,), torch.uint8, 0),
        buffer((experts * output_columns * hidden_columns // 32,), torch.uint8, 0),
        buffer((experts, output_columns), torch.int64, one_bits).view(torch.uint64),
        scales.view(torch.float8_e8m0fnu),
        counts,
        buffer(((experts + 31) // 32,), torch.int32, bitmap).view(torch.uint32),
        buffer(((experts + 31) // 32,), torch.int32, bitmap).view(torch.uint32),
        0,
    )
    torch.npu.synchronize()
    assert output.shape == (capacity, output_columns) and output.dtype == torch.bfloat16
    assert middle_scales.shape == (capacity, gate_rows // 64) and middle_scales.dtype == torch.uint8
    assert torch.equal(
        middle_scales[:rows].cpu(), torch.full((rows, gate_rows // 64), zero_mx_scale, dtype=torch.uint8)
    )
    validity = torch.zeros((), dtype=torch.bool, device=device)
    finish_full_ffn(
        output,
        middle_scales,
        buffer((capacity,), torch.int32, 1),
        buffer((1,), torch.int32, 1),
        torch.tensor([rows, 1], dtype=torch.int64, device=device),
        validity,
    )
    assert bool(validity.cpu())
    torch.testing.assert_close(output.cpu(), torch.zeros(output.shape, dtype=torch.bfloat16), rtol=0, atol=0)


@pytest.fixture(scope="module")
def resident_runtime(request):
    paths = selected_paths(request)
    _, _, entries = checkpoint_inventory(paths["model"])
    selected = next(
        (candidate for pair in FULL_FFN_PAIRS if (candidate := select_fusion_expert(entries, pair)) is not None), None
    )
    assert selected is not None, "Resident-bank acceptance requires a supported real precision pair."
    return load_runtime(paths, selected["layer"], (selected["position"],), with_oracle=False)


def launch_buffers(runtime):
    torch, bank = runtime.torch, runtime.bank
    hidden = torch.full((1, runtime.spec.specs["gate_up"].columns), 0.125, dtype=torch.bfloat16, device=runtime.device)
    data, scales, flags = bank.activation.prepare_unchecked(hidden)
    counts = torch.ones(len(runtime.spec.expert_ids), dtype=torch.int64, device=runtime.device)
    torch.npu.synchronize()
    assert bool(flags.cpu().all())
    return data, scales, counts


@pytest.mark.parametrize("fault", ("dtype", "rank", "blob_size", "row_scale_shape", "bitmap_dtype"))
def test_grouped_operator_rejects_invalid_tensor_contract(resident_runtime, fault):
    runtime, torch = resident_runtime, resident_runtime.torch
    bank = dict(runtime.bank.full_ffn_bank)
    fields = bank["fields"] = dict(bank["fields"])
    if fault == "dtype":
        fields["gate_weight"] = fields["gate_weight"].to(torch.int8)
    elif fault == "rank":
        fields["gate_weight"] = fields["gate_weight"].unsqueeze(0)
    elif fault == "blob_size":
        fields["gate_weight"] = fields["gate_weight"][:-32]
    elif fault == "row_scale_shape":
        fields["gate_row_scale"] = fields["gate_row_scale"][:, :-1].contiguous()
    else:
        bank["gate_w4"] = bank["gate_w4"].to(torch.int64)
    with pytest.raises((ValueError, RuntimeError)):
        runtime.bank.ops.full_ffn(*launch_buffers(runtime), bank)
        torch.npu.synchronize()


def test_grouped_outputs_do_not_alias_inputs_or_prior_outputs(resident_runtime):
    runtime, torch = resident_runtime, resident_runtime.torch
    data, scales, counts = launch_buffers(runtime)
    bank = runtime.bank.full_ffn_bank
    first, first_scales = runtime.bank.ops.full_ffn(data, scales, counts, bank)
    torch.npu.synchronize()
    expected, expected_scales = first.cpu().clone(), first_scales.cpu().clone()
    second, second_scales = runtime.bank.ops.full_ffn(data, scales, counts, bank)
    torch.npu.synchronize()
    assert first.data_ptr() != second.data_ptr()
    assert first_scales.data_ptr() != second_scales.data_ptr()
    pointers = {value.data_ptr() for value in (data, scales, counts, *bank["fields"].values())}
    assert first.data_ptr() not in pointers and second.data_ptr() not in pointers
    torch.testing.assert_close(second.cpu(), expected, rtol=0, atol=0)
    assert torch.equal(second_scales.cpu(), expected_scales)
    torch.testing.assert_close(first.cpu(), expected, rtol=0, atol=0)


def test_bank_owns_cloned_weight_storage_for_async_submission(resident_runtime):
    runtime, torch = resident_runtime, resident_runtime.torch
    data, scales, counts = launch_buffers(runtime)
    original = runtime.bank.full_ffn_bank
    expected, expected_scales = runtime.bank.ops.full_ffn(data, scales, counts, original)
    bank = dict(original)
    bank["fields"] = {name: value.clone() for name, value in original["fields"].items()}
    output, intermediate_scale = runtime.bank.ops.full_ffn(data, scales, counts, bank)
    del bank
    gc.collect()
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert torch.equal(intermediate_scale, expected_scales)
