# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in NPU coverage for packed tensor ownership and standard grouped outputs."""

import gc

import pytest

from tests.e2e.nightly.test_vq2a8_gs32_full_ffn import FULL_FFN_PAIRS, load_runtime, selected_paths
from tests.e2e.nightly.vq2a8_gs32_full_ffn_helpers import select_fusion_expert
from tests.e2e.nightly.vq2a8_gs32_helpers import checkpoint_inventory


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
