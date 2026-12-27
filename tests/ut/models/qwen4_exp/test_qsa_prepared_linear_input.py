# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers import linear

from vllm_ascend.models.qwen4_exp.qsa_projection_quant import (
    QsaPreparedLinearInput,
    prepare_qsa_dynamic_quant,
    qsa_dynamic_quant_prefix,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

apply_flattened = getattr(linear, "apply_flattened", None)
pytestmark = pytest.mark.skipif(apply_flattened is None, reason="Requires upstream linear input preprocessing")


@pytest.mark.parametrize("rows", [0, 1, 5, 17])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("strided", [False, True])
def test_upstream_linear_dispatch_preserves_prepared_matrix(rows, dtype, strided):
    quantized = torch.empty((rows, 16 if strided else 8), dtype=dtype, device="cpu")
    if strided:
        quantized = quantized[:, ::2]
    scale = torch.ones((rows, 1), device="cpu")
    base = PreparedLinearInput(quantized, scale, torch.bfloat16)
    calls = []

    def prepare(layer, hidden_states):
        calls.append((layer, hidden_states))
        return base

    main = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=SimpleNamespace(prepare_input_for_overlap=prepare))
    )
    hidden_states = torch.empty((rows, 8), dtype=torch.bfloat16, device="cpu")
    prepared = prepare_qsa_dynamic_quant(main, hidden_states)
    assert len(calls) == 1
    assert calls[0][0] is main and calls[0][1] is hidden_states
    assert type(prepared) is QsaPreparedLinearInput
    assert isinstance(prepared, PreparedLinearInput)
    assert "ndim" not in vars(PreparedLinearInput)
    expected = torch.zeros((rows, 4), dtype=torch.bfloat16, device="cpu")
    received = []

    def project(value):
        received.append(value)
        return expected

    assert apply_flattened is not None
    actual = apply_flattened(project, prepared)

    assert actual is expected
    assert len(received) == 1 and received[0] is prepared
    assert prepared.quantized is quantized
    assert prepared.scale is scale

    prefix = qsa_dynamic_quant_prefix(prepared, rows)
    assert type(prefix) is QsaPreparedLinearInput
    assert prefix.quantized.untyped_storage().data_ptr() == quantized.untyped_storage().data_ptr()
    assert prefix.scale.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr()
    assert apply_flattened(project, prefix) is expected
    assert received[-1] is prefix
