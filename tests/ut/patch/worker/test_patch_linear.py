# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.layers import linear

from vllm_ascend.patch.worker.patch_linear import _wrap_apply_flattened
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class TestPreparedLinearInputDispatch(unittest.TestCase):
    def test_prepared_input_preserves_payload_and_optional_scale(self):
        for scale in (None, torch.ones(4, 1)):
            with self.subTest(scale_is_none=scale is None):
                payload = PreparedLinearInput(torch.ones(4, 8, dtype=torch.int8), scale, torch.bfloat16)
                output = torch.ones(4, 3, dtype=torch.bfloat16)
                consume, original = Mock(return_value=output), Mock()

                result = _wrap_apply_flattened(original)(consume, payload)

                self.assertIs(result, output)
                self.assertIs(consume.call_args.args[0], payload)
                original.assert_not_called()

    def test_legacy_quantized_tuple_is_not_unpacked(self):
        payload = (torch.ones(4, 8, dtype=torch.int8), torch.ones(4, 1))
        output = torch.ones(4, 3)
        consume, original = Mock(return_value=output), Mock()

        self.assertIs(_wrap_apply_flattened(original)(consume, payload), output)
        self.assertIs(consume.call_args.args[0], payload)
        original.assert_not_called()

    def test_other_inputs_keep_upstream_dispatch(self):
        inputs = (
            torch.ones(2, 3, 4),
            torch.ones(2, 3, 4).transpose(0, 1),
            (torch.ones(2, 4),),
            (torch.ones(2, 4), None),
            (torch.ones(2, 4), torch.ones(2, 1), torch.float16),
            object(),
        )
        for payload in inputs:
            with self.subTest(payload_type=type(payload)):
                output = object()
                consume, original = Mock(), Mock(return_value=output)

                self.assertIs(_wrap_apply_flattened(original)(consume, payload), output)
                self.assertIs(original.call_args.args[0], consume)
                self.assertIs(original.call_args.args[1], payload)
                consume.assert_not_called()

    def test_consumer_errors_are_not_swallowed(self):
        payload = PreparedLinearInput(torch.ones(4, 8, dtype=torch.int8), None, torch.float16)
        consume = Mock(side_effect=ValueError("invalid quantization scale"))
        with self.assertRaisesRegex(ValueError, "invalid quantization scale"):
            _wrap_apply_flattened(Mock())(consume, payload)


LINEAR_CLASSES = (linear.RowParallelLinear, linear.ColumnParallelLinear, linear.ReplicatedLinear)


def _linear_state(*, rank=0, skip_bias_add=False, return_bias=True):
    return SimpleNamespace(
        input_is_parallel=True,
        tp_size=2,
        tp_rank=rank,
        skip_bias_add=skip_bias_add,
        return_bias=return_bias,
        reduce_results=True,
        gather_output=True,
        bias=torch.tensor([0.25, 0.5, 1.0]),
        quant_method=SimpleNamespace(apply=Mock(return_value=torch.ones(2, 3))),
    )


@pytest.mark.parametrize("layer_cls", LINEAR_CLASSES)
@pytest.mark.parametrize("payload_kind", ("prepared", "tuple"))
@pytest.mark.parametrize("rank,skip_bias_add", ((0, False), (1, False), (0, True)))
def test_real_linear_forward_preserves_prepared_payload(layer_cls, payload_kind, rank, skip_bias_add):
    """Keep the actual core forward/helper; substitute only kernels/collectives."""
    data, scale = torch.ones(2, 4), torch.ones(2, 1)
    payload = PreparedLinearInput(data, scale, torch.bfloat16) if payload_kind == "prepared" else (data, scale)
    layer = _linear_state(rank=rank, skip_bias_add=skip_bias_add)
    with (
        patch.object(linear, "tensor_model_parallel_all_reduce", side_effect=lambda x: x + 7) as reduce,
        patch.object(linear, "tensor_model_parallel_all_gather", side_effect=lambda x: torch.cat((x, x), -1)) as gather,
    ):
        output, output_bias = layer_cls.forward(layer, payload)

    call = layer.quant_method.apply.call_args
    assert call.args[0] is layer
    assert call.args[1] is payload
    expected_bias = None if skip_bias_add or (layer_cls is linear.RowParallelLinear and rank > 0) else layer.bias
    assert call.kwargs["bias"] is expected_bias
    assert output_bias is (layer.bias if skip_bias_add else None)
    if layer_cls is linear.RowParallelLinear:
        reduce.assert_called_once()
        gather.assert_not_called()
        torch.testing.assert_close(output, torch.full((2, 3), 8.0))
    elif layer_cls is linear.ColumnParallelLinear:
        gather.assert_called_once()
        reduce.assert_not_called()
        torch.testing.assert_close(output, torch.ones(2, 6))
    else:
        reduce.assert_not_called()
        gather.assert_not_called()
        torch.testing.assert_close(output, torch.ones(2, 3))


@pytest.mark.parametrize("layer_cls", LINEAR_CLASSES)
def test_real_linear_return_bias_false(layer_cls):
    layer = _linear_state(return_bias=False)
    layer.tp_size = 1
    payload = PreparedLinearInput(torch.ones(2, 4), None, torch.bfloat16)
    result = layer_cls.forward(layer, payload)
    assert result is layer.quant_method.apply.return_value


@pytest.mark.skipif(not hasattr(linear, "apply_flattened"), reason="Older core has no flattening helper")
@pytest.mark.parametrize("layer_cls", LINEAR_CLASSES)
@pytest.mark.parametrize("contiguous", (True, False))
def test_real_linear_tensor_flattening_is_unchanged(layer_cls, contiguous):
    layer = _linear_state(return_bias=False)
    layer.tp_size = 1
    layer.quant_method.apply.side_effect = lambda layer, x, bias=None: x + 1
    data = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    if not contiguous:
        data = data.transpose(0, 1)
    result = layer_cls.forward(layer, data)
    torch.testing.assert_close(result, data + 1)
    received = layer.quant_method.apply.call_args.args[1]
    assert received.ndim == (2 if contiguous else 3)
    assert received.untyped_storage().data_ptr() == data.untyped_storage().data_ptr()


@pytest.mark.skipif(not hasattr(linear, "QuantizedActivation"), reason="Older core has no QuantizedActivation")
@pytest.mark.parametrize("layer_cls", LINEAR_CLASSES)
def test_real_linear_native_quantized_activation_is_unchanged(layer_cls):
    layer = _linear_state(return_bias=False)
    layer.tp_size = 1
    layer.quant_method.apply.side_effect = lambda layer, x, bias=None: x.data.float() * x.scale
    data = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    scale = torch.full((2, 3, 1), 0.5)
    payload = linear.QuantizedActivation(data, scale, torch.float32, data.shape, None)
    result = layer_cls.forward(layer, payload)
    torch.testing.assert_close(result, data * scale)
    received = layer.quant_method.apply.call_args.args[1]
    assert received.data.shape == (6, 4)
    assert received.scale.shape == (6, 1)
    assert received.orig_shape == (6, 4)
