# SPDX-License-Identifier: Apache-2.0

import inspect
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.activation import sigmoid_mul_dynamic_quant as ops


class TestGateQuantWarmup(TestCase):
    def test_shared_launch_and_tail(self):
        owner = ops.SigmoidMulDynamicQuantKernel()
        kernel = MagicMock()
        kernel.arg_names = list(inspect.signature(getattr(owner.kernel, "fn", owner.kernel)).parameters)
        owner.kernel = kernel
        registry = make_registry()
        with patch.object(ops, "_GATE_QUANT_KERNEL", owner):
            with registry.activate():
                ops.register_sigmoid_mul_dynamic_quant_warmup(4096)
            args, kwargs = registry._registrations[owner][0]
            owner.warmup(*args, **kwargs)
            kernel.warmup.assert_called_once()
            with (
                patch.object(ops, "supports_sigmoid_mul_dynamic_quant", return_value=True),
                patch.object(ops, "init_device_properties_triton"),
                patch.object(ops, "get_vectorcore_num", return_value=2),
            ):
                x = torch.empty(17, 4096, dtype=torch.bfloat16)
                codes, scales = ops.sigmoid_mul_dynamic_quant(x, x)
                ops.sigmoid_mul_dynamic_quant(x[:0], x[:0])
        kernel.__getitem__.assert_called_once_with((2,))
        launch = kernel.__getitem__.return_value.call_args.kwargs
        self.assertEqual(launch["num_rows"], 17)
        self.assertEqual(launch["rows_per_core"], 16)
        self.assertEqual(launch["WIDTH"], kernel.warmup.call_args.kwargs["WIDTH"])
        self.assertIs(launch["quantized_ptr"], codes)
        self.assertIs(launch["scale_ptr"], scales)

    def test_graph_output_metadata(self):
        x = torch.empty(12800, 4096, device="meta", dtype=torch.bfloat16)
        quantized, scale = torch.ops.vllm.triton_sigmoid_mul_dynamic_quant(x, x)
        self.assertEqual((quantized.shape, quantized.dtype), (x.shape, torch.int8))
        self.assertEqual((scale.shape, scale.dtype), ((12800,), torch.float32))
