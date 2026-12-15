# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W2A8 FlashInfer runtime registration and fallback contracts."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.w2a8 import _GroupedFullFFNOps
from vllm_ascend.quantization.methods.w2a8 import w2a8_runtime
from vllm_ascend.quantization.methods.w2a8.w2a8_runtime import (
    OPERATOR_NAME,
    OPERATOR_SCHEMA,
    GroupedFFNRuntime,
    verify_registered_operator,
)


class TestW2A8Runtime(TestBase):
    def test_verify_registered_operator_valid_and_faults(self):
        for fault in (None, "missing", "schema_mismatch", "missing_device", "missing_meta"):
            with self.subTest(fault=fault):
                schema = OPERATOR_SCHEMA
                if fault == "schema_mismatch":
                    schema = schema.rsplit(" -> ", 1)[0] + " -> (Tensor, Tensor)"
                find_schema = Mock()
                if fault == "missing":
                    find_schema.side_effect = RuntimeError("Operator not registered")
                else:
                    find_schema.return_value.schema.return_value = schema
                kernels = {"PrivateUse1", "Meta"}
                if fault == "missing_device":
                    kernels.remove("PrivateUse1")
                if fault == "missing_meta":
                    kernels.remove("Meta")

                torch_stub = NS(
                    _C=NS(
                        _dispatch_find_schema_or_throw=find_schema,
                        _dispatch_has_kernel_for_dispatch_key=lambda name, key, available=kernels: key in available,
                    )
                )
                if fault is None:
                    self.assertEqual(verify_registered_operator(torch_stub), OPERATOR_SCHEMA)
                else:
                    with self.assertRaises(RuntimeError):
                        verify_registered_operator(torch_stub)
                find_schema.assert_called_once_with(OPERATOR_NAME, "")

    def test_grouped_ops_adapter_preserves_byte_views(self):
        rows = 4
        data = torch.arange(rows * 128, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(rows, 128)
        scales = torch.full((rows, 4), 127, dtype=torch.uint8)
        counts = torch.tensor([rows, 0], dtype=torch.int64)
        bank = {
            "fields": {
                "gate_weight": torch.ones(32, dtype=torch.uint8),
                "gate_table": torch.ones(64, dtype=torch.uint8),
                "gate_row_scale": torch.ones((12, 128), dtype=torch.uint8),
                "down_weight": torch.ones(32, dtype=torch.uint8),
                "down_table": None,
                "down_row_scale": torch.ones((8, 64), dtype=torch.uint8),
            },
            "gate_w4": torch.tensor([0], dtype=torch.uint32),
            "down_w4": torch.tensor([2], dtype=torch.uint32),
            "activation_type": "swiglu_clamped",
        }
        sentinel = object()

        def fake_runtime(*args, **kwargs):
            x, gw, gs, dw, ds, x_scale, routed, g_w4, d_w4 = args
            self.assertEqual(x.dtype, torch.float8_e4m3fn)
            self.assertEqual(x.data_ptr(), data.data_ptr())
            self.assertEqual(x_scale.dtype, torch.float8_e8m0fnu)
            self.assertEqual(tuple(x_scale.shape), (rows, 2, 2))
            self.assertIs(routed, counts)
            self.assertEqual(kwargs["activation_type"], "swiglu_clamped")
            self.assertEqual(kwargs["group_list_type"], 1)
            return sentinel

        adapter = object.__new__(_GroupedFullFFNOps)
        adapter.runtime = fake_runtime
        self.assertIs(adapter.full_ffn(data, scales, counts, bank), sentinel)

    def test_grouped_runtime_eager_native_fallback_and_graph_mode(self):
        pub_out = torch.zeros((2, 64), dtype=torch.bfloat16)
        pub_op = Mock(return_value=pub_out)
        torch_stub = NS(
            bfloat16=torch.bfloat16,
            empty=torch.empty,
            npu=NS(device=lambda _: nullcontext(), is_available=lambda: True),
            ops=NS(flashinfer=NS(mixed_quant_group_matmul_activation_quant_down=pub_op)),
        )
        args = (
            torch.zeros((2, 128), dtype=torch.float8_e4m3fn),
            torch.zeros(32, dtype=torch.uint8),
            torch.zeros((4, 128), dtype=torch.uint8),
            torch.zeros(32, dtype=torch.uint8),
            torch.zeros((4, 64), dtype=torch.uint8),
            torch.zeros((2, 2, 2), dtype=torch.float8_e8m0fnu),
            torch.tensor([2], dtype=torch.int64),
            torch.tensor([0], dtype=torch.uint32),
            torch.tensor([0], dtype=torch.uint32),
        )

        # Graph mode must always invoke the public torch.ops operator.
        with (
            patch.object(w2a8_runtime, "load_grouped_operator"),
            patch.object(GroupedFFNRuntime, "_prime_nnopbase_once", return_value=True),
        ):
            graph_rt = GroupedFFNRuntime(torch_stub, "npu:0", graph_enabled=True)
            self.assertIs(graph_rt(*args), pub_out)
            self.assertEqual(pub_op.call_count, 1)

            # Eager mode falls back cleanly to public operator if private validate_attributes fails.
            eager_rt = GroupedFFNRuntime(torch_stub, "npu:0", graph_enabled=False)
            eager_rt._native_runner = Mock()
            eager_rt._validate_attributes = Mock(side_effect=ValueError("changed private API"))
            self.assertIs(eager_rt(*args), pub_out)
            self.assertIsNone(eager_rt._native_runner)
            self.assertEqual(pub_op.call_count, 2)
