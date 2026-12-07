#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import unittest
from unittest import mock
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe import gate_linear as gate_linear_mod
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear


def _cpu_unquantized_apply(layer, x, bias=None):
    """Stand in for AscendUnquantizedLinearMethod.apply on CPU.

    Production apply dispatches vllm::unquantized_gemm (PrivateUse1 / NPU only).
    """
    return F.linear(x, layer.weight, bias)


class TestAscendGateLinear(TestBase):
    def setUp(self):
        super().setUp()

        self.mock_group = mock.MagicMock()
        self.mock_group.world_size = 1
        self.mock_group.rank_in_group = 0

        self.patches = [
            patch(
                "vllm.distributed.parallel_state.get_tp_group",
                return_value=self.mock_group,
            ),
            patch(
                "vllm_ascend.ops.linear_op.get_tp_group",
                return_value=self.mock_group,
            ),
        ]

        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

        super().tearDown()

    def test_forward_keeps_router_logits_fp32(self):
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=torch.float32,
            prefix="test.gate",
        )

        self.assertEqual(gate.weight.dtype, torch.float32)
        self.assertEqual(gate.out_dtype, torch.float32)

        hidden_states = torch.randn(2, 16, dtype=torch.bfloat16)
        with patch.object(gate.quant_method, "apply", side_effect=_cpu_unquantized_apply):
            output, output_bias = gate(hidden_states)

        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.shape, (2, 4))
        self.assertIsNone(output_bias)

    def test_forward_bf16_router_gemm_fast_path(self):
        """bf16 weight + bf16 x + fp32 out -> tier 4 torch.mm(out_dtype=fp32)."""
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=torch.float32,
            prefix="test.gate",
        )
        gate.weight.data = gate.weight.data.to(torch.bfloat16)
        hidden_states = torch.randn(2, 16, dtype=torch.bfloat16)

        with patch("vllm_ascend.ops.fused_moe.gate_linear.torch.mm") as mm:
            mm.return_value = torch.randn(2, 4, dtype=torch.float32)
            output, output_bias = gate(hidden_states)

        self.assertIs(output, mm.return_value)
        self.assertIsNone(output_bias)
        mm.assert_called_once()
        args, kwargs = mm.call_args
        self.assertIs(args[0], hidden_states)
        self.assertEqual(args[1].data_ptr(), gate.weight.data_ptr())
        self.assertEqual(kwargs["out_dtype"], torch.float32)

    def test_none_out_dtype_defaults_to_fp32(self):
        """out_dtype=None (upstream dsv2/glm5next wiring) defaults to fp32:
        bf16 weights take tier 4 directly; fp32 weights cast x instead of
        raising a dtype mismatch."""
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=None,
            prefix="test.gate",
        )
        self.assertEqual(gate.out_dtype, torch.float32)
        gate.weight.data = gate.weight.data.to(torch.bfloat16)
        hidden_states = torch.randn(2, 16, dtype=torch.bfloat16)

        with patch("vllm_ascend.ops.fused_moe.gate_linear.torch.mm") as mm:
            mm.return_value = torch.randn(2, 4, dtype=torch.float32)
            output, output_bias = gate(hidden_states)
        mm.assert_called_once()
        self.assertIs(output, mm.return_value)
        self.assertIsNone(output_bias)

        # fp32 weight + bf16 x: tier 5 casts x to the weight dtype.
        gate2 = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=None,
            prefix="test.gate2",
        )
        with patch.object(gate2.quant_method, "apply", side_effect=_cpu_unquantized_apply):
            output2, _ = gate2(hidden_states)
        self.assertEqual(output2.dtype, torch.float32)

    def test_params_follow_model_dtype_unless_forced_fp32(self):
        """Without force_fp32_compute, params follow the model (default)
        dtype, mirroring upstream; with it, the weight is stored fp32."""
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            gate = AscendGateLinear(
                input_size=16,
                output_size=4,
                bias=False,
                out_dtype=torch.float32,
                prefix="test.gate",
            )
            self.assertEqual(gate.weight.dtype, torch.bfloat16)

            forced = AscendGateLinear(
                input_size=16,
                output_size=4,
                bias=False,
                out_dtype=torch.float32,
                force_fp32_compute=True,
                prefix="test.gate.forced",
            )
            self.assertEqual(forced.weight.dtype, torch.float32)
        finally:
            torch.set_default_dtype(default_dtype)

    def test_unquantized_gate_flag(self):
        """A gate with no quantized checkpoint entry stays unquantized."""
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=torch.float32,
            prefix="test.gate",
        )
        self.assertTrue(gate.is_unquantized)

    def test_quantized_gate_keeps_activation_dtype(self):
        """Tier 5 must not cast activations to a quantized weight dtype.

        A quantized gate stores its weight packed (uint8 for MXFP4, int8 for
        W8A8) and its quant method quantizes the activation itself. Casting
        the activation to the packed dtype first made npu_dynamic_mx_quant
        fail with aclnnDynamicMxQuantV3 error 161002 (EZ1009).
        """
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=torch.float32,
            prefix="test.gate",
        )
        # A quantized gate resolves to a non-unquantized method at init; a
        # real W4A8/W8A8 scheme needs a full vllm config, so emulate the
        # resulting state directly. MXFP4 packs two FP4 values per byte.
        gate.is_unquantized = False
        gate.weight.data = torch.empty(4, 8, dtype=torch.uint8, device=gate.weight.device)
        hidden_states = torch.randn(2, 16, dtype=torch.bfloat16, device=gate.weight.device)
        seen = {}

        def _fake_quant_apply(layer, x, bias=None):
            seen["dtype"] = x.dtype
            return torch.zeros(x.shape[0], layer.weight.shape[0], dtype=torch.bfloat16, device=x.device)

        with patch.object(gate.quant_method, "apply", side_effect=_fake_quant_apply):
            output, output_bias = gate(hidden_states)

        self.assertEqual(seen["dtype"], torch.bfloat16)
        self.assertEqual(output.dtype, torch.float32)
        self.assertIsNone(output_bias)

    def test_forward_fallback_casts_output_to_out_dtype(self):
        """Tier 5: x is cast to the weight dtype and the output to out_dtype."""
        gate = AscendGateLinear(
            input_size=16,
            output_size=4,
            bias=False,
            out_dtype=torch.bfloat16,
            prefix="test.gate",
        )
        # Weight stays fp32 (test default dtype); bf16 x -> fp32 compute,
        # then the output is cast to the requested bf16 out_dtype.
        hidden_states = torch.randn(2, 16, dtype=torch.bfloat16)
        with patch.object(gate.quant_method, "apply", side_effect=_cpu_unquantized_apply):
            output, output_bias = gate(hidden_states)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.shape, (2, 4))
        self.assertIsNone(output_bias)

    def test_tier1_ascendc_tiny_m_gemv_dispatch(self):
        """Custom op dispatches 1<=M<=16 contiguous to tiny_m_bf16_gemv, else torch.mm."""
        w = torch.randn(256, 512, dtype=torch.bfloat16)
        fake_gemv = mock.Mock(side_effect=lambda x, wt, fp32: torch.empty(x.shape[0], wt.shape[0], dtype=torch.float32))
        fake_ns = mock.Mock(tiny_m_bf16_gemv=fake_gemv)

        with (
            patch.object(gate_linear_mod, "is_950", return_value=False),
            patch.object(torch.ops, "_C_ascend", fake_ns, create=True),
            patch("vllm_ascend.ops.fused_moe.gate_linear.torch.mm") as mm,
        ):
            mm.side_effect = lambda a, b, out_dtype: torch.empty(a.shape[0], b.shape[1], dtype=out_dtype)

            # Tiny M in [1, 16] contiguous -> AscendC GEMV with out_fp32=True.
            for m in (1, 4, 16):
                x = torch.randn(m, 512, dtype=torch.bfloat16)
                out = gate_linear_mod._ascend_gate_linear_bf16_fp32(x, w)
                self.assertEqual(out.shape, (m, 256))
                self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(fake_gemv.call_count, 3)
            self.assertEqual(mm.call_count, 0)
            self.assertTrue(fake_gemv.call_args.args[2])

            # M=0, M=17, and non-contiguous inputs -> Tier 4 torch.mm fallback.
            gate_linear_mod._ascend_gate_linear_bf16_fp32(torch.empty(0, 512, dtype=torch.bfloat16), w)
            gate_linear_mod._ascend_gate_linear_bf16_fp32(torch.randn(17, 512, dtype=torch.bfloat16), w)
            x_noncontig = torch.randn(512, 4, dtype=torch.bfloat16).t()
            self.assertFalse(x_noncontig.is_contiguous())
            gate_linear_mod._ascend_gate_linear_bf16_fp32(x_noncontig, w)
            self.assertEqual(fake_gemv.call_count, 3)
            self.assertEqual(mm.call_count, 3)

    def test_tier1_fake_impl_shape_and_dtype(self):
        x = torch.empty(5, 7168, dtype=torch.bfloat16, device="meta")
        w = torch.empty(896, 7168, dtype=torch.bfloat16, device="meta")
        out = gate_linear_mod._ascend_gate_linear_bf16_fp32_fake(x, w)
        self.assertEqual(out.shape, (5, 896))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.device, x.device)

    def test_tier1_forward_shape_and_device_guards(self):
        """Eligible NPU shapes dispatch via custom op; A5/CPU/unaligned shapes stay on torch.mm."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        gate = AscendGateLinear(
            input_size=512,
            output_size=64,
            bias=False,
            out_dtype=torch.float32,
            prefix="test.gate",
        )
        gate.weight.data = gate.weight.data.to(torch.bfloat16)

        with (
            patch.object(gate_linear_mod, "_use_ascendc_tiny_m_gemv", return_value=True),
            patch.object(torch.ops.vllm, "ascend_gate_linear_bf16_fp32") as custom_op,
            patch("vllm_ascend.ops.fused_moe.gate_linear.torch.mm") as mm,
        ):
            custom_op.side_effect = lambda a, b: torch.empty(
                a.shape[0], b.shape[0], dtype=torch.float32, device=a.device
            )
            mm.side_effect = lambda a, b, out_dtype: torch.empty(
                a.shape[0], b.shape[1], dtype=out_dtype, device=a.device
            )

            # CPU input stays on torch.mm even if shape matches.
            gate(torch.randn(4, 512, dtype=torch.bfloat16))
            self.assertEqual(custom_op.call_count, 0)
            self.assertEqual(mm.call_count, 1)

            # Eligible NPU input dispatches to custom op.
            with FakeTensorMode():
                gate.weight = torch.nn.Parameter(torch.empty(64, 512, dtype=torch.bfloat16, device="npu:0"))
                x_npu = torch.empty(4, 512, dtype=torch.bfloat16, device="npu:0")
                out, bias = gate(x_npu)
            self.assertEqual(custom_op.call_count, 1)
            self.assertEqual(out.shape, (4, 64))
            self.assertEqual(out.dtype, torch.float32)
            self.assertIsNone(bias)

            # Unaligned K falls back to torch.mm even on NPU.
            with FakeTensorMode():
                gate.weight = torch.nn.Parameter(torch.empty(64, 300, dtype=torch.bfloat16, device="npu:0"))
                x_unaligned = torch.empty(4, 300, dtype=torch.bfloat16, device="npu:0")
                gate(x_unaligned)
            self.assertEqual(custom_op.call_count, 1)
            self.assertEqual(mm.call_count, 2)


if __name__ == "__main__":
    unittest.main()
