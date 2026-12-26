import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.fused_moe import situ_compile
from vllm_ascend.ops.fused_moe.moe_mlp import _apply_situ, _unified_apply_activation
from vllm_ascend.ops.fused_moe.situ_compile import apply_situ_compiled, cann_tanh, fused_situ, situ_precise_mul

MOE_MLP = "vllm_ascend.ops.fused_moe.moe_mlp"
SITU_COMPILE = "vllm_ascend.ops.fused_moe.situ_compile"


class TestCANNTanh(unittest.TestCase):
    def test_matches_torch_tanh_within_approximation(self):
        x = torch.linspace(-10, 10, 4001, dtype=torch.float32)
        out = cann_tanh(x)
        self.assertTrue(torch.allclose(out, torch.tanh(x), atol=1e-3, rtol=1e-3))

    def test_large_magnitude_saturates_with_sign(self):
        x = torch.tensor([-20.0, -9.010913848876953125, 9.010913848876953125, 20.0])
        out = cann_tanh(x)
        self.assertTrue(torch.equal(out, torch.tensor([-1.0, -1.0, 1.0, 1.0])))

    def test_piecewise_boundary_is_continuous_enough(self):
        boundary = 0.60000002384185791016
        x = torch.tensor([boundary - 1e-6, boundary, boundary + 1e-6])
        out = cann_tanh(x)
        self.assertTrue(torch.allclose(out, torch.tanh(x), atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.all(out[:-1] <= out[1:]))


class TestFusedSitu(unittest.TestCase):
    def test_close_to_eager_reference(self):
        hidden_states = torch.randn(4, 16) * 3
        out = fused_situ(hidden_states, beta=4.0, linear_beta=25.0)
        ref = _apply_situ(hidden_states, beta=4.0, linear_beta=25.0)
        self.assertEqual(out.dtype, ref.dtype)
        self.assertTrue(torch.allclose(out, ref, atol=1e-3, rtol=1e-3))

    def test_without_linear_beta(self):
        hidden_states = torch.randn(4, 16)
        out = fused_situ(hidden_states, beta=1.0, linear_beta=None)
        ref = _apply_situ(hidden_states, beta=1.0, linear_beta=None)
        self.assertTrue(torch.allclose(out, ref, atol=1e-3, rtol=1e-3))

    def test_precise_mul_eager_semantics(self):
        left = torch.randn(4, 8)
        right = torch.randn(4, 8)
        self.assertTrue(torch.equal(situ_precise_mul(left, right), left * right))


class TestSituCompileFallback(unittest.TestCase):
    def setUp(self):
        situ_compile._compile_failed = False

    def tearDown(self):
        situ_compile._compile_failed = False

    def test_compile_failure_falls_back_to_eager(self):
        hidden_states = torch.randn(4, 16)
        with patch(f"{SITU_COMPILE}._get_compiled_situ", side_effect=RuntimeError("no A5")):
            out = apply_situ_compiled(hidden_states, beta=4.0, linear_beta=25.0)
        ref = _apply_situ(hidden_states, beta=4.0, linear_beta=25.0)
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(situ_compile._compile_failed)

    def test_after_failure_uses_eager_without_retry(self):
        hidden_states = torch.randn(4, 16)
        situ_compile._compile_failed = True
        with patch(f"{SITU_COMPILE}._get_compiled_situ") as mock_get:
            out = apply_situ_compiled(hidden_states, beta=4.0, linear_beta=25.0)
        mock_get.assert_not_called()
        ref = _apply_situ(hidden_states, beta=4.0, linear_beta=25.0)
        self.assertTrue(torch.equal(out, ref))


class TestSituBranch(unittest.TestCase):
    def test_unified_activation_uses_compiled_path_when_enabled(self):
        mlp_compute_input = SimpleNamespace(
            activation=MoEActivation.SITU,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
        )
        with (
            patch(f"{MOE_MLP}.situ_compile_enabled", return_value=True),
            patch(f"{MOE_MLP}.apply_situ_compiled", return_value="out") as mock_compiled,
        ):
            hidden_states = torch.randn(4, 16)
            out = _unified_apply_activation(mlp_compute_input, hidden_states, quant_method=None)
        self.assertEqual(out, "out")
        mock_compiled.assert_called_once_with(hidden_states, beta=4.0, linear_beta=25.0)


if __name__ == "__main__":
    unittest.main()
