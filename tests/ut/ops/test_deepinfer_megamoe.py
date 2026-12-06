# SPDX-License-Identifier: Apache-2.0
"""CPU checks for rejecting unsupported calls before launching device kernels."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class TestDeepInferMegaMoEGuards(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "deepinfer_adapter_under_test", root / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
        )
        self.deep_gemm = MagicMock()
        self.torch = MagicMock()
        dependencies = {
            "deep_gemm": self.deep_gemm,
            "torch": self.torch,
            "torch_npu": MagicMock(),
            "vllm_ascend.distributed.parallel_state": MagicMock(),
        }
        self.adapter = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", dependencies):
            spec.loader.exec_module(self.adapter)
        self.dispatcher = SimpleNamespace(max_num_tokens_per_rank=16, ep_world_size=8)
        self.weights = SimpleNamespace(shared_w1=None)
        self.inp = SimpleNamespace(
            layer=SimpleNamespace(deepinfer_moe_shape=(2, 1024, 1024)),
            dynamic_eplb=False,
            activation="silu",
            routing=SimpleNamespace(apply_router_weight_on_input=False),
            hidden_states=SimpleNamespace(dtype=self.torch.bfloat16, shape=(17, 1024)),
            topk_ids=SimpleNamespace(shape=(17, 2)),
        )

    def run_rejected(self, exception, message):
        with self.assertRaisesRegex(exception, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.deep_gemm.fp8_fp4_mega_moe.assert_not_called()

    def test_dynamic_eplb_cannot_use_contiguous_expert_layout(self):
        self.inp.dynamic_eplb = True
        self.run_rejected(ValueError, "dynamic EPLB")

    def test_input_router_weighting_is_not_silently_reinterpreted(self):
        self.inp.routing.apply_router_weight_on_input = True
        self.run_rejected(ValueError, "output router weighting")

    def test_untransformed_weights_never_reach_kernel(self):
        del self.inp.layer.deepinfer_moe_shape
        self.run_rejected(RuntimeError, "transformed before inference")

    def test_capacity_overflow_never_launches_kernel(self):
        self.run_rejected(ValueError, "17 tokens; registered capacity is 16")

    def test_cross_layer_configuration_change_is_rejected(self):
        self.dispatcher.deepinfer_symm_buffer = object()
        self.dispatcher.deepinfer_buffer_shape = (16, 16, 2, 1024, 2048, 0)
        self.run_rejected(ValueError, "same registered buffer configuration")

    def test_fp4_routed_weights_cannot_enter_w8a8_transformation(self):
        layer = SimpleNamespace(
            w13_weight=SimpleNamespace(data=SimpleNamespace(dtype=object(), ndim=3)),
            w13_weight_scale=SimpleNamespace(data=object()),
        )
        with self.assertRaisesRegex(ValueError, "MXFP8 routed weights"):
            self.adapter.prepare_weights(layer)
        self.deep_gemm.transform_weights_for_mega_moe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
