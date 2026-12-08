# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests; native math and distributed correctness need NPU tests."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class TestDeepGemmW4A4(unittest.TestCase):
    def setUp(self):
        self.torch = MagicMock()
        self.npu = MagicMock()
        self.gemm = MagicMock()
        module_path = Path(__file__).parents[3] / "vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"
        spec = importlib.util.spec_from_file_location("w4a4_adapter_under_test", module_path)
        self.adapter = importlib.util.module_from_spec(spec)
        dependencies = {
            "torch": self.torch,
            "torch_npu": self.npu,
            "deep_gemm": self.gemm,
            "vllm_ascend.distributed.parallel_state": MagicMock(),
        }
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(self.adapter)
        self.layer = SimpleNamespace(
            deepgemm_w4a4_moe_shape=(2, 1024, 1024),
            deepgemm_w4a4_w13_weight=SimpleNamespace(shape=(2, 2048, 512)),
            deepgemm_w4a4_w13_scale=object(),
            deepgemm_w4a4_w2_weight=object(),
            deepgemm_w4a4_w2_scale=object(),
            ascend_megamoe_fold_scale=2.5,
        )
        self.hidden = MagicMock(shape=(257, 1024), dtype=self.torch.bfloat16)
        self.inp = SimpleNamespace(
            layer=self.layer,
            hidden_states=self.hidden,
            activation="silu",
            routing=SimpleNamespace(apply_router_weight_on_input=False, global_redundant_expert_num=0),
            topk_ids=MagicMock(shape=(257, 2)),
            topk_weights=MagicMock(),
        )
        self.dispatcher = SimpleNamespace(
            ep_world_size=8, ep_rank_id=0, moe_all_to_all_group_name="test_ep", max_num_tokens_per_rank=2048
        )
        self.weights = SimpleNamespace(shared_w1=None)
        self.npu.npu_dynamic_mx_quant.return_value = (MagicMock(), MagicMock())

    def run_rejected(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.npu.npu_moe_distribute_dispatch_v2.assert_not_called()
        self.gemm.fp8_fp4_mega_moe.assert_not_called()

    def test_empty_rank_participates_without_quantizing_empty_input(self):
        self.hidden.shape = (0, 1024)
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.npu.npu_dynamic_mx_quant.assert_not_called()
        self.gemm.fp8_fp4_mega_moe.assert_called_once()

    def test_capacity_overflow_rejected(self):
        self.hidden.shape = (2049, 1024)
        self.run_rejected("capacity")

    def test_bf16_required(self):
        self.hidden.dtype = self.torch.float32
        self.run_rejected("BF16")

    def test_activation_rejected(self):
        self.inp.activation = "gelu"
        self.run_rejected("SwiGLU")

    def test_input_router_weighting_rejected(self):
        self.inp.routing.apply_router_weight_on_input = True
        self.run_rejected("router weighting")

    def test_missing_prepared_weights_rejected(self):
        del self.layer.deepgemm_w4a4_moe_shape
        self.run_rejected("prepared W4A4")

    def test_redundant_experts_rejected(self):
        self.inp.routing.global_redundant_expert_num = 1
        self.run_rejected("redundant")

    def test_shared_fp4_rejected(self):
        self.weights.shared_w1 = [SimpleNamespace(dtype=self.torch.uint8, ndim=2)]
        self.weights.shared_w1_scale = [object()]
        self.run_rejected("MXFP8 weights")

    def test_reload_rejected(self):
        with self.assertRaisesRegex(ValueError, "reload"):
            self.adapter.prepare_weights(self.layer)

    def test_wrong_routed_weight_dtype_rejected(self):
        layer = SimpleNamespace(
            w13_weight=SimpleNamespace(data=SimpleNamespace(dtype=self.torch.float8_e4m3fn, ndim=3)),
            w13_weight_scale=SimpleNamespace(data=object()),
        )
        with self.assertRaisesRegex(ValueError, "packed MXFP4"):
            self.adapter.prepare_weights(layer)
        self.assertFalse(hasattr(layer, "deepgemm_w4a4_w13_weight"))

    def test_tail_tokens_use_one_fused_call_with_fp4_input(self):
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.gemm.fp8_fp4_mega_moe.assert_called_once()
        self.assertTrue(self.gemm.fp8_fp4_mega_moe.call_args.kwargs["cann_compatible"])
        self.assertEqual(self.gemm.SymmBuffer.call_args.kwargs["mma_type"], "fp4xfp4")
        self.assertIs(self.npu.npu_dynamic_mx_quant.call_args.kwargs["dst_type"], self.npu.float4_e2m1fn_x2)
        self.npu.npu_moe_distribute_dispatch_v2.assert_not_called()
        self.npu.npu_moe_distribute_combine_v2.assert_not_called()
        self.gemm.m_grouped_fp8_fp4_gemm_nt_contiguous.assert_not_called()

    def test_sequential_layers_reuse_symmetric_buffer(self):
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.gemm.SymmBuffer.assert_called_once()
        self.assertEqual(self.gemm.fp8_fp4_mega_moe.call_count, 2)

    def test_changed_buffer_configuration_rejected(self):
        self.dispatcher.deepgemm_w4a4_symm_buffer = object()
        self.dispatcher.deepgemm_w4a4_buffer_shape = (16, 2048, 2, 1024, 2048, 0)
        self.run_rejected("same registered buffer configuration")

    def test_shared_expert_keeps_fp8_input_and_output_router_scaling(self):
        self.weights.shared_w1 = [MagicMock(dtype=self.torch.float8_e4m3fn, ndim=2, shape=(2048, 1024))]
        self.weights.shared_w2 = [MagicMock(dtype=self.torch.float8_e4m3fn, ndim=2, shape=(1024, 1024))]
        self.weights.shared_w1_scale = [MagicMock()]
        self.weights.shared_w2_scale = [MagicMock()]
        shared = ((SimpleNamespace(shape=(8, 256, 1024)), object()), (object(), object()))
        self.gemm.transform_weights_for_mega_moe.return_value = shared
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.assertEqual(self.npu.npu_dynamic_mx_quant.call_count, 2)
        self.assertIs(self.npu.npu_dynamic_mx_quant.call_args_list[0].kwargs["dst_type"], self.npu.float4_e2m1fn_x2)
        self.assertIs(self.npu.npu_dynamic_mx_quant.call_args_list[1].kwargs["dst_type"], self.torch.float8_e4m3fn)
        self.inp.topk_weights.__mul__.assert_called_once_with(2.5)
        self.assertEqual(self.gemm.fp8_fp4_mega_moe.call_args.kwargs["shared_l1_weights"], shared[0])
        self.gemm.SymmBuffer.return_value.shared_l1_acts.__getitem__.return_value.copy_.assert_called_once()
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.gemm.transform_weights_for_mega_moe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
