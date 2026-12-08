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
        with patch.dict(sys.modules, {"torch": self.torch, "torch_npu": self.npu, "deep_gemm": self.gemm}):
            spec.loader.exec_module(self.adapter)
        self.layer = SimpleNamespace(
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
            topk_ids=MagicMock(),
            topk_weights=MagicMock(),
        )
        self.dispatcher = SimpleNamespace(
            ep_world_size=8, ep_rank_id=0, moe_all_to_all_group_name="test_ep", max_num_tokens_per_rank=2048
        )
        self.weights = SimpleNamespace(shared_w1=None)

    def run_rejected(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.npu.npu_moe_distribute_dispatch_v2.assert_not_called()
        self.gemm.m_grouped_fp8_fp4_gemm_nt_contiguous.assert_not_called()

    def test_empty_input_rejected_before_collective(self):
        self.hidden.shape = (0, 1024)
        self.run_rejected("nonempty")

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
        del self.layer.deepgemm_w4a4_w13_weight
        self.run_rejected("prepared W4A4")

    def test_redundant_experts_rejected(self):
        self.inp.routing.global_redundant_expert_num = 1
        self.run_rejected("redundant")

    def test_shared_fp4_rejected(self):
        self.weights.shared_w1 = [SimpleNamespace(dtype=self.torch.uint8, ndim=2)]
        self.run_rejected("MXFP8 shared")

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

    def test_chunk_tail_counts_and_shared_scaling(self):
        self.weights.shared_w1 = [SimpleNamespace(dtype=self.torch.float8_e4m3fn, ndim=2)]
        self.weights.shared_w2 = [SimpleNamespace(dtype=self.torch.float8_e4m3fn, ndim=2)]
        self.weights.shared_w1_scale = [object()]
        self.weights.shared_w2_scale = [object()]
        chunks = [object(), object()]
        self.hidden.__getitem__.side_effect = chunks
        dispatched = [object(), object()]
        self.npu.npu_moe_distribute_dispatch_v2.side_effect = [
            (dispatched[0], "sf1", "assist1", 3, "ep1", None, "scales1"),
            (dispatched[1], "sf2", "assist2", 5, "ep2", None, "scales2"),
        ]
        routed = [object(), object()]
        self.npu.npu_moe_distribute_combine_v2.side_effect = routed
        with patch.object(self.adapter, "expert_mlp") as mlp, patch.object(self.adapter, "shared_mlp") as shared:
            output, counts = self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.assertEqual(counts, 8)
        self.assertEqual(self.hidden.__getitem__.call_args_list[0].args, (slice(0, 256),))
        self.assertEqual(self.hidden.__getitem__.call_args_list[1].args, (slice(256, 512),))
        self.assertEqual(mlp.call_count, 2)
        self.torch.cat.assert_called_once_with(routed, dim=0)
        self.inp.topk_weights.to.return_value.__mul__.assert_called_once_with(2.5)
        shared.assert_called_once_with(
            self.hidden,
            self.weights.shared_w1[0],
            self.weights.shared_w1_scale[0],
            self.weights.shared_w2[0],
            self.weights.shared_w2_scale[0],
        )
        self.assertIs(output, self.torch.cat.return_value.__add__.return_value)
        for call in self.npu.npu_moe_distribute_dispatch_v2.call_args_list:
            self.assertIs(call.kwargs["y_dtype"], self.npu.float4_e2m1fn_x2)
            self.assertEqual(call.kwargs["ep_world_size"], 8)
        for index, call in enumerate(self.npu.npu_moe_distribute_combine_v2.call_args_list, 1):
            self.assertEqual(call.kwargs["ep_send_counts"], f"ep{index}")
            self.assertEqual(call.kwargs["assist_info_for_combine"], f"assist{index}")


if __name__ == "__main__":
    unittest.main()
