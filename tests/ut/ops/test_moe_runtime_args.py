#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
#
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    MoETokenDispatchOutput,
    build_token_dispatch_input,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.quantization.quant_type import QuantType

MXFP4_TEST_DTYPE = getattr(torch, "float4_e2m1fn_x2", torch.float16)
EXPECTED_DEFAULT_SWIGLUSTEP_LIMIT = 7.0


def _get_test_mxfp_dtype(quant_type: QuantType) -> torch.dtype | None:
    if quant_type == QuantType.W8A8MXFP:
        return torch.float8_e4m3fn
    if quant_type == QuantType.W4A4MXFP:
        return MXFP4_TEST_DTYPE
    if quant_type == QuantType.W4A8MXFP:
        return torch.float8_e4m3fn
    return None


class TestMoERuntimeArgs(unittest.TestCase):
    def test_allgather_key_value_groups_require_eligible_sparse_routing(self):
        for experts, tokens, allow_key_value_groups, redundant_experts, expected_mode in (
            (128, 0, True, 0, 1),
            (128, 1, True, 0, 2),
            (128, 4, True, 0, 2),
            (128, 5, True, 0, 1),
            (128, 32, True, 0, 1),
            (128, 1, False, 0, 1),
            (128, 1, True, 1, 1),
            (1024, 1, True, 0, 2),
            (1025, 1, True, 0, 1),
        ):
            with self.subTest(
                experts=experts, tokens=tokens, allowed=allow_key_value_groups, redundant=redundant_experts
            ):
                dispatcher = TokenDispatcherWithAllGather(top_k=8, num_experts=experts, num_local_experts=experts)
                hidden = torch.empty(tokens, 32, dtype=torch.bfloat16)
                topk_ids = torch.zeros(tokens, 8, dtype=torch.int32)
                topk_weights = torch.ones(tokens, 8)
                groups = torch.empty((experts, 2) if expected_mode == 2 else (experts,), dtype=torch.int64)
                rows = torch.arange(tokens * 8, dtype=torch.int32)
                routed = hidden.repeat_interleave(8, dim=0)
                fused_input = build_fused_experts_input(
                    hidden_states=hidden,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    quant_type=QuantType.NONE,
                    global_redundant_expert_num=redundant_experts,
                    allow_key_value_groups=allow_key_value_groups,
                )
                with patch.object(
                    DeviceOperator, "npu_moe_init_routing", return_value=(routed, rows, groups, None)
                ) as route:
                    output = dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused_input))
                self.assertEqual(route.call_args.kwargs["expert_tokens_num_type"], expected_mode)
                self.assertEqual(route.call_args.kwargs["active_num"], tokens * 8)
                self.assertEqual(output.group_list_type, expected_mode)
                self.assertIs(output.group_list, groups)
                self.assertIs(output.combine_metadata.expanded_row_idx, rows)
                self.assertIs(output.combine_metadata.topk_weights, topk_weights)

    def test_build_mlp_compute_input_preserves_situ_parameters(self):
        fused_experts_input = build_fused_experts_input(
            hidden_states=torch.randn(2, 4),
            topk_weights=torch.ones(2, 1),
            topk_ids=torch.zeros(2, 1, dtype=torch.int32),
            w1=torch.randn(1, 4, 8),
            w2=torch.randn(1, 8, 4),
            quant_type=QuantType.NONE,
            activation=MoEActivation.SITU,
        )
        token_dispatch_output = MoETokenDispatchOutput(
            hidden_states=fused_experts_input.hidden_states,
            group_list=torch.tensor([2], dtype=torch.int64),
            group_list_type=1,
            dynamic_scale=None,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=fused_experts_input.topk_weights,
                expanded_row_idx=torch.arange(2, dtype=torch.int32),
                restore_shape=torch.Size([2, 4]),
            ),
        )
        moe_config = SimpleNamespace(
            activation=MoEActivation.SITU,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
        )

        mlp_compute_input = build_mlp_compute_input(
            fused_experts_input=fused_experts_input,
            token_dispatch_output=token_dispatch_output,
            moe_config=moe_config,
            use_fusion_ops=False,
        )

        self.assertEqual(mlp_compute_input.activation, MoEActivation.SITU)
        self.assertEqual(mlp_compute_input.activation_situ_beta, 4.0)
        self.assertEqual(mlp_compute_input.activation_situ_linear_beta, 25.0)

    def test_build_mlp_compute_input_takes_swiglu_limits_from_the_executing_layer(self):
        # Same-shaped layers share the communication object's moe_config, so both
        # limits come from the executing layer. SWIGLUSTEP uses its default for None and 0.0.
        # Only the plain limit falls back to the shared config.
        hidden_states = torch.randn(2, 4)
        token_dispatch_output = MoETokenDispatchOutput(
            hidden_states=hidden_states,
            group_list=torch.tensor([2], dtype=torch.int64),
            group_list_type=1,
            dynamic_scale=None,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=torch.ones(2, 1),
                expanded_row_idx=torch.arange(2, dtype=torch.int32),
                restore_shape=torch.Size([2, 4]),
            ),
        )
        shared_config = SimpleNamespace(swiglu_limit=4.0, activation_situ_beta=None, activation_situ_linear_beta=None)
        for layer, expected in (
            (SimpleNamespace(moe_config=SimpleNamespace(swiglu_limit=5.0)), (5.0, 5.0)),
            (SimpleNamespace(moe_config=SimpleNamespace(swiglu_limit=None)), (0.0, EXPECTED_DEFAULT_SWIGLUSTEP_LIMIT)),
            (SimpleNamespace(moe_config=SimpleNamespace(swiglu_limit=0.0)), (0.0, EXPECTED_DEFAULT_SWIGLUSTEP_LIMIT)),
            (None, (4.0, EXPECTED_DEFAULT_SWIGLUSTEP_LIMIT)),
        ):
            with self.subTest(layer=layer):
                fused_experts_input = build_fused_experts_input(
                    hidden_states=hidden_states,
                    topk_weights=torch.ones(2, 1),
                    topk_ids=torch.zeros(2, 1, dtype=torch.int32),
                    w1=torch.randn(1, 4, 8),
                    w2=torch.randn(1, 8, 4),
                    layer=layer,
                    quant_type=QuantType.NONE,
                )
                mlp_compute_input = build_mlp_compute_input(
                    fused_experts_input=fused_experts_input,
                    token_dispatch_output=token_dispatch_output,
                    moe_config=shared_config,
                    use_fusion_ops=False,
                )
                self.assertEqual((mlp_compute_input.swiglu_limit, mlp_compute_input.swiglustep_limit), expected)

    def test_build_fused_experts_input_preserves_runtime_semantics(self):
        for quant_type in (
            QuantType.NONE,
            QuantType.W4A16,
            QuantType.W4A8,
            QuantType.W8A8,
            QuantType.W8A8MXFP,
            QuantType.W4A4MXFP,
            QuantType.W4A8MXFP,
        ):
            with self.subTest(quant_type=quant_type):
                hidden_states = torch.randn(4, 8)
                topk_weights = torch.randn(4, 2)
                topk_ids = torch.randint(0, 4, (4, 2), dtype=torch.int32)
                fused_experts_input = build_fused_experts_input(
                    hidden_states=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    w1=torch.randn(2, 8, 16),
                    w2=torch.randn(2, 16, 8),
                    quant_type=quant_type,
                    expert_map=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                    global_redundant_expert_num=2,
                    mc2_mask=torch.tensor([True, False, True, False]),
                    apply_router_weight_on_input=True,
                    pertoken_scale=torch.randn(4),
                    activation="gelu",
                    mxfp_act_quant_type=_get_test_mxfp_dtype(quant_type),
                )

                self.assertIs(fused_experts_input.hidden_states, hidden_states)
                self.assertIs(fused_experts_input.topk_weights, topk_weights)
                self.assertIs(fused_experts_input.topk_ids, topk_ids)
                self.assertTrue(fused_experts_input.routing.apply_router_weight_on_input)
                self.assertEqual(fused_experts_input.routing.global_redundant_expert_num, 2)
                self.assertEqual(fused_experts_input.activation, "gelu")
                self.assertEqual(fused_experts_input.quant.quant_type, quant_type)

    def test_build_fused_experts_input_merges_dense_and_quant_weights(self):
        w1 = torch.randn(2, 8, 16)
        w2 = torch.randn(2, 16, 8)
        w1_scale = [torch.randn(1)]
        w2_scale = [torch.randn(1)]
        w1_scale_bias = torch.randn(1)
        w2_scale_bias = torch.randn(1)
        w1_offset = torch.randn(1)
        w2_offset = torch.randn(1)

        fused_experts_input = build_fused_experts_input(
            hidden_states=torch.randn(4, 8),
            topk_weights=torch.randn(4, 2),
            topk_ids=torch.randint(0, 4, (4, 2), dtype=torch.int32),
            w1=w1,
            w2=w2,
            quant_type=QuantType.W8A8,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_scale_bias=w1_scale_bias,
            w2_scale_bias=w2_scale_bias,
            w1_offset=w1_offset,
            w2_offset=w2_offset,
        )

        self.assertIsInstance(fused_experts_input.weights, MoEWeights)
        self.assertIs(fused_experts_input.weights.w1, w1)
        self.assertIs(fused_experts_input.weights.w2, w2)
        self.assertIs(fused_experts_input.weights.w1_scale, w1_scale)
        self.assertIs(fused_experts_input.weights.w2_scale, w2_scale)
        self.assertIs(fused_experts_input.weights.w1_scale_bias, w1_scale_bias)
        self.assertIs(fused_experts_input.weights.w2_scale_bias, w2_scale_bias)
        self.assertIs(fused_experts_input.weights.w1_offset, w1_offset)
        self.assertIs(fused_experts_input.weights.w2_offset, w2_offset)

    def test_build_token_dispatch_input_supports_remapped_topk_ids(self):
        fused_experts_input = build_fused_experts_input(
            hidden_states=torch.randn(2, 4),
            topk_weights=torch.randn(2, 1),
            topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
            w1=torch.randn(1, 4, 8),
            w2=torch.randn(1, 8, 4),
            quant_type=QuantType.NONE,
        )

        token_dispatch_input = build_token_dispatch_input(
            fused_experts_input=fused_experts_input,
        )

        self.assertIs(token_dispatch_input.hidden_states, fused_experts_input.hidden_states)
        self.assertIs(token_dispatch_input.topk_weights, fused_experts_input.topk_weights)
        self.assertIs(token_dispatch_input.routing, fused_experts_input.routing)
        self.assertIs(token_dispatch_input.quant, fused_experts_input.quant)

    def test_build_fused_experts_input_requires_primitive_mxfp_params_for_mxfp_quant(self):
        for quant_type in (QuantType.W8A8MXFP, QuantType.W4A4MXFP, QuantType.W4A8MXFP):
            with (
                self.subTest(quant_type=quant_type),
                self.assertRaisesRegex(ValueError, "primitive MXFP params are required"),
            ):
                build_fused_experts_input(
                    hidden_states=torch.randn(2, 8),
                    topk_weights=torch.randn(2, 2),
                    topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
                    w1=torch.randn(2, 8, 16),
                    w2=torch.randn(2, 16, 8),
                    quant_type=quant_type,
                )

    def test_build_mlp_compute_input_derives_fusion_and_preserves_mxfp_params(self):
        for quant_type, expected_fusion in (
            (QuantType.W8A8MXFP, True),
            (QuantType.W4A4MXFP, True),
            (QuantType.W4A8MXFP, True),
        ):
            with self.subTest(quant_type=quant_type):
                mxfp_dtype = _get_test_mxfp_dtype(quant_type)
                fused_experts_input = build_fused_experts_input(
                    hidden_states=torch.randn(2, 8, dtype=torch.bfloat16),
                    topk_weights=torch.randn(2, 2),
                    topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
                    w1=torch.randn(2, 8, 16),
                    w2=torch.randn(2, 16, 8),
                    quant_type=quant_type,
                    mxfp_act_quant_type=mxfp_dtype,
                    mxfp_weight_quant_type=mxfp_dtype,
                    mxfp_scale_dtype=torch.float32,
                    mxfp_per_token_scale_dtype=torch.float16,
                    mxfp_use_bf16=False,
                    w1_scale=[torch.randn(1)],
                    w2_scale=[torch.randn(1)],
                )
                token_dispatch_output = MoETokenDispatchOutput(
                    hidden_states=torch.randn(4, 8, dtype=torch.bfloat16),
                    group_list=torch.tensor([2, 2], dtype=torch.int64),
                    group_list_type=1,
                    dynamic_scale=torch.randn(4, 1),
                    combine_metadata=MoEAllGatherCombineMetadata(
                        topk_weights=fused_experts_input.topk_weights,
                        expanded_row_idx=torch.arange(4, dtype=torch.int32),
                        restore_shape=torch.Size([2, 8]),
                    ),
                )

                mlp_compute_input = build_mlp_compute_input(
                    fused_experts_input=fused_experts_input,
                    token_dispatch_output=token_dispatch_output,
                    use_fusion_ops=True,
                )

                self.assertIs(mlp_compute_input.hidden_states, token_dispatch_output.hidden_states)
                self.assertIs(mlp_compute_input.weights, fused_experts_input.weights)
                self.assertIs(mlp_compute_input.weights.w1_scale, fused_experts_input.weights.w1_scale)
                self.assertIs(mlp_compute_input.weights.w2_scale, fused_experts_input.weights.w2_scale)
                self.assertEqual(mlp_compute_input.fusion, expected_fusion)
                self.assertTrue(mlp_compute_input.quant.is_mxfp)
                assert mlp_compute_input.quant.mxfp is not None
                self.assertEqual(mlp_compute_input.quant.mxfp.act_quant_type, mxfp_dtype)
                self.assertEqual(mlp_compute_input.quant.mxfp.weight_quant_type, mxfp_dtype)
                self.assertEqual(mlp_compute_input.quant.mxfp.scale_dtype, torch.float32)
                self.assertEqual(mlp_compute_input.quant.mxfp.per_token_scale_dtype, torch.float16)
                self.assertFalse(mlp_compute_input.quant.mxfp.use_bf16)

    def test_build_fused_experts_input_constructs_internal_mxfp_leaf_from_primitives(self):
        for quant_type in (QuantType.W8A8MXFP, QuantType.W4A4MXFP):
            with self.subTest(quant_type=quant_type):
                mxfp_dtype = _get_test_mxfp_dtype(quant_type)
                fused_experts_input = build_fused_experts_input(
                    hidden_states=torch.randn(2, 8, dtype=torch.bfloat16),
                    topk_weights=torch.randn(2, 2),
                    topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
                    w1=torch.randn(2, 8, 16),
                    w2=torch.randn(2, 16, 8),
                    quant_type=quant_type,
                    mxfp_act_quant_type=mxfp_dtype,
                    mxfp_weight_quant_type=mxfp_dtype,
                    mxfp_scale_dtype=torch.float32,
                    mxfp_per_token_scale_dtype=torch.float16,
                    mxfp_use_bf16=False,
                )

                self.assertTrue(fused_experts_input.quant.is_mxfp)
                assert fused_experts_input.quant.mxfp is not None
                self.assertEqual(fused_experts_input.quant.mxfp.act_quant_type, mxfp_dtype)
                self.assertEqual(fused_experts_input.quant.mxfp.weight_quant_type, mxfp_dtype)
                self.assertEqual(fused_experts_input.quant.mxfp.scale_dtype, torch.float32)
                self.assertEqual(fused_experts_input.quant.mxfp.per_token_scale_dtype, torch.float16)
                self.assertFalse(fused_experts_input.quant.mxfp.use_bf16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
