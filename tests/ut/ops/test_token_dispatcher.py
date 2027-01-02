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
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch

from tests.ut.base import TestBase
from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.device.device_op import A5DeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
)

from vllm_ascend.ops.fused_moe.token_dispatcher import (  # isort: skip
    EXPERT_TOKEN_NUMS_TYPE_COUNT,
    EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
    TokenDispatcherWithAll2AllV,
    TokenDispatcherWithAllGather,
    TokenDispatcherWithMC2,
)
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEMxfpParams, MoEQuantParams
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

MXFP4_TEST_DTYPE = getattr(torch, "float4_e2m1fn_x2", torch.float16)
_ORIG_A5_NPU_DYNAMIC_QUANT = A5DeviceAdaptor.npu_dynamic_quant


def build_token_dispatch_input_fixture(
    *,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    global_redundant_expert_num: int = 0,
    apply_router_weight_on_input: bool = False,
    pertoken_scale: torch.Tensor | None = None,
    quant_type: QuantType = QuantType.NONE,
    comm_quant_mode: int | None = None,
    act_quant_type: torch.dtype | None = None,
    is_per_channel_weight: bool = False,
    mc2_mask: torch.Tensor | None = None,
) -> MoETokenDispatchInput:
    mxfp_spec = None
    if quant_type in (QuantType.W8A8MXFP, QuantType.W4A4MXFP):
        mxfp_spec = MoEMxfpParams(act_quant_type=act_quant_type)
    return MoETokenDispatchInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing=MoeRouterInput(
            expert_map=expert_map,
            global_redundant_expert_num=global_redundant_expert_num,
            mc2_mask=mc2_mask,
            apply_router_weight_on_input=apply_router_weight_on_input,
            pertoken_scale=pertoken_scale,
        ),
        quant=MoEQuantParams(
            quant_type=quant_type,
            comm_quant_mode=comm_quant_mode,
            mxfp=mxfp_spec,
            is_per_channel_weight=is_per_channel_weight,
        ),
    )


class TestTokenDispatcherWithMC2(TestBase):
    def setUp(self):
        self.config_patcher = patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_vllm_config")
        self.mock_get_config = self.config_patcher.start()

        mock_config = MagicMock()

        mock_config.scheduler_config.max_num_seqs = 256

        mock_config.compilation_config.custom_ops = ["all"]

        mock_config.speculative_config = None

        mock_config.parallel_config.tensor_parallel_size = 1
        mock_config.parallel_config.enable_fault_tolerance = False

        self.mock_get_config.return_value = mock_config
        self.standard_mc2_capacity_patch = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.get_standard_mc2_capacity",
            return_value=128,
        )
        self.mock_get_standard_mc2_capacity = self.standard_mc2_capacity_patch.start()

        self.mc2_group = MagicMock()
        self.mc2_group.device_group.return_value._get_backend.return_value.get_hccl_comm_name.return_value = "hccl_123"
        self.mc2_group.rank_in_group = 0
        self.mc2_group.world_size = 8
        self.mc2_group_patch = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.get_mc2_group", return_value=self.mc2_group
        )
        self.mc2_group_patch.start()

        self.rank_group_patch = patch("torch.distributed.get_rank", return_value=0)
        self.rank_group_patch.start()

        # Mock get_forward_context().mc2_mask
        self.forward_context = MagicMock()
        self.forward_context.mc2_mask = torch.tensor([1, 0, 1])
        self.forward_context_patch = patch(
            "vllm.forward_context.get_forward_context", return_value=self.forward_context
        )
        self.forward_context_patch.start()

        # Mock the current hardware profile.
        self.hardware_profile_patch = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A3),
        )
        self.hardware_profile_patch.start()

        # Mock get_ascend_config()
        mock_ascend_config = MagicMock()
        mock_ascend_config.mc2_comm_alg = ""
        mock_ascend_config.eplb_config = MagicMock()
        mock_ascend_config.combine_quant_mode = 0
        self.ascend_config_patch = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.get_ascend_config", return_value=mock_ascend_config
        )
        self.ascend_config_patch.start()
        self.ascend_config_utils_patch = patch("vllm_ascend.utils.get_ascend_config", return_value=mock_ascend_config)
        self.ascend_config_utils_patch.start()
        # Keep a handle so individual tests can set combine_quant_mode.
        self.mock_ascend_config = mock_ascend_config
        self.skip_allreduce_patch = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.should_skip_allreduce_across_dp_group", return_value=False
        )
        self.mock_skip_allreduce = self.skip_allreduce_patch.start()

        kwargs = {"with_quant": False, "top_k": 8, "num_experts": 128}
        self.dispatcher = TokenDispatcherWithMC2(**kwargs)

    def tearDown(self):
        self.config_patcher.stop()
        self.standard_mc2_capacity_patch.stop()
        self.mc2_group_patch.stop()
        self.rank_group_patch.stop()
        self.forward_context_patch.stop()
        self.hardware_profile_patch.stop()
        self.ascend_config_patch.stop()
        self.ascend_config_utils_patch.stop()
        self.skip_allreduce_patch.stop()

    def test_init(self):
        self.assertEqual(self.dispatcher.ep_rank_id, 0)
        self.assertEqual(self.dispatcher.ep_world_size, 8)
        self.assertTrue(self.dispatcher.need_extra_args)
        self.assertEqual(self.dispatcher.global_bs, 0)

    def test_lmhead_sync_keeps_dispatch_and_combine_masks_paired(self):
        for lmhead in (False, True):
            for dcp in (1, 2):
                for base_skip in (False, True):
                    with self.subTest(lmhead=lmhead, dcp=dcp, base_skip=base_skip):
                        config = self.mock_get_config.return_value
                        config.parallel_config.decode_context_parallel_size = dcp
                        self.mock_skip_allreduce.return_value = base_skip
                        with patch("vllm_ascend.utils.lmhead_tp_enable", return_value=lmhead):
                            dispatcher = TokenDispatcherWithMC2(with_quant=False, top_k=1, num_experts=8)
                        uniform = not base_skip or (lmhead and dcp == 1)
                        self.assertEqual(dispatcher.global_bs, 0 if uniform else 1024)
                        mask = torch.tensor([True, True, False, False])
                        dispatch_input = build_token_dispatch_input_fixture(
                            hidden_states=torch.randn(4, 8),
                            topk_weights=torch.ones(4, 1),
                            topk_ids=torch.zeros(4, 1, dtype=torch.int32),
                            expert_map=torch.arange(8),
                            mc2_mask=mask,
                        )
                        with patch(
                            "torch_npu.npu_moe_distribute_dispatch_v2",
                            return_value=(torch.randn(4, 8),) * 5 + (None, None),
                            create=True,
                        ) as dispatch:
                            output = dispatcher.token_dispatch(dispatch_input)
                        dispatch_kwargs = dispatch.call_args.kwargs
                        metadata = output.combine_metadata
                        combine_kwargs = dispatcher.get_combine_mc_kwargs(output.hidden_states, metadata)
                        if uniform:
                            self.assertIs(dispatch_kwargs["x_active_mask"], mask)
                            self.assertIs(metadata.mc2_mask, mask)
                            self.assertIs(combine_kwargs["x_active_mask"], mask)
                        else:
                            self.assertNotIn("x_active_mask", dispatch_kwargs)
                            self.assertIsNone(metadata.mc2_mask)
                            self.assertNotIn("x_active_mask", combine_kwargs)
                        self.assertEqual(dispatch_kwargs["global_bs"], combine_kwargs["global_bs"])

    def test_init_uses_mc2_capacity_for_non_uniform_global_bs(self):
        self.mock_get_config.return_value.parallel_config.tensor_parallel_size = 4
        self.mock_skip_allreduce.return_value = True

        dispatcher = TokenDispatcherWithMC2(with_quant=False, top_k=8, num_experts=128)

        self.mock_get_standard_mc2_capacity.assert_called_with(4)
        self.assertEqual(dispatcher.global_bs, 256)

    def test_mc2_and_fused_mc2_keep_separate_dispatch_capacities(self):
        self.mock_get_config.return_value.parallel_config.tensor_parallel_size = 4
        self.mock_skip_allreduce.return_value = True
        self.mock_get_standard_mc2_capacity.side_effect = afc.get_standard_mc2_capacity
        with patch.object(afc, "_mc2_tokens_capacity", 4096):
            ordinary = TokenDispatcherWithMC2()
            fused = TokenDispatcherWithMC2(fused_mc2=True)

        self.assertEqual((ordinary.max_num_tokens_per_rank, ordinary.global_bs), (512, 4096))
        self.assertEqual((fused.max_num_tokens_per_rank, fused.global_bs), (1024, 8192))

    def test_get_dispatch_mc2_kwargs_with_skip_allreduce_omits_mc2_mask(self):
        self.mock_get_config.return_value.parallel_config.tensor_parallel_size = 4
        self.mock_skip_allreduce.return_value = True
        dispatcher = TokenDispatcherWithMC2(with_quant=False, top_k=8, num_experts=128)

        hidden_states = torch.randn(10, 128)
        topk_ids = torch.randint(0, 8, (10, 1))
        topk_weights = torch.randn(10, 1)
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        mc2_mask = torch.tensor([True, False, True, False])
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            mc2_mask=mc2_mask,
        )

        kwargs = dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)

        self.assertEqual(kwargs["global_bs"], 256)
        self.assertNotIn("x_active_mask", kwargs)

    def test_get_dispatch_mc2_kwargs_without_skip_allreduce_keeps_mc2_mask(self):
        hidden_states = torch.randn(10, 128)
        topk_ids = torch.randint(0, 8, (10, 1))
        topk_weights = torch.randn(10, 1)
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        mc2_mask = torch.tensor([True, False, True, False])
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            mc2_mask=mc2_mask,
        )

        kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)

        self.assertEqual(kwargs["global_bs"], 0)
        self.assertIs(kwargs["x_active_mask"], mc2_mask)

    def test_get_dispatch_mc2_kwargs_without_quant(self):
        hidden_states = torch.randn(10, 128)
        topk_ids = torch.randint(0, 8, (10, 1))
        topk_weights = torch.randn(10, 1)
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            global_redundant_expert_num=0,
            apply_router_weight_on_input=False,
            pertoken_scale=None,
        )
        kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)
        self.assertIn("x", kwargs)
        self.assertIn("expert_ids", kwargs)
        self.assertEqual(kwargs["moe_expert_num"], 8)

    def test_token_permutation_dispatch(self):
        hidden_states = torch.randn(10, 128)
        topk_weights = torch.randn(10, 1)
        topk_ids = torch.randint(0, 8, (10, 1))
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        self.dispatcher.enable_dispatch_v2 = True

        with patch(
            "torch_npu.npu_moe_distribute_dispatch_v2",
            return_value=(torch.randn(10, 128),) * 5 + (None, None),
            create=True,
        ) as mock_dispatch:
            token_dispatch_input = build_token_dispatch_input_fixture(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                expert_map=expert_map,
            )
            output = self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)
            mock_dispatch.assert_called_once()
            self.assertEqual(output.group_list_type, 0)  # group_list_type == 0
            self.assertIsInstance(output.combine_metadata, MoEMC2CombineMetadata)

    def test_w4a8_per_channel_dispatch_uses_count_group_list(self):
        hidden_states = torch.randn(10, 128)
        topk_weights = torch.randn(10, 1)
        topk_ids = torch.randint(0, 8, (10, 1))
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        self.dispatcher.enable_dispatch_v2 = True

        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W4A8,
            is_per_channel_weight=True,
        )
        with patch(
            "torch_npu.npu_moe_distribute_dispatch_v2",
            return_value=(torch.randn(10, 128),) * 5 + (None, None),
            create=True,
        ) as mock_dispatch:
            output = self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        mock_dispatch.assert_called_once()
        self.assertEqual(mock_dispatch.call_args.kwargs["expert_token_nums_type"], EXPERT_TOKEN_NUMS_TYPE_COUNT)
        self.assertEqual(output.group_list_type, EXPERT_TOKEN_NUMS_TYPE_COUNT)

    def test_w4a8_group_dispatch_keeps_prefix_sum_group_list(self):
        hidden_states = torch.randn(10, 128)
        topk_weights = torch.randn(10, 1)
        topk_ids = torch.randint(0, 8, (10, 1))
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])

        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W4A8,
            is_per_channel_weight=False,
        )
        kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)

        self.assertEqual(kwargs["expert_token_nums_type"], EXPERT_TOKEN_NUMS_TYPE_CUMSUM)

    def test_get_combine_mc_kwargs_with_quant(self):
        hidden_states = torch.randn(10, 128, dtype=torch.bfloat16)
        topk_ids = torch.randint(0, 8, (10, 1))
        topk_weights = torch.randn(10, 1)
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        ep_recv_counts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        tp_recv_counts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        assist_info_for_combine = torch.arange(10)

        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )

        combine_metadata = MoEMC2CombineMetadata(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_map=expert_map,
            ep_recv_counts=ep_recv_counts,
            tp_recv_counts=tp_recv_counts,
            assist_info_for_combine=assist_info_for_combine,
            expand_scales=None,
            quant=token_dispatch_input.quant,
        )

        self.dispatcher.need_extra_args = True
        self.dispatcher.enable_dispatch_v2 = True
        self.dispatcher.moe_expert_num = len(expert_map)
        kwargs = self.dispatcher.get_combine_mc_kwargs(hidden_states, combine_metadata)
        self.assertIn("tp_send_counts", kwargs)
        self.assertIs(kwargs["expert_scales"], topk_weights)
        self.assertEqual(kwargs["expert_scales"].dtype, torch.float32)

    def test_get_combine_mc_kwargs_combine_quant_mode(self):
        # combine_quant_mode is a force switch over the combine comm quant_mode:
        # non-zero (4) forces that value for a non-MXFP quant_type even when a
        # per-layer comm_quant_mode is set explicitly, while disabled (0) keeps
        # the default 0.
        cases = [
            # (combine_quant_mode, explicit comm_quant_mode, expected)
            (4, None, 4),
            (0, None, 0),
            (4, 2, 4),
        ]
        for combine_quant_mode, comm_quant_mode, expected in cases:
            with self.subTest(combine_quant_mode=combine_quant_mode, comm_quant_mode=comm_quant_mode):
                hidden_states = torch.randn(10, 128)
                topk_ids = torch.randint(0, 8, (10, 1))
                topk_weights = torch.randn(10, 1)
                expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
                ep_recv_counts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
                tp_recv_counts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
                assist_info_for_combine = torch.arange(10)

                token_dispatch_input = build_token_dispatch_input_fixture(
                    hidden_states=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    expert_map=expert_map,
                    comm_quant_mode=comm_quant_mode,
                )

                combine_metadata = MoEMC2CombineMetadata(
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    expert_map=expert_map,
                    ep_recv_counts=ep_recv_counts,
                    tp_recv_counts=tp_recv_counts,
                    assist_info_for_combine=assist_info_for_combine,
                    expand_scales=None,
                    quant=token_dispatch_input.quant,
                )

                self.dispatcher.moe_expert_num = len(expert_map)
                # The setUp mock_ascend_config is a MagicMock; set the real int value.
                self.mock_ascend_config.combine_quant_mode = combine_quant_mode

                kwargs = self.dispatcher.get_combine_mc_kwargs(hidden_states, combine_metadata)

                self.assertEqual(kwargs["comm_quant_mode"], expected)

    def test_get_dispatch_mc2_kwargs_with_mxfp8_quant(self):
        hidden_states = torch.randn(10, 128)
        topk_ids = torch.randint(0, 8, (10, 1))
        topk_weights = torch.randn(10, 1)
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])

        self.dispatcher.need_shared_expert_args = True
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W8A8MXFP,
            act_quant_type=torch.float8_e4m3fn,
        )

        kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)

        self.assertTrue(token_dispatch_input.quant.dispatch_with_quant)
        self.assertEqual(kwargs["quant_mode"], 4)
        self.assertEqual(kwargs["y_dtype"], torch.float8_e4m3fn)

    def test_get_dispatch_mc2_kwargs_with_mxfp4_quant(self):
        hidden_states = torch.randn(10, 128)
        topk_weights = torch.randn(10, 1)
        topk_ids = torch.randint(0, 8, (10, 1))
        expert_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])

        self.dispatcher.need_shared_expert_args = True
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W4A4MXFP,
            act_quant_type=MXFP4_TEST_DTYPE,
        )
        kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_dispatch_input)

        self.assertTrue(token_dispatch_input.quant.dispatch_with_quant)
        self.assertEqual(kwargs["quant_mode"], 4)
        self.assertIn("y_dtype", kwargs)
        self.assertNotEqual(kwargs["y_dtype"], torch.float8_e4m3fn)
        self.dispatcher.enable_dispatch_v2 = True

        with patch(
            "torch_npu.npu_moe_distribute_dispatch_v2",
            return_value=(
                torch.randn(10, 128),
                torch.randn(10, 1),
                torch.arange(10, dtype=torch.int32),
                torch.tensor([10], dtype=torch.int64),
                torch.tensor([10], dtype=torch.int64),
                torch.tensor([10], dtype=torch.int64),
                torch.randn(10, 1),
            ),
            create=True,
        ) as mock_dispatch:
            output = self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        mock_dispatch.assert_called_once()
        self.assertIsNotNone(output.dynamic_scale)
        self.assertTrue(output.combine_metadata.quant.dispatch_with_quant)

    def test_mxfp8_ceil_dispatch_preserves_fp8_transport(self):
        self.dispatcher.dynamic_mx_quant_scale_alg = 1
        self.dispatcher.need_shared_expert_args = True
        hidden_states = torch.full((2, 128), 1.8984375, dtype=torch.bfloat16)
        quantized = torch.full((2, 128), 240.0).to(torch.float8_e4m3fn)
        scales = torch.full((2, 2, 2), 120, dtype=torch.uint8)
        for comm_mode in (None, 0):
            with self.subTest(comm_mode=comm_mode):
                token_input = build_token_dispatch_input_fixture(
                    hidden_states=hidden_states,
                    topk_weights=torch.ones(2, 1),
                    topk_ids=torch.zeros(2, 1, dtype=torch.int32),
                    expert_map=torch.arange(8),
                    quant_type=QuantType.W8A8MXFP,
                    act_quant_type=torch.float8_e4m3fn,
                    comm_quant_mode=comm_mode,
                )
                with patch("torch_npu.npu_dynamic_mx_quant", return_value=(quantized, scales)) as quantize:
                    kwargs = self.dispatcher.get_dispatch_mc2_kwargs(token_input)
                if comm_mode is None:
                    quantize.assert_called_once_with(hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=1)
                    self.assertIs(kwargs["x"], quantized)
                    self.assertEqual(kwargs["scales"].dtype, torch.float8_e8m0fnu)
                    torch.testing.assert_close(kwargs["scales"].view(torch.uint8), scales.reshape(2, -1))
                    self.assertEqual(kwargs["y_dtype"], torch.float8_e4m3fn)
                else:
                    quantize.assert_not_called()
                    self.assertIs(kwargs["x"], hidden_states)
                self.assertEqual(kwargs["quant_mode"], 0)

    def test_mxfp8_ceil_combine_preserves_bf16_and_explicit_overrides(self):
        self.dispatcher.dynamic_mx_quant_scale_alg = 1
        self.dispatcher.moe_expert_num = 8
        hidden_states = torch.randn(2, 128, dtype=torch.bfloat16)
        for scale_alg, forced_mode, comm_mode, expected in (
            (1, 0, None, 0),
            (0, 0, None, 4),
            (1, 4, None, 4),
            (1, 0, 4, 4),
            (1, 4, 2, 4),
        ):
            with self.subTest(scale_alg=scale_alg, forced_mode=forced_mode, comm_mode=comm_mode):
                self.dispatcher.dynamic_mx_quant_scale_alg = scale_alg
                self.mock_ascend_config.combine_quant_mode = forced_mode
                metadata = MoEMC2CombineMetadata(
                    topk_ids=torch.zeros(2, 1, dtype=torch.int32),
                    topk_weights=torch.ones(2, 1),
                    expert_map=torch.arange(8),
                    ep_recv_counts=torch.ones(8, dtype=torch.int32),
                    tp_recv_counts=torch.ones(1, dtype=torch.int32),
                    assist_info_for_combine=torch.arange(2),
                    expand_scales=None,
                    quant=MoEQuantParams(quant_type=QuantType.W8A8MXFP, comm_quant_mode=comm_mode),
                )
                kwargs = self.dispatcher.get_combine_mc_kwargs(hidden_states, metadata)
                self.assertEqual(kwargs["comm_quant_mode"], expected)
                self.assertIs(kwargs["expand_x"], hidden_states)

    def test_mc2_policy_controls_dispatch_and_combine_quant_modes_on_a5(self):
        from vllm_ascend.quantization.mx_scale_policy import (
            DynamicMXQuantScaleAlg,
            MXQuantScalePolicy,
        )

        qwen_policy = MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
        )
        minimax_policy = MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
            mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
        )

        parallel_cfg = SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            enable_fault_tolerance=False,
        )
        shared_quant = SimpleNamespace()
        qwen_mc = SimpleNamespace(mx_quant_scale_policy=qwen_policy)
        minimax_mc = SimpleNamespace(mx_quant_scale_policy=minimax_policy)

        qwen_config = SimpleNamespace(model_config=qwen_mc, parallel_config=parallel_cfg, quant_config=shared_quant)
        minimax_config = SimpleNamespace(
            model_config=minimax_mc, parallel_config=parallel_cfg, quant_config=shared_quant
        )

        hidden_states = torch.randn(4, 16, dtype=torch.bfloat16)
        topk_ids = torch.randint(0, 8, (4, 2), dtype=torch.int32)
        topk_weights = torch.randn(4, 2, dtype=torch.float32)
        dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=torch.arange(8),
            quant_type=QuantType.W8A8MXFP,
        )
        combine_meta = MoEMC2CombineMetadata(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_map=torch.arange(8),
            ep_recv_counts=torch.ones(8, dtype=torch.int32),
            tp_recv_counts=torch.ones(1, dtype=torch.int32),
            assist_info_for_combine=torch.arange(4, dtype=torch.int32),
            expand_scales=None,
            quant=MoEQuantParams(quant_type=QuantType.W8A8MXFP),
        )
        a5_profile = get_hardware_profile(AscendDeviceType.A5)
        self.mock_ascend_config.combine_quant_mode = 0

        with (
            patch("vllm_ascend.quantization.utils.get_current_hardware_profile", return_value=a5_profile),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_hardware_profile", return_value=a5_profile),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_vllm_config", return_value=qwen_config),
            patch(
                "vllm_ascend.ops.fused_moe.token_dispatcher.should_skip_allreduce_across_dp_group", return_value=False
            ),
            patch("torch_npu.npu_dynamic_mx_quant", create=True) as mock_quant,
        ):
            qwen_mc2 = TokenDispatcherWithMC2(top_k=2, num_experts=8, num_local_experts=4)
            self.assertEqual(qwen_mc2.dynamic_mx_quant_scale_alg, 0)
            qwen_dispatch_kwargs = qwen_mc2.get_dispatch_mc2_kwargs(dispatch_input)
            qwen_combine_kwargs = qwen_mc2.get_combine_mc_kwargs(hidden_states, combine_meta)
            mock_quant.assert_not_called()
        self.assertEqual(qwen_dispatch_kwargs["quant_mode"], 4)
        self.assertEqual(qwen_combine_kwargs["comm_quant_mode"], 4)

        quantized = torch.zeros(4, 16, dtype=torch.float8_e4m3fn)
        scales = torch.ones(4, 1, 2, dtype=torch.uint8)
        with (
            patch("vllm_ascend.quantization.utils.get_current_hardware_profile", return_value=a5_profile),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_hardware_profile", return_value=a5_profile),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_vllm_config", return_value=minimax_config),
            patch(
                "vllm_ascend.ops.fused_moe.token_dispatcher.should_skip_allreduce_across_dp_group", return_value=False
            ),
            patch("torch_npu.npu_dynamic_mx_quant", return_value=(quantized, scales), create=True) as mock_quant,
        ):
            minimax_mc2 = TokenDispatcherWithMC2(top_k=2, num_experts=8, num_local_experts=4)
            self.assertEqual(minimax_mc2.dynamic_mx_quant_scale_alg, 1)
            minimax_dispatch_kwargs = minimax_mc2.get_dispatch_mc2_kwargs(dispatch_input)
            minimax_combine_kwargs = minimax_mc2.get_combine_mc_kwargs(hidden_states, combine_meta)
            mock_quant.assert_called_once_with(hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=1)
        self.assertEqual(minimax_dispatch_kwargs["quant_mode"], 0)
        self.assertEqual(minimax_combine_kwargs["comm_quant_mode"], 0)


@pytest.mark.parametrize("prequantized", [False, True])
def test_allgather_mxfp8_ceil_quantization(prequantized):
    dispatcher = TokenDispatcherWithAllGather(top_k=1, num_local_experts=2)
    original = torch.full((2, 128), 1.8984375, dtype=torch.bfloat16)
    quantized = torch.full((2, 128), 240.0).to(torch.float8_e4m3fn)
    scales = torch.full((2, 2, 2), 120, dtype=torch.uint8)
    token_input = build_token_dispatch_input_fixture(
        hidden_states=quantized if prequantized else original,
        topk_weights=torch.ones(2, 1),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        pertoken_scale=scales if prequantized else None,
        quant_type=QuantType.W8A8MXFP,
        act_quant_type=torch.float8_e4m3fn,
    )
    with (
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_dynamic_mx_quant_scale_alg", return_value=1, create=True),
        patch("torch_npu.npu_dynamic_mx_quant", return_value=(quantized, scales)) as quantize,
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
            return_value=(quantized, torch.arange(2), torch.ones(2, dtype=torch.int32), scales),
        ) as route,
    ):
        output = dispatcher.token_dispatch(token_input)
    if prequantized:
        quantize.assert_not_called()
    else:
        quantize.assert_called_once_with(original, dst_type=torch.float8_e4m3fn, scale_alg=1)
    assert route.call_args.args[0] is quantized
    assert route.call_args.kwargs["quant_mode"] == -1
    assert route.call_args.kwargs["scale"] is scales
    assert output.dynamic_scale is scales


@patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_dynamic_mx_quant_scale_alg", return_value=0)
def test_allgather_token_dispatch_quant_mode_without_dynamic_scale(_scale_alg):
    dispatcher = TokenDispatcherWithAllGather(top_k=2, num_experts=128)
    hidden_states = torch.randn(3, 128)
    topk_weights = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]])
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32)
    init_routing_output = (
        torch.randn(6, 128),
        torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32),
        torch.tensor([2, 2, 2], dtype=torch.int32),
        torch.randn(6, 4),
    )

    cases = [
        {
            "quant_type": QuantType.W8A8MXFP,
            "act_quant_type": torch.float8_e4m3fn,
            "expected_quant_mode": 3,
            "expected_act_quant_type": torch.float8_e4m3fn,
            "expect_dynamic_scale": True,
        },
        {
            "quant_type": QuantType.W4A4MXFP,
            "act_quant_type": MXFP4_TEST_DTYPE,
            "expected_quant_mode": -1,
            "expected_act_quant_type": None,
            "expect_dynamic_scale": False,
        },
    ]
    for case in cases:
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            quant_type=case["quant_type"],
            act_quant_type=case["act_quant_type"],
        )

        with patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
            return_value=init_routing_output,
        ) as mock_init_routing:
            output = dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        init_kwargs = mock_init_routing.call_args.kwargs
        assert init_kwargs["quant_mode"] == case["expected_quant_mode"]
        assert init_kwargs["act_quant_type"] == case["expected_act_quant_type"]
        assert (output.dynamic_scale is not None) == case["expect_dynamic_scale"]


def test_allgather_token_dispatch_mxfp4_keeps_prequantized_scale():
    dispatcher = TokenDispatcherWithAllGather(top_k=2, num_experts=128)
    hidden_states = torch.randn(3, 128)
    topk_weights = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]])
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32)
    pertoken_scale = torch.randn(3, 4)
    returned_scale = torch.randn(6, 4)
    init_routing_output = (
        torch.randn(6, 128),
        torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32),
        torch.tensor([2, 2, 2], dtype=torch.int32),
        returned_scale,
    )

    token_dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        pertoken_scale=pertoken_scale,
        quant_type=QuantType.W4A4MXFP,
        act_quant_type=MXFP4_TEST_DTYPE,
    )

    with patch(
        "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
        return_value=init_routing_output,
    ) as mock_init_routing:
        output = dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

    init_kwargs = mock_init_routing.call_args.kwargs
    assert init_kwargs["scale"] is pertoken_scale
    assert init_kwargs["quant_mode"] == -1
    assert init_kwargs["act_quant_type"] == MXFP4_TEST_DTYPE
    assert output.dynamic_scale is returned_scale


@pytest.mark.parametrize(
    ("tokens", "local_experts", "scale_alg", "expected_mode"),
    [
        (128, 8, DynamicMXQuantScaleAlg.MAX_EXPONENT, 9),
        (127, 8, DynamicMXQuantScaleAlg.MAX_EXPONENT, -1),
        (128, 4, DynamicMXQuantScaleAlg.MAX_EXPONENT, -1),
        (128, 8, DynamicMXQuantScaleAlg.CEIL, -1),
        (128, 8, DynamicMXQuantScaleAlg.FP4_CEIL, -1),
    ],
)
def test_allgather_mxfp4_routing_without_scale(tokens, local_experts, scale_alg, expected_mode):
    dispatcher = TokenDispatcherWithAllGather(top_k=8, num_local_experts=local_experts)
    states = torch.empty(4128, tokens, dtype=torch.bfloat16, device="meta").T
    dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=states,
        topk_weights=torch.empty(tokens, 8, device="meta"),
        topk_ids=torch.empty(tokens, 8, dtype=torch.int32, device="meta"),
        expert_map=torch.arange(8, device="meta") if local_experts < 8 else None,
        quant_type=QuantType.W4A4MXFP,
        act_quant_type=MXFP4_TEST_DTYPE,
    )
    module = "vllm_ascend.ops.fused_moe.token_dispatcher"
    scales = torch.empty(0)
    with (
        patch(f"{module}.get_ep_group", return_value=SimpleNamespace(rank_in_group=0)),
        patch(f"{module}.get_dynamic_mx_quant_scale_alg", return_value=scale_alg),
        patch(
            f"{module}.DeviceOperator.npu_moe_init_routing",
            return_value=(states, torch.empty(0), torch.empty(local_experts, dtype=torch.int32), scales),
        ) as route,
    ):
        output = dispatcher.token_dispatch(dispatch_input)

    assert route.call_args.kwargs["quant_mode"] == expected_mode
    assert output.dynamic_scale is (scales if expected_mode == 9 else None)


@pytest.mark.parametrize(
    ("policy_name", "profile_kind", "expected_mode"),
    [
        ("qwen3_5", "a5", 9),
        ("qwen3_5", "generic_mx_without_qwen_cap", 9),
        ("minimax_m3", "a5", -1),
        ("minimax_m3", "generic_mx_without_qwen_cap", -1),
    ],
)
def test_allgather_mxfp4_mode9_respects_model_fp4_policy(policy_name, profile_kind, expected_mode):
    from vllm_ascend.quantization.mx_scale_policy import MXQuantScalePolicy

    profile = (
        get_hardware_profile(AscendDeviceType.A5)
        if profile_kind == "a5"
        else SimpleNamespace(supports=lambda cap: cap == HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE)
    )
    policy = (
        MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
        )
        if policy_name == "qwen3_5"
        else MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
            mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
        )
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(mx_quant_scale_policy=policy),
        quant_config=SimpleNamespace(),
    )
    dispatcher = TokenDispatcherWithAllGather(top_k=8, num_local_experts=8)
    states = torch.empty(4128, 128, dtype=torch.bfloat16, device="meta").T
    dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=states,
        topk_weights=torch.empty(128, 8, device="meta"),
        topk_ids=torch.empty(128, 8, dtype=torch.int32, device="meta"),
        expert_map=None,
        quant_type=QuantType.W4A4MXFP,
        act_quant_type=MXFP4_TEST_DTYPE,
    )
    module = "vllm_ascend.ops.fused_moe.token_dispatcher"
    scales = torch.empty(0)
    with (
        patch(
            "vllm_ascend.quantization.utils.get_current_hardware_profile",
            return_value=profile,
        ),
        patch("vllm.config.get_current_vllm_config", return_value=cfg),
        patch("vllm.forward_context.is_forward_context_available", return_value=True),
        patch(
            "vllm.forward_context.get_forward_context",
            return_value=SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": 1}),
        ),
        patch(
            f"{module}.DeviceOperator.npu_moe_init_routing",
            return_value=(states, torch.empty(0), torch.empty(8, dtype=torch.int32), scales),
        ) as route,
    ):
        output = dispatcher.token_dispatch(dispatch_input)

    assert route.call_args.kwargs["quant_mode"] == expected_mode
    assert output.dynamic_scale is (scales if expected_mode == 9 else None)


@pytest.mark.parametrize("config_unavailable_mode", ["assertion_error", "none"])
@pytest.mark.parametrize(
    ("policy_name", "expected_mode"),
    [
        ("qwen3_5", 9),
        ("minimax_m3", -1),
    ],
)
def test_allgather_mxfp4_mode9_uses_platform_forward_context_without_current_vllm_config(
    policy_name,
    expected_mode,
    config_unavailable_mode,
):
    from vllm_ascend.platform import NPUPlatform
    from vllm_ascend.quantization.mx_scale_policy import MXQuantScalePolicy

    policy = (
        MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
        )
        if policy_name == "qwen3_5"
        else MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
            mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
        )
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(mx_quant_scale_policy=policy),
        quant_config=SimpleNamespace(),
    )
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    with (
        patch("vllm_ascend.quantization.utils.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            side_effect=AssertionError("TP uninitialized"),
        ),
    ):
        fc_kwargs = NPUPlatform.set_additional_forward_context(
            attn_metadata=None, vllm_config=cfg, dp_metadata=None, num_tokens=128
        )

    dispatcher = TokenDispatcherWithAllGather(top_k=8, num_local_experts=8)
    states = torch.empty(4128, 128, dtype=torch.bfloat16, device="meta").T
    dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=states,
        topk_weights=torch.empty(128, 8, device="meta"),
        topk_ids=torch.empty(128, 8, dtype=torch.int32, device="meta"),
        expert_map=None,
        quant_type=QuantType.W4A4MXFP,
        act_quant_type=MXFP4_TEST_DTYPE,
    )
    module = "vllm_ascend.ops.fused_moe.token_dispatcher"
    scales = torch.empty(0)
    config_patch = (
        patch("vllm.config.get_current_vllm_config", side_effect=AssertionError("unset"))
        if config_unavailable_mode == "assertion_error"
        else patch("vllm.config.get_current_vllm_config", return_value=None)
    )
    with (
        patch("vllm_ascend.quantization.utils.get_current_hardware_profile", return_value=a5_profile),
        config_patch,
        patch("vllm.forward_context.is_forward_context_available", return_value=True),
        patch(
            "vllm.forward_context.get_forward_context",
            return_value=SimpleNamespace(additional_kwargs=fc_kwargs),
        ),
        patch(
            f"{module}.DeviceOperator.npu_moe_init_routing",
            return_value=(states, torch.empty(0), torch.empty(8, dtype=torch.int32), scales),
        ) as route,
    ):
        output = dispatcher.token_dispatch(dispatch_input)

    assert route.call_args.kwargs["quant_mode"] == expected_mode
    assert output.dynamic_scale is (scales if expected_mode == 9 else None)


@pytest.mark.parametrize(
    ("quant_type", "has_ctx", "no_lora", "expected_quant_mode", "expect_dynamic_scale"),
    [
        (QuantType.W8A8, True, False, -1, False),
        (QuantType.W8A8, True, True, -1, False),
        (QuantType.W4A8, True, True, -1, False),
        (QuantType.W8A8, False, True, 1, True),
    ],
)
def test_allgather_w8a8_lora_controls_dispatch_quantization(
    quant_type,
    has_ctx,
    no_lora,
    expected_quant_mode,
    expect_dynamic_scale,
):
    dispatcher = TokenDispatcherWithAllGather(top_k=1, num_experts=2)
    dispatcher.set_lora_context(MagicMock(punica_wrapper=MagicMock(no_lora=no_lora)) if has_ctx else None)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    returned_scale = torch.randn(2)
    token_dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=hidden_states,
        topk_weights=torch.ones(2, 1),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        quant_type=quant_type,
    )
    init_routing_output = (
        hidden_states,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int32),
        returned_scale,
    )

    with patch(
        "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
        return_value=init_routing_output,
    ) as mock_init_routing:
        output = dispatcher.token_dispatch(token_dispatch_input)

    assert mock_init_routing.call_args.kwargs["quant_mode"] == expected_quant_mode
    assert (output.dynamic_scale is not None) == expect_dynamic_scale


def test_allgather_bf16_lora_skips_quant_backend_validation():
    dispatcher = TokenDispatcherWithAllGather(top_k=1, num_experts=2)
    dispatcher.set_lora_context(MagicMock(punica_wrapper=MagicMock(no_lora=False)))
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    token_dispatch_input = build_token_dispatch_input_fixture(
        hidden_states=hidden_states,
        topk_weights=torch.ones(2, 1),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        quant_type=QuantType.NONE,
    )
    init_routing_output = (
        hidden_states,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int32),
        None,
    )

    with (
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.validate_quant_moe_lora_activation_input") as mock_validate,
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
            return_value=init_routing_output,
        ),
    ):
        output = dispatcher.token_dispatch(token_dispatch_input)

    mock_validate.assert_not_called()
    assert output.dynamic_scale is None


class TestTokenDispatcherWithAll2AllV(TestBase):
    def setUp(self):
        # Patch properties
        patcher1 = patch.object(
            TokenDispatcherWithAll2AllV, "ep_group", new_callable=PropertyMock, return_value=MagicMock()
        )
        patcher2 = patch.object(TokenDispatcherWithAll2AllV, "ep_rank", new_callable=PropertyMock, return_value=0)
        patcher3 = patch.object(TokenDispatcherWithAll2AllV, "ep_size", new_callable=PropertyMock, return_value=2)

        self.addCleanup(patcher1.stop)
        self.addCleanup(patcher2.stop)
        self.addCleanup(patcher3.stop)

        self.mock_ep_group_prop = patcher1.start()
        self.mock_ep_rank_prop = patcher2.start()
        self.mock_ep_size_prop = patcher3.start()

        # TokenDispatcherWithAll2AllV obtains the local rank while building
        # the HCCL group name.  A MagicMock group alone is not sufficient on
        # vLLM v0.26.0: torch.distributed.get_rank still attempts to resolve
        # the uninitialized default process group first.
        patcher_rank = patch("torch.distributed.get_rank", return_value=0)
        self.mock_get_rank = patcher_rank.start()
        self.addCleanup(patcher_rank.stop)

        # Mock torch_npu.npu_moe_token_permute
        patcher4 = patch("torch_npu.npu_moe_token_permute", create=True)
        self.mock_npu_moe_token_permute = patcher4.start()
        self.addCleanup(patcher4.stop)
        self.mock_npu_moe_token_permute.return_value = (torch.randn(16, 16), torch.arange(16))

        # Mock torch_npu.npu_moe_token_unpermute
        patcher5 = patch("torch_npu.npu_moe_token_unpermute", create=True)
        self.mock_npu_moe_token_unpermute = patcher5.start()
        self.addCleanup(patcher5.stop)
        self.mock_npu_moe_token_unpermute.return_value = torch.randn(8, 16)

        # Mock async_all_to_all
        patcher6 = patch("vllm_ascend.ops.fused_moe.token_dispatcher.async_all_to_all")
        self.mock_async_all_to_all = patcher6.start()
        self.addCleanup(patcher6.stop)
        self.mock_async_all_to_all.return_value = (None, torch.randn(16, 16), MagicMock())

        # Mock gather_from_sequence_parallel_region
        patcher7 = patch("vllm_ascend.ops.fused_moe.token_dispatcher.gather_from_sequence_parallel_region")
        self.mock_gather_from_sequence_parallel_region = patcher7.start()
        self.addCleanup(patcher7.stop)
        self.mock_gather_from_sequence_parallel_region.return_value = torch.tensor(
            [[2, 2, 2, 2], [2, 2, 2, 2]], dtype=torch.int64
        )

        # Mock torch.histc
        patcher8 = patch("torch.histc")
        self.mock_histc = patcher8.start()
        self.addCleanup(patcher8.stop)
        self.mock_histc.return_value = torch.tensor([2, 2, 2, 2], dtype=torch.int64)

        # Mock torch.npu.current_device
        patcher9 = patch("vllm_ascend.ops.fused_moe.token_dispatcher.torch.npu.current_device")
        self.mock_current_device = patcher9.start()
        self.addCleanup(patcher9.stop)
        self.mock_current_device.return_value = "cpu"

        # Mock torch_npu.npu_dynamic_quant via DeviceOperator (production call site)
        patcher10 = patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_dynamic_quant",
        )
        self.mock_npu_dynamic_quant = patcher10.start()
        self.addCleanup(patcher10.stop)
        self.mock_npu_dynamic_quant.return_value = (torch.randn(16, 16), torch.randn(16))

        # Mock torch.ops._C_ascend.npu_moe_init_routing_v2
        patcher11 = patch("torch_npu.npu_moe_init_routing_v2", create=True)
        self.mock_npu_moe_init_routing_v2 = patcher11.start()
        self.addCleanup(patcher11.stop)
        self.mock_npu_moe_init_routing_v2.return_value = (
            torch.randn(16, 16),
            torch.arange(16),
            None,
            torch.randn(16),
        )

        # Run the real CPU repeat and track whether the host supplied the output size.
        patcher12 = patch("torch.repeat_interleave", wraps=torch.repeat_interleave)
        self.mock_repeat_interleave = patcher12.start()
        self.addCleanup(patcher12.stop)

        patcher13 = patch("torch.npu.Event")
        self.mock_npu_event = patcher13.start()
        self.addCleanup(patcher13.stop)

        self.dispatcher = TokenDispatcherWithAll2AllV(top_k=2, num_experts=4, num_local_experts=2, with_quant=False)

    def test_w8a8_lora_dispatch_preserves_float_activations(self):
        hidden_states = torch.randn(8, 16, dtype=torch.bfloat16)
        topk_weights = torch.rand(8, 4)
        topk_ids = torch.randint(0, 4, (8, 2)).long()
        expert_map = torch.tensor([0, 1, 2, 3])

        self.dispatcher.set_lora_context(
            SimpleNamespace(
                punica_wrapper=SimpleNamespace(no_lora=False),
                split_lora_indices=None,
            )
        )
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W8A8,
        )

        # This test covers dispatch-side activation quantization, not the
        # separately tested LoRA index exchange collective.
        with (
            self._mock_split_copy_state(self.dispatcher),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.all2all_lora_indices"),
        ):
            result = self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        self.mock_npu_dynamic_quant.assert_not_called()
        self.assertIsNone(result.dynamic_scale)

    def _mock_split_copy_state(self, dispatcher):
        input_splits_cpu = torch.empty(dispatcher.ep_size, dtype=torch.int64)
        output_splits_cpu = torch.empty(dispatcher.ep_size, dtype=torch.int64)
        return patch.object(
            dispatcher,
            "_get_split_copy_state",
            return_value=(input_splits_cpu, output_splits_cpu, self.mock_npu_event.return_value),
        )

    def _mock_dispatch_inputs(self, topk_ids, counts, num_local_experts):
        self.mock_histc.return_value = counts[0]
        self.mock_gather_from_sequence_parallel_region.return_value = counts
        received = int(counts[:, :num_local_experts].sum())
        self.mock_async_all_to_all.return_value = (None, torch.randn(received, 16), MagicMock())
        self.mock_npu_moe_token_permute.side_effect = [
            (torch.randn(topk_ids.numel(), 16), torch.arange(topk_ids.numel())),
            (torch.randn(received, 16), torch.arange(received)),
        ]
        return build_token_dispatch_input_fixture(
            hidden_states=torch.randn(topk_ids.size(0), 16),
            topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
            topk_ids=topk_ids,
        )

    def test_token_dispatch_split_metadata(self):
        # Global expert counts, rank 0 send and receive splits, then the receive-side local expert IDs.
        cases = [
            ("uneven", [[2, 2, 2, 2], [1, 1, 3, 3]], [4, 4], [4, 2], [0, 0, 1, 1, 0, 1]),
            ("zero_receive", [[0, 0, 4, 4], [0, 0, 4, 4]], [0, 8], [0, 0], []),
            ("single_local_expert", [[2, 2], [2, 2]], [2, 2], [2, 2], None),
            ("ep1", [[4]], [4], [4], None),
        ]
        for name, counts, expected_input, expected_output, expected_indices in cases:
            with self.subTest(case=name):
                ep_size, num_experts = len(counts), len(counts[0])
                self.mock_ep_size_prop.return_value = ep_size
                local_experts = num_experts // ep_size
                dispatcher = TokenDispatcherWithAll2AllV(
                    top_k=1, num_experts=num_experts, num_local_experts=local_experts
                )
                topk_ids = torch.tensor([i for i, n in enumerate(counts[0]) for _ in range(n)]).view(-1, 1)
                dispatch_input = self._mock_dispatch_inputs(topk_ids, torch.tensor(counts), local_experts)
                received = sum(expected_output)
                self.mock_repeat_interleave.reset_mock()
                call_order = MagicMock()
                call_order.attach_mock(self.mock_npu_event.return_value.record, "record")
                call_order.attach_mock(self.mock_npu_moe_token_permute, "permute")
                call_order.attach_mock(self.mock_npu_event.return_value.synchronize, "split_wait")

                with self._mock_split_copy_state(dispatcher), patch("torch.npu.synchronize") as device_sync:
                    result = dispatcher.token_dispatch(dispatch_input)

                metadata = result.combine_metadata
                self.assertEqual(metadata.input_splits, expected_input)
                self.assertEqual(metadata.output_splits, expected_output)
                self.assertEqual(self.mock_async_all_to_all.call_args.args[1:3], (expected_output, expected_input))
                device_sync.assert_not_called()
                expected_order = ["record", "permute", "split_wait"]
                if expected_indices is not None:
                    expected_order.append("permute")
                    self.mock_repeat_interleave.assert_called_once()
                    self.assertEqual(self.mock_repeat_interleave.call_args.kwargs["output_size"], received)
                    self.assertEqual(self.mock_npu_moe_token_permute.call_args.args[1].tolist(), expected_indices)
                else:
                    self.mock_repeat_interleave.assert_not_called()
                    self.assertIsNone(metadata.reversed_global_input_permutation_mapping)
                self.assertEqual([call[0] for call in call_order.mock_calls], expected_order)

    def test_split_metadata_survives_consecutive_dispatches(self):
        def dispatch(topk_ids, counts):
            dispatch_input = self._mock_dispatch_inputs(topk_ids, counts, num_local_experts=2)
            return self.dispatcher.token_dispatch(dispatch_input)

        with self._mock_split_copy_state(self.dispatcher):
            first = dispatch(torch.tensor([[0, 2], [1, 3]] * 2), torch.tensor([[2, 2, 2, 2], [1, 1, 3, 3]]))
            second = dispatch(torch.tensor([[2, 3]] * 4), torch.tensor([[0, 0, 4, 4], [0, 0, 4, 4]]))

        self.assertEqual(first.combine_metadata.input_splits, [4, 4])
        self.assertEqual(first.combine_metadata.output_splits, [4, 2])
        self.assertEqual(second.combine_metadata.input_splits, [0, 8])
        self.assertEqual(second.combine_metadata.output_splits, [0, 0])

    def test_preprocess_only_enqueues_nonblocking_split_copies(self):
        topk_ids = torch.randint(0, 4, (8, 2)).long()
        input_splits_cpu = MagicMock()
        output_splits_cpu = MagicMock()
        splits_copy_done = MagicMock()

        with patch.object(
            self.dispatcher,
            "_get_split_copy_state",
            return_value=(input_splits_cpu, output_splits_cpu, splits_copy_done),
        ):
            self.dispatcher._preprocess(topk_ids)

        self.assertTrue(input_splits_cpu.copy_.call_args.kwargs["non_blocking"])
        self.assertTrue(output_splits_cpu.copy_.call_args.kwargs["non_blocking"])
        splits_copy_done.record.assert_called_once()
        input_splits_cpu.numpy.assert_not_called()
        output_splits_cpu.numpy.assert_not_called()
        input_splits_cpu.tolist.assert_not_called()
        output_splits_cpu.tolist.assert_not_called()

    def test_token_dispatch_quant_pipelines_async_all2all_before_wait(self):
        hidden_states = torch.randn(8, 16, dtype=torch.bfloat16)
        topk_weights = torch.rand(8, 4)
        topk_ids = torch.randint(0, 4, (8, 2)).long()
        expert_map = torch.tensor([0, 1, 2, 3])

        input_splits_cpu = torch.empty(2, dtype=torch.int64)
        output_splits_cpu = torch.empty(2, dtype=torch.int64)
        scale_handle = MagicMock()
        tokens_handle = MagicMock()

        call_order = MagicMock()
        call_order.attach_mock(self.mock_npu_event.return_value.record, "record")
        call_order.attach_mock(self.mock_npu_moe_token_permute, "permute")
        call_order.attach_mock(self.mock_npu_dynamic_quant, "dynamic_quant")
        call_order.attach_mock(self.mock_npu_event.return_value.synchronize, "split_wait")
        call_order.attach_mock(self.mock_async_all_to_all, "all2all")
        call_order.attach_mock(self.mock_repeat_interleave, "repeat_interleave")
        call_order.attach_mock(scale_handle.wait, "scale_wait")
        call_order.attach_mock(tokens_handle.wait, "tokens_wait")

        self.mock_async_all_to_all.side_effect = [
            (None, torch.randn(8), scale_handle),
            (None, torch.randn(8, 16), tokens_handle),
        ]

        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W8A8,
        )
        with patch.object(
            self.dispatcher,
            "_get_split_copy_state",
            return_value=(input_splits_cpu, output_splits_cpu, self.mock_npu_event.return_value),
        ):
            result = self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        self.assertEqual(
            [call[0] for call in call_order.mock_calls],
            [
                "record",
                "permute",
                "dynamic_quant",
                "split_wait",
                "all2all",
                "all2all",
                "repeat_interleave",
                "scale_wait",
                "tokens_wait",
            ],
        )
        self.assertIsInstance(result.combine_metadata.input_splits, list)
        self.assertIsInstance(result.combine_metadata.output_splits, list)
        input_splits_cpu.fill_(99)
        output_splits_cpu.fill_(77)
        self.assertEqual(result.combine_metadata.input_splits, [4, 4])
        self.assertEqual(result.combine_metadata.output_splits, [4, 4])

    def test_w4a4_mxfp4_all2all_maps_ceil_policy_to_fp4_ceil(self):
        import torch_npu

        from vllm_ascend.quantization.mx_scale_policy import DynamicMXQuantScaleAlg, MXQuantScalePolicy
        from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg

        hidden_states = torch.randn(8, 32, dtype=torch.bfloat16)
        topk_weights = torch.rand(8, 4)
        topk_ids = torch.randint(0, 4, (8, 2)).long()
        expert_map = torch.tensor([0, 1, 2, 3])
        self.mock_npu_moe_token_permute.return_value = (torch.randn(16, 32, dtype=torch.bfloat16), torch.arange(16))

        ceil_config = SimpleNamespace(
            model_config=SimpleNamespace(),
            quant_config=SimpleNamespace(
                mx_quant_scale_policy=MXQuantScalePolicy(
                    fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                    mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                )
            ),
        )
        mxfp4_dtype = torch_npu.float4_e2m1fn_x2
        quantized = torch.zeros(16, 16, dtype=torch.uint8)
        scales = torch.ones(16, 1, 2, dtype=torch.uint8)
        token_dispatch_input = build_token_dispatch_input_fixture(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            quant_type=QuantType.W4A4MXFP,
            act_quant_type=mxfp4_dtype,
        )
        with (
            self._mock_split_copy_state(self.dispatcher),
            patch.object(
                self.mock_npu_dynamic_quant,
                "side_effect",
                _ORIG_A5_NPU_DYNAMIC_QUANT,
            ),
            patch(
                "vllm_ascend.quantization.utils.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
            patch("vllm.config.get_current_vllm_config", return_value=ceil_config),
            patch("vllm.forward_context.is_forward_context_available", return_value=True),
            patch(
                "vllm.forward_context.get_forward_context",
                return_value=SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": 1}),
            ),
            patch("torch_npu.npu_dynamic_mx_quant", return_value=(quantized, scales), create=True) as mock_mx_quant,
        ):
            # Positive control: FP8 destination still resolves CEIL under the same config.
            self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_config, dst_type=torch.float8_e4m3fn), 1)
            self.dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        mock_mx_quant.assert_called_once()
        self.assertEqual(mock_mx_quant.call_args.kwargs["dst_type"], mxfp4_dtype)
        self.assertEqual(mock_mx_quant.call_args.kwargs["scale_alg"], int(DynamicMXQuantScaleAlg.FP4_CEIL))
