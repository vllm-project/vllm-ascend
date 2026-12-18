# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import collective_matmul as cm


class TestCollectiveMatmul(TestCase):
    @torch.inference_mode()
    def test_projection_eligibility(self):
        device = SimpleNamespace(type="npu")
        layer = SimpleNamespace(bias=None, quant_method=UnquantizedLinearMethod())
        for chip, ranks, width, dtype, eligible in (
            (AscendDeviceType.A3, 2, 256, torch.float16, True),
            (AscendDeviceType.A3, 4, 256, torch.float16, True),
            (AscendDeviceType.A3, 8, 1024, torch.bfloat16, True),
            (AscendDeviceType.A2, 2, 256, torch.float16, False),
            (AscendDeviceType.A5, 2, 256, torch.float16, False),
            (AscendDeviceType._310P, 2, 256, torch.float16, False),
            (AscendDeviceType.A3, 1, 256, torch.float16, False),
            (AscendDeviceType.A3, 3, 256, torch.float16, False),
            (AscendDeviceType.A3, 16, 256, torch.float16, False),
            (AscendDeviceType.A3, 2, 255, torch.float16, False),
            (AscendDeviceType.A3, 2, 65535, torch.float16, False),
            (AscendDeviceType.A3, 2, 256, torch.float32, False),
        ):
            with (
                self.subTest(chip=chip, ranks=ranks, width=width, dtype=dtype),
                patch.object(cm, "get_current_hardware_profile", return_value=get_hardware_profile(chip)),
                patch.object(cm.torch_npu, "get_npu_format", return_value=cm.ACL_FORMAT_FRACTAL_ND),
            ):
                x = Mock(device=device, dtype=dtype, ndim=2, shape=(4, width))
                layer.weight = Mock(device=device, dtype=dtype, ndim=2, shape=(16, width))
                x.numel.return_value = 4 * width
                layer.weight.numel.return_value = 16 * width
                layer.weight.is_contiguous.return_value = True
                group = SimpleNamespace(world_size=ranks)
                self.assertEqual(cm._can_fuse_projection(layer, x, group), eligible)
                if eligible:
                    with patch.object(layer, "quant_method", object()):
                        self.assertFalse(cm._can_fuse_projection(layer, x, group))
                    with patch.object(layer, "bias", torch.zeros(16)):
                        self.assertFalse(cm._can_fuse_projection(layer, x, group))

    def test_gather_restores_order_and_reuses_gathered_rows_for_hooks(self):
        layer = ColumnParallelLinear.__new__(ColumnParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.custom_op = None
        layer.gather_output = layer.skip_bias_add = False
        layer.return_bias = True
        layer.bias = None
        layer.weight = torch.tensor([[2.0, -1.0], [1.0, 3.0], [4.0, 2.0]])
        layer.quant_method = UnquantizedLinearMethod()
        group = Mock(world_size=2, rank_in_group=1)
        group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "pcp"
        gathered = torch.arange(8, dtype=torch.float32).view(4, 2)
        restore = torch.tensor([2, 0, 3])
        expected = torch.nn.functional.linear(gathered[restore], layer.weight)

        def all_gather_mm(local, weight, comm, ranks, *, gather_output, comm_mode):
            self.assertEqual((comm, ranks, gather_output, comm_mode), ("pcp", 2, True, "aiv"))
            torch.testing.assert_close(local, gathered[2:])
            return gathered @ weight, gathered

        with (
            patch.object(cm, "_can_fuse_projection", return_value=True),
            patch.object(cm.torch_npu, "npu_all_gather_base_mm", all_gather_mm, create=True),
            patch.object(
                UnquantizedLinearMethod, "apply", side_effect=lambda layer, x, bias: x @ layer.weight.t()
            ) as mm,
        ):
            actual = cm.gather_and_project(layer, gathered[2:], group, restore_idx=restore)
            torch.testing.assert_close(actual, expected)
            mm.assert_not_called()
            layer.register_forward_pre_hook(lambda module, args: (args[0] * 2,))
            hooked = cm.gather_and_project(layer, gathered[2:], group, restore_idx=restore)
            torch.testing.assert_close(hooked, expected * 2)
            group.all_gather.assert_not_called()

    def test_invalid_scatter_size_skips_collective(self):
        with (
            patch.object(cm, "_can_fuse_projection", return_value=True),
            patch.object(cm.torch_npu, "npu_mm_reduce_scatter_base", create=True),
            patch.object(cm.DeviceOperator, "npu_mm_reduce_scatter_base") as scatter,
        ):
            for count in (0, 3):
                with self.subTest(count=count):
                    result = cm.try_matmul_reduce_scatter(
                        Mock(), torch.ones(4, 2), Mock(world_size=2), indices=torch.arange(count)
                    )
                    self.assertIsNone(result)
            scatter.assert_not_called()
