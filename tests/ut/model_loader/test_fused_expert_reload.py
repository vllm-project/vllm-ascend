# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the real direct reload planner with CPU stand-ins for NPU storage."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from vllm.model_executor.model_loader.reload import direct

from vllm_ascend.model_loader import fused_expert_reload as reload
from vllm_ascend.ops.fused_moe import routed_experts
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _borrow_cpu(owner, shape, stride):
    # frombuffer provides a second StorageImpl over exactly the same bytes.
    buffer = owner.view(torch.uint8).numpy()
    return torch.frombuffer(buffer, dtype=owner.dtype).as_strided(shape, stride)


class TestFusedExpertReload(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.config = SimpleNamespace(enable_fused_mc2=1, rl_config=SimpleNamespace(enabled=True))
        self.transfer = SimpleNamespace(backend="hccl")
        vc = SimpleNamespace(weight_transfer_config=self.transfer)
        self.patches.enter_context(patch.object(routed_experts, "get_ascend_config", return_value=self.config))
        self.patches.enter_context(patch.object(routed_experts, "get_current_vllm_config", return_value=vc))
        self.patches.enter_context(patch.object(reload, "get_current_vllm_config", return_value=vc))
        self.patches.enter_context(patch.object(reload, "borrow_nd", side_effect=_borrow_cpu))
        self.patches.enter_context(
            patch.object(reload, "get_current_hardware_profile")
        ).return_value.supports.return_value = False
        self.patches.enter_context(patch.object(torch_npu, "npu_format_cast", side_effect=lambda x, fmt: x.clone()))
        self.method = routed_experts.AscendUnquantizedFusedMoEMethod.__new__(
            routed_experts.AscendUnquantizedFusedMoEMethod
        )
        self.method._maybe_pad_weight = lambda weight: weight
        self.patches.enter_context(
            patch.object(type(self.method).__mro__[2], "process_weights_after_loading", return_value=None)
        )

    def make_layer(self, mega):
        self.patches.enter_context(patch.object(reload, "use_cann_megamoe", return_value=mega))
        fmt = ACL_FORMAT_FRACTAL_ND if mega else ACL_FORMAT_FRACTAL_NZ
        self.patches.enter_context(patch.object(torch_npu, "get_npu_format", return_value=fmt, create=True))
        layer = torch.nn.Module()
        for name, rows in (("w13_weight", 32), ("w2_weight", 16)):
            weight = torch.zeros(2, rows, 16, dtype=torch.bfloat16)
            layer.register_parameter(name, torch.nn.Parameter(weight, requires_grad=False))
        direct.record_checkpoint_layout(layer)
        self.method.process_weights_after_loading(layer)
        return layer

    @patch.object(reload, "can_borrow_expert_storage", return_value=True)
    def test_repeated_updates_preserve_kernel_weights(self, _):
        for mega in (False, True):
            with self.subTest(mega=mega):
                self.transfer.backend = "npu_ipc" if mega else "hccl"
                layer = self.make_layer(mega)
                tensors = dict(layer.named_parameters())
                held = {name: param.detach() for name, param in tensors.items()}
                if mega:
                    experts = layer.w13_weight_list
                for version in (1, 3):
                    with reload.expert_checkpoint_views(layer):
                        direct.begin_direct_reload(layer)
                    expected = {}
                    for name, param in tensors.items():
                        shape = param._ckpt[1][0]
                        values = torch.arange(param.numel()).reshape(shape) % 7 + version
                        param.data.copy_(values)
                        expected[name] = values.transpose(1, 2).to(param.dtype)
                    self.method.process_weights_after_loading(layer)
                    for name, param in tensors.items():
                        self.assertEqual(param.data_ptr(), held[name].data_ptr())
                        torch.testing.assert_close(held[name], expected[name])
                    if mega:
                        self.assertIs(layer.w13_weight_list, experts)
                        torch.testing.assert_close(torch.stack(experts), held["w13_weight"])

    @patch.object(reload, "can_borrow_expert_storage", return_value=True)
    def test_failed_start_restores_bindings_and_rejects_shared_storage(self, _):
        layer = self.make_layer(False)
        owner = layer.w13_weight.data
        with self.assertRaisesRegex(RuntimeError, "failed start"), reload.expert_checkpoint_views(layer):
            self.assertNotEqual(layer.w13_weight.shape, owner.shape)
            raise RuntimeError("failed start")
        self.assertEqual(layer.w13_weight.shape, owner.shape)
        self.assertEqual(layer.w13_weight.data_ptr(), owner.data_ptr())
        layer._ckpt_owner = object()
        with self.assertRaisesRegex(RuntimeError, "cannot reuse"), reload.expert_checkpoint_views(layer):
            self.fail("shared expert storage was accepted")

    def test_unsupported_storage_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "cannot reuse w13_weight"):
            self.make_layer(False)

    def test_regular_inference_keeps_original_fused_processing(self):
        with patch.object(routed_experts, "use_cann_megamoe", return_value=False):
            for rl_enabled, backend in ((False, "hccl"), (True, "sparse_hccl")):
                with self.subTest(rl_enabled=rl_enabled, backend=backend):
                    self.config.rl_config.enabled = rl_enabled
                    self.transfer.backend = backend
                    layer = self.make_layer(False)
                    self.assertEqual(tuple(layer.w13_weight.shape), (2, 16, 32))
                    self.assertFalse(hasattr(layer.w13_weight, "_ascend_expert_runtime"))
