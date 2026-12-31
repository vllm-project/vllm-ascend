# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise MegaMoE's ND expert lists with vLLM's direct reload lifecycle on CPU."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import OffloadConfig
from vllm.model_executor.model_loader.reload import direct

from vllm_ascend import feature_validation
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.model_loader import megamoe_reload
from vllm_ascend.ops.fused_moe import routed_experts


class TestMegaMoEReload(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            enable_fused_mc2=1, rl_config=SimpleNamespace(enabled=True), megamoe_shared_expert_fusion=False
        )
        self.vc = SimpleNamespace(
            weight_transfer_config=SimpleNamespace(backend="hccl"),
            offload_config=OffloadConfig(),
            model_config=None,
            speculative_config=None,
        )
        self.method = routed_experts.AscendUnquantizedFusedMoEMethod.__new__(
            routed_experts.AscendUnquantizedFusedMoEMethod
        )
        torch.nn.Module.__init__(self.method)
        self.method._maybe_pad_weight = lambda weight: weight
        patches = ExitStack()
        self.addCleanup(patches.close)
        for module in (routed_experts, megamoe_reload):
            patches.enter_context(patch.object(module, "get_ascend_config", return_value=self.config))
            patches.enter_context(patch.object(module, "get_current_vllm_config", return_value=self.vc))
            patches.enter_context(
                patch.object(
                    module, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A3)
                )
            )
            patches.enter_context(patch.object(module, "use_cann_megamoe", return_value=True))
        patches.enter_context(
            patch.object(type(self.method).__mro__[2], "process_weights_after_loading", return_value=None)
        )

    def make_layer(self, mode="auto", rows=3, cols=5):
        layer = torch.nn.Module()
        layer.quant_method = self.method
        for name, shape in (("w13_weight", (2, rows, cols)), ("w2_weight", (2, cols, rows))):
            data = torch.arange(torch.Size(shape).numel(), dtype=torch.bfloat16).reshape(shape)
            layer.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
        with (
            patch.object(direct.envs, "VLLM_RELOAD_MODE", mode),
            patch.object(direct, "get_current_vllm_config_or_none", return_value=self.vc),
        ):
            if direct.direct_reload_enabled():
                direct.record_checkpoint_layout(layer)
        return layer

    def test_repeated_updates_keep_checkpoint_parameters_and_expert_views(self):
        for backend, mode, rows, cols in (
            ("hccl", "auto", 3, 5),
            ("npu_ipc", "direct", 4, 4),
            ("npu_ipc", "auto", 1, 5),
        ):
            with self.subTest(backend=backend, mode=mode, rows=rows, cols=cols):
                self.vc.weight_transfer_config.backend = backend
                layer = self.make_layer(mode, rows, cols)
                params = dict(layer.named_parameters())
                expected = {name: p.detach().clone() for name, p in params.items()}
                self.method.process_weights_after_loading(layer)
                lists = {name: getattr(layer, name + "_list") for name in params}
                pointers = {name: [w.data_ptr() for w in p.unbind()] for name, p in params.items()}
                for name, experts in lists.items():
                    torch.testing.assert_close(torch.stack(experts), expected[name].transpose(1, 2))
                for version in (1, 3):
                    direct.begin_direct_reload(layer)
                    for name, p in params.items():
                        self.assertIs(getattr(layer, name), p)
                        self.assertTrue(p.retired)
                        expected[name].add_(version)
                        p.data.copy_(expected[name])
                    model_config = SimpleNamespace(word_embeddings_untied_by_checkpoint=False)
                    direct.finish_direct_reload(layer, model_config, torch.device("cpu"))
                    for name, experts in lists.items():
                        self.assertIs(getattr(layer, name + "_list"), experts)
                        self.assertEqual([w.data_ptr() for w in experts], pointers[name])
                        torch.testing.assert_close(torch.stack(experts), expected[name].transpose(1, 2))

    def test_only_online_rl_can_request_direct_for_fused_experts(self):
        self.vc.model_config = SimpleNamespace(is_moe=True)
        with patch.object(direct.envs, "VLLM_RELOAD_MODE", "direct"):
            feature_validation._validate_direct_reload_config(self.vc, self.config)
            for rl, backend in ((False, "hccl"), (True, "sparse_hccl"), (True, None)):
                self.config.rl_config.enabled = rl
                self.vc.weight_transfer_config = SimpleNamespace(backend=backend) if backend else None
                with self.subTest(rl=rl, backend=backend), self.assertRaisesRegex(ValueError, "online RL"):
                    feature_validation._validate_direct_reload_config(self.vc, self.config)

    def test_unsupported_kernel_rejected_when_vllm_selects_direct(self):
        for mode, mega, shared, device in (
            ("auto", False, False, AscendDeviceType.A3),
            ("direct", False, False, AscendDeviceType.A3),
            ("auto", True, True, AscendDeviceType.A3),
            ("auto", True, False, AscendDeviceType.A5),
        ):
            self.config.megamoe_shared_expert_fusion = shared
            with (
                self.subTest(mode=mode, mega=mega, shared=shared, device=device),
                patch.object(megamoe_reload, "use_cann_megamoe", return_value=mega),
                patch.object(megamoe_reload, "get_current_hardware_profile", return_value=get_hardware_profile(device)),
                self.assertRaisesRegex(ValueError, "VLLM_RELOAD_MODE=layerwise"),
            ):
                self.method.process_weights_after_loading(self.make_layer(mode))

    def test_auto_layerwise_keeps_fused_mc2_processing(self):
        # vLLM selects layerwise when CPU weight offloading rules out direct reload.
        self.vc.offload_config.uva.cpu_offload_gb = 1
        layer = self.make_layer()
        with (
            patch.object(routed_experts, "use_cann_megamoe", return_value=False),
            patch.object(routed_experts.torch_npu, "npu_format_cast", side_effect=lambda w, fmt: w.clone()),
        ):
            reference = layer.w13_weight.detach().clone()
            self.method.process_weights_after_loading(layer)
            torch.testing.assert_close(layer.w13_weight, reference.transpose(1, 2))
            self.assertFalse(hasattr(layer, "w13_weight_list"))

    def test_regular_megamoe_keeps_original_processing(self):
        for mode, rl, backend in (
            ("layerwise", True, "hccl"),
            ("auto", False, "hccl"),
            ("auto", True, "sparse_hccl"),
            ("auto", True, None),
        ):
            with self.subTest(mode=mode, rl=rl, backend=backend):
                self.config.rl_config.enabled = rl
                self.vc.weight_transfer_config = SimpleNamespace(backend=backend) if backend else None
                layer = self.make_layer(mode)
                reference = layer.w13_weight.detach().clone()
                self.method.process_weights_after_loading(layer)
                self.assertFalse(hasattr(layer, "w13_weight"))
                torch.testing.assert_close(torch.stack(layer.w13_weight_list), reference.transpose(1, 2))

    def test_invalid_or_replaced_storage_is_rejected(self):
        layer = self.make_layer()
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
        with self.assertRaisesRegex(ValueError, "contiguous 3D w13_weight"):
            self.method.process_weights_after_loading(layer)
        layer = self.make_layer()
        self.method.process_weights_after_loading(layer)
        layer.w13_weight.data = layer.w13_weight.data.clone()
        with self.assertRaisesRegex(RuntimeError, "lost the captured storage"):
            self.method.process_weights_after_loading(layer)
