# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the Prefill hooks and the A5 expert-major layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pydantic import TypeAdapter

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.expert_rotation.config import ExpertRotationConfig
from vllm_ascend.expert_rotation.manager import ExpertRotationManager
from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as mxfp
from vllm_ascend.quantization.quant_type import QuantType


class TestExpertRotation(unittest.TestCase):
    def test_expert_weights_have_one_owner(self):
        options = {
            "sparse_kv_offload_config": None,
            "expert_offload_config": {"enabled": True, "num_device_experts": 68},
        }
        config = TypeAdapter(AscendConfig).validate_python(options)
        self.assertFalse(config.expert_rotation_config.enabled)
        self.assertTrue(config.expert_offload_config.enabled)

        options["expert_rotation_config"] = {"enabled": True, "num_rotating_experts": 78}
        with self.assertRaisesRegex(ValueError, "cannot both be enabled"):
            TypeAdapter(AscendConfig).validate_python(options)

    @patch("torch.npu.empty_cache")
    def test_pre_sized_load_keeps_local_order_and_skips_other_ranks(self, _empty_cache):
        layer = torch.nn.Module()
        layer.params_dtype = torch.float32
        layer.activation = "situ"

        def local_id(expert_id):
            return expert_id - 224 if 224 <= expert_id < 336 else -1

        def load(param, value, weight_name, shard_id, expert_id):
            index = local_id(expert_id)
            if index >= 0:
                param[index] = value

        def create(layer, num_experts, weight_loader, **kwargs):
            layer.w13_weight = torch.nn.Parameter(torch.full((num_experts,), -1.0), requires_grad=False)
            layer.w13_weight.weight_loader = weight_loader

        layer._map_global_expert_id_to_local_expert_id = local_id
        layer.weight_loader = load
        runner = SimpleNamespace(
            routed_experts=layer,
            hidden_size=4,
            moe_instance_id=0,
            moe_config=SimpleNamespace(num_experts=896, num_local_experts=112, intermediate_size_per_partition=4),
            _quant_method=SimpleNamespace(create_weights=create, process_weights_after_loading=lambda _: None),
        )
        manager = object.__new__(ExpertRotationManager)
        manager.config = ExpertRotationConfig(enabled=True, num_rotating_experts=78, pre_sized=True)
        manager._orig_process_weights = {}
        manager._staging_modules = {}
        manager._staging_params = {}
        manager.pre_create_layer(runner)
        staging = manager._staging_modules[0]
        self.assertTrue(staging._expert_rotation_enabled)
        self.assertEqual(staging.activation, "situ")
        for expert_id in range(896):
            layer.w13_weight.weight_loader(layer.w13_weight, expert_id, "w13", "w1", expert_id)
        self.assertEqual(layer.w13_weight.tolist(), list(range(224, 258)))
        self.assertEqual(staging.w13_weight.tolist(), list(range(258, 336)))

    def test_validate_fixed_placement_and_normalized_mc2(self):
        rotation = ExpertRotationConfig(enabled=True, num_rotating_experts=78, pre_sized=True)
        vc = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_eplb=False),
            load_config=SimpleNamespace(load_format="k31_full_stream"),
            lora_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=None),
            additional_config={"enable_fused_mc2": 2},
        )
        rotation.validate_against_vllm_config(vc, fused_mc2=1, megamoe_supported=True)
        for mode, eplb, supported, error in (
            (1, False, True, "K31"),
            (2, True, True, "EPLB"),
            (2, False, False, "K31"),
            (3, False, True, "K31"),
        ):
            with self.subTest(mode=mode, eplb=eplb, supported=supported):
                vc.additional_config["enable_fused_mc2"] = mode
                vc.parallel_config.enable_eplb = eplb
                with self.assertRaisesRegex(ValueError, error):
                    rotation.validate_against_vllm_config(vc, fused_mc2=1, megamoe_supported=supported)

    def test_rotation_ids_are_local_to_the_manager(self):
        manager = object.__new__(ExpertRotationManager)
        manager._registered = 0
        runners = [SimpleNamespace(quant_type=QuantType.W4A8MXFP) for _ in range(2)]
        for runner in runners:
            manager.register_runner(runner)
        self.assertEqual([runner.moe_instance_id for runner in runners], [0, 1])

    def test_cann_weights_keep_one_payload_per_role_only_for_rotation(self):
        for rotating, count in ((False, 3), (True, 34), (True, 78)):
            with self.subTest(rotating=rotating, count=count):
                self._check_cann_layout(rotating, count)

    def _check_cann_layout(self, rotating, count):
        scheme = object.__new__(mxfp.AscendW4A8MXFPDynamicFusedMoEMethod)
        scheme.use_expert_weight_list = False
        layer = torch.nn.Module()
        if rotating:
            layer._expert_rotation_enabled = True
        raw = {}
        for name, width in (("w13_weight", 4), ("w2_weight", 6), ("w13_weight_scale", 8), ("w2_weight_scale", 8)):
            data = torch.arange(count * 4 * width).to(torch.uint8).view(count, 4, width)
            raw[name] = data.clone()
            setattr(layer, name, torch.nn.Parameter(data, requires_grad=False))

        cast = SimpleNamespace(cast=lambda x: x.clone())
        with (
            patch.object(mxfp, "use_cann_megamoe", return_value=True),
            patch.object(mxfp, "get_current_vllm_config", return_value=None),
            patch.object(mxfp, "_EXTRA_CTX", SimpleNamespace(use_mega_moe=True)),
            patch.object(mxfp, "fp4_packed_nz", return_value=cast),
            patch.object(mxfp, "dispose_tensor"),
            patch.object(torch.npu, "empty_cache"),
        ):
            scheme.process_weights_after_loading(layer)
            weights = scheme.get_fused_mc2_weights(layer)

        for name, payload in zip(raw, (weights.w1, weights.w2, weights.w1_scale, weights.w2_scale)):
            self.assertEqual(len(payload), 1 if rotating else count)
            if name.endswith("_scale"):
                self.assertEqual(payload[0].dtype, torch.float8_e8m0fnu)
            restored = torch.cat([view.view(torch.uint8).reshape(-1) for view in payload])
            self.assertTrue(torch.equal(restored, raw[name].reshape(-1)), name)
