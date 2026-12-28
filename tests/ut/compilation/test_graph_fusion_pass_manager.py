import sys
from importlib.util import find_spec as real_find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import VllmConfig

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import AscendConfig, clear_ascend_config, init_ascend_config
from vllm_ascend.compilation.graph_fusion_pass_manager import GraphFusionPassManager
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


class TestGraphFusionPassManagerConfig(TestBase):
    def tearDown(self):
        clear_ascend_config()

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_configure_consumes_validated_ascend_compilation_config(self, mock_platform):
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_compilation_config": {
                "fuse_norm_quant": "false",
                "fuse_qknorm_rope": "false",
                "fuse_muls_add": "false",
            }
        }
        init_ascend_config(vllm_config)

        manager = GraphFusionPassManager()
        manager.configure(vllm_config)

        self.assertFalse(manager.ascend_compilation_config.fuse_norm_quant)
        self.assertFalse(manager.ascend_compilation_config.fuse_qknorm_rope)
        self.assertFalse(manager.ascend_compilation_config.fuse_muls_add)
        self.assertEqual(manager.passes, [])

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_fuse_gemm_comms_registers_pattern_matcher_pass(self, mock_platform):
        vllm_config = VllmConfig()
        vllm_config.model_config = MagicMock(dtype=torch.bfloat16)
        vllm_config.additional_config = {
            "ascend_compilation_config": {
                "fuse_norm_quant": "false",
                "fuse_qknorm_rope": "false",
                "fuse_muls_add": "false",
            }
        }
        init_ascend_config(vllm_config)

        profile = MagicMock()
        profile.supports.side_effect = lambda capability: capability.name == "GRAPH_MM_REDUCE_SCATTER_FUSION"
        with (
            # npugraph_ex (with torchair fallback) is a CANN-only dependency
            # absent from CPU CI runners; base_pattern.py re-raises ImportError
            # when both are missing. patch resolution below imports the MMRS
            # pass module for real, so stub the dependency for the duration of
            # this test (mirrors test_mm_reduce_scatter_fusion_pass.py).
            patch.dict(sys.modules, {"npugraph_ex": MagicMock()}),
            patch(
                "vllm_ascend.compilation.graph_fusion_pass_manager.get_current_hardware_profile",
                return_value=profile,
            ),
            # vLLM #60517: on main the MMRS pass is gated on Ascend SP.
            patch(
                "vllm_ascend.compilation.graph_fusion_pass_manager.enable_sp",
                return_value=True,
            ),
            patch(
                "vllm_ascend.compilation.passes.mm_reduce_scatter_fusion_pass.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_ascend.compilation.passes.mm_reduce_scatter_fusion_pass.get_tp_group",
                return_value=MagicMock(unique_name="tp:0"),
            ),
        ):
            manager = GraphFusionPassManager()
            manager.configure(vllm_config)

        self.assertEqual(len(manager.passes), 1)

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_mmrs_opt_out_gates_gemm_comms_pass(self, mock_platform):
        # enable_mmrs_fusion=false is the escape hatch for MC2-family KFC
        # resource conflicts; the graph-side fusion pass must gate with the
        # layer operator so captured graphs do not hit the same 507018.
        vllm_config = VllmConfig()
        vllm_config.model_config = MagicMock(dtype=torch.bfloat16)
        vllm_config.additional_config = {
            "enable_mmrs_fusion": False,
            "ascend_compilation_config": {
                "fuse_norm_quant": "false",
                "fuse_qknorm_rope": "false",
                "fuse_muls_add": "false",
            },
        }
        init_ascend_config(vllm_config)

        profile = MagicMock()
        profile.supports.side_effect = lambda capability: capability.name == "GRAPH_MM_REDUCE_SCATTER_FUSION"
        with (
            patch(
                "vllm_ascend.compilation.graph_fusion_pass_manager.get_current_hardware_profile",
                return_value=profile,
            ),
            patch(
                "vllm_ascend.compilation.graph_fusion_pass_manager.enable_sp",
                return_value=True,
            ),
        ):
            manager = GraphFusionPassManager()
            manager.configure(vllm_config)

        self.assertEqual(manager.passes, [])

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_cann_megamoe_routing_gates_gemm_comms_pass(self, mock_platform):
        # init_ascend_config() normalizes the mode and publishes the operator
        # package flag; use_cann_megamoe() then applies the runtime routing
        # (EP size, model, quant). MegaMoe owns the AI CPU (KFC) comm resources
        # only when it actually runs, so only then is the GEMM+RS pass skipped.
        profile = get_hardware_profile(AscendDeviceType.A3)

        def fake_find_spec(available):
            def find_spec(name, *args):
                if name == "cann_ops_transformer":
                    return object() if available else None
                return real_find_spec(name, *args)

            return find_spec

        for fused_mc2, package_available, ep_world_size, expected_passes in (
            (0, True, 8, 1),
            # mode 1 rolls back to dispatch-FFN-combine even with the package.
            (1, True, 8, 1),
            # modes 2/3 fall back when cann_ops_transformer is missing.
            (2, False, 8, 1),
            (3, False, 8, 1),
            (2, True, 8, 0),
            (3, True, 8, 0),
            (2, True, 64, 0),
            # MegaMoe rejects EP > 64 at runtime; keep the fusion there.
            (2, True, 128, 1),
        ):
            with self.subTest(
                fused_mc2=fused_mc2,
                package_available=package_available,
                ep_world_size=ep_world_size,
            ):
                clear_ascend_config()
                vllm_config = VllmConfig()
                vllm_config.model_config = MagicMock(dtype=torch.bfloat16, hf_config=None)
                vllm_config.model_config.hf_text_config = SimpleNamespace()
                vllm_config.parallel_config.enable_expert_parallel = True
                vllm_config.additional_config = {
                    "enable_fused_mc2": fused_mc2,
                    "ascend_compilation_config": {
                        "fuse_norm_quant": "false",
                        "fuse_qknorm_rope": "false",
                        "fuse_muls_add": "false",
                    },
                }
                with (
                    # npugraph_ex (with torchair fallback) is a CANN-only dependency
                    # absent from CPU CI runners; base_pattern.py re-raises ImportError
                    # when both are missing. patch resolution below imports the MMRS
                    # pass module for real, so stub the dependency for the duration of
                    # this test (mirrors test_mm_reduce_scatter_fusion_pass.py).
                    patch.dict(sys.modules, {"npugraph_ex": MagicMock()}),
                    patch(
                        "vllm_ascend.ascend_config.importlib.util.find_spec",
                        side_effect=fake_find_spec(package_available),
                    ),
                    patch("vllm_ascend.ascend_config._MEGA_MOE_SUPPORTED", None),
                    patch.object(AscendConfig, "_is_megamoe_supported_by_config", return_value=True),
                    patch(
                        "vllm_ascend.ascend_config.get_current_hardware_profile",
                        return_value=profile,
                    ),
                    patch(
                        "vllm_ascend.ascend_forward_context.get_current_hardware_profile",
                        return_value=profile,
                    ),
                    patch(
                        "vllm_ascend.compilation.graph_fusion_pass_manager.get_current_hardware_profile",
                        return_value=profile,
                    ),
                    patch(
                        "vllm_ascend.compilation.graph_fusion_pass_manager.enable_sp",
                        return_value=True,
                    ),
                    patch(
                        "vllm_ascend.ascend_forward_context.is_moe_model",
                        return_value=True,
                    ),
                    patch(
                        "vllm_ascend.ascend_forward_context.get_ep_group",
                        return_value=SimpleNamespace(world_size=ep_world_size),
                    ),
                    patch(
                        "vllm_ascend.compilation.passes.mm_reduce_scatter_fusion_pass.get_tensor_model_parallel_world_size",
                        return_value=2,
                    ),
                    patch(
                        "vllm_ascend.compilation.passes.mm_reduce_scatter_fusion_pass.get_tp_group",
                        return_value=MagicMock(unique_name="tp:0"),
                    ),
                ):
                    init_ascend_config(vllm_config)
                    manager = GraphFusionPassManager()
                    manager.configure(vllm_config)

                self.assertEqual(len(manager.passes), expected_passes)
