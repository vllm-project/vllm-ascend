from unittest.mock import MagicMock, patch

import torch
from vllm.config import VllmConfig

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.compilation.graph_fusion_pass_manager import GraphFusionPassManager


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
    def test_norm_quant_fusion_pass_registers_native_pattern_and_model_eps(self, mock_platform):
        from vllm_ascend.compilation.passes import norm_quant_fusion_pass as nqf

        vllm_config = VllmConfig()
        vllm_config.model_config = MagicMock(
            dtype=torch.bfloat16,
            hf_text_config=MagicMock(rms_norm_eps=1e-7),
        )
        vllm_config.quant_config = None
        registered: list[tuple[str, float]] = []

        def record_register(pattern_self, _pm_pass):
            registered.append((type(pattern_self).__name__, pattern_self.eps))

        profile = MagicMock()
        profile.supports.return_value = False
        with (
            patch.object(nqf, "get_current_hardware_profile", return_value=profile),
            patch.object(nqf, "enable_custom_op", return_value=True),
            patch.object(nqf.BasePattern, "register", autospec=True, side_effect=record_register),
        ):
            nqf.AddRMSNormQuantFusionPass(vllm_config)

        epsilons = {eps for _, eps in registered}
        self.assertEqual(epsilons, {1e-5, 1e-6, 1e-7})
        for eps in (1e-5, 1e-6, 1e-7):
            self.assertIn(("AddRMSNormQuantPatternNative", eps), registered)
            self.assertIn(("AddRMSNormQuantPattern", eps), registered)
