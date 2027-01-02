import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import KVTransferConfig

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import FAKQUANT_CONFIG, W8A8_CONFIG
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.quantization import AscendCompressedTensorsConfig
from vllm_ascend.quantization.configs.modelslim_config import MODELSLIM_CONFIG_FILENAME, AscendModelSlimConfig
from vllm_ascend.quantization.mx_scale_policy import (
    patch_initialize_model_mx_quant_policy,
    resolve_model_mx_quant_scale_policy,
)
from vllm_ascend.quantization.utils import (
    DEFAULT_MX_QUANT_SCALE_POLICY,
    DynamicMXQuantScaleAlg,
    MXQuantScalePolicy,
    detect_quantization_method,
    enable_fa_quant,
    get_dynamic_mx_quant_scale_alg,
    get_mc2_dynamic_mx_quant_scale_alg,
    get_mx_quant_scale_policy,
    maybe_auto_detect_quantization,
)
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD


class TestDynamicMxQuantScaleAlg(TestBase):
    @staticmethod
    def _config(policy: MXQuantScalePolicy | None = None, *, quant_config=None):
        if quant_config is None:
            quant_config = SimpleNamespace(mx_quant_scale_policy=policy) if policy is not None else SimpleNamespace()
        return SimpleNamespace(
            model_config=SimpleNamespace(),
            quant_config=quant_config,
        )

    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_initialize_model_isolates_shared_quant_config_and_honors_overrides(self, mock_profile):
        from dataclasses import dataclass

        import torch.nn as nn
        import vllm.model_executor.model_loader.utils as loader_utils

        patch_initialize_model_mx_quant_policy()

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

        class _RecordingModel(nn.Module):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__()
                self.seen_during_init = (
                    get_dynamic_mx_quant_scale_alg(vllm_config),
                    get_mc2_dynamic_mx_quant_scale_alg(vllm_config),
                )

        class _QwenTarget(_RecordingModel):
            mx_quant_scale_policy = qwen_policy

        class _MiniMaxDraft(_RecordingModel):
            mx_quant_scale_policy = minimax_policy

        class _PlainDraft(_RecordingModel):
            pass

        class _QwenMTPWrapper(_RecordingModel):
            mx_quant_scale_policy = qwen_policy

        @dataclass(frozen=True)
        class _FrozenQuantConfig:
            packed_modules_mapping: dict | None = None

        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A5)

        with (
            patch.object(loader_utils, "configure_quant_config", lambda *_a, **_kw: None),
            patch.object(loader_utils, "set_current_vllm_config", lambda *_a, **_kw: MagicMock()),
            patch.object(loader_utils, "record_metadata_for_reloading", lambda *_a, **_kw: None),
            patch.object(loader_utils, "get_model_architecture", side_effect=lambda mc: (mc.cls, mc.cls.__name__)),
        ):
            # 1. Target Qwen3.5 load with a frozen quant_config (no setattr crash).
            frozen_quant = _FrozenQuantConfig()
            target_mc = SimpleNamespace(cls=_QwenTarget)
            target_cfg = SimpleNamespace(model_config=target_mc, quant_config=frozen_quant, speculative_config=None)
            target_model = loader_utils.initialize_model(target_cfg)
            self.assertEqual(target_model.seen_during_init, (1, 0))
            self.assertEqual(get_dynamic_mx_quant_scale_alg(target_cfg), 1)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(target_cfg), 0)

            # 2. Second model sharing the exact same quant_config (Eagle/MTP pattern)
            #    observes its OWN policy without mutating target_cfg's policy.
            minimax_draft = loader_utils.initialize_model(target_cfg, model_config=SimpleNamespace(cls=_MiniMaxDraft))
            self.assertEqual(minimax_draft.seen_during_init, (1, 1))
            plain_draft = loader_utils.initialize_model(target_cfg, model_config=SimpleNamespace(cls=_PlainDraft))
            self.assertEqual(plain_draft.seen_during_init, (0, 0))
            # Target config's bound policy remains intact after draft loads.
            self.assertEqual(get_dynamic_mx_quant_scale_alg(target_cfg), 1)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(target_cfg), 0)

            # 3. Fresh quant_config with Qwen MTP outer wrapper gets (1, 0).
            mtp_cfg = SimpleNamespace(
                model_config=SimpleNamespace(cls=_QwenMTPWrapper),
                quant_config=SimpleNamespace(),
                speculative_config=None,
            )
            mtp_model = loader_utils.initialize_model(mtp_cfg)
            self.assertEqual(mtp_model.seen_during_init, (1, 0))
            self.assertEqual(get_dynamic_mx_quant_scale_alg(mtp_cfg), 1)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(mtp_cfg), 0)

            # 4. Mutating model class policy changes resolved scale choices directly.
            _QwenTarget.mx_quant_scale_policy = MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            )
            rebound_cfg = SimpleNamespace(
                model_config=SimpleNamespace(cls=_QwenTarget),
                quant_config=SimpleNamespace(),
                speculative_config=None,
            )
            rebound_model = loader_utils.initialize_model(rebound_cfg)
            self.assertEqual(rebound_model.seen_during_init, (0, 1))
            self.assertEqual(get_dynamic_mx_quant_scale_alg(rebound_cfg), 0)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(rebound_cfg), 1)

            # 5. Explicit checkpoint quant_config override wins over model class policy.
            checkpoint_override = MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            )
            override_cfg = SimpleNamespace(
                model_config=SimpleNamespace(cls=_MiniMaxDraft),
                quant_config=SimpleNamespace(mx_quant_scale_policy=checkpoint_override),
                speculative_config=None,
            )
            override_model = loader_utils.initialize_model(override_cfg)
            self.assertEqual(override_model.seen_during_init, (0, 0))
            self.assertEqual(get_mx_quant_scale_policy(override_cfg), checkpoint_override)

            # 6. quant_config=None stays on default (0, 0), including when reusing
            #    a ModelConfig previously resolved to a CEIL model class.
            no_quant_cfg = SimpleNamespace(
                model_config=SimpleNamespace(cls=_MiniMaxDraft),
                quant_config=None,
                speculative_config=None,
            )
            no_quant_model = loader_utils.initialize_model(no_quant_cfg)
            self.assertEqual(no_quant_model.seen_during_init, (0, 0))
            self.assertEqual(get_dynamic_mx_quant_scale_alg(no_quant_cfg), 0)

            reused_no_quant_cfg = SimpleNamespace(
                model_config=target_mc,
                quant_config=None,
                speculative_config=None,
            )
            reused_no_quant_model = loader_utils.initialize_model(reused_no_quant_cfg)
            self.assertEqual(reused_no_quant_model.seen_during_init, (0, 0))
            self.assertEqual(get_mx_quant_scale_policy(reused_no_quant_cfg), DEFAULT_MX_QUANT_SCALE_POLICY)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(reused_no_quant_cfg), 0)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(reused_no_quant_cfg), 0)

            # 7. Unhashable dataclass ModelConfig survives dataclasses.replace().
            @dataclass
            class _MutableModelConfig:
                cls: type
                tag: str = "orig"

            dc_mc = _MutableModelConfig(cls=_MiniMaxDraft)
            self.assertIsNone(_MutableModelConfig.__hash__)
            dc_replaced = __import__("dataclasses").replace(dc_mc, tag="replaced")
            dc_cfg = SimpleNamespace(model_config=dc_replaced, quant_config=SimpleNamespace())
            self.assertEqual(get_dynamic_mx_quant_scale_alg(dc_cfg), 1)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(dc_cfg), 1)

            # A3 hardware capability guard overrides any CEIL policy to 0.
            mock_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(target_cfg), 0)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(target_cfg), 0)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(rebound_cfg), 0)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(rebound_cfg), 0)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(dc_cfg), 0)
            self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(dc_cfg), 0)

        # MagicMock quant_config does not supply a false policy.
        mock_quant_cfg = self._config(quant_config=MagicMock())
        self.assertEqual(get_mx_quant_scale_policy(mock_quant_cfg), DEFAULT_MX_QUANT_SCALE_POLICY)
        self.assertIsNone(resolve_model_mx_quant_scale_policy(None))

    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_qwen3_5_ceil_is_a5_only_while_minimax_m3_retains_ceil_on_a5_and_a6(self, mock_profile):
        import torch
        import torch_npu

        qwen_cfg = self._config(
            MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
            )
        )
        minimax_cfg = self._config(
            MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
                mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            )
        )

        # A5: Qwen3.5 gets FP8 CEIL while keeping FP4 and MC2 on MAX_EXPONENT; MiniMax-M3 gets (CEIL, FP4_CEIL, CEIL).
        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A5)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg, dst_type=torch.float8_e4m3fn), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg, dst_type=torch_npu.float4_e2m1fn_x2), 0)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(qwen_cfg), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_cfg), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_cfg, dst_type=torch_npu.float4_e2m1fn_x2), 2)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(minimax_cfg), 1)

        # Even when forward_context caches Qwen3.5's FP8 CEIL=1, FP4 lookups keep MAX_EXPONENT=0.
        with (
            patch("vllm.config.get_current_vllm_config", return_value=qwen_cfg),
            patch("vllm.forward_context.is_forward_context_available", return_value=True),
            patch(
                "vllm.forward_context.get_forward_context",
                return_value=SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": 1}),
            ),
        ):
            self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch.float8_e4m3fn), 1)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_npu.float4_e2m1fn_x2), 0)

        # Non-A5 MX-capable profile (has DYNAMIC_MX_QUANT_SCALE_ALG_ONE without QWEN3_5_MXFP8_CEIL_SCALE):
        # Qwen3.5 CEIL stays gated off; MiniMax-M3 retains (CEIL, FP4_CEIL, CEIL).
        mock_profile.return_value = SimpleNamespace(
            supports=lambda cap: cap == HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE
        )
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg, dst_type=torch.float8_e4m3fn), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg, dst_type=torch_npu.float4_e2m1fn_x2), 0)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(qwen_cfg), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_cfg), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_cfg, dst_type=torch_npu.float4_e2m1fn_x2), 2)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(minimax_cfg), 1)

        # A3: both Qwen3.5 and MiniMax-M3 resolve to MAX_EXPONENT.
        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(qwen_cfg), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_cfg), 0)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(minimax_cfg), 0)

    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_reads_model_config_scale_algorithm(self, mock_profile):
        import torch.nn as nn
        import vllm.model_executor.model_loader.utils as loader_utils

        patch_initialize_model_mx_quant_policy()

        config = self._config()
        other_config = self._config()

        self.assertEqual(get_dynamic_mx_quant_scale_alg(config), 0)
        config.model_config.dynamic_mx_quant_scale_alg = 1
        self.assertEqual(get_dynamic_mx_quant_scale_alg(config), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(config, dst_type=torch.float4_e2m1fn_x2), 2)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(config), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(other_config), 0)

        # Booleans and MagicMock configs are ignored; FP4_CEIL (2) and invalid
        # integer values fail fast on model_config.dynamic_mx_quant_scale_alg.
        bool_cfg = self._config()
        bool_cfg.model_config.dynamic_mx_quant_scale_alg = True
        self.assertEqual(get_dynamic_mx_quant_scale_alg(bool_cfg), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(MagicMock()), 0)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(MagicMock()), 0)
        for bad_alg in (DynamicMXQuantScaleAlg.FP4_CEIL, 99):
            bad_cfg = self._config()
            bad_cfg.model_config.dynamic_mx_quant_scale_alg = bad_alg
            with self.assertRaises(ValueError):
                get_dynamic_mx_quant_scale_alg(bad_cfg)

        try:
            from vllm_ascend.models.ergo import AscendErgoForCausalLM
        except ImportError:
            AscendErgoForCausalLM = None
        if AscendErgoForCausalLM is not None:
            self.assertEqual(
                getattr(AscendErgoForCausalLM, "mx_quant_scale_policy", None),
                MXQuantScalePolicy(
                    fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                    fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
                    mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                ),
            )

        # A model without a class-level policy that sets
        # model_config.dynamic_mx_quant_scale_alg inside __init__ sees its
        # chosen scale_alg during initialize_model without leaking to a draft
        # model with its own model_config.
        class _DynamicAttrTarget(nn.Module):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__()
                vllm_config.model_config.dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.CEIL
                self.seen_during_init = (
                    get_dynamic_mx_quant_scale_alg(vllm_config),
                    get_mc2_dynamic_mx_quant_scale_alg(vllm_config),
                )

        class _PlainDraft(nn.Module):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__()
                self.seen_during_init = (
                    get_dynamic_mx_quant_scale_alg(vllm_config),
                    get_mc2_dynamic_mx_quant_scale_alg(vllm_config),
                )

        with (
            patch.object(loader_utils, "configure_quant_config", lambda *_a, **_kw: None),
            patch.object(loader_utils, "set_current_vllm_config", lambda *_a, **_kw: MagicMock()),
            patch.object(loader_utils, "record_metadata_for_reloading", lambda *_a, **_kw: None),
            patch.object(loader_utils, "get_model_architecture", side_effect=lambda mc: (mc.cls, mc.cls.__name__)),
        ):
            init_cfg = SimpleNamespace(
                model_config=SimpleNamespace(cls=_DynamicAttrTarget),
                quant_config=SimpleNamespace(),
                speculative_config=None,
            )
            target = loader_utils.initialize_model(init_cfg)
            self.assertEqual(target.seen_during_init, (1, 1))
            draft = loader_utils.initialize_model(init_cfg, model_config=SimpleNamespace(cls=_PlainDraft))
            self.assertEqual(draft.seen_during_init, (0, 0))

        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(config), 0)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(config), 0)

    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_platform_forward_context_caches_fp4_scale_alg_without_current_vllm_config(self, _mock_profile):
        import torch_npu

        from vllm_ascend.platform import NPUPlatform

        qwen_cfg = self._config(
            MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
                required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
            )
        )
        minimax_cfg = self._config(
            MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
                mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            )
        )

        with patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            side_effect=AssertionError("TP uninitialized"),
        ):
            qwen_fc = NPUPlatform.set_additional_forward_context(
                attn_metadata=None, vllm_config=qwen_cfg, dp_metadata=None, num_tokens=4
            )
            minimax_fc = NPUPlatform.set_additional_forward_context(
                attn_metadata=None, vllm_config=minimax_cfg, dp_metadata=None, num_tokens=4
            )

        self.assertEqual(qwen_fc, {"dynamic_mx_quant_scale_alg": 1, "dynamic_mx_quant_fp4_scale_alg": 0})
        self.assertEqual(minimax_fc, {"dynamic_mx_quant_scale_alg": 1, "dynamic_mx_quant_fp4_scale_alg": 2})

        for config_patch in (
            patch("vllm.config.get_current_vllm_config", side_effect=AssertionError("unset")),
            patch("vllm.config.get_current_vllm_config", return_value=None),
        ):
            with (
                config_patch,
                patch("vllm.forward_context.is_forward_context_available", return_value=True),
            ):
                with patch(
                    "vllm.forward_context.get_forward_context",
                    return_value=SimpleNamespace(additional_kwargs=qwen_fc),
                ):
                    self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch.float8_e4m3fn), 1)
                    self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_npu.float4_e2m1fn_x2), 0)
                with patch(
                    "vllm.forward_context.get_forward_context",
                    return_value=SimpleNamespace(additional_kwargs=minimax_fc),
                ):
                    self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch.float8_e4m3fn), 1)
                    self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_npu.float4_e2m1fn_x2), 2)

        # V2 draft forward context uses the active mrv2_draft_routing_context
        # config rather than leaking the target model's MX scale policy.
        from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context

        plain_draft_cfg = self._config()
        override_policy = MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
        )
        draft_override_cfg = self._config(override_policy)
        with patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            side_effect=AssertionError("TP uninitialized"),
        ):
            with mrv2_draft_routing_context(plain_draft_cfg):
                draft_fc = NPUPlatform.set_additional_forward_context(
                    attn_metadata=None, vllm_config=minimax_cfg, dp_metadata=None, num_tokens=4
                )
            with mrv2_draft_routing_context(draft_override_cfg):
                draft_override_fc = NPUPlatform.set_additional_forward_context(
                    attn_metadata=None, vllm_config=minimax_cfg, dp_metadata=None, num_tokens=4
                )
            after_draft_fc = NPUPlatform.set_additional_forward_context(
                attn_metadata=None, vllm_config=minimax_cfg, dp_metadata=None, num_tokens=4
            )

        self.assertEqual(draft_fc, {"dynamic_mx_quant_scale_alg": 0, "dynamic_mx_quant_fp4_scale_alg": 0})
        self.assertEqual(draft_override_fc, {"dynamic_mx_quant_scale_alg": 1, "dynamic_mx_quant_fp4_scale_alg": 0})
        self.assertEqual(after_draft_fc, {"dynamic_mx_quant_scale_alg": 1, "dynamic_mx_quant_fp4_scale_alg": 2})

        # Standalone AR draft _run_model scopes forward-context MX scale policy
        # to _draft_vllm_config in both eager and PIECEWISE modes without
        # leaking target's CEIL policy.
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

        from vllm_ascend.worker.v2.spec_decode.standalone_ar.speculator import AscendStandaloneARSpeculator

        spec = AscendStandaloneARSpeculator.__new__(AscendStandaloneARSpeculator)
        spec.vllm_config = minimax_cfg
        spec._draft_vllm_config = plain_draft_cfg
        observed_draft_fc: list[dict[str, int]] = []

        def _fake_parent_run_model(*_args, **_kwargs):
            with patch(
                "vllm.distributed.get_tensor_model_parallel_world_size",
                side_effect=AssertionError("TP uninitialized"),
            ):
                observed_draft_fc.append(
                    NPUPlatform.set_additional_forward_context(
                        attn_metadata=None, vllm_config=spec.vllm_config, dp_metadata=None, num_tokens=4
                    )
                )
            return torch.zeros((4, 4))

        with patch.object(StandaloneARSpeculator, "_run_model", side_effect=_fake_parent_run_model):
            for mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
                spec._run_model(
                    torch.zeros(4, dtype=torch.long),
                    torch.zeros(4, dtype=torch.long),
                    None,
                    None,
                    None,
                    cudagraph_runtime_mode=mode,
                )
        self.assertEqual(
            observed_draft_fc,
            [
                {"dynamic_mx_quant_scale_alg": 0, "dynamic_mx_quant_fp4_scale_alg": 0},
                {"dynamic_mx_quant_scale_alg": 0, "dynamic_mx_quant_fp4_scale_alg": 0},
            ],
        )
        with patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            side_effect=AssertionError("TP uninitialized"),
        ):
            self.assertEqual(
                NPUPlatform.set_additional_forward_context(
                    attn_metadata=None, vllm_config=minimax_cfg, dp_metadata=None, num_tokens=4
                ),
                {"dynamic_mx_quant_scale_alg": 1, "dynamic_mx_quant_fp4_scale_alg": 2},
            )

    def test_resolve_model_mx_quant_scale_policy_only_suppresses_expected_lookup_errors(self):
        import vllm.model_executor.model_loader.utils as loader_utils

        stub_mc = SimpleNamespace()
        for err in (
            AttributeError("missing attr"),
            ImportError("optional dep"),
            TypeError("unhashable"),
            ValueError("unregistered arch"),
        ):
            with patch.object(loader_utils, "get_model_architecture", side_effect=err):
                self.assertIsNone(resolve_model_mx_quant_scale_policy(stub_mc))

        with (
            patch.object(loader_utils, "get_model_architecture", side_effect=RuntimeError("unexpected failure")),
            self.assertRaises(RuntimeError),
        ):
            resolve_model_mx_quant_scale_policy(stub_mc)

    def test_qwen3_5_and_minimax_m3_model_classes_declare_expected_policies(self):
        from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

        from vllm_ascend.device.hardware_profile import get_current_hardware_profile
        from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3SparseForCausalLM
        from vllm_ascend.models.minimax_m3.minimax_m3_dspark import MiniMaxFlashDSparkForCausalLM
        from vllm_ascend.models.minimax_m3.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
        from vllm_ascend.models.qwen3_5_vl import (
            AscendQwen3_5ForConditionalGeneration,
            AscendQwen3_5MoeForConditionalGeneration,
        )
        from vllm_ascend.patch.worker import patch_qwen3_5

        expected_qwen = MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
        )
        expected_minimax = MXQuantScalePolicy(
            fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
            fp4_scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
            mc2_scale_alg=DynamicMXQuantScaleAlg.CEIL,
        )

        for cls in (
            AscendQwen3_5ForConditionalGeneration,
            AscendQwen3_5MoeForConditionalGeneration,
        ):
            self.assertEqual(getattr(cls, "mx_quant_scale_policy", None), expected_qwen)
        if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
            for cls in (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM):
                self.assertEqual(getattr(cls, "mx_quant_scale_policy", None), expected_qwen)
            for opt_name in ("Qwen3_5MTP", "Qwen3_5MoeMTP", "Qwen3_5MultiTokenPredictor"):
                opt_cls = getattr(patch_qwen3_5, opt_name, None)
                if opt_cls is not None:
                    self.assertEqual(getattr(opt_cls, "mx_quant_scale_policy", None), expected_qwen)

        for cls in (
            MiniMaxM3SparseForCausalLM,
            MiniMaxM3SparseForConditionalGeneration,
            MiniMaxFlashDSparkForCausalLM,
        ):
            self.assertEqual(getattr(cls, "mx_quant_scale_policy", None), expected_minimax)

    def test_patch_initialize_model_backfills_vllm_ascend_model_loader_aliases(self):
        import sys
        import types

        import vllm.model_executor.model_loader.utils as loader_utils

        def _fake_init(vllm_config, model_config=None, model_class=None):
            return model_config

        fake_loader = types.ModuleType("vllm_ascend.model_loader._test_alias_loader")
        fake_loader.initialize_model = _fake_init

        with (
            patch.object(loader_utils, "initialize_model", _fake_init),
            patch.dict(sys.modules, {"vllm_ascend.model_loader._test_alias_loader": fake_loader}),
        ):
            patch_initialize_model_mx_quant_policy()
            self.assertIs(fake_loader.initialize_model, loader_utils.initialize_model)
            self.assertIsNot(fake_loader.initialize_model, _fake_init)

    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_invalid_policy_and_forward_context_values(
        self,
        mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
    ):
        with self.assertRaises(ValueError):
            MXQuantScalePolicy(fp8_scale_alg=99)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MXQuantScalePolicy(mc2_scale_alg=99)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MXQuantScalePolicy(fp4_scale_alg=99)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MXQuantScalePolicy(required_capability="A5")  # type: ignore[arg-type]

        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 99}
        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A5)
        with self.assertRaises(ValueError):
            get_dynamic_mx_quant_scale_alg()

        # On A3, hardware capability guard returns 0 even when forward_context caches 1 or invalid.
        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 1}
        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 0)

    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_dst_type_maps_fp4_ceil_and_guards_non_mx_dtypes_on_a5(
        self,
        _mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
    ):
        import torch
        import torch_npu

        ceil_cfg = self._config(
            MXQuantScalePolicy(
                fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
                mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
            )
        )
        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 1}

        self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_cfg, dst_type=torch.float8_e4m3fn), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_cfg, dst_type=torch_npu.float4_e2m1fn_x2), 2)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_npu.float4_e2m1fn_x2), 2)
        torch_fp4 = getattr(torch, "float4_e2m1fn_x2", None)
        if torch_fp4 is not None:
            self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_cfg, dst_type=torch_fp4), 2)
            self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_fp4), 2)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_cfg, dst_type=torch.bfloat16), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch.bfloat16), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(ceil_cfg, dst_type=torch_npu.hifloat8), 0)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(dst_type=torch_npu.hifloat8), 0)

    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    @patch("vllm.config.get_current_vllm_config")
    def test_uses_current_vllm_config_when_config_is_omitted(self, mock_current_config, _mock_profile):
        mock_current_config.return_value = self._config(MXQuantScalePolicy(fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL))
        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)
        self.assertEqual(get_mc2_dynamic_mx_quant_scale_alg(), 0)

    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_uses_forward_context_cache_for_zero_and_one(
        self,
        _mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
    ):
        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 1}
        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)
        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 0}
        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 0)

    @patch("vllm.config.get_current_vllm_config")
    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_falls_back_to_current_config_when_forward_scale_is_missing(
        self,
        _mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
        mock_current_config,
    ):
        mock_forward_context.return_value.additional_kwargs = {}
        mock_current_config.return_value = self._config(MXQuantScalePolicy(fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL))
        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)

    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_base_moe_quant_hidden_states_resolves_fp8_and_fp4_ceil(self, _mock_profile):
        import torch
        import torch_npu

        from vllm_ascend.quantization.methods.base import AscendMoEScheme
        from vllm_ascend.quantization.quant_type import QuantType

        class _DummyMoEScheme(AscendMoEScheme):
            def __init__(self, quant_type, act_quant_type):
                self.quant_type = quant_type
                self.act_quant_type = act_quant_type

            def get_weight(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
                return {}

            def get_dynamic_quant_param(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
                return {}

            def apply(self, **kwargs):
                return kwargs

        ceil_cfg = self._config(MXQuantScalePolicy(fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL))
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        q_out = torch.zeros(4, 32, dtype=torch.uint8)
        s_out = torch.ones(4, 1, 2, dtype=torch.uint8)

        with (
            patch("vllm.config.get_current_vllm_config", return_value=ceil_cfg),
            patch("vllm.forward_context.is_forward_context_available", return_value=False),
            patch("torch_npu.npu_dynamic_mx_quant", return_value=(q_out, s_out), create=True) as mock_quant,
        ):
            fp8_scheme = _DummyMoEScheme(QuantType.W8A8MXFP, torch.float8_e4m3fn)
            fp8_scheme._quant_hidden_states(x, None)
            self.assertEqual(mock_quant.call_args.kwargs["dst_type"], torch.float8_e4m3fn)
            self.assertEqual(mock_quant.call_args.kwargs["scale_alg"], 1)

            mock_quant.reset_mock()
            fp4_scheme = _DummyMoEScheme(QuantType.W4A4MXFP, torch_npu.float4_e2m1fn_x2)
            fp4_scheme._quant_hidden_states(x, None)
            self.assertEqual(mock_quant.call_args.kwargs["dst_type"], torch_npu.float4_e2m1fn_x2)
            self.assertEqual(mock_quant.call_args.kwargs["scale_alg"], int(DynamicMXQuantScaleAlg.FP4_CEIL))


class TestDetectQuantizationMethod(TestBase):
    def test_returns_none_for_non_existent_path(self):
        result = detect_quantization_method("/non/existent/path")
        self.assertIsNone(result)

    def test_detects_modelslim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, MODELSLIM_CONFIG_FILENAME)
            with open(config_path, "w") as f:
                json.dump({"layer.weight": "INT8"}, f)

            result = detect_quantization_method(tmpdir)
            self.assertEqual(result, ASCEND_QUANTIZATION_METHOD)

    def test_ignores_compressed_tensors_in_config_json(self):
        """Quantization methods declared in config.json are already
        auto-detected by upstream vLLM, so they must be ignored here."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w") as f:
                json.dump({"quantization_config": {"quant_method": "compressed-tensors"}}, f)

            result = detect_quantization_method(tmpdir)
            self.assertIsNone(result)


class TestMaybeAutoDetectQuantization(TestBase):
    def _make_vllm_config(self, model_path="/fake/model", quantization=None, revision=None):
        vllm_config = MagicMock()
        vllm_config.model_config.model = model_path
        vllm_config.model_config.quantization = quantization
        vllm_config.model_config.revision = revision
        return vllm_config

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=None)
    def test_no_detection_with_quantization_already_set_stays_silent(self, mock_detect):
        """When quantization is already set (by the user or resolved from
        config.json by upstream vLLM) and no ModelSlim signature is found,
        nothing should be logged or changed."""
        vllm_config = self._make_vllm_config(quantization=COMPRESSED_TENSORS_METHOD)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, COMPRESSED_TENSORS_METHOD)
        mock_logger.info_once.assert_not_called()
        mock_logger.warning_once.assert_not_called()

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_user_specified_same_method_no_change(self, mock_detect):
        vllm_config = self._make_vllm_config(quantization=ASCEND_QUANTIZATION_METHOD)
        maybe_auto_detect_quantization(vllm_config)
        self.assertEqual(vllm_config.model_config.quantization, ASCEND_QUANTIZATION_METHOD)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_auto_detect_sets_quantization_and_logs_info(self, mock_detect, mock_get_quant_config):
        """When no --quantization is specified but ModelSlim config is found,
        the method should auto-set quantization and emit an INFO log."""
        vllm_config = self._make_vllm_config(model_path="/fake/quant_model", quantization=None)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, ASCEND_QUANTIZATION_METHOD)
        mock_logger.info_once.assert_called_once()
        call_args = mock_logger.info_once.call_args[0]
        self.assertIn("Auto-detected quantization method", call_args[0])
        self.assertIn(ASCEND_QUANTIZATION_METHOD, call_args)
        self.assertIn("/fake/quant_model", call_args)

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_user_mismatch_logs_warning(self, mock_detect):
        """When user specifies a different method than auto-detected,
        a WARNING should be emitted and user's choice should be respected."""
        vllm_config = self._make_vllm_config(model_path="/fake/quant_model", quantization=COMPRESSED_TENSORS_METHOD)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, COMPRESSED_TENSORS_METHOD)
        mock_logger.warning_once.assert_called_once()
        call_args = mock_logger.warning_once.call_args[0]
        self.assertIn("Auto-detected quantization method", call_args[0])
        self.assertIn(ASCEND_QUANTIZATION_METHOD, call_args)
        self.assertIn(COMPRESSED_TENSORS_METHOD, call_args)

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=None)
    def test_no_detection_emits_info_log(self, mock_detect):
        """When no quantization is set and none is detected, an info log
        hints how to force a quantization method."""
        vllm_config = self._make_vllm_config(quantization=None)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        mock_logger.info_once.assert_called_once()
        call_args = mock_logger.info_once.call_args[0]
        self.assertIn("No ModelSlim quantization signature detected", call_args[0])
        self.assertIn("/fake/model", call_args)
        mock_logger.warning_once.assert_not_called()
        self.assertIsNone(vllm_config.model_config.quantization)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_passes_revision_to_detect(self, mock_detect, mock_get_quant):
        """Verify that model revision is forwarded to detect_quantization_method."""
        vllm_config = self._make_vllm_config(model_path="org/model-name", revision="v1.0", quantization=None)
        maybe_auto_detect_quantization(vllm_config)
        mock_detect.assert_called_once_with("org/model-name", revision="v1.0")


class TestEnableFaQuant(TestBase):
    def test_non_quantization_scenarios(self):
        # non quantization scene
        vllm_config = MagicMock()
        vllm_config.quant_config = None
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

        # CompressedTensors scene
        vllm_config.quant_config = AscendCompressedTensorsConfig({}, [], "", {})
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

        # non fa3 quant scene
        vllm_config.quant_config = AscendModelSlimConfig(W8A8_CONFIG)
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

    def test_fa3_quantization_scenario(self):
        vllm_config = MagicMock()
        vllm_config.quant_config = AscendModelSlimConfig(FAKQUANT_CONFIG)
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"connectors": [{"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}]},
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        result = enable_fa_quant(vllm_config)
        self.assertTrue(result)
        vllm_config.cache_config.cache_dtype = "auto"
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)
        result = enable_fa_quant(vllm_config, layer_name="test_layer")
        self.assertFalse(result)

    @patch("vllm.model_executor.models.utils.get_draft_quant_config")
    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_dspark_draft_uses_own_fa_quant_recipe_with_sfa_target(self, mock_profile, mock_get_draft_quant):
        draft_quant_config = MagicMock(enable_fa_quant=True)
        draft_quant_config.enabling_fa_quant.return_value = True
        mock_get_draft_quant.return_value = draft_quant_config
        mock_profile.return_value.supports.return_value = True
        draft_model_config = SimpleNamespace(use_mla=True)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                use_mla=True,
                hf_text_config=SimpleNamespace(index_topk=2048),
            ),
            speculative_config=SimpleNamespace(
                method="dspark",
                draft_model_config=draft_model_config,
            ),
            quant_config=MagicMock(enable_fa_quant=False),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            kv_transfer_config=None,
        )

        with patch("vllm.compilation.backends.model_tag", "dspark_head"):
            self.assertTrue(enable_fa_quant(vllm_config, layer_name="model.layers.93.self_attn.attn"))
        mock_get_draft_quant.assert_called_once_with(vllm_config)
        draft_quant_config.enabling_fa_quant.assert_called_once_with(
            vllm_config,
            "model.layers.93.self_attn.attn",
        )

        # Outside the draft loader scope, the same config remains a sparse
        # target and must not enable dense FA quantization.
        with patch("vllm.compilation.backends.model_tag", "backbone"):
            self.assertFalse(enable_fa_quant(vllm_config))

    @patch("vllm.model_executor.models.utils.get_draft_quant_config", return_value=None)
    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_non_kimi_dspark_draft_keeps_fa_quant_validation(self, mock_profile, mock_get_draft_quant):
        mock_profile.return_value.supports.return_value = True
        draft = SimpleNamespace(
            use_mla=True, quantization=None, hf_config=SimpleNamespace(model_type="other_dspark_mla")
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(use_mla=True, hf_text_config=SimpleNamespace(index_topk=2048)),
            speculative_config=SimpleNamespace(method="dspark", draft_model_config=draft, kv_cache_dtype=None),
            quant_config=MagicMock(enable_fa_quant=False),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            kv_transfer_config=None,
        )
        with patch("vllm.compilation.backends.model_tag", "dspark_head"):
            self.assertFalse(enable_fa_quant(config, "model.layers.93.self_attn.attn"))
            # A declared quantization method must not silently become BF16 if
            # its config/recipe is missing. Preserve the existing ValueError.
            draft.quantization = "ascend"
            with self.assertRaises(ValueError):
                enable_fa_quant(config, "model.layers.93.self_attn.attn")
            mock_get_draft_quant.return_value = AscendModelSlimConfig(W8A8_CONFIG)
            with self.assertRaisesRegex(ValueError, "corresponding quantized weights are required"):
                enable_fa_quant(config, "model.layers.93.self_attn.attn")
