"""Unit tests for the inductor compile-backend track.

Covers:
  1. the track is selected through compilation_config.backend == "inductor"
  2. pass_key / get_pass_manager_cls switch through the upstream per-engine
     global get_current_vllm_config_or_none()
  3. early-hook derived defaults NPUPlatform._apply_inductor_track_defaults
  4. late-hook env setup NPUPlatform._setup_inductor_track_envs
  5. _setup_compile_backend cg=NONE guard (track keeps VLLM_COMPILE)
  6. fail-fast on incompatible user options (standalone=1 / MEGA=1)

Config-level only: no NPU device is initialized.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.vllm import OptimizationLevel

from tests.ut.base import TestBase
from vllm_ascend.utils import COMPILATION_PASS_KEY

# All env vars the track may touch; saved/restored around every test.
_TRACK_ENV_VARS = (
    "TORCHINDUCTOR_NPU_BACKEND",
    "VLLM_USE_STANDALONE_COMPILE",
    "VLLM_USE_AOT_COMPILE",
    "VLLM_USE_MEGA_AOT_ARTIFACT",
    "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE",
    "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING",
    "VLLM_USE_BREAKABLE_CUDAGRAPH",
)

# vLLM upstream defaults for pass_key / get_pass_manager_cls (platforms/interface.py).
_UPSTREAM_PASS_KEY = "post_grad_custom_post_pass"
_UPSTREAM_PASS_MANAGER = "vllm_ascend.compilation.ascend_post_grad_pass_manager.AscendPostGradPassManager"
_ASCEND_PASS_MANAGER = "vllm_ascend.compilation.graph_fusion_pass_manager.GraphFusionPassManager"


def _clear_track_envs() -> None:
    for name in _TRACK_ENV_VARS:
        os.environ.pop(name, None)


class TrackTestBase(TestBase):
    def setUp(self):
        super().setUp()
        self._saved_env = {name: os.environ.get(name) for name in _TRACK_ENV_VARS}
        _clear_track_envs()

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        super().tearDown()

    @staticmethod
    def _make_vllm_config(track: bool = False) -> VllmConfig:
        """Bare VllmConfig with the inductor track requested through the
        upstream front door (compilation_config.backend).

        check_and_update_config is patched out (see test_graph_fusion_pass_manager.py),
        so the late hook does not run here. A bare VllmConfig on the NPU
        platform leaves compilation_config.backend resolved to the
        AscendCompiler qualname (upstream fill), the track-off default.
        """
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            vllm_config = VllmConfig()
        # A bare VllmConfig() has model_config=None; the early hook's guard
        # (mirroring check_and_update_config) skips such configs.
        vllm_config.model_config = SimpleNamespace(enforce_eager=False)
        if track:
            vllm_config.compilation_config.backend = "inductor"
        vllm_config.device_config.device_type = "npu"
        return vllm_config


class TestPassKeySwitch(TrackTestBase):
    """The pass switch reads the upstream per-engine global
    (get_current_vllm_config_or_none). Per-engine scoping is the
    set_current_vllm_config window; the nearest window wins when nested."""

    def setUp(self):
        super().setUp()
        from vllm.config.vllm import get_current_vllm_config_or_none

        # Module-level global (not a contextvar): a misbehaving earlier test
        # leaking its window would silently flip every assertion below.
        self.assertIsNone(get_current_vllm_config_or_none())

    @staticmethod
    def _platform():
        return __import__("vllm_ascend.platform", fromlist=["NPUPlatform"]).NPUPlatform()

    def test_uninitialized_keeps_ascend_pass_machinery(self):
        platform = self._platform()
        self.assertEqual(platform.pass_key, COMPILATION_PASS_KEY)
        self.assertEqual(platform.get_pass_manager_cls(), _ASCEND_PASS_MANAGER)

    def test_track_engine_switches_to_upstream_pass_machinery(self):
        from vllm.config.vllm import set_current_vllm_config

        with set_current_vllm_config(self._make_vllm_config(track=True)):
            platform = self._platform()
            self.assertEqual(platform.pass_key, _UPSTREAM_PASS_KEY)
            self.assertEqual(platform.get_pass_manager_cls(), _UPSTREAM_PASS_MANAGER)

    def test_track_off_window_reverts_after_track_on_window(self):
        """After a track-on window closes, a track-off engine observes the
        legacy pass machinery."""
        from vllm.config.vllm import get_current_vllm_config_or_none, set_current_vllm_config

        with set_current_vllm_config(self._make_vllm_config(track=True)):
            pass
        self.assertIsNone(get_current_vllm_config_or_none())
        with set_current_vllm_config(self._make_vllm_config(track=False)):
            platform = self._platform()
            self.assertEqual(platform.pass_key, COMPILATION_PASS_KEY)
            self.assertEqual(platform.get_pass_manager_cls(), _ASCEND_PASS_MANAGER)

    def test_nearest_window_wins_when_nested(self):
        """With two engines alive (nested windows), the most recently entered
        window is what the no-arg pass hooks observe."""
        from vllm.config.vllm import set_current_vllm_config

        with set_current_vllm_config(self._make_vllm_config(track=False)):
            with set_current_vllm_config(self._make_vllm_config(track=True)):
                platform = self._platform()
                self.assertEqual(platform.pass_key, _UPSTREAM_PASS_KEY)
            platform = self._platform()
            self.assertEqual(platform.pass_key, COMPILATION_PASS_KEY)


class TestApplyInductorTrackDefaults(TrackTestBase):
    def test_track_off_is_a_noop(self):
        from vllm_ascend.platform import NPUPlatform

        vllm_config = self._make_vllm_config(track=False)
        backend_before = vllm_config.compilation_config.backend
        NPUPlatform._apply_inductor_track_defaults(vllm_config)
        cc = vllm_config.compilation_config
        self.assertNotEqual(cc.backend, "inductor")
        self.assertEqual(cc.backend, backend_before)
        self.assertNotEqual(cc.cudagraph_mode, CUDAGraphMode.NONE)
        self.assertTrue(cc.inductor_compile_config.get("combo_kernels", True))

    def test_track_on_leaves_cudagraph_mode_to_preset(self):
        """The early hook leaves cudagraph_mode None so the -O presets own it
        (O1 -> PIECEWISE, O2/O3 -> FULL_AND_PIECEWISE)."""
        from vllm_ascend.platform import _INDUCTOR_TRACK_PASS_FLAGS_OFF, NPUPlatform

        vllm_config = self._make_vllm_config(track=True)
        # Early-hook timing: -O presets have not filled cudagraph_mode yet.
        vllm_config.compilation_config.cudagraph_mode = None
        # The early hook must not touch ir_enable_torch_wrap (the -O preset
        # derives True for the inductor track right after the hook).
        vllm_config.compilation_config.ir_enable_torch_wrap = None
        NPUPlatform._apply_inductor_track_defaults(vllm_config)
        cc = vllm_config.compilation_config
        self.assertEqual(cc.backend, "inductor")
        self.assertIsNone(cc.cudagraph_mode)
        self.assertIsNone(cc.ir_enable_torch_wrap)
        self.assertFalse(cc.inductor_compile_config["combo_kernels"])
        self.assertFalse(cc.inductor_compile_config["benchmark_combo_kernel"])
        for flag in _INDUCTOR_TRACK_PASS_FLAGS_OFF:
            self.assertFalse(getattr(cc.pass_config, flag, False), flag)

    def test_track_on_core_derives_custom_ops_none(self):
        """With the inductor backend set at VllmConfig construction time, an
        unset custom_ops lands on the track default ['all']."""
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            vllm_config = VllmConfig(
                compilation_config=CompilationConfig(backend="inductor"),
            )
        if vllm_config.device_config.device_type != "npu":
            self.skipTest("current_platform did not resolve to npu")
        cc = vllm_config.compilation_config
        self.assertEqual(cc.backend, "inductor")
        self.assertEqual(cc.custom_ops, ["all"])
        self.assertEqual(cc.mode, CompilationMode.VLLM_COMPILE)
        # Default -O2 journey: the presets own the track default.
        self.assertEqual(cc.cudagraph_mode, CUDAGraphMode.FULL_AND_PIECEWISE)

    def test_track_on_user_explicit_custom_ops_survives(self):
        """An explicit -cc.custom_ops is respected verbatim through the full
        construction chain (no overwrite, no default fill)."""
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            vllm_config = VllmConfig(
                compilation_config=CompilationConfig(backend="inductor", custom_ops=["none"]),
            )
        if vllm_config.device_config.device_type != "npu":
            self.skipTest("current_platform did not resolve to npu")
        cc = vllm_config.compilation_config
        self.assertIn("none", cc.custom_ops)
        self.assertNotIn("all", cc.custom_ops)

    def test_track_on_fills_base_mode_when_only_tagged_ops_present(self):
        """Blocked-weight checkpoints reach this hook with a tagged entry
        ("+quant_fp8") already appended by vllm core and no base mode yet. The
        track default must be filled then too, otherwise the core derives
        "none" and every custom op (including the oot rms_norm) stays off."""
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            vllm_config = VllmConfig(
                compilation_config=CompilationConfig(backend="inductor", custom_ops=["+quant_fp8"]),
            )
        if vllm_config.device_config.device_type != "npu":
            self.skipTest("current_platform did not resolve to npu")
        cc = vllm_config.compilation_config
        self.assertIn("all", cc.custom_ops)
        self.assertNotIn("none", cc.custom_ops)
        self.assertIn("+quant_fp8", cc.custom_ops)

    def test_track_on_with_enforce_eager_is_inert_upstream_semantics(self):
        """enforce_eager with the inductor backend is inert exactly like CUDA:
        vLLM core forces mode NONE and the hook still applies its pinning."""
        from vllm_ascend.platform import NPUPlatform

        vllm_config = self._make_vllm_config(track=True)
        vllm_config.model_config.enforce_eager = True
        NPUPlatform._apply_inductor_track_defaults(vllm_config)  # no raise
        self.assertFalse(vllm_config.compilation_config.inductor_compile_config["combo_kernels"])

    def test_non_npu_device_is_skipped(self):
        from vllm_ascend.platform import NPUPlatform

        vllm_config = self._make_vllm_config(track=True)
        vllm_config.device_config.device_type = "cuda"
        NPUPlatform._apply_inductor_track_defaults(vllm_config)
        # The hook must not apply any track default on a foreign device:
        # the upstream-default combo keys stay True (unpinned).
        cc = vllm_config.compilation_config
        self.assertTrue(cc.inductor_compile_config["combo_kernels"])
        self.assertTrue(cc.inductor_compile_config["benchmark_combo_kernel"])


class TestSetupInductorTrackEnvs(TrackTestBase):
    @staticmethod
    def _make_stubs(track: bool = True):
        compilation_config = CompilationConfig(backend="inductor") if track else CompilationConfig()
        vllm_config = SimpleNamespace(compilation_config=compilation_config)
        return vllm_config

    def test_track_off_writes_no_env(self):
        from vllm_ascend.platform import NPUPlatform

        vllm_config = self._make_stubs(track=False)
        NPUPlatform._setup_inductor_track_envs(vllm_config)
        for name in _TRACK_ENV_VARS:
            self.assertNotIn(name, os.environ, name)

    def test_user_npu_backend_is_respected(self):
        from vllm_ascend.platform import NPUPlatform

        os.environ["TORCHINDUCTOR_NPU_BACKEND"] = "default"
        vllm_config = self._make_stubs()
        NPUPlatform._setup_inductor_track_envs(vllm_config)
        self.assertEqual(os.environ["TORCHINDUCTOR_NPU_BACKEND"], "default")

    def test_track_on_rejects_standalone_1(self):
        from vllm_ascend.platform import NPUPlatform

        os.environ["VLLM_USE_STANDALONE_COMPILE"] = "1"
        vllm_config = self._make_stubs()
        with self.assertRaises(ValueError):
            NPUPlatform._setup_inductor_track_envs(vllm_config)

    def test_track_on_rejects_mega_aot_1(self):
        from vllm_ascend.platform import NPUPlatform

        os.environ["VLLM_USE_MEGA_AOT_ARTIFACT"] = "1"
        vllm_config = self._make_stubs()
        with self.assertRaises(ValueError):
            NPUPlatform._setup_inductor_track_envs(vllm_config)

    def test_track_on_warns_when_breakable_wins(self):
        """Breakable CUDAGraph wins over the track with a warning and the
        hook continues so the env carriers are still written."""
        import logging

        from vllm_ascend.platform import NPUPlatform

        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
        vllm_config = self._make_stubs()
        with self.assertLogs("vllm", level=logging.WARNING) as logs:
            NPUPlatform._setup_inductor_track_envs(vllm_config)
        joined = "\n".join(logs.output)
        self.assertIn("VLLM_USE_BREAKABLE_CUDAGRAPH wins", joined)
        self.assertIn("inductor track is inert", joined)
        self.assertIn("Set VLLM_USE_BREAKABLE_CUDAGRAPH=0", joined)
        # the hook ran to completion (no raise): env carriers still written
        self.assertEqual(os.environ.get("TORCHINDUCTOR_NPU_BACKEND"), "triton_experimental")

    def test_user_autotune_1_is_kept(self):
        from vllm_ascend.platform import NPUPlatform

        os.environ["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"] = "1"
        vllm_config = self._make_stubs()
        NPUPlatform._setup_inductor_track_envs(vllm_config)
        self.assertEqual(os.environ["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"], "1")

    def test_user_aot_compile_1_is_kept(self):
        from vllm_ascend.platform import NPUPlatform

        os.environ["VLLM_USE_AOT_COMPILE"] = "1"
        vllm_config = self._make_stubs()
        NPUPlatform._setup_inductor_track_envs(vllm_config)
        self.assertEqual(os.environ["VLLM_USE_AOT_COMPILE"], "1")
        # MEGA is still pinned off: it requires the standalone path.
        self.assertEqual(os.environ["VLLM_USE_MEGA_AOT_ARTIFACT"], "0")


class TestAscendPostGradPassManager(TrackTestBase):
    def test_fix_functionalization_replaced_with_noop(self):

        from vllm_ascend.compilation.ascend_post_grad_pass_manager import (
            AscendNoopInductorPass,
            AscendPostGradPassManager,
        )

        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            # Build through the track so the early hook pins the fusion flags
            # off; a bare config leaves them on and PostGradPassManager.configure
            # then references CUDA-gated fusion classes (NameError).
            vllm_config = VllmConfig(
                compilation_config=CompilationConfig(backend="inductor"),
            )
        if vllm_config.device_config.device_type != "npu":
            self.skipTest("current_platform did not resolve to npu")
        manager = AscendPostGradPassManager()
        manager.configure(vllm_config)
        # FixFunctionalizationPass.__call__ references CUDA-only ops
        # (torch.ops._C.rotary_embedding) and must be replaced on NPU.
        self.assertIsInstance(manager.fix_functionalization, AscendNoopInductorPass)
        # The replacement keeps a working uuid (inductor code cache keys).
        # The remaining always-on chain (post_cleanup / ir_lowering /
        # clone_elimination) needs a real PassContext and is exercised
        # end-to-end by the smoke run instead.
        self.assertTrue(manager.fix_functionalization.uuid())


class TestTrackCudagraphMode(TrackTestBase):
    """The track default follows the -O presets (O1 -> PIECEWISE,
    O2/O3 -> FULL_AND_PIECEWISE); explicit values are honored."""

    def test_default_follows_optimization_level_preset(self):

        expected = {
            OptimizationLevel.O1: CUDAGraphMode.PIECEWISE,
            OptimizationLevel.O2: CUDAGraphMode.FULL_AND_PIECEWISE,
            OptimizationLevel.O3: CUDAGraphMode.FULL_AND_PIECEWISE,
        }
        for level, want in expected.items():
            with self.subTest(level=level):
                with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
                    vllm_config = VllmConfig(
                        optimization_level=level,
                        compilation_config=CompilationConfig(backend="inductor"),
                    )
                if vllm_config.device_config.device_type != "npu":
                    self.skipTest("current_platform did not resolve to npu")
                self.assertEqual(vllm_config.compilation_config.cudagraph_mode, want)

    def test_explicit_none_kept(self):
        from vllm_ascend.platform import NPUPlatform

        vllm_config = self._make_vllm_config(track=True)
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        NPUPlatform._apply_inductor_track_defaults(vllm_config)
        self.assertEqual(vllm_config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)

    def test_full_family_modes_accepted(self):
        """The full-graph family modes are accepted and preserved by the early hook."""
        from vllm_ascend.platform import NPUPlatform

        for mode in (
            CUDAGraphMode.FULL,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ):
            with self.subTest(mode=mode):
                vllm_config = self._make_vllm_config(track=True)
                vllm_config.compilation_config.cudagraph_mode = mode
                NPUPlatform._apply_inductor_track_defaults(vllm_config)
                self.assertEqual(vllm_config.compilation_config.cudagraph_mode, mode)
                self.assertEqual(vllm_config.compilation_config.backend, "inductor")

    def test_explicit_full_family_survives_o2_preset(self):
        """An explicit full-graph mode survives the -O2 preset (only None fields are filled)."""
        for mode in (
            CUDAGraphMode.FULL,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ):
            with self.subTest(mode=mode):
                with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
                    vllm_config = VllmConfig(
                        optimization_level=OptimizationLevel.O2,
                        compilation_config=CompilationConfig(cudagraph_mode=mode, backend="inductor"),
                    )
                if vllm_config.device_config.device_type != "npu":
                    self.skipTest("current_platform did not resolve to npu")
                self.assertEqual(vllm_config.compilation_config.cudagraph_mode, mode)
                self.assertEqual(vllm_config.compilation_config.backend, "inductor")


class TestTrackFullFamilyBranches(TrackTestBase):
    """The three cudagraph modes take the expected branches in
    _setup_compile_backend:

    - FULL_AND_PIECEWISE -> requires_piecewise_compilation() -> piecewise branch
      (splitting_ops populated, npugraph_ex off);
    - FULL / FULL_DECODE_ONLY -> has_full_cudagraphs() branch -> splitting_ops=[]
      (single compiled graph).
    """

    @staticmethod
    def _make_stub(cg) -> SimpleNamespace:
        compilation_config = CompilationConfig(backend="inductor")
        compilation_config.mode = CompilationMode.VLLM_COMPILE
        compilation_config.cudagraph_mode = cg
        return SimpleNamespace(
            compilation_config=compilation_config,
            additional_config={
                "ascend_compilation_config": {
                    "enable_npugraph_ex": False,
                    "enable_static_kernel": False,
                }
            },
            model_config=SimpleNamespace(enforce_eager=False),
            parallel_config=SimpleNamespace(
                all2all_backend="flashinfer_all2allv",
                tensor_parallel_size=1,
                data_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=4096,
                max_num_scheduled_tokens=None,
            ),
            _set_cudagraph_sizes=lambda: None,
        )

    def _run(self, cg):
        from vllm_ascend.platform import _setup_compile_backend

        vllm_config = self._make_stub(cg)
        with patch("vllm_ascend.platform.pad_num_tokens", side_effect=lambda n, *a, **k: n):
            _setup_compile_backend(
                vllm_config,
                compile_backend="vllm_ascend.compilation.compiler_interface.AscendCompiler",
            )
        return vllm_config

    def test_full_and_piecewise_takes_piecewise_branch(self):
        vllm_config = self._run(CUDAGraphMode.FULL_AND_PIECEWISE)
        cc = vllm_config.compilation_config
        self.assertTrue(cc.splitting_ops, "PIECEWISE branch should populate splitting_ops")
        self.assertIn("vllm::mla_forward", cc.splitting_ops)
        self.assertIn("vllm::dsa_forward", cc.splitting_ops)
        self.assertFalse(vllm_config.additional_config["ascend_compilation_config"]["enable_npugraph_ex"])
        self.assertEqual(cc.cudagraph_mode, CUDAGraphMode.FULL_AND_PIECEWISE)

    def test_full_and_full_decode_only_take_upstream_aligned_branch(self):
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY):
            with self.subTest(mode=mode):
                vllm_config = self._run(mode)
                cc = vllm_config.compilation_config
                self.assertEqual(cc.splitting_ops, [], "full-graph mode clears splitting_ops")
                self.assertEqual(cc.cudagraph_mode, mode)
                self.assertFalse(vllm_config.additional_config["ascend_compilation_config"]["enable_npugraph_ex"])


class TestRngWarn(TrackTestBase):
    """bernoulli-family RNG under graph capture warns."""

    def test_warns_on_bernoulli(self):
        import torch.fx

        from vllm_ascend.compilation.ascend_post_grad_pass_manager import _warn_if_graph_contains_rng

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(graph.call_function(torch.ops.aten.bernoulli.default, (x,)))
        with self.assertLogs("vllm_ascend.compilation.ascend_post_grad_pass_manager", level="WARNING"):
            _warn_if_graph_contains_rng(graph)

    def test_no_warn_without_rng(self):
        import torch.fx

        from vllm_ascend.compilation.ascend_post_grad_pass_manager import _warn_if_graph_contains_rng

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, x)))
        with self.assertNoLogs("vllm_ascend.compilation.ascend_post_grad_pass_manager", level="WARNING"):
            _warn_if_graph_contains_rng(graph)


class TestSetupCompileBackendGuard(TrackTestBase):
    @staticmethod
    def _make_stub(track: bool) -> SimpleNamespace:
        compilation_config = CompilationConfig(backend="inductor") if track else CompilationConfig()
        compilation_config.mode = CompilationMode.VLLM_COMPILE
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        return SimpleNamespace(
            compilation_config=compilation_config,
            additional_config={
                "ascend_compilation_config": {
                    "enable_npugraph_ex": True,
                    "enable_static_kernel": False,
                }
            },
            model_config=SimpleNamespace(enforce_eager=False),
            parallel_config=SimpleNamespace(
                all2all_backend="flashinfer_all2allv",
                tensor_parallel_size=1,
                data_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=4096,
                max_num_scheduled_tokens=None,
            ),
            _set_cudagraph_sizes=lambda: None,
        )

    def _run(self, track: bool):
        from vllm_ascend.platform import _setup_compile_backend

        vllm_config = self._make_stub(track)
        with patch("vllm_ascend.platform.pad_num_tokens", side_effect=lambda n, *a, **k: n):
            _setup_compile_backend(
                vllm_config,
                compile_backend="vllm_ascend.compilation.compiler_interface.AscendCompiler",
            )
        return vllm_config

    def test_track_off_keeps_current_behavior_mode_forced_none(self):
        vllm_config = self._run(track=False)
        self.assertEqual(vllm_config.compilation_config.mode, CompilationMode.NONE)
        self.assertFalse(vllm_config.additional_config["ascend_compilation_config"]["enable_npugraph_ex"])

    def test_track_on_keeps_vllm_compile(self):
        vllm_config = self._run(track=True)
        self.assertEqual(vllm_config.compilation_config.mode, CompilationMode.VLLM_COMPILE)
        self.assertFalse(vllm_config.additional_config["ascend_compilation_config"]["enable_npugraph_ex"])
        self.assertFalse(vllm_config.additional_config["ascend_compilation_config"]["enable_static_kernel"])
