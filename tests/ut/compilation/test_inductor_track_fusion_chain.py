#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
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
"""Unit tests for Ascend fusion passes on the inductor compile-backend track.

``AscendPostGradPassManager.configure`` injects the three Ascend fusion passes
according to ``ascend_compilation_config.fuse_*`` (same conditions as
GraphFusionPassManager), folds config factors into the pass uuid, warns on a
custom_ops mismatch, guards a missing npugraph_ex/torchair, and records
match_table hits.

Device note: pass instantiation registers NPU example tensors through the
pattern matcher, so cases that build real passes are guarded by
``skipUnless(torch.npu.is_available())``; config-only cases stay CPU-safe.
Graphs must be traced with ``make_fx(tracing_mode="symbolic")`` so pattern
matching sees node metadata.
"""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except Exception:
    _NPU_AVAILABLE = False


def _track_vllm_config(fuse_norm_quant=None, fuse_qknorm_rope=None, fuse_muls_add=None):
    """VllmConfig on the inductor track with the given fuse flags."""
    ascend: dict = {}
    for k, v in (
        ("fuse_norm_quant", fuse_norm_quant),
        ("fuse_qknorm_rope", fuse_qknorm_rope),
        ("fuse_muls_add", fuse_muls_add),
    ):
        if v is not None:
            ascend[k] = v
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        from vllm.config import VllmConfig

        vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(
        enforce_eager=False,
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(routed_scaling_factor=2.5, rms_norm_eps=1e-6),
    )
    vllm_config.quant_config = None
    vllm_config.compilation_config.backend = "inductor"
    vllm_config.additional_config = {"ascend_compilation_config": ascend}
    vllm_config.device_config.device_type = "npu"
    # Run the early hook to pin the upstream pass_config fusion flags off (the
    # production order; PostGradPassManager.configure reads model_config methods
    # that a SimpleNamespace model_config does not provide when they are on).
    from vllm_ascend.platform import NPUPlatform

    NPUPlatform._apply_inductor_track_defaults(vllm_config)
    return vllm_config


class FusionChainTestBase(TestBase):
    def setUp(self):
        super().setUp()
        clear_ascend_config()

    def tearDown(self):
        clear_ascend_config()
        super().tearDown()

    def _configure(self, **fuse_kwargs):
        from vllm_ascend.compilation.ascend_post_grad_pass_manager import (
            AscendPostGradPassManager,
        )

        vllm_config = _track_vllm_config(**fuse_kwargs)
        init_ascend_config(vllm_config)
        manager = AscendPostGradPassManager()
        manager.configure(vllm_config)
        return manager, vllm_config


class TestConfigureInjection(FusionChainTestBase):
    @unittest.skipUnless(_NPU_AVAILABLE, "pass instantiation needs NPU example tensors")
    def test_default_flags_inject_all_three_passes(self):
        """Default flags inject all three passes, matching GraphFusionPassManager."""
        from vllm_ascend.compilation.passes.muls_add_pass import MulsAddFusionPass
        from vllm_ascend.compilation.passes.norm_quant_fusion_pass import (
            AddRMSNormQuantFusionPass,
        )
        from vllm_ascend.compilation.passes.qknorm_rope_fusion_pass import (
            QKNormRopeFusionPass,
        )

        with patch("vllm_ascend.device.device_config.is_310p", return_value=False):
            manager, _ = self._configure()
        types = [type(p) for p in manager.passes]
        self.assertIn(AddRMSNormQuantFusionPass, types)
        self.assertIn(QKNormRopeFusionPass, types)
        self.assertIn(MulsAddFusionPass, types)

    def test_all_flags_off_injects_nothing(self):
        """All three flags false injects no fusion pass."""
        from vllm_ascend.compilation.passes.muls_add_pass import MulsAddFusionPass
        from vllm_ascend.compilation.passes.norm_quant_fusion_pass import (
            AddRMSNormQuantFusionPass,
        )
        from vllm_ascend.compilation.passes.qknorm_rope_fusion_pass import (
            QKNormRopeFusionPass,
        )

        with patch("vllm_ascend.device.device_config.is_310p", return_value=False):
            manager, _ = self._configure(fuse_norm_quant="false", fuse_qknorm_rope="false", fuse_muls_add="false")
        fusion_types = (AddRMSNormQuantFusionPass, QKNormRopeFusionPass, MulsAddFusionPass)
        self.assertFalse([p for p in manager.passes if isinstance(p, fusion_types)])

    @unittest.skipUnless(_NPU_AVAILABLE, "pass instantiation needs NPU example tensors")
    def test_310p_skips_norm_quant_and_muls_add(self):
        """310P skips norm_quant/muls_add (qknorm has no such condition)."""
        from vllm_ascend.compilation.passes.muls_add_pass import MulsAddFusionPass
        from vllm_ascend.compilation.passes.norm_quant_fusion_pass import (
            AddRMSNormQuantFusionPass,
        )

        with patch("vllm_ascend.device.device_config.is_310p", return_value=True):
            manager, _ = self._configure()
        types = [type(p) for p in manager.passes]
        self.assertNotIn(AddRMSNormQuantFusionPass, types)
        self.assertNotIn(MulsAddFusionPass, types)


class TestUuidFactorization(FusionChainTestBase):
    @unittest.skipUnless(_NPU_AVAILABLE, "pass instantiation needs NPU example tensors")
    def test_config_factors_change_uuid(self):
        """Config factors (such as scale) fold into the pass uuid."""
        from vllm.config.utils import Range

        from vllm_ascend.compilation.passes.muls_add_pass import MulsAddFusionPass

        with patch("vllm_ascend.device.device_config.is_310p", return_value=False):
            base = _track_vllm_config()
            scaled = _track_vllm_config()
            scaled.model_config.hf_text_config.routed_scaling_factor = 7.0
        p1 = MulsAddFusionPass(base)
        p2 = MulsAddFusionPass(scaled)
        self.assertNotEqual(p1.uuid(), p2.uuid(), "scale must be part of the uuid")
        self.assertTrue(p1.is_applicable_for_range(Range(0, 16)))

    @unittest.skipUnless(_NPU_AVAILABLE, "pass instantiation needs NPU example tensors")
    def test_manager_aggregate_uuid_changes_with_flags(self):
        """Different fuse flags produce a different aggregate manager uuid."""
        with patch("vllm_ascend.device.device_config.is_310p", return_value=False):
            on, _ = self._configure()
            off, _ = self._configure(fuse_norm_quant="false", fuse_qknorm_rope="false", fuse_muls_add="false")
        self.assertNotEqual(_aggregate_uuid(on), _aggregate_uuid(off))


def _aggregate_uuid(manager) -> str:
    from vllm.compilation.passes.inductor_pass import InductorPass

    parts = [p.uuid() for p in manager.passes]
    return InductorPass.hash_dict({"passes": parts, "off": not parts})


class TestCustomOpsMismatchWarn(FusionChainTestBase):
    def test_warns_when_fuse_on_and_custom_ops_missing(self):
        """Fuse flags on with missing custom ops warns."""
        with (
            patch("vllm_ascend.device.device_config.is_310p", return_value=False),
            patch(
                "vllm_ascend.compilation.ascend_post_grad_pass_manager._required_custom_ops_missing",
                return_value=True,
            ),
            self.assertLogs("vllm_ascend.compilation.ascend_post_grad_pass_manager", level="WARNING") as logs,
        ):
            self._configure()
        self.assertTrue(any("custom_ops" in msg for msg in logs.output))

    def test_no_warn_when_custom_ops_covers(self):
        """custom_ops covering the required ops produces no warning and no error."""
        with (
            patch("vllm_ascend.device.device_config.is_310p", return_value=False),
            patch(
                "vllm_ascend.compilation.ascend_post_grad_pass_manager._required_custom_ops_missing",
                return_value=False,
            ),
        ):
            manager, _ = self._configure()
        self.assertIsNotNone(manager)


class TestNgeImportGuard(FusionChainTestBase):
    def test_missing_nge_does_not_crash_and_warns(self):
        """Missing npugraph_ex and torchair leaves base_pattern importable (nge=None)."""
        import builtins
        import logging

        import vllm_ascend.compilation.passes.base_pattern as bp

        real_import = builtins.__import__
        # Reload rebuilds the module-level `_registered_patterns` dedup set;
        # snapshot it so later cases do not hit duplicate pattern registration.
        saved_pattern_ids = set(bp._registered_patterns)

        def fake_import(name, *a, **kw):
            if name.split(".")[0] in ("npugraph_ex", "torchair"):
                raise ImportError(f"blocked for test: {name}")
            return real_import(name, *a, **kw)

        messages: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        handler = _Capture(level=logging.WARNING)
        bp.logger.addHandler(handler)
        builtins.__import__ = fake_import
        try:
            reloaded = importlib.reload(bp)
            self.assertIsNone(getattr(reloaded, "nge", "missing-sentinel"))
            self.assertTrue(
                any("npugraph_ex" in m or "torchair" in m for m in messages),
                f"expected guard warning, got {messages}",
            )
        finally:
            builtins.__import__ = real_import
            bp.logger.removeHandler(handler)
            importlib.reload(bp)
            bp._registered_patterns.update(saved_pattern_ids)


class TestMatchTableObservability(FusionChainTestBase):
    @unittest.skipUnless(_NPU_AVAILABLE, "pattern registration and tracing need NPU")
    def test_muls_add_hit_records_match_table(self):
        """A matched muls_add graph increments match_table."""
        from torch.fx.experimental.proxy_tensor import make_fx
        from vllm.compilation.passes.vllm_inductor_pass import VllmPatternMatcherPass

        from vllm_ascend.compilation.passes.muls_add_pass import MulsAddFusionPass

        with patch("vllm_ascend.device.device_config.is_310p", return_value=False):
            vllm_config = _track_vllm_config()
            fused = MulsAddFusionPass(vllm_config)
        scale = vllm_config.model_config.hf_text_config.routed_scaling_factor

        def f(x, y):
            return x * scale + y

        x = torch.randn(2, 64, device="npu", dtype=torch.bfloat16)
        y = torch.randn(2, 64, device="npu", dtype=torch.bfloat16)
        gm = make_fx(f, tracing_mode="symbolic")(x, y)
        before = VllmPatternMatcherPass.match_table.get("muls_add_fusion_pass", 0)
        fused(gm.graph)
        gm.recompile()
        self.assertEqual(fused.matched_count, 1)
        self.assertIn("muls_add", gm.code)
        self.assertGreaterEqual(VllmPatternMatcherPass.match_table.get("muls_add_fusion_pass", 0), before + 1)
