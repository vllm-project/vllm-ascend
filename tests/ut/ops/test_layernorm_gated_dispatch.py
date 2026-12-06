"""Stdlib-only PR1 selector checks (no torch, Triton, device, or pytest)."""

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated_dispatch.py"


def load_selector():
    name = "pr1_layernorm_dispatch"
    spec = importlib.util.spec_from_file_location(name, PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


class SelectorTests(unittest.TestCase):
    mod: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        cls.mod = load_selector()

    def select(self, rows, width=128, **kwargs):
        options = {"ub_bytes": 196608, "base_eligible": True, "hoist_eligible": True}
        options.update(kwargs)
        return self.mod._select_layernorm_launch(rows, width, 1, 40, **options)

    def test_common_boundary_includes_new_narrow_widths(self):
        m = self.mod
        for width in (1, 31, 64, 65, 127, 128):
            for rows in (1, 128, 288, 289, 639, 20449, 65536):
                with self.subTest(width=width, rows=rows):
                    expected = m.LaunchSpec("FT_BASE", 16) if rows <= 288 else m.LaunchSpec("FT_PERSIST_HOIST", 32)
                    self.assertEqual(self.select(rows, width), expected)

    def test_reported_resource_envelope_is_required_for_all_widths(self):
        m = self.mod
        for width in (1, 128, 192, 513, 8192):
            for cores, ub in ((None, 196608), (40, None), (40, 196607), (48, 196607)):
                with self.subTest(width=width, cores=cores, ub=ub):
                    self.assertEqual(
                        m._select_layernorm_launch(
                            20449,
                            width,
                            1,
                            cores,
                            ub_bytes=ub,
                            base_eligible=True,
                            hoist_eligible=True,
                        ),
                        m.LaunchSpec("FT_BASE", 64),
                    )
        for width in (127, 512, 8192):
            self.assertEqual(
                self.select(639, width),
                self.select(639, width, ub_bytes=393216),
            )

    def test_grouped_inputs_never_enter_the_optimization(self):
        m = self.mod
        for rows in (65, 65536):
            for width in (1, 127, 128, 192, 512, 513, 8192):
                for groups in (2, 4):
                    with self.subTest(rows=rows, width=width, groups=groups):
                        self.assertEqual(
                            m._select_layernorm_launch(
                                rows,
                                width,
                                groups,
                                40,
                                ub_bytes=196608,
                                base_eligible=True,
                                hoist_eligible=True,
                            ),
                            m.LaunchSpec("FT_BASE", 64),
                        )

    def test_runtime_core_count_scales_the_common_boundary(self):
        m = self.mod
        for cores, first_hoist in ((1, 1), (39, 289), (40, 289), (41, 321), (48, 353), (64, 481), (80, 609)):
            for rows in {max(1, first_hoist - 1), first_hoist, first_hoist + 1}:
                with self.subTest(cores=cores, rows=rows):
                    expected = (
                        m.LaunchSpec("FT_PERSIST_HOIST", 32) if rows >= first_hoist else m.LaunchSpec("FT_BASE", 16)
                    )
                    self.assertEqual(
                        m._select_layernorm_launch(
                            rows, 128, 1, cores, ub_bytes=196608, base_eligible=True, hoist_eligible=True
                        ),
                        expected,
                    )
        # Different BM candidates use the same workload rule at P48.
        for width, before, at, base, hoist in ((512, 88, 89, 16, 8), (1024, 44, 45, 8, 4)):
            for rows, impl, bm in ((before, "FT_BASE", base), (at, "FT_PERSIST_HOIST", hoist)):
                self.assertEqual(
                    m._select_layernorm_launch(
                        rows, width, 1, 48, ub_bytes=196608, base_eligible=True, hoist_eligible=True
                    ),
                    m.LaunchSpec(impl, bm),
                )

    def test_adaptive_bms_and_each_shared_cutpoint(self):
        m = self.mod
        for width, base, hoist in (
            (129, 16, 16),
            (256, 16, 16),
            (257, 16, 8),
            (512, 16, 8),
            (513, 8, 4),
            (1024, 8, 4),
            (1025, 4, 2),
            (2048, 4, 2),
            (2049, 2, 1),
            (4096, 2, 1),
            (4097, 1, None),
            (8192, 1, None),
        ):
            boundary = 9 * hoist + 1 if hoist is not None else None
            for rows in (1, 9, 10, 18, 19, 36, 37, 72, 73, 144, 145, 20449):
                expected = (
                    m.LaunchSpec("FT_PERSIST_HOIST", hoist)
                    if boundary is not None and rows >= boundary
                    else m.LaunchSpec("FT_BASE", base)
                )
                with self.subTest(width=width, rows=rows):
                    self.assertEqual(self.select(rows, width), expected)

    def test_all_qualified_flags_match_frozen_element_budget_oracle(self):
        m = self.mod
        # An independent resource oracle frozen before the byte model: tile area
        # budgets 8192/4096, plus caps16/32. Exercise FP16/BF16 and FP32 separately.
        for size in (2, 4):
            for gate in (False, True):
                for bias in (False, True):
                    for post in (False, True):
                        for bn in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
                            for hoist, cap, area in ((False, 16, 8192), (True, 32, 4096)):
                                if hoist and bn > 128:
                                    continue
                                bound = min(cap, area // bn)
                                expected = 1 << (bound.bit_length() - 1)
                                with self.subTest(size=size, gate=gate, bias=bias, post=post, bn=bn, hoist=hoist):
                                    self.assertEqual(
                                        m._select_block_m(bn, size, gate, bias, post, hoist=hoist), expected
                                    )

    def test_fp32_pre_gate_does_not_double_count_conversion_buffers(self):
        m = self.mod
        for bias, kib in ((False, 138), (True, 140)):
            self.assertEqual(m._estimate_ub_bytes(16, 512, 4, True, bias, False, hoist=False), kib * 1024)
            self.assertEqual(
                self.select(639, 512, element_size=4, has_bias=bias, norm_before_gate=False),
                m.LaunchSpec("FT_PERSIST_HOIST", 8),
            )

    def test_known_resource_negatives_and_no_bm1_clamp(self):
        m = self.mod
        for bm, bn, post, hoist in (
            (64, 256, True, False),
            (64, 256, False, False),
            (16, 1024, False, False),
            (32, 256, True, True),
            (1, 8192, True, True),
        ):
            self.assertGreater(m._estimate_ub_bytes(bm, bn, 2, True, False, post, hoist=hoist), 196608)
        self.assertIsNone(m._select_block_m(8192, 2, True, False, True, hoist=True))
        self.assertIsNone(m._select_block_m(65536, 2, True, False, True, hoist=False))

    def test_wide_candidates_follow_model_without_bn8192_exception(self):
        m = self.mod
        for width in (513, 1025, 2049):
            bm = {513: 4, 1025: 2, 2049: 1}[width]
            self.assertEqual(self.select(639, width), m.LaunchSpec("FT_PERSIST_HOIST", bm))
        self.assertEqual(self.select(639, 8193), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, base_eligible=False), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, element_size=8), m.LaunchSpec("FT_BASE", 64))
        # Both precisions admit the light no-gate/no-bias mode. The shared
        # quarter-wave cutoff chooses BASE at M9 and HOIST at M10 for P40.
        for size in (2, 4):
            self.assertEqual(m._select_block_m(8192, size, False, False, True, hoist=True), 1)
            self.assertEqual(self.select(9, 8192, element_size=size, has_gate=False), m.LaunchSpec("FT_BASE", 1))
            self.assertEqual(
                self.select(10, 8192, element_size=size, has_gate=False), m.LaunchSpec("FT_PERSIST_HOIST", 1)
            )
            for hoist in (False, True):
                self.assertIsNone(m._select_block_m(16384, size, False, False, True, hoist=hoist))
        # No fitting BASE candidate retains the upstream fallback, not a BM1 clamp.
        self.assertIsNone(m._select_block_m(8192, 2, True, True, False, hoist=False))
        self.assertEqual(self.select(639, 8192, has_bias=True, norm_before_gate=False), m.LaunchSpec("FT_BASE", 64))

    def test_expanded_modes_share_resource_and_workload_selection(self):
        m = self.mod
        for width, before, at, base, hoist in ((192, 144, 145, 16, 16), (384, 72, 73, 16, 8)):
            for rows, impl, bm in ((before, "FT_BASE", base), (at, "FT_PERSIST_HOIST", hoist)):
                self.assertEqual(
                    self.select(rows, width, has_bias=True, norm_before_gate=False), m.LaunchSpec(impl, bm)
                )
        for rows, impl, bm in ((36, "FT_BASE", 8), (37, "FT_PERSIST_HOIST", 4)):
            self.assertEqual(
                self.select(rows, 1024, norm_before_gate=False),
                m.LaunchSpec(impl, bm),
            )
        self.assertEqual(self.select(639, 512, has_gate=False, has_bias=True), m.LaunchSpec("FT_PERSIST_HOIST", 8))
        self.assertEqual(self.select(639, 512, hoist_eligible=False), m.LaunchSpec("FT_BASE", 16))

    def test_base_and_hoist_qualification_are_independent(self):
        m = self.mod
        self.assertEqual(self.select(639, hoist_eligible=False), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(639, base_eligible=False), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639), m.LaunchSpec("FT_PERSIST_HOIST", 32))

    def test_real_row_strides_and_each_candidates_padded_lanes(self):
        m = self.mod
        # BASE16's padded last row303 fits; HOIST32's319 does not. Reject only
        # HOIST, proving that qualification uses each candidate's own BM.
        stride = ((1 << 31) - 1 - 127) // 319 + 1
        self.assertEqual(self.select(289, row_strides=(128, stride, 128)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(289, row_strides=(128, 128, stride)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(289, row_strides=(stride, 128, 128)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(1, row_strides=(1 << 30, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, row_strides=(-1, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, has_gate=False, row_strides=(128, 128)), m.LaunchSpec("FT_PERSIST_HOIST", 32))
        with self.assertRaises(m.DispatchConfigError):
            self.select(639, has_gate=False, row_strides=(128, 128, 0))

    def test_i32_statistics_weights_and_wide_limit(self):
        m = self.mod
        for rows, expected in ((262144, 1), (262145, 64)):
            self.assertEqual(self.select(rows, 8192), m.LaunchSpec("FT_BASE", expected))
        self.assertFalse(m._offsets_fit((1 << 31) + 1, 128, 16, (0, 0)))
        self.assertFalse(m._offsets_fit(1, 1 << 32, 1, (0, 0)))

    def test_invalid_shape_and_resource_inputs_fail_closed(self):
        m = self.mod
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(m.DispatchConfigError):
                m._select_layernorm_launch(bad, 128, 1, 40)
        with self.assertRaisesRegex(m.DispatchConfigError, "ub_bytes"):
            self.select(65, ub_bytes=0)
        for bad in (0, -1, True, 1.5):
            with self.subTest(runtime_p=bad), self.assertRaisesRegex(m.DispatchConfigError, "runtime_p"):
                m._select_layernorm_launch(65, 128, 1, bad)


if __name__ == "__main__":
    unittest.main()
