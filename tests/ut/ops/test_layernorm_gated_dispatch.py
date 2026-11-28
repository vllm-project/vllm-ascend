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

    def test_unknown_p_keeps_base64(self):
        self.assertEqual(
            self.mod._select_layernorm_launch(20449, 128, 1, None),
            self.mod.LaunchSpec("FT_BASE", 64),
        )

    def test_single_group_uses_integer_quarter_wave_boundary(self):
        m = self.mod
        for rows in (128, 288):
            with self.subTest(rows=rows):
                self.assertEqual(
                    m._select_layernorm_launch(rows, 128, 1, 40),
                    m.LaunchSpec("FT_BASE", 16),
                )
        for rows in (289, 290, 639, 640, 641, 20449, 65536):
            with self.subTest(rows=rows):
                self.assertEqual(
                    m._select_layernorm_launch(rows, 128, 1, 40),
                    m.LaunchSpec("FT_PERSIST_HOIST", 32),
                )

    def test_boundary_scales_with_runtime_vector_core_count(self):
        m = self.mod
        for rows, expected in (
            (352, m.LaunchSpec("FT_BASE", 16)),
            (353, m.LaunchSpec("FT_PERSIST_HOIST", 32)),
            (354, m.LaunchSpec("FT_PERSIST_HOIST", 32)),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(m._select_layernorm_launch(rows, 128, 1, 48), expected)

    def test_quarter_wave_boundary_uses_exact_integer_tiles(self):
        m = self.mod
        for runtime_p in (1, 3, 7, 39, 41):
            tiles_needed = (runtime_p + 3) // 4
            boundary = (tiles_needed - 1) * m.BM_HOIST + 1
            with self.subTest(runtime_p=runtime_p):
                self.assertEqual(
                    m._select_layernorm_launch(boundary, 128, 1, runtime_p),
                    m.LaunchSpec("FT_PERSIST_HOIST", 32),
                )
                if boundary > 1:
                    self.assertEqual(
                        m._select_layernorm_launch(boundary - 1, 128, 1, runtime_p),
                        m.LaunchSpec("FT_BASE", 16),
                    )

    def test_single_group_small_and_wide_n_routes(self):
        m = self.mod
        self.assertEqual(m._select_layernorm_launch(2048, 127, 1, 40), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 129, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 192, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 256, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 384, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 512, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(m._select_layernorm_launch(2048, 513, 1, 40, ub_bytes=196608), m.LaunchSpec("FT_BASE", 64))

    def test_grouped_inputs_keep_base64_across_width_and_resource_branches(self):
        m = self.mod
        for rows in (65, 65536):
            for width in (63, 127, 128, 129, 192, 512, 513):
                for groups in (2, 4):
                    for runtime_p, ub_bytes in ((None, None), (40, 196608), (48, 196607)):
                        with self.subTest(rows=rows, width=width, groups=groups, runtime_p=runtime_p):
                            self.assertEqual(
                                m._select_layernorm_launch(rows, width, groups, runtime_p, ub_bytes=ub_bytes),
                                m.LaunchSpec("FT_BASE", 64),
                            )

    def test_wide_base16_requires_qualified_ub_and_initialized_p(self):
        m = self.mod
        for ub_bytes in (None, 196607):
            with self.subTest(ub_bytes=ub_bytes):
                self.assertEqual(
                    m._select_layernorm_launch(65, 192, 1, 40, ub_bytes=ub_bytes),
                    m.LaunchSpec("FT_BASE", 64),
                )
        self.assertEqual(
            m._select_layernorm_launch(65, 192, 1, None, ub_bytes=196608),
            m.LaunchSpec("FT_BASE", 64),
        )

    def test_adaptive_bf16_tiles_share_the_quarter_wave_boundary(self):
        m = self.mod
        for width, base_bm, hoist_bm in (
            (129, 16, 16),
            (192, 16, 16),
            (256, 16, 16),
            (257, 16, 8),
            (512, 16, 8),
            (513, 4, 4),
            (1024, 4, 4),
            (1025, 4, 4),
            (2048, 4, 4),
            (2049, 2, 2),
            (4096, 2, 2),
            (4097, 1, None),
            (8192, 1, None),
        ):
            boundary = 9 * hoist_bm + 1 if hoist_bm is not None else 1
            cases = [(1, m.LaunchSpec("FT_BASE", base_bm))]
            if hoist_bm is not None:
                cases += [
                    (boundary - 1, m.LaunchSpec("FT_BASE", base_bm)),
                    (boundary, m.LaunchSpec("FT_PERSIST_HOIST", hoist_bm)),
                    (boundary + 1, m.LaunchSpec("FT_PERSIST_HOIST", hoist_bm)),
                ]
            else:
                cases += [(65, m.LaunchSpec("FT_BASE", base_bm)), (20449, m.LaunchSpec("FT_BASE", base_bm))]
            for rows, expected in cases:
                with self.subTest(rows=rows, width=width):
                    self.assertEqual(
                        m._select_layernorm_launch(rows, width, 1, 40, ub_bytes=196608, wide_rms_mode="bf16_post_gate"),
                        expected,
                    )

    def test_measured_short_shape_choices(self):
        m = self.mod
        # Left/right points from the B3 comparisons, including accepted tradeoffs.
        for width, rows, impl, bm in (
            (192, 144, "FT_BASE", 16),
            (192, 145, "FT_PERSIST_HOIST", 16),
            (512, 72, "FT_BASE", 16),
            (512, 73, "FT_PERSIST_HOIST", 8),
            (1024, 36, "FT_BASE", 4),
            (1024, 37, "FT_PERSIST_HOIST", 4),
            (2048, 36, "FT_BASE", 4),
            (2048, 37, "FT_PERSIST_HOIST", 4),
            (4096, 18, "FT_BASE", 2),
            (4096, 19, "FT_PERSIST_HOIST", 2),
        ):
            with self.subTest(width=width, rows=rows):
                self.assertEqual(
                    m._select_layernorm_launch(rows, width, 1, 40, ub_bytes=196608, wide_rms_mode="bf16_post_gate"),
                    m.LaunchSpec(impl, bm),
                )

    def test_adaptive_tiles_require_eligible_resources_and_width(self):
        m = self.mod
        for width, groups, cores, ub_bytes, mode in (
            (513, 2, 40, 196608, "bf16_post_gate"),
            (513, 1, 48, 196608, "bf16_post_gate"),
            (513, 1, 40, None, "bf16_post_gate"),
            (513, 1, 40, 196607, "bf16_post_gate"),
            (1025, 1, 40, 196608, "fp16_pre_gate"),
            (8193, 1, 40, 196608, "bf16_post_gate"),
        ):
            with self.subTest(width=width, groups=groups, cores=cores, ub_bytes=ub_bytes, mode=mode):
                self.assertEqual(
                    m._select_layernorm_launch(20441, width, groups, cores, ub_bytes=ub_bytes, wide_rms_mode=mode),
                    m.LaunchSpec("FT_BASE", 64),
                )
        for width, cores, mode in ((192, 48, "bf16_post_gate"), (192, 40, None), (192, 40, "fp16_pre_gate")):
            with self.subTest(width=width, cores=cores, mode=mode):
                self.assertEqual(
                    m._select_layernorm_launch(20449, width, 1, cores, ub_bytes=196608, wide_rms_mode=mode),
                    m.LaunchSpec("FT_BASE", 16),
                )
        self.assertEqual(
            m._select_layernorm_launch(20441, 1024, 1, 40, ub_bytes=196608, wide_rms_mode="fp16_pre_gate"),
            m.LaunchSpec("FT_BASE", 4),
        )

    def test_adaptive_offset_bound_includes_masked_tile_lanes(self):
        m = self.mod
        for width, last_safe_rows, expected in (
            (8192, 262144, m.LaunchSpec("FT_BASE", 1)),
            (1023, 2099200, m.LaunchSpec("FT_PERSIST_HOIST", 4)),
        ):
            for rows, spec in ((last_safe_rows, expected), (last_safe_rows + 1, m.LaunchSpec("FT_BASE", 64))):
                with self.subTest(width=width, rows=rows):
                    self.assertEqual(
                        m._select_layernorm_launch(rows, width, 1, 40, ub_bytes=196608, wide_rms_mode="bf16_post_gate"),
                        spec,
                    )

    def test_invalid_shape_and_resource_inputs_fail_closed(self):
        m = self.mod
        with self.assertRaises(m.DispatchConfigError):
            m._select_layernorm_launch(0, 128, 1, 40)
        with self.assertRaisesRegex(m.DispatchConfigError, "ub_bytes"):
            m._select_layernorm_launch(65, 192, 1, 40, ub_bytes=0)
        with self.assertRaisesRegex(m.DispatchConfigError, "runtime_p"):
            m._select_layernorm_launch(65, 128, 1, 0)


if __name__ == "__main__":
    unittest.main()
