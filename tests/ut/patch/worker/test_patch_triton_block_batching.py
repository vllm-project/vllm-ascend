# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend.device import get_hardware_profile
from vllm_ascend.device.hardware import AscendDeviceType

PATCH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_triton_block_batching.py"


class TestTritonBlockBatching(unittest.TestCase):
    def setUp(self):
        self.bind = Mock()
        self.prepare = Mock()
        self.backend = SimpleNamespace(
            _bind_small_grid_launch=self.bind,
            _prepare_launch=self.prepare,
            _baseline_options=Mock(return_value={"num_warps": 8}),
        )

    def install(self, device=AscendDeviceType.A2):
        ascend = SimpleNamespace(block_batching=self.backend)
        with (
            patch.dict(sys.modules, {"triton.backends.ascend": ascend}),
            patch("vllm_ascend.device.get_current_hardware_profile", return_value=get_hardware_profile(device)),
        ):
            runpy.run_path(str(PATCH))

    def test_bound_dispatch(self):
        self.install()
        ordinary, fallback = Mock(), Mock()
        launch = self.backend._bind_small_grid_launch(ordinary, fallback, 1)
        for factor in (None, "auto", 1, 2, 4, 64):
            with self.subTest(factor=factor):
                options: dict[str, object] = {"num_warps": 8}
                if factor is not None:
                    options["block_batching_factor"] = factor
                if factor == "auto":
                    options["block_auto_contract"] = "stale"
                expected = ordinary if factor in (None, "auto", 1) else fallback
                result = launch((), options, (8064,), False, 0, 42)
                self.assertIs(result, expected.return_value)
                forwarded = {"num_warps": 8} if factor in (None, "auto") else options
                expected.assert_called_with((), forwarded, (8064,), False, 0, 42)
        self.assertEqual(self.backend._baseline_options.call_count, 2)

    def test_unbound_preserves_lazy_grid_and_kernel_arguments(self):
        self.install()
        grid = Mock(side_effect=AssertionError("evaluated grid during preparation"))
        fn = SimpleNamespace(arg_names=["x"])
        options = {"block_batching_factor": "auto", "block_auto_contract": "stale", "num_warps": 8}
        prepare = self.backend._prepare_launch
        self.assertEqual(prepare(fn, (), options, grid, True, 0, None), ({"num_warps": 8}, grid, None))
        self.prepare.assert_not_called()
        fn.arg_names.append("block_batching_factor")
        self.assertIs(prepare(fn, (), options, grid, True, 0, None), self.prepare.return_value)
        self.prepare.assert_called_once_with(fn, (), options, grid, True, 0, None, binding=None)

    def test_other_devices_and_incomplete_backends_keep_both_hooks(self):
        for device in AscendDeviceType:
            if device != AscendDeviceType.A2:
                self.install(device)
        del self.backend._baseline_options
        self.install()
        self.assertIs(self.backend._bind_small_grid_launch, self.bind)
        self.assertIs(self.backend._prepare_launch, self.prepare)
