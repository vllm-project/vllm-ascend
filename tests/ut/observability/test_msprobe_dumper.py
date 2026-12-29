# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the msprobe dump lifecycle (no msprobe / NPU required)."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, mock_open, patch

from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.observability.msprobe_dumper import MsProbeDumper

DUMP_CONFIG = "/tmp/msprobe_dump_config.json"


class _FakeMsprobePytorch(ModuleType):
    """Stand-in for ``msprobe.pytorch``: a real module object with the dumper names."""

    def __init__(self, precision, aclgraph):
        super().__init__("msprobe.pytorch")
        self.PrecisionDebugger = precision
        if aclgraph is not None:
            self.AclGraphDumper = aclgraph


class _BrokenMsprobePytorch(ModuleType):
    """Stand-in for an ``msprobe.pytorch`` whose import-time machinery raises."""

    def __getattr__(self, name):
        raise RuntimeError("CANN not initialized")


class _FakeMsprobe(ModuleType):
    """Stand-in for the ``msprobe`` package that exports ``pytorch``."""

    def __init__(self, pytorch):
        super().__init__("msprobe")
        self.pytorch = pytorch


def _fake_msprobe(*, with_aclgraph=True):
    """Build the fake ``msprobe`` package. Returns ``(modules, precision, aclgraph)``.

    The two dumpers are separate mocks so a test can tell which one was built.
    ``with_aclgraph=False`` reproduces an msprobe build without the aclgraph
    dump extension, where importing ``AclGraphDumper`` raises.
    """
    precision, aclgraph = Mock(), Mock()
    pytorch = _FakeMsprobePytorch(precision, aclgraph if with_aclgraph else None)
    return {"msprobe": _FakeMsprobe(pytorch), "msprobe.pytorch": pytorch}, precision, aclgraph


def _config(dump_config_path=None):
    return SimpleNamespace(dump_config_path=dump_config_path)


class TestMsProbeDumperBind(unittest.TestCase):
    def setUp(self):
        reader = patch("vllm_ascend.observability.msprobe_dumper.open", mock_open(read_data="{}"))
        self.open = reader.start()
        self.addCleanup(reader.stop)

    def test_startup_from_dump_config(self):
        modules, precision, _ = _fake_msprobe()
        self.open.return_value.read.return_value = '{"dump_startup": true}'
        with patch.dict(sys.modules, modules):
            dumper = MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.NONE)
        dumper.start("model", is_profile=True)
        precision.return_value.start.assert_called_once_with("model")
        precision.assert_called_once_with(DUMP_CONFIG)
        for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "enforce-eager"):
                MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=mode)

    def test_startup_rejects_non_boolean(self):
        self.open.return_value.read.return_value = '{"dump_startup": "false"}'
        with self.assertRaisesRegex(ValueError, "boolean"):
            MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.NONE)

    def test_returns_none_without_dump_config(self):
        # Disabled dumping must not touch msprobe at all.
        with patch.dict(sys.modules, {"msprobe": None}):
            self.assertIsNone(MsProbeDumper.bind(_config(), cudagraph_mode=CUDAGraphMode.NONE))

    def test_selects_dumper_by_cudagraph_mode(self):
        for mode, expect_aclgraph in (
            (CUDAGraphMode.NONE, False),
            (CUDAGraphMode.PIECEWISE, True),
            (CUDAGraphMode.FULL, True),
        ):
            with self.subTest(mode=mode):
                modules, precision, aclgraph = _fake_msprobe()
                with patch.dict(sys.modules, modules):
                    dumper = MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=mode)
                dumper.start("model", is_profile=True)
                self.assertFalse(dumper.started)
                chosen, skipped = (aclgraph, precision) if expect_aclgraph else (precision, aclgraph)
                chosen.assert_called_once_with(DUMP_CONFIG)
                skipped.assert_not_called()

    def test_raises_when_aclgraph_dumper_is_missing(self):
        # Must surface the "rebuild msprobe" hint, not a bare ImportError.
        modules, _, _ = _fake_msprobe(with_aclgraph=False)
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(RuntimeError, "aclgraph_dump"):
            MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.FULL)

    def test_propagates_msprobe_errors_that_are_not_import_failures(self):
        # Only a failed import means "rebuild msprobe"; anything msprobe raises
        # while loading a present AclGraphDumper is the real error and must not
        # be rewritten into that hint.
        pytorch = _BrokenMsprobePytorch("msprobe.pytorch")
        msprobe = _FakeMsprobe(pytorch)
        with (
            patch.dict(sys.modules, {"msprobe": msprobe, "msprobe.pytorch": pytorch}),
            self.assertRaisesRegex(RuntimeError, "CANN not initialized"),
        ):
            MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.FULL)

    def test_hint_distinguishes_missing_package_from_missing_extension(self):
        # Not installed at all: say "install", never "rebuild with aclgraph_dump".
        with patch.dict(sys.modules, {"msprobe": None}), self.assertRaises(RuntimeError) as ctx:
            MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.FULL)
        self.assertIn("not installed", str(ctx.exception))
        self.assertNotIn("rebuild", str(ctx.exception))

        # Installed without the aclgraph dump extension: say "rebuild".
        modules, _, _ = _fake_msprobe(with_aclgraph=False)
        with patch.dict(sys.modules, modules), self.assertRaises(RuntimeError) as ctx:
            MsProbeDumper.bind(_config(DUMP_CONFIG), cudagraph_mode=CUDAGraphMode.FULL)
        self.assertIn("aclgraph_dump", str(ctx.exception))
        self.assertNotIn("not installed", str(ctx.exception))


class TestMsProbeDumperWindow(unittest.TestCase):
    def test_start_opens_window_once_per_step(self):
        debugger = Mock(spec=["start", "step"])
        dumper = MsProbeDumper(debugger)

        dumper.start("model", scheduled_tokens={0: 4})
        dumper.start("model")

        debugger.start.assert_called_once_with("model", scheduled_tokens={0: 4})
        self.assertTrue(dumper.started)

    def test_finalize_closes_stop_capable_debugger(self):
        # PrecisionDebugger brackets every step with start()/stop().
        debugger = Mock()
        dumper = MsProbeDumper(debugger)
        dumper.start("model")

        dumper.finalize(dump=False)

        debugger.stop.assert_called_once_with()
        debugger.step.assert_called_once_with(dump=False)
        self.assertFalse(dumper.started)

    def test_finalize_keeps_graph_window_open(self):
        # AclGraphDumper has no stop(): the window stays open so capture/replay
        # stays instrumented, and a later start() must not re-open it.
        debugger = Mock(spec=["start", "step"])
        dumper = MsProbeDumper(debugger)

        dumper.start("model")
        dumper.start("model", is_profile=True)
        dumper.finalize(is_profile=True)
        dumper.start("model")
        dumper.finalize()

        debugger.start.assert_called_once_with("model")
        debugger.step.assert_called_once_with()
        self.assertTrue(dumper.started)

    def test_finalize_before_start_is_noop(self):
        # Dummy runs on a cudagraph-less runner never open a window.
        debugger = Mock(spec=["start", "step"])

        MsProbeDumper(debugger).finalize(dump=False)

        debugger.start.assert_not_called()
        debugger.step.assert_not_called()
