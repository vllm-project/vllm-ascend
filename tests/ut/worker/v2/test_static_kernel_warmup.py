# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise graph warmup dispatch without importing accelerator libraries."""

from __future__ import annotations
import __future__

import ast
import unittest
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

ROOT = Path(__file__).resolve().parents[4]
MODES = SimpleNamespace(NONE="NONE", FULL="FULL", PIECEWISE="PIECEWISE")


def _load_graph_manager(release, config, prepare):
    class ReleaseGraphManager:
        def capture(self, factory, mode, rebuild_inputs):
            forward = factory("descriptor", warmup=True)
            forward(MODES.NONE)
            if rebuild_inputs:
                forward = factory("descriptor", warmup=False)
            # v0.34.0 also passes NONE inside the FULL graph capture context.
            forward(MODES.NONE if mode == MODES.FULL else mode)

    class MainGraphManager:
        base_warmups = 0

        def _warmup_for_capture(self, forward):
            self.base_warmups += 1
            forward(MODES.NONE)

        def capture(self, factory, mode, rebuild_inputs):
            forward = factory("descriptor")
            self._warmup_for_capture(forward)
            if rebuild_inputs:
                forward = factory("descriptor")
            forward(mode)

    base_manager: type[ReleaseGraphManager] | type[MainGraphManager] = (
        ReleaseGraphManager if release else MainGraphManager
    )
    original_capture = base_manager.capture
    namespace: dict[str, Any] = {
        "vllm_version_is": lambda version: release,
        "get_ascend_config": lambda: SimpleNamespace(ascend_compilation_config=config),
        "prepare_static_kernels": prepare,
        "logger": Mock(),
        "cast": cast,
        "wraps": wraps,
        "CUDAGraphMode": MODES,
        "CudaGraphManager": base_manager,
    }
    source = ROOT / "vllm_ascend/worker/v2/aclgraph_utils.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    mixin = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendGraphManagerMixin"
    )
    module = ast.Module(body=[mixin], type_ignores=[])
    exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)

    source = ROOT / "vllm_ascend/patch/worker/patch_v2_static_kernel.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    # Include the real version-guarded registration as well as the wrapper.
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "_wrap_capture") or isinstance(node, ast.If)
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)

    graph_manager = type("GraphManager", (namespace["AscendGraphManagerMixin"], base_manager), {})
    assert (base_manager.capture is original_capture) is not release
    return graph_manager, base_manager


class TestStaticKernelWarmup(unittest.TestCase):
    def test_main_and_release_capture_dispatch(self):
        for release in (False, True):
            for enabled, npugraph_ex in ((False, False), (True, False), (False, True), (True, True)):
                for mode, rebuild in ((MODES.FULL, True), (MODES.PIECEWISE, False), (MODES.PIECEWISE, True)):
                    with self.subTest(
                        release=release, static_kernel=enabled, npugraph_ex=npugraph_ex, mode=mode, rebuild=rebuild
                    ):
                        self._assert_capture_dispatch(release, enabled, npugraph_ex, mode, rebuild)

    def _assert_capture_dispatch(self, release, enabled, npugraph_ex, mode, rebuild):
        config = SimpleNamespace(enable_static_kernel=enabled, enable_npugraph_ex=npugraph_ex)
        prepare = Mock(side_effect=lambda forward, config: forward(MODES.NONE))
        manager_cls, _ = _load_graph_manager(release, config, prepare)
        manager = manager_cls()
        forwards = []

        def make_forward():
            forward = Mock()
            forwards.append(forward)
            return forward

        def create_release_forward(desc, warmup):
            self.assertEqual(warmup, not forwards)
            return make_forward()

        def create_main_forward(desc):
            return make_forward()

        factory = Mock(side_effect=create_release_forward if release else create_main_forward)
        manager.capture(factory, mode, rebuild)
        if release:
            expected_factory_calls = [call("descriptor", warmup=True)]
            if rebuild:
                expected_factory_calls.append(call("descriptor", warmup=False))
        else:
            expected_factory_calls = [call("descriptor")] * (2 if rebuild else 1)
        self.assertEqual(factory.call_args_list, expected_factory_calls)
        capture_mode = MODES.NONE if release and mode == MODES.FULL else mode
        expected_calls = (
            [[call(MODES.NONE)], [call(capture_mode)]] if rebuild else [[call(MODES.NONE), call(capture_mode)]]
        )
        self.assertEqual([forward.call_args_list for forward in forwards], expected_calls)
        self.assertEqual(prepare.call_count, int(enabled and not npugraph_ex))
        if enabled and not npugraph_ex:
            prepare.assert_called_once_with(forwards[0], config)
        if release:
            self.assertFalse(hasattr(manager, "_warmup_for_capture"))
        else:
            self.assertEqual(manager.base_warmups, int(not enabled or npugraph_ex))

    def test_non_ascend_manager_keeps_ordinary_warmup(self):
        for release in (False, True):
            with self.subTest(release=release):
                config = SimpleNamespace(enable_static_kernel=True, enable_npugraph_ex=False)
                prepare = Mock()
                _, base_cls = _load_graph_manager(release, config, prepare)
                manager = base_cls()
                forward = Mock()
                factory = Mock(return_value=forward)
                manager.capture(factory, MODES.FULL, True)
                capture_mode = MODES.NONE if release else MODES.FULL
                self.assertEqual(forward.call_args_list, [call(MODES.NONE), call(capture_mode)])
                prepare.assert_not_called()

    def test_static_kernel_failure_stops_capture(self):
        for release in (False, True):
            with self.subTest(release=release):
                config = SimpleNamespace(enable_static_kernel=True, enable_npugraph_ex=False)
                prepare = Mock(side_effect=RuntimeError("static kernel preparation failed"))
                manager_cls, _ = _load_graph_manager(release, config, prepare)
                forward = Mock()
                factory = Mock(return_value=forward)
                with self.assertRaisesRegex(RuntimeError, "static kernel preparation failed"):
                    manager_cls().capture(factory, MODES.FULL, True)
                factory.assert_called_once()
                prepare.assert_called_once()
                forward.assert_not_called()


if __name__ == "__main__":
    unittest.main()
