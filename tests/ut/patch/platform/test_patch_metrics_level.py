# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the metrics-level HTTP route installation patch.

The EngineCore method install, the API router wrapper (including the
already-loaded routers module rebinding) and the worker-process skip path
are exercised against stub modules; no server is started.
"""

import sys
import types
import unittest
from unittest.mock import patch

from vllm_ascend.patch.platform import patch_metrics_level as pm


def _engine_module():
    engine_mod = types.ModuleType("vllm.v1.engine.core")

    class EngineCore:
        pass

    engine_mod.EngineCore = EngineCore
    return engine_mod, EngineCore


def _dist_module(*, worker_process):
    dist_mod = types.ModuleType("vllm_ascend.observability.runtime_config.dist")
    dist_mod._is_distributed_worker_process = lambda: worker_process
    return dist_mod


class TestInstallEngineMethod(unittest.TestCase):
    def test_installs_a_single_delegating_method(self):
        engine_mod, engine_core = _engine_module()
        with patch.dict(sys.modules, {"vllm.v1.engine.core": engine_mod}):
            pm._install_engine_method()
        installed = engine_core.set_metrics_level
        self.assertTrue(installed._ascend_metrics_level)

        # A second install must not replace the first function.
        with patch.dict(sys.modules, {"vllm.v1.engine.core": engine_mod}):
            pm._install_engine_method()
        self.assertIs(engine_core.set_metrics_level, installed)

        # The installed method delegates to the control helper and returns.
        core = object.__new__(engine_core)
        with patch(
            "vllm_ascend.observability.ms_metrics.control.apply_engine_metrics_level",
            return_value="debug",
        ) as apply:
            self.assertEqual(engine_core.set_metrics_level(core, "debug"), "debug")
        apply.assert_called_once_with(core, "debug")

    def test_existing_ascend_install_is_kept(self):
        engine_mod, engine_core = _engine_module()

        def preexisting(self, level):
            return "pre"

        preexisting._ascend_metrics_level = True
        engine_core.set_metrics_level = preexisting
        with patch.dict(sys.modules, {"vllm.v1.engine.core": engine_mod}):
            pm._install_engine_method()
        self.assertIs(engine_core.set_metrics_level, preexisting)


class TestInstallRouteHook(unittest.TestCase):
    def _install(self, *, worker_process=False, routers_loaded=None, foreign=False):
        events = []
        serve_mod = types.ModuleType("vllm.entrypoints.serve")

        def original(app):
            events.append(("original", app))

        serve_mod.register_vllm_serve_api_routers = original

        api_mod = types.ModuleType("vllm_ascend.observability.ms_metrics.api")
        api_mod.attach_router = lambda app: events.append(("attach", app))

        modules = {
            "vllm.entrypoints.serve": serve_mod,
            "vllm_ascend.observability.runtime_config.dist": _dist_module(worker_process=worker_process),
            "vllm_ascend.observability.ms_metrics.api": api_mod,
        }
        if routers_loaded is not None:
            routers_mod = types.ModuleType("vllm.entrypoints.launchers.api_server.routers")
            routers_mod.register_vllm_serve_api_routers = (
                object() if foreign else serve_mod.register_vllm_serve_api_routers
            )
            modules["vllm.entrypoints.launchers.api_server.routers"] = routers_mod
        with patch.dict(sys.modules, modules):
            pm._install_route_hook()
        return serve_mod, events

    def test_wrapper_delegates_to_original_then_attaches(self):
        serve_mod, events = self._install()
        wrapped = serve_mod.register_vllm_serve_api_routers
        self.assertIsNot(wrapped, None)
        self.assertTrue(wrapped._ascend_metrics_level)
        wrapped("app")
        self.assertEqual(events, [("original", "app"), ("attach", "app")])

    def test_routers_module_binding_is_replaced(self):
        serve_mod = types.ModuleType("vllm.entrypoints.serve")

        def original(app):
            pass

        serve_mod.register_vllm_serve_api_routers = original
        routers_mod = types.ModuleType("vllm.entrypoints.launchers.api_server.routers")
        routers_mod.register_vllm_serve_api_routers = original
        api_mod = types.ModuleType("vllm_ascend.observability.ms_metrics.api")
        api_mod.attach_router = lambda app: None
        modules = {
            "vllm.entrypoints.serve": serve_mod,
            "vllm_ascend.observability.runtime_config.dist": _dist_module(worker_process=False),
            "vllm_ascend.observability.ms_metrics.api": api_mod,
            "vllm.entrypoints.launchers.api_server.routers": routers_mod,
        }
        with patch.dict(sys.modules, modules):
            pm._install_route_hook()
        # The already-loaded routers module kept the original binding at
        # import time; the patch rewrites it to the same wrapper.
        self.assertIs(routers_mod.register_vllm_serve_api_routers, serve_mod.register_vllm_serve_api_routers)
        self.assertIsNot(routers_mod.register_vllm_serve_api_routers, original)

    def test_foreign_routers_binding_is_untouched(self):
        self._install(routers_loaded=True, foreign=True)
        # Probe again with a persistent module reference.
        serve_mod = types.ModuleType("vllm.entrypoints.serve")

        def original(app):
            pass

        serve_mod.register_vllm_serve_api_routers = original
        routers_mod = types.ModuleType("vllm.entrypoints.launchers.api_server.routers")
        routers_mod.register_vllm_serve_api_routers = object()
        api_mod = types.ModuleType("vllm_ascend.observability.ms_metrics.api")
        api_mod.attach_router = lambda app: None
        with patch.dict(
            sys.modules,
            {
                "vllm.entrypoints.serve": serve_mod,
                "vllm_ascend.observability.runtime_config.dist": _dist_module(worker_process=False),
                "vllm_ascend.observability.ms_metrics.api": api_mod,
                "vllm.entrypoints.launchers.api_server.routers": routers_mod,
            },
        ):
            pm._install_route_hook()
        # The loaded module binds a different object: it must not be rewritten.
        self.assertIsNot(routers_mod.register_vllm_serve_api_routers, serve_mod.register_vllm_serve_api_routers)
        self.assertFalse(routers_mod.register_vllm_serve_api_routers is serve_mod.register_vllm_serve_api_routers)

    def test_worker_process_skips_the_api_install(self):
        serve_mod = types.ModuleType("vllm.entrypoints.serve")

        def original(app):
            pass

        serve_mod.register_vllm_serve_api_routers = original
        api_mod = types.ModuleType("vllm_ascend.observability.ms_metrics.api")
        with patch.dict(
            sys.modules,
            {
                "vllm.entrypoints.serve": serve_mod,
                "vllm_ascend.observability.runtime_config.dist": _dist_module(worker_process=True),
                "vllm_ascend.observability.ms_metrics.api": api_mod,
            },
        ):
            pm._install_route_hook()
        self.assertIs(serve_mod.register_vllm_serve_api_routers, original)

    def test_second_install_does_not_double_wrap(self):
        serve_mod = types.ModuleType("vllm.entrypoints.serve")

        def original(app):
            pass

        serve_mod.register_vllm_serve_api_routers = original
        api_mod = types.ModuleType("vllm_ascend.observability.ms_metrics.api")
        api_mod.attach_router = lambda app: None
        modules = {
            "vllm.entrypoints.serve": serve_mod,
            "vllm_ascend.observability.runtime_config.dist": _dist_module(worker_process=False),
            "vllm_ascend.observability.ms_metrics.api": api_mod,
        }
        with patch.dict(sys.modules, modules):
            pm._install_route_hook()
            wrapped = serve_mod.register_vllm_serve_api_routers
            # The marker short-circuits: the original binding is still in place.
            self.assertIsNotNone(wrapped)
            with patch.object(serve_mod, "register_vllm_serve_api_routers", wrapped):
                pm._install_route_hook()
        self.assertIs(serve_mod.register_vllm_serve_api_routers, wrapped)


class TestApplyPatchIdempotency(unittest.TestCase):
    def test_apply_patch_flags_single_execution(self):
        # The import already ran the patch; further calls are no-ops.
        self.assertTrue(pm._PATCHED)
        pm._apply_patch()
        self.assertTrue(pm._PATCHED)


if __name__ == "__main__":
    unittest.main()