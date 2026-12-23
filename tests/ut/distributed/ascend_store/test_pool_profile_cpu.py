"""CPU checks for shared pool profiles and production capability decisions."""

from __future__ import annotations

import ast
import importlib.util
import logging
import queue
import sys
import threading
import time
import types
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

_STORE = Path(__file__).resolve().parents[4] / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"
_PACKAGE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"


def _definitions(path, names, namespace, class_name=None):
    tree = ast.parse((_STORE / path).read_text(encoding="utf-8"))
    body = tree.body
    if class_name is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    module = ast.parse("from __future__ import annotations")
    module.body.extend(node for node in body if isinstance(node, ast.FunctionDef) and node.name in names)
    exec(compile(module, str(_STORE / path), "exec"), namespace)


class TestKVPoolProfileCPU(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        for index in range(1, len(_PACKAGE.split(".")) + 1):
            name = ".".join(_PACKAGE.split(".")[:index])
            package = types.ModuleType(name)
            package.__path__ = (
                [str(_STORE.parents[len(_PACKAGE.split(".")) - index - 1])] if name != _PACKAGE else [str(_STORE)]
            )
            sys.modules[name] = package
        self.classes: dict[str, type] = {}
        for filename, name in (
            ("base", "Backend"),
            ("mooncake_backend", "MooncakeBackend"),
            ("memcache_backend", "MemcacheBackend"),
            ("yuanrong_backend", "YuanrongBackend"),
        ):
            namespace: dict[str, Any] = {}
            if self.classes:
                namespace["Backend"] = self.classes["Backend"]
            original = next(
                node
                for node in ast.parse((_STORE / "backend" / (filename + ".py")).read_text(encoding="utf-8")).body
                if isinstance(node, ast.ClassDef) and node.name == name
            )
            body: list[ast.stmt] = [node for node in original.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
            definition = ast.parse(f"class {name}: pass").body[0]
            assert isinstance(definition, ast.ClassDef)
            definition.bases = [ast.Name(id="Backend", ctx=ast.Load())] if self.classes else []
            definition.body = body
            module = ast.parse("from __future__ import annotations")
            module.body.append(definition)
            exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
            self.classes[name] = namespace[name]
            backend = types.ModuleType(_PACKAGE + ".backend." + filename)
            setattr(backend, name, namespace[name])
            sys.modules[backend.__name__] = backend
        self.registry = self._import("backend", "backend/__init__.py", package=True)
        self.profile_module = self._import("profile", "profile.py")
        self.Profile = self.profile_module.KVPoolProfile

    def _import(self, name, path, package=False):
        spec = importlib.util.spec_from_file_location(
            _PACKAGE + "." + name,
            _STORE / path,
            submodule_search_locations=[str((_STORE / path).parent)] if package else None,
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_bulk_mode_preserves_backend_layerwise_capabilities(self):
        for name, plane in (("mooncake", "block_key"), ("memcache", "gva"), ("yuanrong", None)):
            with self.subTest(backend=name):
                profile = self.Profile.from_config({"backend": name}, False)
                self.assertFalse(profile.use_layerwise)
                self.assertEqual(profile.plane_kind, plane)
                self.assertEqual(profile.supports_block_key_layerwise, plane == "block_key")
                self.assertEqual(profile.supports_gva_layerwise, plane == "gva")
                self.assertFalse(profile.use_layerwise_transfer)
                self.assertFalse(profile.use_block_key_layerwise)

    def test_layerwise_modes_and_invalid_backends(self):
        for name, mode in (("mooncake", "block_key"), ("MEMCACHE", "gva")):
            with self.subTest(backend=name):
                profile = self.Profile.from_config({"backend": name}, True)
                self.assertTrue(profile.use_layerwise)
                self.assertEqual(profile.use_block_key_layerwise, mode == "block_key")
                self.assertEqual(profile.use_layerwise_transfer, mode == "gva")
        for name in ("unknown", "yuanrong", " mooncake "):
            with self.subTest(backend=name), self.assertRaises(ValueError):
                self.Profile.from_config({"backend": name}, True)

    def test_profile_is_frozen(self):
        profile = self.Profile.from_config({"backend": "memcache"}, False)
        with self.assertRaises(FrozenInstanceError):
            profile.use_layerwise = True

    def test_profile_resolution_does_not_construct_clients(self):
        for name in ("MooncakeBackend", "MemcacheBackend", "YuanrongBackend"):
            with patch.object(self.classes[name], "__init__", return_value=None) as initialize:
                self.Profile.from_config({"backend": name.removesuffix("Backend").lower()}, False)
                initialize.assert_not_called()

    def test_factories_forward_profiles_for_both_modes_without_resolving_again(self):
        for function, bulk, layerwise in (
            ("create_kv_pool_worker", "KVPoolWorker", "LayerwiseKVPoolWorker"),
            ("create_kv_pool_scheduler", "KVPoolScheduler", "LayerwiseKVPoolScheduler"),
        ):
            for enabled, backend in ((False, "yuanrong"), (True, "memcache")):
                with self.subTest(factory=function, layerwise=enabled):
                    namespace = {bulk: Mock(), layerwise: Mock()}
                    _definitions("ascend_store_connector.py", {function}, namespace)
                    profile = self.Profile.from_config({"backend": backend}, enabled)
                    config = types.SimpleNamespace(
                        kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config={"backend": backend})
                    )
                    with patch.object(self.profile_module, "resolve_backend") as resolve:
                        namespace[function](config, profile, "cache")
                    resolve.assert_not_called()
                    namespace[layerwise if enabled else bulk].assert_called_once_with(config, profile, "cache")
                    namespace[bulk if enabled else layerwise].assert_not_called()

    def test_shared_pool_factories_use_bulk_clients(self):
        for function, bulk, layerwise in (
            ("create_kv_pool_worker", "KVPoolWorker", "LayerwiseKVPoolWorker"),
            ("create_kv_pool_scheduler", "KVPoolScheduler", "LayerwiseKVPoolScheduler"),
        ):
            with self.subTest(factory=function):
                namespace = {bulk: Mock(), layerwise: Mock()}
                _definitions("ascend_store_connector.py", {function}, namespace)
                extra = {"backend": "mooncake", "store_tp_size": 2, "use_layerwise": True}
                config = types.SimpleNamespace(
                    kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config=extra)
                )
                profile = self.Profile.from_config(extra, False)
                namespace[function](config, profile, "cache")
                namespace[bulk].assert_called_once_with(config, profile, "cache")
                namespace[layerwise].assert_not_called()

    def test_plane_factory_uses_profile_without_legacy_worker_attributes(self):
        namespace = {"BlockKeyDataPlane": Mock(), "GvaDataPlane": Mock()}
        _definitions("layerwise/planes/__init__.py", {"make_data_plane"}, namespace)
        for backend, selected in (("mooncake", "BlockKeyDataPlane"), ("memcache", "GvaDataPlane")):
            with self.subTest(backend=backend):
                worker = types.SimpleNamespace(_pool_profile=self.Profile.from_config({"backend": backend}, True))
                plane = namespace["make_data_plane"](worker)
                self.assertIs(plane, namespace[selected].return_value)
                namespace[selected].assert_called_once_with(worker)
        worker = types.SimpleNamespace(_pool_profile=self.Profile.from_config({"backend": "yuanrong"}, False))
        with self.assertRaisesRegex(ValueError, "not supported"):
            namespace["make_data_plane"](worker)

    def test_fence_reads_profile_and_keeps_queue_order_and_backlog(self):
        namespace: dict[str, Any] = {}
        _definitions("layerwise/pool_worker.py", {"_drain_attention_transfers"}, namespace, "LayerwiseKVPoolWorker")
        trace = Mock()
        trace.policy.return_value = True
        trace.backlog.return_value = 1
        backend_class = type(
            "FenceBackend",
            (),
            {"fence_drains_recv": staticmethod(trace.policy), "send_fence_backlog": staticmethod(trace.backlog)},
        )
        sends: queue.Queue[str] = queue.Queue()
        sends.put("inflight")
        worker = types.SimpleNamespace(
            _pool_profile=self.Profile(True, "mooncake", backend_class, "block_key"),
            kv_send_thread=types.SimpleNamespace(request_queue=sends, raise_if_failed=trace.send_finished),
            kv_recv_thread=types.SimpleNamespace(request_queue=queue.Queue(), raise_if_failed=trace.recv_finished),
            _check_hybrid_load_errors=trace.errors,
        )
        namespace["_drain_attention_transfers"](worker)
        self.assertEqual(
            trace.mock_calls,
            [call.policy(), call.recv_finished(), call.backlog(), call.send_finished(), call.errors()],
        )
        self.assertEqual(sends.unfinished_tasks, 1)
        sends.task_done()
        trace.reset_mock()
        namespace["_drain_attention_transfers"](worker, full=True)
        self.assertEqual(trace.mock_calls, [call.recv_finished(), call.send_finished(), call.errors()])

    def test_thread_start_keeps_backend_specific_sdk_checks(self):
        namespace: dict[str, Any] = {}
        _definitions("layerwise/pool_worker.py", {"_start_kv_transfer_threads"}, namespace, "LayerwiseKVPoolWorker")
        for backend, enabled, calls in (
            ("mooncake", True, [call.validate_layerwise_support()]),
            ("memcache", True, [call.ensure_initialized()]),
            ("mooncake", False, []),
            ("memcache", False, []),
            ("yuanrong", False, []),
        ):
            with self.subTest(backend=backend, layerwise=enabled):
                store = Mock()
                worker = types.SimpleNamespace(
                    _pool_profile=self.Profile.from_config({"backend": backend}, enabled),
                    m_store=store,
                    num_layers=1,
                    layer_load_tasks=[[]],
                    layer_save_tasks=[[]],
                    _transfer_threads_started=True,
                )
                namespace["_start_kv_transfer_threads"](worker)
                self.assertEqual(store.mock_calls, calls)

    def test_waiter_gate_uses_profile_without_copied_flags(self):
        namespace: dict[str, Any] = {"KVCacheStoreLayerRecvingThread": type("Receiver", (), {})}
        _definitions(
            "layerwise/pool_worker.py", {"set_external_slot_release_waiter"}, namespace, "LayerwiseKVPoolWorker"
        )
        worker = types.SimpleNamespace(
            _pool_profile=self.Profile.from_config({"backend": "memcache"}, False),
            layerwise_offload=False,
            external_slot_release_waiter=None,
            kv_recv_thread=None,
        )
        waiter = Mock()
        self.assertFalse(namespace["set_external_slot_release_waiter"](worker, waiter))
        self.assertIsNone(worker.external_slot_release_waiter)
        worker._pool_profile = self.Profile.from_config({"backend": "memcache"}, True)
        self.assertTrue(namespace["set_external_slot_release_waiter"](worker, waiter))
        self.assertIs(worker.external_slot_release_waiter, waiter)
        waiter.assert_not_called()

    def test_prepare_layerwise_step_checks_profile_before_draining(self):
        namespace: dict[str, Any] = {}
        _definitions("layerwise/pool_worker.py", {"prepare_layerwise_step"}, namespace, "LayerwiseKVPoolWorker")
        for backend in ("mooncake", "memcache"):
            with self.subTest(backend=backend):
                drain = Mock(side_effect=RuntimeError("save failed"))
                worker = types.SimpleNamespace(
                    _pool_profile=self.Profile.from_config({"backend": backend}, False),
                    wait_for_previous_save=drain,
                )
                with self.assertRaises(AssertionError):
                    namespace["prepare_layerwise_step"](worker, None)
                drain.assert_not_called()

                worker._pool_profile = self.Profile.from_config({"backend": backend}, True)
                with self.assertRaisesRegex(RuntimeError, "save failed"):
                    namespace["prepare_layerwise_step"](worker, None)
                drain.assert_called_once_with()

    def test_base_worker_installs_supplied_profile_before_initialization_hooks(self):
        namespace: dict[str, Any] = {
            "KVPoolProfile": self.Profile,
            "KVPPConfig": types.SimpleNamespace(from_vllm_config=lambda config: types.SimpleNamespace(size=1)),
            "threading": threading,
            "AscendStoreKVConnectorStats": Mock(),
        }
        _definitions("pool_worker.py", {"__init__"}, namespace, "BaseKVPoolWorker")
        for backend, enabled in (("yuanrong", False), ("memcache", False), ("mooncake", True)):
            with self.subTest(backend=backend, layerwise=enabled):
                extra = {"backend": backend}
                profile = self.Profile.from_config(extra, enabled)
                config = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(max_model_len=128),
                    parallel_config=types.SimpleNamespace(data_parallel_rank=0),
                    kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config=extra),
                    cache_config=types.SimpleNamespace(),
                )
                trace = Mock()
                worker = types.SimpleNamespace(
                    _init_parallelism_info=trace.parallel,
                    _init_kv_transfer_config=trace.config,
                    _collect_group_pp_ranks=Mock(return_value=[]),
                    _init_key_head_config=trace.keys,
                    _init_metadata=trace.metadata,
                    _init_backend=trace.backend,
                    _init_kv_events=trace.events,
                )

                def check_profile(*args, worker=worker, profile=profile):
                    self.assertIs(worker._pool_profile, profile)

                trace.config.side_effect = check_profile
                with patch.object(self.profile_module, "resolve_backend") as resolve:
                    namespace["__init__"](worker, config, profile, "cache")
                resolve.assert_not_called()
                self.assertEqual(
                    [operation[0] for operation in trace.mock_calls],
                    ["parallel", "config", "keys", "metadata", "backend", "events"],
                )
                trace.config.assert_called_once_with(config, extra, "cache")
                trace.backend.assert_called_once_with(config.parallel_config, extra)

    def test_backend_initialization_retains_lazy_flags_and_extra_config(self):
        namespace: dict[str, Any] = {"is_950": lambda: False, "_get_hdk_version": lambda: None}
        _definitions("pool_worker.py", {"_init_backend"}, namespace, "BaseKVPoolWorker")
        for enabled, backend in ((False, "yuanrong"), (False, "mooncake"), (True, "memcache")):
            for compressed in (False, True):
                with self.subTest(layerwise=enabled, backend=backend, compressed=compressed):
                    profile = self.Profile.from_config({"backend": backend}, enabled)
                    backend_class = Mock()
                    worker = types.SimpleNamespace(
                        _pool_profile=types.SimpleNamespace(backend_class=backend_class),
                        use_compress=compressed,
                        use_sparse=False,
                        hf_config=types.SimpleNamespace(architectures=[]),
                        vllm_config=types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="auto")),
                    )
                    extra = {"backend": backend}
                    with patch.object(self.profile_module, "resolve_backend") as resolve:
                        namespace["_init_backend"](worker, "parallel", extra)
                    resolve.assert_not_called()
                    backend_class.assert_called_once_with("parallel", lazy_init=compressed, extra_config=extra)
                    self.assertIs(worker.m_store, backend_class.return_value)
                    self.assertEqual(profile.use_layerwise, enabled)

    def test_gva_planner_query_preserves_whitespace_and_unknown_behavior(self):
        namespace = {
            "get_backend_class": self.registry.get_backend_class,
            "get_layerwise_ascend_store_config": lambda config: config,
        }
        _definitions("layerwise/cache_planner.py", {"get_layerwise_gva_config"}, namespace)
        for name, expected in ((" memcache ", True), ("mooncake", False), ("yuanrong", False), ("unknown", False)):
            with self.subTest(backend=name):
                config = {"backend": name}
                result = namespace["get_layerwise_gva_config"](config)
                self.assertIs(result, config if expected else None)
        self.assertIsNone(namespace["get_layerwise_gva_config"](None))

    def test_offload_planner_keeps_model_restrictions_and_delayed_validation(self):
        namespace = {
            "get_layerwise_offload_config": lambda config: config,
            "get_cache_reuse_policy": lambda config: types.SimpleNamespace(
                spec_reuse_rules={}, supported_backends=("memcache", "mooncake")
            ),
            "MambaSpec": type("MambaSpec", (), {}),
        }
        _definitions("layerwise/cache_planner.py", {"plan_layerwise_cache_reuse"}, namespace)
        for name, model, allowed in (
            (" memcache ", "deepseek_v4", True),
            ("mooncake", "glm5_next_text", True),
            ("mooncake", "glm_moe_dsa", True),
            ("mooncake", "deepseek_v4", True),
            ("mooncake", "qwen4_exp", True),
            ("yuanrong", "glm5_next_text", False),
            ("unknown", "glm5_next_text", False),
        ):
            with self.subTest(backend=name, model=model):
                layout = types.SimpleNamespace(has_layer_reuse=True, reused_cache_names=set())
                namespace["LayerwiseCachePlanner"] = Mock(
                    return_value=types.SimpleNamespace(build=Mock(return_value=layout), spec_by_entry={})
                )
                runtime = types.SimpleNamespace(
                    kv_transfer_config={"backend": name},
                    model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(model_type=model)),
                    cache_config=types.SimpleNamespace(num_gpu_blocks_override=None),
                )
                cache = types.SimpleNamespace(
                    kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
                    kv_cache_groups=[object()],
                    num_blocks=1,
                )
                if allowed:
                    self.assertIs(namespace["plan_layerwise_cache_reuse"](cache, runtime), layout)
                else:
                    with self.assertRaises(ValueError):
                        namespace["plan_layerwise_cache_reuse"](cache, runtime)
                layout.has_layer_reuse = False
                runtime.kv_transfer_config = Mock()
                self.assertIsNone(namespace["plan_layerwise_cache_reuse"](cache, runtime))
                runtime.kv_transfer_config.get.assert_not_called()

    def test_reset_is_limited_to_bulk_mooncake_scheduler(self):
        roles = types.SimpleNamespace(SCHEDULER="scheduler")
        namespace: dict[str, Any] = {"KVConnectorRole": roles, "logger": logging.getLogger(__name__)}
        _definitions("ascend_store_connector.py", {"reset_cache"}, namespace, "AscendStoreConnector")
        for name, enabled, expected in (
            ("mooncake", False, True),
            ("mooncake", True, False),
            ("memcache", False, None),
            ("memcache", True, None),
            ("yuanrong", False, None),
            ("unknown", False, None),
        ):
            with self.subTest(backend=name, layerwise=enabled):
                scheduler = types.SimpleNamespace(load_specs={"request": object()}, reset_store=Mock(return_value=True))
                cache_events = object()
                connector = types.SimpleNamespace(
                    role="scheduler",
                    _pool_profile=self.Profile.from_config({"backend": name}, enabled),
                    use_layerwise=enabled,
                    connector_scheduler=scheduler,
                    _kv_cache_events=cache_events,
                )
                if expected is False:
                    with self.assertLogs(__name__, level="ERROR"):
                        result = namespace["reset_cache"](connector)
                else:
                    result = namespace["reset_cache"](connector)
                self.assertIs(result, expected)
                self.assertEqual(scheduler.reset_store.call_count, int(expected is True))
                self.assertEqual(bool(scheduler.load_specs), expected is not True)
                self.assertIs(connector._kv_cache_events, None if expected is True else cache_events)
        self.assertIsNone(namespace["reset_cache"](types.SimpleNamespace(role="worker")))

    def test_bulk_get_failure_policy_uses_capability_instead_of_plane(self):
        record_failure = Mock(return_value=[5])
        namespace: dict[str, Any] = {
            "logger": logging.getLogger(__name__),
            "time": time,
            "record_failed_blocks": record_failure,
        }
        _definitions("pool_worker.py", {"_load_kv_tp_mismatch"}, namespace, "KVPoolWorker")
        for name in ("mooncake", "memcache", "yuanrong"):
            profile = self.Profile.from_config({"backend": name}, False)
            for result in (None, [], [0], [1]):
                with self.subTest(backend=name, result=result):
                    store = types.SimpleNamespace(
                        strict_get_results=profile.backend_class.strict_get_results, get=Mock(return_value=result)
                    )
                    worker = types.SimpleNamespace(
                        tp_rank=0,
                        m_store=store,
                        _build_tp_mismatch_keys_and_addrs=Mock(return_value=(["key"], [[100]], [[16]], [5])),
                        _wait_for_block_zeroing_before_get=Mock(),
                        _record_kv_connector_operation=Mock(),
                        _invalid_block_ids_lock=threading.Lock(),
                        _invalid_block_ids=set(),
                    )
                    record_failure.reset_mock()
                    returned = namespace["_load_kv_tp_mismatch"](worker, [b"hash"], [5], 16, 0)
                    rejected = name == "memcache" and result != [0]
                    self.assertIs(returned, False if rejected else None)
                    expected_invalid = not rejected and (result is None or result == [1])
                    self.assertEqual(worker._invalid_block_ids, {5} if expected_invalid else set())
                    self.assertEqual(record_failure.call_count, int(expected_invalid))
                    store.get.assert_called_once_with(["key"], [[100]], [[16]])
                    worker._wait_for_block_zeroing_before_get.assert_called_once_with()

    def test_synchronous_get_keeps_partial_hit_failure_condition(self):
        tree = ast.parse((_STORE / "pool_worker.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KVPoolWorker")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "start_load_kv")
        condition = next(
            node.test
            for node in ast.walk(method)
            if isinstance(node, ast.If) and "strict_get_results" in ast.unparse(node.test)
        )
        for name in ("mooncake", "memcache", "yuanrong"):
            for partial_hits in (False, True):
                for result in (None, [], [0], [1]):
                    worker = types.SimpleNamespace(
                        m_store=types.SimpleNamespace(
                            strict_get_results=self.Profile.from_config(
                                {"backend": name}, False
                            ).backend_class.strict_get_results
                        ),
                        enable_partial_hash_hits=partial_hits,
                    )
                    actual = eval(
                        compile(ast.Expression(condition), "bulk_get_condition", "eval"),
                        {"self": worker, "ret": result, "key_list_c": ["key"]},
                    )
                    self.assertEqual(actual, (name == "memcache" or partial_hits) and result != [0])

    def test_async_single_group_get_keeps_backend_failure_policy(self):
        namespace: dict[str, Any] = {"logger": Mock()}
        _definitions("kv_transfer.py", {"_handle_request"}, namespace, "KVCacheStoreRecvingThread")
        _definitions("kv_transfer.py", {"record_failed_blocks"}, namespace)
        request = types.SimpleNamespace(
            req_id="request",
            block_ids_by_group=[[5]],
            block_hashes=[b"hash"],
            kv_cache_group_ids=[0],
            load_spec=types.SimpleNamespace(token_len=16, vllm_cached_tokens=0, tail_key_boundaries=[]),
        )
        for backend in ("mooncake", "memcache", "yuanrong"):
            strict = self.Profile.from_config({"backend": backend}, False).backend_class.strict_get_results
            for result in (None, [], [0], [-1]):
                with self.subTest(backend=backend, result=result):
                    database = Mock()
                    database.project_group_ids.return_value = [0]
                    database.process_token_key_strings_with_block_ids.return_value = [(0, 16, "key", b"hash", 5)]
                    receiver = types.SimpleNamespace(
                        worker=None,
                        tp_rank=0,
                        host_memory_group_ids=frozenset(),
                        token_database=database,
                        m_store=types.SimpleNamespace(strict_get_results=strict, get=Mock(return_value=result)),
                        _get_block_size=Mock(return_value=16),
                        _skip_null_blocks=Mock(return_value=False),
                        _prepare_value=Mock(return_value=([100], [16], 5)),
                        _record_operation_cb=None,
                        _finish_failed_receives=Mock(),
                        _invalid_block_ids_lock=threading.Lock(),
                        _invalid_block_ids=set(),
                        set_finished_request=Mock(),
                        request_queue=Mock(),
                    )

                    namespace["_handle_request"](receiver, request)

                    if strict and result != [0]:
                        receiver._finish_failed_receives.assert_called_once_with([request])
                        receiver.set_finished_request.assert_not_called()
                    else:
                        receiver._finish_failed_receives.assert_not_called()
                        receiver.set_finished_request.assert_called_once_with("request")
                    self.assertEqual(
                        receiver._invalid_block_ids, {5} if not strict and result in (None, [-1]) else set()
                    )
                    receiver.m_store.get.assert_called_once_with(["key"], [[100]], [[16]])
                    receiver.request_queue.task_done.assert_called_once_with()

    def test_private_group_guards_keep_capability_separate_from_enabled_mode(self):
        for path, class_name, method_name in (
            ("layerwise/pool_worker.py", "LayerwiseKVPoolWorker", "_init_kv_transfer_config"),
            ("layerwise/pool_scheduler.py", "LayerwiseKVPoolScheduler", "__init__"),
        ):
            tree = ast.parse((_STORE / path).read_text(encoding="utf-8"))
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
            method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
            condition = next(
                node.test
                for node in ast.walk(method)
                if isinstance(node, ast.If) and "supports_gva_layerwise" in ast.unparse(node.test)
            )
            for backend, enabled in (
                ("memcache", False),
                ("mooncake", False),
                ("yuanrong", False),
                ("memcache", True),
                ("mooncake", True),
            ):
                with self.subTest(class_name=class_name, backend=backend, layerwise=enabled):
                    profile = self.Profile.from_config({"backend": backend}, enabled)
                    worker = types.SimpleNamespace(
                        _pool_profile=profile,
                        cacheable_group_ids=[0],
                        original_block_size=[16, 16],
                    )
                    actual = eval(
                        compile(ast.Expression(condition), "private_group_condition", "eval"),
                        {"self": worker, "cacheable_block_sizes": [16]},
                    )
                    expected = backend != "memcache" and not profile.use_block_key_layerwise
                    if class_name == "LayerwiseKVPoolScheduler":
                        expected = enabled and expected
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
