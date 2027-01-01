# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
import importlib.util
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np

_WAIT_SECONDS = 5


class TestGlobalTE(unittest.TestCase):
    def setUp(self):
        # Mooncake is optional; these unit tests only exercise singleton state.
        mooncake = ModuleType("mooncake")
        engine_module = ModuleType("mooncake.engine")
        engine_module.__dict__["TransferEngine"] = MagicMock()
        mooncake.__dict__["engine"] = engine_module
        modules = patch.dict("sys.modules", {"mooncake": mooncake, "mooncake.engine": engine_module})
        modules.start()
        self.addCleanup(modules.stop)

        # ascend_store tests replace the canonical module during collection.
        # Load the real source privately without changing their mocked module.
        source = Path(__file__).parents[5] / "vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py"
        spec = importlib.util.spec_from_file_location("_test_global_te", source)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.mte = module
        self.global_te_cls = module.GlobalTE

    def test_concurrent_getters_only_receive_initialized_engine(self):
        started = threading.Event()
        release = threading.Event()
        observed = threading.Event()
        engine = MagicMock()
        engine.ready = False

        def initialize(*args):
            started.set()
            if not release.wait(_WAIT_SECONDS):
                raise TimeoutError("initialization was not released")
            engine.ready = True
            return 0

        engine.initialize.side_effect = initialize
        global_te = self.global_te_cls()
        lock = threading.Lock()

        class ObservedLock:
            def __enter__(self):
                if started.is_set():
                    observed.set()
                lock.acquire()

            def __exit__(self, *args):
                lock.release()

        def second_getter():
            result = global_te.get_transfer_engine("localhost", None)
            was_ready = result.ready
            observed.set()
            return result, was_ready

        with (
            patch.object(global_te, "transfer_engine_lock", ObservedLock()),
            patch("mooncake.engine.TransferEngine", return_value=engine) as factory,
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(global_te.get_transfer_engine, "localhost", None)
                try:
                    self.assertTrue(started.wait(_WAIT_SECONDS))
                    second = pool.submit(second_getter)
                    self.assertTrue(observed.wait(_WAIT_SECONDS))
                finally:
                    release.set()
                self.assertIs(first.result(timeout=_WAIT_SECONDS), engine)
                returned_engine, was_ready = second.result(timeout=_WAIT_SECONDS)
            self.assertIs(returned_engine, engine)
            self.assertTrue(was_ready)
            factory.assert_called_once_with()
            engine.initialize.assert_called_once_with("localhost", "P2PHANDSHAKE", "ascend", "")

    def test_hbm_retry_replaces_registered_engine(self):
        old, new = MagicMock(), MagicMock()
        for engine in (old, new):
            engine.initialize.return_value = 0
            engine.register_memory.return_value = 0
        global_te = self.global_te_cls()
        with patch("mooncake.engine.TransferEngine", side_effect=[old, new]):
            self.assertIs(global_te.get_transfer_engine("localhost", None), old)
            global_te.register_buffer([4096], [512])
            old.unregister_memory.return_value = 0
            global_te.unregister_buffer()
            global_te.register_buffer([8192], [1024])
            self.assertEqual(global_te.release_engine_and_registrations(), [(4096, 512)])
            self.assertFalse(global_te._unregistered_ptrs)
            self.assertEqual(global_te.registered_buffers, [])
            self.assertIs(global_te.get_transfer_engine("localhost", None), new)
            global_te.register_buffer([4096], [512])
            new.register_memory.assert_called_once_with(4096, 512)

    def test_failed_initialization_is_not_retried(self):
        for failure in (-1, RuntimeError("native initialization failed")):
            with self.subTest(failure=failure):
                global_te = self.global_te_cls()
                failed = MagicMock()
                if isinstance(failure, Exception):
                    failed.initialize.side_effect = failure
                else:
                    failed.initialize.return_value = failure
                with patch("mooncake.engine.TransferEngine", return_value=failed) as factory:
                    with self.assertRaises(RuntimeError):
                        global_te.get_transfer_engine("localhost", "device0")
                    self.assertIsNone(global_te.transfer_engine)
                    with self.assertRaisesRegex(RuntimeError, "Expected registered"):
                        global_te.release_engine_and_registrations()
                    for _ in range(3):
                        with self.assertRaisesRegex(RuntimeError, "Restart the process"):
                            global_te.get_transfer_engine("localhost", "device0")
                    factory.assert_called_once_with()
                    failed.initialize.assert_called_once_with("localhost", "P2PHANDSHAKE", "ascend", "device0")

    def test_failed_construction_is_not_retried(self):
        global_te = self.global_te_cls()
        with patch("mooncake.engine.TransferEngine", side_effect=RuntimeError("construction failed")) as factory:
            with self.assertRaisesRegex(RuntimeError, "construction failed"):
                global_te.get_transfer_engine("localhost", None)
            with self.assertRaisesRegex(RuntimeError, "Restart the process"):
                global_te.get_transfer_engine("localhost", None)
            self.assertIsNone(global_te.transfer_engine)
            factory.assert_called_once_with()

    def test_waiting_getter_does_not_retry_failed_initialization(self):
        started, release, waiting = (threading.Event() for _ in range(3))
        engine = MagicMock()

        def initialize(*args):
            started.set()
            if not release.wait(_WAIT_SECONDS):
                raise TimeoutError("initialization was not released")
            return -1

        engine.initialize.side_effect = initialize
        global_te = self.global_te_cls()
        lock = threading.Lock()

        class ObservedLock:
            def __enter__(self):
                if started.is_set():
                    waiting.set()
                lock.acquire()

            def __exit__(self, *args):
                lock.release()

        with (
            patch.object(global_te, "transfer_engine_lock", ObservedLock()),
            patch("mooncake.engine.TransferEngine", return_value=engine) as factory,
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(global_te.get_transfer_engine, "localhost", None)
                try:
                    self.assertTrue(started.wait(_WAIT_SECONDS))
                    second = pool.submit(global_te.get_transfer_engine, "localhost", None)
                    self.assertTrue(waiting.wait(_WAIT_SECONDS))
                finally:
                    release.set()
                with self.assertRaisesRegex(RuntimeError, "ret_value: -1"):
                    first.result(timeout=_WAIT_SECONDS)
                with self.assertRaisesRegex(RuntimeError, "Restart the process"):
                    second.result(timeout=_WAIT_SECONDS)
            self.assertIsNone(global_te.transfer_engine)
            factory.assert_called_once_with()
            engine.initialize.assert_called_once_with("localhost", "P2PHANDSHAKE", "ascend", "")

    def test_registration_uses_successfully_initialized_engine(self):
        global_te = self.global_te_cls()
        with self.assertRaisesRegex(AssertionError, "must be initialized"):
            global_te.register_buffer([100], [64])
        engine = MagicMock()
        engine.initialize.return_value = 0
        engine.register_memory.return_value = 0
        with patch("mooncake.engine.TransferEngine", return_value=engine):
            self.assertIs(global_te.get_transfer_engine("localhost", None), engine)
            global_te.register_buffer([100], [64])
            global_te.register_buffer([100], [64])
        engine.register_memory.assert_called_once_with(100, 64)

    def test_register_buffer_reports_whether_it_registered(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.return_value = 0

        self.assertIs(global_te.register_buffer([0x1000, 0x2000], [128, 256]), True)
        self.assertEqual(global_te._unregistered_ptrs, set())
        self.assertEqual(
            global_te.transfer_engine.register_memory.call_args_list,
            [call(0x1000, 128), call(0x2000, 256)],
        )

        self.assertIs(global_te.register_buffer([0x3000], [64]), False)
        self.assertEqual(global_te.transfer_engine.register_memory.call_count, 2)
        self.assertEqual(global_te.registered_buffers, [(0x1000, 128), (0x2000, 256)])

    def test_partial_registration_failure_rolls_back_registered_buffers(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.side_effect = [0, -1]
        global_te.transfer_engine.unregister_memory.return_value = 0

        with self.assertRaisesRegex(RuntimeError, "memory registration failed"):
            global_te.register_buffer([0x1000, 0x2000], [128, 256])

        # The buffer registered before the failure must be released again.
        global_te.transfer_engine.unregister_memory.assert_called_once_with(0x1000)
        # A partially registered call must not claim the process-wide buffers.
        self.assertEqual(global_te.registered_buffers, [])
        self.assertEqual(global_te._unregistered_ptrs, set())

        # Nothing is tracked, so the next call starts from scratch.
        global_te.transfer_engine.register_memory.side_effect = None
        global_te.transfer_engine.register_memory.return_value = 0
        self.assertIs(global_te.register_buffer([0x1000, 0x2000], [128, 256]), True)
        self.assertEqual(global_te.registered_buffers, [(0x1000, 128), (0x2000, 256)])

    def test_partial_registration_rollback_tolerates_unregister_failure(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.side_effect = [0, 1, 0]
        global_te.transfer_engine.unregister_memory.side_effect = RuntimeError("unregister broke")

        # Best effort: the rollback error is logged, the registration error wins.
        with self.assertRaisesRegex(RuntimeError, "memory registration failed"):
            global_te.register_buffer([0x1000, 0x2000], [128, 256])

        global_te.transfer_engine.unregister_memory.assert_called_once_with(0x1000)
        self.assertEqual(global_te.registered_buffers, [(0x1000, 128)])
        # A second connector cannot share or restore a partially rolled-back batch.
        with self.assertRaisesRegex(RuntimeError, "rollback is incomplete"):
            global_te.register_buffer([0x3000], [256])
        for operation in (
            global_te.unregister_buffer,
            global_te.reregister_buffer,
            global_te.release_engine_and_registrations,
        ):
            with (
                self.subTest(operation=operation.__name__),
                self.assertRaisesRegex(RuntimeError, "rollback is incomplete"),
            ):
                operation()
        global_te.transfer_engine.unregister_memory.assert_called_once_with(0x1000)
        global_te.transfer_engine.unregister_memory.side_effect = None
        global_te.transfer_engine.unregister_memory.return_value = 0
        self.assertEqual(global_te.release_buffers([(0x1000, 128)]), [])
        self.assertEqual(global_te.registered_buffers, [])
        self.assertIs(global_te.register_buffer([0x3000], [256]), True)
        self.assertEqual(global_te.registered_buffers, [(0x3000, 256)])

    def test_registration_exception_releases_partial_batch(self):
        global_te = self.global_te_cls()
        engine = global_te.transfer_engine = MagicMock()
        engine.register_memory.side_effect = [0, RuntimeError("native register failed")]
        engine.unregister_memory.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "native register failed"):
            global_te.register_buffer([0x1000, 0x2000], [128, 256])
        engine.unregister_memory.assert_called_once_with(0x1000)
        self.assertEqual(global_te.registered_buffers, [])

    def test_unregister_and_reregister_registered_buffers(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.return_value = 0
        global_te.transfer_engine.unregister_memory.return_value = 0

        global_te.register_buffer([0x1000, 0x2000], [128, 256])
        global_te.unregister_buffer()

        self.assertEqual(global_te._unregistered_ptrs, {0x1000, 0x2000})
        global_te.transfer_engine.assert_has_calls(
            [
                call.register_memory(0x1000, 128),
                call.register_memory(0x2000, 256),
                call.unregister_memory(0x1000),
                call.unregister_memory(0x2000),
            ]
        )
        self.assertEqual(global_te.transfer_engine.unregister_memory.call_count, 2)

        global_te.reregister_buffer()

        self.assertEqual(global_te._unregistered_ptrs, set())
        self.assertEqual(global_te.transfer_engine.register_memory.call_count, 4)

    def test_unregister_failure_leaves_completed_buffers_unregistered(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.unregister_memory.side_effect = [0, -1]
        global_te.registered_buffers = [(0x1000, 128), (0x2000, 256)]

        with self.assertRaisesRegex(RuntimeError, "ptr=0x2000"):
            global_te.unregister_buffer()

        global_te.transfer_engine.register_memory.assert_not_called()
        # Only 0x1000 was unregistered before the failure.
        self.assertEqual(global_te._unregistered_ptrs, {0x1000})

        # Startup cleanup must neither unregister this region twice nor revive it on wake.
        self.assertEqual(global_te.release_buffers([(0x1000, 128)]), [])
        global_te.reregister_buffer()
        self.assertEqual(global_te.registered_buffers, [(0x2000, 256)])
        self.assertFalse(global_te._unregistered_ptrs)
        self.assertEqual(global_te.transfer_engine.unregister_memory.call_count, 2)
        global_te.transfer_engine.register_memory.assert_not_called()

    def test_failure_on_the_first_buffer_leaves_everything_registered(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.return_value = 0
        global_te.transfer_engine.unregister_memory.side_effect = [-1, 0, 0]
        global_te.register_buffer([0x1000, 0x2000], [128, 256])

        with self.assertRaisesRegex(RuntimeError, "ptr=0x1000"):
            global_te.unregister_buffer()
        self.assertEqual(global_te._unregistered_ptrs, set())

        # Every buffer is still registered, so neither call may register again.
        global_te.reregister_buffer()
        global_te.register_buffer([0x1000, 0x2000], [128, 256])
        self.assertEqual(global_te.transfer_engine.register_memory.call_count, 2)

        # A retried unregister starts from the buffer that failed.
        global_te.unregister_buffer()
        self.assertEqual(
            global_te.transfer_engine.unregister_memory.call_args_list,
            [call(0x1000), call(0x1000), call(0x2000)],
        )
        self.assertEqual(global_te._unregistered_ptrs, {0x1000, 0x2000})

    def test_reregister_after_partial_unregister_restores_only_the_dropped_buffers(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.unregister_memory.side_effect = [0, -1]
        global_te.transfer_engine.register_memory.return_value = 0
        global_te.registered_buffers = [(0x1000, 128), (0x2000, 256)]

        with self.assertRaisesRegex(RuntimeError, "ptr=0x2000"):
            global_te.unregister_buffer()
        global_te.reregister_buffer()

        # Re-registering 0x2000 would register a buffer that is still registered.
        global_te.transfer_engine.register_memory.assert_called_once_with(0x1000, 128)
        self.assertEqual(global_te._unregistered_ptrs, set())
        global_te.reregister_buffer()
        global_te.transfer_engine.register_memory.assert_called_once_with(0x1000, 128)

    def test_register_after_a_partial_unregister_does_not_register_twice(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.register_memory.return_value = 0
        global_te.transfer_engine.unregister_memory.side_effect = [0, -1]
        global_te.register_buffer([0x1000, 0x2000], [128, 256])

        with self.assertRaisesRegex(RuntimeError, "ptr=0x2000"):
            global_te.unregister_buffer()
        global_te.register_buffer([0x1000, 0x2000], [128, 256])

        # 0x2000 is still registered; only reregister_buffer() restores 0x1000.
        self.assertEqual(global_te.transfer_engine.register_memory.call_count, 2)
        self.assertEqual(global_te._unregistered_ptrs, {0x1000})

    def test_retried_unregister_resumes_after_the_completed_buffers(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.unregister_memory.side_effect = [0, -1, 0]
        global_te.registered_buffers = [(0x1000, 128), (0x2000, 256)]

        with self.assertRaisesRegex(RuntimeError, "ptr=0x2000"):
            global_te.unregister_buffer()
        global_te.unregister_buffer()
        global_te.unregister_buffer()

        self.assertEqual(
            global_te.transfer_engine.unregister_memory.call_args_list,
            [call(0x1000), call(0x2000), call(0x2000)],
        )
        self.assertEqual(global_te._unregistered_ptrs, {0x1000, 0x2000})

    def test_retried_reregister_resumes_after_a_failure(self):
        global_te = self.global_te_cls()
        global_te.transfer_engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        global_te.transfer_engine.unregister_memory.return_value = 0
        global_te.transfer_engine.register_memory.side_effect = [0, 0, 0, -1, 0]

        global_te.register_buffer([0x1000, 0x2000], [128, 256])
        global_te.unregister_buffer()
        with self.assertRaisesRegex(RuntimeError, "ptr=0x2000"):
            global_te.reregister_buffer()
        self.assertEqual(global_te._unregistered_ptrs, {0x2000})
        global_te.reregister_buffer()

        self.assertEqual(
            global_te.transfer_engine.register_memory.call_args_list,
            [call(0x1000, 128), call(0x2000, 256), call(0x1000, 128), call(0x2000, 256), call(0x2000, 256)],
        )
        self.assertEqual(global_te._unregistered_ptrs, set())

    def test_later_connector_views_preserve_the_first_registration_batch(self):
        global_te = self.global_te_cls()
        regions: list[tuple[int, int]] = []

        def reject_overlap(ptr, size):
            if any(ptr < start + length and start < ptr + size for start, length in regions):
                return -7
            regions.append((ptr, size))
            return 0

        engine = MagicMock(spec_set=["register_memory", "unregister_memory"])
        engine.register_memory.side_effect = reject_overlap
        global_te.transfer_engine = engine
        global_te.register_buffer([0x1000], [512])
        for ptr, size in ((0x1000, 512), (0x1000, 256), (0x1000, 1024), (0x1100, 512), (0x3000, 256)):
            global_te.register_buffer([ptr], [size])

        engine.register_memory.assert_called_once_with(0x1000, 512)
        self.assertEqual(global_te.registered_buffers, [(0x1000, 512)])

    def test_failed_registration_is_not_cached(self):
        backend = self.global_te_cls()
        backend.transfer_engine = MagicMock()
        backend.transfer_engine.register_memory.return_value = -1

        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            backend.register_buffer([0x1000], [64])

        backend.transfer_engine.register_memory.return_value = 0
        backend.register_buffer([0x1000], [64])

        # the failed pair was not memoized: the retry reaches the engine again
        self.assertEqual(
            backend.transfer_engine.register_memory.call_args_list,
            [
                unittest.mock.call(0x1000, 64),
                unittest.mock.call(0x1000, 64),
            ],
        )

    def test_transfer_arrays_detection_and_dispatch(self):
        src = np.array([0xFF00000000100000, 0xFF00000000200000], dtype=np.uint64)
        dst = np.array([0xFF00000000300000, 0xFF00000000400000], dtype=np.uint64)
        lens = np.array([256, 512], dtype=np.uint64)
        empty: np.ndarray = np.empty(0, dtype=np.uint64)

        cases = (
            ("callable", True, True),
            ("write_only", True, False),
            ("missing", False, False),
            (None, False, False),
            ("bad", False, False),
            ("bare_mock", False, False),
            ("configured_mock", True, True),
        )
        for mode, expect_write_arrays, expect_read_arrays in cases:
            with self.subTest(mode=mode):
                if mode in ("bare_mock", "configured_mock"):
                    engine: object = Mock() if mode == "bare_mock" else MagicMock()
                    engine.initialize.return_value = 0  # type: ignore[attr-defined]
                    engine.batch_transfer_sync_write.return_value = 0  # type: ignore[attr-defined]
                    engine.batch_transfer_sync_read.return_value = 0  # type: ignore[attr-defined]
                    if mode == "configured_mock":
                        engine.batch_transfer_sync_write_arrays = MagicMock(return_value=0)  # type: ignore[attr-defined]
                        engine.batch_transfer_sync_read_arrays = MagicMock(return_value=0)  # type: ignore[attr-defined]
                else:
                    engine = SimpleNamespace(
                        initialize=MagicMock(return_value=0),
                        batch_transfer_sync_write=MagicMock(return_value=0),
                        batch_transfer_sync_read=MagicMock(return_value=0),
                    )
                    if mode in ("callable", "write_only"):
                        engine.batch_transfer_sync_write_arrays = MagicMock(return_value=0)
                    if mode == "callable":
                        engine.batch_transfer_sync_read_arrays = MagicMock(return_value=0)
                    elif mode != "missing" and mode != "write_only":
                        engine.batch_transfer_sync_write_arrays = mode
                        engine.batch_transfer_sync_read_arrays = mode

                with (
                    patch("mooncake.engine.TransferEngine", return_value=engine),
                    patch.object(self.mte.logger, "info") as log_info,
                ):
                    gte = self.global_te_cls()
                    self.assertIs(gte.get_transfer_engine("127.0.0.1", None), engine)
                    self.assertEqual(gte.supports_write_arrays, expect_write_arrays)
                    self.assertEqual(gte.supports_read_arrays, expect_read_arrays)
                    self.assertEqual(log_info.called, not (expect_write_arrays and expect_read_arrays))

                for fn, list_attr, arr_attr, expect_arrays in (
                    (
                        self.mte.batch_transfer_sync_write,
                        "batch_transfer_sync_write",
                        "batch_transfer_sync_write_arrays",
                        expect_write_arrays,
                    ),
                    (
                        self.mte.batch_transfer_sync_read,
                        "batch_transfer_sync_read",
                        "batch_transfer_sync_read_arrays",
                        expect_read_arrays,
                    ),
                ):
                    self.assertEqual(fn(engine, "peer:1", src, dst, lens), 0)
                    list_mock = getattr(engine, list_attr)
                    if expect_arrays:
                        list_mock.assert_not_called()
                        getattr(engine, arr_attr).assert_called_once_with("peer:1", src, dst, lens)
                    else:
                        list_mock.assert_called_once_with("peer:1", src.tolist(), dst.tolist(), lens.tolist())
                    self.assertEqual(fn(engine, "peer:1", empty, empty, empty), 0)

    def test_batch_transfer_sync_rejects_invalid_columns(self):
        direct = np.array([0x1000, 0xFF00000000200000], dtype=np.uint64)
        engine = SimpleNamespace(
            batch_transfer_sync_write=MagicMock(return_value=0),
            batch_transfer_sync_read=MagicMock(return_value=0),
        )
        for fn in (self.mte.batch_transfer_sync_write, self.mte.batch_transfer_sync_read):
            with self.assertRaisesRegex(ValueError, "contiguous 1D native uint64"):
                fn(engine, "p:1", np.array([1, 2], dtype=np.int64), direct, direct)
            with self.assertRaisesRegex(ValueError, "equal lengths"):
                fn(engine, "p:1", direct, direct[:1], direct)
