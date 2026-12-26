# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the worker lifetime and host checkpoint."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import DEFAULT, MagicMock, patch

import torch

from vllm_ascend.device_allocator import checkpoint_executor as checkpoint
from vllm_ascend.device_allocator import checkpoint_preload as preload
from vllm_ascend.device_allocator import npu_process_checkpoint as storage


class TestCheckpointExecutor(TestCase):
    def make_v1_monitor(self, query=None, devices=(8, 9)):
        def resolve(card, chip, logical):
            ctypes.cast(card, ctypes.POINTER(ctypes.c_int))[0] = logical // 2
            ctypes.cast(chip, ctypes.POINTER(ctypes.c_int))[0] = logical % 2
            return 0

        def read(card, chip, info):
            self.assertEqual(card, 4)
            ctypes.cast(info, ctypes.POINTER(storage._HBMInfo))[0].memory_usage = [3100, 2800][chip]
            return 0

        lib = SimpleNamespace(
            dcmi_init=lambda: 0,
            dcmi_get_card_id_device_id_from_logicid=resolve,
            dcmi_get_device_hbm_info=read,
            dcmi_get_device_resource_info=query,
            dcmiv2_init=lambda: self.fail("A3 must use DCMI v1"),
        )
        with patch.object(storage.ctypes, "CDLL", return_value=lib):
            return storage._HBMMonitor(list(devices))

    @patch.object(storage.time, "sleep")
    def test_dcmi_v2_waits_for_each_assigned_device(self, sleep):
        # Baseline, teardown, one low reading, rebound, then two low readings.
        samples = {6: iter([4825, 5593, 4835, 4824, 4835, 4834]), 4: iter([4822, 4822, 4832, 4833, 4831, 4832])}

        def read(logical, info):
            ctypes.cast(info, ctypes.POINTER(storage._HBMInfo))[0].memory_usage = next(samples[logical])
            return 0

        lib = SimpleNamespace(dcmi_init=lambda: -8255, dcmiv2_init=lambda: 0, dcmiv2_get_device_hbm_info=read)
        with patch.object(storage.ctypes, "CDLL", return_value=lib):
            monitor = storage._HBMMonitor([6, 4])
        self.assertEqual(monitor.idle, [4825, 4822])
        self.assertFalse(monitor._devices_empty())
        monitor.wait_for_release()
        self.assertEqual(sleep.call_count, 4)

    def test_dcmi_v2_process_check_and_read_errors(self):
        def query(logical, processes, count):
            self.assertEqual(len(processes), 64)
            ctypes.cast(count, ctypes.POINTER(ctypes.c_int))[0] = 0 if logical == 6 else busy
            return 0 if logical == 6 else rc

        lib = SimpleNamespace(
            dcmiv2_init=lambda: 0,
            dcmiv2_get_device_hbm_info=MagicMock(return_value=0),
            dcmiv2_get_device_proc_mem_info=query,
        )
        with patch.object(storage.ctypes, "CDLL", return_value=lib):
            monitor = storage._HBMMonitor([6, 4])
        for busy, rc in [(1, 0), (0, -1), (0, 0)]:
            with self.subTest(busy=busy, rc=rc):
                self.assertEqual(monitor._devices_empty(), not busy and not rc)
        lib.dcmiv2_get_device_hbm_info.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "Cannot read HBM"):
            monitor.read()

    def test_dcmi_init_errors(self):
        for v1, v2 in [(-1, 0), (-8255, -1)]:
            lib = SimpleNamespace(dcmi_init=MagicMock(return_value=v1), dcmiv2_init=MagicMock(return_value=v2))
            with (
                self.subTest(v1=v1, v2=v2),
                patch.object(storage.ctypes, "CDLL", return_value=lib),
                self.assertRaisesRegex(RuntimeError, "Cannot initialize DCMI"),
            ):
                storage._HBMMonitor([0])

    @patch.object(storage.time, "sleep")
    def test_transient_low_hbm_does_not_end_wait(self, sleep):
        monitor = self.make_v1_monitor()
        samples = [[3100, 2803], [3100, 5300], [3107, 2803], [3104, 2804]]
        with patch.object(monitor, "read", side_effect=samples):
            monitor.wait_for_release()
        self.assertEqual(sleep.call_count, 3)

    @patch.object(storage.time, "sleep")
    def test_process_free_plateau_is_not_a_successful_hbm_check(self, sleep):
        def empty(card, chip, processes, count):
            self.assertEqual(len(processes), 64)
            ctypes.cast(count, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        query = MagicMock(side_effect=empty)
        monitor = self.make_v1_monitor(query)
        # Negative changes on one die cannot offset usage on its peer.
        samples = [[3113, 2795]] * 4 + [[7000, 2800]] + [[3112, 2796]] * 5
        with patch.object(monitor, "read", side_effect=samples), patch.object(storage.logger, "warning") as warning:
            monitor.wait_for_release()
        self.assertEqual(sleep.call_count, 9)
        self.assertEqual(query.call_count, 2)
        warning.assert_called_once()
        self.assertEqual(monitor.idle, [3100, 2800])

    @patch.object(storage.time, "sleep")
    def test_no_plateau_shortcut_on_busy_devices_or_missing_telemetry(self, sleep):
        for result, count in [(0, 1), (1, 0), (0, -1), (None, 0)]:

            def query(card, chip, processes, num, count=count, result=result):
                ctypes.cast(num, ctypes.POINTER(ctypes.c_int))[0] = count
                return result

            monitor = self.make_v1_monitor(query if result is not None else None)
            samples = [[3107, 2806]] * 6 + [monitor.idle] * 2
            with patch.object(monitor, "read", side_effect=samples) as read:
                monitor.wait_for_release()
            self.assertEqual(read.call_count, len(samples))

    @patch.object(storage.time, "sleep")
    def test_large_residual_keeps_deadline(self, sleep):
        monitor = self.make_v1_monitor(devices=(8,))
        with (
            patch.object(monitor, "read", return_value=[3750]),
            patch.object(monitor, "_devices_empty", return_value=True) as empty,
            patch.object(storage.time, "monotonic", side_effect=[0, 1, 2, 3, 4, 5, 30]),
            patch.object(storage.logger, "warning") as warning,
        ):
            monitor.wait_for_release()
        empty.assert_not_called()
        self.assertEqual(sleep.call_count, 5)
        warning.assert_called_once()

    @patch.object(storage, "get_current_hardware_profile")
    @patch("acl.rt.get_mem_info", create=True)
    @patch("acl.rt.free", create=True)
    @patch("acl.rt.malloc", create=True)
    def test_normal_page_reclaim_is_bounded_and_best_effort(self, malloc, free, mem_info, profile):
        size = 512 * 1024**2
        profile.return_value.requires_checkpoint_page_reclaim = False
        storage._trim_normal_pages()
        mem_info.assert_not_called()
        profile.return_value.requires_checkpoint_page_reclaim = True
        threshold = size + 1024**3
        mem_info.return_value = (threshold - 1, 8 << 30, 0)
        storage._trim_normal_pages()
        malloc.assert_not_called()
        mem_info.return_value = (threshold, 8 << 30, 0)
        malloc.side_effect = [(0, 1), RuntimeError("out of memory"), (1234, 0)]
        free.return_value = 0
        storage._trim_normal_pages()
        storage._trim_normal_pages()
        free.assert_not_called()
        storage._trim_normal_pages()
        malloc.assert_called_with(size, 2)
        free.assert_called_once_with(1234)

    @patch.object(storage, "_trim_normal_pages")
    @patch("vllm_ascend.device_allocator.camem.CaMemAllocator.get_instance")
    def test_reclaim_runs_after_unmap(self, get_allocator, trim):
        worker = MagicMock()
        allocator = get_allocator.return_value
        trim.side_effect = lambda: allocator.sleep.assert_called_once_with(offload_tags=())
        storage._release_resources(worker)
        trim.assert_called_once_with()

    @patch("torch_npu.get_npu_format", return_value=2)
    @patch("acl.rt.memcpy", create=True)
    def test_checkpoint_restores_updated_weights_and_checks_layout(self, memcpy, _format):
        def copy_bytes(dst, capacity, src, length, direction):
            self.assertEqual(length, capacity)
            ctypes.memmove(dst, src, length)
            return 0

        memcpy.side_effect = copy_bytes
        with TemporaryDirectory() as directory:
            path = Path(directory) / "0"
            updated = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
            source = [("scale", torch.tensor(4, dtype=torch.int8)), ("weight", updated)]
            source.append(("alias", updated[0]))
            path.write_bytes(bytes(updated.nbytes + 1))
            self.assertEqual(storage._transfer(path, source, restore=False), updated.nbytes + 1)
            target = [(name, torch.zeros_like(t)) for name, t in source[:2]]
            target.append(("alias", target[1][1][0]))
            with self.assertRaisesRegex(RuntimeError, "layout mismatch"):
                storage._transfer(path, list(reversed(target)), restore=True)
            snapshot = path.read_bytes()
            for shared in (False, True):
                with (
                    self.subTest(shared=shared),
                    patch.object(storage, "get_current_hardware_profile") as profile,
                    patch.object(torch, "from_file", wraps=torch.from_file) as mapped,
                ):
                    profile.return_value.prefers_shared_checkpoint_restore = shared
                    for _, tensor in target:
                        tensor.zero_()
                    storage._transfer(path, target, restore=True)
                    self.assertIs(mapped.call_args.kwargs["shared"], shared)
                    self.assertEqual(path.read_bytes(), snapshot)
                    for (_, actual), (_, expected) in zip(target, source):
                        torch.testing.assert_close(actual, expected)

    @patch.object(storage, "collect_transferable_tensors", return_value=[("weight", torch.zeros(1))])
    @patch.object(storage.envs, "VLLM_USE_AOT_COMPILE", True)
    def test_checkpoint_replays_only_generated_paths_per_rank(self, collect):
        worker = MagicMock(rank=1)
        config = worker.vllm_config.compilation_config
        config.traced_files = {Path("source.py")}
        storage._index_weights(worker)
        trace = config.traced_files
        marker = Path("<generated>")
        trace.add(marker)
        trace.clear()
        self.assertFalse(trace)
        # Later compilations use the first backend's cache directory.
        trace.add(Path("<later>"))
        trace.clear()
        saved = storage._generated_paths(worker)
        self.assertEqual(saved, (marker,))

        config.traced_files = {Path("current.py")}
        storage._index_weights(worker, [(Path("<other>"),), saved])
        self.assertEqual(config.traced_files, {Path("current.py"), marker})
        config.traced_files.clear()
        self.assertEqual(storage._generated_paths(worker), saved)

    @patch.object(storage, "collect_transferable_tensors", return_value=[("weight", torch.zeros(1))])
    @patch.object(storage.envs, "VLLM_USE_AOT_COMPILE", False)
    def test_checkpoint_without_aot_leaves_trace_alone(self, collect):
        worker = MagicMock(rank=0)
        trace = worker.vllm_config.compilation_config.traced_files = {Path("model.py")}
        storage._index_weights(worker)
        self.assertEqual(storage._generated_paths(worker), ())
        storage._index_weights(worker, [(Path("<unused>"),)])
        self.assertIs(worker.vllm_config.compilation_config.traced_files, trace)
        self.assertEqual(trace, {Path("model.py")})

    def test_checkpoint_dummy_values_are_local_to_loader(self):
        from vllm.model_executor.model_loader import DummyModelLoader, get_model_loader_cls

        from vllm_ascend.device_allocator import checkpoint_worker

        config = SimpleNamespace(load_format="dummy", model_loader_extra_config={})
        self.assertIs(get_model_loader_cls(config), DummyModelLoader)
        config.load_format = checkpoint_worker._RESTORE_FORMAT
        loader = get_model_loader_cls(config)(config)
        with patch.object(DummyModelLoader, "load_model") as load:
            loader.load_model(None, None)
            load.assert_called_once()
        self.assertEqual(config.load_format, "dummy")
        self.assertIs(get_model_loader_cls(config), DummyModelLoader)

        def weight(dtype=torch.int8, device="npu", ndim=2):
            return SimpleNamespace(dtype=dtype, device=SimpleNamespace(type=device), ndim=ndim)

        matrices = [weight(ndim=3), *(weight(dtype) for dtype in (torch.bfloat16, torch.float16, torch.float32))]
        explicit = weight()
        explicit.dummy_weight_value = 7
        others = [
            ("weight", weight(device="cpu")),
            ("bias", weight()),
            ("weight", weight(dtype=torch.uint8)),
            ("weight_scale", weight(dtype=torch.float32)),
            ("weight", weight(ndim=1)),
        ]
        model = MagicMock()
        model.named_parameters.return_value = [
            *((f"proj{i}.weight", param) for i, param in enumerate(matrices)),
            ("other.weight", explicit),
            *others,
        ]

        def check(*args):
            self.assertTrue(all(t.dummy_weight_value == 0 for t in matrices))
            self.assertEqual(explicit.dummy_weight_value, 7)
            self.assertTrue(all(not hasattr(t, "dummy_weight_value") for _, t in others))
            raise RuntimeError("load failed")

        with (
            patch.object(DummyModelLoader, "load_weights", side_effect=check),
            self.assertRaisesRegex(RuntimeError, "load failed"),
        ):
            loader.load_weights(model, None)
        self.assertTrue(all(not hasattr(t, "dummy_weight_value") for t in matrices))
        self.assertEqual(explicit.dummy_weight_value, 7)

    def make_executor(self, *, missing_dcmi=False, load_format="auto", **parallel):
        config = MagicMock()
        config.parallel_config = SimpleNamespace(
            nnodes=1,
            worker_cls="custom.Worker",
            numa_bind=False,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            enable_fault_tolerance=False,
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_backend="mp",
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            data_parallel_rank_local=0,
            data_parallel_index=0,
            assigned_physical_gpu_ids=None,
            tensor_parallel_size=2,
            world_size=2,
            enable_expert_parallel=False,
            enable_eplb=False,
            _coord_store_port=0,
        )
        vars(config.parallel_config).update(parallel)
        config.model_config = SimpleNamespace(
            is_multimodal_model=False,
            trust_remote_code=False,
            is_moe=True,
            runner_type="generate",
            sleep_mode_backend="camem",
            enable_sleep_mode=True,
            sleep_preserve_parameter_names=[],
        )
        config.load_config = SimpleNamespace(load_format=load_format, model_loader_extra_config={"num_threads": 16})
        config.lora_config = config.speculative_config = config.weight_transfer_config = None
        config.kv_transfer_config = config.ec_transfer_config = None
        config.cache_config.enable_extensible_kv_cache = False
        first, second = MagicMock(), MagicMock()
        first.collective_rpc.return_value = second.collective_rpc.return_value = [64, 32]
        factory = patch.object(storage, "MultiprocExecutor", side_effect=[first, second])
        factory.start()
        self.addCleanup(factory.stop)
        monitor_patch = (
            patch.object(storage.ctypes, "CDLL", side_effect=OSError)
            if missing_dcmi
            else patch.object(storage, "_HBMMonitor")
        )
        with patch.object(checkpoint, "init_ascend_config"), monitor_patch as monitor:
            executor = checkpoint.NPUCheckpointExecutor(config)
            self.monitor = monitor
        self.addCleanup(executor.shutdown)
        executor.set_kv_cache_layout("LBNHC", 1)
        executor.initialize_from_config(["rank0", "rank1"])
        return executor, first, second

    def test_dp_monitors_only_its_assigned_shard(self):
        self.make_executor(
            data_parallel_size=2,
            data_parallel_size_local=2,
            data_parallel_rank_local=1,
            enable_expert_parallel=True,
            assigned_physical_gpu_ids=[6, 4],
        )
        self.monitor.assert_called_once_with([6, 4])

    def test_dp_applies_local_rank_offset_before_visibility_mapping(self):
        with patch.object(storage.current_platform, "device_id_to_physical_device_id", side_effect=[7, 5]) as remap:
            self.make_executor(
                data_parallel_size=2,
                data_parallel_size_local=2,
                data_parallel_rank_local=1,
                enable_expert_parallel=True,
            )
        self.monitor.assert_called_once_with([7, 5])
        self.assertEqual([call.args[0] for call in remap.call_args_list], [2, 3])

    def test_dp_workers_rendezvous_on_fresh_ports_after_launcher_exits(self):
        published: dict[str, bytes] = {}
        control = MagicMock(port=5001)
        control.set.side_effect = published.__setitem__
        control.get.side_effect = published.__getitem__
        startup = MagicMock()
        startup.get.return_value = b"5001"
        options = dict(
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            data_parallel_master_ip="127.0.0.1",
            _coord_store_port=5000,
        )
        with (
            patch.object(storage, "get_cached_tcp_store_client", return_value=startup),
            patch.object(storage, "create_tcp_store", side_effect=[control, MagicMock(port=5002), control]),
        ):
            leader, _, _ = self.make_executor(data_parallel_rank=0, **options)
            follower, _, _ = self.make_executor(data_parallel_rank=1, **options)

        startup.set.assert_called_once_with("ascend_sleep_port", b"5001")
        self.assertEqual(published, {"workers/1": b"5002"})
        leader.sleep(2)
        follower.sleep(2)
        with (
            patch.object(storage, "create_tcp_store", return_value=MagicMock(port=5003)),
            patch.object(storage, "MultiprocExecutor", side_effect=[MagicMock(), MagicMock()]) as restart,
        ):
            leader.wake_up()
            follower.wake_up()
        for executor, entry in zip((leader, follower), restart.call_args_list):
            self.assertEqual(entry.args[0].parallel_config._coord_store_port, 5003)
            self.assertEqual(executor.parallel_config._coord_store_port, 5000)
        control.get.assert_called_with("workers/2")

    def test_rejects_remote_dp_or_external_balancing(self):
        cases: list[dict[str, int | bool]] = [
            dict(data_parallel_size=2),
            dict(decode_context_parallel_size=2),
            dict(enable_elastic_ep=True),
            dict(enable_fault_tolerance=True),
            dict(data_parallel_size=2, data_parallel_size_local=2, data_parallel_external_lb=True),
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "single-node"):
                self.make_executor(**options)

    def test_rejects_moe_dp_without_expert_parallelism(self):
        with self.assertRaisesRegex(ValueError, "enable-expert-parallel"):
            self.make_executor(data_parallel_size=2, data_parallel_size_local=2)

    def test_backup_failure_keeps_workers_and_removes_partial_files(self):
        executor, old, _ = self.make_executor()
        old.collective_rpc.reset_mock()
        both_reserving = Barrier(2, timeout=5)

        def reserve(fd, offset, size):
            # Both rank files must be open concurrently when one reservation fails.
            both_reserving.wait()
            if size == 64:
                raise OSError("tmpfs full")

        with (
            patch.object(storage.os, "posix_fallocate", side_effect=reserve),
            self.assertRaisesRegex(OSError, "tmpfs full"),
        ):
            executor.sleep(1)
        old.collective_rpc.assert_not_called()
        self.assertIsNone(executor._checkpoint._snapshot)
        self.assertFalse(executor.is_sleeping)
        old.shutdown.assert_not_called()

    def test_dp_reservation_failure_notifies_engine_before_peers_can_hang(self):
        executor, old, _ = self.make_executor(
            data_parallel_size=2, data_parallel_size_local=2, enable_expert_parallel=True
        )
        failed = MagicMock()
        executor.register_failure_callback(failed)
        with (
            patch.object(storage.os, "posix_fallocate", side_effect=OSError("tmpfs full")),
            self.assertRaisesRegex(OSError, "tmpfs full"),
        ):
            executor.sleep(1)
        failed.assert_called_once()
        old.shutdown.assert_called_once()
        self.assertIsNone(executor._checkpoint._snapshot)

    def test_dcmi_not_installed(self):
        executor, _, new = self.make_executor(missing_dcmi=True)
        executor.sleep(2)
        executor.wake_up()
        self.assertFalse(executor.is_sleeping)
        self.assertEqual(new.collective_rpc.call_args.args[0], "compile_or_warm_up_model")

    def test_failed_shutdown_reaps_children_before_notifying_engine(self):
        executor, old, _ = self.make_executor()
        old.shutdown.side_effect = RuntimeError("shutdown failed")
        child = MagicMock()
        old.workers = [SimpleNamespace(proc=child)]
        child.is_alive.side_effect = [True, False]
        failed = MagicMock()
        executor.register_failure_callback(failed)
        with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
            executor.sleep()
        child.kill.assert_called_once()
        child.join.assert_called_once()
        failed.assert_called_once()
        self.assertIsNone(executor._checkpoint._snapshot)

    @patch.object(preload, "_DESCRIPTION_MIN_KEYS", 2)
    def test_preload_sends_large_description_by_reference(self):
        quant = SimpleNamespace(quant_description={"projection": "packed"})
        original = quant.quant_description
        original["extra"] = {"a": ["量化", None, 3, 2.5, True]}
        config = SimpleNamespace(
            model_config=SimpleNamespace(is_moe=True),
            parallel_config=SimpleNamespace(),
            load_config=SimpleNamespace(load_format="auto", model_loader_extra_config={}),
            quant_config=quant,
        )

        def start(worker_config):
            gate = worker_config.load_config.model_loader_extra_config["wake_gate"]
            self.assertIsNot(worker_config.quant_config, quant)
            self.assertIs(quant.quant_description, original)
            read, args = worker_config.quant_config.quant_description.__reduce__()
            self.assertEqual(args, (Path(gate).parent / "quant.json.gz",))
            for _ in range(2):
                restored = read(*args)
                self.assertIs(type(restored), dict)
                self.assertEqual(list(restored.items()), list(original.items()))
            preload.wait_for_wake(gate)
            return worker_config

        with patch.object(preload, "MultiprocExecutor", side_effect=start):
            pool = preload.PreloadedPool(config)
            launched = pool.wake()
        self.assertIs(launched.quant_config, quant)
        self.assertIs(config.quant_config, quant)
        self.assertFalse(Path(launched.load_config.model_loader_extra_config["wake_gate"]).parent.exists())

    @patch.object(preload, "_DESCRIPTION_MIN_KEYS", 2)
    def test_preload_falls_back_to_original_description(self):
        with TemporaryDirectory() as folder:
            for value in ({"key": (1, 2)}, {3: "integer key"}, float("nan")):
                with self.subTest(value=value):
                    quant = SimpleNamespace(quant_description={"projection": "packed", "other": 1})
                    quant.quant_description["extra"] = value
                    config = SimpleNamespace(quant_config=quant)
                    preload._prepare_description(config, folder)
                    self.assertIs(config.quant_config, quant)

        for desc in ({"tiny": 1}, {"first": 1, "second": 2}):
            quant = SimpleNamespace(quant_description=desc)
            config = SimpleNamespace(quant_config=quant)
            with TemporaryDirectory() as folder, patch.object(preload.gzip, "open", side_effect=OSError) as write:
                preload._prepare_description(config, folder)
                self.assertEqual(write.called, len(desc) >= 2)
                self.assertIs(config.quant_config, quant)

    @patch.object(preload, "_DESCRIPTION_MIN_KEYS", 2)
    def test_preload_cancellation_cleans_up_description(self):
        quant = SimpleNamespace(quant_description={"projection": "packed", "other": 1})
        config = SimpleNamespace(
            model_config=SimpleNamespace(is_moe=True),
            parallel_config=SimpleNamespace(),
            load_config=SimpleNamespace(load_format="safetensors", model_loader_extra_config={}),
            quant_config=quant,
        )
        started = Event()

        def start(worker_config):
            started.set()
            preload.wait_for_wake(worker_config.load_config.model_loader_extra_config["wake_gate"])

        with patch.object(preload, "MultiprocExecutor", side_effect=start) as factory:
            pool = preload.PreloadedPool(config)
            try:
                self.assertTrue(started.wait(5))
                worker_config = factory.call_args.args[0]
                folder = Path(worker_config.load_config.model_loader_extra_config["wake_gate"]).parent
                self.assertTrue((folder / "quant.json.gz").is_file())
            finally:
                pool.cancel()
        self.assertFalse(folder.exists())
        self.assertIs(worker_config.quant_config, quant)

    def test_preload_gate_does_not_depend_on_libc_trim(self):
        with TemporaryDirectory() as folder:
            gate = Path(folder) / "gate"
            gate.write_bytes(b"1")
            with patch.object(preload.ctypes, "CDLL", return_value=object()):
                preload.wait_for_wake(str(gate))
            with patch.object(preload.ctypes, "CDLL", side_effect=OSError):
                preload.wait_for_wake(str(gate))
                gate.write_bytes(b"")
                with self.assertRaises(SystemExit):
                    preload.wait_for_wake(str(gate))

    @patch.object(storage.envs, "VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    @patch.object(storage, "get_current_hardware_profile")
    def test_preload_waits_for_wake_or_shutdown(self, profile):
        profile.return_value.supports_checkpoint_preload = True
        worker = "vllm_ascend.worker.worker.NPUWorker"
        for level, cancel in ((1, False), (1, True), (2, False), (2, True)):
            with self.subTest(level=level, cancel=cancel):
                executor, _, new = self.make_executor(worker_cls=worker)
                importing = Event()
                initialized = Event()

                def start(config, importing=importing, initialized=initialized, new=new):
                    importing.set()
                    preload.wait_for_wake(config.load_config.model_loader_extra_config["wake_gate"])
                    initialized.set()
                    return new

                with patch.object(preload, "MultiprocExecutor", side_effect=start) as factory:
                    executor.sleep(level)
                    self.assertTrue(importing.wait(5))
                    self.assertFalse(initialized.is_set())
                    self.assertEqual(executor.parallel_config.worker_cls, worker)
                    config = factory.call_args.args[0]
                    self.assertEqual(config.parallel_config.worker_cls, preload.CHECKPOINT_WORKER_CLS)
                    self.assertEqual(config.load_config.load_format, "dummy" if level == 1 else "auto")
                    extra = config.load_config.model_loader_extra_config
                    self.assertEqual("num_threads" in extra, level == 2)
                    self.assertEqual(executor.vllm_config.load_config.model_loader_extra_config, {"num_threads": 16})
                    self.assertEqual(executor._checkpoint._snapshot is None, level == 2)
                    folder = Path(extra["wake_gate"]).parent
                    if not cancel:
                        executor.wake_up(["weights"])
                        self.assertTrue(initialized.is_set())
                        self.assertIs(executor._checkpoint.pool, new)
                        self.assertEqual(executor.sleeping_tags, {"kv_cache"})
                        executor.wake_up(["kv_cache"])
                        factory.assert_called_once()
                    executor.shutdown()
                    self.assertEqual(initialized.is_set(), not cancel)
                    self.assertFalse(folder.exists())

    @patch.object(storage.envs, "VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    @patch.object(storage, "get_current_hardware_profile")
    @patch.object(preload, "MultiprocExecutor", side_effect=RuntimeError("import failure"))
    def test_preload_failure_discards_backup(self, factory, profile):
        profile.return_value.supports_checkpoint_preload = True
        executor, _, _ = self.make_executor(worker_cls="vllm_ascend.worker.worker.NPUWorker")
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        with self.assertRaisesRegex(RuntimeError, "import failure"):
            executor.wake_up()
        self.assertTrue(executor.is_failed)
        self.assertFalse(folder.exists())
        factory.assert_called_once()

    @patch.object(storage.envs, "VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    @patch.object(storage, "get_current_hardware_profile")
    def test_preload_order_respects_dp_copy_bandwidth(self, profile):
        profile.return_value.supports_checkpoint_preload = True
        for replicas in (1, 2):
            with self.subTest(replicas=replicas):
                executor, old, _ = self.make_executor(
                    worker_cls="vllm_ascend.worker.worker.NPUWorker",
                    data_parallel_size=replicas,
                    data_parallel_size_local=replicas,
                    enable_expert_parallel=replicas > 1,
                )
                events = MagicMock()
                events.attach_mock(old.collective_rpc, "rpc")
                with patch.object(storage, "PreloadedPool") as pool:
                    events.attach_mock(pool, "spawn")
                    executor.sleep(1)
                    order = [call[0] for call in events.mock_calls]
                    self.assertEqual(order, ["spawn", "rpc", "rpc"] if replicas == 1 else ["rpc", "spawn", "rpc"])
                    executor.shutdown()
                    pool.return_value.cancel.assert_called_once()

    @patch.object(storage, "PreloadedPool")
    @patch.object(storage, "get_current_hardware_profile")
    def test_ineligible_preload_keeps_synchronous_restart(self, profile, preload_pool):
        for method, supported, numa, trust in (
            ("spawn", False, False, False),
            ("fork", True, False, False),
            ("spawn", True, True, False),
            ("spawn", True, False, True),
        ):
            with self.subTest(method=method, supported=supported, numa=numa, trust=trust):
                profile.return_value.supports_checkpoint_preload = supported
                executor, _, new = self.make_executor(worker_cls="vllm_ascend.worker.worker.NPUWorker", numa_bind=numa)
                executor.model_config.trust_remote_code = trust
                with patch.object(storage.envs, "VLLM_WORKER_MULTIPROC_METHOD", method):
                    executor.sleep(1)
                    preload_pool.assert_not_called()
                    executor.wake_up()
                self.assertIs(executor._checkpoint.pool, new)
                executor.shutdown()

    def test_shutdown_during_sleep_deletes_backup(self):
        executor, old, _ = self.make_executor()
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        executor.shutdown()
        self.assertFalse(folder.exists())
        old.shutdown.assert_called_once()

    def test_l1_reclaims_snapshot_during_kv_initialization(self):
        executor, _, new = self.make_executor()
        executor.sleep(1)
        snapshot = executor._checkpoint._snapshot
        folder = Path(snapshot.name)
        cleanup = snapshot.cleanup
        restored = Event()
        overlap = Barrier(2, timeout=5)

        def reclaim():
            self.assertTrue(restored.is_set())
            overlap.wait()
            cleanup()

        def rpc(method, **kwargs):
            if method is storage._checkpoint_weights:
                self.assertTrue(folder.exists())
                restored.set()
            elif method == "determine_available_memory":
                overlap.wait()
            return [64, 32]

        new.collective_rpc.side_effect = rpc
        with patch.object(snapshot, "cleanup", side_effect=reclaim):
            executor.wake_up()
        self.assertFalse(folder.exists())
        self.assertIsNone(executor._checkpoint._snapshot)
        self.assertFalse(executor.is_sleeping)

    def test_l1_cleanup_failure_aborts_wake_and_retries_on_close(self):
        executor, _, new = self.make_executor()
        executor.sleep(1)
        snapshot = executor._checkpoint._snapshot
        error = OSError("snapshot cleanup failed")
        with (
            patch.object(snapshot, "cleanup", wraps=snapshot.cleanup, side_effect=[error, DEFAULT]),
            self.assertRaisesRegex(OSError, "snapshot cleanup failed"),
        ):
            executor.wake_up()
        self.assertTrue(executor.is_failed)
        new.shutdown.assert_called_once()
        self.assertFalse(Path(snapshot.name).exists())

    @patch.object(storage.envs, "VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    @patch.object(storage, "PreloadedPool")
    @patch.object(storage, "get_current_hardware_profile")
    def test_custom_l2_loader_stays_synchronous(self, profile, preload_pool):
        profile.return_value.supports_checkpoint_preload = True
        executor, _, new = self.make_executor(worker_cls="vllm_ascend.worker.worker.NPUWorker", load_format="custom")
        executor.sleep(2)
        preload_pool.assert_not_called()
        executor.wake_up()
        self.assertIs(executor._checkpoint.pool, new)

    def test_staged_l1_wake_releases_backup_before_kv(self):
        executor, _, new = self.make_executor()
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        executor.wake_up(["weights"])
        self.assertFalse(folder.exists())
        self.assertEqual(executor.sleeping_tags, {"kv_cache"})
        new.collective_rpc.reset_mock()
        executor.wake_up(["kv_cache"])
        self.assertEqual(
            [c.args[0] for c in new.collective_rpc.call_args_list],
            ["determine_available_memory", "initialize_from_config", "compile_or_warm_up_model"],
        )

    def test_staged_wake_does_not_schedule_before_kv_capture(self):
        executor, old, new = self.make_executor()
        executor.sleep(2)
        old.shutdown.assert_called_once()
        executor.sleep(2)
        self.assertEqual(executor.collective_rpc("synchronize_device", non_block=True).result(), [None, None])
        self.assertTrue(executor.is_sleeping)
        with self.assertRaisesRegex(RuntimeError, "Wake NPU"):
            executor.collective_rpc("execute_model")
        with self.assertRaisesRegex(ValueError, "weights before"):
            executor.wake_up(["kv_cache"])
        executor.wake_up(["weights"])
        self.assertEqual(executor.sleeping_tags, {"kv_cache"})
        calls = new.collective_rpc.call_args_list
        self.assertEqual(
            [c.args[0] for c in calls], [storage._index_weights, "get_kv_cache_layer_configs", "set_kv_cache_layout"]
        )
        self.assertEqual(calls[-1].kwargs["args"], ("LBNHC", 1))
        with self.assertRaisesRegex(RuntimeError, "Fully wake"):
            executor.execute_model(None)
        with self.assertRaisesRegex(RuntimeError, "Fully wake"):
            executor.collective_rpc("execute_model")
        with self.assertRaisesRegex(RuntimeError, "Finish waking"):
            executor.sleep()
        with self.assertRaisesRegex(ValueError, "already awake"):
            executor.wake_up(["weights"])
        executor.wake_up(["kv_cache"])
        self.assertEqual(
            [c.args[0] for c in calls[-3:]],
            ["determine_available_memory", "initialize_from_config", "compile_or_warm_up_model"],
        )
        self.assertEqual(calls[-2].kwargs["args"], (["rank0", "rank1"],))
        self.assertTrue(all(c.kwargs["timeout"] > 0 for c in calls))
        self.assertFalse(executor.is_sleeping)

    def test_failed_transition_terminates_workers_and_notifies_engine_once(self):
        for stage in ("backup", "restore", "warmup"):
            with self.subTest(stage=stage):
                executor, old, new = self.make_executor()
                failed = MagicMock()
                executor.register_failure_callback(failed)
                if stage == "backup":
                    old.collective_rpc.side_effect = TimeoutError(stage)
                    action = executor.sleep
                else:
                    executor.sleep(1)
                    if stage == "restore":
                        new.collective_rpc.side_effect = [[64, 32], TimeoutError(stage)]
                    else:

                        def fail_warmup(method, **kwargs):
                            if method == "compile_or_warm_up_model":
                                raise TimeoutError("warmup")
                            return [64, 32]

                        new.collective_rpc.side_effect = fail_warmup
                    action = executor.wake_up
                with self.assertRaisesRegex(TimeoutError, stage):
                    action()
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    executor.check_health()
                executor.shutdown()
                failed.assert_called_once()
                (old if stage == "backup" else new).shutdown.assert_called_once()
                self.assertIsNone(executor._checkpoint._snapshot)

    def test_transient_monitor_failure_does_not_break_sleep_or_resume(self):
        executor, old, new = self.make_executor()
        del old._finalizer
        del new.get_kv_cache_layer_configs
        self.monitor.return_value.wait_for_release.side_effect = RuntimeError("dcmi")
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        self.assertEqual(sorted(f.stat().st_size for f in folder.iterdir()), [32, 64])
        self.assertTrue(executor.is_sleeping)
        executor.wake_up()
        self.assertFalse(folder.exists())
        self.assertIn("get_kv_cache_spec", [c.args[0] for c in new.collective_rpc.call_args_list])
        self.assertEqual(new.collective_rpc.call_args.args[0], "compile_or_warm_up_model")

    def test_discard_does_not_restart_workers(self):
        executor, old, _ = self.make_executor()
        with self.assertRaisesRegex(ValueError, "Only KV"):
            executor.discard(("invalid",))
        self.assertFalse(executor.is_sleeping)
        executor.discard(("kv_cache",))
        executor.wake_up(["kv_cache"])
        self.assertFalse(executor.is_sleeping)
        old.shutdown.assert_not_called()
        self.assertEqual(old.collective_rpc.call_args.args[0], "wake_up")
        self.assertEqual(old.collective_rpc.call_args.kwargs["timeout"], 120)

    def test_rpc_and_health_across_worker_generations(self):
        executor, old, new = self.make_executor()
        executor.collective_rpc("sleep", timeout=7)
        self.assertEqual(old.collective_rpc.call_args.kwargs["timeout"], 7)
        executor.sleep(2)
        executor.check_health()
        old.check_health.assert_not_called()
        for kwargs in ({"args": (1,)}, {"unique_reply_rank": 0}, {"kv_output_aggregator": object()}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, "Wake NPU"):
                executor.collective_rpc("synchronize_device", **kwargs)
        executor.wake_up(["weights"])
        executor.check_health()
        new.check_health.assert_called_once()
        executor.wake_up()
        executor.wake_up()
        with self.assertRaisesRegex(ValueError, "already awake"):
            executor.wake_up(["weights"])
        executor.collective_rpc("probe", unique_reply_rank=0)
        self.assertEqual(new.collective_rpc.call_args.kwargs["unique_reply_rank"], 0)
        failure = MagicMock()
        executor.register_failure_callback(failure)
        worker_failed = new.register_failure_callback.call_args.args[0]
        worker_failed()
        worker_failed()
        failure.assert_called_once()
        new.shutdown.assert_called_once()

    def test_shutdown_waits_for_suspend_and_cleans_files(self):
        executor, old, _ = self.make_executor()
        entered, release, closing = Event(), Event(), Event()

        def hold_copy(method, **kwargs):
            if method is storage._checkpoint_weights:
                entered.set()
                self.assertTrue(release.wait(5))

        def shutdown():
            closing.set()
            executor.shutdown()

        old.collective_rpc.side_effect = hold_copy
        with ThreadPoolExecutor(max_workers=2) as threads:
            sleep = threads.submit(executor.sleep)
            try:
                self.assertTrue(entered.wait(5))
                folder = Path(executor._checkpoint._snapshot.name)
                close = threads.submit(shutdown)
                self.assertTrue(closing.wait(5))
                with self.assertRaises(TimeoutError):
                    close.result(timeout=0.05)
            finally:
                release.set()
            sleep.result(timeout=5)
            close.result(timeout=5)
        old.shutdown.assert_called_once()
        self.assertFalse(folder.exists())
        with self.assertRaisesRegex(RuntimeError, "shut down"):
            executor.wake_up()
