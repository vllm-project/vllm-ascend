# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_backend_class,
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    mflashkv_backend as mflashkv_module,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    BatchResultShapeError,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mflashkv_backend import (
    MFlashKVBackend,
    MFlashKVConfig,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
)


def _valid_raw_config(endpoint_dir: str) -> dict:
    return {
        "endpoint_dir": endpoint_dir,
        "hca_topology": [
            {"rank_start": 0, "rank_end": 3, "cpu_device": "udma_s1", "eid_pattern": "eid_s1:"},
            {"rank_start": 4, "rank_end": 7, "cpu_device": "udma_s0", "eid_pattern": "eid_s0:"},
        ],
        "shm_name": "/mflashkv_test_meta",
        "max_blocks": 1024,
        "read_links_per_rank": 2,
        "write_links_per_rank": 1,
    }


def _create_rank_endpoints(endpoint_dir: str, rank: int, read_links: int = 2, write_links: int = 1) -> None:
    stride = read_links + write_links
    base_qid = rank * stride + 1
    for qid in range(base_qid, base_qid + stride):
        with open(os.path.join(endpoint_dir, f"ep_q{qid:03d}.bin"), "wb") as handle:
            handle.write(b"ep")


def _make_fake_module() -> tuple[MagicMock, MagicMock, MagicMock]:
    fake_meta = MagicMock()
    fake_meta.exists.return_value = [1, 0]
    fake_engine = MagicMock()
    fake_engine.meta_get.return_value = [True, False]
    fake_engine.meta_put.return_value = [True, True]
    fake_mod = MagicMock()
    fake_mod.ShmMetaClient.return_value = fake_meta
    fake_mod.auto_detect_npu_eid.return_value = "eid_s0:0001"
    fake_mod.MFlashKVEngine.return_value = fake_engine
    return fake_mod, fake_meta, fake_engine


class TestMFlashKVBackend(unittest.TestCase):
    def test_backend_registry_resolves_mflashkv(self) -> None:
        self.assertIs(get_backend_class("mflashkv"), MFlashKVBackend)
        name, cls = resolve_backend({"backend": "mflashkv"})
        self.assertEqual(name, "mflashkv")
        self.assertIs(cls, MFlashKVBackend)
        self.assertFalse(MFlashKVBackend.requires_exists_before_put)
        self.assertTrue(MFlashKVBackend.strict_get_results)

    def test_config_validation_and_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = _valid_raw_config(tmpdir)
            cfg_path = os.path.join(tmpdir, "mflashkv.json")
            with open(cfg_path, "w", encoding="utf-8") as handle:
                json.dump(raw, handle)

            from_inline = MFlashKVConfig.from_extra_config({"mflashkv_config": raw})
            from_file = MFlashKVConfig.from_extra_config({"mflashkv_config_file": cfg_path})
            self.assertEqual(from_inline, from_file)
            self.assertEqual(from_inline.resolve_hca(5).cpu_device, "udma_s0")
            self.assertEqual(from_inline.endpoint_dir, tmpdir)
            self.assertEqual(from_inline.num_disks, 1)
            read_per_disk, write_per_disk = from_inline.endpoint_paths_per_disk_for_rank(1)
            self.assertEqual(len(read_per_disk), 1)
            self.assertEqual(len(write_per_disk), 1)
            self.assertEqual([os.path.basename(p) for p in read_per_disk[0]], ["ep_q004.bin", "ep_q005.bin"])
            self.assertEqual([os.path.basename(p) for p in write_per_disk[0]], ["ep_q006.bin"])

            invalid_cases = [
                ("missing_extra_config", None),
                ("empty_extra_config", {}),
                ("both_file_and_inline", {"mflashkv_config_file": cfg_path, "mflashkv_config": raw}),
                ("unknown_knob", {"mflashkv_config": {**raw, "yield_poll": True}}),
                ("bad_shm_name", {"mflashkv_config": {**raw, "shm_name": "no_leading_slash"}}),
                ("bool_links", {"mflashkv_config": {**raw, "read_links_per_rank": True}}),
                (
                    "overlapping_topology",
                    {
                        "mflashkv_config": {
                            **raw,
                            "hca_topology": [
                                {"rank_start": 0, "rank_end": 4, "cpu_device": "d0", "eid_pattern": "p0"},
                                {"rank_start": 4, "rank_end": 7, "cpu_device": "d1", "eid_pattern": "p1"},
                            ],
                        }
                    },
                ),
            ]
            for label, payload in invalid_cases:
                with self.subTest(case=label), self.assertRaises(ValueError):
                    MFlashKVConfig.from_extra_config(payload)

            with self.assertRaises(ValueError):
                from_inline.resolve_hca(8)

    def test_missing_optional_package_raises_actionable_import_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            extra = {"mflashkv_config": _valid_raw_config(tmpdir)}
            with (
                patch.object(
                    mflashkv_module.importlib,
                    "import_module",
                    side_effect=ImportError("no module named mflashkv_ascend"),
                ),
                self.assertRaisesRegex(ImportError, "mflashkv_ascend"),
            ):
                MFlashKVBackend.create_scheduler_client(SimpleNamespace(), extra_config=extra)

    def test_scheduler_client_skips_data_plane_and_serves_exists(self) -> None:
        fake_mod, fake_meta, _ = _make_fake_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            extra = {"mflashkv_config": _valid_raw_config(tmpdir)}
            with patch.object(
                mflashkv_module.importlib,
                "import_module",
                return_value=fake_mod,
            ):
                client = MFlashKVBackend.create_scheduler_client(SimpleNamespace(), extra_config=extra)

        fake_mod.MFlashKVEngine.assert_not_called()
        self.assertEqual(client.exists(["k1", "k2"]), [1, 0])
        self.assertEqual(client.exists([]), [])
        with self.assertRaises(RuntimeError):
            client.get(["k1"], [[4096]], [[4096]])
        client.close()
        client.close()
        fake_meta.close.assert_called_once()

    def test_worker_lifecycle_contract_and_fail_fast_guards(self) -> None:
        fake_mod, fake_meta, fake_engine = _make_fake_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_rank_endpoints(tmpdir, rank=6)
            extra = {"mflashkv_config": _valid_raw_config(tmpdir), "qos_priority": 3}
            parallel_config = SimpleNamespace(assigned_physical_gpu_ids=[0, 1, 2, 3, 6])
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(
                    mflashkv_module,
                    "get_world_group",
                    return_value=SimpleNamespace(local_rank=4),
                ),
                patch.object(mflashkv_module.torch.npu, "current_device", return_value=4, create=True),
            ):
                backend = MFlashKVBackend(parallel_config, extra_config=extra)

            fake_mod.auto_detect_npu_eid.assert_called_once_with(6, "eid_s0:")
            self.assertEqual(fake_mod.MFlashKVEngine.call_args.kwargs["cpu_device"], "udma_s0")
            self.assertEqual(fake_mod.MFlashKVEngine.call_args.kwargs["qos_priority"], 3)
            fake_engine.attach_shm.assert_called_once_with(fake_meta)

            # Device buffer registration succeeds; Host buffers and sleep hooks fail fast.
            backend.register_buffer(
                [BufferDescriptor(address=4096, size_bytes=8192, memory_location=MemoryLocation.DEVICE)]
            )
            with self.assertRaises(ValueError):
                backend.register_buffer(
                    [BufferDescriptor(address=4096, size_bytes=8192, memory_location=MemoryLocation.HOST)]
                )
            with self.assertRaises(NotImplementedError):
                backend.unregister_kv_caches()
            with self.assertRaises(NotImplementedError):
                backend.restore_kv_caches()

            # Host transfer requests fail fast; device/default transfers map ok->0, fail->1.
            for op in ("get", "put"):
                with self.subTest(host_reject=op), self.assertRaises(ValueError):
                    getattr(backend, op)(["k1"], [[4096]], [[4096]], memory_location=MemoryLocation.HOST)

            self.assertEqual(backend.get(["k1", "k2"], [[4096], [8192]], [[4096], [4096]]), [0, 1])
            self.assertEqual(backend.put(["k1", "k2"], [[4096], [8192]], [[4096], [4096]]), [True, True])
            self.assertEqual(backend.get([], [], []), [])
            self.assertEqual(backend.put([], [], []), [])

            # Malformed per-key result counts raise BatchResultShapeError.
            fake_engine.meta_get.return_value = [True]
            with self.assertRaises(BatchResultShapeError):
                backend.get(["k1", "k2"], [[4096], [8192]], [[4096], [4096]])
            fake_engine.meta_put.return_value = [True]
            with self.assertRaises(BatchResultShapeError):
                backend.put(["k1", "k2"], [[4096], [8192]], [[4096], [4096]])

            backend.close()
            fake_engine.close.assert_called_once()
            fake_meta.close.assert_called_once()

    def test_missing_endpoint_file_fails_fast_and_closes_meta(self) -> None:
        fake_mod, fake_meta, _ = _make_fake_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            extra = {"mflashkv_config": _valid_raw_config(tmpdir)}
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(
                    mflashkv_module,
                    "get_world_group",
                    return_value=SimpleNamespace(local_rank=0),
                ),
                self.assertRaises(FileNotFoundError),
            ):
                MFlashKVBackend(SimpleNamespace(), extra_config=extra)
            fake_meta.close.assert_called_once()

    def test_invalid_qos_priority_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            extra = {"mflashkv_config": _valid_raw_config(tmpdir), "qos_priority": 99}
            with self.assertRaises(ValueError):
                MFlashKVBackend.create_scheduler_client(SimpleNamespace(), extra_config=extra)

    def test_dp_replicas_use_distinct_device_ids_and_non_overlapping_endpoints(self) -> None:
        fake_mod, _fake_meta, _fake_engine = _make_fake_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_rank_endpoints(tmpdir, rank=4, read_links=2, write_links=1)
            extra = {
                "mflashkv_config": {
                    "endpoint_dir": tmpdir,
                    "hca_topology": [
                        {"rank_start": 0, "rank_end": 3, "cpu_device": "udmac0", "eid_pattern": "3f:300:"},
                        {"rank_start": 4, "rank_end": 7, "cpu_device": "udmac1", "eid_pattern": "7f:300:"},
                    ],
                    "read_links_per_rank": 2,
                    "write_links_per_rank": 1,
                }
            }
            fake_world = SimpleNamespace(local_rank=0)
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(mflashkv_module, "get_world_group", return_value=fake_world),
                patch.object(mflashkv_module.torch.npu, "current_device", return_value=4, create=True),
                patch.object(
                    mflashkv_module.current_platform,
                    "visible_device_id_to_physical_device_id",
                    return_value=4,
                    create=True,
                ) as mock_resolve_phy,
                patch.object(mflashkv_module.torch.npu, "set_device", create=True) as mock_set_device,
            ):
                backend = MFlashKVBackend(SimpleNamespace(), extra_config=extra)
                backend.set_device()

            eng_cfg = fake_mod.MFlashKVEngine.call_args.kwargs
            self.assertEqual(eng_cfg["device_id"], 4)
            self.assertEqual(eng_cfg["physical_device"], 4)
            self.assertEqual(eng_cfg["cpu_device"], "udmac1")
            self.assertEqual(
                [os.path.basename(p) for p in eng_cfg["read_ep_paths"]],
                ["ep_q013.bin", "ep_q014.bin"],
            )
            self.assertEqual(
                [os.path.basename(p) for p in eng_cfg["write_ep_paths"]],
                ["ep_q015.bin"],
            )
            mock_resolve_phy.assert_called_once_with(4)
            mock_set_device.assert_called_once()

    def test_multi_ssd_config_validation_and_disk_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d0 = os.path.join(tmpdir, "ep_d0")
            d1 = os.path.join(tmpdir, "ep_d1")
            os.makedirs(d0)
            os.makedirs(d1)
            raw_multi = {
                "endpoint_dirs": [d0, d1],
                "hca_topology": [
                    {"rank_start": 0, "rank_end": 3, "cpu_device": "udmac0", "eid_pattern": "3f:300:"},
                    {"rank_start": 4, "rank_end": 7, "cpu_device": "udmac1", "eid_pattern": "7f:300:"},
                ],
                "shm_name": "/mflashkv_multi_ut",
                "max_blocks": 2048,
                "read_links_per_rank": 2,
                "write_links_per_rank": 1,
            }
            cfg = MFlashKVConfig.from_extra_config({"mflashkv_config": raw_multi})
            self.assertEqual(cfg.num_disks, 2)
            self.assertEqual(cfg.endpoint_dirs, (d0, d1))
            r_per_disk, w_per_disk = cfg.endpoint_paths_per_disk_for_rank(4)
            self.assertEqual(len(r_per_disk), 2)
            self.assertEqual(len(w_per_disk), 2)
            self.assertEqual([os.path.basename(p) for p in r_per_disk[1]], ["ep_q013.bin", "ep_q014.bin"])
            self.assertEqual([os.path.basename(p) for p in w_per_disk[1]], ["ep_q015.bin"])

            invalid_multi = [
                ("both_single_and_multi", {**raw_multi, "endpoint_dir": d0}),
                ("empty_endpoint_dirs", {**raw_multi, "endpoint_dirs": []}),
                ("duplicate_endpoint_dirs", {**raw_multi, "endpoint_dirs": [d0, d0]}),
                ("too_many_disks", {**raw_multi, "endpoint_dirs": [f"{tmpdir}/d{i}" for i in range(9)]}),
            ]
            for label, payload in invalid_multi:
                with self.subTest(case=label), self.assertRaises(ValueError):
                    MFlashKVConfig.from_extra_config({"mflashkv_config": payload})

            _create_rank_endpoints(d0, rank=4, read_links=2, write_links=1)
            _create_rank_endpoints(d1, rank=4, read_links=2, write_links=1)
            fake_mod, fake_meta, fake_engine = _make_fake_module()
            fake_meta.get_stats.return_value = {"num_disks": 2, "get_hits": 10, "put_commits": 12}
            fake_engine.get_stats.return_value = {"num_disks": 2, "io_errors": 0}
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(mflashkv_module.torch.npu, "current_device", return_value=4, create=True),
                patch.object(
                    mflashkv_module.current_platform,
                    "visible_device_id_to_physical_device_id",
                    return_value=4,
                    create=True,
                ),
            ):
                backend = MFlashKVBackend(SimpleNamespace(), extra_config={"mflashkv_config": raw_multi})

            fake_mod.ShmMetaClient.assert_called_once_with(
                shm_name="/mflashkv_multi_ut",
                max_blocks=2048,
                num_disks=2,
            )
            eng_kwargs = fake_mod.MFlashKVEngine.call_args.kwargs
            self.assertEqual(len(eng_kwargs["disk_read_ep_paths"]), 2)
            self.assertEqual(len(eng_kwargs["disk_write_ep_paths"]), 2)
            stats = backend.get_stats()
            self.assertEqual(stats["num_disks"], 2)
            self.assertEqual(stats["meta"]["get_hits"], 10)
            self.assertEqual(stats["engine"]["io_errors"], 0)
            backend.close()

    def test_multi_ssd_missing_second_disk_endpoint_fails_fast_and_closes_meta(self) -> None:
        fake_mod, fake_meta, _ = _make_fake_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            d0 = os.path.join(tmpdir, "ep_d0")
            d1 = os.path.join(tmpdir, "ep_d1")
            os.makedirs(d0)
            os.makedirs(d1)
            _create_rank_endpoints(d0, rank=0, read_links=2, write_links=1)
            raw_multi = {
                "endpoint_dirs": [d0, d1],
                "hca_topology": [
                    {"rank_start": 0, "rank_end": 7, "cpu_device": "udmac0", "eid_pattern": "3f:300:"},
                ],
                "read_links_per_rank": 2,
                "write_links_per_rank": 1,
            }
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(mflashkv_module.torch.npu, "current_device", return_value=0, create=True),
                self.assertRaises(FileNotFoundError),
            ):
                MFlashKVBackend(SimpleNamespace(), extra_config={"mflashkv_config": raw_multi})
            fake_meta.close.assert_called_once()

    def test_partial_init_failure_closes_engine_and_meta_without_leak(self) -> None:
        fake_mod, fake_meta, fake_engine = _make_fake_module()
        fake_engine.attach_shm.side_effect = RuntimeError("attach failed")
        fake_engine.close.side_effect = RuntimeError("engine close error")
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_rank_endpoints(tmpdir, rank=0, read_links=2, write_links=1)
            raw = _valid_raw_config(tmpdir)
            with (
                patch.object(mflashkv_module.importlib, "import_module", return_value=fake_mod),
                patch.object(mflashkv_module.torch.npu, "current_device", return_value=0, create=True),
                self.assertRaises(RuntimeError),
            ):
                MFlashKVBackend(SimpleNamespace(), extra_config={"mflashkv_config": raw})
            fake_engine.close.assert_called_once()
            fake_meta.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
