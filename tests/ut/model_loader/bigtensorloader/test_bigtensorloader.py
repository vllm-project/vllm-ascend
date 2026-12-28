# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot decisions that need no device: the load path is chosen by the
whole engine, the snapshot namespace follows the checkpoint, and a published
manifest always describes the blob it names.

* A rank that restored its snapshot may not return while a peer falls back to
  the fresh path. Agreeing on snapshot files alone leaves that case open.
* Two revisions of one model share every config field, so a snapshot saved
  from one revision must not be restored for the other.
* Weights processed under context parallelism are laid out differently, so a
  snapshot saved without it must not be restored with it.
"""

import contextlib
import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.config import LoadConfig

from vllm_ascend.model_loader.bigtensorloader import bigtensorloader as bigtensorloader_module
from vllm_ascend.model_loader.bigtensorloader.bigtensorloader import BigTensorLoader


def _model_config(model: str, commit: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        dtype=torch.float32,
        quantization=None,
        runner_type=None,
        hf_config=SimpleNamespace(
            model_type="test_model",
            architectures=["TestModel"],
            num_hidden_layers=1,
            num_nextn_predict_layers=None,
            _commit_hash=commit,
        ),
    )


def _vllm_config(load_config: LoadConfig) -> SimpleNamespace:
    return SimpleNamespace(
        device_config=SimpleNamespace(device="cpu"),
        load_config=load_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            prefill_context_parallel_size=1,
        ),
        additional_config={},
        kv_transfer_config=None,
    )


def _fast_restore_config(root: str) -> LoadConfig:
    return LoadConfig(
        load_format="bigtensorloader",
        model_loader_extra_config={"fast_restore": True, "checkpoint_path": os.path.join(root, "snapshots")},
    )


@contextlib.contextmanager
def _single_rank():
    """Pretend to be the only rank of the engine."""
    with patch("torch.distributed.get_world_size", return_value=1), patch("torch.distributed.get_rank", return_value=0):
        yield


class _SnapshotTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = self._tmp.name
        self.weights = os.path.join(root, "weights")
        os.mkdir(self.weights)
        self.shard = os.path.join(self.weights, "model.safetensors")
        with open(self.shard, "wb") as f:
            f.write(b"revision A")
        self.vllm_config = _vllm_config(_fast_restore_config(root))
        self.loader = BigTensorLoader(self.vllm_config.load_config)

    def _paths_for(self, model_config):
        with _single_rank():
            fingerprint = BigTensorLoader._fingerprint(self.vllm_config, model_config)
            return self.loader._snapshot_paths(fingerprint)

    def _save_placeholder_snapshot(self, model_config) -> None:
        """A snapshot in the oldest format: a manifest without a blob name."""
        manifest, blob = self._paths_for(model_config)
        os.makedirs(os.path.dirname(manifest), exist_ok=True)
        with open(manifest, "w") as f:
            json.dump({}, f)
        with open(blob, "wb"):
            pass

    def _finds_snapshot(self, model_config) -> bool:
        with _single_rank():
            fingerprint = BigTensorLoader._fingerprint(self.vllm_config, model_config)
            return self.loader._has_snapshot(fingerprint)


class TestSnapshotNamespaceFollowsCheckpoint(_SnapshotTestCase):
    def test_context_parallel_sizes_are_part_of_the_namespace(self):
        local = _model_config(self.weights)
        self._save_placeholder_snapshot(local)
        self.assertTrue(self._finds_snapshot(local))

        self.vllm_config.parallel_config.prefill_context_parallel_size = 2
        self.assertFalse(self._finds_snapshot(local))
        self.vllm_config.parallel_config.prefill_context_parallel_size = 1

        self.vllm_config.parallel_config.decode_context_parallel_size = 2
        self.assertFalse(self._finds_snapshot(local))
        self.vllm_config.parallel_config.decode_context_parallel_size = 1
        self.assertTrue(self._finds_snapshot(local))

    def test_other_checkpoint_revision_does_not_find_the_saved_snapshot(self):
        local = _model_config(self.weights)
        time_a = (1_000_000_000_000, 1_000_000_000_000)
        time_b = (2_000_000_000_000, 2_000_000_000_000)
        os.utime(self.shard, ns=time_a)
        self._save_placeholder_snapshot(local)
        self.assertTrue(self._finds_snapshot(local))

        # Same size, only the modification time differs.
        with open(self.shard, "wb") as f:
            f.write(b"revision B")
        os.utime(self.shard, ns=time_b)
        self.assertFalse(self._finds_snapshot(local))

        # Back to the saved timestamp, but the weights have another size.
        with open(self.shard, "wb") as f:
            f.write(b"revision A!")
        os.utime(self.shard, ns=time_a)
        self.assertFalse(self._finds_snapshot(local))

        # Unchanged weights keep their snapshot across restarts.
        with open(self.shard, "wb") as f:
            f.write(b"revision A")
        os.utime(self.shard, ns=time_a)
        self.assertTrue(self._finds_snapshot(local))

        # A Hub repository is identified by the commit its config resolved to.
        hub_a = _model_config("org/model", commit="commit-a")
        self._save_placeholder_snapshot(hub_a)
        self.assertTrue(self._finds_snapshot(hub_a))
        self.assertFalse(self._finds_snapshot(_model_config("org/model", commit="commit-b")))


class TestPublishedSnapshotIsReplacedAtomically(_SnapshotTestCase):
    """``_publish_snapshot`` must leave a manifest that fits the blob it names,
    whichever way two engines saving the same rank interleave."""

    def setUp(self):
        super().setUp()
        self.manifest_path, self.legacy_blob = self._paths_for(_model_config(self.weights))
        self.directory = os.path.dirname(self.manifest_path)
        os.makedirs(self.directory, exist_ok=True)

    def _write(self, path, data):
        with open(path, "wb") as f:
            f.write(data)

    def _publish(self, content: bytes, sha256: str):
        tmp_blob = os.path.join(self.directory, "tmp.snapshot")
        self._write(tmp_blob, content)
        manifest = {"sha256": sha256, "world_rank": 0, "tensors": {}}
        self.loader._publish_snapshot(self.manifest_path, tmp_blob, manifest)
        with open(self.manifest_path) as f:
            return json.load(f)

    def test_manifest_names_a_blob_named_after_its_content(self):
        self._write(self.legacy_blob, b"old")
        manifest = self._publish(b"new weights", "a" * 64)
        self.assertEqual(manifest["blob"], f"0.{'a' * 16}.snapshot")
        blob = os.path.join(self.directory, manifest["blob"])
        with open(blob, "rb") as f:
            self.assertEqual(f.read(), b"new weights")
        # The previous pair stays usable while its files are new.
        self.assertTrue(os.path.exists(self.legacy_blob))
        self.assertTrue(self._finds_snapshot(_model_config(self.weights)))

    def test_engine_sharing_the_directory_cannot_pair_its_blob_with_our_manifest(self):
        first = self._publish(b"engine A", "1" * 64)
        second = self._publish(b"engine B", "2" * 64)
        self.assertNotEqual(first["blob"], second["blob"])
        for manifest, content in ((first, b"engine A"), (second, b"engine B")):
            path = BigTensorLoader._snapshot_blob_path(self.manifest_path, manifest)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), content)

    def test_blobs_the_manifest_no_longer_names_are_removed_once_old(self):
        self._publish(b"old", "1" * 64)
        self._publish(b"new", "2" * 64)
        old = os.path.join(self.directory, f"0.{'1' * 16}.snapshot")
        self.assertTrue(os.path.exists(old))
        stale = time.time() - 10 * 60 * 60
        os.utime(old, (stale, stale))
        other_rank = os.path.join(self.directory, "1.snapshot")
        self._write(other_rank, b"another rank")

        self._publish(b"newest", "3" * 64)

        self.assertFalse(os.path.exists(old))
        with open(other_rank, "rb") as f:
            self.assertEqual(f.read(), b"another rank")

    def test_reader_opens_the_blob_the_manifest_names(self):
        blob = os.path.join(self.directory, "0.abcdef0123456789.snapshot")
        with open(self.manifest_path, "w") as f:
            json.dump({"blob": os.path.basename(blob)}, f)
        self.assertFalse(self._finds_snapshot(_model_config(self.weights)))

        self._write(blob, b"weights")
        self.assertTrue(self._finds_snapshot(_model_config(self.weights)))

        with open(self.manifest_path, "w") as f:
            json.dump({"blob": os.path.join("..", "0.snapshot")}, f)
        self.assertFalse(self._finds_snapshot(_model_config(self.weights)))

    def test_manifest_with_an_invalid_blob_field_counts_as_no_snapshot(self):
        # An invalid manifest must read as "no snapshot" -- a rank that
        # crashed on it would skip the group-wide decision and leave its
        # peers inside the collective.
        for blob in (123, ["0.snapshot"], {"name": "0.snapshot"}):
            with self.subTest(blob=blob):
                with open(self.manifest_path, "w") as f:
                    json.dump({"blob": blob}, f)
                self._write(self.legacy_blob, b"weights")
                self.assertFalse(self._finds_snapshot(_model_config(self.weights)))

    def test_unreadable_manifest_counts_as_no_snapshot(self):
        self._write(self.manifest_path, b'{"tensors": ')
        self._write(self.legacy_blob, b"weights")
        self.assertFalse(self._finds_snapshot(_model_config(self.weights)))


class TestAgreementFlagLivesWhereTheBackendRuns(_SnapshotTestCase):
    def _flag_device(self, backend: str, target: torch.device) -> str:
        seen = []

        def fake_all_reduce(flag, **_kwargs):
            seen.append(flag.device.type)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_backend", return_value=backend),
            patch("torch.distributed.all_reduce", fake_all_reduce),
        ):
            # The flag is read back after the reduction, so the target must
            # be a device with storage (a meta flag cannot be item()'d).
            agrees = BigTensorLoader._group_agrees(True, target)
        self.assertTrue(agrees)
        return seen[0]

    def test_device_group_reduces_on_the_target_device(self):
        if not torch.npu.is_available():
            self.skipTest("needs an NPU device to hold the agreement flag")
        self.assertEqual(self._flag_device("hccl", torch.device("npu")), "npu")

    def test_cpu_group_reduces_on_the_cpu(self):
        self.assertEqual(self._flag_device("cpu:gloo,cuda:nccl", torch.device("cpu")), "cpu")


class TestLoadPathIsChosenByTheWholeEngine(_SnapshotTestCase):
    def setUp(self):
        super().setUp()
        # Every rank has its snapshot files, so the existence check passes on all.
        self._save_placeholder_snapshot(_model_config(self.weights))

    def _load_model(self, local_restore_fails: bool, peer_flags: list[int], save_manifest: dict | None = None):
        """Run ``load_model`` as one rank among simulated peers.

        ``peer_flags`` is the peers' answer to each collective in call order:
        first "my snapshot files exist", then "my restore succeeded".
        ``save_manifest`` is the manifest ``save_snapshot`` reports on the
        fresh path (an empty manifest by default).
        """
        created: list[torch.nn.Module] = []
        offload_closes: list[Mock] = []

        def fake_initialize_model(**_kwargs):
            # Engram-style tables are not part of the state dict; only their
            # owner can release them.
            tables = torch.nn.Module()
            offload_closes.append(Mock())
            tables.close_host_offload = offload_closes[-1]
            model = torch.nn.Module()
            model.add_module("tables", tables)
            created.append(model)
            return model

        def fake_all_reduce(flag, **_kwargs):
            flag.clamp_(max=peer_flags.pop(0))

        def restore(*_args):
            if local_restore_fails:
                raise RuntimeError("truncated snapshot")

        with (
            patch.object(bigtensorloader_module, "initialize_model", fake_initialize_model),
            patch.object(bigtensorloader_module, "process_weights_after_loading"),
            patch.object(self.loader, "restore_snapshot", restore),
            patch.object(self.loader, "load_weights") as load_weights,
            patch.object(self.loader, "save_snapshot", return_value=(0, save_manifest or {})),
            patch.object(self.loader, "_make_snapshot_writer") as make_writer,
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=1),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_backend", return_value="cpu:gloo"),
            patch("torch.distributed.all_reduce", fake_all_reduce),
        ):
            returned = self.loader.load_model(self.vllm_config, _model_config(self.weights))
        return returned, created, load_weights.called, offload_closes, make_writer.return_value

    def test_every_rank_takes_the_fresh_path_when_one_restore_fails(self):
        # (this rank's restore fails, peers' flags, this rank's restored model is returned)
        cases = [
            (False, [1, 1], True),
            (False, [1, 0], False),
            (True, [1, 1], False),
        ]
        for local_restore_fails, peer_flags, expect_restored in cases:
            with self.subTest(local_restore_fails=local_restore_fails, peer_flags=peer_flags):
                model, created, fresh_path_taken, _, _ = self._load_model(local_restore_fails, peer_flags)
                self.assertEqual(len(created), 1 if expect_restored else 2)
                self.assertIs(model, created[0] if expect_restored else created[1])
                self.assertEqual(fresh_path_taken, not expect_restored)

    def test_abandoned_model_releases_its_host_offload(self):
        # (this rank's restore fails, peers' flags)
        cases = [
            (True, [1, 0]),
            (False, [1, 0]),
        ]
        for local_restore_fails, peer_flags in cases:
            with self.subTest(local_restore_fails=local_restore_fails):
                _, _, _, offload_closes, _ = self._load_model(local_restore_fails, peer_flags)
                # The abandoned model closes its tables once; the model that
                # is returned keeps them.
                self.assertEqual([close.call_count for close in offload_closes], [1, 0])

        _, _, _, offload_closes, _ = self._load_model(False, [1, 1])
        self.assertEqual([close.call_count for close in offload_closes], [0])

    def test_a_snapshot_that_dropped_unencodable_slots_is_not_published(self):
        # Restore would serve the fresh-load values of the dropped slots, so
        # the load path aborts the writer instead of publishing the manifest.
        _, _, _, _, writer = self._load_model(False, [1, 0], save_manifest={"unencodable_slots": 3})
        writer.abort.assert_called_once()
        writer.finish.assert_not_called()

    def test_a_snapshot_without_dropped_slots_is_published(self):
        _, _, _, _, writer = self._load_model(False, [1, 0], save_manifest={})
        writer.abort.assert_not_called()
        writer.finish.assert_called_once()


class TestSaveSnapshotKeepsSlotsWhoseNamesCollide(_SnapshotTestCase):
    def test_keys_that_stringify_alike_are_both_stored(self):
        model = torch.nn.Module()
        model.tables = {1: torch.ones(2), "1": torch.zeros(2)}
        with _single_rank():
            _, manifest = self.loader.save_snapshot(model)

        slots = [e for e in manifest["tensors"].values() if e.get("attr") == "tables"]
        self.assertEqual(len(slots), 2)
        self.assertNotEqual(slots[0]["path"], slots[1]["path"])

    def test_slots_under_unencodable_keys_mark_the_manifest_unpublishable(self):
        model = torch.nn.Module()
        model.tables = {object(): torch.ones(2)}
        with _single_rank():
            _, manifest = self.loader.save_snapshot(model)

        self.assertEqual(manifest["unencodable_slots"], 1)
        slots = [e for e in manifest["tensors"].values() if e.get("attr") == "tables"]
        self.assertEqual(len(slots), 0)


if __name__ == "__main__":
    unittest.main()
