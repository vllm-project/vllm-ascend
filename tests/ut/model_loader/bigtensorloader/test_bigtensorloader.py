# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot decisions that need no device: the load path is chosen by the
whole engine, and the snapshot namespace follows the checkpoint.

* A rank that restored its snapshot may not return while a peer falls back to
  the fresh path. Agreeing on snapshot files alone leaves that case open.
* Two revisions of one model share every config field, so a snapshot saved
  from one revision must not be restored for the other.
"""

import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
        manifest, blob = self._paths_for(model_config)
        os.makedirs(os.path.dirname(manifest))
        for path in (manifest, blob):
            with open(path, "wb"):
                pass

    def _finds_snapshot(self, model_config) -> bool:
        with _single_rank():
            fingerprint = BigTensorLoader._fingerprint(self.vllm_config, model_config)
            return self.loader._has_snapshot(fingerprint)


class TestSnapshotNamespaceFollowsCheckpoint(_SnapshotTestCase):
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


class TestLoadPathIsChosenByTheWholeEngine(_SnapshotTestCase):
    def setUp(self):
        super().setUp()
        # Every rank has its snapshot files, so the existence check passes on all.
        self._save_placeholder_snapshot(_model_config(self.weights))

    def _load_model(self, local_restore_fails: bool, peer_flags: list[int]):
        """Run ``load_model`` as one rank among simulated peers.

        ``peer_flags`` is the peers' answer to each collective in call order:
        first "my snapshot files exist", then "my restore succeeded".
        """
        created: list[torch.nn.Module] = []

        def fake_initialize_model(**_kwargs):
            created.append(torch.nn.Module())
            return created[-1]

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
            patch.object(self.loader, "save_snapshot", return_value=(0, {})),
            patch.object(self.loader, "_make_snapshot_writer"),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=1),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_reduce", fake_all_reduce),
        ):
            returned = self.loader.load_model(self.vllm_config, _model_config(self.weights))
        return returned, created, load_weights.called

    def test_every_rank_takes_the_fresh_path_when_one_restore_fails(self):
        # (this rank's restore fails, peers' flags, this rank's restored model is returned)
        cases = [
            (False, [1, 1], True),
            (False, [1, 0], False),
            (True, [1, 1], False),
        ]
        for local_restore_fails, peer_flags, expect_restored in cases:
            with self.subTest(local_restore_fails=local_restore_fails, peer_flags=peer_flags):
                model, created, fresh_path_taken = self._load_model(local_restore_fails, peer_flags)
                self.assertEqual(len(created), 1 if expect_restored else 2)
                self.assertIs(model, created[0] if expect_restored else created[1])
                self.assertEqual(fresh_path_taken, not expect_restored)


if __name__ == "__main__":
    unittest.main()
