# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.model_loader.bigtensorloader.bigtensorloader import BigTensorLoader


class TestSnapshotFingerprint(unittest.TestCase):
    def test_restore_requires_matching_weight_revision(self):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=False
            )
        )

        def fingerprint(revision):
            model = SimpleNamespace(model="org/model", dtype=torch.float32, quantization=None, revision=revision)
            return BigTensorLoader._fingerprint(config, model)

        with patch("torch.distributed.get_world_size", return_value=1):
            saved = fingerprint("v1")
            requested = fingerprint("v2")
            default = fingerprint(None)
            BigTensorLoader._check_fingerprint(saved, fingerprint("v1"), "0.json")

        # A manifest that predates the revision field can still serve an unpinned request.
        legacy = {k: v for k, v in default.items() if k != "revision"}
        BigTensorLoader._check_fingerprint(legacy, default, "0.json")
        for old in (saved, legacy, None):
            with self.subTest(saved=old), self.assertRaisesRegex(RuntimeError, "revision"):
                BigTensorLoader._check_fingerprint(old, requested, "0.json")
