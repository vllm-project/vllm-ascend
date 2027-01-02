# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils.cpp_extension import load


class TestDSSampleMeta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # CPU CI skips the Ascend extension build. Compile only the portable
        # production Meta helper and register it under a test-only namespace.
        test_file = Path(__file__).resolve()
        include_dir = test_file.parents[3] / "csrc" / "kernels"
        load(
            name="ds_sample_meta_test",
            sources=[str(test_file.with_name("ds_sample_meta_registration.cpp"))],
            extra_include_paths=[str(include_dir)],
            is_python_module=False,
            with_cuda=False,
        )

    def test_meta_shapes_and_dtypes(self):
        logits = torch.empty((4, 1024), device="meta", dtype=torch.bfloat16)
        for out_int64, expected_dtype in ((True, torch.int64), (False, torch.int32)):
            with self.subTest(out_int64=out_int64):
                sampled, probs = torch.ops._ds_sample_meta_test.ds_sample(logits, out_int64)
                self.assertEqual(sampled.shape, (4,))
                self.assertEqual(sampled.dtype, expected_dtype)
                self.assertEqual(probs.shape, (4,))
                self.assertEqual(probs.dtype, torch.float32)

    def test_fake_tensor_keeps_batch_symbolic(self):
        real_logits = torch.empty((4, 1024), dtype=torch.float32)
        with FakeTensorMode(shape_env=ShapeEnv()) as mode:
            logits = mode.from_tensor(real_logits, static_shapes=False)
            sampled, probs = torch.ops._ds_sample_meta_test.ds_sample(logits, True)

        for output, expected_dtype in ((sampled, torch.int64), (probs, torch.float32)):
            self.assertEqual(output.ndim, 1)
            self.assertIsInstance(output.shape[0], torch.SymInt)
            self.assertEqual(output.shape[0].node.expr, logits.shape[0].node.expr)
            self.assertEqual(output.dtype, expected_dtype)
            self.assertEqual(output.device, real_logits.device)
