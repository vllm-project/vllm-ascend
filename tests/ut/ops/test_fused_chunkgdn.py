# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of dispatch limits and allocation/stride contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_ascend.ops.tilelang.gdn.artifacts import checked_path, sha256
from vllm_ascend.ops.tilelang.gdn.capabilities import is_supported
from vllm_ascend.ops.tilelang.gdn.runtime import descriptors, physical_span


class TensorMetadata:
    def __init__(self, shape, dtype=torch.bfloat16, strides=None):
        self.shape, self.dtype, self.device = shape, dtype, "npu"
        self.device = SimpleNamespace(type="npu")
        self._strides = strides

    def stride(self):
        if self._strides is not None:
            return self._strides
        result, size = [], 1
        for length in reversed(self.shape):
            result.append(size)
            size *= length
        return tuple(reversed(result))

    def is_contiguous(self):
        return self._strides is None


class TestFusedChunkGDN(unittest.TestCase):
    def inputs(self):
        tensors = [
            TensorMetadata(shape, dtype)
            for shape, dtype in [
                ((1, 65, 8, 128), torch.bfloat16),
                ((1, 65, 8, 128), torch.bfloat16),
                ((1, 65, 24, 128), torch.bfloat16),
                ((1, 65, 24), torch.float32),
                ((1, 65, 24), torch.bfloat16),
                ((1, 24, 128, 128), torch.float32),
            ]
        ]
        for tensor in tensors:
            tensor.device = tensors[0].device
        return tensors

    def test_dispatch_and_fallback(self):
        xs = self.inputs()
        meta = SimpleNamespace(cu_seqlens_host=(0, 65), head_sharded_pcp=False)
        self.assertTrue(is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True)[0])
        for options in ({"is_a3": False, "eager": True}, {"is_a3": True, "eager": False}):
            self.assertFalse(is_supported(*xs, 128**-0.5, meta, **options)[0])
        meta.head_sharded_pcp = True
        self.assertFalse(is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True)[0])
        meta.head_sharded_pcp = False
        xs[-1].dtype = torch.bfloat16
        self.assertFalse(is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True)[0])

    def test_nonunit_inner_stride_rejected(self):
        xs = self.inputs()
        xs[0]._strides = (65 * 8 * 256, 8 * 256, 256, 2)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True), (False, "last_stride"))

    def test_empty_tail_and_capacity(self):
        rows, offsets = descriptors((0, 0, 63, 127, 192), 64)
        self.assertEqual(rows, [(1, 0, 63), (2, 63, 64), (3, 127, 64), (3, 191, 1)])
        self.assertEqual(offsets, [0, 0, 1, 2, 4])
        self.assertEqual(descriptors((0, 0, 0), 64), ([], [0, 0, 0]))
        for boundaries in ((0, 8193), tuple(range(130)), (0, 3, 2), (1, 4)):
            with self.assertRaises(ValueError):
                descriptors(boundaries, 64)

    def test_head_major_strides(self):
        x = torch.empty(1, 8, 65, 128).transpose(1, 2)
        self.assertEqual(physical_span(x, 8, 128), (128, 65 * 128, 8 * 65 * 128))
        with self.assertRaises(ValueError):
            physical_span(x[..., ::2], 8, 64)

    def test_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            p = root / "kernel.so"
            p.write_bytes(b"test artifact")
            checksum = sha256(p)
            self.assertEqual(checked_path(root, "kernel.so", checksum), p)
            p.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                checked_path(root, "kernel.so", checksum)
            with self.assertRaises(ValueError):
                checked_path(root, "../outside.so", checksum)


if __name__ == "__main__":
    unittest.main()
