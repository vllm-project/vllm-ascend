# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of dispatch limits and allocation/stride contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_ascend.ops.tilelang.gdn.compiler import checked_path, digest
from vllm_ascend.ops.tilelang.gdn.runtime import descriptors, physical_span
from vllm_ascend.ops.tilelang.gdn.specification import Specification, is_supported


class TensorMetadata:
    def __init__(self, shape, dtype=torch.bfloat16, strides=None):
        self.shape, self.dtype = shape, dtype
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
    def inputs(
        self,
    ) -> tuple[TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata]:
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
        q, k, v, g, beta, state = tensors
        return q, k, v, g, beta, state

    def test_dispatch_and_fallback(self):
        xs = self.inputs()
        meta = SimpleNamespace(cu_seqlens_host=(0, 65), head_sharded_pcp=False)
        self.assertTrue(is_supported(*xs, 128**-0.5, meta)[0])
        meta.head_sharded_pcp = True
        self.assertFalse(is_supported(*xs, 128**-0.5, meta)[0])
        meta.head_sharded_pcp = False
        xs[-1].dtype = torch.bfloat16
        self.assertFalse(is_supported(*xs, 128**-0.5, meta)[0])

    def test_nonunit_inner_stride_rejected(self):
        xs = self.inputs()
        xs[0]._strides = (65 * 8 * 256, 8 * 256, 256, 2)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        self.assertEqual(is_supported(*xs, 128**-0.5, meta), (False, "last_stride"))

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
            checksum = digest(p)
            self.assertEqual(checked_path(root, "kernel.so", checksum), p)
            p.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                checked_path(root, "kernel.so", checksum)
            with self.assertRaises(ValueError):
                checked_path(root, "../outside.so", checksum)

    def test_capacity_and_fragmentation(self):
        spec = Specification(max_tokens=16384, max_chunks=384)
        lengths = [65] * 127 + [8129]
        cu = [0]
        for n in lengths:
            cu.append(cu[-1] + n)
        rows, offsets = descriptors(tuple(cu), 64, spec)
        self.assertEqual((cu[-1], len(rows), offsets[-1]), (16384, 382, 382))
        self.assertEqual(sum(r[2] for r in rows), 16384)
        with self.assertRaises(ValueError):
            Specification(max_tokens=16384, max_chunks=256)
        with self.assertRaises(ValueError):
            descriptors((0, 16385), 64, spec)

    def test_other_model_specializations_rejected(self):
        for kwargs in (
            dict(value_heads=16),
            dict(value_heads=32),
            dict(key_heads=4),
            dict(activation="silu"),
            dict(activation="swish"),
        ):
            with self.assertRaises(ValueError):
                Specification(**kwargs)

    def test_next_head_mapping_and_compact_raw(self):
        from vllm_ascend.ops.tilelang.gdn.specification import KEY_HEADS_PER_TASK, VALUE_HEADS_PER_KEY

        self.assertEqual(KEY_HEADS_PER_TASK * VALUE_HEADS_PER_KEY, 6)
        self.assertEqual(24 * 6 * 64 * 128 * 2 * 2, 4718592)
        for nc in (0, 1, 24, 25, 256):
            actual: list[tuple[int, int]] = []
            for block in range(24):
                for wave in range((nc * 4 + 23) // 24):
                    task = block + wave * 24
                    if task < nc * 4:
                        chunk, group = divmod(task, 4)
                        actual.extend((chunk, group * 6 + h) for h in (0, 1, 3, 4, 2, 5))
            self.assertEqual(sorted(actual), [(c, h) for c in range(nc) for h in range(24)])

    def test_norm_stride_contract(self):
        xs = self.inputs()
        z = TensorMetadata((65, 24, 128), strides=(6144, 128, 1))
        w = TensorMetadata((128,))
        z.device = w.device = xs[0].device
        kw = dict(post_norm=True, z=z, weight=w)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, **kw), (True, "supported"))
        z._strides = (6144, 128, 2)
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, **kw), (False, "norm_stride"))

    def test_core_norm_share_arena_and_external_output_is_lazy(self):
        from unittest.mock import patch

        from vllm_ascend.ops.tilelang.gdn.runtime import FusedGDNRuntime

        core, norm = (object.__new__(FusedGDNRuntime) for _ in range(2))
        root = str(id(core))
        for rt in (core, norm):
            rt.spec = Specification(max_tokens=16384, max_chunks=384)
            rt.root = Path(root)
            rt.entry = {"outputs": []}
        # Suppress masks and device APIs: exercise reuse/allocation with CPU storage.
        core.arenas[("cpu", 7)] = {}
        self.assertIs(core.arena("cpu", 7, False), norm.arena("cpu", 7, False))
        self.assertNotIn("O", core.arenas[("cpu", 7)])
        with patch("torch.empty", return_value=torch.empty(1)) as alloc:
            norm.arena("cpu", 7, True)
            core.arena("cpu", 7, True)
            alloc.assert_called_once()


class TestG0Workspace(unittest.TestCase):
    def test_manager_scopes_and_locked_growth(self):
        from unittest.mock import patch

        from vllm_ascend.ops.tilelang.gdn.runtime import FusedGDNRuntime

        class Manager:
            def __init__(self):
                self.scope = 0
                self.locked = False
                self.pools = {}

            def is_locked(self):
                return self.locked

            def get_persistent_resource(self, key, factory):
                key = (self.scope, key)
                if key not in self.pools:
                    if self.locked:
                        raise RuntimeError("not warmed up")
                    self.pools[key] = factory()
                return self.pools[key]

        manager = Manager()
        a, b = (object.__new__(FusedGDNRuntime) for _ in range(2))
        a.root = b.root = Path("same-bundle")
        with patch("vllm_ascend.ops.tilelang.gdn.runtime.workspace_manager", return_value=manager):
            self.assertIs(a.arenas, b.arenas)
            scope0 = a.arenas
            manager.scope = 1
            self.assertIsNot(scope0, b.arenas)
            self.assertIs(a.arenas, b.arenas)
            a.arenas[("cpu", 7)] = {}
            manager.locked = True
            self.assertIs(a.arena("cpu", 7, False), b.arena("cpu", 7, False))
            with self.assertRaisesRegex(RuntimeError, "Warm up"):
                a.arena("cpu", 8, False)
            with self.assertRaisesRegex(RuntimeError, "Warm up"):
                a.descriptor_ring("cpu", 8)
            with self.assertRaisesRegex(RuntimeError, "Warm up"):
                a.arena("cpu", 7, True)

    def test_prepared_views_do_not_cross_workspace_owners(self):
        from collections import OrderedDict
        from unittest.mock import patch

        from vllm_ascend.ops.tilelang.gdn.runtime import FusedGDNRuntime

        rt = object.__new__(FusedGDNRuntime)
        rt.spec = Specification()
        rt.views, rt.entries = OrderedDict(), {}
        arenas = []
        for fill in (1, 2):
            buffers = {"Q": torch.empty(1)}
            for name, heads, tail in [
                ("QP", 8, (64, 128)),
                ("KP", 8, (64, 128)),
                ("U", 24, (64, 128)),
                ("W", 24, (64, 128)),
                ("GC", 24, (64,)),
            ]:
                buffers[name] = torch.full((heads, 2, *tail), fill)
            arenas.append(buffers)
        npu = SimpleNamespace(current_stream=lambda device: SimpleNamespace(stream_id=7))
        with patch("torch.npu", npu, create=True):
            for fill, arena in zip((1, 2), arenas):
                buffers = dict(arena)
                rt.launch(buffers, {"nc": 1})
                self.assertTrue(torch.all(buffers["QP"] == fill))
                self.assertEqual(buffers["QP"].data_ptr(), arena["QP"].data_ptr())
        self.assertEqual(len(rt.views), 2)


if __name__ == "__main__":
    unittest.main()
