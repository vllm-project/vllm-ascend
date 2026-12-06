# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of dispatch limits and allocation/stride contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_ascend.ops.tilelang.gdn.compiler import checked_path, digest
from vllm_ascend.ops.tilelang.gdn.integration import is_supported
from vllm_ascend.ops.tilelang.gdn.runtime import descriptors, physical_span
from vllm_ascend.ops.tilelang.gdn.specification import Specification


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
            checksum = digest(p)
            self.assertEqual(checked_path(root, "kernel.so", checksum), p)
            p.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                checked_path(root, "kernel.so", checksum)
            with self.assertRaises(ValueError):
                checked_path(root, "../outside.so", checksum)

    def test_qwen36_capacity_and_fragmentation(self):
        spec = Specification(value_heads=16, activation="silu", max_tokens=16384, max_chunks=384)
        lengths = [65] * 127 + [8129]
        cu = [0]
        for n in lengths:
            cu.append(cu[-1] + n)
        rows, offsets = descriptors(tuple(cu), 64, spec)
        self.assertEqual((cu[-1], len(rows), offsets[-1]), (16384, 382, 382))
        self.assertEqual(sum(r[2] for r in rows), 16384)
        with self.assertRaises(ValueError):
            Specification(value_heads=16, max_tokens=16384, max_chunks=256)
        with self.assertRaises(ValueError):
            descriptors((0, 16385), 64, spec)

    def test_qwen36_dispatch_and_norm_stride(self):
        spec = Specification(value_heads=16, activation="silu", max_tokens=16384, max_chunks=384)
        xs = self.inputs()
        for t in xs:
            t.shape = tuple(16 if n == 24 else n for n in t.shape)
        z = TensorMetadata((65, 16, 128), strides=(6144, 128, 1))
        w = TensorMetadata((128,))
        z.device = w.device = xs[0].device
        kw = dict(is_a3=True, eager=True, post_norm=True, z=z, weight=w, spec=spec)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, **kw), (True, "supported"))
        z._strides = (6144, 128, 2)
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, **kw), (False, "norm_stride"))

    def test_memory_profile_reserves_shared_workspace_for_both_specs(self):
        from unittest.mock import Mock, patch

        from vllm_ascend.ops.tilelang.gdn.integration import prepare_fused_prefill_workspace

        for hv, activation in [(16, "silu"), (24, "sigmoid")]:
            spec = Specification(value_heads=hv, activation=activation)
            config = SimpleNamespace(backend="tilelang_fused", artifact_dir="bundle", fuse_norm=True)
            runtime = Mock(descriptor_rings={})
            npu = SimpleNamespace(
                current_stream=lambda device: SimpleNamespace(stream_id=7),
                memory_allocated=lambda device: 0,
            )
            with (
                patch(
                    "vllm_ascend.ops.tilelang.gdn.integration.get_ascend_config",
                    return_value=SimpleNamespace(gdn_prefill_config=config),
                ),
                patch("vllm_ascend.ops.tilelang.gdn.integration.load_specification", return_value=spec),
                patch("vllm_ascend.ops.tilelang.gdn.integration.get_runtime", return_value=runtime) as get,
                patch("torch.npu", npu, create=True),
            ):
                prepare_fused_prefill_workspace("npu:0")
                prepare_fused_prefill_workspace("npu:0")
                get.assert_called_with(True, "bundle")
                runtime.prepare_workspace.assert_called_with("npu:0", 7)
                config.backend = "auto"
                get.reset_mock()
                prepare_fused_prefill_workspace("npu:0")
                get.assert_not_called()

    def test_core_norm_share_arena_and_external_output_is_lazy(self):
        from unittest.mock import patch

        from vllm_ascend.ops.tilelang.gdn.runtime import FusedGDNRuntime

        core, norm = (object.__new__(FusedGDNRuntime) for _ in range(2))
        root = str(id(core))
        for rt in (core, norm):
            rt.spec = Specification(value_heads=16, activation="silu", max_tokens=16384, max_chunks=384)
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
    def test_integration_uses_actual_hardware_eager_and_norm_contract(self):
        from unittest.mock import Mock, patch

        from vllm_ascend.ops.tilelang.gdn.integration import try_fused_prefill

        spec = Specification(value_heads=16, activation="silu")
        xs = TestFusedChunkGDN().inputs()
        for tensor in xs:
            tensor.shape = tuple(16 if n == 24 else n for n in tensor.shape)
        z, weight = TensorMetadata((65, 16, 128)), TensorMetadata((128,))
        z.device = weight.device = xs[0].device
        norm = SimpleNamespace(eps=1e-6, norm_before_gate=True, group_size=None, activation="swish", weight=weight)
        layer = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True), norm=norm)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        config = SimpleNamespace(artifact_dir="bundle", fuse_norm=True)
        profile = Mock()
        runtime = Mock(return_value=("output", "state"))
        module = "vllm_ascend.ops.tilelang.gdn.integration."
        with (
            patch(module + "get_ascend_config", return_value=SimpleNamespace(gdn_prefill_config=config)),
            patch(module + "load_specification", return_value=spec),
            patch(module + "get_current_hardware_profile", return_value=profile),
            patch(module + "get_runtime", return_value=runtime) as get,
        ):
            for hardware, eager in ((False, True), (True, False)):
                profile.supports.return_value = hardware
                layer.model_config.enforce_eager = eager
                self.assertIsNone(try_fused_prefill(layer, *xs, meta, None, z))
                get.assert_not_called()
            profile.supports.return_value = True
            layer.model_config.enforce_eager = True
            for activation, fused in (("swish", True), ("silu", True), ("sigmoid", False)):
                norm.activation = activation
                self.assertEqual(try_fused_prefill(layer, *xs, meta, None, z), ("output", "state", fused))
                get.assert_called_with(fused, "bundle")

    def test_397b_dispatch_requires_its_own_bundle(self):
        # Observed 397B config has global HK16/HV64: TP2=8/32, TP4=4/16.
        # This candidate supports TP2; other TP layouts still require qualification.
        spec = Specification(value_heads=32, activation="silu", max_tokens=16384, max_chunks=384)
        with self.assertRaisesRegex(ValueError, "Requires HK8"):
            Specification(key_heads=4, value_heads=16, activation="silu")
        xs = TestFusedChunkGDN().inputs()
        for tensor in xs:
            tensor.shape = tuple(32 if n == 24 else n for n in tensor.shape)
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        self.assertEqual(is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True, spec=spec), (True, "supported"))
        self.assertEqual(
            is_supported(*xs, 128**-0.5, meta, is_a3=True, eager=True, spec=Specification(value_heads=16)),
            (False, "heads_or_shape"),
        )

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
        rt.spec = Specification(value_heads=16)
        rt.views, rt.entries = OrderedDict(), {}
        arenas = []
        for fill in (1, 2):
            buffers = {"Q": torch.empty(1)}
            for name, heads, tail in [
                ("QP", 8, (64, 128)),
                ("KP", 8, (64, 128)),
                ("U", 16, (64, 128)),
                ("W", 16, (64, 128)),
                ("GC", 16, (64,)),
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

    def test_task_partition_and_raw_workspace_boundaries(self):
        # Oracle covers every (chunk, global V-head) once, including tail waves.
        for hv in (16, 24, 32):
            spec = Specification(value_heads=hv)
            khs, vhs = spec.key_heads_per_task, spec.value_heads_per_task
            self.assertEqual((khs, vhs), {16: (4, 8), 24: (2, 6), 32: (2, 8)}[hv])
            raw_bytes = 24 * vhs * 64 * 128 * 2 * 2
            self.assertEqual(raw_bytes, (4.5 if hv == 24 else 6) * 1024**2)
            for nc in (0, 1, 24, 25, 257, 384):
                actual = []
                tasks = nc * (8 // khs)
                for block in range(24):
                    for work in range((tasks + 23) // 24):
                        task = block + work * 24
                        if task >= tasks:
                            continue
                        chunk, group = divmod(task, 8 // khs)
                        for window in range(spec.windows_per_task):
                            for vid in (0, 1):
                                for lane in range(spec.value_heads_per_window):
                                    key_head = 2 * window + vid if spec.ratio == 2 else vid
                                    sibling = 2 * window + lane if spec.ratio == 4 else lane
                                    local_head = key_head * spec.ratio + sibling
                                    self.assertEqual(local_head // spec.ratio, key_head)
                                    self.assertLess(local_head, vhs)
                                    actual.append((chunk, group * vhs + local_head))
                self.assertEqual(sorted(actual), [(c, h) for c in range(nc) for h in range(hv)])

    def test_ratio4_window_gate_columns_and_head_ownership(self):
        spec = Specification(value_heads=32, activation="silu")
        self.assertEqual((spec.key_heads_per_task, spec.value_heads_per_window, spec.windows_per_task), (2, 2, 2))
        gates = torch.arange(64 * 32).reshape(64, 32)
        for group in range(4):
            order = []
            # Each AIV scans four sibling columns once, then gathers two per window.
            padded = [torch.zeros(64, 8, dtype=torch.int64) for _ in range(2)]
            for vid in range(2):
                head = group * 8 + vid * 4
                padded[vid][:, :4] = gates[:, head : head + 4].cumsum(0)
            for window in range(2):
                for vid in range(2):
                    for lane in range(2):
                        local = vid * 4 + window * 2 + lane
                        order.append(local)
                        self.assertTrue(
                            torch.equal(padded[vid][:, window * 2 + lane], gates[:, group * 8 + local].cumsum(0))
                        )
            self.assertEqual(order, [0, 1, 4, 5, 2, 3, 6, 7])


if __name__ == "__main__":
    unittest.main()
