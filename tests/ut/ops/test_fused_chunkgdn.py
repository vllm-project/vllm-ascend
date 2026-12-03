# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of dispatch limits and allocation/stride contracts."""

import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_ascend.ops.tilelang.gdn.compiler import apply_schedule, checked_path, digest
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
        self, key_heads=8, value_heads=24
    ) -> tuple[TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata, TensorMetadata]:
        tensors = [
            TensorMetadata(shape, dtype)
            for shape, dtype in [
                ((1, 65, key_heads, 128), torch.bfloat16),
                ((1, 65, key_heads, 128), torch.bfloat16),
                ((1, 65, value_heads, 128), torch.bfloat16),
                ((1, 65, value_heads), torch.float32),
                ((1, 65, value_heads), torch.bfloat16),
                ((1, value_heads, 128, 128), torch.float32),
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
                patch("vllm_ascend.ops.tilelang.gdn.integration.can_use_fused_prefill_mode", return_value=True) as mode,
                patch("torch.npu", npu, create=True),
            ):
                prepare_fused_prefill_workspace("npu:0", config)
                prepare_fused_prefill_workspace("npu:0", config)
                get.assert_called_with(True, "bundle")
                runtime.prepare_workspace.assert_called_with("npu:0", 7)
                get.reset_mock()
                mode.return_value = False
                prepare_fused_prefill_workspace("npu:0", config)
                get.assert_not_called()
                config.backend = "auto"
                mode.return_value = True
                prepare_fused_prefill_workspace("npu:0", config)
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

    def test_rank_local_dispatch_requires_matching_bundle(self):
        meta = SimpleNamespace(cu_seqlens_host=(0, 65))
        for (global_hv, activation), tp in product(
            ((32, "silu"), (48, "silu"), (64, "silu"), (48, "sigmoid")), (1, 2, 4, 8)
        ):
            with self.subTest(global_hv=global_hv, activation=activation, tp=tp):
                hk, hv = 16 // tp, global_hv // tp
                xs = TestFusedChunkGDN().inputs(hk, hv)
                spec = Specification(key_heads=hk, value_heads=hv, activation=activation)
                kw = dict(is_a3=True, eager=True)
                self.assertEqual(is_supported(*xs, 128**-0.5, meta, spec=spec, **kw), (True, "supported"))
                wrong_hk = 8 if hk != 8 else 16
                other_rank = Specification(key_heads=wrong_hk, value_heads=wrong_hk * spec.ratio, activation=activation)
                self.assertEqual(is_supported(*xs, 128**-0.5, meta, spec=other_rank, **kw), (False, "heads_or_shape"))

        for hk, hv in ((1, 3), (0, 0), (3, 6), (4, 9), (4, 20)):
            with self.subTest(hk=hk, hv=hv), self.assertRaises(ValueError):
                Specification(key_heads=hk, value_heads=hv)

    def test_prepare_cube_uses_rank_local_geometry(self):
        # Simulate only the pinned compiler anchors. Exercise the real C++ injection.
        stub = (
            'extern "C" __global__ void main() { if ASCEND_IS_AIC {} if ASCEND_IS_AIC {'
            "CrossCoreWaitFlag(0); gemm_v0<x>(); CrossCoreWaitFlag(2); CrossCoreWaitFlag(3); }}"
        )
        for hk, ratio in product((2, 4, 8, 16), (2, 3, 4)):
            with self.subTest(hk=hk, ratio=ratio):
                cpp = apply_schedule(stub, ratio, hk)
                task_heads = 4 if ratio == 2 and hk >= 4 else 2
                self.assertIn(f"constexpr int kRatio = {ratio};", cpp)
                self.assertIn(f"constexpr int kKeyHeads = {hk};", cpp)
                self.assertIn(f"constexpr int kKeyHeadsPerTask = {task_heads};", cpp)
        self.assertEqual(apply_schedule(stub), apply_schedule(stub, 3, 8))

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
        for hk, ratio in product((2, 4, 8, 16), (2, 3, 4)):
            hv = hk * ratio
            spec = Specification(key_heads=hk, value_heads=hv)
            khs, vhs = spec.key_heads_per_task, spec.value_heads_per_task
            expected_khs = 4 if ratio == 2 and hk >= 4 else 2
            self.assertEqual((khs, vhs), (expected_khs, expected_khs * ratio))
            raw_bytes = 24 * vhs * 64 * 128 * 2 * 2
            self.assertEqual(raw_bytes, {4: 3, 6: 4.5, 8: 6}[vhs] * 1024**2)
            for nc in (0, 1, 24, 25, 257, 384):
                actual = []
                tasks = nc * (hk // khs)
                for block in range(24):
                    for work in range((tasks + 23) // 24):
                        task = block + work * 24
                        if task >= tasks:
                            continue
                        chunk, group = divmod(task, hk // khs)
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

    def test_aligned_gate_rows_and_gather_columns(self):
        for hk, ratio, valid in product((2, 4, 8, 16), (2, 3, 4), (1, 63, 64)):
            spec = Specification(key_heads=hk, value_heads=hk * ratio)
            lanes, windows = spec.value_heads_per_window, spec.windows_per_task
            stride = spec.value_head_window_stride
            width = (windows - 1) * stride + lanes
            gates = torch.arange(valid * spec.value_heads).reshape(valid, spec.value_heads)
            for hb in range(0, spec.value_heads, spec.value_heads_per_task):
                for vid in (0, 1):
                    first = hb + vid * ratio
                    self.assertLessEqual(first + width, hb + spec.value_heads_per_task)
                    self.assertLessEqual(width, 8)  # one 32-byte FP32 gate row
                    padded = torch.zeros(64, 8, dtype=torch.int64)
                    padded[:valid, :width] = gates[:, first : first + width]
                    prefix = padded.cumsum(0)
                    for window, lane in product(range(windows), range(lanes)):
                        column = window * stride + lane
                        key = vid + (2 * window if ratio == 2 else 0)
                        sibling = lane + (2 * window if ratio == 4 else 0)
                        head = hb + key * ratio + sibling
                        self.assertEqual(first + column, head)
                        self.assertTrue(torch.equal(prefix[:valid, column], gates[:, head].cumsum(0)))


if __name__ == "__main__":
    unittest.main()
