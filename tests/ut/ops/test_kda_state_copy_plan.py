# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the KDA state-copy capability predicate and metadata.

The launch paths need real NPU caches and are covered by the e2e triton suites;
these unit tests pin the layout predicate, the cache signature contract and the
buffer canonicalization rules that select between the fused and fallback plans.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops import kda_state_copy_plan as plan


class _FakeState:
    """Metadata-only stand-in for a bound NPU cache tensor."""

    def __init__(self, shape, stride, dtype=torch.float32, device="npu:0", data_ptr=4096):
        self.shape = tuple(shape)
        self._stride = tuple(stride)
        self.dtype = dtype
        self.device = torch.device(device)
        self._data_ptr = data_ptr

    @property
    def ndim(self):
        return len(self.shape)

    def stride(self, *dims):
        return self._stride[dims[0]] if dims else self._stride

    def data_ptr(self):
        return self._data_ptr

    def element_size(self):
        return torch.empty(0, dtype=self.dtype).element_size()


class TestSupportsKdaStateCopy(unittest.TestCase):
    def _supports(self, state):
        with patch.object(plan, "is_950", return_value=True):
            return plan.supports_kda_state_copy(state)

    def test_accepts_dense_fp32_and_bf16_pages_with_gaps(self):
        # (N, H, V, K); stride(0) may exceed the payload (page gaps are legal).
        self.assertTrue(self._supports(_FakeState((2, 4, 16, 16), (2048, 256, 16, 1))))
        self.assertTrue(self._supports(_FakeState((2, 4, 16, 16), (1024, 256, 16, 1), dtype=torch.bfloat16)))
        # Singleton dimensions keep a non-unit stride.
        self.assertTrue(self._supports(_FakeState((2, 1, 16, 16), (1024, 1, 16, 1))))

    def test_rejects_unsupported_devices_and_dtypes(self):
        shape, stride = (2, 4, 16, 16), (1024, 256, 16, 1)
        self.assertFalse(plan.supports_kda_state_copy(_FakeState(shape, stride, device="cpu")))
        with patch.object(plan, "is_950", return_value=False):
            self.assertFalse(plan.supports_kda_state_copy(_FakeState(shape, stride)))
        self.assertFalse(self._supports(_FakeState(shape, stride, dtype=torch.float16)))

    def test_rejects_bad_rank_empty_and_strided_layouts(self):
        # Rank other than [N, H, V, K].
        self.assertFalse(self._supports(_FakeState((4, 16, 16), (256, 16, 1))))
        # Empty page count or zero-sized inner dimension.
        self.assertFalse(self._supports(_FakeState((0, 4, 16, 16), (1024, 256, 16, 1))))
        self.assertFalse(self._supports(_FakeState((2, 0, 16, 16), (1024, 256, 16, 1))))
        # Non-dense inner payload and overlapping pages.
        self.assertFalse(self._supports(_FakeState((2, 4, 16, 16), (1024, 256, 16, 2))))
        self.assertFalse(self._supports(_FakeState((2, 4, 16, 16), (512, 256, 16, 1))))


class TestCacheSignature(unittest.TestCase):
    def test_signature_tracks_layout_and_alignment_not_contents(self):
        state = _FakeState((2, 4, 16, 16), (1024, 256, 16, 1), data_ptr=4096)
        # A rebind at the same alignment class keeps the signature stable.
        same = _FakeState((2, 4, 16, 16), (1024, 256, 16, 1), data_ptr=4096 + 32)
        self.assertEqual(plan.cache_signature(state), plan.cache_signature(same))
        # A different alignment class changes it.
        misaligned = _FakeState((2, 4, 16, 16), (1024, 256, 16, 1), data_ptr=4100)
        self.assertNotEqual(plan.cache_signature(state), plan.cache_signature(misaligned))
        # Different strides or page counts change it.
        gapped = _FakeState((2, 4, 16, 16), (2048, 256, 16, 1))
        self.assertNotEqual(plan.cache_signature(state), plan.cache_signature(gapped))
        other_pages = _FakeState((4, 4, 16, 16), (1024, 256, 16, 1))
        self.assertNotEqual(plan.cache_signature(state), plan.cache_signature(other_pages))


class TestCanonicalBuffers(unittest.TestCase):
    def test_converts_mismatched_dtype(self):
        source = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        result = plan._canonical(source, torch.int64, torch.device("cpu"))
        self.assertEqual(result.dtype, torch.int64)
        self.assertTrue(torch.equal(result, source.to(torch.int64)))

    def test_aligned_contiguous_buffer_is_returned_unchanged(self):
        source = torch.arange(8, dtype=torch.int32)
        # The fast path must not copy when layout and alignment already match.
        self.assertIs(plan._canonical(source, torch.int32, torch.device("cpu")), source)

    def test_copies_non_contiguous_and_misaligned_views(self):
        base = torch.arange(8, dtype=torch.int32)
        strided = base[::2]
        result = plan._canonical(strided, torch.int32, torch.device("cpu"))
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.equal(result, strided))

        # A 4-byte offset inside an aligned allocation is misaligned.
        misaligned = base[1:3]
        result = plan._canonical(misaligned, torch.int32, torch.device("cpu"))
        self.assertEqual(result.data_ptr() % 16, 0)
        self.assertTrue(torch.equal(result, misaligned))

    def test_singleton_vector_stride_is_normalized(self):
        rows = torch.arange(4, dtype=torch.int32).reshape(2, 2)
        singleton = rows[1:2, 0]  # contiguous, but stride(0) == 2
        self.assertTrue(singleton.is_contiguous())
        result = plan._canonical(singleton, torch.int32, torch.device("cpu"), vector=True)
        self.assertEqual(result.stride(0), 1)
        self.assertTrue(torch.equal(result, singleton))


class _FakeCompiled:
    """Records launch grid/args instead of touching a Triton executor."""

    def __init__(self, calls):
        self._calls = calls

    def __getitem__(self, grid):
        def launch(*args):
            self._calls.append((grid, args))

        return launch


class _FakeKernelOwner:
    """Stand-in for the JitWarmup-registered kernel owner."""

    def __init__(self):
        self.calls = []
        self.keys = []

    def executor(self, compile_key):
        self.keys.append(compile_key)
        return _FakeCompiled(self.calls), ()


def _make_fused_plan(state, *, sealed=True, max_selected=8):
    """Bind launch metadata for :meth:`KDAStateCopyPlan` without JIT work."""
    plan_obj = object.__new__(plan.KDAStateCopyPlan)
    plan_obj._sealed = sealed
    plan_obj._signature = plan.cache_signature(state)
    plan_obj._max_selected = max_selected
    plan_obj._configuration = plan._configuration()
    payload = 1
    for size in state.shape[1:]:
        payload *= size
    plan_obj._payload = payload
    plan_obj._scalars = (state.shape[0], state.stride()[0], payload, 1)
    plan_obj._tiles = (payload + plan.DEFAULT_KDA_BLOCK_SIZE - 1) // plan.DEFAULT_KDA_BLOCK_SIZE
    plan_obj._compile_keys = {
        (torch.int32, False): "k32",
        (torch.int64, False): "k64",
        (torch.int32, True): "kt32",
        (torch.int64, True): "kt64",
    }
    plan_obj._kernel = _FakeKernelOwner()
    plan_obj._layer_name = "layer0"
    return plan_obj


class TestKDAStateCopyPlanIndices(unittest.TestCase):
    def _state(self):
        return torch.zeros(4, 2, 4, 4)

    def test_requires_seal_before_serving(self):
        state = self._state()
        plan_obj = _make_fused_plan(state, sealed=False)
        with self.assertRaisesRegex(RuntimeError, "must be sealed"):
            plan_obj._indices(state, torch.tensor([0, 1], dtype=torch.int32))

    def test_rejects_unprepared_cache_layout(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        rebound = torch.zeros(5, 2, 4, 4)  # different page count
        with self.assertRaisesRegex(RuntimeError, "unprepared KDA cache layout"):
            plan_obj._indices(rebound, torch.tensor([0], dtype=torch.int64))

    def test_rejects_hooks_installed_after_seal(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        hooks = SimpleNamespace(pre_run_hooks=[object()])
        with patch.object(plan, "_kda_state_copy_kernel", hooks):
            with self.assertRaisesRegex(RuntimeError, "hooks changed after seal"):
                plan_obj._indices(state, torch.tensor([0], dtype=torch.int32))

    def test_rejects_invalid_index_metadata(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        # Rank other than a flat vector.
        with self.assertRaisesRegex(RuntimeError, "INT32/INT64 vector"):
            plan_obj._indices(state, torch.tensor([[0, 1], [2, 3]]))
        # Unsupported dtype.
        with self.assertRaisesRegex(RuntimeError, "INT32/INT64 vector"):
            plan_obj._indices(state, torch.tensor([0.0]))
        # Indices must live on the bound cache device.
        with self.assertRaisesRegex(RuntimeError, "INT32/INT64 vector"):
            plan_obj._indices(state, torch.zeros(2, dtype=torch.int64, device="meta"))

    def test_rejects_selection_above_scheduler_limit(self):
        state = self._state()
        plan_obj = _make_fused_plan(state, max_selected=2)
        with self.assertRaisesRegex(RuntimeError, "exceeds scheduler"):
            plan_obj._indices(state, torch.arange(3, dtype=torch.int32))

    def test_aligned_contiguous_indices_returned_unchanged(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        indices = torch.tensor([1, 0], dtype=torch.int64)
        self.assertIs(plan_obj._indices(state, indices), indices)

    def test_non_contiguous_indices_are_normalized(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        base = torch.arange(8, dtype=torch.int32)
        strided = base[::2]
        result = plan_obj._indices(state, strided)
        self.assertEqual(result.stride(0), 1)
        self.assertEqual(result.dtype, torch.int32)
        self.assertTrue(torch.equal(result, strided))


class TestKDAStateCopyPlanLaunches(unittest.TestCase):
    def _state(self):
        return torch.zeros(4, 2, 4, 4)

    def test_gather_defaults_flags_to_all_true(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        indices = torch.tensor([2, 0], dtype=torch.int64)
        packed = plan_obj.gather(state, indices, None)
        self.assertEqual(packed.shape, (2, *state.shape[1:]))
        owner = plan_obj._kernel
        # int64 + gather selects the fused key variant.
        self.assertEqual(owner.keys, ["k64"])
        grid, args = owner.calls[0]
        self.assertEqual(grid, (2, plan_obj._tiles, 1))
        # to_cache=False: slot 3 carries the derived BOOL flags, not indices.
        self.assertEqual(args[3].dtype, torch.bool)
        self.assertTrue(torch.equal(args[3], torch.ones(2, dtype=torch.bool)))
        # Trailing launch constants: cache scalars plus the to_cache marker 1.
        self.assertEqual(args[4:8], plan_obj._scalars)
        self.assertEqual(args[8], 1)

    def test_gather_reshapes_flag_matrix_and_validates_count(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        indices = torch.tensor([2, 0], dtype=torch.int32)
        plan_obj.gather(state, indices, torch.tensor([[True, False]]))
        _, args = plan_obj._kernel.calls[0]
        self.assertTrue(torch.equal(args[3], torch.tensor([True, False])))
        with self.assertRaisesRegex(RuntimeError, "must match the selected count"):
            plan_obj.gather(state, indices, torch.ones(3, dtype=torch.bool))

    def test_empty_selection_skips_launch(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        packed = plan_obj.gather(state, torch.zeros(0, dtype=torch.int32), None)
        self.assertEqual(packed.shape[0], 0)
        self.assertEqual(plan_obj._kernel.calls, [])

    def test_scatter_rejects_mismatched_payload(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        indices = torch.tensor([1], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "must match the selected count"):
            plan_obj.scatter(state, torch.zeros(2, *state.shape[1:]), indices)
        with self.assertRaisesRegex(RuntimeError, "must match the selected count"):
            plan_obj.scatter(state, torch.zeros(1, *state.shape[1:], device="meta"), indices)

    def test_scatter_casts_payload_and_binds_indices_slot(self):
        state = self._state()
        plan_obj = _make_fused_plan(state)
        indices = torch.tensor([1], dtype=torch.int32)
        packed = torch.zeros(1, *state.shape[1:], dtype=torch.float16)
        plan_obj.scatter(state, packed, indices)
        owner = plan_obj._kernel
        self.assertEqual(owner.keys, ["kt32"])
        grid, args = owner.calls[0]
        self.assertEqual(grid, (1, plan_obj._tiles, 1))
        # The scatter payload is canonicalized to the cache dtype.
        self.assertEqual(args[1].dtype, state.dtype)
        # to_cache=True: slot 3 carries the indices themselves.
        self.assertIs(args[3], args[2])
        self.assertEqual(args[8], 0)


class TestStridedKDAFallbackPlanPrepare(unittest.TestCase):
    @staticmethod
    def _state(**kwargs):
        # Dense [N=4, H=2, V=4, K=4] with legal page gaps.
        return _FakeState((4, 2, 4, 4), (2048, 16, 4, 1), **kwargs)

    def test_rejects_invalid_scheduler_limits(self):
        for bad in (0, -3, "8", True, 2.0):
            with self.subTest(max_selected=bad):
                with self.assertRaises(ValueError):
                    plan.StridedKDAFallbackPlan.prepare(self._state(), bad)

    def test_rejects_non_npu_bad_rank_and_empty_states(self):
        with self.assertRaisesRegex(ValueError, "nonempty NPU"):
            plan.StridedKDAFallbackPlan.prepare(self._state(device="cpu:0"), 8)
        with self.assertRaisesRegex(ValueError, "nonempty NPU"):
            plan.StridedKDAFallbackPlan.prepare(_FakeState((4, 4, 4), (16, 4, 1)), 8)
        with self.assertRaisesRegex(ValueError, "nonempty NPU"):
            plan.StridedKDAFallbackPlan.prepare(_FakeState((0, 2, 4, 4), (2048, 16, 4, 1)), 8)

    def test_rejects_non_dense_payload_and_page_overlap(self):
        # V stride no longer equals K: the inner payload is not dense.
        with self.assertRaisesRegex(ValueError, "dense inner payload"):
            plan.StridedKDAFallbackPlan.prepare(_FakeState((4, 2, 4, 4), (2048, 16, 8, 1)), 8)
        # stride(0) below the payload means pages overlap.
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            plan.StridedKDAFallbackPlan.prepare(_FakeState((4, 2, 4, 4), (16, 16, 4, 1)), 8)

    def test_prepare_binds_byte_copy_metadata(self):
        state = self._state()
        prepared = plan.StridedKDAFallbackPlan.prepare(state, 8)
        self.assertFalse(prepared._sealed)
        self.assertEqual(prepared._max_selected, 8)
        # Payload 2*4*4 fp32 -> 128 bytes per page.
        self.assertEqual(prepared._state_bytes, 128)
        self.assertEqual(prepared._signature, plan.cache_signature(state))


def _make_fallback_plan(state, *, sealed=True, max_selected=8):
    """Bind fallback launch metadata on a CPU state without Triton work."""
    fallback = object.__new__(plan.StridedKDAFallbackPlan)
    fallback._sealed = sealed
    fallback._signature = plan.cache_signature(state)
    fallback._max_selected = max_selected
    payload = 1
    for size in state.shape[1:]:
        payload *= size
    fallback._state_bytes = payload * state.element_size()
    fallback._configuration = plan._configuration()
    fallback._kernel = _FakeKernelOwner()
    fallback._compile_key = "fallback"
    fallback._layer_name = "layer0"
    return fallback


class TestStridedKDAFallbackPlanCopy(unittest.TestCase):
    def _state(self):
        return torch.zeros(4, 2, 4, 4)

    def test_copy_requires_seal_and_matching_layout(self):
        state = self._state()
        unsealed = _make_fallback_plan(state, sealed=False)
        with self.assertRaisesRegex(RuntimeError, "unprepared KDA fallback cache layout"):
            unsealed._copy(state, torch.zeros(1, *state.shape[1:]), torch.tensor([0]), to_cache=True)
        sealed = _make_fallback_plan(state)
        rebound = torch.zeros(5, 2, 4, 4)
        with self.assertRaisesRegex(RuntimeError, "unprepared KDA fallback cache layout"):
            sealed._copy(rebound, torch.zeros(1, *rebound.shape[1:]), torch.tensor([0]), to_cache=True)

    def test_copy_rejects_hooks_installed_after_seal(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        hooks = SimpleNamespace(pre_run_hooks=[object()])
        with patch.object(plan, "batch_memcpy_kernel", hooks):
            with self.assertRaisesRegex(RuntimeError, "hooks changed after seal"):
                fallback._copy(state, torch.zeros(1, *state.shape[1:]), torch.tensor([0]), to_cache=True)

    def test_copy_rejects_invalid_metadata(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        packed = torch.zeros(1, *state.shape[1:])
        with self.assertRaisesRegex(ValueError, "INT32/INT64 indices"):
            fallback._copy(state, packed, torch.tensor([[0]]), to_cache=True)
        with self.assertRaisesRegex(ValueError, "INT32/INT64 indices"):
            fallback._copy(state, packed, torch.tensor([0.0]), to_cache=True)
        with self.assertRaisesRegex(ValueError, "INT32/INT64 indices"):
            fallback._copy(state, packed, torch.zeros(1, dtype=torch.int64, device="meta"), to_cache=True)
        with self.assertRaisesRegex(ValueError, "exceeds scheduler limit"):
            fallback._copy(state, packed, torch.arange(2), to_cache=True)
        with self.assertRaisesRegex(ValueError, "packed shape/device mismatch"):
            fallback._copy(state, torch.zeros(2, *state.shape[1:]), torch.tensor([0]), to_cache=True)

    def test_gather_masks_invalid_indices_to_zero_sizes(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        # -1 and 4 are outside [0, 4): their copy sizes must be zero.
        indices = torch.tensor([1, -1, 4])
        packed = fallback.gather(state, indices, None)
        grid, args = fallback._kernel.calls[0]
        self.assertEqual(grid, (3, 1, 1))
        self.assertTrue(torch.equal(args[2], torch.tensor([128, 0, 0], dtype=torch.int64)))
        # gather clears the destination before the (fake) byte copy.
        self.assertTrue(torch.equal(packed, torch.zeros_like(packed)))

    def test_gather_flag_masking_zeroes_flagged_out_rows(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        indices = torch.tensor([1, 2, 3])
        flags = torch.tensor([True, False, True])

        def fake_copy(_state, packed, _indices, *, to_cache):
            packed.fill_(1.0)

        with patch.object(fallback, "_copy", side_effect=fake_copy):
            packed = fallback.gather(state, indices, flags)
        self.assertTrue(torch.equal(packed[0], torch.ones_like(packed[0])))
        self.assertTrue(torch.equal(packed[1], torch.zeros_like(packed[1])))
        self.assertTrue(torch.equal(packed[2], torch.ones_like(packed[2])))

    def test_gather_rejects_flag_count_mismatch(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        with self.assertRaisesRegex(ValueError, "flags must match selected count"):
            fallback.gather(state, torch.tensor([1, 2]), torch.ones(3, dtype=torch.bool))

    def test_scatter_casts_payload_and_launches_full_sizes(self):
        state = self._state()
        fallback = _make_fallback_plan(state)
        packed = torch.zeros(2, *state.shape[1:], dtype=torch.float16)
        fallback.scatter(state, packed, torch.tensor([0, 3], dtype=torch.int64))
        grid, args = fallback._kernel.calls[0]
        self.assertEqual(grid, (2, 1, 1))
        self.assertEqual(args[1].dtype, torch.float32)
        self.assertTrue(args[1].is_contiguous())
        # Both destination pages are valid: every copy covers a full page.
        self.assertTrue(torch.equal(args[2], torch.tensor([128, 128], dtype=torch.int64)))


class _FakePreparedPlan:
    """Stand-in returned by the patched plan factories."""

    def __init__(self, kind):
        self.kind = kind
        self.sealed = False


class TestInitializeKdaStateCopy(unittest.TestCase):
    @staticmethod
    def _state(pages=4):
        return torch.zeros(pages, 2, 4, 4)

    @staticmethod
    def _layer(state, *, kda=True):
        layer = SimpleNamespace(kv_cache=(None, state))
        if kda:
            layer._requires_kda_state_copy = True
        return layer

    def _run(self, layers, supports, *, seal_raises=False):
        prepared_log = []

        def make_prepare(kind):
            def fake_prepare(state, max_selected):
                prepared_log.append((kind, state.shape[0]))
                return _FakePreparedPlan(kind)

            return fake_prepare

        def fake_seal(self):
            if seal_raises:
                raise RuntimeError("seal failed")
            self.sealed = True

        with patch.object(plan, "supports_kda_state_copy", supports), patch.object(
            plan.KDAStateCopyPlan, "prepare", make_prepare("fused")
        ), patch.object(plan.KDAStateCopyPlan, "seal", fake_seal), patch.object(
            plan.StridedKDAFallbackPlan, "prepare", make_prepare("fallback")
        ), patch.object(plan.StridedKDAFallbackPlan, "seal", fake_seal):
            plan.initialize_kda_state_copy(layers, 8)
        return prepared_log

    def test_shared_layout_prepares_once_and_publishes_per_layer(self):
        state = self._state()
        layers = {"layer.a": self._layer(state), "layer.b": self._layer(state)}
        prepared = self._run(layers, lambda s: True)
        # Identical cache signatures share one prepared plan.
        self.assertEqual(prepared, [("fused", 4)])
        for name, layer in layers.items():
            self.assertTrue(layer._kda_state_copy_ready)
            self.assertEqual(layer._ascend_kda_state_copy.kind, "fused")
            self.assertEqual(layer._ascend_kda_state_copy._layer_name, name)
        # Each binding owns an independent copy of the shared plan.
        self.assertIsNot(layers["layer.a"]._ascend_kda_state_copy, layers["layer.b"]._ascend_kda_state_copy)

    def test_selects_fused_or_fallback_per_capability(self):
        fused_state, fallback_state = self._state(4), self._state(2)
        layers = {"a": self._layer(fused_state), "b": self._layer(fallback_state)}
        prepared = self._run(layers, lambda s: s.shape[0] == 4)
        self.assertEqual(sorted(prepared), [("fallback", 2), ("fused", 4)])
        self.assertEqual(layers["a"]._ascend_kda_state_copy.kind, "fused")
        self.assertEqual(layers["b"]._ascend_kda_state_copy.kind, "fallback")

    def test_non_kda_layers_are_ignored(self):
        plain = self._layer(self._state(), kda=False)
        layers = {"plain": plain, "kda": self._layer(self._state())}
        self._run(layers, lambda s: True)
        self.assertFalse(hasattr(plain, "_ascend_kda_state_copy"))
        self.assertFalse(hasattr(plain, "_kda_state_copy_ready"))

    def test_rejects_unbound_or_non_tensor_state(self):
        unbound = SimpleNamespace(_requires_kda_state_copy=True, kv_cache=None)
        with self.assertRaisesRegex(RuntimeError, "must be bound"):
            self._run({"x": unbound}, lambda s: True)
        not_tensor = self._layer("not-a-tensor")
        with self.assertRaisesRegex(RuntimeError, "must be a torch.Tensor"):
            self._run({"x": not_tensor}, lambda s: True)

    def test_publication_is_atomic_on_seal_failure(self):
        layer = self._layer(self._state())
        layers = {"x": layer}
        with self.assertRaisesRegex(RuntimeError, "seal failed"):
            self._run(layers, lambda s: True, seal_raises=True)
        # Bindings were reset but nothing is published after a failed seal.
        self.assertIsNone(layer._ascend_kda_state_copy)
        self.assertFalse(layer._kda_state_copy_ready)


if __name__ == "__main__":
    unittest.main()