# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the KDA state-copy capability predicate and metadata.

The launch paths need real NPU caches and are covered by the e2e triton suites;
these unit tests pin the layout predicate, the cache signature contract and the
buffer canonicalization rules that select between the fused and fallback plans.
"""

import unittest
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


if __name__ == "__main__":
    unittest.main()