# Unit test for the transfer-aware KV cache allocator's alignment contract (Mooncake #6007 / M2).
#
# Root cause guarded here: KV-store connectors register a cache tensor's *storage* range
# (vLLM's stock MooncakeStoreConnector registers cache.untyped_storage().data_ptr() and .nbytes())
# with the transfer engine, and HIXL/HCCS requires 2 MiB aligned device memory. The previous
# implementation returned an aligned *view* of an overallocated allocation, so the storage base was
# unaligned and the registered length carried 2 MiB of padding slack -> the store rejected the
# registration (INVALID_PARAMS / -600). The allocator now re-bases the storage at the aligned
# offset, so view base == storage base and storage length == numel.
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.worker.v2 import attn_utils

ALIGNMENT = 2 * 1024 * 1024


class TestTransferAwareCacheAlignment(unittest.TestCase):
    def _allocate(self, numel, alignment=ALIGNMENT):
        with mock.patch.object(
            attn_utils,
            "get_current_vllm_config",
            return_value=SimpleNamespace(kv_transfer_config=object()),
        ):
            return attn_utils._allocate_int8_cache_tensor(numel, alignment, torch.device("cpu"))

    def test_storage_and_view_are_aligned_and_length_is_exact(self):
        for numel in (1, 4096, ALIGNMENT, 3 * ALIGNMENT + 12345):
            with self.subTest(numel=numel):
                cache = self._allocate(numel)
                storage = cache.untyped_storage()
                self.assertEqual(cache.numel(), numel)
                self.assertEqual(cache.dtype, torch.int8)
                self.assertEqual(cache.data_ptr() % ALIGNMENT, 0)
                self.assertEqual(storage.data_ptr() % ALIGNMENT, 0)
                self.assertEqual(storage.data_ptr(), cache.data_ptr())
                # No padding slack in the registered (storage) range.
                self.assertEqual(storage.nbytes(), numel)

    def test_registered_range_matches_the_transfer_view(self):
        numel = 8 * ALIGNMENT + 777
        cache = self._allocate(numel)
        storage = cache.untyped_storage()
        # The range a store connector would register is exactly the view's byte range.
        self.assertEqual(storage.data_ptr(), cache.data_ptr())
        self.assertEqual(storage.nbytes(), cache.numel() * cache.element_size())

    def test_rebased_storage_shares_memory_with_the_view(self):
        cache = self._allocate(2 * ALIGNMENT + 4096)
        cache[0] = 7
        cache[-1] = 9
        view = torch.empty(0, dtype=torch.int8)
        view.set_(cache.untyped_storage(), 0, (cache.numel(),), (1,))
        self.assertEqual(int(view[0].item()), 7)
        self.assertEqual(int(view[-1].item()), 9)

    def test_no_kv_transfer_keeps_plain_unpadded_allocation(self):
        with mock.patch.object(
            attn_utils,
            "get_current_vllm_config",
            return_value=SimpleNamespace(kv_transfer_config=None),
        ):
            cache = attn_utils._allocate_int8_cache_tensor(12345, ALIGNMENT, torch.device("cpu"))
        self.assertEqual(cache.numel(), 12345)
        self.assertEqual(cache.untyped_storage().nbytes(), 12345)

    def test_rejects_non_positive_size(self):
        with self.assertRaises(ValueError):
            self._allocate(0)


if __name__ == "__main__":
    unittest.main()
