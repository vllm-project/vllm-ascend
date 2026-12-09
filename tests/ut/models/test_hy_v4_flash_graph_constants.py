# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Captured graph inputs must outlive every supported capture bucket."""

import gc
import weakref

import torch

from vllm_ascend.models.hy_v4_flash.model import _mega_mhc_identity


def test_identity_storage_survives_all_decode_capture_buckets():
    # Default HY4 capture order: largest first, six verification rows/request.
    requests = (128, 64, 32, 16, 8, 7, 6, 5, 4, 3, 2, 1)
    device = torch.device("cpu")
    references = []
    _mega_mhc_identity.cache_clear()
    try:
        for batch in requests:
            value = _mega_mhc_identity(device, 0, batch * 6)
            references.append((weakref.ref(value), value.data_ptr()))
        del value
        gc.collect()
        for batch, (reference, pointer) in zip(requests, references):
            # A graph keeps an address, which does not own the tensor's storage.
            assert reference() is not None, f"constant evicted for batch {batch}"
            actual = _mega_mhc_identity(device, 0, batch * 6)
            assert actual.data_ptr() == pointer
            torch.testing.assert_close(actual, torch.eye(4).expand_as(actual), rtol=0, atol=0)
    finally:
        _mega_mhc_identity.cache_clear()
