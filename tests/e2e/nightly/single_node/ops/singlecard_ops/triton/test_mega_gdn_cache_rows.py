# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu  # noqa: F401

pytest.importorskip("flashinfer")

from vllm_ascend.attention.mega_gdn import _gather, _scatter


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shift", [0, 1])
def test_cache_rows_match_indexed_reference(dtype, shift):
    torch.npu.set_device(0)
    # Padding between outer rows must neither affect copies nor be overwritten.
    storage = torch.arange(6 * 80, dtype=torch.float32, device="npu").to(dtype).reshape(6, 80)
    cache = storage[:, :64].reshape(6, 2, 32)
    ids = torch.tensor([3, 0, 1], dtype=torch.int32, device="npu")
    gathered = _gather(cache, ids, shift=shift)
    expected = cache.index_select(0, ids.long())
    torch.testing.assert_close(gathered[shift:], expected, atol=0, rtol=0)
    before = storage.clone()
    gathered[shift:].fill_(2)
    _scatter(gathered, cache, ids, shift=shift)
    reference = before.clone()
    reference[3, :64] = 2
    reference[1, :64] = 2
    torch.testing.assert_close(storage, reference, atol=0, rtol=0)


def test_negative_gather_id_is_zero_filled():
    cache = torch.ones((3, 64), dtype=torch.float32, device="npu")
    ids = torch.tensor([-1, 2], dtype=torch.int32, device="npu")
    gathered = _gather(cache, ids)
    torch.testing.assert_close(gathered[0], torch.zeros_like(gathered[0]), atol=0, rtol=0)
    torch.testing.assert_close(gathered[1], cache[2], atol=0, rtol=0)
