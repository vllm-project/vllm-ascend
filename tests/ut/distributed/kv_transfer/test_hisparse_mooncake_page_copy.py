# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm_ascend.hisparse.backend import AscendHiSparseBackend
from vllm_ascend.hisparse.host_pool import MappedHostTensor


def mapped_region(*, mooncake):
    mapping = MappedHostTensor.__new__(MappedHostTensor)
    mapping.tensor = NS(_mooncake_segment=object()) if mooncake else NS()
    mapping.device = torch.device("cpu")
    mapping.host_address, mapping.device_ptr, mapping.nbytes, mapping.closed = 100, 1000, 128, False
    return mapping


@pytest.mark.parametrize("empty", [False, True])
def test_mooncake_page_restore_uses_device_alias_and_no_memfabric(monkeypatch, empty):
    kernel = MagicMock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.batch_memcpy", NS(batch_memcpy_kernel=kernel))
    # Importing MemFabric would fail even if a developer has the SDK installed.
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", None)
    source = torch.tensor([104, 120], dtype=torch.int64)
    destination = torch.tensor([9000, 9500], dtype=torch.int64)
    lengths = torch.tensor([8, 16], dtype=torch.int64)
    if empty:
        source, destination, lengths = source[:0], destination[:0], lengths[:0]
    mapping = mapped_region(mooncake=True)
    backend = AscendHiSparseBackend()
    backend._restore_mapped_pages(source, destination, lengths, mapping)
    if empty:
        kernel.__getitem__.assert_not_called()
        return
    kernel.__getitem__.assert_called_once_with((2,))
    launch = kernel.__getitem__.return_value
    assert launch.call_args.kwargs == {"BLOCK_SIZE": 4096}
    args = launch.call_args.args
    assert torch.equal(args[0], torch.tensor([1004, 1020]))
    assert torch.equal(args[1], destination) and torch.equal(args[2], lengths)


@pytest.mark.parametrize("bad_destination", [torch.tensor([9000]), torch.tensor([9000.0, 9500.0])])
def test_mooncake_restore_rejects_invalid_descriptors_before_launch(monkeypatch, bad_destination):
    kernel = MagicMock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.batch_memcpy", NS(batch_memcpy_kernel=kernel))
    with pytest.raises(ValueError, match="descriptor"):
        AscendHiSparseBackend()._restore_mapped_pages(
            torch.tensor([104, 120]), bad_destination, torch.tensor([8, 16]), mapped_region(mooncake=True)
        )
    kernel.__getitem__.assert_not_called()
