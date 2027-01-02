# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.block_table.format_dsa_slots import (
    DSA_SLOT_BLOCK_SIZES,
    DSA_SLOT_FORMAT_KERNEL,
    FormatDsaSlotsKernel,
)


def test_dsa_slot_warmup_keys_cover_dtypes_and_alignment():
    kernel = DSA_SLOT_FORMAT_KERNEL
    for block_size in DSA_SLOT_BLOCK_SIZES:
        keys = kernel.get_warmup_keys(block_size)
        assert {(key.block_size, key.dtype, key.aligned) for key in keys} == {
            (block_size, torch.int32, True),
            (block_size, torch.int32, False),
            (block_size, torch.int64, True),
            (block_size, torch.int64, False),
        }
    assert not kernel.get_warmup_keys(63)


def test_dsa_slot_warmup_binds_runtime_kernel_arguments():
    kernel = FormatDsaSlotsKernel()
    registry = make_registry()
    kernel.register_warmup(128)
    assert len(registry) == 0

    with registry.activate():
        kernel.register_warmup(128)
        kernel.register_warmup(128)
    assert len(registry) == 1

    key = kernel.CompileKey(block_size=128, dtype=torch.int64, aligned=False)
    # Without Triton the decorator leaves the source as a plain Python function.
    source = getattr(kernel.kernel, "fn", kernel.kernel)
    warmup = Mock()
    with patch.object(kernel, "kernel", SimpleNamespace(func=source, warmup=warmup)):
        kernel.compile(key)

    warmup.assert_called_once()
    args = warmup.call_args.kwargs
    assert args["slots_ptr"].dtype == torch.int64 and args["slots_ptr"].data_ptr() == 1
    assert args["pairs_ptr"].dtype == torch.int32 and args["pairs_ptr"].data_ptr() == 0
    assert (args["num_slots"], args["BLOCK_SHIFT"], args["TILE_SIZE"]) == (1, 7, 64)
