# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.qwen4_exp import qsa


def test_qsa_row_store_registers_physical_cache_layout(monkeypatch):
    cache = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        shape=(9, 32, 1, 128),
        stride=lambda: (5120, 128, 128, 1),
        data_ptr=lambda: 64,
        numel=lambda: 9 * 32 * 128,
    )
    slots = torch.empty((3, 17), dtype=torch.int32)
    registry = make_registry()
    owner = qsa._STORE_QSA_ROWS
    monkeypatch.setattr(qsa, "HAS_TRITON", True)

    qsa.register_qsa_store_rows_warmup(cache, slots, (640, 1), pcp=False)
    assert len(registry) == 0
    with registry.activate():
        qsa.register_qsa_store_rows_warmup(cache, slots, (640, 1), pcp=False)
        qsa.register_qsa_store_rows_warmup(cache, slots, (640, 1), pcp=False)

    [(args, kwargs)] = registry._registrations[owner]
    keys = owner.get_warmup_keys(*args, **kwargs)
    assert {(key.num_rows, key.slots.aligned) for key in keys} == {
        (count, aligned) for count in (1, 2, 16) for aligned in (True, False)
    }
    for key in keys:
        assert key.slots.dtype == torch.int32
        assert key.cache.shape == (9, 32, 1, 128)
        assert key.cache.stride() == (5120, 128, 128, 1)
        assert key.rows.stride() == (640, 1)


def test_qsa_row_store_warmup_and_runtime_share_launch_arguments(monkeypatch):
    launch = Mock()

    class Kernel:
        arg_names = ()
        warmup = Mock()

        def __getitem__(self, grid):
            assert grid == (1,)
            return launch

    kernel = Kernel()
    monkeypatch.setattr(qsa._StoreQSARowsKernel, "kernel", kernel)
    monkeypatch.setattr(qsa, "triton", SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length()))
    owner = qsa._StoreQSARowsKernel()
    cache = TritonWarmupTensor(torch.bfloat16, shape=(9, 32, 1, 128), strides=(5120, 128, 128, 1))
    [key, *_] = owner.get_warmup_keys(cache, torch.int32, (True,), (640, 1))

    owner.compile(key)
    launch.assert_not_called()
    owner(cache, key.slots, key.rows, key.num_rows)
    launch.assert_called_once()
    warmup_args = kernel.warmup.call_args.kwargs
    assert warmup_args.pop("grid") == (1,)
    assert launch.call_args.kwargs == warmup_args
    assert warmup_args["stride_cache_block"] == 5120
    assert warmup_args["PAGE_SIZE"] == 32
    assert warmup_args["WIDTH"] == 128
    assert warmup_args["num_warps"] == 4
