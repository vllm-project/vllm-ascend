# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize("enforce_eager", [False, True])
@pytest.mark.parametrize("has_zeroer", [False, True])
def test_null_block_is_cleared_after_all_startup_writes(enforce_eager, has_zeroer):
    key, value = (torch.ones(4, 2, 3) for _ in range(2))
    events = []

    def poison(stage):
        events.append(stage)
        key[0].fill_(float("nan"))
        value[0].fill_(float("nan"))
        return 0

    def clear(block_ids):
        assert block_ids == [0]
        events.append("zero")
        key[block_ids] = 0
        value[block_ids] = 0

    zeroer = SimpleNamespace(zero_block_ids=MagicMock(side_effect=clear)) if has_zeroer else None
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=[2],
                cudagraph_mode=CUDAGraphMode.NONE,
                get_compile_ranges=lambda: [],
                compilation_time=0.0,
            ),
        ),
        model_config=SimpleNamespace(enforce_eager=enforce_eager, seed=0),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1),
        model_runner=SimpleNamespace(
            _dummy_run=lambda size: poison("dummy"),
            capture_model=lambda: poison("capture"),
            kv_block_zeroer=zeroer,
        ),
        _warm_up_atb=lambda: poison("atb"),
    )
    with (
        patch(
            "vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup",
            side_effect=lambda worker: poison("kernels"),
        ),
        patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
        patch("vllm_ascend.worker.worker.get_ascend_config", return_value=SimpleNamespace(enable_cpu_binding=False)),
        patch("vllm_ascend.worker.worker.set_random_seed"),
    ):
        profile.return_value.supports.return_value = True
        NPUWorker.compile_or_warm_up_model(worker)

    expected = ["dummy", "kernels"] + ([] if enforce_eager else ["capture"]) + ["atb"]
    assert events == expected + (["zero"] if has_zeroer else [])
    for cache in (key, value):
        torch.testing.assert_close(cache[1:], torch.ones_like(cache[1:]))
        if has_zeroer:
            assert torch.count_nonzero(cache[0]) == 0
        else:
            assert cache[0].isnan().all()
    if has_zeroer:
        zeroer.zero_block_ids.assert_called_once_with([0])
