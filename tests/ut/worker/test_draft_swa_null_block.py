# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def make_group(name, *, sliding=True, pages=1):
    kwargs = dict(block_size=4 * pages, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
    spec = SlidingWindowSpec(sliding_window=16, **kwargs) if sliding else FullAttentionSpec(**kwargs)
    return AttentionGroup(backend=AscendAttentionBackend, layer_names=[name], kv_cache_spec=spec, kv_cache_group_id=0)


def replay_zeroer_on_cpu(monkeypatch, backing):
    # Keep upstream's segment-address construction and the Ascend tuple adapter.
    # Replace only the device launch, as in test_attn_utils_v2.py.
    class CpuZeroKernel:
        def __getitem__(self, grid):
            def launch(seg_addrs, seg_block_strides, seg_page_sizes, block_ids, BLOCK_SIZE):
                raw = backing.view(torch.int32).reshape(-1)
                for seg in range(seg_addrs.numel()):
                    offset = (int(seg_addrs[seg]) - backing.data_ptr()) // 4
                    stride = int(seg_block_strides[seg])
                    length = int(seg_page_sizes[seg])
                    for block_id in block_ids.tolist():
                        start = offset + block_id * stride
                        assert 0 <= start < start + length <= raw.numel()
                        raw[start : start + length] = 0

            return launch

    monkeypatch.setattr("vllm.v1.worker.utils._zero_kv_blocks_kernel", CpuZeroKernel())
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)


@pytest.mark.parametrize("pages", [1, 9])
@pytest.mark.parametrize("shared", [False, True])
def test_null_block_and_recycled_blocks(monkeypatch, pages, shared):
    # Interleave views in one allocation. Target and draft may alias the same K/V.
    backing = torch.ones(3 * pages, 6, 4, 1, 4, dtype=torch.bfloat16)
    key, value, dynamic_scale, static_scale, target_k, target_v = backing.unbind(dim=1)
    target = (key, value) if shared else (target_k, target_v)
    context = {
        "target": SimpleNamespace(kv_cache=target),
        "draft": SimpleNamespace(kv_cache=(key, value, dynamic_scale, static_scale), kv_cache_dtype="mxfp8"),
    }
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.kernel_block_sizes = [4]
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.compilation_config = SimpleNamespace(static_forward_context=context)
    runner.attn_groups = [[make_group("target", sliding=False, pages=pages)]]
    runner.speculator = SimpleNamespace(attn_groups=[[make_group("draft", pages=pages)]])
    replay_zeroer_on_cpu(monkeypatch, backing)
    runner._init_kv_zero_meta()
    zeroer = runner.kv_block_zeroer

    key[:pages].fill_(float("nan"))
    value[:pages].fill_(float("nan"))
    # NaN/Inf in a live block must remain bitwise unchanged.
    key[2 * pages].fill_(float("nan"))
    value[2 * pages].fill_(float("inf"))
    before = backing.view(torch.uint8).clone()
    runner._zero_null_block()
    assert runner.kv_block_zeroer is zeroer
    assert torch.equal(backing[pages:].view(torch.uint8), before[pages:])
    for view in (*target, key, value, dynamic_scale):
        assert torch.all(view[:pages] == 0)
    assert torch.all(static_scale == 1)

    # Scheduler reuse must only touch the requested block, including draft pages.
    key[:pages].fill_(2)
    zeroer.zero_block_ids([1])
    assert torch.all(key[:pages] == 2)
    for view in (*target, key, value, dynamic_scale):
        assert torch.all(view[pages : 2 * pages] == 0)
    assert torch.all(static_scale == 1)
    assert torch.equal(backing[2 * pages :].view(torch.uint8), before[2 * pages :])


def test_no_zeroer_before_cache_initialization():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_block_zeroer = None
    runner._zero_null_block()


def test_capture_skips_memory_profile_and_cleans_each_recapture():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    events = Mock()
    runner.kv_block_zeroer = events

    def capture(self, *, profile_only):
        events.capture(profile_only)
        return 42

    with (
        patch.object(GPUModelRunner, "capture_model", capture),
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper"),
        patch("vllm_ascend.worker.v2.model_runner.communicator_switch"),
    ):
        assert runner.capture_model(profile_only=True) == 42
        assert runner.capture_model() == 42
        assert runner.capture_model() == 42
    assert events.mock_calls == [
        call.capture(True),
        call.capture(False),
        call.zero_block_ids([0]),
        call.capture(False),
        call.zero_block_ids([0]),
    ]


@pytest.mark.parametrize("tags", [None, ["weights"], ["kv_cache"]])
@pytest.mark.parametrize("v2", [False, True])
def test_wake_only_clears_after_kv_restore(monkeypatch, tags, v2):
    events = Mock()
    runner = Mock(spec=NPUModelRunner) if v2 else Mock()
    runner._zero_null_block = events.zero
    worker = SimpleNamespace(
        model_runner=runner,
        sleep_mode_backend=events.backend,
        _check_nz_disabled=Mock(),
        _extra_cleanup_pending=True,
        sleep_wakeup_manager=events.manager,
        synchronize_device=events.sync,
    )
    monkeypatch.setattr(worker_module, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(worker_module, "get_kv_transfer_group", lambda: events.connector)
    monkeypatch.setattr(worker_module, "global_te", events.te)
    worker_module.NPUWorker.wake_up(worker, tags)

    expected = [call.backend.resume(tags)]
    if tags is None or "kv_cache" in tags:
        expected.extend([call.connector.restore_kv_caches(), call.te.reregister_buffer()])
        if v2:
            expected.append(call.zero())
    expected.extend([call.manager.wakeup(tags), call.sync()])
    assert events.mock_calls == expected
