# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.worker.v2 import model_runner as runner_module
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def make_group(name="draft", *, sliding=True, backend=AscendAttentionBackend, pages=1):
    kwargs = dict(block_size=4 * pages, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
    spec = SlidingWindowSpec(sliding_window=16, **kwargs) if sliding else FullAttentionSpec(**kwargs)
    return AttentionGroup(backend=backend, layer_names=[name], kv_cache_spec=spec, kv_cache_group_id=0)


def make_runner(*groups):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.kernel_block_sizes = [4]
    runner.kv_cache_config = SimpleNamespace(num_blocks=2)
    runner.speculator = SimpleNamespace(attn_groups=[list(groups)])
    runner.kv_caches_by_layer = {}
    runner.invalidate_draft_swa_null_pages()
    return runner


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


@pytest.mark.parametrize("pages_per_manager_block", [1, 9])
@pytest.mark.parametrize("use_fa3", [False, True], ids=["fia", "fa3"])
def test_clear_draft_swa_null_block(monkeypatch, pages_per_manager_block, use_fa3):
    fa3 = SimpleNamespace(
        full_cls_name=lambda: ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"),
    )
    other_backend = SimpleNamespace(full_cls_name=lambda: ("other_module", "OtherBackend"))
    backend = fa3 if use_fa3 else AscendAttentionBackend
    pages = pages_per_manager_block
    # Shared backing, interleaved K/V and an extra component which must survive.
    # Manager block 1 represents live cache/state and must also survive.
    backing = torch.ones(2 * pages, 3, 4, 1, 4, dtype=torch.bfloat16)
    key, value, scale = (backing[:, i] for i in range(3))
    key[:pages].fill_(float("nan"))
    value[:pages].fill_(float("nan"))
    # A non-finite value in an ordinary page does not authorize the runner
    # to clear it: only the attention operator knows per-query visibility.
    key[pages, 0].fill_(float("nan"))
    value[pages, 0].fill_(float("inf"))
    ordinary_before = backing[pages:].view(torch.uint8).clone()
    runner = make_runner(
        make_group(backend=backend, pages=pages),
        make_group("int8", pages=pages),
        make_group("other_backend", backend=other_backend, pages=pages),
        make_group("full_attention", sliding=False, pages=pages),
    )
    runner.kv_caches_by_layer = {
        "draft": (key, value, scale),
        "int8": (torch.ones(2, 4, dtype=torch.int8),) * 2,
        "other_backend": (torch.ones(2, 4),) * 2,
        "full_attention": (torch.ones(2, 4),) * 2,
        "target": (torch.ones(2, 4),) * 2,
    }
    # Missing/zero block-table reach must not disable actual SWA cache cleanup.
    runner.block_tables = SimpleNamespace(_sliding_window_reach=[0])
    replay_zeroer_on_cpu(monkeypatch, backing)

    assert runner._clear_draft_swa_null_pages()
    for cache in (key, value):
        assert torch.all(cache[:pages] == 0)
    assert torch.equal(backing[pages:].view(torch.uint8), ordinary_before)
    assert torch.all(scale == 1)
    for name in ("int8", "other_backend", "full_attention", "target"):
        assert all(torch.all(cache == 1) for cache in runner.kv_caches_by_layer[name])
    assert not runner._draft_swa_null_pages_dirty

    factory = Mock(side_effect=AssertionError("unnecessary repeated clearing"))
    monkeypatch.setattr(runner_module, "AscendV2KVBlockZeroer", factory)
    assert runner._clear_draft_swa_null_pages()
    factory.assert_not_called()


@pytest.mark.parametrize("missing", ["layer", "kernel_size", "group_index", "num_blocks", "component"])
def test_clear_waits_for_all_required_metadata(monkeypatch, missing):
    runner = make_runner(make_group(), make_group("second"))
    runner.kv_caches_by_layer = {name: (torch.ones(2, 4),) * 2 for name in ("draft", "second")}
    if missing == "layer":
        del runner.kv_caches_by_layer["second"]
    elif missing == "kernel_size":
        runner.kernel_block_sizes = [0]
    elif missing == "group_index":
        runner.speculator.attn_groups[0][1].kv_cache_group_id = 1
    elif missing == "num_blocks":
        runner.kv_cache_config.num_blocks = 0
    else:
        runner.kv_caches_by_layer["second"] = (torch.ones(2, 4),)
    factory = Mock()
    monkeypatch.setattr(runner_module, "AscendV2KVBlockZeroer", factory)

    assert not runner._clear_draft_swa_null_pages()
    assert runner._draft_swa_null_pages_dirty
    factory.assert_not_called()


def test_missing_layer_retry_and_rebinding(monkeypatch):
    runner = make_runner(make_group())
    factory = Mock()
    monkeypatch.setattr(runner_module, "AscendV2KVBlockZeroer", factory)
    assert not runner._clear_draft_swa_null_pages()

    first = (torch.ones(2, 4),) * 2
    runner.kv_caches_by_layer["draft"] = first
    assert runner._clear_draft_swa_null_pages()
    assert factory.call_args.kwargs["static_forward_context"]["draft"].kv_cache[0] is first[0]
    factory.return_value.zero_block_ids.assert_called_once_with([0])

    second = (torch.ones(2, 4),) * 2
    runner.kv_caches_by_layer["draft"] = second
    runner.invalidate_draft_swa_null_pages()
    assert runner._draft_swa_null_zeroer is None
    assert runner._clear_draft_swa_null_pages()
    assert factory.call_args.kwargs["static_forward_context"]["draft"].kv_cache[0] is second[0]
    assert factory.call_count == 2


@pytest.mark.parametrize("failure", ["construction", "launch"])
def test_zeroer_failure_does_not_mark_pages_clean(monkeypatch, failure):
    runner = make_runner(make_group())
    runner.kv_caches_by_layer["draft"] = (torch.ones(2, 4),) * 2
    factory = Mock()
    if failure == "construction":
        factory.side_effect = RuntimeError("zeroer failed")
    else:
        factory.return_value.zero_block_ids.side_effect = RuntimeError("zeroer failed")
    monkeypatch.setattr(runner_module, "AscendV2KVBlockZeroer", factory)
    with pytest.raises(RuntimeError, match="zeroer failed"):
        runner._clear_draft_swa_null_pages()
    assert runner._draft_swa_null_pages_dirty


def test_no_affected_groups_need_no_metadata(monkeypatch):
    runner = make_runner(make_group(sliding=False))
    del runner.kernel_block_sizes
    factory = Mock()
    monkeypatch.setattr(runner_module, "AscendV2KVBlockZeroer", factory)
    assert runner._clear_draft_swa_null_pages()
    assert not runner._draft_swa_null_pages_dirty
    factory.assert_not_called()


def test_real_forward_rejects_missing_bindings_before_model_execution(monkeypatch):
    runner = make_runner(make_group())
    forward = Mock()
    monkeypatch.setattr(runner_module, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(runner_module.GPUModelRunner, "execute_model", forward)
    with pytest.raises(RuntimeError, match="KV cache bindings are not ready"):
        runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=1))
    forward.assert_not_called()
    assert runner._draft_swa_null_pages_dirty


@pytest.mark.parametrize("fail", [False, True])
def test_capture_invalidates_even_after_internal_clear(monkeypatch, fail):
    runner = make_runner(make_group())

    def capture(self, *, profile_only=False):
        self._draft_swa_null_pages_dirty = False
        if fail:
            raise RuntimeError("partial capture")
        return 42

    monkeypatch.setattr(runner_module.GPUModelRunner, "capture_model", capture)
    monkeypatch.setattr(runner_module, "torch_cuda_wrapper", nullcontext)
    monkeypatch.setattr(runner_module, "communicator_switch", nullcontext)
    if fail:
        with pytest.raises(RuntimeError, match="partial capture"):
            runner.capture_model()
    else:
        assert runner.capture_model() == 42
    assert runner._draft_swa_null_pages_dirty
