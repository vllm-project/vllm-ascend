# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.fixture
def runner():
    runner = object.__new__(NPUModelRunner)
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(layer_names=["gdn"]), SimpleNamespace(layer_names=["attention"])],
    )
    runner.kv_caches_by_layer = {
        "gdn": torch.arange(32).reshape(4, 8),
        "attention": torch.arange(32, 64).reshape(4, 8),
    }
    runner._cow_page_views = {}
    return runner


def make_output(copies, new_tables=(), cached_tables=()):
    return SimpleNamespace(
        kv_cache_block_copies=copies,
        scheduled_new_reqs=[SimpleNamespace(block_ids=tables) for tables in new_tables],
        scheduled_cached_reqs=SimpleNamespace(new_block_ids=list(cached_tables)),
    )


def test_grouped_copy_only_writes_selected_pages(runner, monkeypatch):
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(0, 3)]
    checkpoint = object()
    out = make_output(copies, new_tables=[([2], [])], cached_tables=[None, ([3], [])])
    out.mamba_prefill_checkpoints = checkpoint
    gdn = runner.kv_caches_by_layer["gdn"]
    attention = runner.kv_caches_by_layer["attention"]
    untouched = attention.clone()

    def prepare_requests(self, output):
        assert output.kv_cache_block_copies is None
        assert output.mamba_prefill_checkpoints is checkpoint
        gdn[2:].zero_()

    def unexpected_stack(*args, **kwargs):
        pytest.fail("grouped copies should not stage a stack")

    monkeypatch.setattr(GPUModelRunner, "update_requests", prepare_requests)
    monkeypatch.setattr(torch, "stack", unexpected_stack)
    runner.update_requests(out)

    assert out.kv_cache_block_copies is copies
    assert torch.equal(gdn[2], gdn[0])
    assert torch.equal(gdn[3], gdn[0])
    assert torch.equal(attention, untouched)


@pytest.mark.parametrize(
    ("pairs", "tables"),
    [
        ([(0, 2)], [([0], [])]),  # Reverse CoW: only the source stays in the table.
        ([(0, 2)], [([2], [2])]),
        ([(0, 2)], [([], [], [2])]),
        ([(0, 2), (1, 2)], [([2], [])]),
        ([(0, 1), (1, 0)], [([0, 1], [])]),
    ],
)
def test_grouped_copy_falls_back(runner, monkeypatch, pairs, tables):
    copies = [KVCacheBlockCopy(*pair) for pair in pairs]
    original = list(runner.kv_caches_by_layer.values())
    output = make_output(copies, new_tables=tables)
    seen = []

    def prepare_requests(self, output):
        seen.append(output.kv_cache_block_copies)

    monkeypatch.setattr(GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert len(seen) == 1 and seen[0] is copies
    assert not runner._cow_page_views
    assert all(a is b for a, b in zip(original, runner.kv_caches_by_layer.values()))


def test_grouped_copy_falls_back_for_release_replayssm_trackers(runner, monkeypatch):
    runner.replayssm_block_copy_tensors = [torch.zeros(4)]
    copies = [KVCacheBlockCopy(0, 2)]
    output = make_output(copies, new_tables=[([2], [])])
    seen = []

    def prepare_requests(self, output):
        seen.append(output.kv_cache_block_copies)

    monkeypatch.setattr(GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)

    assert len(seen) == 1 and seen[0] is copies
    assert not runner._cow_page_views


def test_grouped_copy_refreshes_views_when_cache_changes(runner, monkeypatch):
    copies = [KVCacheBlockCopy(0, 2)]
    output = make_output(copies, new_tables=[([2], [])])
    monkeypatch.setattr(GPUModelRunner, "update_requests", lambda self, output: None)
    runner.update_requests(output)

    old = runner.kv_caches_by_layer["gdn"]
    old[2].fill_(-1)
    replacement = torch.arange(32, 64).reshape(4, 8)
    runner.kv_caches_by_layer["gdn"] = replacement
    runner.update_requests(output)

    assert torch.equal(replacement[2], replacement[0])
    assert (old[2] == -1).all()


def test_grouped_copy_falls_back_with_replay_tensor(runner, monkeypatch):
    copies = [KVCacheBlockCopy(0, 2)]
    output = make_output(copies, new_tables=[([2], [])])
    runner.replayssm_block_copy_tensors = torch.ones(2)
    seen = []
    monkeypatch.setattr(GPUModelRunner, "update_requests", lambda self, out: seen.append(out.kv_cache_block_copies))
    runner.update_requests(output)
    assert seen == [copies]
    assert not runner._cow_page_views


@pytest.mark.parametrize("components", [list, tuple])
def test_grouped_copy_refreshes_views_when_component_changes(runner, monkeypatch, components):
    copies = [KVCacheBlockCopy(0, 2)]
    output = make_output(copies, new_tables=[([2], [])])
    conv_state = runner.kv_caches_by_layer["gdn"]
    old_ssm_state = torch.arange(32, 64).reshape(4, 8)
    runner.kv_caches_by_layer["gdn"] = components([conv_state, old_ssm_state])

    monkeypatch.setattr(GPUModelRunner, "update_requests", lambda self, output: None)
    runner.update_requests(output)
    assert torch.equal(conv_state[2], conv_state[0])
    assert torch.equal(old_ssm_state[2], old_ssm_state[0])

    conv_state[2].fill_(-2)
    old_ssm_state[2].fill_(-1)
    new_ssm_state = torch.arange(64, 96).reshape(4, 8)
    runner.kv_caches_by_layer["gdn"] = components([conv_state, new_ssm_state])
    runner.update_requests(output)

    assert torch.equal(conv_state[2], conv_state[0])
    assert torch.equal(new_ssm_state[2], new_ssm_state[0])
    assert (old_ssm_state[2] == -1).all()


@pytest.mark.parametrize(("pairs", "expected_stack_calls"), [([(0, 2)], 0), ([(0, 1), (1, 0)], 1)])
def test_logical_page_copies_stage_only_when_needed(monkeypatch, pairs, expected_stack_calls):
    pages = torch.arange(32).reshape(4, 8)
    old_pages = pages.clone()
    original_stack = torch.stack
    calls = []

    def record_stack(*args, **kwargs):
        calls.append(1)
        return original_stack(*args, **kwargs)

    monkeypatch.setattr(torch, "stack", record_stack)
    copy_kv_cache_blocks_inplace([pages], 4, [KVCacheBlockCopy(src, dst) for src, dst in pairs])

    assert len(calls) == expected_stack_calls
    for src, dst in pairs:
        assert torch.equal(pages[dst], old_pages[src])
