# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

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
