# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.mark.parametrize("pages_per_manager_block", [1, 9])
@pytest.mark.parametrize("use_fa3", [False, True], ids=["fia", "fa3"])
def test_clear_draft_swa_null_block(pages_per_manager_block, use_fa3):
    fa3 = SimpleNamespace(
        full_cls_name=lambda: ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"),
    )
    other_backend = SimpleNamespace(full_cls_name=lambda: ("other_module", "OtherBackend"))
    backend = fa3 if use_fa3 else AscendAttentionBackend

    def make_cache(dtype):
        pages = 2 * pages_per_manager_block
        # K and V are strided views of the same backing, as in a hybrid cache.
        storage = torch.ones(pages, 2, 4, dtype=dtype)
        return storage[:, 0], storage[:, 1]

    def make_group(group_id, backend, *layer_names):
        return SimpleNamespace(
            kv_cache_group_id=group_id,
            backend=backend,
            layer_names=layer_names,
        )

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._draft_swa_null_pages_dirty = True
    runner.kernel_block_sizes = [128, 128, 0]
    runner.block_tables = SimpleNamespace(
        _sliding_window_reach=[2047, 0, 2047, 2047],
        block_sizes=[128 * pages_per_manager_block, 128, 128, 128],
    )
    runner.speculator = SimpleNamespace(
        attn_groups=[
            [make_group(0, backend, "missing", "draft", "int8"), make_group(0, other_backend, "other_backend")],
            [make_group(1, backend, "full_attention")],
            [make_group(2, backend, "zero_kernel_size")],
            [make_group(3, backend, "missing_kernel_size")],
        ],
    )
    runner.kv_caches_by_layer = {
        "draft": make_cache(torch.bfloat16),
        "int8": make_cache(torch.int8),
        "other_backend": make_cache(torch.bfloat16),
        "full_attention": make_cache(torch.bfloat16),
        "target": make_cache(torch.bfloat16),
    }
    key, value = runner.kv_caches_by_layer["draft"]
    for cache in (key, value):
        cache[:pages_per_manager_block].fill_(float("nan"))

    runner._clear_draft_swa_null_pages()

    for cache in (key, value):
        assert torch.all(cache[:pages_per_manager_block] == 0)
        assert torch.all(cache[pages_per_manager_block:] == 1)
    for name in ("int8", "other_backend", "full_attention", "target"):
        assert all(torch.all(cache == 1) for cache in runner.kv_caches_by_layer[name])
    assert not runner._draft_swa_null_pages_dirty


def test_clear_draft_swa_null_block_waits_for_cache():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._draft_swa_null_pages_dirty = True
    runner.speculator = SimpleNamespace(
        attn_groups=[
            [SimpleNamespace(kv_cache_group_id=0, backend=AscendAttentionBackend, layer_names=["draft"])],
        ],
    )

    runner._clear_draft_swa_null_pages()
    assert runner._draft_swa_null_pages_dirty

    runner.block_tables = SimpleNamespace(_sliding_window_reach=[2047], block_sizes=[128])
    runner.kernel_block_sizes = [128]
    key = torch.full((2, 4), float("nan"))
    value = key.clone()
    runner.kv_caches_by_layer = {"draft": (key, value)}

    runner._clear_draft_swa_null_pages()
    for cache in (key, value):
        assert torch.all(cache[0] == 0)
        assert torch.all(torch.isnan(cache[1]))
    assert not runner._draft_swa_null_pages_dirty
