# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v4.c4_pages import (
    canonical_pages,
    checked_page_count,
    install_v2_table_guard,
    validate_cpu_pages,
)
from vllm_ascend.models.deepseek_v4.projection import projection_input
from vllm_ascend.models.deepseek_v4.rl_lifecycle import (
    image_ranges,
    restore_expert_checkpoint_layout,
    vision_rl_enabled,
)


@pytest.mark.parametrize("use_v2", [False, True])
def test_vision_rl_scope(use_v2):
    hf = SimpleNamespace(model_type="deepseek_v4", hidden_size=4096, index_n_heads=64, vision_n_layers=32)
    model = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
    config = SimpleNamespace(model_config=model, quant_config=None, use_v2_model_runner=use_v2)
    ascend = SimpleNamespace(rl_config=SimpleNamespace(enabled=True))
    assert vision_rl_enabled(config, ascend)
    for obj, key, value in (
        (hf, "model_type", "other"),
        (hf, "vision_n_layers", 0),
        (model, "dtype", torch.float16),
        (config, "quant_config", object()),
        (ascend.rl_config, "enabled", False),
    ):
        original = getattr(obj, key)
        setattr(obj, key, value)
        assert not vision_rl_enabled(config, ascend)
        setattr(obj, key, original)


@pytest.mark.parametrize("rows", [0, 1, 15, 16, 17])
def test_projection_padding(rows):
    x = torch.ones(rows, 4, dtype=torch.bfloat16)
    padded, count = projection_input(x)
    assert count == rows
    assert padded.shape == (16 if 0 < rows < 16 else rows, 4)
    torch.testing.assert_close(padded[:rows], x)
    assert not padded[rows:].count_nonzero()


@pytest.mark.parametrize("capacity", [2, 16, 32])
def test_c4_pages_follow_logical_slots(capacity):
    cache = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2, 1, 1)
    table = torch.tensor([[3, -1], [2, 3]], dtype=torch.int32)
    validate_cpu_pages(table, len(cache))
    copied, mapped = canonical_pages(cache, table, len(cache), capacity)
    assert copied.shape[0] == 1 + capacity * 2
    assert mapped.tolist() == [[1, -1], [3, 4]]
    torch.testing.assert_close(copied[[0, 1, 3, 4]], cache[[0, 3, 2, 3]])
    with pytest.raises(ValueError, match="Invalid table page"):
        validate_cpu_pages(torch.tensor([[4]]), len(cache))


def test_v2_image_ranges_follow_batch_order_and_skip_padding():
    def image(offset):
        return SimpleNamespace(modality="image", mm_position=SimpleNamespace(offset=offset, length=8))

    features = {"a": [image(4), image(15)], "b": [SimpleNamespace(modality="audio"), image(1)]}
    assert image_ranges(["b", "text", "a"], features, 4) == {0: [(3, 8)], 2: [(7, 11), (15, 22)]}
    assert not image_ranges(["text"], features, 4)


def test_v2_page_validation_before_append():
    table = torch.zeros((2, 4), dtype=torch.int32)
    calls = []
    tables = SimpleNamespace(
        input_block_tables=[table],
        blocks_per_kv_block=[1],
        append_block_ids=lambda *args: calls.append(args),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(use_v2_model_runner=True),
        block_tables=tables,
        kv_cache_config=SimpleNamespace(num_blocks=4),
    )
    install_v2_table_guard(runner)
    tables.append_block_ids(0, ([3, -1],), True)
    for invalid in [-2, 4]:
        with pytest.raises(ValueError, match="Invalid table page"):
            tables.append_block_ids(0, ([invalid],), False)
    assert calls == [(0, ([3, -1],), True)]
    cache = torch.empty(4)
    assert checked_page_count(runner, cache, table[:1]) == 4
    with pytest.raises(AssertionError):
        checked_page_count(runner, cache, table.clone())


def test_restore_expert_layout_is_idempotent_across_weight_buckets():
    experts = torch.nn.Module()
    experts.w13_weight = torch.nn.Parameter(torch.randn(2, 3, 8))
    experts.w2_weight = torch.nn.Parameter(torch.randn(2, 4, 3))
    expected = [p.detach().transpose(1, 2).clone() for p in experts.parameters()]
    pointers = [p.data_ptr() for p in experts.parameters()]
    for _ in range(2):
        restore_expert_checkpoint_layout(experts)
        for p, value, ptr in zip(experts.parameters(), expected, pointers, strict=True):
            assert p.data_ptr() == ptr
            torch.testing.assert_close(p, value)
