from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm.model_executor.models.interfaces import supports_eagle3

from vllm_ascend.models.deepseek_v4.c4_pages import (
    canonical_pages,
    checked_page_count,
    install_v2_table_guard,
    validate_cpu_pages,
)
from vllm_ascend.models.deepseek_v4.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm_ascend.models.deepseek_v4.projection import projection_input
from vllm_ascend.models.deepseek_v4.rl_lifecycle import (
    image_ranges,
    restore_expert_checkpoint_layout,
    vision_rl_enabled,
)
from vllm_ascend.models.deepseek_v4.vl_model import (
    AscendDeepseekV4ForConditionalGeneration,
)


def test_vision_wrapper_exposes_dspark_aux_hidden_state_interface():
    model = AscendDeepseekV4ForConditionalGeneration.__new__(AscendDeepseekV4ForConditionalGeneration)
    nn.Module.__init__(model)
    language_model = MagicMock()
    model.language_model = language_model

    assert supports_eagle3(model)

    model.set_aux_hidden_state_layers((41, 42, 43))
    language_model.set_aux_hidden_state_layers.assert_called_once_with((41, 42, 43))


@pytest.fixture
def vision_wrapper():
    model = AscendDeepseekV4ForConditionalGeneration.__new__(AscendDeepseekV4ForConditionalGeneration)
    nn.Module.__init__(model)
    hidden = 8
    for i, name in enumerate(("image_start", "image_pad", "image_newline", "image_end")):
        setattr(model, name, nn.Parameter(torch.full((hidden,), float(i + 1), dtype=torch.float32)))

    language_model = MagicMock()
    inputs_embeds = torch.randn(6, hidden, dtype=torch.bfloat16)
    language_model.embed_input_ids.return_value = inputs_embeds
    model.language_model = language_model
    return model


def test_embed_input_ids_replaces_sentinels(vision_wrapper):
    ids = torch.tensor(
        [
            IMAGE_SENTINEL_BASE_ID + 0,  # start
            IMAGE_SENTINEL_BASE_ID + 1,  # pad
            IMAGE_SENTINEL_BASE_ID + 2,  # image (no mm embeddings here)
            IMAGE_SENTINEL_BASE_ID + 3,  # newline
            IMAGE_SENTINEL_BASE_ID + 4,  # end
            100,  # regular token
        ]
    )
    base = vision_wrapper.language_model.embed_input_ids.return_value.clone()
    out = vision_wrapper.embed_input_ids(ids)

    for row, name in enumerate(("image_start", "image_pad", "image_pad", "image_newline", "image_end")):
        assert torch.equal(out[row], getattr(vision_wrapper, name).to(out.dtype))
    assert torch.equal(out[5], base[5])


@pytest.mark.parametrize(
    ("marker", "rows"),
    [("image_start", [0]), ("image_pad", [1, 2]), ("image_newline", [3]), ("image_end", [4])],
)
@pytest.mark.parametrize("replace_parameter", [False, True], ids=["in-place", "new-storage"])
def test_embed_input_ids_uses_updated_marker(vision_wrapper, marker, rows, replace_parameter):
    ids = torch.tensor([*(IMAGE_SENTINEL_BASE_ID + i for i in range(5)), 100])
    before = vision_wrapper.embed_input_ids(ids).clone()
    for _ in range(2):
        parameter = getattr(vision_wrapper, marker)
        if replace_parameter:
            parameter = nn.Parameter(parameter.detach() + 10)
            setattr(vision_wrapper, marker, parameter)
        else:
            with torch.no_grad():
                parameter.add_(10)

        out = vision_wrapper.embed_input_ids(ids)
        expected = before.clone()
        expected[rows] = parameter.to(expected.dtype)

        assert not torch.equal(out, before)
        assert torch.equal(out, expected)
        before = out.clone()


def test_sentinel_table_uses_requested_device_and_dtype(vision_wrapper):
    meta_table = vision_wrapper._get_sentinel_table(torch.bfloat16, torch.device("meta"))
    assert meta_table.device.type == "meta"
    assert meta_table.dtype == torch.bfloat16
    assert meta_table.shape == (5, 8)

    rebuilt = vision_wrapper._get_sentinel_table(torch.float32, torch.device("cpu"))
    assert rebuilt.device.type == "cpu"
    assert rebuilt.dtype == torch.float32
    for row, name in enumerate(("image_start", "image_pad", "image_pad", "image_newline", "image_end")):
        assert torch.equal(rebuilt[row], getattr(vision_wrapper, name))
    assert not rebuilt.requires_grad


def test_embed_input_ids_without_image_params_is_passthrough(vision_wrapper):
    vision_wrapper.image_start = None
    ids = torch.tensor([IMAGE_SENTINEL_BASE_ID, 100])
    out = vision_wrapper.embed_input_ids(ids)
    base = vision_wrapper.language_model.embed_input_ids.return_value
    assert torch.equal(out, base)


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
    with pytest.raises(ValueError, match="validated runner table"):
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
