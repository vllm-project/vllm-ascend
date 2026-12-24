# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from vllm_ascend.models.glm54.layout import (
    expand_glm54_config,
    indexer_checkpoint_prefix,
    map_quantization_layers,
    remap_glm54_weight_name,
)


def test_checkpoint_layout_expands_idempotently_and_keeps_mtp_out_of_target():
    config = SimpleNamespace(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        indexer_types=["full" if index < 3 or index % 4 == 2 else "shared" for index in range(78)],
    )
    layout = expand_glm54_config(config)
    assert config.num_hidden_layers == 106
    assert config.loop_physical_num_hidden_layers == 78
    assert [layout.physical_layer(slot) for slot in range(106)] == [
        *range(26),
        *range(26, 54),
        *range(26, 54),
        *range(54, 78),
    ]
    assert config.index_topk_pattern[54:82] == "S" * 28
    assert expand_glm54_config(config) == layout
    assert remap_glm54_weight_name("model.layers.54.self_attn.q_b_proj.weight", layout) == (
        "model.layers.82.self_attn.q_b_proj.weight"
    )
    assert remap_glm54_weight_name("model.layers.78.enorm.weight", layout) is None


def test_quantization_exclusions_expand_shared_slots_and_restore_physical_draft_names():
    config = SimpleNamespace(
        num_hidden_layers=6,
        loop_start_layer=2,
        loop_end_layer=4,
        quantization_config={
            "modules_to_not_convert": [
                "model.language_model.layers.2.self_attn.q_b_proj",
                "model.language_model.layers.4.self_attn.o_proj",
                "model.language_model.layers.6.eh_proj",
                "model.visual.blocks.0.attn.qkv",
            ]
        },
    )
    original = config.quantization_config
    layout = expand_glm54_config(config)
    expanded = config.quantization_config
    assert expanded["modules_to_not_convert"] == [
        "model.language_model.layers.2.self_attn.q_b_proj",
        "model.language_model.layers.4.self_attn.q_b_proj",
        "model.language_model.layers.6.self_attn.o_proj",
        "model.language_model.layers.8.eh_proj",
        "model.visual.blocks.0.attn.qkv",
    ]
    expand_glm54_config(config)
    assert config.quantization_config == expanded
    assert map_quantization_layers(expanded, layout, expand=False) == original


def test_indexer_checkpoint_prefix_only_maps_target_coda():
    config = SimpleNamespace(model_type="glm_loop_text", num_hidden_layers=78, loop_start_layer=26, loop_end_layer=54)
    prefix = "model.layers.82.self_attn.indexer.k_cache"
    assert indexer_checkpoint_prefix(prefix, config) == "model.layers.54.self_attn.indexer.k_cache"
    for slot in (26, 54, 81, 106):
        other_prefix = f"model.layers.{slot}.self_attn.indexer.k_cache"
        assert indexer_checkpoint_prefix(other_prefix, config) == other_prefix
    assert indexer_checkpoint_prefix(prefix, SimpleNamespace(model_type="glm_loop_mtp")) == prefix
    assert indexer_checkpoint_prefix(prefix, None) == prefix
