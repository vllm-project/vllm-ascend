# SPDX-License-Identifier: Apache-2.0


from types import SimpleNamespace

import pytest
import vllm.envs as vllm_envs

from tests.ut.glm54_utils import config
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.layout import (
    Glm54Layout,
    default_glm54_pp_partition,
    expanded_index_pattern,
    glm54_inbound_anchor,
    glm54_loop_cuts,
    glm54_pp_cuts,
    glm54_stage_plans,
)


@pytest.fixture(autouse=True)
def loop_stages_not_overlapped(monkeypatch):
    # These tests build no Ascend config, which the switch is read from: it reads as off.
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: False)


READ_SWITCH = glm54_config.overlap_loop_stages  # before the fixture below stands in for it


def checkpoint_indexer_types():
    """The checkpoint's indexer roles: full at layers 0-2 and at every fourth layer."""
    return ["full" if index < 3 or index % 4 == 2 else "shared" for index in range(78)]


def checkpoint_layout_config():
    """The checkpoint's 78 physical layers: 26 prelude, 28 loop, 24 coda, two cycles."""
    value = config()
    value.model_config.hf_config = glm54_config.GlmLoopTextConfig(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        num_hidden_layers=78,
        indexer_types=checkpoint_indexer_types(),
    )
    return value


def test_pp_stages_that_share_the_loop_need_tensor_parallel_1_and_eager_execution(monkeypatch):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "4,4")
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)
    value.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="stages that share the loop require TP=1"):
        validate_glm54_config(value)
    value.parallel_config.tensor_parallel_size = 1
    value.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="stages that share the loop require eager execution"):
        validate_glm54_config(value)


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        # The partition counts execution slots, not the 6 physical layers.
        ("4,4,0", "does not match"),
        ("2,4", "does not match"),
        ("0,8", "stage 0 owns no layers; every stage needs at least one"),
        # A stage that shares the loop runs the same layers in every cycle.
        ("3,5", "stage 0 runs 1 of the 4 loop executions"),
    ],
)
def test_pp_partition_must_cover_the_slots_and_give_every_stage_whole_cycles(monkeypatch, partition, message):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    with pytest.raises(ValueError, match=message):
        validate_glm54_config(value)


def test_pp_stages_outside_the_loop_must_start_on_a_full_indexer(monkeypatch):
    value = config()
    value.model_config.hf_config.indexer_types = ["full", "shared"] * 3
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "1,7")
    with pytest.raises(ValueError, match="stage 1 starts at layer 1, which reuses the top-k indices"):
        validate_glm54_config(value)
    # Inside the loop the rule bends: the stage before sends the table along.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "4,4")
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "0,0,2,6")
    with pytest.raises(ValueError, match="stage 0 owns no layers; every stage needs at least one"):
        validate_glm54_config(value)
    for partition in ("2,6", "2,4,2"):
        value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
        monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
        assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


def test_pp_multimodal_is_rejected(monkeypatch):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,6")
    value.model_config.hf_text_config = config().model_config.hf_config
    with pytest.raises(ValueError, match="GLM-5.4 multimodal requires PP=1"):
        validate_glm54_config(value)


@pytest.mark.parametrize("enabled_by", ["attention_config", "kv_transfer_config"])
def test_pp_with_hisparse_is_rejected(monkeypatch, enabled_by):
    """HiSparse was enabled for GLM-5.4 without pipeline parallelism in mind: the stages sharing the loop
    have not been tried on its pooled caches, so the combination is refused when the engine starts."""
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,6")
    if enabled_by == "attention_config":
        value.attention_config.hisparse_config = object()
    else:
        value.kv_transfer_config = SimpleNamespace(kv_connector="HiSparseConnector", kv_role="kv_both")
    with pytest.raises(ValueError, match="GLM-5.4 with HiSparse requires PP=1"):
        validate_glm54_config(value)


@pytest.mark.parametrize("partition", ["26,80", "26,56,24", "14,12,56,24", "1,1,4,4,4,4,4,4,56,4,4,4,4,4,4"])
def test_checkpoint_layout_accepts_the_balanced_pp_partition(monkeypatch, partition):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)


@pytest.mark.parametrize(
    "partition",
    [
        "26,32,24,24",
        "34,24,24,24",
        "26,32,48",
        "42,64",
        "26,8,8,8,32,24",
        # Cuts inside a group of layers sharing one indexer: the table travels with the hand-off.
        "54,52",
        "26,28,28,24",
        "28,78",
        "26,26,30,24",
    ],
)
def test_checkpoint_layout_shares_the_loop_even_between_full_indexer_layers(monkeypatch, partition):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        # Before and after the loop, a stage may not start on a layer that reuses the previous stage's top-k indices.
        ("3,103", "stage 1 starts at layer 3, which reuses the top-k indices"),
        ("83,23", "stage 1 starts at layer 83, which reuses the top-k indices"),
        # Every stage runs whole cycles.
        ("27,79", "stage 0 runs 1 of the 56 loop executions"),
    ],
)
def test_checkpoint_layout_rejects_cuts_outside_the_loop_that_are_not_full_indexer_layers(
    monkeypatch, partition, message
):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    with pytest.raises(ValueError, match=message):
        validate_glm54_config(value)


@pytest.mark.parametrize(
    ("partition", "overlapped"),
    [
        ("26,28,28,24", True),
        ("26,32,24,24", True),
        ("34,24,24,24", True),
        # The loop's last stage must not be the pipeline's, and must run no coda layers.
        ("26,32,48", False),
        ("54,52", False),
    ],
)
def test_overlapped_loop_needs_a_coda_only_stage_after_the_loop(monkeypatch, partition, overlapped):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: True)
    if overlapped:
        assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)
    else:
        with pytest.raises(ValueError, match="overlap_loop_stages needs a stage after the loop's last one"):
            validate_glm54_config(value)
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: False)
    assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)


def test_eight_stage_pipeline_cuts_the_loop_four_ways(monkeypatch):
    """Eight cards: the loop on four stages of seven layers each, the prelude and the coda on two stages each."""
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = 8
    # Upstream's even split hands the third stage 13 of the 56 loop executions.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    with pytest.raises(ValueError, match="stage 2 runs 13 of the 56 loop executions"):
        validate_glm54_config(value)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "14,12,14,14,14,14,12,12")
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: True)
    assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)
    layout = Glm54Layout(26, 28, 2, 78)
    plans = glm54_stage_plans(layout, [14, 12, 14, 14, 14, 14, 12, 12])
    assert plans[0].loop_stages == 4
    assert (plans[0].loop_first_rank, plans[5].coda, plans[6].prelude) == (2, (0, 0), (0, 0))
    assert [plan.loop for plan in plans] == [None, None, (0, 7), (7, 14), (14, 21), (21, 28), None, None]
    inside = [((0, 0), (0, 0)) for _ in range(4)]
    assert [(plan.prelude, plan.coda) for plan in plans] == [
        ((0, 14), (0, 0)),
        ((14, 26), (0, 0)),
        *inside,
        ((0, 0), (82, 94)),
        ((0, 0), (94, 106)),
    ]
    # No cut of the loop falls on a full indexer: the second, third and fourth loop stages read the
    # table the stage before selected, as on the four-stage pipeline.
    pattern = expanded_index_pattern(checkpoint_indexer_types(), layout)
    assert [glm54_inbound_anchor(layout, pattern, cut) for cut in (33, 40, 47)] == [30, 38, 46]
    # The loop is the region that keeps the stages busiest: it has 56 of the 106 executions.
    assert [plan.slots(layout) for plan in plans][2] == (*range(26, 33), *range(54, 61))
    # Six stages: the prelude and the coda whole, as the four-stage pipeline has them.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "26,14,14,14,14,24")
    value.parallel_config.pipeline_parallel_size = 6
    assert validate_glm54_config(value) == Glm54Layout(26, 28, 2, 78)


def test_pp_partition_errors_name_a_balanced_partition(monkeypatch):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = 4
    # Upstream's even split hands the second stage 27 of the 56 loop executions.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    with pytest.raises(
        ValueError, match="stage 1 runs 27 of the 56 loop executions.*VLLM_PP_LAYER_PARTITION=14,12,56,24"
    ):
        validate_glm54_config(value)


def test_balanced_pp_partition_cuts_only_outside_the_loop():
    layout = Glm54Layout(26, 28, 2, 78)
    pattern = expanded_index_pattern(checkpoint_indexer_types(), layout)
    # Pass 1 keeps the checkpoint's every-fourth full indexer; pass 2 only reuses them,
    # so the full slots jump from 50 to 82.
    assert [slot for slot, role in enumerate(pattern) if role == "F"] == [0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)]
    assert pattern[54:82] == "S" * 28
    # A stage sharing the loop starts on one of the loop's full indexers.
    assert glm54_loop_cuts(layout, pattern) == [*range(30, 54, 4)]
    cuts = [1, 2, *range(6, 27, 4), *range(82, 103, 4)]
    assert glm54_pp_cuts(layout, pattern, 0, layout.effective_layers) == cuts
    assert default_glm54_pp_partition(layout, pattern, 2) == [26, 80]
    assert default_glm54_pp_partition(layout, pattern, 3) == [26, 56, 24]
    assert default_glm54_pp_partition(layout, pattern, 4) == [14, 12, 56, 24]
    widest = default_glm54_pp_partition(layout, pattern, 15)
    assert widest[8] == 56 and widest.count(4) == 12 and widest.count(1) == 2
    with pytest.raises(ValueError, match="at most 15 pipeline stages"):
        default_glm54_pp_partition(layout, pattern, 16)
    # A stage that continues the loop may start on a shared layer: it then reads layer 38's table.
    assert glm54_inbound_anchor(layout, pattern, 40) == 38
    assert glm54_inbound_anchor(layout, pattern, 39) == 38
    assert [cut for cut in range(28) if glm54_inbound_anchor(layout, pattern, cut) is not None] == [27]
    for cut in (26, 30, 42, 82, 83, 105):
        assert glm54_inbound_anchor(layout, pattern, cut) is None
    assert glm54_pp_cuts(layout, pattern, 0, 26) == [1, 2, *range(6, 26, 4)]
    assert glm54_pp_cuts(layout, pattern, 82, 106) == [*range(86, 103, 4)]


@pytest.mark.parametrize(
    ("value", "message"),
    [(True, "needs a stage after the loop"), ("maybe", "overlap_loop_stages must be a boolean"), (1, None)],
)
def test_switch_is_read_from_additional_config_before_the_ascend_config_exists(monkeypatch, value, message):
    # The model's config hook runs before the Ascend config is built and reads the key itself.
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", READ_SWITCH)
    config = checkpoint_layout_config()
    config.parallel_config.pipeline_parallel_size = 3
    config.additional_config = {"overlap_loop_stages": value}
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "26,32,48")
    if message:
        with pytest.raises(ValueError, match=message):
            validate_glm54_config(config)
    else:
        # A truthy value reads as on, by the rules the typed config applies.
        config.parallel_config.pipeline_parallel_size = 4
        monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "26,28,28,24")
        assert validate_glm54_config(config) == Glm54Layout(26, 28, 2, 78)
