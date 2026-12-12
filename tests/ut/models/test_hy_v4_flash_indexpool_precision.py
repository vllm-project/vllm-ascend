# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import compressed_indexer
from vllm_ascend.models.hy_v4_flash import native_attention as attention
from vllm_ascend.ops.triton.hy_v4_flash import indexpool_ops
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_ops import pooled_keys, select_pool_candidates


@pytest.mark.parametrize("tp_size,rank", [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
@pytest.mark.parametrize("quantized", [False, True])
def test_prefill_indexer_scores_local_rows_at_their_causal_boundary(monkeypatch, tp_size, rank, quantized):
    group = SimpleNamespace(world_size=tp_size, rank_in_group=rank, device_group=object())
    monkeypatch.setattr(compressed_indexer, "get_tp_group", lambda: group)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: None)
    rows, first_visible = (4096 if quantized else 2048), 32784
    query = torch.arange(rows).to(torch.bfloat16)
    weights = torch.arange(rows)
    ids = torch.arange(rows, dtype=torch.int32)[:, None].expand(-1, compressed_indexer.BUDGET)
    shard_rows = rows // tp_size
    shard = slice(rank * shard_rows, (rank + 1) * shard_rows)

    def score(q, w, pool, visible, stream, ratio=compressed_indexer.RATIO, budget=compressed_indexer.BUDGET):
        assert ratio == compressed_indexer.RATIO and budget == compressed_indexer.BUDGET
        assert torch.equal(q, query[shard]) and torch.equal(w, weights[shard])
        assert visible == first_visible + shard.stop - 16
        return ids[shard], (visible - 1) // compressed_indexer.RATIO, None

    def gather(output, local_ids, *, group):
        assert group is tp_device_group
        assert torch.equal(local_ids, ids[shard])
        output.copy_(ids)

    def merge(group_ids, used_k, offsets, tail, ratio, *, consume_groups):
        assert used_k == (first_visible + rows - 17) // ratio
        return group_ids

    tp_device_group = group.device_group
    score_name = "_score_c8_chunk" if quantized else "_score_chunk"
    select = compressed_indexer.select_many_c8 if quantized else compressed_indexer.select_many
    monkeypatch.setattr(compressed_indexer, score_name, score)
    monkeypatch.setattr(compressed_indexer.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(compressed_indexer, "merge_group_rows", merge)
    assert torch.equal(select(query, weights, None, first_visible, tail=None, tp_shard=True), ids)


@pytest.mark.parametrize(
    "tp_size,has_group,rows,first_visible",
    [
        (1, True, 4096, 32784),
        (8, True, 4096, 32784),
        (4, False, 4096, 32784),
        (4, True, 2048, 32784),
        (4, True, 4112, 32784),
        (4, True, 4096, 8208),
    ],
)
def test_prefill_lic8_keeps_local_scoring_when_tp_sharding_is_unavailable(
    monkeypatch, tp_size, has_group, rows, first_visible
):
    group = SimpleNamespace(world_size=tp_size, rank_in_group=0, device_group=object() if has_group else None)
    monkeypatch.setattr(compressed_indexer, "get_tp_group", lambda: group)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: None)
    query, weights = torch.empty(rows), torch.empty(rows)
    ids = torch.zeros(rows, compressed_indexer.BUDGET, dtype=torch.int32)

    def score(q, w, pool, visible, stream, ratio=compressed_indexer.RATIO, budget=compressed_indexer.BUDGET):
        assert ratio == compressed_indexer.RATIO and budget == compressed_indexer.BUDGET
        assert q is query and w is weights
        assert visible == first_visible + rows - 16
        return ids, (visible - 1) // compressed_indexer.RATIO, None

    def unexpected_gather(*args, **kwargs):
        pytest.fail("rank-local LIC8 must not start a collective")

    monkeypatch.setattr(compressed_indexer, "_score_c8_chunk", score)
    monkeypatch.setattr(compressed_indexer.dist, "all_gather_into_tensor", unexpected_gather)
    monkeypatch.setattr(compressed_indexer, "merge_group_rows", lambda selected, *a, **kw: selected)
    assert compressed_indexer.select_many_c8(query, weights, None, first_visible, tail=None, tp_shard=True) is ids


def test_decode_pool_keys_keep_position_encoding(monkeypatch):
    monkeypatch.setattr(
        compressed_indexer,
        "get_flash_attention_metadata",
        lambda layer_name=None: SimpleNamespace(prefill_reqs=(False,)),
    )
    # Isolate the control flow from the device-only pooling kernel.
    monkeypatch.setattr(
        indexpool_ops,
        "pool_norm",
        lambda raw, projection, ape, gamma, eps: pooled_keys(raw, projection[:128], projection[128:], ape, gamma, eps),
    )
    raw = torch.randn(8, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, 128) * 0.05
    gamma, ape = torch.ones(128), torch.randn(4, 128)
    calls = []

    def rotate(value, positions, **kwargs):
        calls.append(positions.clone())
        phase = positions.float()[:, None] * 10000.0 ** (-torch.arange(0, 64, 2).float() / 64)
        nope, rotary = value.split((64, 64), dim=-1)
        even, odd = rotary.float()[..., ::2], rotary.float()[..., 1::2]
        return torch.cat(
            (
                nope,
                (even * phase.cos() - odd * phase.sin()).to(value.dtype),
                (odd * phase.cos() + even * phase.sin()).to(value.dtype),
            ),
            dim=-1,
        )

    spec = SimpleNamespace(
        metadata_layer_name="model.layers.0.self_attn",
        ratio=4,
        key_projection=SimpleNamespace(weight=torch.cat((weight, weight * 0.7))),
        intra_group_ape=ape,
        key_norm=SimpleNamespace(weight=gamma),
        eps=1e-5,
        rotate=rotate,
        _encode_fp8=lambda value, **kw: value,
    )
    positions = torch.arange(4096, 4104)
    pooled = pooled_keys(raw.reshape(2, 4, 128), weight, weight * 0.7, ape, gamma, spec.eps)
    expected = rotate(pooled, positions[::4])
    calls.clear()

    actual = attention.FlashIndexPool.encode_keys(spec, raw, positions, full_graph=True)

    assert len(calls) == 1
    assert torch.equal(calls[0], positions[::4])
    assert torch.equal(actual, expected)
    moved = attention.FlashIndexPool.encode_keys(spec, raw, positions + 97, full_graph=True)
    assert not torch.equal(actual, moved)


@pytest.mark.parametrize("batch_size", [2, 4, 8])
def test_mixed_short_long_and_padding_keep_candidate_sets(batch_size):
    visible = torch.tensor([-1, 0, 10, 2044, 2047, 2048] * batch_size)
    scores = torch.full((visible.numel(), 1024), -torch.inf)
    long_rows = visible // 4 > 511
    scores[long_rows, :512] = torch.arange(512).float()

    actual = select_pool_candidates(scores, visible, 1024, 4, 511)

    for position, row in zip(visible.tolist(), actual):
        if position < 2048:
            expected = torch.arange(2048).masked_fill(torch.arange(2048) > position, -1)
        else:
            # Scores select groups 1..511; group 512 contributes the tail.
            expected = torch.cat((torch.arange(4, 2048), torch.tensor([2048, -1, -1, -1])))
        assert torch.equal(row, expected)


@pytest.mark.parametrize("visible", [0, 10, 11, 12, 2043, 2044, 2047])
def test_batched_short_indexpool_keeps_all_visible_history(visible):
    scores = torch.full((6, 1024), -torch.inf)
    positions = torch.full((6,), visible, dtype=torch.int64)

    actual = select_pool_candidates(scores, positions, 1024, 4, 511)

    expected = torch.arange(2048).expand(6, -1).clone()
    expected.masked_fill_(expected > positions[:, None], -1)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("wrapped", [False, True])
def test_indexpool_checkpoint_shards_and_engram_pack_share_one_loading_session(monkeypatch, wrapped):
    from unittest.mock import Mock

    from vllm.config import DeviceConfig, LoadConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import linear
    from vllm_ascend.models.hy_v4_flash.engram import FlashEngram

    from vllm_ascend.models.hy_v4_flash.native_model import AscendHYV4FlashForCausalLM, AscendHYV4FlashModel
    from vllm_ascend.models.hy_v4_flash.vl_model import HYV4FlashVLForConditionalGeneration

    # Exercise the target's actual loader and only allocate the projection under test.
    config = SimpleNamespace(
        num_hidden_layers=1,
        engram_layer_ids=[],
        num_nextn_predict_layers=0,
        compressed_indexer_compress_ratio=4,
        compressed_indexer_group_topk=2,
        compressed_indexer_num_attention_heads=1,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-6,
        q_lora_rank=16,
        hidden_size=16,
    )
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        indexer = compressed_indexer.FlashIndexPool(config, None, {}, "model.layers.0.indexer")
    projection = indexer.key_projection
    assert projection.skip_weight_nz_conversion and projection.weight.dtype == torch.float32

    target = AscendHYV4FlashForCausalLM.__new__(AscendHYV4FlashForCausalLM)
    torch.nn.Module.__init__(target)
    target.config = config
    target._weight_loading_depth = 0
    target._seen_weights, target._loaded_weights = set(), set()
    target._load_config = LoadConfig()
    target._pack_prefill_engram_weights = True
    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    torch.nn.Module.__init__(model)
    target.model = model
    model.config, model.loaded_parts, model.pipeline_parallel = config, {}, False
    model.local_engram_layer_ids = []
    model.get_expert_mapping = lambda: []
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].indexer = torch.nn.Module()
    model.layers[0].indexer.key_projection = projection
    engram = FlashEngram.__new__(FlashEngram)
    torch.nn.Module.__init__(engram)
    model.layers[0].engram_layer = engram
    engram.pack_prefill_weights, engram.pack_decode_weights = Mock(), Mock()

    def load_shard(name, value):
        weights = [(f"model.layers.0.compressed_indexer.{name}.weight", torch.full((128, 128), value))]
        if wrapped:
            weights = [(f"language_model.model.{n}", w) for n, w in weights]
            mapped = HYV4FlashVLForConditionalGeneration.hf_to_vllm_mapper.apply(weights)
            weights = [(n.removeprefix("language_model."), w) for n, w in mapped]
        return target.load_weights(weights)

    for version, order in enumerate([(1, 0), (0, 1)], 1):
        with target.weight_loading_session():
            for shard in order:
                name = ("key_value_projection", "key_gate_projection")[shard]
                assert load_shard(name, float(version + shard)) == {"model.layers.0.indexer.key_projection.weight"}
                assert engram.pack_decode_weights.call_count == version - 1
        assert engram.pack_prefill_weights.call_count == engram.pack_decode_weights.call_count == version
        value, gate = projection.weight.chunk(2, dim=0)
        assert value.is_contiguous() and gate.is_contiguous()
        assert torch.all(value == version) and torch.all(gate == version + 1)
    with pytest.raises(ValueError, match=r"not initialized from checkpoint: .*key_projection\.weight\.0"):
        load_shard("key_gate_projection", 3.0)
    with pytest.raises(ValueError, match="Duplicate Flash checkpoint weight"), target.weight_loading_session():
        load_shard("key_gate_projection", 4.0)
        load_shard("key_gate_projection", 5.0)
    assert target._weight_loading_depth == 0
    assert engram.pack_prefill_weights.call_count == engram.pack_decode_weights.call_count == 2


@pytest.mark.parametrize("start,end", [(0, 42), (0, 5), (5, 15), (35, 42)])
def test_stage_engram_initialization_satisfies_upstream_checkpoint_verifier(start, end):
    from vllm_ascend.models.hy_v4_flash.native_model import AscendHYV4FlashModel

    global_ids = [2, 12, 22, 32]
    config = SimpleNamespace(engram_layer_ids=global_ids.copy(), engram_max_ngram_size=3)
    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    torch.nn.Module.__init__(model)
    model.config = config
    model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(42)])
    model.engram_hash_indices = {layer - 1: index for index, layer in enumerate(global_ids) if start <= layer - 1 < end}
    model.engram_hash_cls = lambda config, dummy: SimpleNamespace(layout=object())
    model.engram_cls = lambda *args: SimpleNamespace(multi_head_embedding=SimpleNamespace(fp8=False))
    model._init_stage_engram(SimpleNamespace(load_config=SimpleNamespace(load_format="auto")), "model")

    expected_ids = [layer for layer in global_ids if start <= layer - 1 < end]
    assert model.local_engram_layer_ids == expected_ids
    assert config.engram_layer_ids == global_ids
    if expected_ids:
        with pytest.raises(ValueError, match="Missing Engram checkpoint weights"):
            model.verify_loaded_parts()
    for layer in expected_ids:
        prefix = f"layers.{layer - 1}.engram_layer."
        model.loaded_parts[prefix + "lookup_table"] = {None}
        model.loaded_parts[prefix + "multi_head_embedding.embedding.weight"] = {None}
    model.verify_loaded_parts()


@pytest.mark.parametrize("projection", ["q_a_proj", "kv_a_proj_with_mqa"])
def test_ascend_checkpoint_mapper_keeps_separate_mla_projections(projection):
    from vllm_ascend.models.hy_v4_flash.native_model import AscendHYV4FlashForCausalLM

    weight = torch.randn(16, 16)
    name = f"model.layers.0.self_attn.{projection}.weight"
    mapped = list(AscendHYV4FlashForCausalLM.hf_to_vllm_mapper.apply([(name, weight)]))
    assert len(mapped) == 1
    assert mapped[0][0] == name
    assert mapped[0][1] is weight
    assert not hasattr(weight, "shard_id")
