# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import ihc


def _native_head():
    head = object.__new__(ihc.FlashHCHeadLayer)
    torch.nn.Module.__init__(head)
    head.register_buffer("_native_head_phi", None, persistent=False)
    head.register_buffer("_native_head_alpha", None, persistent=False)
    head.register_buffer("_native_head_bias", None, persistent=False)
    head.hc_head_fn = SimpleNamespace(weight=torch.arange(8, dtype=torch.float32).reshape(2, 4))
    head.hc_head_scale = torch.nn.Parameter(torch.tensor([0.5]))
    head.hc_head_base = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    return head


def test_native_head_weights_repack_after_weight_reload():
    head = _native_head()
    assert head._native_head_phi is None

    head.pack_native_head_weights()
    weight = head.hc_head_fn.weight
    torch.testing.assert_close(head._native_head_phi, torch.cat((weight, torch.zeros_like(weight)), 0))
    torch.testing.assert_close(head._native_head_alpha, torch.tensor([0.5, 0.0]))
    torch.testing.assert_close(head._native_head_bias, torch.tensor([1.0, 2.0, 0.0, 0.0]))

    with torch.no_grad():
        head.hc_head_fn.weight.fill_(3.0)
        head.hc_head_scale.fill_(0.25)
        head.hc_head_base.fill_(-1.0)
    head.pack_native_head_weights()
    torch.testing.assert_close(head._native_head_phi, torch.cat((torch.full((2, 4), 3.0), torch.zeros(2, 4)), 0))
    torch.testing.assert_close(head._native_head_alpha, torch.tensor([0.25, 0.0]))
    torch.testing.assert_close(head._native_head_bias, torch.tensor([-1.0, -1.0, 0.0, 0.0]))


@pytest.mark.parametrize("wrapped", [False, True])
def test_indexpool_checkpoint_shards_and_engram_pack_share_one_loading_session(monkeypatch, wrapped):
    from unittest.mock import Mock

    from vllm.config import DeviceConfig, LoadConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import linear

    from vllm_ascend.models.hy_v4_flash import attention as compressed_indexer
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
    target.quant_config = None
    target._weight_loading_depth = 0
    target._seen_weights, target._loaded_weights = set(), set()
    target._load_config = LoadConfig()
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


@pytest.mark.parametrize("static", [False, True])
def test_flash_shard_audit_uses_local_expert_placement(static):
    from vllm_ascend.models.hy_v4_flash.native_model import AscendHYV4FlashModel

    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    torch.nn.Module.__init__(model)
    model.local_engram_layer_ids = []
    model.loaded_parts = {}
    model._static_eplb = static
    model.num_local_physical_experts = 2
    model.experts = torch.nn.Module()
    model.experts.ep_rank = 1
    model.experts.expert_map_manager = SimpleNamespace(expert_map=torch.tensor([-1, -1, 0, 1]))
    if static:
        # Rank 1 owns physical IDs 2 and 3 but loads logical experts 3 and 0.
        model.experts._static_logical_to_local_slot = {3: 0, 0: 1}
    first, second = (3, 0) if static else (2, 3)
    name = "experts.w13_weight"
    model._record_part(name, (first, "w1"))
    model._record_part(name, (first, "w3"))
    model._record_part(name, (second, "w1"))
    with pytest.raises(ValueError, match="Incomplete Flash checkpoint shards"):
        model.verify_loaded_parts()
    model._record_part(name, (second, "w3"))
    for expert in (first, second):
        model._record_part("experts.w2_weight", (expert, "w2"))
    model.verify_loaded_parts()
    with pytest.raises(ValueError, match="Duplicate Flash checkpoint"):
        model._record_part(name, (first, "w1"))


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
