# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.hy_v4_flash", exc_type=ModuleNotFoundError)


@pytest.mark.parametrize("fp8", [False, True])
def test_engram_lookup_respects_local_shard_and_invalid_rows(fp8):
    from vllm_ascend.models.hy4_flash.model import AscendFlashEmbedding

    table = AscendFlashEmbedding.__new__(AscendFlashEmbedding)
    nn.Module.__init__(table)
    table.head_start, table.head_end = 1, 3
    table.vocab_start = 100
    table.fp8 = fp8
    values = torch.tensor([[2, 4], [1, 3]], dtype=torch.bfloat16)
    table.embedding = nn.Module()
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    table.embedding.weight = nn.Parameter(values.to(dtype), requires_grad=False)
    factors = torch.tensor([0.5, 2.0], dtype=torch.bfloat16)
    if fp8:
        table.embedding.weight_scale_inv = nn.Parameter(factors, requires_grad=False)
    hashes = torch.tensor([[7, 100, 101, 3], [8, -1, 102, 4]], dtype=torch.int32)
    expected = torch.cat((values[None].float(), torch.zeros(1, 2, 2)))
    if fp8:
        expected *= factors[None, :, None]
    torch.testing.assert_close(table(hashes), expected)


def test_long_flash_swa_indices_keep_only_the_causal_window():
    from vllm_ascend.models.hy4_flash.long_context import _swa_indices

    assert _swa_indices(torch.tensor([0, 2, 3, 10]), 4).tolist() == [
        [0, -1, -1, -1],
        [0, 1, 2, -1],
        [0, 1, 2, 3],
        [7, 8, 9, 10],
    ]


def test_long_flash_paged_rows_with_remapped_pages():
    from vllm_ascend.models.hy4_flash.long_context import _cache_rows, _write_cache_rows

    cache = torch.zeros(4, 2, 1, 3)
    positions = torch.tensor([0, 1, 2, 3, 4])
    block_table = torch.tensor([3, 1, 0])
    slots = block_table[positions // 2] * 2 + positions % 2
    values = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    _write_cache_rows(cache, slots, values)
    torch.testing.assert_close(_cache_rows(cache, block_table, positions), values)
    torch.testing.assert_close(cache[2], torch.zeros_like(cache[2]))


def test_long_flash_indexpool_ranks_groups_and_unconditionally_includes_tail():
    from vllm_ascend.models.hy4_flash.long_context import AscendHYV4FlashIndexPool

    indexer = AscendHYV4FlashIndexPool.__new__(AscendHYV4FlashIndexPool)
    nn.Module.__init__(indexer)
    indexer.num_heads, indexer.group_budget, indexer.ratio = 1, 2, 4
    query = torch.ones((2, 1, 128), dtype=torch.bfloat16)
    weights = torch.ones((2, 1), dtype=torch.float32)
    keys = torch.arange(1, 6, dtype=torch.bfloat16)[:, None].expand(-1, 128)
    output = indexer._select_indices(query, weights, keys, torch.tensor([1, 18]))
    assert output[0].tolist() == [0, 1] + [-1] * 10
    assert output[1].tolist() == list(range(8, 19)) + [-1]


def test_long_flash_indexpool_preserves_near_tie_at_topk_cutoff():
    from vllm_ascend.models.hy4_flash.long_context import AscendHYV4FlashIndexPool

    indexer = AscendHYV4FlashIndexPool.__new__(AscendHYV4FlashIndexPool)
    nn.Module.__init__(indexer)
    indexer.num_heads, indexer.group_budget, indexer.ratio = 2, 1, 4
    query = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    query[0, 1].zero_()
    query[0, 1, 1] = 1
    keys = torch.ones((2, 128), dtype=torch.bfloat16)
    keys[1, :2] = torch.tensor([1.25, 0.875], dtype=keys.dtype)
    weights = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    positions = torch.tensor([9])

    # Head 0 scores are 128 and 128.125. Rounding both to BF16 makes the
    # lower-weighted second head choose the wrong group without a top-k tie.
    output = indexer._select_indices(query, weights, keys, positions)
    assert output.tolist() == [[4, 5, 6, 7, 8, 9, -1, -1]]


def test_long_flash_indexpool_completes_group_across_prefill_chunks():
    from vllm_ascend.models.hy4_flash.long_context import (
        AscendHYV4FlashIndexPool,
        _cache_rows,
        _write_cache_rows,
    )

    raw = torch.zeros(4, 2, 1, 128, dtype=torch.bfloat16)
    pool = torch.zeros_like(raw)
    block_table = torch.tensor([3, 1, 0, 2])
    positions = torch.arange(8)
    slots = block_table[positions // 2] * 2 + positions % 2
    keys = torch.arange(1, 9, dtype=torch.bfloat16)[:, None].expand(-1, 128)
    _write_cache_rows(raw, slots, keys)
    indexer = AscendHYV4FlashIndexPool.__new__(AscendHYV4FlashIndexPool)
    nn.Module.__init__(indexer)
    indexer.ratio = 4
    indexer.key_projection = lambda x: torch.cat((x, x), dim=-1)
    indexer.intra_group_ape = nn.Parameter(torch.zeros(4, 128))
    indexer.eps = 1e-6
    indexer.key_norm = nn.RMSNorm(128, eps=indexer.eps)
    indexer.rope_dim = 0
    indexer.rope_parameters = {}
    indexer._write_completed_groups(raw, pool, block_table[None], [(0, 0, 4, 3, 7)], raw.device)
    assert torch.count_nonzero(_cache_rows(pool, block_table, torch.tensor([1]))) == 0
    indexer._write_completed_groups(raw, pool, block_table[None], [(0, 0, 1, 7, 8)], raw.device)
    # Each key normalizes to a constant vector. FWHT and FP8 rounding
    # retain only the first lane; its dequantized value is 352 / 32.
    expected = torch.zeros((2, 128), dtype=torch.bfloat16)
    expected[:, 0] = 11
    torch.testing.assert_close(_cache_rows(pool, block_table, torch.arange(2)), expected)


def test_indexpool_quantizes_bf16_rows_with_power_of_two_scales():
    from vllm_ascend.models.hy4_flash.indexpool import INDEX_DIM, fwht_quantize

    quantized, scale = fwht_quantize(torch.ones((1, INDEX_DIM), dtype=torch.bfloat16))
    expected = torch.zeros((1, INDEX_DIM))
    expected[0, 0] = 352
    torch.testing.assert_close(quantized.float(), expected)
    torch.testing.assert_close(scale, torch.tensor([2**-5]))


def test_flash_checkpoint_mapper_preserves_packed_weight_order():
    from vllm_ascend.models.hy4_flash.model import AscendHYV4FlashForCausalLM, AscendHYV4FlashVLForConditionalGeneration

    names = ["q_a_proj", "kv_a_proj_with_mqa"]
    for model in (AscendHYV4FlashForCausalLM, AscendHYV4FlashVLForConditionalGeneration):
        assert model.packed_modules_mapping["fused_qkv_a_proj"] == names

    mapper = AscendHYV4FlashForCausalLM.hf_to_vllm_mapper
    prefix = "model.layers.0.self_attn."
    for shard, name in enumerate(names):
        for leaf in ("weight", "weight_scale_inv"):
            [(mapped, weight)] = mapper.apply([(prefix + f"{name}.{leaf}", torch.empty(1))])
            assert mapped == prefix + f"fused_qkv_a_proj.{leaf}"
            assert weight.shard_id == shard
    for shard, name in enumerate(("key_value_projection", "key_gate_projection")):
        [(mapped, weight)] = mapper.apply([(prefix + f"compressed_indexer.{name}.weight", torch.empty(1))])
        assert mapped == prefix + "indexer.key_projection.weight"
        assert weight.shard_id == shard


def test_flash_loader_fills_the_replicated_qkv_and_indexpool_shards(monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    from vllm_ascend.models.hy4_flash.model import AscendHYV4FlashForCausalLM, AscendHYV4FlashModel

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))
    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    nn.Module.__init__(model)
    model.loaded_parts = {}
    model.local_engram_layer_ids = []
    model.get_expert_mapping = lambda: []
    layer = nn.Module()
    layer.self_attn = nn.Module()
    attention = layer.self_attn
    attention.long_context = True
    attention.fused_qkv_a_proj = MergedColumnParallelLinear(2, [3, 1], bias=False, disable_tp=True)
    attention.indexer = nn.Module()
    attention.indexer.key_projection = MergedColumnParallelLinear(2, [2, 2], bias=False, disable_tp=True)
    model.layers = nn.ModuleList([layer])

    q_a = torch.full((3, 2), 1.0)
    kv_a = torch.full((1, 2), 2.0)
    values = torch.full((2, 2), 3.0)
    gates = torch.full((2, 2), 4.0)
    prefix = "model.layers.0.self_attn."
    checkpoint = [
        (prefix + name, weight)
        for name, weight in (
            ("q_a_proj.weight", q_a),
            ("kv_a_proj_with_mqa.weight", kv_a),
            ("compressed_indexer.key_value_projection.weight", values),
            ("compressed_indexer.key_gate_projection.weight", gates),
        )
    ]
    mapped = AscendHYV4FlashForCausalLM.hf_to_vllm_mapper.apply(checkpoint)
    loaded = model.load_weights((name.removeprefix("model."), value) for name, value in mapped)
    model.verify_loaded_parts()
    assert loaded == {
        "layers.0.self_attn.fused_qkv_a_proj.weight",
        "layers.0.self_attn.indexer.key_projection.weight",
    }
    torch.testing.assert_close(attention.fused_qkv_a_proj.weight, torch.cat((q_a, kv_a)))
    torch.testing.assert_close(attention.indexer.key_projection.weight, torch.cat((values, gates)))


def test_flash_engram_hash_writes_the_upstream_output_layout(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import hash_state
    from vllm_ascend.models.hy4_flash.model import AscendFlashNgramHashState

    config = SimpleNamespace(
        engram_layer_ids=[1],
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=4,
        engram_pad_id=0,
        engram_seed=42,
        engram_layer_head_vocab_sizes={"1": [[11, 13], [17, 19]]},
        vocab_size=5,
    )
    state = AscendFlashNgramHashState(config)
    state.load_lookup(torch.tensor([5, 7, 9]))
    assert state.token_map.tolist() == [5, 7, 9, 5, 5]
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4]),
        seq_lens_gpu=torch.tensor([4]),
        num_actual_tokens=3,
    )
    monkeypatch.setattr(hash_state, "_REQUEST_INDEX", lambda args, grid: None)

    def hash_ids(args, grid):
        assert args["num_heads"] == 2
        assert args["cache"] is None
        assert args["pad_id"] == 5
        args["output"].copy_(state.offsets[None] - 1)

    monkeypatch.setattr(hash_state, "_HASH_IDS", hash_ids)
    output = torch.empty(1, 4, 4, dtype=torch.int32)
    state.prepare_hashes(torch.tensor([3, 0, 5, 1]), torch.tensor([[-1, -1]]), metadata, output)
    assert output.tolist() == [[[10, 23, 40, 59], [-1] * 4, [-1] * 4, [-1] * 4]]
    state.prepare_hashes(torch.tensor([3, 0, 5, 1]), None, None, output)
    assert torch.all(output == -1)


def test_flash_engram_loads_stacked_weights_and_ignores_invalid_tokens(monkeypatch):
    from vllm.models.hy_v4_flash.common import engram as upstream_engram

    from vllm_ascend.models.hy4_flash import model

    monkeypatch.setattr(upstream_engram, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(upstream_engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(model, "loads_dummy_weights", lambda config: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=2, hc_mult=2)),
        engram_config=SimpleNamespace(
            disk_offload=False, embedding_across_dp=False, dp_shared_memory=False, cpu_offload=False
        ),
    )
    layout = SimpleNamespace(layer_ids=[1], primes=[[[2]]], head_dim=2)
    layer = model.AscendFlashEngram(config, layout, 1, "")
    assert layer.load_weight("key_projs.1.weight", torch.eye(2)) == ("proj_weight", 1)
    assert layer.load_weight("value_proj.weight", torch.eye(2) * 2) == ("proj_weight", 2)
    layer.load_weight("key_projs.0.weight", torch.eye(2))
    for family in ("key_projs.0", "key_projs.1", "value_proj"):
        layer.load_weight(f"{family}.bias", torch.zeros(2))
    for family in ("norm_key", "norm_query"):
        for i in range(2):
            layer.load_weight(f"{family}.{i}.weight", torch.ones(2))
    for i in range(2):
        layer.load_weight(f"unified_per_hc_scales.{i}", torch.zeros(2))
    layer.load_weight("lookup_per_head_norms.0.weight", torch.ones(2))
    layer.load_weight("unified_pre_gamma", torch.ones(2))
    layer.load_weight("multi_head_embedding.embedding.weight", torch.tensor([[1, 1], [2, 2]], dtype=torch.bfloat16))
    hidden = torch.ones(2, 2, 2)
    output = layer(hidden, torch.tensor([[0], [-1]]))
    torch.testing.assert_close(output[0], torch.full((2, 2), 1 + torch.sigmoid(torch.tensor(2**0.25))))
    torch.testing.assert_close(output[1], hidden[1])


@pytest.mark.parametrize("mrope, projection_reduces", [(False, False), (True, False), (True, True)])
def test_flash_attention_uses_packed_projection_and_single_tp_reduction(mrope, projection_reduces, monkeypatch):
    from vllm.models.common.ops import fused_allreduce_rms_norm as allreduce_norm

    from vllm_ascend.models.hy4_flash import model

    attention = model.AscendHYV4FlashAttention.__new__(model.AscendHYV4FlashAttention)
    nn.Module.__init__(attention)
    attention.num_local_heads, attention.qk_head_dim, attention.v_head_dim = 2, 4, 2
    attention.qk_nope_head_dim, attention.qk_rope_head_dim, attention.kv_lora_rank = 2, 2, 3
    attention.q_lora_rank = 4
    attention.fused_qkv_a_proj = lambda x: (torch.cat((x, x[:, :3] * 2, x[:, :2]), dim=-1),)
    attention.q_a_layernorm = nn.Identity()
    attention.q_b_proj = lambda x: (x.repeat(1, 2),)
    attention.kv_a_layernorm = nn.Identity()
    attention.linear_gate = lambda x: (torch.zeros_like(x),)
    attention.post_proj_norm = lambda x: x + 1
    reductions = []

    def all_reduce(x):
        reductions.append(x.clone())
        return x * 2

    monkeypatch.setattr(allreduce_norm, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(allreduce_norm, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(allreduce_norm, "flashinfer_trtllm_fused_allreduce_norm", None)

    def output_projection(x):
        return (x * 2 if projection_reduces else x,)

    attention.o_proj = Mock(side_effect=output_projection, custom_op=object() if projection_reduces else None)

    def rotary(x, cos, sin):
        assert cos.tolist() == [[0.5], [0.75]]
        assert sin.tolist() == [[0.25], [0.0]]
        return x + 2

    def attend(hidden, q_c, positions, q, kv, k_pe, output):
        torch.testing.assert_close(q_c, torch.ones(2, 4))
        torch.testing.assert_close(kv, torch.full((2, 3), 2.0))
        torch.testing.assert_close(q[..., 2:], torch.full((2, 2, 2), 3.0))
        torch.testing.assert_close(k_pe, torch.full((2, 1, 2), 3.0))
        output.fill_(2)

    attention.apply_rotary = rotary
    monkeypatch.setattr(attention, "_indexer_and_attn", attend)
    positions = torch.arange(2)
    if mrope:
        positions = positions.expand(3, -1)
        attention.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(3, 2),
            _hy4_token_rope=(torch.arange(2), torch.tensor([[0.5, 0.25], [0.75, 0.0]])),
        )
    else:
        attention.rotary_emb = lambda positions, q, k: (q + 2, k + 2)
    torch.testing.assert_close(attention(positions, torch.ones(2, 4)), torch.full((2, 4), 3.0))
    assert len(reductions) == (0 if projection_reduces else 1)
