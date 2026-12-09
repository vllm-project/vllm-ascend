# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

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
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import (  # type: ignore[import-not-found]
        expand_groups,
        select_groups,
    )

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
    logits = ((query.float() @ keys.float().T).relu() * weights[..., None]).sum(1)
    groups = select_groups(logits, positions // indexer.ratio, indexer.group_budget)
    expected = expand_groups(groups, positions, indexer.ratio)

    output = indexer._select_indices(query, weights, keys, positions)

    assert expected.tolist() == [[4, 5, 6, 7, 8, 9, -1, -1]]
    torch.testing.assert_close(output, expected)


def test_long_flash_indexpool_completes_group_across_prefill_chunks():
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import gated_pool  # type: ignore[import-not-found]

    from vllm_ascend.models.hy4_flash.long_context import (
        AscendHYV4FlashIndexPool,
        _cache_rows,
        _quantized_vectors,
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
    indexer.key_value_projection = nn.Identity()
    indexer.key_gate_projection = nn.Identity()
    indexer.intra_group_ape = nn.Parameter(torch.zeros(4, 128))
    indexer.eps = 1e-6
    indexer.key_norm = nn.RMSNorm(128, eps=indexer.eps)
    indexer.rope_dim = 0
    indexer.rope_parameters = {}
    indexer._write_completed_groups(raw, pool, block_table[None], [(0, 0, 4, 3, 7)], raw.device)
    assert torch.count_nonzero(_cache_rows(pool, block_table, torch.tensor([1]))) == 0
    indexer._write_completed_groups(raw, pool, block_table[None], [(0, 0, 1, 7, 8)], raw.device)
    groups = keys.view(2, 4, 128).float()
    expected = gated_pool(groups, groups, torch.zeros(4, 128), torch.ones(128), 1e-6).bfloat16()
    torch.testing.assert_close(_cache_rows(pool, block_table, torch.arange(2)), _quantized_vectors(expected))


def test_write_cache_rows_casts_to_fp16_cache_dtype():
    from vllm_ascend.models.hy4_flash.long_context import _cache_rows, _write_cache_rows

    cache = torch.zeros(2, 2, 1, 3, dtype=torch.float16)
    slots = torch.tensor([0, 3])
    values = torch.tensor([[1.0, -2.5, 3.25], [0.5, 4.0, -1.0]], dtype=torch.bfloat16)
    _write_cache_rows(cache, slots, values)
    block_table = torch.tensor([0, 1])
    torch.testing.assert_close(_cache_rows(cache, block_table, torch.tensor([0, 3])), values.to(torch.float16))


@pytest.mark.parametrize("activation_strategy", ["token", "tensor"])
def test_a2_w8a8_checkpoint_requires_dynamic_per_token_activations(activation_strategy):
    from vllm_ascend.models.hy4_flash.model import _validate_a2_w8a8

    common = {"type": "int", "num_bits": 8, "symmetric": True}
    group = {
        "weights": dict(common, strategy="channel", dynamic=False),
        "input_activations": dict(common, strategy=activation_strategy, dynamic=True),
    }
    config = {"format": "int-quantized", "config_groups": {"group_0": group}}
    if activation_strategy == "token":
        _validate_a2_w8a8(config)
    else:
        with pytest.raises(ValueError, match="dynamic token activations"):
            _validate_a2_w8a8(config)


def test_absorbed_w8a8_kv_matches_scaled_local_projection(monkeypatch):
    from types import SimpleNamespace

    from vllm_ascend.models.hy4_flash import long_context

    monkeypatch.setattr(long_context.torch_npu, "npu_format_cast", lambda weight, fmt: weight)
    checkpoint = torch.arange(-9, 9, dtype=torch.int8).reshape(6, 3)
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0, 2.0, 4.0])
    projection = SimpleNamespace(weight=checkpoint.T.contiguous(), weight_scale_fp32=scales)
    attention = SimpleNamespace(
        kv_b_proj=projection, num_local_heads=2, kv_lora_rank=3, qk_nope_head_dim=1, v_head_dim=2
    )

    long_context.absorb_kv_projection(attention, torch.bfloat16)

    expected = (checkpoint.float() * scales[:, None]).reshape(2, 3, 3).bfloat16()
    torch.testing.assert_close(attention._key_projection, expected[:, :1])
    torch.testing.assert_close(attention._value_projection, expected[:, 1:].transpose(1, 2))


def test_missing_w8a8_projection_scale_rejected_at_end_of_weight_stream():
    from types import SimpleNamespace

    from vllm_ascend.models.hy4_flash.model import AscendHYV4FlashModel

    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(engram_layer_ids=[])
    model.w8a8 = True
    model.proj = nn.Module()
    model.proj.weight = nn.Parameter(torch.zeros(3, 2, dtype=torch.int8), requires_grad=False)
    model.loaded_parts = {"proj.weight": {None}}
    with pytest.raises(ValueError, match=r"proj\.weight_scale"):
        model.verify_loaded_parts()
    model.loaded_parts["proj.weight_scale"] = {None}
    model.verify_loaded_parts()


def test_symmetric_checkpoint_initializes_dense_and_expert_zero_points(monkeypatch):
    from types import SimpleNamespace

    from vllm_ascend.models.hy4_flash.model import AscendHYV4FlashModel, HYV4FlashModel

    model = AscendHYV4FlashModel.__new__(AscendHYV4FlashModel)
    nn.Module.__init__(model)
    model.w8a8 = True
    model.layers = [SimpleNamespace(self_attn=SimpleNamespace(long_context=True))]
    model.proj = nn.Module()
    stems = ("weight", "w13_weight", "w2_weight")
    for stem in stems:
        model.proj.register_parameter(stem + "_offset", nn.Parameter(torch.full((2,), 5.0), requires_grad=False))
    scales = {"proj." + stem + "_scale" for stem in stems}
    monkeypatch.setattr(HYV4FlashModel, "load_weights", lambda self, weights: scales.copy())
    loaded = model.load_weights(iter(()))
    assert loaded == scales | {"proj." + stem + "_offset" for stem in stems}
    for param in model.proj.parameters():
        torch.testing.assert_close(param, torch.zeros_like(param))


def test_a2_index_vectors_match_native_e4m3_after_hadamard():
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import fwht_quantize  # type: ignore[import-not-found]

    from vllm_ascend.models.hy4_flash.long_context import _a2_quantized_vectors

    generator = torch.Generator().manual_seed(9)
    values = torch.randn((32, 128), generator=generator).bfloat16()
    values[0].zero_()
    values[1] *= 1e-7
    quantized, scales = fwht_quantize(values)
    expected = (quantized.float() * scales[:, None]).bfloat16()
    torch.testing.assert_close(_a2_quantized_vectors(values), expected, rtol=0, atol=0)


def test_a2_tnd_kv_packs_only_live_rows_in_request_order():
    from vllm_ascend.models.hy4_flash.long_context import _pack_kv_pages

    cache = torch.arange(12).reshape(6, 2, 1, 1)
    tables = torch.tensor([[3, 1, 4], [0, 5, 2]], dtype=torch.int32)
    packed = _pack_kv_pages(cache, tables, [3, 4])
    assert packed[:, 0, 0].tolist() == [6, 7, 2, 0, 1, 10, 11]
