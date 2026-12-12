# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native wrappers against independent CPU references on real model shapes."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash import ihc, moe, vocab

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON or not is_950(), reason="requires Ascend 950 Triton support"),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


def _check(actual, expected):
    bf16 = actual.dtype == torch.bfloat16
    actual, expected = actual.cpu().float(), expected.float()
    error = (actual - expected).abs()
    rtol, atol, limit = (2**-6, 2**-6, 1.0) if bf16 else (2**-10, 2**-16, 0.01)
    assert torch.isfinite(actual).all()
    assert ((error <= atol + rtol * expected.abs()).float().mean().item()) >= 0.99
    assert error.max().item() <= limit


@pytest.mark.parametrize("tokens", [1, 48, 96, 192])
@torch.inference_mode()
def test_ihc_decode_fusions_match_fp32_rounding_reference(tokens):
    torch.manual_seed(1024)
    hidden = torch.randn(tokens, 4, 3072).bfloat16()
    mixes = torch.randn(tokens, 24)
    inverse = torch.rand(tokens, 1)
    scales, bias = torch.randn(2), torch.randn(8)
    magnitude, epsilon = 2.0, 1e-5
    pre = torch.sigmoid((mixes[:, :4] * inverse) * scales[0] + bias[:4])
    post = torch.sigmoid((mixes[:, 4:8] * inverse) * scales[1] + bias[4:]) * magnitude + epsilon
    expected = ((pre + epsilon)[..., None] * hidden.float()).sum(1).bfloat16()
    hidden_npu = hidden.npu()
    actual, gates = ihc.fused_ihc_pre_tail(
        hidden_npu, mixes.npu(), inverse.npu(), scales.npu(), bias.npu(), magnitude, epsilon
    )
    _check(actual, expected)
    _check(gates, post)
    residual = torch.randn_like(hidden)
    output = ihc.fused_ihc_post(actual, residual.npu(), gates)
    _check(output, (residual.float() + post[..., None] * expected.float()[:, None]).bfloat16())
    assert torch.equal(hidden_npu.cpu(), hidden)


@pytest.mark.parametrize("tokens", [1, 48, 96])
@torch.inference_mode()
def test_first_ihc_handles_padding_tokens_and_strided_hidden(tokens):
    torch.manual_seed(1024)
    embedding = torch.randn(tokens, 3072).bfloat16()
    ids = torch.tensor([-1, 0, 7, 8, 9])[torch.arange(tokens) % 5]
    gates = torch.randn(9, 8)
    gates[-1].zero_()
    mapped = ids.masked_fill((ids < 0) | (ids >= 8), 8)
    reduced, post = ihc.first_ihc_pre(embedding.npu(), ids.npu(), gates.npu())
    expected = torch.zeros_like(embedding, dtype=torch.float32)
    for channel in range(4):
        expected += embedding.float() * gates[mapped, channel, None]
    _check(reduced, expected.bfloat16())
    assert torch.equal(post.cpu(), gates[mapped, 4:])
    hidden = torch.randn(tokens, 6144, device="npu", dtype=torch.bfloat16)[:, ::2]
    output = ihc.first_ihc_post(hidden, embedding.npu(), post)
    golden = embedding.float()[:, None] + hidden.cpu().float()[:, None] * gates[mapped, 4:, None]
    _check(output, golden.bfloat16())


@pytest.mark.parametrize("rows", [1, 48, 96, 513])
@torch.inference_mode()
def test_vocab_and_local_expert_masks_match_shard_boundaries(rows):
    shard = SimpleNamespace(
        org_vocab_start_index=100,
        org_vocab_end_index=200,
        num_org_vocab_padding=28,
        added_vocab_start_index=1000,
        added_vocab_end_index=1008,
    )
    ids = torch.tensor([-1, 99, 100, 199, 200, 999, 1000, 1007, 1008], dtype=torch.int64)
    ids = ids[torch.arange(rows) % ids.numel()]
    valid_org, valid_added = (ids >= 100) & (ids < 200), (ids >= 1000) & (ids < 1008)
    for padding in (None, 256):
        index, mask = vocab.vocab_indices(ids.npu(), shard, padding_index=padding)
        expected = torch.where(valid_org, ids - 100, ids - 1000 + 128)
        expected[~(valid_org | valid_added)] = 0 if padding is None else padding
        assert torch.equal(index.cpu().long(), expected)
        assert index.dtype == (torch.int64 if padding is None else torch.int32)
        if padding is None:
            assert torch.equal(mask.cpu(), ~(valid_org | valid_added))
        else:
            assert mask is None
    expert_map = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32)
    experts = torch.arange(rows * 8).reshape(rows, 8) % 16 - 8
    weights = torch.linspace(-1, 1, rows * 8).reshape(rows, 8)
    expected_weights = weights * (expert_map[experts.remainder(8)] != -1)
    actual = moe.mask_local_experts(expert_map.npu(), experts.npu(), weights.npu(), dtype=torch.bfloat16)
    assert torch.equal(actual.cpu(), expected_weights.bfloat16())


@pytest.mark.parametrize("tokens", [1, 48, 96])
@torch.inference_mode()
def test_target_embedding_preserves_padding_and_strided_outputs(tokens):
    if find_spec("vllm_ascend.ops.triton.hy_v4_flash.rope") is None:
        pytest.skip("requires shared RoPE helpers from #25711")
    from vllm_ascend.ops.triton.hy_v4_flash import native_inputs

    torch.manual_seed(1024)
    weight = torch.randn(9, 3072).bfloat16()
    ids = torch.tensor([-1, 0, 3, 8])[torch.arange(tokens) % 4]
    storage = torch.full((tokens + 2, 6144), 7, device="npu", dtype=torch.bfloat16)
    output = storage[:, ::2]
    native_inputs.prepare_target_embeddings(ids.npu(), weight.npu(), output)
    assert torch.equal(output[:tokens].cpu(), weight[ids.clamp_min(0)])
    assert output[tokens:].eq(7).all()
    assert storage[:, 1::2].eq(7).all()


@pytest.mark.parametrize("tokens", [1, 48, 96])
@torch.inference_mode()
def test_prefill_positions_match_text_and_multiaxis_tables(tokens):
    if find_spec("vllm_ascend.ops.triton.hy_v4_flash.rope") is None:
        pytest.skip("requires shared RoPE helpers from #25711")
    from vllm_ascend.ops.triton.hy_v4_flash import native_inputs

    row_size = 128
    table = torch.arange(3 * 3 * row_size).reshape(3, 3, row_size) * 2
    mapping = torch.tensor([2, 0, 1], dtype=torch.int32)
    starts = torch.arange(4, dtype=torch.int32) * tokens
    absolute = torch.arange(tokens, dtype=torch.int64).repeat(3)
    deltas = torch.tensor([4, 7, 9], dtype=torch.int64)
    linear = torch.tensor([True, False, False])
    prefill_lens = torch.tensor([row_size, row_size, 0], dtype=torch.int32)
    storage = torch.full((3, 3 * tokens + 2), -99, device="npu", dtype=torch.int64)
    native_inputs.prepare_prefill_positions(
        storage,
        table.npu(),
        deltas.npu(),
        linear.npu(),
        mapping.npu(),
        starts.npu(),
        prefill_lens.npu(),
        absolute.npu(),
        row_size,
    )
    expected = torch.cat(
        [
            (absolute[:tokens] + deltas[2]).expand(3, -1),
            (absolute[:tokens] + deltas[0]).expand(3, -1),
            table[1, :, :tokens],
        ],
        dim=1,
    )
    assert torch.equal(storage[:, : 3 * tokens].cpu(), expected)
    assert storage[:, 3 * tokens :].eq(-99).all()
