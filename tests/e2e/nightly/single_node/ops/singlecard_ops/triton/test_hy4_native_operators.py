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


@pytest.mark.parametrize("tokens", [1, 5, 48, 96, 4096])
@torch.inference_mode()
def test_first_ihc_handles_padding_tokens_and_strided_hidden(tokens):
    torch.manual_seed(1024)
    embedding = torch.randn(tokens, 3072).bfloat16()
    ids = torch.tensor([-1, 0, 120831, 120832, 120833])[torch.arange(tokens) % 5]
    gates = torch.randn(120833, 8)
    gates[-1].zero_()
    mapped = ids.masked_fill((ids < 0) | (ids >= 120832), 120832)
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


@pytest.mark.parametrize("rows", [1, 48, 96, 511, 512, 513, 4096, 16384])
@torch.inference_mode()
def test_vocab_and_local_expert_masks_match_shard_boundaries(rows):
    shard = SimpleNamespace(
        org_vocab_start_index=60416,
        org_vocab_end_index=90624,
        num_org_vocab_padding=128,
        added_vocab_start_index=120832,
        added_vocab_end_index=120840,
    )
    ids = torch.tensor([-1, 60415, 60416, 90623, 90624, 120831, 120832, 120839, 120840], dtype=torch.int64)
    ids = ids[torch.arange(rows) % ids.numel()]
    valid_org, valid_added = (ids >= 60416) & (ids < 90624), (ids >= 120832) & (ids < 120840)
    for padding in (None, 30344):
        index, mask = vocab.vocab_indices(ids.npu(), shard, padding_index=padding)
        expected = torch.where(valid_org, ids - 60416, ids - 120832 + 30336)
        expected[~(valid_org | valid_added)] = 0 if padding is None else padding
        assert torch.equal(index.cpu().long(), expected)
        assert index.dtype == (torch.int64 if padding is None else torch.int32)
        if padding is None:
            assert torch.equal(mask.cpu(), ~(valid_org | valid_added))
        else:
            assert mask is None
    expert_map = torch.arange(512, dtype=torch.int32)
    expert_map[1::2] = -1
    experts = (torch.arange(rows * 16).reshape(rows, 16) % 1024 - 512).int()
    weights = torch.linspace(-1, 1, rows * 16).reshape(rows, 16)
    expected_weights = weights * (expert_map[experts.remainder(512)] != -1)
    actual = moe.mask_local_experts(expert_map.npu(), experts.npu(), weights.npu(), dtype=torch.bfloat16)
    assert torch.equal(actual.cpu(), expected_weights.bfloat16())


@pytest.mark.parametrize(
    "tokens,weight_dtype,output_dtype",
    [
        (0, torch.bfloat16, torch.bfloat16),
        (1, torch.bfloat16, torch.bfloat16),
        (48, torch.bfloat16, torch.bfloat16),
        (96, torch.bfloat16, torch.bfloat16),
        (48, torch.float16, torch.float16),
        (48, torch.float32, torch.bfloat16),
        (48, torch.bfloat16, torch.float32),
    ],
)
@torch.inference_mode()
def test_target_embedding_preserves_padding_and_strided_outputs(tokens, weight_dtype, output_dtype):
    if find_spec("vllm_ascend.ops.triton.hy_v4_flash.rope") is None:
        pytest.skip("requires shared RoPE helpers from #25711")
    from vllm_ascend.ops.triton.hy_v4_flash import native_inputs

    torch.manual_seed(1024)
    weight = torch.randn(9, 6144).to(weight_dtype)[:, ::2]
    ids = torch.tensor([-1, 0, 3, 8])[torch.arange(tokens) % 4]
    storage = torch.full((tokens + 2, 6144), 7, device="npu", dtype=output_dtype)
    output = storage[:, ::2]
    device_weight = weight.repeat_interleave(2, dim=1).npu()[:, ::2]
    device_ids = ids.repeat_interleave(2).npu()[::2]
    native_inputs.prepare_target_embeddings(device_ids, device_weight, output)
    assert torch.equal(output[:tokens].cpu(), weight[ids.clamp_min(0)].to(output_dtype))
    assert output[tokens:].eq(7).all()
    assert storage[:, 1::2].eq(7).all()


@pytest.mark.parametrize("tokens", [1, 48, 96, 1025, 4096, 16384])
@torch.inference_mode()
def test_prefill_positions_match_text_and_multiaxis_tables(tokens):
    if find_spec("vllm_ascend.ops.triton.hy_v4_flash.rope") is None:
        pytest.skip("requires shared RoPE helpers from #25711")
    from vllm_ascend.ops.triton.hy_v4_flash import native_inputs

    row_size = max(128, tokens + 16)
    table = torch.arange(3 * 3 * row_size).reshape(3, 3, row_size) * 2
    mapping = torch.tensor([2, 0, 1, 0], dtype=torch.int32)
    starts = torch.tensor([0, tokens, 2 * tokens, 3 * tokens, 3 * tokens], dtype=torch.int32)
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


@pytest.mark.parametrize(
    "rows,contiguous", [(8, True), (16, True), (32, True), (48, True), (96, True), (192, True), (192, False)]
)
@torch.inference_mode()
def test_precise_decode_mean_matches_single_row_reductions(rows, contiguous):
    torch.manual_seed(1024)
    squares = torch.randn(rows, 24576, device="npu", dtype=torch.float32).square()[:, ::2]
    if contiguous:
        squares = squares.contiguous()
    omitted = rows - 1 if rows == 192 else rows // 2
    selected = list(range(omitted)) + list(range(omitted + 1, rows))
    means = torch.full((rows, 1), -17.0, device="npu")
    expected = torch.cat([squares[row : row + 1].mean(-1, keepdim=True) for row in selected])
    workers = ihc.decode_mean_workers(torch.npu.current_device())
    result = ihc.precise_row_mean(squares, means, selected, workers)
    assert result is means
    assert torch.equal(result[selected].cpu(), expected.cpu())
    _check(result[selected], squares.cpu().double().mean(-1, keepdim=True)[selected].float())
    assert result[omitted].eq(-17).all()


@torch.inference_mode()
def test_decode_ihc_graph_replays_changed_inputs_with_stable_outputs():
    torch.manual_seed(1024)
    hidden = torch.randn(48, 4, 3072).bfloat16()
    mixes, inverse = torch.randn(48, 8), torch.rand(48, 1)
    scales, bias = torch.randn(2), torch.randn(8)
    residual = torch.randn_like(hidden)
    inputs = tuple(x.npu() for x in (hidden, mixes, inverse, scales, bias, residual))

    def run():
        actual, gates = ihc.fused_ihc_pre_tail(*inputs[:5], 2.0, 1e-5)
        return actual, gates, ihc.fused_ihc_post(actual, inputs[5], gates)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
        run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual, gates, output = run()
    pointers = tuple(x.data_ptr() for x in (actual, gates, output))
    for _ in range(2):
        hidden.mul_(0.5)
        mixes.add_(0.125)
        with torch.npu.stream(stream):
            inputs[0].copy_(hidden)
            inputs[1].copy_(mixes)
            graph.replay()
        stream.synchronize()
        pre = ((mixes[:, :4] * inverse) * scales[0] + bias[:4]).sigmoid() + 1e-5
        post = ((mixes[:, 4:] * inverse) * scales[1] + bias[4:]).sigmoid() * 2.0 + 1e-5
        reduced = (hidden.float() * pre[..., None]).sum(1).bfloat16()
        _check(actual, reduced)
        _check(gates, post)
        _check(output, (residual.float() + reduced.float()[:, None] * post[..., None]).bfloat16())
        assert pointers == tuple(x.data_ptr() for x in (actual, gates, output))


@pytest.mark.parametrize(
    "recipe,group_type,groups",
    [(recipe, group_type, groups) for recipe in ("w4a4", "w4a8") for group_type, groups in ((0, 4), (1, 256), (1, 257))]
    + [("mxfp8", 0, 4), ("mxfp8", 1, 256)],
)
@torch.inference_mode()
def test_model_owned_clamped_quantization(recipe, group_type, groups):
    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
        pytest.skip("requires the minimal target PR #25711")
    if "swiglu_mode" not in str(torch.ops.npu.npu_swiglu_mx_quant.default._schema):
        pytest.skip("requires the CANN clipped-SwiGLU interface")
    from vllm_ascend.models.hy_v4_flash import moe as model_moe
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

    cls = {"w4a4": model_moe._ClampedW4A4MoE, "w4a8": model_moe._ClampedW4A8MoE, "mxfp8": model_moe._ClampedMXFP8MoE}[
        recipe
    ]
    method = object.__new__(cls)
    method.group_size = 32
    method._swiglu_oai_weight_ready = False
    method._dynamic_mx_quant_scale_alg = 0
    method._fp4_weights = recipe != "mxfp8"
    method.clamp_scale_alg = 0
    torch.manual_seed(1024)
    hidden = (torch.randn(16, 256, dtype=torch.bfloat16) * 4).npu()
    # Isolate the moved activation adapter; the shared GMM still supplies the
    # same contiguous BF16 projection, including values outside the clip range.
    method.apply_gmm1 = lambda _: hidden.clone()
    counts = torch.zeros(groups, dtype=torch.int64, device="npu")
    counts[0] = hidden.shape[0]
    group_list = counts.cumsum(0) if group_type == 0 else counts
    inputs = MoEMlpComputeInput(hidden, group_list, group_type, None, None, None, None, True, swiglu_limit=7.0)
    quantized, scales = method.apply_gmm1_act_quant(inputs)
    if recipe == "w4a4":
        # FP4 stores two signed E2M1 numbers per byte, low nibble first.
        bits = quantized.view(torch.uint8).cpu()
        codes = torch.stack((bits & 15, bits >> 4), dim=-1).reshape(16, 128).long()
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])[
            codes
        ]
    else:
        values = quantized.cpu().float()
    exponent = scales.view(torch.uint8).cpu().reshape(16, -1).float() - 127
    actual = values * torch.exp2(exponent).repeat_interleave(32, -1)
    gate, up = hidden.cpu().float().chunk(2, -1)
    expected = torch.nn.functional.silu(gate.clamp(max=7.0)) * up.clamp(-7.0, 7.0)
    assert torch.isfinite(actual).all()
    relative_error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    assert relative_error < (0.3 if recipe == "w4a4" else 0.05)


@pytest.mark.parametrize("tokens,axes,bias,tp", [(1, 2, False, 1), (48, 2, True, 1), (48, 3, False, 2)])
@torch.inference_mode()
def test_model_fp32_head_matches_original_projection(tokens, axes, bias, tp):
    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
        pytest.skip("requires the minimal target PR #25711")
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.hy_v4_flash.vocab import FlashLogitsProcessor

    torch.manual_seed(1024)
    shape = (tokens, 3072) if axes == 2 else (2, tokens // 2, 3072)
    hidden = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(120832, 3072, dtype=torch.bfloat16, device="npu") * 0.01
    head = SimpleNamespace(weight=weight, quant_method=object.__new__(UnquantizedEmbeddingMethod), tp_size=tp)
    embedding_bias = torch.randn(120832, device="npu") if bias else None
    processor = object.__new__(FlashLogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.float32
    expected = torch.mm(hidden.reshape(-1, 3072), weight.t(), out_dtype=torch.float32)
    if bias:
        expected = expected + embedding_bias
    expected = expected.reshape(*shape[:-1], -1)
    actual = processor._apply_head(head, hidden, embedding_bias)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    assert torch.equal(actual.cpu(), expected.cpu())
