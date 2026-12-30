# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native model-owned adapter paths against independent CPU references."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="requires Ascend A5 Triton support",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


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


@pytest.mark.parametrize(
    "page,batch,queries,clip_admission",
    [
        (64, 1, 1, False),
        (64, 2, 6, False),
        (64, 8, 6, False),
        (64, 16, 6, True),
        (128, 2, 6, True),
        (128, 16, 6, False),
    ],
)
@torch.inference_mode()
def test_public_flashmla_window_cache_matches_c8_on_changed_input_replay(
    monkeypatch, page, batch, queries, clip_admission
):
    """Exercise real C8 values, ring reuse, clipped Q6 and empty-rank replay."""
    from vllm_ascend.models.hy_v4_flash import flashmla
    from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import attend_compact_c8, window_c8_selection
    from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_packed_c8_rows
    from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import dequantize_c8_rows
    from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_c8_rows

    torch.manual_seed(25730)
    device = torch.device("npu")
    ring_pages = 11
    blocks = batch * ring_pages + 1
    raw = torch.zeros(blocks, 1, page, 1000, dtype=torch.uint8, device=device)
    cache = raw.view(-1, 1000)
    # Initialize the transferred C8 page pool; BF16 cache is derived from these
    # encoded values, never from the original unquantized random input.
    initial = torch.randn(blocks * page, 1, 512, dtype=torch.bfloat16, device=device) * 0.2
    payload, scales = torch_npu.npu_dynamic_block_quant(
        initial, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    rope = torch.randn(blocks * page, 64, dtype=torch.bfloat16, device=device) * 0.2
    write_c8_rows(cache, torch.arange(blocks * page, device=device), payload, rope, scales)
    cache[:page].zero_()
    layer = SimpleNamespace(
        kv_cache=raw,
        use_flashmla_window=True,
        local_heads=64,
        scale=0.0625,
        window=512,
        learnable_sink_param=torch.linspace(-2, 2, 64, device=device),
    )
    flashmla.initialize_cache(layer, batch, device)
    ring_page = layer.flashmla_cache.shape[1]
    forward = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(flashmla, "get_forward_context", lambda: forward)
    base_lengths = [1, 58, 506, 507, 508, 609, 133099, 262100]
    admitted = [base_lengths[i % len(base_lengths)] for i in range(batch)]
    columns = (max(admitted) + 5 * queries + page - 1) // page
    table_cpu = torch.tensor(
        [[1 + request * ring_pages + p % ring_pages for p in range(columns)] for request in range(batch)],
        dtype=torch.int32,
    )
    table = table_cpu.to(device)
    admission = SimpleNamespace(
        seq_lens=tuple(admitted),
        query_start_loc=tuple(range(batch + 1)),
        block_table=table,
        flashmla_request_slots_cpu=tuple(range(batch)),
        flashmla_seq_lens=torch.tensor(admitted, dtype=torch.int32, device=device),
        slot_mapping=torch.ones(batch, dtype=torch.int64, device=device),
    )
    flashmla.seed_cache(layer, cache, admission, page)
    lengths = torch.tensor(admitted, dtype=torch.int32, device=device) + queries
    live = torch.ones(batch, queries, dtype=torch.bool, device=device)
    slots = torch.empty(batch * queries, dtype=torch.int64, device=device)
    q = (torch.randn(batch * queries, 64, 576, device=device) * 0.1).bfloat16()
    values = (torch.randn(batch * queries, 1, 512, device=device) * 0.2).bfloat16()
    payload, scales = torch_npu.npu_dynamic_block_quant(
        values, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    rope = (torch.randn(batch * queries, 64, device=device) * 0.2).bfloat16()
    meta = SimpleNamespace(
        query_start_loc=tuple(range(0, batch * queries + 1, queries)),
        seq_lens=tuple(admitted),
        block_table=table,
        decode_seq_lens=lengths,
        slot_mapping=slots,
        flashmla_request_slots=torch.arange(batch, dtype=torch.int32, device=device),
        flashmla_seed_flags=torch.zeros(batch, dtype=torch.bool, device=device),
    )

    def update_slots():
        positions = lengths[:, None].long() - queries + torch.arange(queries, device=device)
        physical = torch.gather(table, 1, positions // page).long() * page + positions % page
        slots.copy_(physical.masked_fill(~live, -1).flatten())

    def step():
        forward.additional_kwargs = {}
        flashmla.write_cache(layer, meta, payload, rope, scales)
        write_c8_rows(cache, slots, payload, rope, scales)
        return flashmla.attend_window(layer, meta, q)

    def check(actual):
        logical = lengths[:, None].long() - queries + torch.arange(queries, device=device)
        logical.masked_fill_(~live, -1)
        expected = []
        for first in range(0, batch, 8):
            stop = min(batch, first + 8)
            selected, metadata = window_c8_selection(logical[first:stop], 512)
            packed = gather_packed_c8_rows(cache, table[first:stop], page, selected.flatten(1))
            expected.append(
                attend_compact_c8(
                    q[first * queries : stop * queries],
                    packed.view(-1, 512, 656),
                    selected.flatten(0, 1),
                    layer.learnable_sink_param,
                    layer.scale,
                    prepared_metadata=metadata,
                )
            )
        expected = torch.cat(expected)
        valid = live.flatten()
        torch.testing.assert_close(actual[valid].float(), expected[valid].float(), atol=0.004, rtol=0.025)
        if valid.any():
            assert torch.isfinite(actual[valid]).all()
        assert torch.equal(layer.flashmla_cache[0].cpu(), torch.zeros_like(layer.flashmla_cache[0]).cpu())

    update_slots()
    check(step())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = step()
    for mode in ("all", "reorder", "graph_admission", "reuse", "mixed", "clipped", "empty"):
        meta.flashmla_seed_flags.zero_()
        lengths.add_(queries)
        q.add_(0.03125)
        payload.copy_(torch.randn_like(values).to(torch.float8_e4m3fn))
        scales.mul_(0.9)
        rope.add_(0.015625)
        if mode == "reorder":
            # Reverse batch rows while request identities/rings remain stable.
            table.copy_(table.flip(0))
            lengths.copy_(lengths.flip(0))
            meta.flashmla_request_slots.copy_(meta.flashmla_request_slots.flip(0))
        elif mode == "graph_admission":
            # New owner/history arrives on an otherwise normal graph replay.
            # Reorder moves long requests to the front. Select the longest so
            # a missing leading Q6 history cannot hide behind a short sequence.
            cold_request = int(lengths.argmax())
            owner = int(meta.flashmla_request_slots[cold_request])
            first_page = 1 + owner * layer.flashmla_ring_pages
            layer.flashmla_cache[first_page : first_page + layer.flashmla_ring_pages].fill_(42)
            meta.flashmla_seed_flags[cold_request] = True
            if clip_admission:
                live[cold_request, 1:] = False
        elif mode == "reuse":
            # Re-admit new short requests into the same state slots; only the
            # new valid window is seeded, previous long histories stay masked.
            new_lengths = tuple(17 + i for i in range(batch))
            admission.seq_lens = new_lengths
            admission.flashmla_seq_lens.copy_(torch.tensor(new_lengths, dtype=torch.int32, device=device))
            admission.flashmla_request_slots_cpu = tuple(reversed(range(batch)))
            flashmla.seed_cache(layer, cache, admission, page)
            lengths.copy_(torch.tensor(new_lengths, device=device, dtype=torch.int32) + queries)
            live.fill_(True)
        elif mode == "clipped":
            live[:, max(1, queries // 2) :] = False
            if batch > 1:
                live[-1].zero_()
        elif mode == "empty":
            live.zero_()
        elif mode == "mixed":
            # An eager admission also writes current C8 rows for warm requests.
            # The next graph must retain those values as historical KV.
            update_slots()
            write_c8_rows(cache, slots, payload, rope, scales)
            admission.query_start_loc = meta.query_start_loc
            admission.seq_lens = tuple(lengths.cpu().tolist())
            admission.flashmla_seq_lens = lengths
            admission.flashmla_request_slots_cpu = tuple(meta.flashmla_request_slots.cpu().tolist())
            admission.flashmla_seed_reqs = (False,) * (batch - 1) + (True,)
            admission.slot_mapping = slots
            forward.additional_kwargs = {}
            flashmla.seed_cache(layer, cache, admission, page)
            lengths.add_(queries)
        update_slots()
        graph.replay()
        check(actual)
        if mode == "graph_admission":
            end = int(lengths[cold_request]) - queries
            history = torch.arange(max(0, end - 512), end, device=device)
            packed = gather_packed_c8_rows(cache, table[cold_request : cold_request + 1], page, history[None])
            expected_rows = dequantize_c8_rows(packed).bfloat16()[0]
            dst = first_page * ring_page + history % (layer.flashmla_ring_pages * ring_page)
            assert torch.equal(layer.flashmla_cache.view(-1, 576)[dst].cpu(), expected_rows.cpu())


@pytest.mark.parametrize("rows", [1, 17, 48])
@torch.inference_mode()
def test_swa_prolog_mrope_layout(rows):
    from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import gather_mrope_factors, mrope_channel_bits
    from vllm_ascend.ops.triton.hy_v4_flash.pack_attention_projections import pack_prolog_qk

    # Include a non-contiguous position view, negative indexing and a partial tile.
    gen = torch.Generator().manual_seed(42)
    cache = torch.randn(128, 64, generator=gen, dtype=torch.bfloat16)
    positions = torch.randint(-128, 128, (3, rows + 3), generator=gen)
    positions[0, 0] = -1
    device_positions = positions.npu()[:, :rows]
    channels = torch.arange(32)
    axes = torch.where(channels < 30, channels % 3, 0)
    selected = positions[axes, :rows].T
    ref = (cache[selected, channels], cache[selected, channels + 32])
    for prolog in (False, True):
        factors = gather_mrope_factors(cache.npu(), device_positions, mrope_channel_bits((12, 10, 10)), prolog=prolog)
        for actual, expected in zip(factors, ref, strict=True):
            if prolog:
                expected = expected.repeat(1, 2)
            else:
                expected = expected.repeat_interleave(2, dim=-1).view(1, rows, 1, 64)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    q = torch.randn(rows, 64, 576, generator=gen, dtype=torch.bfloat16)
    kv = torch.randn(rows, 576, generator=gen, dtype=torch.bfloat16)
    query, key = pack_prolog_qk(q.npu(), kv.npu())

    def interleave(x):
        return x[..., 512:].unflatten(-1, (2, 32)).transpose(-1, -2).flatten(-2)

    torch.testing.assert_close(query.cpu(), torch.cat((q[..., :512], interleave(q)), -1), rtol=0, atol=0)
    torch.testing.assert_close(key.cpu(), interleave(kv), rtol=0, atol=0)
