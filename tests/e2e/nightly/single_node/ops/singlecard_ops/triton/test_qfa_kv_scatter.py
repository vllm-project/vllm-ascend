# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""QFA INT8 K/V payload and K-descale writes must preserve bytes owned by other requests."""

from unittest.mock import MagicMock

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_int8_gqa import (
    qfa_int8_packet_shapes_and_dtypes,
    qfa_int8_page_size_bytes,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qfa_kv_scatter import (
    _scatter_k_descale_kernel,
    _scatter_kv_payload_kernel,
    scatter_k_descale,
    scatter_kv_payload,
)
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

BLOCK_SIZE = 128
DIM = 256
FRAGS = DIM // 32
ASCEND_ONLY = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="The QFA INT8 KV cache targets A2/A3; A5 serves KV quantization through the mxfp8 path",
)


def _pitch(heads, padding=0):
    return qfa_int8_page_size_bytes(heads, BLOCK_SIZE, DIM) + padding


def _views_on(raw, heads, blocks, padding=0):
    shapes, dtypes = qfa_int8_packet_shapes_and_dtypes(blocks, heads, DIM, BLOCK_SIZE)
    return create_cache_component_views(raw, shapes, dtypes, _pitch(heads, padding))


def _payloads(tokens, heads, seed):
    g = torch.Generator().manual_seed(seed)
    k = torch.randint(-127, 128, (tokens, heads, DIM), generator=g).to(torch.int8)
    v = torch.randint(-127, 128, (tokens, heads, DIM), generator=g).to(torch.int8)
    kd = (torch.rand((tokens, heads), generator=g) * 3.0).to(torch.float32)
    return k, v, kd


def _write_reference(views, slots, k, v, kd):
    """The strided index_put_ golden over the packet views."""
    k_nz, kd_nz, v_nz = views
    tokens, heads = k.shape[0], k.shape[1]
    pages, pos = slots // BLOCK_SIZE, slots % BLOCK_SIZE
    frag_index = (
        pages.view(tokens, 1, 1).expand(tokens, heads, FRAGS),
        torch.arange(heads).view(1, heads, 1).expand(tokens, heads, FRAGS),
        torch.arange(FRAGS).view(1, 1, FRAGS).expand(tokens, heads, FRAGS),
        pos.view(tokens, 1, 1).expand(tokens, heads, FRAGS),
    )
    k_nz[frag_index] = k.reshape(tokens, heads, FRAGS, 32)
    v_nz[frag_index] = v.reshape(tokens, heads, FRAGS, 32)
    kd_nz[
        (
            pages.view(tokens, 1).expand(tokens, heads),
            torch.arange(heads).view(1, heads).expand(tokens, heads),
            pos.view(tokens, 1).expand(tokens, heads),
        )
    ] = kd.unsqueeze(-1)


def _scatter(views, k, v, kd, slot_index):
    scatter_kv_payload(k, views[0], slot_index)
    scatter_kv_payload(v, views[2], slot_index)
    scatter_k_descale(kd, views[1], slot_index)


def _scatter_replay_cases():
    """Baseline matrix plus representative layout variants (review feedback).

    The baseline keeps every head-count x token-boundary combination on the
    plain contiguous layout; layout factors (page padding, storage offset,
    noncontiguous sources) appear as single-factor and combined cases on a
    representative geometry instead of the full Cartesian product.
    """
    cases = [
        pytest.param(heads, 0, 0, False, tokens, id=f"h{heads}-t{tokens}")
        for heads in (1, 2, 4)
        for tokens in (1, 64, 65, 257)
    ]
    # h2/t65 sits across a page boundary at a non-power-of-two count.
    short = {"padding": "pad", "offset": "off", "noncontiguous_source": "nc"}
    variants = (
        {"padding": 256},
        {"offset": 4096},
        {"noncontiguous_source": True},
        {"padding": 256, "offset": 4096},
        {"offset": 4096, "noncontiguous_source": True},
    )
    for variant in variants:
        cases.append(
            pytest.param(
                2,
                variant.get("padding", 0),
                variant.get("offset", 0),
                variant.get("noncontiguous_source", False),
                65,
                id="h2-t65-" + "+".join(short[key] for key in sorted(variant)),
            )
        )
    # Full-factor stress on the largest boundary count.
    cases.append(pytest.param(4, 256, 4096, True, 257, id="h4-t257-pad+off+nc"))
    return cases


@ASCEND_ONLY
@pytest.mark.parametrize("heads,padding,offset,noncontiguous_source,tokens", _scatter_replay_cases())
def test_scatter_matches_reference_and_graph_replay(heads, padding, offset, noncontiguous_source, tokens):
    blocks = 64
    raw = torch.full((offset + blocks * _pitch(heads, padding),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw[offset:], heads, blocks, padding)
    expected = raw.cpu()
    cpu_views = _views_on(expected[offset:], heads, blocks, padding)
    slots = torch.arange(tokens, dtype=torch.int64) * 73 % (blocks * BLOCK_SIZE)
    k, v, kd = _payloads(tokens, heads, 0x51 + tokens)
    if noncontiguous_source:
        backing = torch.empty((tokens, heads, DIM * 2), dtype=torch.int8, device="npu")
        source_k, source_v = backing[..., :DIM], backing[..., DIM:]
        source_k.copy_(k.npu())
        source_v.copy_(v.npu())
        source_kd = torch.empty((tokens, heads, 2), dtype=torch.float32, device="npu")[..., 0]
        source_kd.copy_(kd.npu())
    else:
        source_k, source_v, source_kd = k.npu(), v.npu(), kd.npu()
    _write_reference(cpu_views, slots, k, v, kd)

    slot_index = tuple(index.npu() for index in (slots // BLOCK_SIZE, slots % BLOCK_SIZE))
    _scatter(views, source_k, source_v, source_kd, slot_index)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _scatter(views, source_k, source_v, source_kd, slot_index)
    new_slots = (slots * 7 + 31) % (blocks * BLOCK_SIZE)
    new_k, new_v, new_kd = _payloads(tokens, heads, 0xC3 + tokens)
    slot_index[0].copy_(new_slots // BLOCK_SIZE)
    slot_index[1].copy_(new_slots % BLOCK_SIZE)
    source_k.copy_(new_k.npu())
    source_v.copy_(new_v.npu())
    source_kd.copy_(new_kd.npu())
    _write_reference(cpu_views, new_slots, new_k, new_v, new_kd)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@ASCEND_ONLY
def test_scatter_grid_stride_large_batch():
    """Batches beyond the 65535 1D-grid cap must still scatter byte-exact.

    16384 tokens x 4 heads = 65536 programs, one past the A2/A3 Triton
    grid cap, so the payload kernel runs its grid-stride loop (review
    finding).
    """
    heads, blocks, tokens = 4, 128, 16384
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    expected = raw.cpu()
    cpu_views = _views_on(expected, heads, blocks)
    slots = torch.arange(tokens, dtype=torch.int64) * 73 % (blocks * BLOCK_SIZE)
    k, v, kd = _payloads(tokens, heads, 0xA7)
    _write_reference(cpu_views, slots, k, v, kd)

    slot_index = tuple(index.npu() for index in (slots // BLOCK_SIZE, slots % BLOCK_SIZE))
    _scatter(views, k.npu(), v.npu(), kd.npu(), slot_index)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@ASCEND_ONLY
@pytest.mark.parametrize("heads", [8])
def test_token_counts_reuse_compilation(heads, monkeypatch):
    """Changing token counts must preserve bytes and reuse the compiled kernels.

    heads=8 deliberately sits outside the parity matrix (1/2/4), so both
    kernels start cold and the first scatter must compile exactly the two of
    them; the count then staying flat across token counts is a real reuse
    claim rather than a vacuous 0 == 0.
    """
    blocks, max_tokens = 8, 257
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    expected = raw.cpu()
    cpu_views = _views_on(expected, heads, blocks)
    slots = torch.arange(max_tokens, dtype=torch.int64) * 37 % (blocks * BLOCK_SIZE)
    k, v, kd = _payloads(max_tokens, heads, 7)
    compile_events = []
    originals = {
        _scatter_kv_payload_kernel: _scatter_kv_payload_kernel._do_compile,
        _scatter_k_descale_kernel: _scatter_k_descale_kernel._do_compile,
    }

    def make_recorder(kernel):
        original = originals[kernel]

        def record(*args, **kwargs):
            compile_events.append(args[0])
            return original(*args, **kwargs)

        return record

    monkeypatch.setattr(_scatter_kv_payload_kernel, "_do_compile", make_recorder(_scatter_kv_payload_kernel))
    monkeypatch.setattr(_scatter_k_descale_kernel, "_do_compile", make_recorder(_scatter_k_descale_kernel))
    first_count = None
    for tokens in (1, 2, 31, 32, 33, 64, 65, 128, 129, 257):
        slot_index = tuple(index.npu() for index in (slots[:tokens] // BLOCK_SIZE, slots[:tokens] % BLOCK_SIZE))
        _scatter(views, k[:tokens].npu(), v[:tokens].npu(), kd[:tokens].npu(), slot_index)
        torch.npu.synchronize()
        _write_reference(cpu_views, slots[:tokens], k[:tokens], v[:tokens], kd[:tokens])
        torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
        if first_count is None:
            first_count = len(compile_events)
            # Cold cache: exactly one payload and one descale compile.
            assert first_count == 2
        assert len(compile_events) == first_count


@ASCEND_ONLY
@pytest.mark.parametrize("wrapper", ["payload", "descale"])
def test_empty_scatter_preserves_cache(wrapper):
    heads, blocks = 2, 4
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    before = raw.cpu()
    empty_index = (torch.empty(0, dtype=torch.int64, device="npu"),) * 2
    if wrapper == "payload":
        scatter_kv_payload(torch.empty(0, heads, DIM, dtype=torch.int8, device="npu"), views[0], empty_index)
    else:
        scatter_k_descale(torch.empty(0, heads, dtype=torch.float32, device="npu"), views[1], empty_index)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), before, rtol=0, atol=0)


@ASCEND_ONLY
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("wrapper", ["payload", "descale"])
def test_mismatched_source_size_is_rejected_before_launch(heads, wrapper, monkeypatch):
    blocks, tokens = 2, 2
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    before = raw.cpu()
    slot_index = tuple(index.npu() for index in (torch.tensor([1, 2]), torch.tensor([3, 4])))
    if wrapper == "payload":
        kernel = MagicMock()
        monkeypatch.setattr("vllm_ascend.ops.triton.qfa_kv_scatter._scatter_kv_payload_kernel", kernel)
        source = torch.ones(tokens + 1, heads, DIM, dtype=torch.int8, device="npu")
        message = f"KV payload contains {source.numel()} elements; expected {tokens * heads * DIM}."
        with pytest.raises(ValueError, match=message):
            scatter_kv_payload(source, views[0], slot_index)
    else:
        kernel = MagicMock()
        monkeypatch.setattr("vllm_ascend.ops.triton.qfa_kv_scatter._scatter_k_descale_kernel", kernel)
        source = torch.ones(tokens + 1, heads, dtype=torch.float32, device="npu")
        message = f"K descale contains {source.numel()} elements; expected {tokens * heads}."
        with pytest.raises(ValueError, match=message):
            scatter_k_descale(source, views[1], slot_index)
    kernel.__getitem__.assert_not_called()
    torch.testing.assert_close(raw.cpu(), before, rtol=0, atol=0)


@ASCEND_ONLY
def test_padded_rows_land_only_on_the_null_slot():
    """The caller clamps PAD slots to slot 0; the write must match the
    clamped reference exactly, so every slot a request can own is untouched."""
    heads, blocks = 2, 8
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    expected = raw.cpu()
    cpu_views = _views_on(expected, heads, blocks)
    slots = torch.tensor([200, -1, 900], dtype=torch.int64)
    safe = slots.clamp(min=0)
    k, v, kd = _payloads(slots.shape[0], heads, 11)
    _write_reference(cpu_views, safe, k, v, kd)
    slot_index = tuple(index.npu() for index in (safe // BLOCK_SIZE, safe % BLOCK_SIZE))
    _scatter(views, k.npu(), v.npu(), kd.npu(), slot_index)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@ASCEND_ONLY
def test_back_to_back_launches_last_write_wins():
    heads, blocks = 2, 4
    raw = torch.full((blocks * _pitch(heads),), 13, dtype=torch.int8, device="npu")
    views = _views_on(raw, heads, blocks)
    expected = raw.cpu()
    cpu_views = _views_on(expected, heads, blocks)
    slots = torch.tensor([100], dtype=torch.int64)
    k1, v1, kd1 = _payloads(1, heads, 21)
    k2, v2, kd2 = _payloads(1, heads, 22)
    _write_reference(cpu_views, slots, k1, v1, kd1)
    _write_reference(cpu_views, slots, k2, v2, kd2)
    slot_index = tuple(index.npu() for index in (slots // BLOCK_SIZE, slots % BLOCK_SIZE))
    _scatter(views, k1.npu(), v1.npu(), kd1.npu(), slot_index)
    _scatter(views, k2.npu(), v2.npu(), kd2.npu(), slot_index)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops._C_ascend, "qfa_quant_cache_plan_v6"), reason="requires A3 custom ops")
@pytest.mark.parametrize("heads", [7, 8, 12, 16])
@pytest.mark.parametrize(
    "starts,lens,max_q",
    [
        ([0, 1], [1], 1),
        ([0, 64], [64], 64),
        ([0, 1], [131072], 1),
        ([0, 1, 2, -1], [33, 64000, -1], 1),
        ([0, 32, 33], [32, 512], 32),
        ([0, 8192], [131072], 8192),
    ],
)
@torch.inference_mode()
def test_qfa_plan_v6(heads, starts, lens, max_q):
    import flashinfer

    n = max(starts)
    q, k, v = [torch.randn(n, h, 256, dtype=torch.bfloat16, device="npu") for h in (heads, 1, 1)]
    slots = torch.arange(n, device="npu", dtype=torch.int32)
    blocks = (n + 127) // 128
    raw = torch.zeros(blocks * 66304, dtype=torch.int8, device="npu")
    cache = qfa_int8_paged_cache_views(raw, blocks, 1, 256, 128, page_stride_bytes=66304)
    cu = torch.tensor(starts, dtype=torch.int32, device="npu")
    kv = torch.tensor(lens, dtype=torch.int32, device="npu")
    aic = torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    q8, scales, packet = torch.ops._C_ascend.qfa_quant_cache_plan_v6(
        q, k, v, torch.ones(1, device="npu"), slots, *cache, cu, kv, max_q, 131072, aic
    )
    boundaries = cu.clamp(0, n).cummax(0).values
    used = kv.clamp(min=1)
    assert torch.equal(packet[8192 : 8192 + len(starts)], boundaries)
    assert torch.equal(packet[8456 : 8456 + len(lens)], used)
    options = dict(
        quant_mode=12,
        layout_q="TND",
        layout_q_descale="NT",
        layout_kv="PA_NZ",
        layout_out="TND",
        mask_mode=0 if max_q == 1 else 3,
        cu_seqlens_q=boundaries,
        seqused_kv=used,
        max_seqlen_q=max_q,
        max_seqlen_kv=131072,
    )
    expected = flashinfer.quant_flash_attn_metadata(heads, 1, DIM, **options)
    words = 1376 if max_q == 1 else 32
    assert torch.equal(packet[:words], expected.flatten()[:words])
    # Only the no-history cases have a fully populated KV cache.
    if lens != [n]:
        return
    k_nz, kd, v_nz = cache
    table = torch.zeros((1, options["max_seqlen_kv"] // BLOCK_SIZE), device="npu", dtype=torch.int32)

    def run(plan, **kwargs):
        out, _ = flashinfer.quant_flash_attn(
            q8,
            k_nz,
            v_nz,
            scales,
            kd.squeeze(-1),
            torch.ones(1, device="npu"),
            block_table=table,
            p_scale=torch.tensor([127.0], device="npu"),
            metadata=plan,
            softmax_scale=DIM**-0.5,
            win_left=-1,
            win_right=-1,
            **kwargs,
        )
        return out

    reference = run(expected, **options)
    options.update(cu_seqlens_q=packet[8192:8194], seqused_kv=packet[8456:8457])
    actual = run(packet[:8192].view(2, 4096), **options)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, reference)


@pytest.mark.skipif(not hasattr(torch.ops._C_ascend, "qfa_quant_cache_slots"), reason="requires A3 custom ops")
@pytest.mark.parametrize("heads", [4096, 4097, 8193])
@torch.inference_mode()
def test_qfa_wide_query_stride(heads):
    # Cross both BF16 and INT8 DMA stride boundaries. A one-head reference
    # exercises the normal multi-row copy independently of the wide path.
    n = 3
    q = torch.randn(n, heads, DIM, dtype=torch.bfloat16, device="npu")
    k, v = [torch.randn(n, 1, DIM, dtype=torch.bfloat16, device="npu") for _ in range(2)]
    slots = torch.arange(n, dtype=torch.int32, device="npu")
    scale = torch.ones(1, device="npu")
    raw = torch.zeros(_pitch(1), dtype=torch.int8, device="npu")
    cache = _views_on(raw, 1, 1)

    def quantize(x):
        return torch.ops._C_ascend.qfa_quant_cache_slots(x, k, v, scale, slots, *cache)

    payload, descale = quantize(q)
    for h in (0, heads // 2, heads - 1):
        expected, scales = quantize(q[:, h : h + 1].contiguous())
        assert torch.equal(payload[:, h], expected[:, 0])
        assert torch.equal(descale[h], scales[0])
