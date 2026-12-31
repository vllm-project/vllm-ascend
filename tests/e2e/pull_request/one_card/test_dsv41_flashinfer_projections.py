# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepSeek V4.1 single-op accuracy on Ascend 950 with FlashInfer-Ascend (RFC #28718)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.flashinfer.mla import FlashInferPackedCacheOps


@pytest.fixture
def projections(monkeypatch):
    if not torch.npu.is_available() or not is_950():
        pytest.skip("FlashInfer V4.1 projections require Ascend 950")
    # These standalone layers have no global Ascend configuration or output TP group.
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.flashinfer.prolog_epilogue.oproj_tp_enable", lambda: False)
    return FlashInferPackedCacheOps()


def _check(name, actual, expected):
    assert actual is not None, f"{name} unexpectedly fell back"
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    actual = actual.cpu().double().flatten()
    expected = expected.cpu().double().flatten()
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
    norm_ratio = (actual.norm() / expected.norm()).item()
    print(f"{name}: cosine={cosine:.9f}, norm_ratio={norm_ratio:.9f}")
    assert cosine >= 0.995, name
    # Bound global gain separately from direction using the Prolog reference's 1% relative tolerance.
    assert norm_ratio == pytest.approx(1.0, rel=0.01), name


def _linear(rows, width, rng):
    """Return loader-oriented NZ weights and an independent FP32 matrix for the CPU reference."""
    weight = (torch.randint(-8, 9, (rows, width), generator=rng).float() / 16).to(torch.float8_e4m3fn)
    scales = torch.randint(125, 129, (rows, width // 32), dtype=torch.uint8, generator=rng)
    nz = torch_npu.npu_format_cast(weight.T.contiguous().npu(), 29)
    assert torch_npu.get_npu_format(nz) == 29
    layer = SimpleNamespace(
        quant_method=SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=1),
        weight=nz,
        weight_scale=scales.view(rows, -1, 2).transpose(0, 1).contiguous().npu(),
    )
    return layer, _decode(weight, scales)


def _decode(payload, scales):
    return payload.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


def _mx(x, *, ceil):
    # Prolog uses ceil(log2(amax / 448)). Epilogue subtracts the maximum E4M3 exponent (8).
    blocks = x.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    exponent = (peak / 448).log2().ceil() if ceil else peak.log2().floor() - 8
    scale = exponent.exp2()
    return ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def _rope(x, cos, sin):
    """Rotate interleaved pairs in the final 64 channels of each head."""
    head, tail = x.float().split([448, 64], dim=-1)
    even, odd = tail[..., ::2], tail[..., 1::2]
    c, s = cos[:, None, ::2], sin[:, None, ::2]
    rotated = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
    return torch.cat((head, rotated), dim=-1).bfloat16()


def _metadata(tokens):
    angles = torch.outer(torch.arange(tokens) + 3, 10000.0 ** (-torch.arange(0, 64, 2) / 64)).repeat_interleave(2, -1)
    cos, sin = angles.cos(), angles.sin()
    tables = cos.npu(), sin.npu()
    return SimpleNamespace(rope=lambda *_: tables), cos, sin


@torch.inference_mode()
def test_prolog_q_qr_and_swa(projections):
    rng = torch.Generator().manual_seed(91)
    x = torch.randn(8, 5120, dtype=torch.bfloat16, generator=rng)
    qa, wa = _linear(1280, 5120, rng)
    qb, wb = _linear(64 * 512, 1280, rng)
    kv, wk = _linear(512, 5120, rng)
    gamma_q, gamma_kv = [(torch.rand(d, generator=rng) + 0.5).bfloat16() for d in (1280, 512)]
    attn = SimpleNamespace(
        wq_a=qa,
        wq_b=qb,
        wkv=kv,
        q_norm=SimpleNamespace(weight=gamma_q.npu()),
        kv_norm=SimpleNamespace(weight=gamma_kv.npu()),
        rotary_emb=SimpleNamespace(layername="swa"),
        norm_eps=1e-6,
        indexer=SimpleNamespace(fused_prologue_qw=True),
        compressor=None,
        wo_a=SimpleNamespace(weight=torch.empty(0)),
    )
    attn.role = SimpleNamespace(has_long_context=True, is_index_source=True)
    projections.prepare_weights(attn)
    meta, cos, sin = _metadata(len(x))
    slots = torch.tensor([9, 0, 3, 12, 4, 6, 8, 15])
    meta.swa = SimpleNamespace(flat_slot_mapping=slots.repeat(2, 1).npu()[1])
    cache = torch.full((2, 8, 1, 528), 53, dtype=torch.uint8, device="npu")
    result = projections.run_prolog(attn, x.npu(), None, cache, meta)

    hidden = _mx(x, ceil=True)

    assert result is not None
    q = result.q_full
    assert q is not None
    assert result.qr_out is None
    assert result.qr_fp8.dtype == torch.float8_e4m3fn
    assert result.qr_scale.shape == (len(x), 20, 2)
    qr = _decode(result.qr_fp8.cpu(), result.qr_scale.cpu().flatten(1)).bfloat16()

    def norm(weight, gamma):
        projected = (hidden @ weight.T).bfloat16().float()
        return torch.nn.functional.rms_norm(projected, gamma.shape, gamma.float(), attn.norm_eps).bfloat16()

    ref_qr = norm(wa, gamma_q)
    ref_q = _rope((_mx(ref_qr, ceil=True) @ wb.T).bfloat16().view(len(x), 64, 512), cos, sin)
    ref_kv = _rope(norm(wk, gamma_kv).unsqueeze(1), cos, sin).squeeze(1)
    _check("q_nope", q[..., :448], ref_q[..., :448])
    _check("q_rope", q[..., 448:], ref_q[..., 448:])
    _check("qr_out", qr, ref_qr)
    rows = cache.cpu().view(-1, 528)
    assert (rows[~torch.isin(torch.arange(len(rows)), slots)] == 53).all()
    written = rows[slots]
    # Each 528-byte row contains 512 E4M3 values followed by 16 E8M0 scales.
    decoded = _decode(written[:, :512].view(torch.float8_e4m3fn), written[:, 512:])
    _check("swa", decoded, _mx(ref_kv, ceil=True))


@pytest.mark.parametrize("groups", [1, 2, 8])
@torch.inference_mode()
def test_epilogue_grouped_output(projections, groups):
    rng = torch.Generator().manual_seed(81 + groups)
    x = torch.randn(8, groups * 8, 512, generator=rng, dtype=torch.bfloat16)
    wo_a, wa = _linear(groups * 1024, 4096, rng)
    wo_b, wb = _linear(5120, groups * 1024, rng)
    attn = SimpleNamespace(
        rotary_emb=SimpleNamespace(layername="swa"),
        compressor=None,
        wq_b=SimpleNamespace(weight=torch.empty(0)),
        wo_a=wo_a,
        wo_b=wo_b,
    )
    attn.role = SimpleNamespace(has_long_context=True, is_index_source=True)
    projections.prepare_weights(attn)
    meta, cos, sin = _metadata(len(x))
    result = projections.run_epilogue(attn, x.npu(), None, meta)

    unrotated = _rope(x, cos, -sin).reshape(len(x), groups, 4096)
    a = torch.einsum("tgk,gnk->tgn", _mx(unrotated, ceil=False), wa.view(groups, 1024, 4096))
    expected = _mx(a.flatten(1).bfloat16(), ceil=False) @ wb.T
    _check(f"epilogue groups={groups}", result, expected.bfloat16())


@torch.inference_mode()
def test_native_c2_fallback_and_ring_update(projections):
    rng = torch.Generator().manual_seed(34)
    x = torch.randn(8, 5120, generator=rng, dtype=torch.bfloat16).npu()
    config = SimpleNamespace(head_dim=512, hidden_size=5120, rms_norm_eps=1e-6)
    with set_current_vllm_config(VllmConfig()):
        compressor = DeepseekV41Compressor(config, ratio=2).npu()
    for layer in (compressor.wkv, compressor.wgate):
        layer.weight.copy_((torch.randn(512, 5120, generator=rng) * 0.01).bfloat16().npu())
    compressor.norm.weight.copy_((torch.rand(512, generator=rng) + 0.5).bfloat16().npu())
    empty = SimpleNamespace(weight=torch.empty(0))
    attn = SimpleNamespace(
        compressor=compressor,
        role=SimpleNamespace(has_long_context=True, is_index_source=False, compress_ratio=2),
        packed_cache_ops=projections,
        wq_b=empty,
        wo_a=empty,
    )
    projections.prepare_weights(attn)
    compressor.prepare_ring_compressor(len(x), x.device)
    compressor._ring_pooled = x.new_empty(len(x), 512)
    # Pair token 31 with cached token 30, then wrap the ring and finish on an incomplete pair.
    initial = torch.randn(2, 32, 1, 1024, generator=rng)
    compressor.state_cache = SimpleNamespace(kv_cache=initial.npu())
    meta = SimpleNamespace(
        c2_metadata_group_id=None,
        c2_source_cos=torch.ones(len(x), 64, device="npu"),
        c2_source_sin=torch.zeros(len(x), 64, device="npu"),
        num_reqs=1,
        max_query_len=len(x),
        query_start_loc=torch.tensor([0, len(x)], dtype=torch.int32, device="npu"),
        c2_ring_metadata=torch.tensor([[31], [len(x)], [0], [0], [1]], dtype=torch.int32, device="npu"),
    )
    assert not projections.capabilities.compressor
    assert compressor.c2_projection_weight is None
    # CPU reference includes the predecessor from the old ring and excludes the unpaired last token.
    hidden = x.cpu().float()
    rows = torch.cat([hidden @ layer.weight.cpu().T for layer in (compressor.wkv, compressor.wgate)], dim=-1)
    pairs = torch.cat((initial[1, 30], rows[:-1])).view(-1, 2, 1024)
    kv, scores = pairs.chunk(2, dim=-1)
    pooled = (kv * scores.softmax(dim=1)).sum(dim=1).bfloat16()
    expected = torch.nn.functional.rms_norm(pooled.float(), (512,), compressor.norm.weight.cpu().float(), 1e-6)
    impl = object.__new__(AscendDSAV41Impl)
    impl.role = attn.role
    metadata = SimpleNamespace(compressor=SimpleNamespace(state=meta))
    with (
        patch.object(impl, "_write_compressed_caches") as write,
        patch.object(projections, "run_compressor") as fused,
    ):
        impl._compress_and_write_caches(attn, x, None, None, metadata, metadata)
    fused.assert_not_called()
    write.assert_called_once()
    actual = write.call_args.args[1]
    # Only tokens completing a pair are consumed. Check the ring independently of the pooled output.
    _check("C2", actual[::2], expected.bfloat16())
    written = (torch.arange(len(x)) + 31) % 32
    ring = compressor.state_cache.kv_cache.cpu()
    torch.testing.assert_close(ring[1, written, 0], rows, atol=1e-4, rtol=1e-4)
    ring[1, written] = initial[1, written]
    assert torch.equal(ring, initial)
