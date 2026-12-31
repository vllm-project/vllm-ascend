# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""arch22 INT8 full-quant MLA adapter: PA_NZ planes and the operator ABI."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

import vllm_ascend.ops  # noqa: F401  # Register ops before importing attention/device modules.
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.flashmla import (
    FLASHMLA_MASK_SIZE,
    QuantFlashMLAConfig,
    QuantFlashMLAImpl,
)
from vllm_ascend.attention.mla_v1 import AscendMLAImpl


def _int8_inputs(tokens: int = 2, heads: int = 8, pages: int = 2):
    q = torch.zeros((tokens, heads, 512), dtype=torch.int8)
    q_rope = torch.zeros((tokens, heads, 64), dtype=torch.bfloat16)
    k_cache = torch.zeros((pages, 1, 16, 128, 32), dtype=torch.int8)
    k_rope = torch.zeros((pages, 1, 4, 128, 16), dtype=torch.bfloat16)
    return {
        "q": q,
        "k_cache": k_cache,
        "q_descale": torch.ones((tokens, heads), dtype=torch.float32),
        "k_descale": torch.ones(1, dtype=torch.float32),
        "block_table": torch.zeros((tokens, 1), dtype=torch.int32),
        "cache_seqlens": torch.ones(tokens, dtype=torch.int32),
        "cu_seqlens_q": torch.arange(tokens + 1, dtype=torch.int32),
        "seqused_q": torch.ones(tokens, dtype=torch.int32),
        "metadata": torch.zeros((2, 64), dtype=torch.int32),
        "q_rope": q_rope,
        "k_rope": k_rope,
    }


def _adapter(mask_mode: int = 0, attention_op=None) -> QuantFlashMLAImpl:
    config = QuantFlashMLAConfig(
        8,
        0.125,
        mask_mode=mask_mode,
        layout_kv=QuantFlashMLAConfig.INT8_KV_LAYOUT,
        quant_mode=QuantFlashMLAConfig.INT8_QUANT_MODE,
        return_softmax_lse=False,
    )
    return QuantFlashMLAImpl(config, attention_op or MagicMock(), MagicMock())


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"layout_kv": "PA_BBND"}, "layout_kv=PA_NZ"),
        ({"return_softmax_lse": True}, "softmax_lse"),
        ({"mask_mode": 4}, "mask_mode"),
    ],
)
def test_int8_config_rejects_unsupported_modes(kwargs, message):
    config = {
        "layout_kv": QuantFlashMLAConfig.INT8_KV_LAYOUT,
        "quant_mode": QuantFlashMLAConfig.INT8_QUANT_MODE,
        "return_softmax_lse": False,
    }
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        QuantFlashMLAConfig(8, 0.125, **config)


def test_int8_attention_passes_rope_planes_in_arch22_mode():
    attention_op = MagicMock(
        return_value=(torch.zeros((2, 8, 512), dtype=torch.bfloat16), torch.zeros(0, dtype=torch.float32))
    )
    adapter = _adapter(attention_op=attention_op)
    inputs = _int8_inputs()

    output, _ = adapter.attention(**inputs)

    assert output is attention_op.return_value[0]
    args, kwargs = attention_op.call_args
    assert args[6] == QuantFlashMLAConfig.INT8_QUANT_MODE
    assert kwargs["q_rope"] is inputs["q_rope"]
    assert kwargs["k_rope"] is inputs["k_rope"]
    assert kwargs["layout_kv"] == QuantFlashMLAConfig.INT8_KV_LAYOUT
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_out"] == "TND"
    assert kwargs["return_softmax_lse"] is False


def test_int8_attention_rejects_a_4d_cache():
    adapter = _adapter()
    inputs = _int8_inputs()
    inputs["k_cache"] = torch.zeros((2, 128, 1, 512), dtype=torch.int8)

    with pytest.raises(ValueError, match="INT8 k_cache"):
        adapter.attention(**inputs)


def test_int8_attention_rejects_a_mask_in_non_causal_mode():
    adapter = _adapter(mask_mode=0)
    inputs = _int8_inputs()
    inputs["attn_mask"] = torch.zeros((2048, 2048), dtype=torch.int8)

    with pytest.raises(ValueError, match="mask_mode=0 requires attn_mask=None"):
        adapter.attention(**inputs)


def test_int8_attention_requires_the_causal_mask():
    adapter = _adapter(mask_mode=QuantFlashMLAConfig.CAUSAL_MASK_MODE)

    with pytest.raises(ValueError, match="mask_mode=3 requires"):
        adapter.attention(**_int8_inputs())


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("q", lambda: torch.zeros((2, 8, 512), dtype=torch.bfloat16), "FlashMLA q requires"),
        ("q_rope", lambda: torch.zeros((2, 8, 64), dtype=torch.float32), "FlashMLA q_rope requires"),
        ("k_cache", lambda: torch.zeros((2, 1, 16, 128, 32), dtype=torch.bfloat16), "requires an int8 k_cache"),
        (
            "k_cache",
            lambda: torch.zeros((2, 2, 1, 16, 128, 32), dtype=torch.int8)[:, 0],
            "contiguous PA_NZ planes",
        ),
        ("k_rope", lambda: torch.zeros((1, 1, 4, 128, 16), dtype=torch.bfloat16), "cover the same pages"),
        ("block_table", lambda: torch.zeros((2, 1), dtype=torch.int64), "block_table must be int32"),
        ("block_table", lambda: torch.zeros((2, 1, 1), dtype=torch.int32), "block_table must have shape"),
        ("metadata", lambda: torch.zeros((2, 64), dtype=torch.float32), "metadata must be a nonempty int32"),
        ("metadata", lambda: torch.zeros((1, 64), dtype=torch.int32), "shape \\(2, schedule_size\\)"),
        ("q_descale", lambda: torch.ones((2, 8), dtype=torch.bfloat16), "FlashMLA q_descale requires"),
        ("k_descale", lambda: torch.ones((2,), dtype=torch.float32), "FlashMLA k_descale requires"),
    ],
)
def test_int8_attention_rejects_malformed_inputs(field, value, message):
    """Every arch22 ABI check fails loudly before the kernel sees the tensor."""
    inputs = _int8_inputs()
    inputs[field] = value()

    with pytest.raises(ValueError, match=message):
        _adapter().attention(**inputs)


def _int8_forward_rope(descale):
    """Run the INT8 forward with a fake adapter and return its attention mock."""
    attention_op = MagicMock(return_value=(torch.zeros((2, 8, 512), dtype=torch.bfloat16), None))
    impl = SimpleNamespace(
        num_heads=8,
        fak_descale_float=torch.tensor([0.5]),
        head_padding=0,
        _v_up_proj_batch_major=MagicMock(return_value="projected"),
    )
    preprocessed = SimpleNamespace(
        dequant_scale_q_nope=descale,
        ql_nope=torch.zeros((2, 8, 512), dtype=torch.int8),
        q_pe=torch.ones((2, 8, 64), dtype=torch.bfloat16),
    )
    flash = SimpleNamespace(
        draft_window=None,
        block_table=torch.zeros((2, 1), dtype=torch.int32),
        cache_lens=torch.ones(2, dtype=torch.int32),
        cu=torch.arange(3, dtype=torch.int32),
        used_q=torch.ones(2, dtype=torch.int32),
        schedule=torch.zeros((2, 64), dtype=torch.int32),
        attn_mask=None,
        adapter=_adapter(attention_op=attention_op),
    )
    fused_cache = (
        torch.zeros((1, 1, 16, 128, 32), dtype=torch.int8),
        torch.zeros((1, 1, 4, 128, 16), dtype=torch.bfloat16),
    )
    assert AscendMLAImpl._forward_quant_flashmla_int8(impl, preprocessed, fused_cache, flash) == "projected"
    return attention_op


def test_int8_forward_scales_query_rope_onto_the_descale_grid():
    attention_op = _int8_forward_rope(torch.full((2, 8), 0.25, dtype=torch.float32))

    args, kwargs = attention_op.call_args
    assert kwargs["q_rope"].dtype == torch.bfloat16
    # The kernel multiplies the fused dot by q_descale * k_descale, so the
    # query RoPE is pre-divided by the per-token-head query descale.
    assert torch.all(kwargs["q_rope"] == 4.0)
    assert args[2].shape == (2, 8)


def test_int8_forward_keeps_zero_descale_heads_finite():
    """A zero dynamic scale (an all-zero query row, e.g. a padded head) must not become NaN."""
    descale = torch.full((2, 8), 0.25, dtype=torch.float32)
    descale[1, 3] = 0.0

    attention_op = _int8_forward_rope(descale)

    args, kwargs = attention_op.call_args
    assert torch.isfinite(kwargs["q_rope"]).all()
    # Nothing to descale for that head: its RoPE keeps the natural units and
    # the kernel zeroes the head's dot through the zero scale it still receives.
    assert torch.all(kwargs["q_rope"][1, 3] == 1.0)
    assert args[2][1, 3] == 0.0
    assert torch.all(kwargs["q_rope"][0] == 4.0)


def _int8_writer_impl(capacity=257, use_mla_rope=True, num_speculative_tokens=None):
    impl = SimpleNamespace(
        use_quant_flashmla_int8=True,
        use_mla_rope=use_mla_rope,
        _quant_flashmla_int8_writer_buffers=None,
        fak_descale_float=torch.tensor([0.5]),
        fak_descale_reciprocal=torch.tensor([2.0]),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_kv_heads=1,
        W_UV=torch.empty(1),
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(512), variance_epsilon=1e-5),
        _validate_mla_cache_layout=MagicMock(),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=capacity),
            speculative_config=(
                SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
                if num_speculative_tokens is not None
                else None
            ),
        ),
    )
    AscendMLAImpl._prepare_flashmla_writer_buffers(impl)
    impl._int8_nope_kv_slices = lambda kv: AscendMLAImpl._int8_nope_kv_slices(impl, kv)
    return impl


def test_int8_prefill_writer_fails_fast():
    """Prefill would truncate the BF16 RoPE plane into the INT8 cache."""
    impl = SimpleNamespace(use_quant_flashmla_int8=True)
    cache = (torch.empty(1), torch.empty(1))

    with pytest.raises(NotImplementedError, match="decode-only"):
        AscendMLAImpl.exec_kv_prefill(impl, torch.empty(1), None, None, cache, torch.empty(1))


def test_int8_writer_stages_dense_pages_then_scatters_pa_nz_planes(monkeypatch):
    from vllm_ascend.ops.triton import qfa_kv_scatter

    impl = _int8_writer_impl()
    nope, rope, _ = impl._quant_flashmla_int8_writer_buffers
    assert nope.dtype == rope.dtype == torch.bfloat16
    assert nope.shape[1] == rope.shape[1] == 128
    tokens = 3
    nope_plane = torch.zeros(2, 1, 16, 128, 32, dtype=torch.int8)
    rope_plane = torch.zeros(2, 1, 4, 128, 16, dtype=torch.bfloat16)
    cache = (nope_plane, rope_plane)
    slots = torch.tensor([5, 300, -1], dtype=torch.int64)
    kv = torch.zeros(tokens, 1, 1, 576, dtype=torch.bfloat16)
    calls = {}

    def stage(*args, **kwargs):
        calls["stage_cache_mode"] = kwargs["cache_mode"]
        calls["stage_output"] = kwargs["is_output_kv"]
        # kCacheRef is the RoPE plane and ckvCacheRef is the NoPE plane.
        args[5].flatten(0, 1)[:tokens] = 2.0
        args[6].flatten(0, 1)[:tokens] = 1.0

    def quantize(value, scale, offset, dtype, axis, div_mode):
        calls["quantize_dtype"] = dtype
        calls["quantize_div"] = div_mode
        return torch.full(value.shape, 3, dtype=torch.int8)

    scatters = []

    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", stage)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_quantize", quantize)
    monkeypatch.setattr(
        qfa_kv_scatter,
        "scatter_kv_payload",
        lambda payload, cache, slot_index: scatters.append((payload, cache, slot_index)),
    )

    current_rope, current_nope = AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(
        impl, kv, None, None, cache, slots
    )

    # Dense BF16 staging keeps AutoContiguous away from the persistent planes.
    assert calls["stage_cache_mode"] == "PA" and calls["stage_output"] is False
    assert current_rope.dtype == current_nope.dtype == torch.bfloat16
    # The caller keeps natural BF16 units; only the scattered copy is scaled.
    assert current_rope.flatten()[:1].tolist() == [2.0]
    assert calls["quantize_dtype"] == torch.int8 and calls["quantize_div"] is True
    assert len(scatters) == 2
    nope_call, rope_call = scatters
    assert nope_call[1] is nope_plane
    assert rope_call[1].shape == (2, 1, 4, 128, 32)
    assert rope_call[1].dtype == torch.int8
    assert nope_call[0].dtype == rope_call[0].dtype == torch.int8
    # Slot 5 -> page 0 pos 5; slot 300 -> page 2 pos 44; padding -1 -> null block 0.
    pages, positions = nope_call[2]
    assert pages.tolist() == [0, 2, 0]
    assert positions.tolist() == [5, 44, 0]
    assert rope_call[2] is nope_call[2]
    # fak_descale_float=0.5, so staged BF16 2.0 is scattered as 2.0/0.5=4.0
    # (0x4080), i.e. the little-endian byte view starts with [0x80, 0x40].
    assert rope_call[0].view(torch.bfloat16)[0, 0, 0].item() == 4.0
    assert rope_call[0][0, 0, :2].view(torch.uint8).tolist() == [128, 64]


def test_int8_nope_writer_allocates_no_dense_pages():
    """Kimi-K3 is NoPE MLA: the fused stage never runs, so no pages are kept."""
    impl = _int8_writer_impl(use_mla_rope=False)
    assert impl._quant_flashmla_int8_writer_buffers is None


def test_int8_writer_still_requires_a_single_latent_scale():
    """Skipping the page allocation must not skip the scale validation."""
    impl = _int8_writer_impl(use_mla_rope=False)
    impl.fak_descale_float = torch.ones(2)
    with pytest.raises(ValueError, match="single per-tensor latent KV scale"):
        AscendMLAImpl._prepare_flashmla_writer_buffers(impl)


def test_int8_rope_writer_sizes_pages_by_decode_capacity():
    """Dense pages cover one decode step, not the prefill token budget."""
    impl = _int8_writer_impl(capacity=100, num_speculative_tokens=3)
    nope, rope, indices = impl._quant_flashmla_int8_writer_buffers
    assert indices.numel() == 400
    assert nope.shape[:2] == (4, 128)
    # Four dense pages of [512 + 64] BF16 lanes, sized by the decode capacity only.
    assert nope.numel() == 4 * 128 * 512
    assert rope.numel() == 4 * 128 * 64


def test_int8_rope_writer_rejects_tokens_beyond_its_capacity():
    """A step larger than the profiled decode capacity fails before any scatter."""
    impl = _int8_writer_impl(capacity=4)
    cache = (
        torch.zeros(1, 1, 16, 128, 32, dtype=torch.int8),
        torch.zeros(1, 1, 4, 128, 16, dtype=torch.bfloat16),
    )
    kv = torch.zeros(5, 1, 1, 576, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="exceeds the profiled writer capacity"):
        AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(
            impl, kv, None, None, cache, torch.zeros(5, dtype=torch.int64)
        )


def test_int8_writer_scatters_nope_kv_without_rope_tables(monkeypatch):
    """Kimi-K3 is NoPE MLA: cos/sin are None, so the fused stage cannot run."""
    from vllm_ascend.ops.triton import qfa_kv_scatter

    impl = _int8_writer_impl(use_mla_rope=False)
    impl.kv_a_layernorm = lambda rows: rows + 1
    nope_plane = torch.zeros(2, 1, 16, 128, 32, dtype=torch.int8)
    rope_plane = torch.zeros(2, 1, 4, 128, 16, dtype=torch.bfloat16)
    tokens = 3
    kv = torch.zeros(tokens, 1, 1, 576, dtype=torch.bfloat16)
    stage = MagicMock()
    scatters = []

    def quantize(value, scale, offset, dtype, axis, div_mode):
        return torch.full(value.shape, 3, dtype=torch.int8)

    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", stage)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_quantize", quantize)
    monkeypatch.setattr(
        qfa_kv_scatter,
        "scatter_kv_payload",
        lambda payload, cache, slot_index: scatters.append((payload, cache, slot_index)),
    )

    current_rope, current_nope = AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(
        impl, kv, None, None, (nope_plane, rope_plane), torch.tensor([5, 300, -1])
    )

    stage.assert_not_called()
    assert current_nope.shape == (tokens, 1, 512)
    assert current_rope.shape == (tokens, 1, 64)
    assert torch.all(current_nope == 1)
    assert len(scatters) == 2
    nope_call, rope_call = scatters
    assert nope_call[1] is nope_plane
    # The RoPE plane is scattered through an int8 view of the same storage.
    assert rope_call[1].data_ptr() == rope_plane.data_ptr()
    assert nope_call[0].dtype == rope_call[0].dtype == torch.int8
    pages, positions = nope_call[2]
    assert pages.tolist() == [0, 2, 0]
    assert positions.tolist() == [5, 44, 0]


def test_int8_decode_dispatches_before_the_nope_short_circuit():
    """The INT8 writer must win over `use_mla_rope=False`, which K3 sets."""
    cache = (MagicMock(), MagicMock())
    impl = SimpleNamespace(
        use_quant_flashmla_int8=True,
        use_mla_rope=False,
        _should_use_strided_kv_writer=lambda *args, **kwargs: False,
        _exec_quant_flashmla_int8_kv_writer=MagicMock(return_value=("pe", "nope")),
        _exec_kv_no_rope=MagicMock(return_value=("bad_pe", "bad_nope")),
    )

    assert AscendMLAImpl.exec_kv_decode(impl, torch.empty(1), None, None, cache, torch.empty(1)) == (
        cache[1],
        cache[0],
    )

    impl._exec_quant_flashmla_int8_kv_writer.assert_called_once()
    impl._exec_kv_no_rope.assert_not_called()


def _pack_pa_nz(rows: torch.Tensor, lanes: int, block_size: int, pages: int) -> torch.Tensor:
    """Pack token-major rows into the PA_NZ plane arch22 addresses."""
    count, dims = rows.shape
    padded = torch.zeros((pages * block_size, dims), dtype=rows.dtype, device=rows.device)
    padded[:count] = rows
    return padded.view(pages, block_size, dims // lanes, lanes).permute(0, 2, 1, 3).unsqueeze(1).contiguous()


def _int8_reference_case(
    mask_mode: int,
    seq_lens: tuple[int, ...] = (200,),
    pages_per_seq: int = 2,
    seed: int = 0,
    heads: int = 8,
    query_tokens: tuple[int, ...] | None = None,
    vary_descale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run arch22 over synthetic PA_NZ planes and build the float reference.

    ``query_tokens`` is the ragged decode query count per request; the causal
    reference models one query token per request. ``vary_descale`` draws a
    per-token-head query descale like the real dynamic quantization does.
    """
    torch.manual_seed(seed)
    block_size = 128
    # arch22 only accepts power-of-two head counts, so the forward zero-pads.
    padded_heads = 1 << (heads - 1).bit_length()
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale, q_descale, scale = 0.37, 0.05, 0.125
    device = "npu"
    batch = len(seq_lens)
    tokens_per_request = [1] * batch if query_tokens is None else list(query_tokens)
    tokens = sum(tokens_per_request)
    pages = batch * pages_per_seq
    # Each request owns a page-aligned run of the flat token axis, so a page
    # never mixes tokens from two requests.
    starts = [request * pages_per_seq * block_size for request in range(batch)]

    latent = torch.randn(pages * block_size, nope_dim, device=device)
    rope = torch.randn(pages * block_size, rope_dim, device=device)
    latent_int8 = torch.clamp(torch.round(latent / k_descale), -128, 127).to(torch.int8)
    rope_grid = (rope / k_descale).to(torch.bfloat16)
    k_cache = _pack_pa_nz(latent_int8, 32, block_size, pages)
    k_rope = _pack_pa_nz(rope_grid, 16, block_size, pages)

    query = torch.randn(tokens, heads, nope_dim, device=device)
    query_rope = torch.randn(tokens, heads, rope_dim, device=device)
    if vary_descale:
        descale = torch.empty(tokens, heads, device=device).uniform_(0.02, 0.08)
    else:
        descale = torch.full((tokens, heads), q_descale, device=device)
    q = torch.clamp(torch.round(query / descale.unsqueeze(-1)), -128, 127).to(torch.int8)
    q_rope = (query_rope / descale.unsqueeze(-1)).to(torch.bfloat16)
    # Reference over the same quantized values the kernel reads: the query and
    # cache are descaled by the kernel, so both sides must use the grid values.
    q_eff = q.float() * descale.unsqueeze(-1)
    q_rope_eff = q_rope.float() * descale.unsqueeze(-1)
    if padded_heads != heads:
        q = F.pad(q, (0, 0, 0, padded_heads - heads))
        q_rope = F.pad(q_rope, (0, 0, 0, padded_heads - heads))
        descale = F.pad(descale, (0, padded_heads - heads))

    config = QuantFlashMLAConfig(
        padded_heads,
        scale,
        mask_mode=mask_mode,
        layout_kv=QuantFlashMLAConfig.INT8_KV_LAYOUT,
        quant_mode=QuantFlashMLAConfig.INT8_QUANT_MODE,
    )
    impl = QuantFlashMLAImpl.load(config)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    cu_seqlens_q[1:] = torch.tensor(tokens_per_request, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    seqused_q = torch.tensor(tokens_per_request, dtype=torch.int32, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).view(batch, pages_per_seq)
    metadata = impl.build_metadata(cache_seqlens, cu_seqlens_q)
    attn_mask = None
    if mask_mode == QuantFlashMLAConfig.CAUSAL_MASK_MODE:
        attn_mask = torch.triu(
            torch.ones(FLASHMLA_MASK_SIZE, FLASHMLA_MASK_SIZE, dtype=torch.int8, device=device), diagonal=1
        )

    output, _ = impl.attention(
        q,
        k_cache,
        q_descale=descale,
        k_descale=torch.tensor([k_descale], device=device),
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        metadata=metadata,
        attn_mask=attn_mask,
        q_rope=q_rope,
        k_rope=k_rope,
    )
    torch.npu.synchronize()

    expected = []
    row = 0
    for request, start in enumerate(starts):
        length = seq_lens[request]
        latent_eff = latent_int8[start : start + length].float() * k_descale
        rope_eff = rope_grid[start : start + length].float() * k_descale
        count = tokens_per_request[request]
        if mask_mode == QuantFlashMLAConfig.CAUSAL_MASK_MODE and count > 1:
            raise ValueError("the float reference models causal decode with one query token per request")
        logits = (q_eff[row : row + count] @ latent_eff.T + q_rope_eff[row : row + count] @ rope_eff.T) * scale
        expected.append(torch.softmax(logits, dim=-1) @ latent_eff)
        row += count
    return output, torch.cat(expected, dim=0)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_batch_decode_matches_the_float_reference():
    """Ragged multi-request decode must follow each request's own block table."""
    output, expected = _int8_reference_case(
        QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE,
        seq_lens=(200, 150, 37, 128),
        pages_per_seq=2,
        seed=7,
    )
    assert output.shape == (4, 8, 512)
    torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
@pytest.mark.parametrize(
    "mask_mode", [QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE, QuantFlashMLAConfig.CAUSAL_MASK_MODE]
)
def test_int8_long_sequence_spans_many_pages(mask_mode):
    """A 600-token cache is addressed through five pages, not one."""
    output, expected = _int8_reference_case(mask_mode, seq_lens=(600,), pages_per_seq=5, seed=11)
    # Accumulating 600 terms instead of 200 moves a couple of elements by
    # ~0.05, roughly a seventh of one INT8 cache step (k_descale=0.37). The
    # short-sequence cases keep the tighter bound.
    torch.testing.assert_close(
        output.squeeze(0).float(), expected.squeeze(0), atol=5e-2, rtol=5e-2
    )


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
@pytest.mark.parametrize(
    "mask_mode", [QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE, QuantFlashMLAConfig.CAUSAL_MASK_MODE]
)
def test_int8_kernel_matches_the_float_reference(mask_mode):
    """Synthetic PA_NZ planes plus a real arch22 call must reproduce softmax(QK)V."""
    output, expected = _int8_reference_case(mask_mode)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.squeeze(0).float(), expected.squeeze(0), atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
@pytest.mark.parametrize(
    "mask_mode", [QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE, QuantFlashMLAConfig.CAUSAL_MASK_MODE]
)
def test_int8_padded_query_heads_match_the_float_reference(mask_mode):
    """Kimi-K3's 96 heads run zero-padded to 128; only the real heads carry signal."""
    output, expected = _int8_reference_case(mask_mode, heads=96, seed=5)
    assert output.shape == (1, 128, 512)
    torch.testing.assert_close(output[:, :96].float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_multi_token_decode_matches_the_float_reference():
    """Speculative decode sends several query tokens per request through one ragged batch."""
    output, expected = _int8_reference_case(
        QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE,
        seq_lens=(200, 150),
        pages_per_seq=2,
        seed=9,
        query_tokens=(3, 2),
    )
    assert output.shape == (5, 8, 512)
    # Five query rows over 200-token caches give a few accumulated INT8
    # outliers, like the long-sequence case.
    torch.testing.assert_close(output.float(), expected, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
@pytest.mark.parametrize(
    "mask_mode", [QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE, QuantFlashMLAConfig.CAUSAL_MASK_MODE]
)
def test_int8_kernel_matches_the_float_reference_with_per_head_descale(mask_mode):
    """Dynamic quantization scales every token-head row independently."""
    output, expected = _int8_reference_case(
        mask_mode, seq_lens=(200, 150), pages_per_seq=2, seed=13, vary_descale=True
    )
    torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=3e-2)


def _int8_decode_layer(heads: int, k_descale: float, device: str):
    """A decode-only INT8 layer with a real RMSNorm and real V up-projection weights."""
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    norm = torch.nn.RMSNorm(nope_dim, eps=1e-5, device=device, dtype=torch.bfloat16)
    norm.weight.data.uniform_(0.8, 1.2)
    impl = SimpleNamespace(
        num_heads=heads,
        head_padding=(1 << (heads - 1).bit_length()) - heads,
        kv_lora_rank=nope_dim,
        v_head_dim=128,
        qk_rope_head_dim=QuantFlashMLAConfig.ROPE_DIM,
        num_kv_heads=1,
        use_quant_flashmla_int8=True,
        use_mla_rope=False,
        fak_descale_float=torch.tensor([k_descale], device=device),
        fak_descale_reciprocal=torch.tensor([1.0 / k_descale], device=device),
        W_UV=(torch.randn(heads, nope_dim, 128, device=device) / nope_dim**0.5).to(torch.bfloat16),
        kv_a_layernorm=norm,
        _validate_mla_cache_layout=lambda cache: None,
        _should_use_strided_kv_writer=lambda *args, **kwargs: False,
    )
    impl._int8_nope_kv_slices = lambda rows: AscendMLAImpl._int8_nope_kv_slices(impl, rows)
    impl._exec_quant_flashmla_int8_kv_writer = lambda *args: AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(
        impl, *args
    )
    impl._supports_fused_v_up_proj_size = lambda: AscendMLAImpl._supports_fused_v_up_proj_size(impl)
    impl._v_up_proj_batch_major = lambda x: AscendMLAImpl._v_up_proj_batch_major(impl, x)
    return impl


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_forward_projects_padded_heads_from_the_real_kernel():
    """Real forward path: dynamic-quantized query, arch22, head slice, V projection."""
    torch.manual_seed(4)
    heads, block_size, pages, seq_len = 96, 128, 2, 200
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale, scale = 0.37, 0.125
    device = "npu"
    impl = _int8_decode_layer(heads, k_descale, device)
    latent = torch.randn(pages * block_size, nope_dim, device=device)
    rope = torch.randn(pages * block_size, rope_dim, device=device)
    latent_int8 = torch.clamp(torch.round(latent / k_descale), -128, 127).to(torch.int8)
    rope_grid = (rope / k_descale).to(torch.bfloat16)
    planes = (
        _pack_pa_nz(latent_int8, 32, block_size, pages),
        _pack_pa_nz(rope_grid, 16, block_size, pages),
    )
    # The prolog hands the forward one dynamically quantized row per token-head.
    query = torch.randn(1, heads, nope_dim, device=device, dtype=torch.bfloat16)
    ql_nope, q_descale = mla_v1.torch_npu.npu_dynamic_quant(query, dst_type=torch.int8)
    query_rope = torch.randn(1, heads, rope_dim, device=device, dtype=torch.bfloat16)
    config = QuantFlashMLAConfig(
        1 << (heads - 1).bit_length(),
        scale,
        mask_mode=QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE,
        layout_kv=QuantFlashMLAConfig.INT8_KV_LAYOUT,
        quant_mode=QuantFlashMLAConfig.INT8_QUANT_MODE,
    )
    adapter = QuantFlashMLAImpl.load(config)
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    preprocessed = SimpleNamespace(dequant_scale_q_nope=q_descale, ql_nope=ql_nope, q_pe=query_rope)
    flash = SimpleNamespace(
        draft_window=None,
        block_table=torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0),
        cache_lens=cache_seqlens,
        cu=cu_seqlens_q,
        used_q=torch.ones(1, dtype=torch.int32, device=device),
        schedule=adapter.build_metadata(cache_seqlens, cu_seqlens_q),
        attn_mask=None,
        adapter=adapter,
    )

    output = AscendMLAImpl._forward_quant_flashmla_int8(impl, preprocessed, planes, flash)
    torch.npu.synchronize()

    assert output.shape == (1, heads * impl.v_head_dim)
    # The reference reads the same quantized query and cache rows the kernel does.
    q_eff = ql_nope.float() * q_descale.view(1, heads, 1)
    # q_pe stays in natural units: the forward pre-divides it by the query
    # descale and the kernel multiplies the whole dot back by q_descale * k_descale.
    q_rope_eff = query_rope.float()
    latent_eff = latent_int8[:seq_len].float() * k_descale
    rope_eff = rope_grid[:seq_len].float() * k_descale
    weights = torch.softmax((q_eff[0] @ latent_eff.T + q_rope_eff[0] @ rope_eff.T) * scale, dim=-1)
    attended = weights @ latent_eff
    expected = (attended.unsqueeze(1) @ impl.W_UV.float()).squeeze(1).reshape(-1)
    torch.testing.assert_close(output[0].float(), expected, atol=5e-2, rtol=5e-2)


def _read_pa_nz_token(plane: torch.Tensor, token: int, block_size: int) -> torch.Tensor:
    """Read one token's row back out of a PA_NZ plane."""
    page, pos = divmod(int(token), block_size)
    return plane[page, 0, :, pos, :].reshape(-1)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_writer_scatters_a_latent_into_the_planes():
    """The decode writer must normalize, quantize and scatter each token into its PA_NZ slot."""
    torch.manual_seed(1)
    tokens, block_size, pages = 4, 128, 3
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale = 0.37
    device = "npu"

    latent = torch.randn(tokens, nope_dim, device=device, dtype=torch.bfloat16)
    rope = torch.randn(tokens, rope_dim, device=device, dtype=torch.bfloat16)
    kv = torch.cat((latent, rope), dim=-1).view(tokens, 1, 1, nope_dim + rope_dim)
    nope_plane = torch.zeros(pages, 1, nope_dim // 32, block_size, 32, dtype=torch.int8, device=device)
    rope_plane = torch.zeros(pages, 1, rope_dim // 16, block_size, 16, dtype=torch.bfloat16, device=device)
    # The last slot of a block, the first slot of the next one, and a padding row.
    slots = torch.tensor([127, 128, 255, -1], dtype=torch.int64, device=device)
    norm = torch.nn.RMSNorm(nope_dim, eps=1e-5, device=device, dtype=torch.bfloat16)
    norm.weight.data.uniform_(0.8, 1.2)

    impl = SimpleNamespace(
        use_quant_flashmla_int8=True,
        use_mla_rope=False,
        fak_descale_float=torch.tensor([k_descale], device=device),
        kv_lora_rank=nope_dim,
        qk_rope_head_dim=rope_dim,
        num_kv_heads=1,
        kv_a_layernorm=norm,
        _validate_mla_cache_layout=lambda cache: None,
    )
    impl._int8_nope_kv_slices = lambda rows: AscendMLAImpl._int8_nope_kv_slices(impl, rows)

    AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(impl, kv, None, None, (nope_plane, rope_plane), slots)
    torch.npu.synchronize()

    expected_nope = norm(latent.view(tokens, 1, nope_dim))
    for token in range(tokens):
        # Padding rows (-1) are clamped to the null block at slot 0.
        slot = max(int(slots[token]), 0)
        written = _read_pa_nz_token(nope_plane, slot, block_size)
        assert written.dtype == torch.int8
        # The plane stores the normalized latent / k_descale, so scaling it back
        # must recover the RMSNorm output.
        torch.testing.assert_close(
            written.float() * k_descale, expected_nope[token, 0].float(), atol=1.5 * k_descale, rtol=0
        )
        written_rope = _read_pa_nz_token(rope_plane, slot, block_size)
        assert written_rope.dtype == torch.bfloat16
        torch.testing.assert_close(
            written_rope.float() * k_descale, rope[token].float(), atol=5e-2, rtol=5e-2
        )
    # Every slot lands on page 0 or 1, so page 2 must stay untouched.
    assert int(nope_plane[2].abs().sum()) == 0
    assert int(rope_plane[2].view(torch.int8).abs().sum()) == 0


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_rope_writer_quantizes_and_scatters_real_planes(monkeypatch):
    """The RoPE writer stages dense pages, then both planes read back from real PA_NZ.

    conftest replaces ``npu_kv_rmsnorm_rope_cache`` with a mock, so the fused
    normalize/rotate stage is a torch reference here. ``npu_quantize`` and both
    PA_NZ scatters are the real device kernels.
    """
    torch.manual_seed(2)
    tokens, block_size, pages = 3, 128, 3
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale = 0.37
    device = "npu"
    kv = torch.randn(tokens, 1, 1, nope_dim + rope_dim, device=device, dtype=torch.bfloat16)
    nope_plane = torch.zeros(pages, 1, nope_dim // 32, block_size, 32, dtype=torch.int8, device=device)
    rope_plane = torch.zeros(pages, 1, rope_dim // 16, block_size, 16, dtype=torch.bfloat16, device=device)
    slots = torch.tensor([5, 300, 1], dtype=torch.int64, device=device)
    weight = torch.ones(nope_dim, device=device, dtype=torch.bfloat16)

    def reference_stage(kv_rows, stage_weight, cos, sin, indices, rope_pages, nope_pages, **kwargs):
        rows = kv_rows.flatten(0, 2)[: indices.numel()]
        latent, positional = rows[:, :nope_dim].float(), rows[:, nope_dim:].float()
        normed = latent * torch.rsqrt(latent.pow(2).mean(-1, keepdim=True) + 1e-5)
        # Dense pages are [tokens, 1, D]; address them through a [tokens, D] view.
        nope_pages.flatten(0, 2)[indices] = (normed * stage_weight.float()).to(torch.bfloat16)
        half = rope_dim // 2
        rotated = torch.cat((-positional[:, half:], positional[:, :half]), dim=-1)
        rope_pages.flatten(0, 2)[indices] = (positional * 0.6 + rotated * 0.8).to(torch.bfloat16)

    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", reference_stage)

    impl = SimpleNamespace(
        use_quant_flashmla_int8=True,
        use_mla_rope=True,
        fak_descale_float=torch.tensor([k_descale], device=device),
        fak_descale_reciprocal=torch.tensor([1.0 / k_descale], device=device),
        kv_lora_rank=nope_dim,
        qk_rope_head_dim=rope_dim,
        num_kv_heads=1,
        kv_a_layernorm=SimpleNamespace(weight=weight, variance_epsilon=1e-5),
        _validate_mla_cache_layout=lambda cache: None,
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=8), speculative_config=None),
        W_UV=torch.empty(1, device=device),
    )
    AscendMLAImpl._prepare_flashmla_writer_buffers(impl)

    current_rope, current_nope = AscendMLAImpl._exec_quant_flashmla_int8_kv_writer(
        impl, kv, None, None, (nope_plane, rope_plane), slots
    )
    torch.npu.synchronize()

    # The stage rotated the positional slice, so the written RoPE is not the raw input.
    assert not torch.allclose(current_rope[:, 0].float(), kv[:, 0, 0, nope_dim:].float())
    for token in range(tokens):
        written = _read_pa_nz_token(nope_plane, slots[token], block_size)
        torch.testing.assert_close(
            written.float() * k_descale, current_nope[token, 0].float(), atol=1.5 * k_descale, rtol=0
        )
        written_rope = _read_pa_nz_token(rope_plane, slots[token], block_size)
        torch.testing.assert_close(
            written_rope.float() * k_descale, current_rope[token, 0].float(), atol=5e-2, rtol=5e-2
        )
    # Slot 300 lands on page 2, so page 1 must stay untouched.
    assert int(nope_plane[1].abs().sum()) == 0
    assert int(rope_plane[1].view(torch.int8).abs().sum()) == 0


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_attention_replays_with_refreshed_buffers():
    """Replay must read the buffers refreshed before it, not the captured ones."""
    torch.manual_seed(3)
    heads, block_size, pages = 8, 128, 2
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale, q_descale_value = 0.37, 0.05
    device = "npu"
    config = QuantFlashMLAConfig(
        heads,
        0.125,
        mask_mode=QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE,
        layout_kv=QuantFlashMLAConfig.INT8_KV_LAYOUT,
        quant_mode=QuantFlashMLAConfig.INT8_QUANT_MODE,
    )
    impl = QuantFlashMLAImpl.load(config)

    # Every input lives in a persistent buffer so the captured graph can be
    # replayed after the host refreshes the contents in place.
    q = torch.zeros((1, heads, nope_dim), dtype=torch.int8, device=device)
    q_rope = torch.zeros((1, heads, rope_dim), dtype=torch.bfloat16, device=device)
    q_descale = torch.full((1, heads), q_descale_value, dtype=torch.float32, device=device)
    k_descale_t = torch.tensor([k_descale], device=device)
    k_cache = torch.zeros((pages, 1, nope_dim // 32, block_size, 32), dtype=torch.int8, device=device)
    k_rope = torch.zeros((pages, 1, rope_dim // 16, block_size, 16), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.zeros((1,), dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    metadata = torch.empty_like(impl.build_metadata(cache_seqlens, cu_seqlens_q))

    def fill(seq_len: int, seed: int) -> None:
        torch.manual_seed(seed)
        latent = torch.randn(pages * block_size, nope_dim, device=device)
        rope = torch.randn(pages * block_size, rope_dim, device=device)
        latent_int8 = torch.clamp(torch.round(latent / k_descale), -128, 127).to(torch.int8)
        k_cache.copy_(_pack_pa_nz(latent_int8, 32, block_size, pages))
        k_rope.copy_(_pack_pa_nz((rope / k_descale).to(torch.bfloat16), 16, block_size, pages))
        query = torch.randn(1, heads, nope_dim, device=device)
        query_rope = torch.randn(1, heads, rope_dim, device=device)
        q.copy_(torch.clamp(torch.round(query / q_descale_value), -128, 127).to(torch.int8))
        q_rope.copy_((query_rope / q_descale_value).to(torch.bfloat16))
        cache_seqlens.fill_(seq_len)
        metadata.copy_(impl.build_metadata(cache_seqlens, cu_seqlens_q))

    def run() -> torch.Tensor:
        return impl.attention(
            q,
            k_cache,
            q_descale=q_descale,
            k_descale=k_descale_t,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            metadata=metadata,
            q_rope=q_rope,
            k_rope=k_rope,
        )[0]

    fill(200, 0)
    first = run().clone()

    side_stream = torch.npu.Stream()
    side_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side_stream):
        for _ in range(3):
            run()
    torch.npu.current_stream().wait_stream(side_stream)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = run()

    fill(150, 1)
    graph.replay()
    torch.npu.synchronize()
    replayed = replayed.clone()

    refreshed = run()
    torch.npu.synchronize()
    # A stale read would reproduce the captured 200-token result instead.
    assert not torch.allclose(first.float(), refreshed.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(replayed.float(), refreshed.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not getattr(torch, "npu", None) or not torch.npu.is_available(), reason="needs an NPU")
def test_int8_decode_step_replays_writer_and_attention():
    """Writer, both scatters, arch22 and the V projection replay from refreshed buffers."""
    torch.manual_seed(6)
    heads, block_size, pages = 8, 128, 2
    nope_dim = QuantFlashMLAConfig.INT8_HEAD_DIM_QK
    rope_dim = QuantFlashMLAConfig.ROPE_DIM
    k_descale, q_descale_value = 0.37, 0.05
    device = "npu"
    impl = _int8_decode_layer(heads, k_descale, device)
    config = QuantFlashMLAConfig(
        heads,
        0.125,
        mask_mode=QuantFlashMLAConfig.NON_CAUSAL_MASK_MODE,
        layout_kv=QuantFlashMLAConfig.INT8_KV_LAYOUT,
        quant_mode=QuantFlashMLAConfig.INT8_QUANT_MODE,
    )
    adapter = QuantFlashMLAImpl.load(config)
    planes = (
        torch.zeros((pages, 1, nope_dim // 32, block_size, 32), dtype=torch.int8, device=device),
        torch.zeros((pages, 1, rope_dim // 16, block_size, 16), dtype=torch.bfloat16, device=device),
    )
    # Every step input is persistent so the host can refresh it before replay.
    kv = torch.zeros((1, 1, 1, nope_dim + rope_dim), dtype=torch.bfloat16, device=device)
    slots = torch.zeros((1,), dtype=torch.int64, device=device)
    ql_nope = torch.zeros((1, heads, nope_dim), dtype=torch.int8, device=device)
    q_descale = torch.full((1, heads, 1), q_descale_value, dtype=torch.float32, device=device)
    q_pe = torch.zeros((1, heads, rope_dim), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.zeros((1,), dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    schedule = torch.empty_like(adapter.build_metadata(cache_seqlens, cu_seqlens_q))
    preprocessed = SimpleNamespace(dequant_scale_q_nope=q_descale, ql_nope=ql_nope, q_pe=q_pe)
    flash = SimpleNamespace(
        draft_window=None,
        block_table=block_table,
        cache_lens=cache_seqlens,
        cu=cu_seqlens_q,
        used_q=torch.ones((1,), dtype=torch.int32, device=device),
        schedule=schedule,
        attn_mask=None,
        adapter=adapter,
    )

    def step() -> torch.Tensor:
        AscendMLAImpl.exec_kv_decode(impl, kv, None, None, planes, slots)
        return AscendMLAImpl._forward_quant_flashmla_int8(impl, preprocessed, planes, flash)

    def fill(seq_len: int, slot: int, seed: int) -> None:
        torch.manual_seed(seed)
        latent = torch.randn(pages * block_size, nope_dim, device=device)
        rope = torch.randn(pages * block_size, rope_dim, device=device)
        latent_int8 = torch.clamp(torch.round(latent / k_descale), -128, 127).to(torch.int8)
        planes[0].copy_(_pack_pa_nz(latent_int8, 32, block_size, pages))
        planes[1].copy_(_pack_pa_nz((rope / k_descale).to(torch.bfloat16), 16, block_size, pages))
        # The current token's KV row is what the decode writer scatters.
        kv.copy_(
            torch.cat((latent[:1], rope[:1]), dim=-1)
            .to(torch.bfloat16)
            .view(1, 1, 1, nope_dim + rope_dim)
        )
        slots.fill_(slot)
        query = torch.randn(1, heads, nope_dim, device=device)
        ql_nope.copy_(torch.clamp(torch.round(query / q_descale_value), -128, 127).to(torch.int8))
        q_pe.copy_(torch.randn(1, heads, rope_dim, device=device).to(torch.bfloat16))
        cache_seqlens.fill_(seq_len)
        schedule.copy_(adapter.build_metadata(cache_seqlens, cu_seqlens_q))

    fill(200, 7, 0)
    first = step().clone()

    side_stream = torch.npu.Stream()
    side_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side_stream):
        for _ in range(3):
            step()
    torch.npu.current_stream().wait_stream(side_stream)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = step()

    fill(150, 100, 1)
    graph.replay()
    torch.npu.synchronize()
    replayed = replayed.clone()

    refreshed = step()
    torch.npu.synchronize()
    assert not torch.allclose(first.float(), refreshed.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(replayed.float(), refreshed.float(), atol=1e-2, rtol=1e-2)
