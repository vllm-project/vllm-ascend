# SPDX-License-Identifier: Apache-2.0
"""Single-card A2/A3 INT8 C8 end-to-end operator test for Qwen4Exp QSA."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

enable_custom_op()

from vllm.v1.kv_cache_layout import KVCacheLayout  # noqa: E402

from vllm_ascend.models.qwen4_exp.c8_formats import (  # noqa: E402
    INT8_C8_SCALE_MIN,
    QSAInt8C8Spec,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
)
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexer  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa import (  # noqa: E402
    qsa_compress_groups_with_ratio,
    qsa_store_key_position_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import try_qsa_indexer_prepare  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_rows import store_qsa_c8_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views  # noqa: E402

_PROFILE = get_current_hardware_profile()
_SUPPORTS_INT8_C8 = _PROFILE.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION)
_SUPPORTS_FP8 = _PROFILE.supports(HardwareCapability.FP8_ATTENTION)

pytestmark = pytest.mark.skipif(
    not (_SUPPORTS_INT8_C8 or _SUPPORTS_FP8),
    reason="Requires Ascend A2/A3 INT8 or A5 FP8 sparse attention hardware support",
)
_REQUIRES_INT8_C8 = pytest.mark.skipif(
    not _SUPPORTS_INT8_C8,
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)
_REQUIRES_FP8 = pytest.mark.skipif(
    not _SUPPORTS_FP8,
    reason="Requires Ascend A5 FP8 sparse attention hardware support",
)


def _dense_ref(query, kc, vc, ks, table, lengths, v_scale):
    group_size = query.shape[1] // kc.shape[2]
    cq, sq = quantize_qsa_rows(query.cpu())
    q = cq.float() * sq.unsqueeze(-1)
    kc_c, vc_c, ks_c = kc.cpu(), vc.cpu(), ks.squeeze(-1).cpu().transpose(1, 2)
    out = torch.zeros_like(q)
    for row, length in enumerate(lengths):
        tok = torch.arange(length)
        page = table[row, tok // 128].long().cpu()
        keys = (kc_c[page, tok % 128].float() * ks_c[page, tok % 128].unsqueeze(-1)).repeat_interleave(group_size, 1)
        vals = (vc_c[page, tok % 128].float() * v_scale.cpu()).repeat_interleave(group_size, 1)
        score = torch.einsum("hd,shd->hs", q[row], keys) / query.shape[-1] ** 0.5
        exp = (score - score.amax(-1, keepdim=True)).exp()
        out[row] = torch.einsum("hs,shd->hd", (exp * 127).round() / 127, vals) / exp.sum(-1, keepdim=True)
    return out


@_REQUIRES_INT8_C8
@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@torch.inference_mode()
def test_qwen4_exp_c8_end_to_end(layout: str) -> None:
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, heads, dim = 2, 2, 256
    hnd = layout == "LBHNC"

    # 1. Query quantization and QLI preparation operators
    query = torch.randn(rows, 16, dim, dtype=torch.bfloat16, device="npu")
    q_codes, q_scales = quantize_qsa_query(query)
    _, exp_qs = quantize_qsa_rows(query)
    # The NPU quotient itself can miss a tie. Check codes using CPU FP32 division.
    exp_qc = (query.cpu().float() / q_scales.cpu().unsqueeze(-1)).round().to(torch.int8)
    torch.testing.assert_close(q_codes.cpu(), exp_qc.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(q_scales.cpu(), exp_qs.cpu(), rtol=0, atol=0)

    qli_q = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    qli_codes, _, _ = prepare_qli_query(qli_q)
    assert qli_codes.shape == (rows, 4, 128)

    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
    reqs = torch.arange(rows, dtype=torch.int32, device="npu")
    init_lens = [131, 137]
    lengths = torch.tensor(init_lens, dtype=torch.int32, device="npu")
    positions = lengths - 1
    cu_q, vis, row_table = prepare_qli_metadata_inputs(table, reqs, positions, lengths, compress_ratio=4)
    assert cu_q.cpu().tolist() == [0, 1, 2] and vis.cpu().tolist() == [32, 34] and torch.equal(row_table, table)

    # 2. Strided-slot INT8 KV and indexer paged cache writes
    spec = QSAInt8C8Spec(block_size=128, num_kv_heads=heads, head_size=dim, head_size_v=dim, dtype=torch.int8)
    pitch = 128 * heads * (2 * dim + 4)
    shapes, dtypes = AscendQSABackend.get_runtime_shapes_and_dtypes(
        spec,
        num_blocks=4,
        layout=KVCacheLayout[layout],
    )
    kc, vc, ks = create_cache_component_views(
        torch.zeros(4 * pitch, dtype=torch.uint8, device="npu"),
        shapes,
        dtypes,
        block_stride=pitch,
    )
    v_scale = torch.rand(heads, dim, device="npu") * 0.01 + 0.01
    k_in = torch.randn(512, heads, dim, dtype=torch.bfloat16, device="npu")
    v_in = torch.randn_like(k_in)
    # Half of each BF16 peak lies near 63.5 after division by its FP32 scale.
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    keys = torch.zeros(128, heads, dim, dtype=torch.bfloat16, device="cpu")
    keys[:, 0, :3] = torch.stack((peak, peak / 2, -peak / 2), dim=1)
    keys[1:, 1, :5] = torch.tensor([127, 0.5, 1.5, -0.5, -1.5], device="cpu")
    k_in[128:256] = keys.npu()
    kv_slots = torch.arange(512, device="npu")
    for parity in (0, 1):
        store_qsa_c8_kv_rows(kc, vc, ks, kv_slots[parity::2], k_in[parity::2], v_in[parity::2], v_scale)

    kc_tok = kc.transpose(1, 2) if hnd else kc
    scale = ks[1].cpu().transpose(0, 1)
    expected = (keys.float() / scale).round().to(torch.int8)
    torch.testing.assert_close(kc_tok[1].cpu(), expected, rtol=0, atol=0)

    idx_cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    idx_in = keys[:, :1, :128].contiguous()
    idx_expected, _ = quantize_qsa_rows(idx_in)
    idx_in = idx_in.npu()
    idx_slots = torch.arange(128, device="npu")
    for parity in (0, 1):
        store_qsa_c8_rows(idx_cache, idx_slots[parity::2], idx_in[parity::2])

    idx_codes, _ = qsa_int8_c8_indexer_cache_views(idx_cache)
    torch.testing.assert_close(idx_codes.cpu().view_as(idx_expected), idx_expected, rtol=0, atol=0)

    # 3. End-to-end QLI top-k selection, INT8 GBSA attention, and Union BF16 page restore
    meta = SimpleNamespace(
        num_actual_tokens=rows,
        num_prefills=0,
        decode_query_len=1,
        max_query_len=1,
        block_table=table,
        slot_mapping=torch.arange(rows, device="npu"),
        token_to_req=reqs,
        logical_positions=positions,
        seq_lens=lengths,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
    )
    compact = qsa_select_paged_tokens_lightning_v2(qli_q, idx_cache, meta, 2048, 4)[:, :515]
    torch.testing.assert_close(compact[0, :32].cpu().sort().values, torch.arange(32, dtype=torch.int32))

    out = qsa_int8_c8_attention(
        query,
        kc,
        vc,
        compact,
        table,
        reqs,
        positions,
        lengths,
        torch.empty_like(query),
        v_scale,
        torch.tensor([127.0], device="npu"),
        key_scales=ks,
    )
    vc_tok = vc.transpose(1, 2) if hnd else vc
    torch.testing.assert_close(
        out.float().cpu(), _dense_ref(query, kc_tok, vc_tok, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )

    part_k, _ = materialize_prepared_pages(
        (kc, vc, ks),
        (k_in[:2], v_in[:2]),
        torch.tensor([3, 1], device="npu"),
        torch.tensor([128, -1], dtype=torch.int32, device="npu"),
        v_scale=v_scale,
    )
    part_k_tok = part_k.transpose(1, 2) if hnd else part_k
    exp_k0 = (kc_tok[3].float() * ks[3, :, :, 0].transpose(0, 1).unsqueeze(-1)).bfloat16()
    torch.testing.assert_close(part_k_tok[0], exp_k0, rtol=0, atol=0)
    torch.testing.assert_close(part_k_tok[1, 0], k_in[0], rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("heads,dim", [(16, 256), (4, 128)])
def test_c8_query_rounding_at_half_steps(heads: int, dim: int) -> None:
    init_device_properties_triton()
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    # One extra token covers BF16 extremes, the scale floor and zero rows.
    query = torch.zeros(128 // heads + 1, heads, dim, dtype=torch.bfloat16, device="cpu")
    query[:-1].view(128, dim)[:, :3] = torch.stack((peak, peak / 2, -peak / 2), dim=1)
    limit = torch.finfo(torch.bfloat16).max
    query[-1, 0, :4] = torch.tensor([limit, -limit, limit / 2, -limit / 2], device="cpu")
    query[-1, 1, :4] = INT8_C8_SCALE_MIN * torch.tensor([0.5, -0.5, 1.5, -1.5], device="cpu")

    # Use the device encoding scale. Recomputing amax / 127 on CPU can
    # shift a tie by one ULP, and the indexer only returns a packed FP16 scale.
    query_npu = query.npu()
    actual, scale = quantize_qsa_query(query_npu)
    if dim == 128:
        actual, _, _ = prepare_qli_query(query_npu)
    expected = (query.float() / scale.cpu().unsqueeze(-1)).round().to(torch.int8)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_c8_fused_indexer_matches_standalone_store() -> None:
    init_device_properties_triton()
    generator = torch.Generator(device="cpu").manual_seed(817)
    groups, ratio = 1024, 4
    tokens = groups * ratio
    raw = torch.randn(tokens, 1, 128, generator=generator, device="cpu").bfloat16().npu()
    pos = torch.arange(tokens, dtype=torch.int32, device="npu")
    angles = torch.randn(tokens, 32, generator=generator, device="cpu")
    rotary = torch.cat([angles.cos(), angles.sin()], dim=1).bfloat16().npu()
    bf16 = torch.zeros(groups // 32, 32, 1, 128, dtype=torch.bfloat16, device="npu")
    fused = torch.zeros(groups // 32, 32, 1, 132, dtype=torch.int8, device="npu")
    for cache in (bf16, fused):
        qsa_compress_groups_with_ratio(
            raw,
            pos[:, None, None].expand(-1, 1, 3).contiguous(),
            raw[:ratio].view(1, ratio, 1, 128),
            torch.zeros(1, 1, dtype=torch.int32, device="npu"),
            torch.zeros_like(pos),
            torch.tensor([0, tokens], dtype=torch.int32, device="npu"),
            pos,
            torch.where(pos % ratio == ratio - 1, pos // ratio, -1),
            ratio,
            norm_weight=torch.ones(128, dtype=torch.bfloat16, device="npu"),
            rotary_cache=rotary,
            compressed_cache=cache,
        )
    standalone = torch.zeros_like(fused)
    store_qsa_c8_rows(standalone, torch.arange(groups, device="npu"), bf16.view(groups, 1, 128))
    torch.testing.assert_close(fused.cpu(), standalone.cpu(), rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("niq", [2, 4])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("sliced_proj", [False, True])
def test_qsa_c8_indexer_prepare_matches_unfused_chain(niq: int, tiled: bool, sliced_proj: bool) -> None:
    """Verify try_qsa_indexer_prepare matches unfused Indexer QLI query prep, 4:1 compression, and ring-tail commit."""
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope  # noqa: F401

    init_device_properties_triton()
    nq, nkv = 8, 2
    gen = torch.Generator(device="cpu").manual_seed(3026 + niq * 11 + 37 * int(tiled) + 5 * int(sliced_proj))
    hdim, idim, rdim, ratio, state_sz = 256, 128, 64, 4, 6
    q_sz, kv_sz = nq * hdim, nkv * hdim
    req_starts = [0, 189, 293] if tiled else [0, 9, 15]
    live_rows, total_rows = (293, 297) if tiled else (15, 17)
    r0_len, r1_len = req_starts[1], req_starts[2] - req_starts[1]

    proj = torch.randn(total_rows, 2 * q_sz + 2 * kv_sz + (niq + 1) * idim, generator=gen, dtype=torch.bfloat16).npu()
    pos = torch.randint(0, 512, (3, total_rows), generator=gen, dtype=torch.int64).npu()
    if tiled:
        pos[:, :r0_len] = torch.arange(2, 2 + r0_len, dtype=torch.int64, device="npu").unsqueeze(0).expand(3, -1)
    ang = torch.randn(512, 32, generator=gen)
    cos_sin = torch.cat([ang.cos(), ang.sin()], dim=-1).bfloat16().npu()
    q_w, k_w = [(torch.randn(hdim, generator=gen, dtype=torch.bfloat16) * 0.1).npu() for _ in range(2)]
    iq_w, ik_w = [(torch.randn(idim, generator=gen, dtype=torch.bfloat16) * 0.1).npu() for _ in range(2)]

    lpos_cpu = [*range(2, 2 + r0_len), *range(0, r1_len)]
    logical_pos = torch.tensor(lpos_cpu, dtype=torch.int64, device="npu")
    token_to_req = torch.tensor([0] * r0_len + [1] * r1_len, dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(req_starts, dtype=torch.int32, device="npu")
    state_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    raw_slots = torch.tensor(
        [*(p % state_sz for p in range(2, 2 + r0_len)), *(state_sz + (p % state_sz) for p in range(0, r1_len))],
        dtype=torch.int64,
        device="npu",
    )
    comp_slots_list, k_work_list, next_c = [], [], 0
    for r, (s, e) in enumerate(zip(req_starts[:-1], req_starts[1:])):
        w = 0
        for tok in range(s, e):
            if (lpos_cpu[tok] + 1) % ratio == 0:
                comp_slots_list.append(next_c)
                k_work_list.append([r, w])
                next_c, w = next_c + 1, w + 1
            else:
                comp_slots_list.append(-1)
        if w == 0:
            k_work_list.append([r, 0])
    compressed_slots = torch.tensor(comp_slots_list, dtype=torch.int64, device="npu")
    k_work_meta = torch.tensor(k_work_list, dtype=torch.int32, device="npu")

    raw_ref = torch.randn(2, state_sz, 1, idim, generator=gen, dtype=torch.bfloat16).npu()
    rope_ref = torch.randint(0, 64, (2, state_sz, 1, 3), generator=gen, dtype=torch.int64).npu()
    raw_act, rope_act = raw_ref.clone(), rope_ref.clone()
    comp_ref = torch.zeros(max((next_c + 31) // 32, 2), 32, 1, 132, dtype=torch.int8, device="npu")
    comp_act = torch.zeros_like(comp_ref)

    gate_ref = torch.empty(total_rows, q_sz, dtype=torch.bfloat16, device="npu")
    _, _, iq_ref, ik_ref, _ = torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        projection=proj,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        cos_sin=cos_sin,
        positions=pos,
        gate_output=gate_ref,
        num_q_heads=nq,
        num_kv_heads=nkv,
        head_size=hdim,
        index_num_q_heads=niq,
        index_head_size=idim,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=rdim,
        planar_kv=True,
    )
    pos_rows = pos[:, :live_rows].transpose(0, 1).unsqueeze(1).contiguous()
    qsa_compress_groups_with_ratio(
        ik_ref[:live_rows],
        pos_rows,
        raw_ref,
        state_table,
        token_to_req,
        query_start_loc,
        logical_pos,
        compressed_slots,
        ratio,
        rope_ref,
        norm_weight=ik_w,
        rotary_cache=cos_sin,
        compressed_cache=comp_ref,
        norm_eps=1e-6,
    )
    tail = torch.tensor(
        [t for s, e in zip(req_starts[:-1], req_starts[1:]) for t in range(max(s, e - state_sz), e)],
        dtype=torch.int64,
        device="npu",
    )
    qsa_store_key_position_rows(raw_ref, rope_ref, raw_slots[tail], ik_ref[:live_rows][tail], pos_rows[tail])
    qli_ref = prepare_qli_query(iq_ref[:live_rows])

    main_w = 2 * q_sz + 2 * kv_sz
    idx_slice = proj[:, main_w:]
    index_qk_in = idx_slice if sliced_proj else idx_slice.contiguous()
    prepared = try_qsa_indexer_prepare(
        index_qk_in,
        positions=pos,
        cos_sin=cos_sin,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        compressor_state_cache=raw_act,
        rope_position_cache=rope_act,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=query_start_loc,
        logical_positions=logical_pos,
        compressed_slots=compressed_slots,
        k_work_metadata=k_work_meta,
        compressed_cache=comp_act,
        num_live_tokens=live_rows,
        index_num_q_heads=niq,
        index_head_size=idim,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        rope_dim=rdim,
        fuse_qli_query=True,
    )
    assert prepared is not None
    ok, qli_act = prepared
    assert ok and qli_act is not None and all(torch.equal(a, b) for a, b in zip(qli_act, qli_ref))
    assert torch.equal(raw_act, raw_ref) and torch.equal(rope_act, rope_ref)
    comp_k_act, comp_s_act = qsa_int8_c8_indexer_cache_views(comp_act)
    comp_k_ref, comp_s_ref = qsa_int8_c8_indexer_cache_views(comp_ref)
    torch.testing.assert_close(comp_s_act, comp_s_ref, rtol=1e-6, atol=1e-7)
    assert int((comp_k_act.int() - comp_k_ref.int()).abs().max().item()) <= 1
    assert torch.equal(comp_k_act.flatten(0, 1)[next_c:], comp_k_ref.flatten(0, 1)[next_c:])
    assert torch.equal(comp_s_act.flatten(0, 1)[next_c:], comp_s_ref.flatten(0, 1)[next_c:])


def test_qsa_indexer_prepare_topk_preserves_project_qk_fallback() -> None:
    """Verify prepare_topk delegates to self.project_qk on minimal __new__ stubs without rotary_emb."""
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAIndexerFormat

    hidden = torch.zeros((4, 64), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)
    out = torch.zeros((3, 8), dtype=torch.int32)
    meta = SimpleNamespace(num_actual_tokens=3, pcp_context=None, qsa_dcp_batches=None)

    for with_c8_format in (False, True):
        calls: list[str] = []
        idx = AscendQSAIndexer.__new__(AscendQSAIndexer)
        torch.nn.Module.__init__(idx)
        idx.skip_topk = True
        if with_c8_format:
            idx.qsa_indexer_format = QSAIndexerFormat.INT8_DYNAMIC
        idx._metadata = lambda: (meta, meta)  # type: ignore[method-assign]

        def _fail_proj(_x: torch.Tensor) -> tuple[torch.Tensor, None]:
            raise AssertionError("index_qk_proj must not bypass project_qk")

        def _project_qk(
            x: torch.Tensor, _p: torch.Tensor, _calls: list[str] = calls
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _calls.append(f"project_qk:{x.shape[0]}")
            return x[:, :16], x[:, 16:32]

        idx.index_qk_proj = _fail_proj  # type: ignore[assignment]
        idx.project_qk = _project_qk  # type: ignore[method-assign]
        idx._update_and_compress = lambda *a, _c=calls, **kw: _c.append("update")  # type: ignore[method-assign]

        ret, dcp = idx.prepare_topk(hidden, pos, out)
        assert ret is out and dcp is None and calls == ["project_qk:3", "update"]
        assert not hasattr(idx, "rotary_emb") and not hasattr(idx, "compressed_key_cache")


@torch.inference_mode()
def test_qsa_indexer_prepare_rejects_non_contiguous_or_non_bf16_weights() -> None:
    """Verify non-contiguous or non-BF16 Indexer RMSNorm weights fall back without mutating caches."""
    init_device_properties_triton()
    rows, niq, idim, rdim, ratio, state_sz = 4, 4, 128, 64, 4, 6
    qk = torch.ones((rows, (niq + 1) * idim), dtype=torch.bfloat16, device="npu")
    pos = torch.arange(rows, dtype=torch.int64, device="npu")
    cos_sin = torch.ones((32, rdim), dtype=torch.bfloat16, device="npu")
    iq_w = torch.zeros(idim, dtype=torch.bfloat16, device="npu")
    ik_w = torch.zeros(idim, dtype=torch.bfloat16, device="npu")
    strided_w = torch.zeros(2 * idim, dtype=torch.bfloat16, device="npu")[::2]
    raw_cache = torch.zeros((1, state_sz, 1, idim), dtype=torch.bfloat16, device="npu")
    rope_cache = torch.zeros((1, state_sz, 1, 3), dtype=torch.int64, device="npu")
    state_table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    raw_slots = torch.arange(rows, dtype=torch.int64, device="npu")
    qstart = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    lpos = torch.arange(rows, dtype=torch.int64, device="npu")
    cslots = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu")
    kwork = torch.tensor([[0, 0]], dtype=torch.int32, device="npu")
    comp_cache = torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu")

    for bad_qw, bad_kw in ((strided_w, ik_w), (iq_w, strided_w), (iq_w.float(), ik_w), (iq_w, ik_w.float())):
        res = try_qsa_indexer_prepare(
            qk,
            positions=pos,
            cos_sin=cos_sin,
            index_q_weight=bad_qw,
            index_k_weight=bad_kw,
            compressor_state_cache=raw_cache,
            rope_position_cache=rope_cache,
            compressor_state_table=state_table,
            raw_slots=raw_slots,
            query_start_loc=qstart,
            logical_positions=lpos,
            compressed_slots=cslots,
            k_work_metadata=kwork,
            compressed_cache=comp_cache,
            num_live_tokens=rows,
            index_num_q_heads=niq,
            index_head_size=idim,
            index_q_eps=1e-6,
            index_k_eps=1e-6,
            rope_dim=rdim,
        )
        assert res is None
        assert all(torch.count_nonzero(t).item() == 0 for t in (raw_cache, rope_cache, comp_cache))


@torch.inference_mode()
@pytest.mark.parametrize("fp8_mode", [False, True])
def test_qsa_indexer_prepare_rejects_padded_compressed_token_stride(fp8_mode: bool) -> None:
    """Verify padded intra-page token strides (e.g. [P, 32, 1, 160][..., :128]) fall back without touching padding."""
    init_device_properties_triton()
    rows, niq, idim, rdim, state_sz = 8, 4, 128, 64, 6
    qk = torch.ones((rows, (niq + 1) * idim), dtype=torch.bfloat16, device="npu")
    pos = torch.arange(rows, dtype=torch.int64, device="npu")
    cos_sin = torch.ones((32, rdim), dtype=torch.bfloat16, device="npu")
    iq_w = torch.zeros(idim, dtype=torch.bfloat16, device="npu")
    ik_w = torch.zeros(idim, dtype=torch.bfloat16, device="npu")
    raw_cache = torch.zeros((1, state_sz, 1, idim), dtype=torch.bfloat16, device="npu")
    rope_cache = torch.zeros((1, state_sz, 1, 3), dtype=torch.int64, device="npu")
    state_table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    raw_slots = torch.arange(rows, dtype=torch.int64, device="npu")
    qstart = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    lpos = torch.arange(rows, dtype=torch.int64, device="npu")
    cslots = torch.tensor([-1, -1, -1, 0, -1, -1, -1, 1], dtype=torch.int64, device="npu")
    kwork = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32, device="npu")

    comp_w = idim if fp8_mode else idim + 4
    backing = torch.full((2, 32, 1, 160), 0x5A, dtype=torch.uint8, device="npu")
    comp_sliced = (
        backing[..., :comp_w].view(torch.float8_e4m3fn)
        if fp8_mode
        else backing[..., :comp_w].view(torch.int8)
    )
    fp8_scales = torch.zeros((2, 32, 1), dtype=torch.float32, device="npu") if fp8_mode else None

    res = try_qsa_indexer_prepare(
        qk,
        positions=pos,
        cos_sin=cos_sin,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        compressor_state_cache=raw_cache,
        rope_position_cache=rope_cache,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=qstart,
        logical_positions=lpos,
        compressed_slots=cslots,
        k_work_metadata=kwork,
        compressed_cache=comp_sliced,
        num_live_tokens=rows,
        index_num_q_heads=niq,
        index_head_size=idim,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        rope_dim=rdim,
        fp8_scale_cache=fp8_scales,
    )
    assert res is None
    assert torch.all(backing == 0x5A).item()
    assert torch.count_nonzero(raw_cache).item() == 0 and torch.count_nonzero(rope_cache).item() == 0
    if fp8_scales is not None:
        assert torch.count_nonzero(fp8_scales).item() == 0
        if _SUPPORTS_FP8:
            from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import (
                try_qsa_compress_groups_norm_rope_store,
            )

            pos_rows = pos[:, None, None].expand(-1, 1, 3).contiguous()
            raw_k = qk[:, niq * idim :].unsqueeze(1).contiguous()
            dense_ref = torch.zeros((2, 32, 1, idim), dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
            scales_ref = torch.zeros_like(fp8_scales)
            assert try_qsa_compress_groups_norm_rope_store(
                raw_k,
                pos_rows,
                raw_cache.clone(),
                state_table,
                torch.zeros(rows, dtype=torch.int32, device="npu"),
                qstart,
                lpos,
                cslots,
                4,
                rope_cache.clone(),
                ik_w,
                cos_sin,
                dense_ref,
                1e-6,
                compressed_scale_cache=scales_ref,
            )
            assert try_qsa_compress_groups_norm_rope_store(
                raw_k,
                pos_rows,
                raw_cache,
                state_table,
                torch.zeros(rows, dtype=torch.int32, device="npu"),
                qstart,
                lpos,
                cslots,
                4,
                rope_cache,
                ik_w,
                cos_sin,
                comp_sliced,
                1e-6,
                compressed_scale_cache=fp8_scales,
            )
            assert torch.equal(backing[0, :2, :, :idim], dense_ref[0, :2].view(torch.uint8))
            assert torch.equal(fp8_scales[0, :2], scales_ref[0, :2])
            assert torch.all(backing[0, 2:] == 0x5A).item()
            assert torch.all(backing[1] == 0x5A).item()
            assert torch.all(backing[..., idim:] == 0x5A).item()


@_REQUIRES_FP8
@pytest.mark.parametrize(
    ("n", "h"), [(1, 0), (2, 1), (3, 3), (9, 2), (52, 124), (1274, 129792), (6650, 123136), (8186, 0)]
)
@torch.inference_mode()
def test_mxfp8_indexer_prepare_and_state_commit(n: int, h: int) -> None:
    """Verify A5 FP8 Indexer QLI query prep, 4:1 K compression, and inline COMMIT_STATE ring commits."""
    from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_store_key_position_rows, quantize_qsa_indexer_rows
    from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import try_qsa_compress_groups_norm_rope_store

    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope  # noqa: F401

    init_device_properties_triton()
    num_q_heads, num_kv_heads, idx_q_heads = 16, 2, 4
    gen = torch.Generator(device="cpu").manual_seed(2026 + num_q_heads * 13 + idx_q_heads * 7)
    head_dim, idx_dim, rope_dim, ratio = 256, 128, 64, 4
    q_size, kv_size = num_q_heads * head_dim, num_kv_heads * head_dim
    req_starts = [0, n, n + 6]
    live_rows, total_rows = n + 6, n + 8
    main_w = 2 * q_size + 2 * kv_size
    width = main_w + idx_q_heads * idx_dim + idx_dim

    projection = torch.randn(total_rows, width, generator=gen, dtype=torch.bfloat16).npu()
    positions = torch.randint(0, 128, (3, total_rows), generator=gen, dtype=torch.int64).npu()
    angles = torch.randn(256, 32, generator=gen)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).bfloat16().npu()
    q_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    k_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    iq_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    ik_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()

    logical_pos = torch.tensor([*range(h, h + n), *range(0, 6)], dtype=torch.int64, device="npu")
    token_to_req = torch.tensor([0] * n + [1] * 6, dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(req_starts, dtype=torch.int32, device="npu")
    state_size = 6
    state_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    raw_slots = torch.tensor(
        [*(p % state_size for p in range(h, h + n)), *(state_size + (p % state_size) for p in range(0, 6))],
        dtype=torch.int64,
        device="npu",
    )
    comp_slots_list = []
    k_work_list = []
    next_cslot = 0
    for r, (s, e) in enumerate(zip(req_starts[:-1], req_starts[1:])):
        w_idx = 0
        for tok in range(s, e):
            lp = h + tok if r == 0 else tok - n
            if (lp + 1) % ratio == 0:
                comp_slots_list.append(next_cslot)
                k_work_list.append([r, w_idx])
                next_cslot += 1
                w_idx += 1
            else:
                comp_slots_list.append(-1)
        if w_idx == 0:
            k_work_list.append([r, 0])
    compressed_slots = torch.tensor(comp_slots_list, dtype=torch.int64, device="npu")
    k_work_metadata = torch.tensor(k_work_list, dtype=torch.int32, device="npu")

    init_raw = torch.randn(2, state_size, 1, idx_dim, generator=gen, dtype=torch.bfloat16).npu()
    init_rope = torch.randint(0, 64, (2, state_size, 1, 3), generator=gen, dtype=torch.int64).npu()
    raw_ref, raw_act = init_raw.clone(), init_raw.clone()
    rope_ref, rope_act = init_rope.clone(), init_rope.clone()
    comp_ref = torch.zeros(70, 32, 1, 128, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    comp_act = comp_ref.view(torch.uint8).clone().view(torch.float8_e4m3fn)
    scale_ref = torch.zeros(70, 32, 1, device="npu")
    scale_act = scale_ref.clone()

    gate_ref = torch.empty(total_rows, q_size, dtype=torch.bfloat16, device="npu")
    _, _, iq_ref, ik_ref, _ = torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        projection=projection,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        cos_sin=cos_sin,
        positions=positions,
        gate_output=gate_ref,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=rope_dim,
        planar_kv=True,
    )
    pos_rows = positions[:, :live_rows].transpose(0, 1).unsqueeze(1).contiguous()
    assert try_qsa_compress_groups_norm_rope_store(
        ik_ref[:live_rows],
        pos_rows,
        raw_ref,
        state_table,
        token_to_req,
        query_start_loc,
        logical_pos,
        compressed_slots,
        ratio,
        rope_ref,
        ik_w,
        cos_sin,
        comp_ref,
        1e-6,
        compressed_scale_cache=scale_ref,
    )
    tail_rows = [tok for s, e in zip(req_starts[:-1], req_starts[1:]) for tok in range(max(s, e - state_size), e)]
    tail_idx = torch.tensor(tail_rows, dtype=torch.int64, device="npu")
    qsa_store_key_position_rows(
        raw_ref,
        rope_ref,
        raw_slots.index_select(0, tail_idx),
        ik_ref[:live_rows].index_select(0, tail_idx),
        pos_rows.index_select(0, tail_idx),
    )
    qc, qs = quantize_qsa_indexer_rows(iq_ref[:live_rows])

    raw_state, rope_state = init_raw.clone(), init_rope.clone()
    comp_state = torch.zeros_like(comp_ref.view(torch.uint8)).view(torch.float8_e4m3fn)
    scale_state = torch.zeros_like(scale_ref)
    assert try_qsa_compress_groups_norm_rope_store(
        ik_ref[:live_rows],
        pos_rows,
        raw_state,
        state_table,
        token_to_req,
        query_start_loc,
        logical_pos,
        compressed_slots,
        ratio,
        rope_state,
        ik_w,
        cos_sin,
        comp_state,
        1e-6,
        compressed_scale_cache=scale_state,
        raw_slots=raw_slots,
    )
    assert torch.equal(raw_state, raw_ref)
    assert torch.equal(rope_state, rope_ref)
    assert torch.equal(comp_state.view(torch.uint8), comp_ref.view(torch.uint8))
    assert torch.equal(scale_state, scale_ref)

    idx_res = try_qsa_indexer_prepare(
        projection[:, main_w:],
        positions=positions,
        cos_sin=cos_sin,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        compressor_state_cache=raw_act,
        rope_position_cache=rope_act,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=query_start_loc,
        logical_positions=logical_pos,
        compressed_slots=compressed_slots,
        k_work_metadata=k_work_metadata,
        compressed_cache=comp_act,
        num_live_tokens=live_rows,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        rope_dim=rope_dim,
        fuse_qli_query=True,
        fp8_scale_cache=scale_act,
    )
    assert idx_res is not None
    _, qli_act = idx_res
    assert qli_act is not None
    assert torch.equal(comp_act.view(torch.uint8), comp_ref.view(torch.uint8))
    assert torch.equal(scale_act, scale_ref)
    assert torch.equal(raw_act, raw_ref)
    assert torch.equal(rope_act, rope_ref)
    assert torch.equal(qli_act[0].view(torch.uint8), qc.view(torch.uint8))
    assert torch.equal(qli_act[1], qs.squeeze(-1))
