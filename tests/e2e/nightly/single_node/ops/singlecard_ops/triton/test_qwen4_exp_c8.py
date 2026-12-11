# SPDX-License-Identifier: Apache-2.0
"""Single-card A2/A3 INT8 C8 operator tests for Qwen4Exp QSA."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

enable_custom_op()

from vllm_ascend.models.qwen4_exp.c8_formats import (  # noqa: E402
    quantize_qsa_rows,
    quantize_qsa_values,
)
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.c8 import (  # noqa: E402
    prepare_qli_metadata_inputs,
    prepare_qli_query,
    qli_padded_query_heads,
    store_qsa_c8_kv_rows,
    store_qsa_c8_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)


@pytest.fixture(scope="module", autouse=True)
def _initialize_triton():
    init_device_properties_triton()


@torch.inference_mode()
def test_c8_store_rounding_strides_and_invalid_slots():
    torch.manual_seed(1)
    backing = torch.full((4, 2, 128, 1, 256), 19, dtype=torch.int8, device="npu")
    k_cache, v_cache = backing[:, 0], backing[:, 1]
    k_scales = torch.full((4, 1, 128, 1), 0.25, dtype=torch.float32, device="npu")
    v_scale = torch.rand(1, 256, device="npu") * 0.1 + 0.01
    k_rows = torch.randn(6, 1, 256, dtype=torch.bfloat16, device="npu")
    v_rows = torch.randn(6, 1, 256, dtype=torch.bfloat16, device="npu") * 100
    k_rows[0, 0, :4] = torch.tensor([127.0, -127.0, 0.5, 1.5], dtype=torch.bfloat16, device="npu")
    v_scale[0, :4] = 1.0
    v_rows[0, 0, :4] = torch.tensor([0.5, 1.5, 2.5, -3.5], dtype=torch.bfloat16, device="npu")
    store_qsa_c8_kv_rows(
        k_cache, v_cache, k_scales, torch.tensor([0, 128, -1, 512], device="npu"), k_rows[:4], v_rows[:4], v_scale
    )
    ref_k, ref_ks = quantize_qsa_rows(k_rows[:2])
    ref_v = quantize_qsa_values(v_rows[:2], v_scale)
    for row, (page, off) in enumerate(((0, 0), (1, 0))):
        torch.testing.assert_close(k_cache[page, off].cpu(), ref_k[row].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(v_cache[page, off].cpu(), ref_v[row].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(k_scales[page, :, off, 0].cpu(), ref_ks[row].cpu())
    assert (k_cache[2].cpu() == 19).all()

    fused = torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu")
    unfused = torch.zeros_like(fused)
    idx_row = torch.randn(1, 1, 128, dtype=torch.bfloat16, device="npu")
    raw_k = idx_row.repeat(4, 1, 1)
    raw_pos, ring_k = (
        torch.zeros((4, 1, 3), dtype=torch.int64, device="npu"),
        torch.zeros((1, 768, 1, 128), dtype=torch.bfloat16, device="npu"),
    )
    ring_pos, norm_w = (
        torch.zeros((1, 768, 1, 3), dtype=torch.int64, device="npu"),
        torch.ones(128, dtype=torch.bfloat16, device="npu"),
    )
    rotary = torch.cat((torch.ones(8, 32), torch.zeros(8, 32)), dim=-1).to(dtype=torch.bfloat16, device="npu")
    args = (
        raw_k,
        raw_pos,
        ring_k,
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        torch.zeros(4, dtype=torch.int32, device="npu"),
        torch.tensor([0, 4], dtype=torch.int32, device="npu"),
        torch.arange(4, dtype=torch.int32, device="npu"),
        torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu"),
        4,
        ring_pos,
    )
    res = qsa_compress_groups_with_ratio(*args)
    assert res is not None
    pooled = res[0].float()
    normed = (pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0).bfloat16()
    store_qsa_c8_rows(unfused, args[7], normed)
    qsa_compress_groups_with_ratio(
        *args, norm_weight=norm_w, rotary_cache=rotary, compressed_cache=fused, norm_eps=1e-6
    )
    torch.testing.assert_close(fused.cpu(), unfused.cpu(), rtol=0, atol=0)


def _dense_ref(query, kc, vc, ks, table, lengths, v_scale):
    cq, sq = quantize_qsa_rows(query.cpu())
    q = cq.float() * sq.unsqueeze(-1)
    kc_c, vc_c, ks_c = kc.cpu(), vc.cpu(), ks.squeeze(-1).cpu().transpose(1, 2)
    out = torch.zeros_like(q)
    for row, length in enumerate(lengths):
        tok = torch.arange(length)
        page = table[row, tok // 128].long().cpu()
        keys = (kc_c[page, tok % 128].float() * ks_c[page, tok % 128].unsqueeze(-1)).repeat_interleave(4, 1)
        vals = (vc_c[page, tok % 128].float() * v_scale.cpu()).repeat_interleave(4, 1)
        score = torch.einsum("hd,shd->hs", q[row], keys) / query.shape[-1] ** 0.5
        exp = (score - score.amax(-1, keepdim=True)).exp()
        out[row] = torch.einsum("hs,shd->hd", (exp * 127).round() / 127, vals) / exp.sum(-1, keepdim=True)
    return out


@torch.inference_mode()
def test_c8_attention_eager_and_graph_replay():
    torch.manual_seed(2)
    rows, dim = 4, 256
    query = torch.randn(rows, 4, dim, dtype=torch.bfloat16, device="npu")
    backing = torch.zeros(4, 2, 128, 1, dim, dtype=torch.int8, device="npu")
    kc, vc = backing[:, 0], backing[:, 1]
    ks = torch.empty(4, 1, 128, 1, dtype=torch.float32, device="npu")
    v_scale, p_scale = torch.rand(1, dim, device="npu") * 0.01 + 0.01, torch.tensor([127.0], device="npu")
    store_qsa_c8_kv_rows(
        kc,
        vc,
        ks,
        torch.arange(512, device="npu"),
        torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu"),
        torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu"),
        v_scale,
    )

    reqs = torch.arange(rows, dtype=torch.int32, device="npu")
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")[reqs.long() % 2]
    init_lens = [131 + r for r in range(rows)]
    lengths = torch.tensor(init_lens, dtype=torch.int32, device="npu")
    positions = lengths - 1
    compact = torch.full((rows, 515), -1, dtype=torch.int32, device="npu")
    output = torch.empty_like(query)

    def fill_compact(lens: list[int]) -> None:
        compact.fill_(-1)
        for r, ln in enumerate(lens):
            c, t = ln // 4, ln % 4
            compact[r, :c] = torch.arange(c, dtype=torch.int32, device="npu")
            if t:
                compact[r, 512 : 512 + t] = torch.arange(c * 4, ln, dtype=torch.int32, device="npu")

    fill_compact(init_lens)
    run = lambda: qsa_int8_c8_attention(
        query, kc, vc, compact, table, reqs, positions, lengths, output, v_scale, p_scale, key_scales=ks
    )
    torch.testing.assert_close(
        run().float().cpu(), _dense_ref(query, kc, vc, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    query.mul_(0.75)
    replay_lens = [129 + r for r in range(rows)]
    lengths.copy_(torch.tensor(replay_lens, dtype=torch.int32, device="npu"))
    positions.copy_(lengths - 1)
    fill_compact(replay_lens)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.float().cpu(), _dense_ref(query, kc, vc, ks, table, replay_lens, v_scale), rtol=2e-2, atol=2e-2
    )


@torch.inference_mode()
def test_c8_qli_query_and_selection():
    query = torch.randn(2, 128, 4, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    codes, scales, weights = prepare_qli_query(query)
    ref_codes, ref_scales = quantize_qsa_rows(query)
    assert codes.shape == (2, qli_padded_query_heads(4), 128)
    torch.testing.assert_close(codes, ref_codes, rtol=0, atol=0)
    torch.testing.assert_close(weights, torch.full_like(ref_scales.half(), 1 / math.sqrt(128)))

    cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    store_qsa_c8_rows(
        cache, torch.arange(128, device="npu"), torch.randn(128, 1, 128, dtype=torch.bfloat16, device="npu")
    )
    meta = SimpleNamespace(
        num_actual_tokens=2,
        num_prefills=0,
        decode_query_len=1,
        max_query_len=1,
        block_table=torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu"),
        slot_mapping=torch.arange(2, device="npu"),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        logical_positions=torch.tensor([130, 136], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([131, 137], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
    )
    selected = qsa_select_paged_tokens_lightning_v2(query, cache, meta, 2048, 4).cpu()
    for row, groups in enumerate((32, 34)):
        torch.testing.assert_close(selected[row, :groups].sort().values, torch.arange(groups, dtype=torch.int32))

    mt = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32, device="npu")
    mr, mp, ml = (
        torch.tensor([0, -1, 1], dtype=torch.int32, device="npu"),
        torch.tensor([3, -1, 7], dtype=torch.int32, device="npu"),
        torch.tensor([8, 7], dtype=torch.int32, device="npu"),
    )
    for npu_out, cpu_out in zip(
        prepare_qli_metadata_inputs(mt, mr, mp, ml, 4),
        prepare_qli_metadata_inputs(mt.cpu(), mr.cpu(), mp.cpu(), ml.cpu(), 4),
    ):
        torch.testing.assert_close(npu_out.cpu(), cpu_out)


@torch.inference_mode()
def test_c8_union_page_materialization():
    gen = torch.Generator().manual_seed(19)
    backing = torch.randint(-128, 128, (4, 2, 128, 2, 256), generator=gen, dtype=torch.int8).npu()
    key, value = backing.unbind(1)
    ks = torch.rand(4, 2, 128, 1, generator=gen).mul_(0.1).npu()
    vs = torch.rand(2, 256, generator=gen).mul_(0.1).npu()
    cur_k, cur_v = torch.randn(4, 2, 2, 256, generator=gen, dtype=torch.bfloat16).npu().unbind(1)

    pages = torch.tensor([3, 1, 2], dtype=torch.int64, device="npu")
    dest = torch.tensor([128, 133, 259, -1], dtype=torch.int32, device="npu")
    part_k, part_v = materialize_prepared_pages(
        (key, value, ks),
        (cur_k, cur_v),
        pages,
        dest,
        v_scale=vs,
        restore_indices=torch.tensor([2, -1, 0], dtype=torch.int32, device="npu"),
    )

    ks3 = ks.squeeze(-1)
    deq_k = lambda p: (key[p].float() * ks3[p].transpose(0, 1).unsqueeze(-1)).bfloat16()
    deq_v = lambda p: (value[p].float() * vs).bfloat16()
    exp_k = torch.stack([deq_k(3), torch.zeros_like(part_k[0]), deq_k(2)])
    exp_v = torch.stack([deq_v(3), torch.zeros_like(part_v[0]), deq_v(2)])
    exp_k.flatten(0, 1)[dest[:3].long()] = cur_k[:3]
    exp_v.flatten(0, 1)[dest[:3].long()] = cur_v[:3]
    torch.testing.assert_close(part_k, exp_k, rtol=0, atol=0)
    torch.testing.assert_close(part_v, exp_v, rtol=0, atol=0)
