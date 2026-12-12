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

from vllm_ascend.models.qwen4_exp.c8_formats import quantize_qsa_rows, quantize_qsa_values  # noqa: E402
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.gbsa_int8_quantization import store_qsa_c8_kv_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.lightning_indexer_int8_quantization import (  # noqa: E402
    prepare_qli_query,
    qli_padded_query_heads,
    store_qsa_c8_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)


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
def test_qwen4_exp_c8_end_to_end():
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, dim = 2, 256

    # 1. Strided INT8 KV store + fused/unfused indexer C8 store
    backing = torch.zeros(4, 2, 128, 1, dim, dtype=torch.int8, device="npu")
    kc, vc = backing[:, 0], backing[:, 1]
    ks = torch.empty(4, 1, 128, 1, dtype=torch.float32, device="npu")
    v_scale, p_scale = torch.rand(1, dim, device="npu") * 0.01 + 0.01, torch.tensor([127.0], device="npu")
    k_in = torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu")
    v_in = torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu")
    store_qsa_c8_kv_rows(kc, vc, ks, torch.arange(512, device="npu"), k_in, v_in, v_scale)
    torch.testing.assert_close(kc[0, 0].cpu(), quantize_qsa_rows(k_in[:1])[0][0].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(vc[0, 0].cpu(), quantize_qsa_values(v_in[:1], v_scale)[0].cpu(), rtol=0, atol=0)

    fused, unfused = (
        torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu"),
        torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu"),
    )
    raw_k = torch.randn(1, 1, 128, dtype=torch.bfloat16, device="npu").repeat(4, 1, 1)
    cargs = (
        raw_k,
        torch.zeros((4, 1, 3), dtype=torch.int64, device="npu"),
        torch.zeros((1, 768, 1, 128), dtype=torch.bfloat16, device="npu"),
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        torch.zeros(4, dtype=torch.int32, device="npu"),
        torch.tensor([0, 4], dtype=torch.int32, device="npu"),
        torch.arange(4, dtype=torch.int32, device="npu"),
        torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu"),
        4,
        torch.zeros((1, 768, 1, 3), dtype=torch.int64, device="npu"),
    )
    pooled = qsa_compress_groups_with_ratio(*cargs)[0].float()  # type: ignore[index]
    store_qsa_c8_rows(
        unfused, cargs[7], (pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0).bfloat16()
    )
    rotary = torch.cat((torch.ones(8, 32), torch.zeros(8, 32)), dim=-1).to(dtype=torch.bfloat16, device="npu")
    qsa_compress_groups_with_ratio(
        *cargs,
        norm_weight=torch.ones(128, dtype=torch.bfloat16, device="npu"),
        rotary_cache=rotary,
        compressed_cache=fused,
        norm_eps=1e-6,
    )
    torch.testing.assert_close(fused.cpu(), unfused.cpu(), rtol=0, atol=0)

    # 2. 4-head QLI query prep & top-k selection
    qli_q = torch.randn(rows, 128, 4, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    codes, _, _ = prepare_qli_query(qli_q)
    assert codes.shape == (rows, qli_padded_query_heads(4), 128)
    idx_cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    store_qsa_c8_rows(
        idx_cache, torch.arange(128, device="npu"), torch.randn(128, 1, 128, dtype=torch.bfloat16, device="npu")
    )
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
    reqs = torch.arange(rows, dtype=torch.int32, device="npu")
    init_lens = [131, 137]
    lengths = torch.tensor(init_lens, dtype=torch.int32, device="npu")
    positions = lengths - 1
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

    # 3. INT8 GBSA attention (eager + NPUGraph replay)
    query, output = (
        torch.randn(rows, 4, dim, dtype=torch.bfloat16, device="npu"),
        torch.empty((rows, 4, dim), dtype=torch.bfloat16, device="npu"),
    )
    out = qsa_int8_c8_attention(
        query, kc, vc, compact, table, reqs, positions, lengths, output, v_scale, p_scale, key_scales=ks
    )
    torch.testing.assert_close(
        out.float().cpu(), _dense_ref(query, kc, vc, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        qsa_int8_c8_attention(
            query, kc, vc, compact, table, reqs, positions, lengths, output, v_scale, p_scale, key_scales=ks
        )
    query.mul_(0.75)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.float().cpu(), _dense_ref(query, kc, vc, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )

    # 4. Union BF16 page materialization (including skipped -1 restore page)
    cur_k, cur_v = k_in[:2], v_in[:2]
    dest = torch.tensor([128, 259, -1], dtype=torch.int32, device="npu")
    part_k, _ = materialize_prepared_pages(
        (kc, vc, ks),
        (cur_k, cur_v),
        torch.tensor([3, 1, 2], device="npu"),
        dest,
        v_scale=v_scale,
        restore_indices=torch.tensor([2, -1, 0], dtype=torch.int32, device="npu"),
    )
    exp_k0 = (kc[3].float() * ks[3, :, :, 0].transpose(0, 1).unsqueeze(-1)).bfloat16()
    torch.testing.assert_close(part_k[0], exp_k0, rtol=0, atol=0)
    torch.testing.assert_close(part_k[1, 0], cur_k[0], rtol=0, atol=0)
    assert not part_k[1, 1:].any()
