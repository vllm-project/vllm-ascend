# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-only CSA epilogue and SFA input parity on A3."""
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3 import csa_prefill, indexer
from vllm_ascend.models.bailing_moe_v3.attention import _gather_csa_decode, _gather_strided_sfa_cache
from vllm_ascend.models.bailing_moe_v3.csa_cache import try_gather_csa_decode
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3")


@pytest.mark.parametrize("interleave", [True, False])
@torch.inference_mode()
def test_prepare(interleave):
    torch.npu.set_device(0)
    torch.manual_seed(300)
    n = 513
    x = torch.randn(n, 32, 128).bfloat16().npu()
    trig = torch.randn(n, 64).npu()
    cos, sin = trig[:, :32], trig[:, 32:]
    gate = torch.randn(n, 32).bfloat16().npu()
    h = torch.ones(1, 1)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    h = h.npu()
    meta = SimpleNamespace(seq_lens=torch.tensor([1023]).npu(), pool_tail=torch.tensor([3]).npu())
    ref = indexer._quantize(indexer._rotate(x, cos, sin, interleave), h, fused_prefill=True)
    q, w, (lengths, tails) = csa_prefill.prepare_prefill_query(x, cos, sin, interleave, gate, h, meta)
    assert torch.equal(ref.cpu(), q.cpu())
    assert torch.equal(w.cpu(), (gate.float() * 32**-0.5 * 128**-0.5).cpu())
    assert lengths.cpu().tolist() == [1023] and tails.cpu().tolist() == [3]


def make_cache(pages):
    x = torch.randn(pages, 128 * 576).bfloat16().npu()
    k, r = x.split((128 * 512, 128 * 64), dim=1)
    return k.view(pages, 128, 1, 512), r.view(pages, 128, 1, 64)


@torch.inference_mode()
def test_repair_graph_changes_flag_density():
    """Neither capture nor replay may require the host to know the hit count."""
    torch.npu.set_device(0)
    rows = 128
    q = torch.ones(rows, 32, 128, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(rows, 32, dtype=torch.float32, device="npu")
    bank = torch.arange(1, 1025).float().view(32, 32, 1, 1).expand(-1, -1, 1, 128).clone()
    # Increasing scores through the first 256 groups, then a long equal-score suffix.
    bank = bank.clamp(max=256).bfloat16().npu()
    table = torch.arange(32, dtype=torch.int32, device="npu")[None]
    positions = torch.full((rows,), 4095, dtype=torch.int64, device="npu")
    flags = torch.zeros(rows, dtype=torch.int32, device="npu")
    keys = torch.full((rows, 512), -1.0, dtype=torch.float32, device="npu")

    def repair():
        torch.ops._C_ascend.ling_csa_repair_(q, weights, bank, table, positions, flags, keys)

    repair()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        repair()
    expected = torch.arange(255, 767).float()
    for step in (128, 7, 1, 0):
        mask = torch.zeros(rows, dtype=torch.int32)
        if step:
            mask[::step] = 1
        flags.copy_(mask)
        keys.fill_(-1)
        graph.replay()
        reference = torch.where(mask[:, None].bool(), expected[None, :], -1.0)
        assert torch.equal(keys.cpu().sort(1).values, reference)


@pytest.mark.parametrize("length,columns", [(128, 1), (129, 256), (257, 8195), (384, 8192)])
@torch.inference_mode()
def test_gather_single_prefill(length, columns):
    torch.npu.set_device(0)
    kv = make_cache(12)
    table = torch.zeros(1, columns, dtype=torch.int32)
    pages = [5, 11, 1][:(length + 127) // 128]
    table[0, :len(pages)] = torch.tensor(pages)
    result, local = _gather_strided_sfa_cache(
        kv, table.npu(), torch.tensor([length], dtype=torch.int32).npu(), len(pages)
    )
    assert torch.equal(local.cpu(), torch.arange(columns).int()[None])
    for ref, actual in zip(kv, result):
        assert torch.equal(actual.cpu(), ref.cpu()[pages])


@pytest.mark.parametrize("requests,width", [(1, 6), (4, 6), (8, 1)])
@torch.inference_mode()
def test_decode_gather_and_sfa(requests, width):
    torch.npu.set_device(0)
    torch.manual_seed(314)
    enable_custom_op()
    rows = requests * width
    kv = make_cache(50)
    table = torch.zeros(requests, 8195, dtype=torch.int32, device="npu")
    ids = torch.full((rows, 1, 2051), -1, dtype=torch.int32, device="npu")
    q = torch.randn(rows, 8, 512).bfloat16().npu()
    r = torch.randn(rows, 8, 64).bfloat16().npu()

    def gather():
        return try_gather_csa_decode(*kv, table, ids)

    def sfa(cache, local, indices, lengths, ends, size):
        return torch.ops._C_ascend.npu_sparse_flash_attention(
            query=q, key=cache[0], value=cache[0], query_rope=r, key_rope=cache[1],
            sparse_indices=indices, sparse_block_size=size, block_table=local,
            actual_seq_lengths_query=ends, actual_seq_lengths_kv=lengths, scale_value=1 / 24,
            layout_query="TND", layout_kv="PA_BSND", sparse_mode=3, attention_mode=2,
            return_softmax_lse=False,
        )[0]

    gather()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        packed, local, grouped, lengths, ends = gather()
    for run in range(3):
        active = torch.randint(1, 50, (requests, 48), dtype=torch.int32)
        if run == 2:
            active[:, 3:6] = torch.tensor([-1, 0, 50])
        table[:, :48].copy_(active)
        count = torch.tensor([1, 127, 128, 129, 2050, 2051])[torch.arange(rows) % 6]
        if run == 1:
            count = 2048 + torch.arange(rows) % 4
        chosen = torch.arange(2051).repeat(rows, 1)
        chosen += (chosen // 4) * 4
        chosen.masked_fill_(torch.arange(2051)[None] >= count[:, None], -1)
        if run == 2:
            chosen[0].fill_(-1)
            chosen[-1, 16:20] = 2**30
        ids.copy_(chosen[:, None].int())
        graph.replay()
        ref, pages, tokens, n = _gather_csa_decode(kv, table, ids)
        for old, new in zip(ref, packed):
            assert torch.equal(old.cpu(), new.cpu())
        assert torch.equal(local.cpu(), pages.cpu())
        assert torch.equal(lengths.cpu(), n.cpu())
        assert torch.equal(ends.cpu(), torch.arange(1, rows + 1).int())
        assert torch.equal(grouped.cpu(), tokens.cpu()[:, :, ::4] // 4)
        if run < 2:
            y = sfa(ref, pages, tokens, n, ends, 1)
            z = sfa(packed, local, grouped, lengths, ends, 4)
            assert torch.equal(y.cpu(), z.cpu())


@pytest.mark.parametrize("width", [1, 6])
@torch.inference_mode()
def test_dspark_padding_replay(width):
    torch.npu.set_device(0)
    requests = 4
    rows = requests * width
    pos = torch.arange(rows, device="npu", dtype=torch.int64) + 2101
    seq = torch.tensor([2104, 2112, 0, 2331], dtype=torch.int32, device="npu")
    ends = torch.arange(1, requests + 1, dtype=torch.int64, device="npu") * width
    table = torch.arange(1, 21, dtype=torch.int32, device="npu").repeat(requests, 1)
    meta = SimpleNamespace(positions=pos, raw_seq_lens=seq, cum_query_lens=ends, block_table=table)
    attn = SimpleNamespace(max_query_len=width, indexer_max_seq_len=2560)
    q = torch.ones(rows, 32, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.ones(rows, 32, device="npu")
    bank = torch.zeros(21, 32, 1, 128, device="npu", dtype=torch.bfloat16)

    def select():
        return indexer._score_dspark(q, weights, bank, meta, attn, 4, 2048)

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = select()
    for live in (rows, rows - 1, rows // 2, 0, rows):
        ends[-1:].fill_(live)
        graph.replay()
        visible = torch.minimum(pos.cpu() + 1, seq.cpu().repeat_interleave(width))
        visible[live:] = 0
        scores = torch.zeros(rows, 640)
        expected = indexer.csa_select_tokens(scores, visible, 4, 2048)
        assert torch.equal(output.cpu(), expected)


@pytest.mark.parametrize("rows", [1, 15, 16, 385, 769])
@torch.inference_mode()
def test_select_replays_cutoffs_and_partial_core_groups(rows):
    """Check sorted blocks, boundary IDs and -1 tail slots on the same graph."""
    torch.npu.set_device(0)
    q = torch.ones(rows, 32, 128, dtype=torch.bfloat16, device="npu")
    gates = torch.ones(rows, 32, dtype=torch.float32, device="npu")
    cache = torch.ones(32, 32, 1, 128, dtype=torch.bfloat16, device="npu")
    table = torch.arange(32, dtype=torch.int32, device="npu")[None]
    pos = torch.arange(4096 - rows, 4096, device="npu")
    length = torch.tensor([4096], dtype=torch.int32, device="npu")
    ids = torch.empty(rows, 1, 513, dtype=torch.int32, device="npu")
    scores = torch.ones(rows, 1, 513, dtype=torch.float32, device="npu")
    ids.zero_()

    def select():
        return torch.ops._C_ascend.ling_csa_select(q, gates, cache, table, pos, ids, scores, length)

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        blocks, flags = select()
    for step in (0, 1, 3, 2, 17, 0):
        candidates = torch.arange(611, 98, -1).int().repeat(rows, 1)
        vals = torch.ones(rows, 513)
        vals[:, -1] = 0
        expected = torch.zeros(rows, dtype=torch.int32)
        if step:
            expected[::step] = 1
            if step == 1:
                vals[:, -1] = 1
            elif step == 2:
                vals[::step, -1] = 1 - 2.0**-19
            elif step == 3:
                candidates[::step, 13] = -1
            else:
                candidates[::step, -1] = 1024
        ids.copy_(candidates[:, None])
        scores.copy_(vals[:, None])
        graph.replay()
        # The tied cache yields the earliest 512 groups. A safe row keeps
        # the deliberately shifted list of supplied LI candidates.
        ref = torch.arange(512).int()[None] + (1 - expected[:, None]) * 100
        visible = torch.arange(4097 - rows, 4097)
        tail = torch.where(visible % 4 != 0, visible // 4, -1).int()
        assert torch.equal(flags.cpu(), expected)
        assert torch.equal(blocks.cpu(), torch.cat((ref, tail[:, None]), 1))
