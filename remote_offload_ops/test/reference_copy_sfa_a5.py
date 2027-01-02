"""Source-aware COPY/SFA fixtures, independent golden and device launchers."""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
# 实际算子测试输入改编自 ops_lidu_scattercopy_sfa_a5，来源见对应文档。
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch_extension"))


def swapped_from_cpu(cpu, device):
    import torch_npu
    swapped = torch_npu.empty_with_swapped_memory(cpu.shape, dtype=cpu.dtype, device=device)
    swapped.zero_()
    swapped.add_(cpu.to(device))
    torch.npu.synchronize()
    return swapped


def official_c8_sfa(*, query, packed_kv, sparse_and_tail_slots, hbm_block_table,
                    actual_seq_lengths_query, resident_seq_lengths, scale_value):
    import torch_npu
    result = torch_npu.npu_kv_quant_sparse_flash_attention(
        query=query, key=packed_kv, value=packed_kv, sparse_indices=sparse_and_tail_slots,
        scale_value=scale_value, key_quant_mode=2, value_quant_mode=2,
        block_table=hbm_block_table, actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=resident_seq_lengths, sparse_block_size=1,
        layout_query="TND", layout_kv="PA_BSND", sparse_mode=3, attention_mode=2,
        quant_scale_repo_mode=1, tile_size=128, rope_head_dim=64)
    return result[0] if isinstance(result, tuple) else result


def check_attention(actual, reference):
    torch.testing.assert_close(actual.cpu().float(), reference.float(), atol=0.008, rtol=0.05)


BLOCK, PACKED, TOPK, ATTENTION, COPY_CAP = 128, 656, 2048, 2304, 16384
POISON = -91


@dataclass
class Fixture:
    query: torch.Tensor
    initial: torch.Tensor
    expected: torch.Tensor
    dram: torch.Tensor
    htable: torch.Tensor
    dtable: torch.Tensor
    slots: torch.Tensor
    sources: torch.Tensor
    misses: torch.Tensor
    ends: torch.Tensor
    resident: torch.Tensor
    copy_src: torch.Tensor
    copy_dst: torch.Tensor
    counts: torch.Tensor
    logical: list[tuple[int, torch.Tensor]]
    modes: list[str]
    owners: torch.Tensor
    source_len: int


def private_table(batch, blocks, generator):
    return torch.stack([torch.randperm(blocks, generator=generator).int() + b * blocks
                        for b in range(batch)])


def physical(table, batch, ids):
    ids = ids.long()
    return table[batch, ids // BLOCK].long() * BLOCK + ids % BLOCK


def packed_data(blocks, dtype, generator):
    shape = (blocks, BLOCK, 1)
    latent = torch.randint(-4, 5, (*shape, 512), generator=generator).float().to(torch.float8_e4m3fn)
    rope = torch.empty((*shape, 64)).uniform_(-0.5, 0.5, generator=generator).to(dtype)
    scale = torch.empty((*shape, 4)).uniform_(0.02, 0.08, generator=generator)
    return torch.cat([latent.view(torch.int8), rope.view(torch.int8), scale.view(torch.int8)], -1)


def make_fixture(*, batch, routes, heads, source_len, cache, union, tail, dtype,
                 seed, modes=None, first_fill=None, all_pad=False):
    """Independent logical plan. No LIM/fused outputs are used to build the golden."""
    g = torch.Generator().manual_seed(seed)
    routes = [routes] * batch if isinstance(routes, int) else list(routes)
    modes = list(modes or ["sparse"] * batch)
    if all_pad:
        modes = ["pad"] * batch
    fills = list(first_fill or [False] * batch)
    totals = sum(routes)
    if len(routes) != batch or len(modes) != batch or len(fills) != batch:
        raise ValueError("per-request descriptors must have B rows")
    tail_capacity = max(256, tail)
    width = max(ATTENTION, TOPK + tail)
    db = math.ceil((source_len + tail_capacity) / BLOCK) + 1
    hb = max(math.ceil((source_len + tail_capacity) / BLOCK) if "dense" in modes else 0,
             math.ceil((cache + tail_capacity) / BLOCK)) + 1
    dt, ht = private_table(batch, db, g), private_table(batch, hb, g)
    dram = packed_data(batch * db, dtype, g)
    initial = torch.full((batch * hb, BLOCK, 1, PACKED), POISON, dtype=torch.int8)
    slots = torch.full((totals, 1, width), -1, dtype=torch.int32)
    sources = slots.clone()
    misses = torch.zeros(totals, dtype=torch.int32)
    ends = torch.tensor(routes, dtype=torch.int32).cumsum(0).int()
    resident = torch.zeros(batch, dtype=torch.int32)
    cs = torch.full((batch, 1, COPY_CAP), -777, dtype=torch.int32)
    cd = cs.clone()
    counts = torch.zeros(batch, dtype=torch.int32)
    expected = initial.clone()
    logical = []
    owners = torch.full((batch, cache), -1, dtype=torch.int32)
    t = 0
    dr, ir, er = (x.view(-1, PACKED) for x in (dram, initial, expected))
    for b, (r, mode, fill) in enumerate(zip(routes, modes, fills)):
        if mode == "pad":
            logical.extend((b, torch.empty(0, dtype=torch.long)) for _ in range(r))
            t += r
            continue
        if tail < r - 1 or tail > 260:
            raise ValueError("final visible tail must be in [R-1,260]")
        if mode == "dense":
            final = source_len + tail
            resident[b] = final
            ids = torch.arange(final)
            ir[physical(ht, b, ids)] = dr[physical(dt, b, ids)]
            er[physical(ht, b, ids)] = dr[physical(dt, b, ids)]
            for j in range(r):
                visible = final - r + 1 + j
                chosen = (torch.arange(visible) if visible <= TOPK
                          else torch.randperm(visible, generator=g)[:TOPK])
                slots[t, 0, :len(chosen)] = chosen.int()
                sources[t, 0, :len(chosen)] = chosen.int()
                logical.append((b, chosen))
                t += 1
            continue
        n = union[b] if isinstance(union, (list, tuple)) else union
        if source_len < cache + n or n > min(cache, r * TOPK):
            raise ValueError("source/cache/route capacity cannot realize requested union")
        order = torch.randperm(source_len, generator=g)
        cached, missing = order[:cache], order[cache:cache + n]
        if not fill:
            owners[b] = cached.int()
        if fill:
            final_ids = cached
            copy_ids, copy_slots = final_ids, torch.arange(cache)
        else:
            final_ids = torch.cat((missing, cached[n:]))
            copy_ids, copy_slots = missing, torch.arange(n)
            cache_slots = torch.arange(cache)
            ir[physical(ht, b, cache_slots)] = dr[physical(dt, b, cached)]
            er[physical(ht, b, cache_slots)] = dr[physical(dt, b, cached)]
        counts[b] = len(copy_ids)
        cs[b, 0, :len(copy_ids)] = copy_ids.int()
        cd[b, 0, :len(copy_ids)] = copy_slots.int()
        # Poison separately before BOTH routes, including bytes for rope and scales.
        ir[physical(ht, b, copy_slots)] = POISON
        er[physical(ht, b, copy_slots)] = dr[physical(dt, b, copy_ids)]
        resident[b] = cache + tail_capacity
        tail_ids = torch.arange(source_len, source_len + tail)
        # 远端固定 tail=260 使用连续 slot；不能对256取模而覆盖前四条。
        tail_slots = cache + (tail_ids - source_len if tail > 256 else tail_ids % 256)
        ir[physical(ht, b, tail_slots)] = dr[physical(dt, b, tail_ids)]
        er[physical(ht, b, tail_slots)] = dr[physical(dt, b, tail_ids)]
        final_map = {int(token): i for i, token in enumerate(final_ids.tolist())}
        # Some union misses are shared by all routes; others belong to just one.
        common = n // 10 if r > 1 and n <= 2048 else 0
        partitions = torch.tensor_split(missing[common:], r)
        for j in range(r):
            if fill:
                chosen = final_ids[torch.randperm(cache, generator=g)[:TOPK]]
                m = TOPK
            else:
                query_miss = torch.cat((missing[:common], partitions[j]))
                m = len(query_miss)
                hit = cached[n:][torch.randperm(cache - n, generator=g)[:TOPK - m]]
                chosen = torch.cat((query_miss, hit))
            dst = torch.tensor([final_map[int(x)] for x in chosen], dtype=torch.int32)
            visible_tail = tail - r + 1 + j
            query_tail = tail_ids[:visible_tail]
            sources[t, 0, :TOPK] = chosen.int()
            slots[t, 0, :TOPK] = dst
            sources[t, 0, TOPK:TOPK + visible_tail] = query_tail.int()
            slots[t, 0, TOPK:TOPK + visible_tail] = tail_slots[:visible_tail].int()
            misses[t] = m
            logical.append((b, torch.cat((chosen, query_tail))))
            t += 1
    query = torch.randn((totals, heads, 576), generator=g).to(dtype)
    return Fixture(query, initial, expected, dram, ht, dt, slots, sources, misses,
                   ends, resident, cs, cd, counts, logical, modes, owners, source_len)


def golden(f):
    output = torch.zeros((*f.query.shape[:2], 512), dtype=torch.float32)
    rows = f.dram.view(-1, PACKED)
    for t, (b, ids) in enumerate(f.logical):
        if not len(ids):
            continue
        raw = rows[physical(f.dtable, b, ids)].contiguous()
        latent = raw[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        scales = raw[:, 640:].contiguous().view(torch.float32).repeat_interleave(128, -1)
        value = (latent * scales).to(f.query.dtype).float()
        rope = raw[:, 512:640].contiguous().view(f.query.dtype).float()
        key = torch.cat((value, rope), -1)
        probability = (f.query[t].float() @ key.T / math.sqrt(576)).softmax(-1)
        output[t] = probability @ value
    return output


def check_fixture(f):
    """CPU invariants also check the test itself, including single-writer ownership."""
    previous = 0
    for b, end in enumerate(f.ends.tolist()):
        n = int(f.counts[b])
        union = {}
        for t in range(previous, end):
            valid = f.slots[t, 0] >= 0
            expected_ids = f.logical[t][1].int()
            assert torch.equal(f.sources[t, 0, valid], expected_ids)
            assert not valid[len(expected_ids):].any()
            assert len(f.slots[t, 0, valid].unique()) == len(expected_ids)
            m = int(f.misses[t])
            for s, d in zip(f.sources[t, 0, :m].tolist(), f.slots[t, 0, :m].tolist()):
                if s in union:
                    assert union[s] == d
                union[s] = d
        plan = dict(zip(f.copy_src[b, 0, :n].tolist(), f.copy_dst[b, 0, :n].tolist()))
        assert len(plan) == n
        if n <= TOPK:
            assert union == plan
        else:
            assert all(plan[s] == d for s, d in union.items())
        previous = end


class DeviceCase:
    def __init__(self, fixture, device, source='ready'):
        import kvcache_scatter_copy_custom_ops  # noqa: F401
        self.f = fixture
        self.initial = fixture.initial.to(device)
        self.hbm = self.initial.clone()
        # ready 明确使用普通 HBM；dram 明确使用 swapped allocation，不隐式回退。
        self.dram = (fixture.dram.to(device) if source == 'ready'
                     else swapped_from_cpu(fixture.dram, device))
        self.query = fixture.query.to(device)
        self.inputs = [getattr(fixture, n).to(device) for n in
                       ("htable", "dtable", "slots", "sources", "misses", "ends", "resident",
                        "copy_src", "copy_dst", "counts")]
        self.out = torch.empty((*fixture.query.shape[:2], 512), dtype=fixture.query.dtype, device=device)

    def reset(self):
        self.hbm.copy_(self.initial)
        self.out.fill_(float("nan"))

    def fused(self):
        result = torch.ops.custom.a5_reference_fused_copy_sfa_c8(
            self.query, self.hbm, self.dram, *self.inputs, 1 / math.sqrt(576), self.out)
        assert result is None
        return self.out

    def copy(self):
        ht, dt, _, _, _, _, _, cs, cd, counts = self.inputs
        torch.ops.custom.a5_reference_copy_c8(self.hbm, self.dram, ht, dt, cs, cd, counts)

    def sfa(self):
        ht, _, slots, _, _, ends, resident, _, _, _ = self.inputs
        packed = self.hbm.view(torch.float8_e4m3fn)
        return official_c8_sfa(
            query=self.query, packed_kv=packed, sparse_and_tail_slots=slots,
            hbm_block_table=ht, actual_seq_lengths_query=ends,
            resident_seq_lengths=resident, scale_value=1 / math.sqrt(576),
        )

    def split(self):
        self.copy()
        return self.sfa()


def remote_inputs(f):
    """图外CPU适配：reference miss-first plan → 生产v3 records/routes/mirror。"""
    b, cache = f.owners.shape
    mapping = torch.full((b, f.source_len), -1, dtype=torch.int32)
    mapping.scatter_(1, f.owners.long(), torch.arange(cache, dtype=torch.int32).expand(b, -1))
    expected_mirror, prepared, replies = mapping.clone(), f.slots.clone(), []
    for begin in range(0, b, 16):
        offsets, records, payload, plans, routes = [0], [], [], [], []
        for row in range(begin, min(begin + 16, b)):
            n = int(f.counts[row])
            tokens, order = f.copy_src[row, 0, :n].sort()
            destinations = f.copy_dst[row, 0, :n][order]
            victims = f.owners[row, destinations.long()]
            records.append(torch.stack((tokens, destinations, victims), -1))
            payload.append(f.dram.view(-1, PACKED)[physical(f.dtable, row, tokens)].view(torch.uint8))
            expected_mirror[row, victims.long()] = -1
            expected_mirror[row, tokens.long()] = destinations
            ordinal = {int(token): i for i, token in enumerate(tokens)}
            installed, plan = set(), [len(routes)]
            for q in range(4):
                t = row * 4 + q
                m = int(f.misses[t])
                prepared[t, 0, :m] = -f.sources[t, 0, :m] - 1
                for token in f.sources[t, 0, :m].tolist():
                    idx = ordinal[token]
                    # int32承载最高位安装标志；每个union miss只安装一次。
                    routes.append(idx if idx in installed else idx - (1 << 31))
                    installed.add(idx)
                plan.append(len(routes))
            assert len(installed) == n
            plans.append(plan)
            offsets.append(offsets[-1] + n)
        replies.append((torch.tensor(offsets, dtype=torch.int32), torch.cat(records),
                        torch.cat(payload), torch.tensor(plans, dtype=torch.int32),
                        torch.tensor(routes, dtype=torch.int32)))
    return mapping, expected_mirror, prepared, replies


class RemoteReadyCase:
    """与其它路径共用 KV/query；生产 CopySFA 只读取预置的 v3 ready 回包。"""
    def __init__(self, case):
        import kvcache_scatter_copy_custom_ops
        self.case = case
        f, device = case.f, case.query.device
        self.native = kvcache_scatter_copy_custom_ops.custom_ops_lib
        b = len(f.counts)
        groups = (b + 15) // 16
        mapping, self.expected_mirror, prepared, replies = remote_inputs(f)
        self.prepared_cpu = prepared
        self.prepared = prepared.to(device)
        self.initial_mirror = mapping.to(device)
        self.mirror = self.initial_mirror.clone()
        self.rows = torch.arange(b, dtype=torch.int32, device=device)
        self.generation = torch.arange(1, groups + 1, dtype=torch.int64, device=device)
        self.initial_ticket = torch.stack((self.generation, torch.zeros_like(self.generation)), -1)
        self.ticket = self.initial_ticket.clone()
        self.status = torch.zeros((b, 4), dtype=torch.int64, device=device)
        self.maximum = torch.empty(1, device=device)
        self.sum = torch.empty_like(self.maximum)
        self.native.copy_sfa_mock_create(f.owners.unsqueeze(0), f.source_len, str(device))
        try:
            for group, reply in enumerate(replies):
                self.native.copy_sfa_mock_seed(group + 1, *reply, ready=True)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.native.copy_sfa_mock_close()  # 同步后才释放隐藏reply/completion。

    def reset(self):
        self.case.reset()
        self.mirror.copy_(self.initial_mirror)
        self.ticket.copy_(self.initial_ticket)
        self.status.zero_()

    def remote(self):
        c = self.case
        torch.ops.nanovllm_dsa.copy_sfa_mtp_c8_out(
            c.query, c.hbm.view(torch.float8_e4m3fn), self.prepared, c.inputs[0],
            c.inputs[5], self.rows, self.generation, self.ticket, self.mirror,
            1 / math.sqrt(576), c.out, self.maximum, self.sum, self.status)
        return c.out

    def verify(self):
        status = self.status.cpu()
        expected = torch.zeros_like(status)
        expected[:, 0] = torch.arange(len(status)) // 16 + 1
        expected[:, 2] = self.case.f.counts
        torch.testing.assert_close(status, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.mirror.cpu(), self.expected_mirror, rtol=0, atol=0)
        torch.testing.assert_close(self.prepared.cpu(), self.prepared_cpu, rtol=0, atol=0)


def verify(case, reference, actual):
    torch.npu.synchronize()
    if not torch.equal(case.hbm.cpu(), case.f.expected):
        raise AssertionError("HBM bytes differ: copied rows, scales, tail or guards corrupted")
    check_attention(actual, reference)
