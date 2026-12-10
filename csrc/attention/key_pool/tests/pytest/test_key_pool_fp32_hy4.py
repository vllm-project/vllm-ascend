# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""A5 Hy4 FP32 smoke/precision checks for the H=D=128, ratio=4 path."""

from __future__ import annotations

import os

import torch
import torch_npu

RATIO = 4
HIDDEN = 128
DIM = 128


def golden(
    hidden: torch.Tensor,
    wk: torch.Tensor,
    gate_weight: torch.Tensor,
    ape: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    start_pos: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute in CPU FP64, then round only at FP32 interface/storage points."""
    z64 = hidden.cpu().double()
    wk64 = wk.cpu().double()
    gate64 = gate_weight.cpu().double()
    ape64 = ape.cpu().double()
    initial = cache.cpu().double()
    keys = z64 @ wk64.T
    gates = z64 @ gate64.T
    expected_cache = initial.clone()
    end_pos = start_pos + hidden.shape[0]

    def read_token(pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        if pos >= start_pos:
            index = pos - start_pos
            return keys[index], gates[index]
        logical_block, offset = divmod(pos, cache.shape[1])
        physical_block = int(table[0, logical_block])
        return (
            initial[physical_block, offset, :DIM],
            initial[physical_block, offset, DIM:],
        )

    capacity = (hidden.shape[0] + RATIO - 1) // RATIO
    expected = torch.zeros((capacity, DIM), dtype=torch.float64)
    first_group = start_pos // RATIO
    last_group = end_pos // RATIO
    for group in range(first_group, last_group):
        positions = range(group * RATIO, (group + 1) * RATIO)
        group_values, group_gates = zip(*(read_token(pos) for pos in positions))
        value = torch.stack(group_values)
        logits = torch.stack(group_gates) + ape64
        weights = torch.softmax(logits, dim=0)
        expected[group - first_group] = (value * weights).sum(dim=0)

    tail_start = end_pos - end_pos % RATIO
    for pos in range(max(start_pos, tail_start), end_pos):
        logical_block, offset = divmod(pos, cache.shape[1])
        physical_block = int(table[0, logical_block])
        index = pos - start_pos
        expected_cache[physical_block, offset, :DIM] = keys[index]
        expected_cache[physical_block, offset, DIM:] = gates[index]
    return expected.float(), expected_cache.float(), last_group - first_group


def check_smoke_close(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual = actual.detach().cpu().float()
    expected = expected.detach().cpu().float()
    delta = (actual - expected).abs()
    denom = expected.abs().clamp_min(1e-6)
    relative = delta / denom
    mere = float(relative.mean())
    mare = float(relative.max())
    # FP32 community acceptance threshold: MERE < 2^-13 and MARE < 10*2^-13.
    assert mere < 2**-13 and mare < 10 * 2**-13, (
        f"{name} failed: MERE={mere:.6g}, MARE={mare:.6g}, max_abs={float(delta.max()):.6g}"
    )
    print(f"{name}: PASS; MERE={mere:.6g}, MARE={mare:.6g}, max_abs={float(delta.max()):.6g}")


def run_case(case_name: str, seq_len: int, start: int) -> None:
    torch.manual_seed(20261208 + start + seq_len)
    device_id = int(os.environ.get("KEYPOOL_TEST_DEVICE", "0"))
    device = torch.device(f"npu:{device_id}")
    hidden = torch.randn((seq_len, HIDDEN), dtype=torch.float32)
    wk = torch.randn((DIM, HIDDEN), dtype=torch.float32) * 0.02
    gate_weight = torch.randn((DIM, HIDDEN), dtype=torch.float32) * 0.02
    ape = torch.randn((RATIO, DIM), dtype=torch.float32) * 0.1
    # A block boundary at position 4 exercises paged-cache addressing.
    block_size = 4
    block_num = 3
    cache = torch.randn((block_num, block_size, 2 * DIM), dtype=torch.float32) * 0.1
    table = torch.tensor([[1, 2]], dtype=torch.int32)
    start_pos = torch.tensor([start], dtype=torch.int32)

    expected, expected_cache, valid_count = golden(hidden, wk, gate_weight, ape, cache, table, start)
    key_pool = torch.ops._C_ascend.key_pool
    torch_npu.npu.set_device(device_id)
    device_cache = cache.to(device)
    output = key_pool(
        hidden.to(device),
        wk.to(device),
        gate_weight.to(device),
        ape.to(device),
        device_cache,
        table.to(device),
        start_pos.to(device),
        norm_weight=None,
        norm_bias=None,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        cmp_ratio=RATIO,
        norm_eps=1e-6,
        rotary_mode=1,
    )
    torch_npu.npu.synchronize()
    actual = output.cpu()[:valid_count]
    check_smoke_close(f"{case_name}.pooled_key", actual, expected[:valid_count])
    check_smoke_close(f"{case_name}.state_cache", device_cache.cpu(), expected_cache)


def check_value_domains(name: str, actual: torch.Tensor, expected: torch.Tensor) -> int:
    delta = (actual - expected).abs()
    assert torch.isfinite(actual).all()
    normal = expected.abs() >= 2**-14
    rel = (delta / (expected.abs() + 1e-7))[normal]
    mere = float(rel.mean()) if rel.numel() else 0.0
    mare = float(rel.max()) if rel.numel() else 0.0
    low = delta[~normal]
    small_count = int((low > 2**-30).sum())
    print(
        f"{name}: normal_MERE={mere:.6g} normal_MARE={mare:.6g} "
        f"max_abs={float(delta.max()):.6g} small_error_count={small_count}/{low.numel()}"
    )
    assert mere < 2**-13 and mare < 10 * 2**-13
    return small_count


def run_extended_case(layout: str, lengths: tuple[int, ...], starts: tuple[int, ...]) -> int:
    device = f"npu:{os.environ.get('KEYPOOL_TEST_DEVICE', '0')}"
    torch.manual_seed(20261208 + sum(lengths))
    torch_npu.npu.set_device(device)
    batch, block, dim, ratio = len(lengths), 4, DIM, RATIO
    blocks = max(1, (max(s + n for s, n in zip(starts, lengths)) + block - 1) // block)
    table = torch.arange(1, batch * blocks + 1, dtype=torch.int32).reshape(batch, blocks).flip(1)
    cache = torch.randn((batch * blocks + 1, block, dim * 2)) * 0.1
    z = [torch.randn((n, dim)) for n in lengths]
    wk, wg = [torch.randn((dim, dim)) * 0.02 for _ in range(2)]
    ape = torch.randn((ratio, dim)) * 0.1
    outputs = []
    state = cache.clone()
    for i, (x, start) in enumerate(zip(z, starts)):
        y, state, count = golden(x, wk, wg, ape, state, table[i : i + 1], start)
        outputs.append(y[:count])
    if layout == "BSH":
        hidden = torch.stack(z)
        cu = None
        shape = (batch, (lengths[0] + ratio - 1) // ratio, dim)
    else:
        hidden = torch.cat(z)
        cu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
        total = sum(lengths)
        shape = (min(total, total // ratio + batch), dim)
    cache_dev = cache.to(device)
    actual = torch.ops._C_ascend.key_pool(
        hidden.to(device),
        wk.to(device),
        wg.to(device),
        ape.to(device),
        cache_dev,
        table.to(device),
        torch.tensor(starts, dtype=torch.int32, device=device),
        cu_seqlens=cu,
        cmp_ratio=ratio,
    )
    assert actual.shape == shape and actual.dtype == torch.float32, (actual.shape, actual.dtype, shape)
    actual = actual.cpu()
    if layout == "TH":
        outputs = [torch.cat(outputs)]
        actual = actual.unsqueeze(0)
    counts = []
    for i, out in enumerate(outputs):
        if out.numel():
            counts.append(check_value_domains(f"{layout}{lengths}.output[{i}]", actual[i, : len(out)], out))
    counts.append(check_value_domains(f"{layout}{lengths}.cache", cache_dev.cpu(), state))
    return sum(counts)


def check_unsupported_fp32() -> None:
    device = f"npu:{os.environ.get('KEYPOOL_TEST_DEVICE', '0')}"
    cases = (
        ("hidden_size", 512, DIM, RATIO, False),
        ("head_dim", HIDDEN, 512, RATIO, False),
        ("cmp_ratio", HIDDEN, DIM, 8, False),
        ("layer_norm", HIDDEN, DIM, RATIO, True),
    )
    for name, hidden_size, dim, ratio, norm in cases:
        weight = torch.zeros((dim, hidden_size), device=device)
        try:
            torch.ops._C_ascend.key_pool(
                torch.zeros((1, 8, hidden_size), device=device),
                weight,
                weight,
                torch.zeros((ratio, dim), device=device),
                torch.zeros((2, 8, 2 * dim), device=device),
                torch.ones((1, 1), device=device, dtype=torch.int32),
                torch.zeros(1, device=device, dtype=torch.int32),
                cmp_ratio=ratio,
                norm_weight=torch.ones(dim, device=device) if norm else None,
                norm_bias=torch.zeros(dim, device=device) if norm else None,
            )
            torch_npu.npu.synchronize()
        except RuntimeError as exc:
            if "FP32" not in str(exc):
                raise
            print(f"unsupported FP32 {name}: rejected")
        else:
            raise AssertionError(f"unsupported FP32 {name} was accepted")


if __name__ == "__main__":
    run_case("fresh_prefill_with_tail", seq_len=5, start=0)
    run_case("incremental_cross_page", seq_len=2, start=3)
    extended_cases = (
        ("TH", (1,), (1,)),
        ("BSH", (257, 257), (0, 3)),
        ("TH", (0, 129, 7), (3, 0, 2)),
        ("BSH", (0, 0), (0, 3)),
        ("TH", (0, 0), (0, 3)),
        ("BSH", (4096,), (0,)),
    )
    small_count = sum(run_extended_case(*case) for case in extended_cases)
    print(f"KeyPool Hy4 FP32: {len(extended_cases)} extended cases passed normal-range checks")
    print(f"Small-value error count: {small_count}; record for comparison with a third-party device.")
    check_unsupported_fp32()
