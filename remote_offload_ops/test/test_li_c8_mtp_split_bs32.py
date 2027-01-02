#!/usr/bin/env python3
"""验证固定 MTP3 BS32 的两个 BS16 LI 与完整 BS32 逐 request 等价。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch_extension"))
sys.path.insert(0, str(ROOT / "test"))
import kvcache_scatter_copy_custom_ops  # noqa: E402,F401
from test_fused_li_manage_mtp_c8 import make_case  # noqa: E402


def launch(case, begin: int, batch: int, output: torch.Tensor) -> None:
    token_begin = begin * 4
    token_count = batch * 4
    actual_q = torch.arange(
        4, token_count + 1, 4, dtype=torch.int32, device=case.query.device
    )
    result = torch.ops.nanovllm_dsa.quant_lightning_indexer_c8_out.default(
        case.query.narrow(0, token_begin, token_count),
        case.key,
        case.weights.narrow(0, token_begin, token_count),
        case.query_scale.narrow(0, token_begin, token_count),
        case.key_scale,
        actual_q,
        case.candidate_lens.narrow(0, begin, batch),
        case.block_table.narrow(0, begin, batch),
        output,
    )
    if result is not None:
        raise AssertionError("caller-owned LI 不应返回 output alias")


def main() -> None:
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    case = make_case(
        device=device, batch=32, heads=32, source_len=131072,
        query_counts=[4] * 32, budgets=[8192] * 32,
        miss_range=(100, 100), pool_extra=7, seed=2026,
    )
    full = torch.empty((128, 1, 2048), dtype=torch.int32, device=device)
    split = torch.empty_like(full)
    launch(case, 0, 32, full)
    launch(case, 0, 16, split[:64])
    launch(case, 16, 16, split[64:])
    torch_npu.npu.synchronize()
    if not torch.equal(full, split):
        raise AssertionError("两个 BS16 LI 与完整 BS32 结果不一致")
    print("LI_C8_MTP_SPLIT_BS32_TEST bitwise=1 passed=1", flush=True)


if __name__ == "__main__":
    main()
