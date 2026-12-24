#!/usr/bin/env python3
"""A5AivDelay caller-owned void 接口冒烟测试。"""

import sys
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch_extension"))
import kvcache_scatter_copy_custom_ops  # noqa: E402,F401


def main() -> None:
    torch_npu.npu.set_device("npu:0")
    ticket = torch.zeros((1,), dtype=torch.int64, device="npu:0")
    result = None
    delays = (0, 100, 400, 800)
    for delay_us in delays:
        result = torch.ops.custom.aiv_delay.default(ticket, delay_us)
    torch_npu.npu.synchronize()
    if result is not None:
        raise AssertionError("A5AivDelay 不应返回 input alias")
    print(
        "A5_AIV_DELAY_TEST delays_us=0,100,400,800 passed=1 "
        "timing_source=msprof",
        flush=True,
    )


if __name__ == "__main__":
    main()
