# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compare the bundled DeepSelect kernels with torch.topk on Ascend 950."""

import argparse
import time
from functools import partial

import torch
import torch_npu  # noqa: F401 -- registers the NPU device

from vllm_ascend.ops.deep_select import topk as deep_select_topk

_FP32_TOPK = (16, 32, 64, 512)
_BF16_TOPK = (512, 1024)
_BATCH_SIZES = (1, 6, 128, 512)
_VOCAB_SIZE = 129280


def _latency_ms(fn, iters: int) -> float:
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e3 / iters


def _check_fp32(batch_sizes, vocab_size: int, topks, iters: int) -> None:
    for batch in batch_sizes:
        for topk in topks:
            logits = torch.randn(batch, vocab_size, dtype=torch.float32, device="npu")
            reference = torch.topk(logits, topk, dim=-1, sorted=True)
            values, indices = deep_select_topk(
                logits,
                topk,
                sorted=True,
                return_value=True,
                indices_type=torch.int64,
                abort_when_nan_found=False,
            )
            same_set = torch.equal(
                torch.sort(indices, dim=-1).values,
                torch.sort(reference.indices, dim=-1).values,
            )
            same_values = torch.equal(logits.gather(1, indices), reference.values)
            deep_select_call = partial(
                deep_select_topk,
                logits,
                topk,
                sorted=True,
                return_value=True,
                indices_type=torch.int64,
                abort_when_nan_found=False,
            )
            deep_select_ms = _latency_ms(deep_select_call, iters)
            torch_ms = _latency_ms(partial(torch.topk, logits, topk, dim=-1, sorted=True), iters)
            print(
                f"fp32 batch={batch} vocab={vocab_size} topk={topk} "
                f"set_equal={same_set} values_equal={same_values} "
                f"deep_select={deep_select_ms:.3f}ms torch={torch_ms:.3f}ms "
                f"speedup={torch_ms / deep_select_ms:.2f}x"
            )
            if not (same_set and same_values):
                raise AssertionError(f"fp32 mismatch for batch={batch} topk={topk}")


def _check_bf16(batch_sizes, vocab_size: int, topks, iters: int) -> None:
    for batch in batch_sizes:
        for topk in topks:
            logits = torch.randn(batch, vocab_size, dtype=torch.bfloat16, device="npu")
            values, indices = deep_select_topk(
                logits,
                topk,
                sorted_index=False,
                return_value=True,
                indices_type=torch.int32,
                abort_when_nan_found=False,
            )
            wide = indices.to(torch.int64)
            selected = logits.gather(1, wide)
            remaining = logits.clone()
            remaining.scatter_(1, wide, torch.finfo(logits.dtype).min)
            topk_ok = bool(torch.all(selected.amin(dim=1) >= remaining.amax(dim=1)))
            unique_ok = bool(
                torch.all(torch.sort(wide, dim=-1).values[:, 1:] != torch.sort(wide, dim=-1).values[:, :-1])
            )
            gathered_ok = bool(torch.equal(values, selected))
            deep_select_call = partial(
                deep_select_topk,
                logits,
                topk,
                sorted_index=False,
                return_value=True,
                indices_type=torch.int32,
                abort_when_nan_found=False,
            )
            deep_select_ms = _latency_ms(deep_select_call, iters)
            torch_ms = _latency_ms(partial(torch.topk, logits, topk, dim=-1), iters)
            print(
                f"bf16 batch={batch} vocab={vocab_size} topk={topk} "
                f"topk_ok={topk_ok} unique_ok={unique_ok} values_ok={gathered_ok} "
                f"deep_select={deep_select_ms:.3f}ms torch={torch_ms:.3f}ms "
                f"speedup={torch_ms / deep_select_ms:.2f}x"
            )
            if not (topk_ok and unique_ok and gathered_ok):
                raise AssertionError(f"bf16 mismatch for batch={batch} topk={topk}")


def _check_non_finite(vocab_size: int, topk: int) -> None:
    logits = torch.randn(4, vocab_size, dtype=torch.float32, device="npu")
    logits[:, : vocab_size // 2] = float("-inf")
    _, indices = deep_select_topk(
        logits,
        topk,
        sorted=True,
        return_value=True,
        indices_type=torch.int64,
        abort_when_nan_found=False,
    )
    if not bool(torch.all(logits.gather(1, indices) > float("-inf"))):
        raise AssertionError("-inf padding leaked into the selected indices")
    print(f"fp32 -inf rows: topk={topk} ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", action="append", choices=("fp32", "bf16"), default=None)
    parser.add_argument("--batch", type=int, nargs="+", default=list(_BATCH_SIZES))
    parser.add_argument("--vocab", type=int, default=_VOCAB_SIZE)
    parser.add_argument("--topk", type=int, nargs="+", default=None)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)

    dtypes = args.dtype or ["fp32", "bf16"]
    if "fp32" in dtypes:
        _check_fp32(args.batch, args.vocab, args.topk or _FP32_TOPK, args.iters)
        _check_non_finite(args.vocab, (args.topk or _FP32_TOPK)[-1])
    if "bf16" in dtypes:
        _check_bf16(args.batch, args.vocab, args.topk or _BF16_TOPK, args.iters)


if __name__ == "__main__":
    main()
