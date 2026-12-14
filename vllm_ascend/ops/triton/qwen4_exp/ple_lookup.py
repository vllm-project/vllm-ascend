# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@triton.jit(do_not_specialize=["start", "end"])
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index if GLOBAL_ROWS else index - start, 0)
    base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
    tl.store(out + row * WIDTH + col, value, mask=col < WIDTH)


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False):
    if ids.numel() == 0:
        return
    init_device_properties_triton()
    ids = ids.contiguous()
    width = output.shape[-1]
    _lookup[(ids.numel(),)](ptrs, ids, output, start, end, global_rows, width, chunk, triton.next_power_of_2(width))


class PleLookupKernel(AscendTritonJitKernel["PleLookupKernel.CompileKey"]):
    """JIT warmup owner for the BF16 PLE host-lookup kernel."""

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        chunk: int
        global_rows: bool
        ids_dtype: torch.dtype

    kernel = _lookup

    def get_warmup_keys(self, width: int, chunk: int, global_rows: bool) -> list[CompileKey]:
        return [self.CompileKey(width, chunk, global_rows, dtype) for dtype in (torch.int32, torch.int64)]

    def warmup_inputs(self, key: CompileKey) -> dict[str, dict[str, object]]:
        return {
            "launch_kwargs": {
                "ptrs": TritonWarmupTensor(torch.int64, shape=(1,), strides=(1,)),
                "ids": TritonWarmupTensor(key.ids_dtype, shape=(1,), strides=(1,)),
                "out": TritonWarmupTensor(torch.bfloat16, shape=(1, key.width), strides=(key.width, 1)),
                "start": 1,
                "end": 2,
                "GLOBAL_ROWS": key.global_rows,
                "WIDTH": key.width,
                "CHUNK": key.chunk,
                "BLOCK": triton.next_power_of_2(key.width),
            }
        }

    def __call__(self, launch_kwargs: dict[str, object]):
        return self.launch(((1,), launch_kwargs), {})


_PLE_LOOKUP_KERNEL = PleLookupKernel()


def register_ple_lookup_warmup(width: int, chunk: int, *, global_rows: bool = False) -> bool:
    """Register the BF16 PLE lookup kernel for JIT warmup."""
    if (
        not isinstance(global_rows, bool)
        or isinstance(width, bool)
        or isinstance(chunk, bool)
        or not isinstance(width, int)
        or not isinstance(chunk, int)
        or width <= 0
        or chunk <= 0
    ):
        return False
    _PLE_LOOKUP_KERNEL.register_warmup(width, chunk, global_rows)
    return True
