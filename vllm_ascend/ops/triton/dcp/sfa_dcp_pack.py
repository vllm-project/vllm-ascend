# SPDX-License-Identifier: Apache-2.0
"""Pack the separate SFA history caches directly into DCP send order."""

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.dcp.dcp_jit import DcpJitKernel, _launch_kernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_PAGE_ROWS = 128
_NOPE = 512
_ROPE = 64
# Four 36 KiB tiles per page keep each copy affine and fit the A2 UB.
_TILE_ROWS = 32
# On 910B3 the tensor path was faster at 512 pages. At 640 pages and
# above the saved memory traffic outweighs the Triton launch overhead.
_MIN_PAGES = 640


@triton.jit(do_not_specialize=["num_pages"])
def _pack_kernel(
    nope_ptr,
    rope_ptr,
    ids_ptr,
    out_ptr,
    num_pages,
    PAGE_ROWS: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    tiles_per_page: tl.constexpr = PAGE_ROWS // TILE_ROWS
    rows = tl.arange(0, TILE_ROWS)[:, None]
    n = tl.arange(0, NOPE)[None, :]
    r = tl.arange(0, ROPE)[None, :]
    for tile in range(tl.program_id(0), num_pages * tiles_per_page, tl.num_programs(0)):
        page = tl.load(ids_ptr + tile // tiles_per_page).to(tl.int64)
        src = page * PAGE_ROWS + tile % tiles_per_page * TILE_ROWS + rows
        dst = (tile.to(tl.int64) * TILE_ROWS + rows) * (NOPE + ROPE)
        nope = tl.load(nope_ptr + src * NOPE + n)
        rope = tl.load(rope_ptr + src * ROPE + r)
        tl.store(out_ptr + dst + n, nope)
        tl.store(out_ptr + dst + NOPE + r, rope)


_PACK = DcpJitKernel(_pack_kernel, ("num_pages",))


def _launch(nope, rope, ids, out, num_pages, launch):
    init_device_properties_triton()
    grid = (min(get_vectorcore_num(), num_pages * (_PAGE_ROWS // _TILE_ROWS)),)
    launch(
        _pack_kernel,
        grid,
        nope,
        rope,
        ids,
        out,
        num_pages,
        PAGE_ROWS=_PAGE_ROWS,
        NOPE=_NOPE,
        ROPE=_ROPE,
        TILE_ROWS=_TILE_ROWS,
        multibuffer=False,
    )


def register_pack_warmup():
    if not HAS_TRITON or not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_HISTORY_PACK):
        return
    words = TritonWarmupTensor(torch.int16, aligned=True)
    ids = TritonWarmupTensor(torch.int32, aligned=True)
    keys = []

    def record(kernel, grid, *args, **kwargs):
        keys.append(_PACK.key_from_launch(*args, **kwargs))

    _launch(words, words, ids, words, _MIN_PAGES, record)
    _PACK.register_warmup(tuple(keys))


def try_pack_sfa_history(nope: torch.Tensor, rope: torch.Tensor, ids: torch.Tensor) -> torch.Tensor | None:
    """Return a contiguous [pages, 128, 1, 576] send buffer or decline.

    The compact metadata builder supplies valid physical page IDs. Read the
    two caches as words to preserve all bit patterns, including NaN payloads.
    """
    if not HAS_TRITON or nope.device.type != "npu" or ids.numel() < _MIN_PAGES:
        return None
    if not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_HISTORY_PACK):
        return None
    if nope.dtype not in (torch.float16, torch.bfloat16) or rope.dtype != nope.dtype:
        return None
    if nope.shape[1:] != (_PAGE_ROWS, 1, _NOPE) or rope.shape != (*nope.shape[:-1], _ROPE):
        return None
    if ids.ndim != 1 or ids.dtype != torch.int32:
        return None
    # Keep the pointer alignment class identical to the warmed variant.
    if any(t.device != nope.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (nope, rope, ids)):
        return None
    out = nope.new_empty((ids.numel(), _PAGE_ROWS, 1, _NOPE + _ROPE))
    _launch(nope.view(torch.int16), rope.view(torch.int16), ids, out.view(torch.int16), ids.numel(), _launch_kernel)
    return out
