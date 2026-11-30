# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production writer on CPU; the Triton launch uses a byte oracle."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
BLOCK_SIZE = 128
KEY_WIDTH = 128
PAGE_STRIDE = BLOCK_SIZE * (KEY_WIDTH + 4)
STORAGE_OFFSET = 256
NUM_PAGES = 24


def load_writer():
    # Importing the full model module is unnecessary for these CPU-only
    # publication contracts. Compile the actual methods, not a copied writer.
    path = ROOT / "vllm_ascend/attention/indexer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAIndexerBackend")
    methods = [
        n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name in ("write_cache", "_write_cache_tensor")
    ]
    node = ast.ClassDef(name="Writer", bases=[], keywords=[], body=methods, decorator_list=[])
    fallback = Mock()

    def store(quant, scales, slots, cache, scale_cache, **geometry):
        assert geometry == {
            "block_size": BLOCK_SIZE,
            "key_block_stride": cache.stride(0),
            "scale_block_stride": scale_cache.stride(0),
        }
        assert quant.dtype == cache.dtype == torch.uint8
        for row, slot in enumerate(slots.reshape(-1).tolist()):
            if 0 <= slot < cache.numel() // KEY_WIDTH:
                page, offset = divmod(slot, BLOCK_SIZE)
                cache[page, offset, 0].copy_(quant.reshape(-1, KEY_WIDTH)[row])
                scale_cache[page, offset, 0, 0].copy_(scales.reshape(-1)[row])

    launch = Mock(side_effect=store)
    scope = {
        "torch": torch,
        "torch_npu": SimpleNamespace(float4_e2m1fn_x2=object(), float8_e8m0fnu=object()),
        "HAS_TRITON": True,
        "INDEXER_K_CACHE_SLOT": 0,
        "INDEXER_SCALE_CACHE_SLOT": 1,
        "store_indexer_key_scale": launch,
        "DeviceOperator": SimpleNamespace(scatter_cache=fallback),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), scope)
    return scope["Writer"](), scope, launch, fallback


def fixture(rows, dtype=torch.float8_e4m3fn, scale_tail_stride=1):
    writer, scope, launch, fallback = load_writer()
    raw = (torch.arange(STORAGE_OFFSET + NUM_PAGES * PAGE_STRIDE + 32) % 251).to(torch.uint8)
    key = raw.view(dtype).as_strided(
        (NUM_PAGES, BLOCK_SIZE, 1, KEY_WIDTH),
        (PAGE_STRIDE, KEY_WIDTH, KEY_WIDTH, 1),
        STORAGE_OFFSET,
    )
    scale = raw.view(torch.float32).as_strided(
        (NUM_PAGES, BLOCK_SIZE, 1, 1),
        (PAGE_STRIDE // 4, 1, 1, scale_tail_stride),
        (STORAGE_OFFSET + BLOCK_SIZE * KEY_WIDTH) // 4,
    )
    quant = (torch.arange(rows * KEY_WIDTH) % 256).to(torch.uint8).reshape(rows, KEY_WIDTH).view(dtype)
    scales = torch.arange(rows, dtype=torch.float32).add_(0.5).reshape(rows, 1)
    # The multiplier is coprime with capacity, so valid slots never collide.
    slots = torch.arange(rows, dtype=torch.int32).mul_(17).remainder_(NUM_PAGES * BLOCK_SIZE)
    if rows > 3:
        slots[3] = -1
    if rows > 5:
        slots[5] = NUM_PAGES * BLOCK_SIZE
    writer.k_cache = SimpleNamespace(kv_cache=(key, scale))
    writer.enable_sparse_li_c8 = writer.enable_sparse_li_quant = True
    indices = torch.stack((slots // BLOCK_SIZE, slots % BLOCK_SIZE), dim=1)
    return SimpleNamespace(
        writer=writer,
        scope=scope,
        launch=launch,
        fallback=fallback,
        raw=raw,
        key=key,
        scale=scale,
        quant=quant,
        scales=scales,
        slots=slots,
        indices=indices,
    )


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("rows", [0, 1, 4, 7, 137, 1202])
@pytest.mark.parametrize("scale_tail_stride", [1, 7])
def test_page_strided_fp8_store_preserves_full_backing(rows, dtype, scale_tail_stride):
    f = fixture(rows, dtype, scale_tail_stride)
    expected = f.raw.clone()
    for row, slot in enumerate(f.slots.tolist()):
        if 0 <= slot < NUM_PAGES * BLOCK_SIZE:
            page, offset = divmod(slot, BLOCK_SIZE)
            base = STORAGE_OFFSET + page * PAGE_STRIDE
            start = base + offset * KEY_WIDTH
            expected[start : start + KEY_WIDTH] = f.quant.view(torch.uint8)[row]
            start = base + BLOCK_SIZE * KEY_WIDTH + offset * 4
            expected[start : start + 4] = f.scales[row].view(torch.uint8)

    result = f.writer.write_cache(f.quant, f.scales, f.slots, f.indices)

    assert result is None
    # Includes untouched token rows, page gaps, neighboring scale bytes and
    # guards before/after the views, rather than checking just touched K rows.
    assert torch.equal(f.raw, expected)
    f.fallback.assert_not_called()
    assert f.launch.call_count == int(rows > 0)
    if rows:
        quant, scales, slots, key, scale = f.launch.call_args.args
        assert quant.data_ptr() == f.quant.data_ptr()
        assert key.data_ptr() == f.key.data_ptr()
        assert key.untyped_storage().data_ptr() == f.raw.data_ptr()
        assert key.storage_offset() == f.key.storage_offset()
        assert scales is f.scales and slots is f.slots and scale is f.scale


def test_all_padding_rows_leave_backing_unchanged():
    f = fixture(4)
    before = f.raw.clone()
    f.slots.fill_(-1)
    f.writer.write_cache(f.quant, f.scales, f.slots, f.indices)
    f.launch.assert_called_once()
    assert torch.equal(f.raw, before)


@pytest.mark.parametrize("case", ["contiguous_cache", "no_triton", "strided_input", "fp16_scale", "not_c8"])
def test_unsupported_store_contract_keeps_native_fallback(case):
    f = fixture(7)
    if case == "contiguous_cache":
        f.writer.k_cache.kv_cache = (f.key.contiguous(), f.scale.contiguous())
    elif case == "no_triton":
        f.scope["HAS_TRITON"] = False
    elif case == "strided_input":
        f.quant = torch.empty((7, KEY_WIDTH * 2), dtype=f.quant.dtype)[:, ::2]
    elif case == "fp16_scale":
        f.scales = f.scales.to(torch.float16)
    elif case == "not_c8":
        f.writer.enable_sparse_li_c8 = False

    f.writer.write_cache(f.quant, f.scales, f.slots, f.indices)

    f.launch.assert_not_called()
    assert f.fallback.call_count == 2


def test_store_failure_propagates_without_retrying_partial_write():
    f = fixture(1)
    f.launch.side_effect = RuntimeError("store failed")
    with pytest.raises(RuntimeError, match="store failed"):
        f.writer.write_cache(f.quant, f.scales, f.slots, f.indices)
    f.fallback.assert_not_called()
