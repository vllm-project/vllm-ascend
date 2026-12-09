# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

_CHILD_EXIT_NO_DEVICE = 4
_ROOT = Path(__file__).resolve().parents[3]
_QSA_SOURCE = (_ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa.py").read_text(encoding="utf-8")
_requires_projection_row_map = pytest.mark.skipif(
    "def _prepare_qsa_store_source_row_map(" not in _QSA_SOURCE,
    reason="Combined-path test requires the optional QSA projection row-map extension",
)


def _function(name: str) -> tuple[ast.FunctionDef, str]:
    tree = ast.parse(_QSA_SOURCE)
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    source = ast.get_source_segment(_QSA_SOURCE, node)
    assert source is not None
    return node, source


@_requires_projection_row_map
def test_qsa_store_wrappers_expose_optional_source_row_map() -> None:
    for name in ("qsa_store_cache_rows", "qsa_store_key_position_rows"):
        node, source = _function(name)
        assert node.args.args[-1].arg == "source_row_map"
        assert isinstance(node.args.defaults[-1], ast.Constant) and node.args.defaults[-1].value is None
        assert "_prepare_qsa_store_source_row_map(" in source
        assert "USE_SOURCE_ROW_MAP=source_row_map is not None" in source


@_requires_projection_row_map
def test_qsa_store_source_row_map_validation_on_cpu() -> None:
    import torch

    node, _ = _function("_prepare_qsa_store_source_row_map")
    namespace = {"torch": torch}
    future_annotations = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    module = ast.fix_missing_locations(ast.Module(body=[future_annotations, node], type_ignores=[]))
    exec(compile(module, "<qsa-source-row-map>", "exec"), namespace)
    prepare = namespace["_prepare_qsa_store_source_row_map"]

    # Index values remain device-side. The kernels mask invalid values without
    # forcing a host sync in this validation helper.
    source_row_map = torch.tensor([0, 8, -1], dtype=torch.int64)
    prepared, num_updates = prepare(
        source_row_map,
        logical_rows=3,
        source_rows=4,
        device=source_row_map.device,
    )
    assert prepared is source_row_map
    assert num_updates == 3
    assert prepare(None, logical_rows=3, source_rows=2, device=source_row_map.device) == (None, 2)

    invalid_cases = (
        (source_row_map.to(torch.int32), 3, 4, source_row_map.device),
        (source_row_map.reshape(1, 3), 3, 4, source_row_map.device),
        (source_row_map[:2], 3, 4, source_row_map.device),
        (torch.arange(6, dtype=torch.int64)[::2], 3, 4, source_row_map.device),
        (source_row_map, 3, 4, torch.device("meta")),
        (source_row_map, 3, 0, source_row_map.device),
    )
    for row_map, logical_rows, source_rows, device in invalid_cases:
        try:
            prepare(row_map, logical_rows=logical_rows, source_rows=source_rows, device=device)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid QSA source row map was accepted")


@_requires_projection_row_map
def test_qsa_store_kernels_map_only_source_rows() -> None:
    for name in ("_store_qsa_rows_kernel", "_store_qsa_key_position_rows_kernel"):
        node, source = _function(name)
        args = {arg.arg for arg in node.args.args}
        assert {"source_row_map_ptr", "num_source_rows", "USE_SOURCE_ROW_MAP"} <= args
        assert "slot = tl.load(slots_ptr + row)" in source
        assert "source_row = tl.load(source_row_map_ptr + row" in source
        assert "source_valid = (source_row >= 0) & (source_row < num_source_rows)" in source
        assert "safe_source_row" in source

    _, single_store = _function("_store_qsa_rows_kernel")
    assert "rows_ptr + safe_source_row * stride_rows_row" in single_store
    _, paired_store = _function("_store_qsa_key_position_rows_kernel")
    assert "key_rows_ptr + safe_source_row * stride_key_rows_row" in " ".join(paired_store.split())
    assert "position_rows_ptr + safe_source_row * stride_position_rows_row" in " ".join(paired_store.split())


@_requires_projection_row_map
def test_main_kv_store_keeps_identity_source_layout() -> None:
    _, source = _function("qsa_store_kv_rows")
    assert "USE_SOURCE_ROW_MAP=False" in source


_CHILD_SNIPPET = f"""
import torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    raise SystemExit({_CHILD_EXIT_NO_DEVICE})
if not torch.npu.is_available():
    raise SystemExit({_CHILD_EXIT_NO_DEVICE})

from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_store_cache_rows

blocks = 5
page_size = 8
width = 128
block_gap = 37
block_stride = page_size * width + block_gap
storage_size = (blocks - 1) * block_stride + page_size * width

backing = torch.full(
    (storage_size,), -7, dtype=torch.bfloat16, device="npu"
)
cache = torch.as_strided(
    backing,
    size=(blocks, page_size, 1, width),
    stride=(block_stride, width, width, 1),
)
capacity = blocks * page_size
slot_values = [0, page_size - 1, page_size, capacity - 1, -1, capacity, 2**35]
slots = torch.tensor(slot_values, dtype=torch.int64, device="npu")
rows = (
    torch.arange(len(slot_values) * width, dtype=torch.int32)
    .remainder(97)
    .reshape(len(slot_values), 1, width)
    .to(dtype=torch.bfloat16, device="npu")
)

before = backing.cpu().clone()
rows_cpu = rows.cpu()
qsa_store_cache_rows(cache, slots, rows)
torch.npu.synchronize()
actual = backing.cpu()

expected = before.clone()
for row, slot in enumerate(slot_values):
    if 0 <= slot < capacity:
        block, token = divmod(slot, page_size)
        start = block * block_stride + token * width
        expected[start : start + width] = rows_cpu[row, 0]

assert cache.stride() == (block_stride, width, width, 1)
assert torch.equal(actual, expected)

# Two-head NHD and HND strided interleaved K/V pages with distinct per-head
# values and an untouched companion V page.
for is_hnd in (False, True):
    kv_heads = 2
    page_elems = page_size * kv_heads * width
    pair_stride = 2 * page_elems
    kv_backing = torch.full(
        (blocks * pair_stride,), -7, dtype=torch.bfloat16, device="npu"
    )
    if is_hnd:
        k_shape = (blocks, kv_heads, page_size, width)
        k_stride = (pair_stride, page_size * width, width, 1)
    else:
        k_shape = (blocks, page_size, kv_heads, width)
        k_stride = (pair_stride, kv_heads * width, width, 1)
    k_cache = torch.as_strided(kv_backing, size=k_shape, stride=k_stride)
    # Give head 0 and head 1 disjoint value ranges so head-1 overwrite bugs
    # cannot cancel out or alias head 0.
    head0 = (
        torch.arange(len(slot_values) * width, dtype=torch.int32)
        .remainder(41)
        .add(1)
        .reshape(len(slot_values), width)
    )
    head1 = (
        torch.arange(len(slot_values) * width, dtype=torch.int32)
        .remainder(41)
        .add(50)
        .reshape(len(slot_values), width)
    )
    kv_rows = torch.stack((head0, head1), dim=1).to(
        dtype=torch.bfloat16, device="npu"
    )
    kv_before = kv_backing.cpu().clone()
    kv_rows_cpu = kv_rows.cpu()
    qsa_store_cache_rows(k_cache, slots, kv_rows, is_hnd=is_hnd)
    torch.npu.synchronize()
    kv_actual = kv_backing.cpu()

    kv_expected = kv_before.clone()
    for row, slot in enumerate(slot_values):
        if 0 <= slot < capacity:
            block, token = divmod(slot, page_size)
            for h in range(kv_heads):
                if is_hnd:
                    offset = block * pair_stride + h * page_size * width + token * width
                else:
                    offset = block * pair_stride + token * kv_heads * width + h * width
                kv_expected[offset : offset + width] = kv_rows_cpu[row, h]

    assert torch.equal(kv_actual, kv_expected)
print("CHILD-OK")
"""


def test_qsa_store_invalid_slots_stay_in_bounds_for_strided_cache():
    """Masked invalid slots must still use an in-bounds physical address."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real Ascend NPU")

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(path for path in (repo_root, env.get("PYTHONPATH")) if path)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_SNIPPET],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("QSA cache-store kernel timed out on invalid slots")

    if proc.returncode == _CHILD_EXIT_NO_DEVICE:
        pytest.skip("no usable Ascend NPU in a clean subprocess")
    assert proc.returncode == 0 and "CHILD-OK" in proc.stdout, (
        "QSA cache-store kernel crashed or corrupted its backing storage:\n"
        f"exit={proc.returncode}\n{(proc.stderr or proc.stdout)[-4000:]}"
    )
