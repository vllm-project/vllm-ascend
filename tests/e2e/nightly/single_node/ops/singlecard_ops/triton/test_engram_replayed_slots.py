# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card NPU accuracy and compile-reuse tests for engram_replayed_slots."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.engram_replayed_slots import (
    _PAD_V2_REPLAYED_SLOTS_BLOCK,
    _PAD_V2_REPLAYED_SLOTS_KERNEL,
    _pad_v2_replayed_slots_kernel,
)

DEVICE = "npu"

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed"),
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
]


def _reference_pad_replayed_slots(
    slot_mappings: torch.Tensor,
    cacheable_groups: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    replay_start: torch.Tensor,
    *,
    replay_window: int,
    pad_slot_id: int = PAD_SLOT_ID,
    num_reqs: int | None = None,
) -> torch.Tensor:
    """Pure PyTorch reference for ``_pad_v2_replayed_slots_kernel``."""
    expected = slot_mappings.clone()
    n_reqs = int(replay_start.numel()) if num_reqs is None else num_reqs
    for req in range(n_reqs):
        start = int(replay_start[req].item())
        if start <= 0:
            continue
        begin = int(query_start_loc[req].item())
        end = int(query_start_loc[req + 1].item())
        if begin >= end:
            continue
        req_pos = positions[begin:end]
        replayed = (req_pos >= start) & (req_pos < start + replay_window)
        for group in cacheable_groups.tolist():
            expected[group, begin:end] = torch.where(
                replayed,
                torch.full_like(expected[group, begin:end], pad_slot_id),
                expected[group, begin:end],
            )
    return expected


def _build_mixed_replay_batch(
    *,
    slot_dtype: torch.dtype,
    backing_width: int,
    replay_window: int,
    num_kv_groups: int = 3,
    cacheable_group_ids: tuple[int, ...] = (0, 2),
) -> dict[str, torch.Tensor | int]:
    """Construct a multi-request batch covering replay boundaries and SWA rows.

    Group layout: groups 0 and 2 are prefix-cacheable; group 1 is a
    non-cacheable SWA group whose entries must remain untouched.

    Requests:
      - req 0: replay_start=0 (fresh prefill, must stay untouched)
      - req 1: replay_start=512, 1100 tokens (> BLOCK=1024), covering start-1,
               start, multi-block iteration, and upper boundary when window < 1088
      - req 2: replay_start=256, 64 tokens straddling start + replay_window
               (verifies both start + replay_window - 1 and start + replay_window)
      - req 3: replay_start=0 (decode/non-replayed with positions matching req 1)
    """
    req0_pos = torch.arange(100, 164, dtype=torch.int64)
    req1_pos = torch.arange(500, 1600, dtype=torch.int64)
    req2_start = 256
    req2_pos = torch.arange(
        req2_start + replay_window - 32,
        req2_start + replay_window + 32,
        dtype=torch.int64,
    )
    req3_pos = torch.arange(512, 528, dtype=torch.int64)

    positions = torch.cat([req0_pos, req1_pos, req2_pos, req3_pos])
    num_tokens = int(positions.numel())
    assert backing_width > num_tokens

    # Include extra trailing entries matching AscendInputBuffers / padded grids.
    query_start_loc = torch.tensor([0, 64, 1164, 1228, num_tokens, num_tokens], dtype=torch.int32)
    replay_start = torch.tensor([0, 512, req2_start, 0, 100, 200], dtype=torch.int32)
    cacheable_groups = torch.tensor(list(cacheable_group_ids), dtype=torch.int32)

    group_bases = (torch.arange(num_kv_groups, dtype=torch.int64) + 1).unsqueeze(1) * 100_000
    cols = torch.arange(backing_width, dtype=torch.int64).unsqueeze(0)
    backing = (group_bases + cols).to(dtype=slot_dtype)

    return {
        "backing": backing,
        "num_tokens": num_tokens,
        "num_reqs": 4,
        "cacheable_groups": cacheable_groups,
        "query_start_loc": query_start_loc,
        "positions": positions,
        "replay_start": replay_start,
        "replay_window": replay_window,
    }


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    ("backing_width", "replay_window"),
    [
        pytest.param(8192, 4096, id="local-stride-8192-window-4096"),
        pytest.param(16384, 4096, id="pcp-stride-16384-window-4096"),
        pytest.param(2500, 1024, id="pcp-nonaligned-stride-2500-window-1024"),
        pytest.param(4096, 1, id="window-1-edge"),
    ],
)
@torch.inference_mode()
def test_pad_replayed_slots_exact_equality_local_and_pcp_layouts(
    slot_dtype: torch.dtype,
    backing_width: int,
    replay_window: int,
) -> None:
    batch = _build_mixed_replay_batch(
        slot_dtype=slot_dtype,
        backing_width=backing_width,
        replay_window=replay_window,
    )
    initial_backing = batch["backing"]
    assert isinstance(initial_backing, torch.Tensor)
    num_tokens = int(batch["num_tokens"])
    num_reqs = int(batch["num_reqs"])
    cacheable_groups_cpu = batch["cacheable_groups"]
    query_start_loc_cpu = batch["query_start_loc"]
    positions_cpu = batch["positions"]
    replay_start_cpu = batch["replay_start"]
    assert isinstance(cacheable_groups_cpu, torch.Tensor)
    assert isinstance(query_start_loc_cpu, torch.Tensor)
    assert isinstance(positions_cpu, torch.Tensor)
    assert isinstance(replay_start_cpu, torch.Tensor)

    expected_backing = initial_backing.clone()
    expected_backing[:, :num_tokens] = _reference_pad_replayed_slots(
        initial_backing[:, :num_tokens],
        cacheable_groups_cpu,
        query_start_loc_cpu,
        positions_cpu,
        replay_start_cpu,
        replay_window=replay_window,
        pad_slot_id=PAD_SLOT_ID,
        num_reqs=num_reqs,
    )

    device_backing = initial_backing.to(DEVICE)
    slot_mappings = device_backing[:, :num_tokens]
    assert slot_mappings.stride(0) == backing_width
    assert slot_mappings.stride(1) == 1

    _PAD_V2_REPLAYED_SLOTS_KERNEL(
        slot_mappings,
        cacheable_groups_cpu.to(DEVICE),
        query_start_loc_cpu.to(DEVICE),
        positions_cpu.to(DEVICE),
        replay_start_cpu.to(DEVICE),
        replay_window=replay_window,
        pad_slot_id=PAD_SLOT_ID,
        NUM_GROUPS=int(cacheable_groups_cpu.numel()),
        BLOCK=_PAD_V2_REPLAYED_SLOTS_BLOCK,
        num_reqs=num_reqs,
    )
    torch.npu.synchronize()

    actual_backing = device_backing.cpu()
    assert torch.equal(actual_backing, expected_backing)

    # Non-cacheable SWA KV group (row 1) must remain completely untouched.
    assert torch.equal(actual_backing[1], initial_backing[1])
    # Guard tail outside active token slice must remain untouched.
    assert torch.equal(actual_backing[:, num_tokens:], initial_backing[:, num_tokens:])
    # Non-replayed requests (req 0: [0, 64), req 3: [1228, 1244)) stay untouched.
    assert torch.equal(actual_backing[:, :64], initial_backing[:, :64])
    assert torch.equal(actual_backing[:, 1228:1244], initial_backing[:, 1228:1244])

    # Explicit boundary checks on cacheable groups (0 and 2):
    # req 1 starts at token offset 64 with positions 500..1599 and replay_start=512.
    req1_before_start = 64 + (511 - 500)
    req1_at_start = 64 + (512 - 500)
    # req 2 starts at token offset 1164 with positions [256+W-32, 256+W+32).
    req2_last_replayed = 1164 + 31
    req2_after_window = 1164 + 32
    for g in (0, 2):
        assert actual_backing[g, req1_before_start].item() == initial_backing[g, req1_before_start].item()
        assert actual_backing[g, req1_at_start].item() == PAD_SLOT_ID
        assert actual_backing[g, req2_last_replayed].item() == PAD_SLOT_ID
        assert actual_backing[g, req2_after_window].item() == initial_backing[g, req2_after_window].item()


def _run_warmup_reuse_probe(slot_dtype_name: str) -> None:
    """Isolated fresh-process probe verifying warmup compiles once and reuses cleanly."""
    with contextlib.suppress(ImportError):
        import torch_npu  # noqa: F401
    import triton.compiler as triton_compiler

    torch.npu.set_device(0)
    _ = torch.zeros(1, device=DEVICE)
    torch.npu.synchronize()

    slot_dtype = torch.int32 if slot_dtype_name == "int32" else torch.int64

    compile_calls = 0
    lock = threading.Lock()
    local = threading.local()
    orig_triton_compile = triton_compiler.compile
    orig_kernel_compile = getattr(_pad_v2_replayed_slots_kernel, "compile", None)

    def _make_spy(orig_fn):
        def _spy(*args, **kwargs):
            nonlocal compile_calls
            depth = getattr(local, "depth", 0)
            local.depth = depth + 1
            try:
                return orig_fn(*args, **kwargs)
            finally:
                local.depth = depth
                if depth == 0:
                    with lock:
                        compile_calls += 1

        return _spy

    triton_spy = _make_spy(orig_triton_compile)
    triton_compiler.compile = triton_spy
    if orig_kernel_compile is not None:
        kernel_spy = triton_spy if orig_kernel_compile is orig_triton_compile else _make_spy(orig_kernel_compile)
        _pad_v2_replayed_slots_kernel.compile = kernel_spy

    try:
        (key,) = _PAD_V2_REPLAYED_SLOTS_KERNEL.get_warmup_keys(
            slot_mappings_dtype=slot_dtype,
            positions_dtype=torch.int64,
            num_groups=2,
        )
        _PAD_V2_REPLAYED_SLOTS_KERNEL.compile(key)
        assert compile_calls == 1, f"Expected warmup compile(key) to compile once, got {compile_calls}"

        for backing_width, replay_window in ((8192, 4096), (16384, 4096), (2500, 1024)):
            batch = _build_mixed_replay_batch(
                slot_dtype=slot_dtype,
                backing_width=backing_width,
                replay_window=replay_window,
            )
            initial_backing = batch["backing"]
            assert isinstance(initial_backing, torch.Tensor)
            num_tokens = int(batch["num_tokens"])
            num_reqs = int(batch["num_reqs"])
            cacheable_groups_cpu = batch["cacheable_groups"]
            query_start_loc_cpu = batch["query_start_loc"]
            positions_cpu = batch["positions"]
            replay_start_cpu = batch["replay_start"]
            assert isinstance(cacheable_groups_cpu, torch.Tensor)
            assert isinstance(query_start_loc_cpu, torch.Tensor)
            assert isinstance(positions_cpu, torch.Tensor)
            assert isinstance(replay_start_cpu, torch.Tensor)

            expected_backing = initial_backing.clone()
            expected_backing[:, :num_tokens] = _reference_pad_replayed_slots(
                initial_backing[:, :num_tokens],
                cacheable_groups_cpu,
                query_start_loc_cpu,
                positions_cpu,
                replay_start_cpu,
                replay_window=replay_window,
                pad_slot_id=PAD_SLOT_ID,
                num_reqs=num_reqs,
            )

            device_backing = initial_backing.to(DEVICE)
            _PAD_V2_REPLAYED_SLOTS_KERNEL(
                device_backing[:, :num_tokens],
                cacheable_groups_cpu.to(DEVICE),
                query_start_loc_cpu.to(DEVICE),
                positions_cpu.to(DEVICE),
                replay_start_cpu.to(DEVICE),
                replay_window=replay_window,
                pad_slot_id=PAD_SLOT_ID,
                NUM_GROUPS=int(cacheable_groups_cpu.numel()),
                BLOCK=_PAD_V2_REPLAYED_SLOTS_BLOCK,
                num_reqs=num_reqs,
            )
            torch.npu.synchronize()
            assert torch.equal(device_backing.cpu(), expected_backing)

        assert compile_calls == 1, f"Expected 0 runtime recompiles across local/PCP strides, got {compile_calls - 1}"

        # Positive control: a distinct NUM_GROUPS constexpr (3 vs warmed 2) must compile.
        ctrl_batch = _build_mixed_replay_batch(
            slot_dtype=slot_dtype,
            backing_width=8192,
            replay_window=4096,
            cacheable_group_ids=(0, 1, 2),
        )
        ctrl_initial = ctrl_batch["backing"]
        assert isinstance(ctrl_initial, torch.Tensor)
        ctrl_num_tokens = int(ctrl_batch["num_tokens"])
        ctrl_num_reqs = int(ctrl_batch["num_reqs"])
        ctrl_groups = ctrl_batch["cacheable_groups"]
        ctrl_qsl = ctrl_batch["query_start_loc"]
        ctrl_pos = ctrl_batch["positions"]
        ctrl_replay = ctrl_batch["replay_start"]
        assert isinstance(ctrl_groups, torch.Tensor)
        assert isinstance(ctrl_qsl, torch.Tensor)
        assert isinstance(ctrl_pos, torch.Tensor)
        assert isinstance(ctrl_replay, torch.Tensor)

        ctrl_expected = ctrl_initial.clone()
        ctrl_expected[:, :ctrl_num_tokens] = _reference_pad_replayed_slots(
            ctrl_initial[:, :ctrl_num_tokens],
            ctrl_groups,
            ctrl_qsl,
            ctrl_pos,
            ctrl_replay,
            replay_window=4096,
            pad_slot_id=PAD_SLOT_ID,
            num_reqs=ctrl_num_reqs,
        )
        ctrl_device = ctrl_initial.to(DEVICE)
        _PAD_V2_REPLAYED_SLOTS_KERNEL(
            ctrl_device[:, :ctrl_num_tokens],
            ctrl_groups.to(DEVICE),
            ctrl_qsl.to(DEVICE),
            ctrl_pos.to(DEVICE),
            ctrl_replay.to(DEVICE),
            replay_window=4096,
            pad_slot_id=PAD_SLOT_ID,
            NUM_GROUPS=int(ctrl_groups.numel()),
            BLOCK=_PAD_V2_REPLAYED_SLOTS_BLOCK,
            num_reqs=ctrl_num_reqs,
        )
        torch.npu.synchronize()
        assert torch.equal(ctrl_device.cpu(), ctrl_expected)
        assert compile_calls == 2, f"Expected positive control NUM_GROUPS=3 to trigger 1 compile, got {compile_calls}"
    finally:
        triton_compiler.compile = orig_triton_compile
        if orig_kernel_compile is not None:
            _pad_v2_replayed_slots_kernel.compile = orig_kernel_compile
        elif hasattr(_pad_v2_replayed_slots_kernel, "compile"):
            _pad_v2_replayed_slots_kernel.compile = orig_triton_compile


@pytest.mark.parametrize("slot_dtype_name", ["int32", "int64"])
@torch.inference_mode()
def test_pad_replayed_slots_warmup_reuses_binary_across_local_and_pcp_strides(
    tmp_path: Path,
    slot_dtype_name: str,
) -> None:
    cache_dir = tmp_path / f"triton_cache_{slot_dtype_name}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    test_file = str(Path(__file__).resolve())
    probe_code = (
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('_probe_mod', {test_file!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        f"mod._run_warmup_reuse_probe({slot_dtype_name!r})"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Isolated warmup reuse probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
