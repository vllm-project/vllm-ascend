# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the paired-head Cube instruction rewrite."""

from pathlib import Path
from runpy import run_path

import pytest


@pytest.fixture(scope="module")
def diagonal_replay():
    # Exercise the compiler-source transformation without loading NPU plugins.
    directory = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "tilelang" / "megaKda"
    return run_path(str(directory / "kda_diagonal.py"))["diagonal_replay"]


def lowered_replay(rows, delayed=False):
    dst = "(&(((__ubuf__ float*)buf_dyn_shmem)[9536]))"
    src = f"((__cc__ float*)cp + ((it & 1) * {2 * rows * 256}))" if delayed else "((__cc__ float*)cp)"
    accumulator = src.replace("(it & 1)", "((it + 1) & 1)")
    flags = "static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0)"
    return (
        "__aicore__ inline void piece_mid() {\n"
        f"    ascend_gemm_l1<{2 * rows}, 128, 256, 32, true, float>({accumulator}, qk, state, (bool)1, 0, 0);\n"
        f"    if ({2 if delayed else 1} <= it) {{\n"
        f"      asc_copy_l0c2ub({dst}, {src}, 256, {2 * rows}, 256, {2 * rows}, 0, "
        f"static_cast<asc_dual_dst_mode>(1), {flags}, 0, 1, 0, 0);\n"
        "      asc_sync_intra_arrive(PIPE_FIX, 16);\n"
        "    }\n}"
    )


@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("delayed", [False, True], ids=["same_iteration", "double_buffered"])
def test_diagonal_replay_preserves_generated_buffers_and_drain(diagonal_replay, rows, delayed):
    source = diagonal_replay(lowered_replay(rows, delayed), rows)
    buffer = f"((__cc__ float*)cp + ((it & 1) * {2 * rows * 256}))" if delayed else "((__cc__ float*)cp)"
    accumulator = buffer.replace("(it & 1)", "((it + 1) & 1)")
    assert f"replay_diagonal_heads<{rows}>({accumulator}, qk, state);" in source
    writes = [line for line in source.splitlines() if "asc_copy_l0c2ub(" in line]
    assert len(writes) == 2
    for head, line in enumerate(writes):
        assert f"buf_dyn_shmem)[9536])) + {128 * head})" in line
        assert f"({buffer} + {128 * rows * head})" in line
        assert f"128, {rows}, 256, {rows}, {head}, static_cast<asc_dual_dst_mode>(0)" in line
    notify = source.index("asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6))")
    wait = source.index("asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6))")
    drain = source.index(f"if ({2 if delayed else 1} <= it) {{")
    assert drain < source.index(writes[0]) < source.index(writes[1]) < notify < wait
    assert wait < source.index("asc_sync_intra_arrive(PIPE_FIX, 16)")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("dual_dst_mode>(1)", "dual_dst_mode>(0)"),
        ("relu_pre_mode>(0)", "relu_pre_mode>(1)"),
        ("asc_sync_intra_arrive(PIPE_FIX, 16)", "asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6))"),
    ],
)
def test_diagonal_replay_preserves_unknown_lowering(diagonal_replay, old, new):
    lowered = lowered_replay(16).replace(old, new)
    assert diagonal_replay(lowered, 16) == lowered


def test_diagonal_replay_leaves_other_event_ids_available(diagonal_replay):
    lowered = lowered_replay(16).replace(
        "asc_sync_intra_arrive(PIPE_FIX, 16);",
        "asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(7));\n"
        "      asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(7));",
    )
    result = diagonal_replay(lowered, 16)
    assert "replay_diagonal_heads<16>(" in result
    assert result.count("PIPE_FIX, PIPE_M, static_cast<event_t>(7)") == 2
