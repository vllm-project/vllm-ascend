# SPDX-License-Identifier: Apache-2.0
"""Compute the two within-head blocks of the FP32 ReplaySSM checkpoint product."""

import regex as re

_GEMM = """
template<int ROWS>
__aicore__ inline void replay_diagonal_heads(__cc__ float* dst, __cbuf__ float* qk,
                                             __cbuf__ float* state) {
    constexpr int sub_k = 32;
    constexpr int row_blocks = ROWS / 16;
    __ca__ float* a = (__ca__ float*)0;
    __cb__ float* b = (__cb__ float*)0;
    for (int step = 0; step < 2 * (128 / sub_k); ++step) {
        int head = step & 1;
        int k = (step / 2) * (sub_k / 8);
        asc_lock(PIPE_MTE1, head, ASC_LOCK_BLOCK);
        asc_copy_l12l0a(a + head * ROWS * sub_k, qk, head * row_blocks, k,
                         row_blocks, sub_k / 8, 2 * row_blocks, row_blocks);
        asc_copy_l12l0b(b + head * 128 * sub_k, state, head * 8, k,
                         8, sub_k / 8, 16, 8);
        asc_unlock(PIPE_MTE1, head, ASC_LOCK_BLOCK);
        asc_lock(PIPE_M, head, ASC_LOCK_BLOCK);
        asc_mmad(dst + head * ROWS * 128, a + head * ROWS * sub_k, b + head * 128 * sub_k,
                 ROWS, sub_k, 128, 0, true, false, step < 2);
        asc_unlock(PIPE_M, head, ASC_LOCK_BLOCK);
    }
}
"""


def _instruction(source, pattern, name):
    matches = list(re.finditer(pattern, source, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(f"Diagonal replay expected one {name}, found {len(matches)}")
    return matches[0]


def _specialize_replay(source: str, rows: int) -> str:
    if rows not in (16, 32):
        raise ValueError(f"Unsupported row count for paired replay: {rows}")
    entry = "__aicore__ inline void piece_mid("
    if source.count(entry) != 1:
        raise ValueError("Diagonal replay expected one middle kernel")
    # Only the two diagonal blocks are consumed. Each Vector subcore reads its
    # own head's 128-column block with the compiler's original row stride.
    # BF16 gate GEMMs can occur in the same helper.
    gemm = _instruction(
        source,
        rf"^(?P<indent> *)ascend_gemm_l1<{2 * rows}, 128, 256, 32, true, float>"
        r"\((?P<args>[^\n]+), \(bool\)1, 0, 0\);$",
        "paired FP32 GEMM",
    )
    rewritten_gemm = f"{gemm['indent']}replay_diagonal_heads<{rows}>({gemm['args']});"
    source = source[: gemm.start()] + rewritten_gemm + source[gemm.end() :]
    copy = _instruction(
        source,
        r"^(?P<indent> *)asc_copy_l0c2ub\((?P<dst>[^,\n]+), (?P<src>[^,\n]+), "
        rf"256, {2 * rows}, 256, {2 * rows}, 0, static_cast<asc_dual_dst_mode>\(1\), "
        r"(?P<flags>static_cast<asc_unit_flag_mode>\(0\), static_cast<asc_quant_mode>\(0\), "
        r"static_cast<asc_relu_pre_mode>\(0\), 0, 1, 0, 0)\);$",
        "paired FP32 result copy",
    )
    if "__ubuf__ float*" not in copy["dst"] or "__cc__ float*" not in copy["src"]:
        raise ValueError("Diagonal replay expected FP32 source and destination addresses")
    # Both FIX writes must finish before M reuses this accumulator. Reserve
    # event 6 for this pipe pair; unknown event expressions use the generic path.
    for event in re.findall(r"PIPE_FIX,\s*PIPE_M,\s*([^;\n]+)\);", source):
        if not re.fullmatch(r"static_cast<event_t>\((?:[0-57]|\(+(?:\w+|\(\w+ \+ 1\)) & 1\)+)\)", event):
            raise ValueError("Diagonal replay requires an available FIX-to-M event")

    lines = []
    for head in (0, 1):
        # Each Vector receives its own diagonal, in the original 256-column UB row.
        # Preserve the compiler's base expressions including any in-flight pipeline slot.
        dst = f"({copy['dst']} + {head * 128})"
        src = f"({copy['src']} + {head * rows * 128})"
        lines.append(
            f"asc_copy_l0c2ub({dst}, {src}, 128, {rows}, 256, {rows}, {head}, "
            f"static_cast<asc_dual_dst_mode>(0), {copy['flags']});"
        )
    lines += [
        "asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));",
        "asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));",
    ]
    rewritten = "\n".join(copy["indent"] + line for line in lines)
    source = source[: copy.start()] + rewritten + source[copy.end() :]
    return source.replace(entry, _GEMM + "\n" + entry)


def diagonal_replay(middle: str, rows: int) -> str:
    """Use the paired-head schedule for recognized lowerings and retain the original otherwise."""
    try:
        return _specialize_replay(middle, rows)
    except ValueError:
        return middle
