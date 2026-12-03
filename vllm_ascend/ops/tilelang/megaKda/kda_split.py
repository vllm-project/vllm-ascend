# SPDX-License-Identifier: Apache-2.0
"""Cut the projection boundaries in the WholeKDA Cube and Vector schedules."""

import re

Q_DONE = "asc_sync_inter_arrive(PIPE_FIX,12); asc_sync_inter_wait(PIPE_MTE2,12);\n"
O_WAIT = "asc_sync_intra_wait(PIPE_MTE2,11); asc_sync_intra_wait(PIPE_MTE2,27);\n"
V_DONE = (
    "asc_sync_inter_arrive(PIPE_MTE3,13); asc_sync_inter_wait(PIPE_MTE3,13);\nasc_sync_intra_arrive(PIPE_MTE3,11);\n"
)


BALANCED_INPUT = """const int bid = (int)block_idx;
const int rows = B * 6;
const int first = bid * 784;
limited_q<784>(Wi,X,P,rows,first,min(784,24896-first),first,24896);
"""


def _without_prefix(body, prefix):
    if not body.startswith(prefix):
        raise ValueError("Unrecognized WholeKDA projection boundary")
    return body.removeprefix(prefix)


def _without_suffix(body, suffix):
    if not body.endswith(suffix):
        raise ValueError("Unrecognized WholeKDA projection boundary")
    return body.removesuffix(suffix)


def split_projection_launch(part, helpers, cube, vector, calls, raw_output, fence, preload):
    """Select one launch. The current stream orders buffers across launches."""
    if part == "output":
        helpers[-1] = raw_output
        return calls["o"] + fence, ""

    paired = len(helpers) == 3
    if not paired:
        if part in ("input", "balanced_input"):
            return calls["q"] + fence, ""
        cube = _without_prefix(cube, calls["q"] + fence + Q_DONE + fence)
        cube = _without_suffix(cube, preload + O_WAIT + calls["o"] + fence)
    else:
        from .kda_batch10 import CUBE_START

        rest = _without_prefix(cube, CUBE_START)
        projection, separator, state = CUBE_START.partition(fence + "asc_sync_intra_arrive(PIPE_FIX,10);\n")
        if not separator or "queue_state(" not in state:
            raise ValueError("Unrecognized paired WholeKDA checkpoint boundary")
        if part == "balanced_input":
            return BALANCED_INPUT + fence, ""
        if part == "input":
            (gate_line,) = [line for line in projection.splitlines() if "gate_blocks(" in line]
            return projection.replace(gate_line, "") + fence, ""

        gates = """const int bid = (int)block_idx;
const int rows = B * 6;
bool g = (bid & 1) != 0;
int first = bid / 2;
gate_blocks<1>(g ? GG : GF, P+(g ? 24768 : 24640), 24896, g ? WG : WF, rows, first);
"""
        cube = _without_suffix(gates + separator + state + rest, calls["o"] + fence)
        # State DMA and its synchronization remain inside the middle launch.
        middle, count = re.subn(r"queue_output\(Wo,\d+,\d+\);", "(void)0;", helpers[-2])
        if count != 5:
            raise ValueError("Unrecognized paired WholeKDA output prefetch")
        helpers[-2] = middle

    helpers[-1] = raw_output
    return cube, _without_suffix(vector, V_DONE)
