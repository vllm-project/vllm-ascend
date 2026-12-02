# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the fused middle kernel and projections to the benchmark inputs and state."""

import tilelang
import torch
import torch.nn.functional as F

from vllm_ascend.ops.tilelang.kda_gate import GATE_TILE_ROWS, gate_projection_program
from vllm_ascend.ops.tilelang.kda_middle import program as middle_program
from vllm_ascend.ops.tilelang.kda_recurrent import small_batch_program

# Six-token BF16 input shapes whose next six rows select a faster GEMM.
EXTRA_REQUEST_BATCHES = frozenset((14, 17, 19, 22))

WEIGHT_REUSE_BATCHES = frozenset((1, 3, 5, 6, 7, 8, 9, 10))

DT_PROJECTION_ROWS = {(5, 20): (105, 100), (13, 10): (143, 160)}


class FusedMiddle:
    def __init__(self, baseline, *, tuned=False, reuse_weights=False):
        self.n = baseline
        c, i = baseline.c, baseline.i
        h, d = c.heads, c.dim
        # Keep the original general schedule as the six-token benchmark baseline.
        if (
            not tuned
            and c.tokens != 6
            and 1 <= c.tokens <= 16
            and 1 <= c.batch <= 80
            and (c.hidden, h, d) == (4096, 64, 128)
        ):
            tuned = True
            reuse_weights = True
        rows = c.batch * c.tokens
        verify_shape = tuned and 1 <= c.batch <= 80 and (c.hidden, h, d) == (4096, 64, 128)
        board = torch.npu.get_device_name(baseline.x.device) if verify_shape and 1 <= c.tokens <= 16 else ""
        dt_board = board == "Ascend950DT_9581"
        pr_board = board == "Ascend950PR_958b"
        fast_math = False
        self.batch_gates = False
        if verify_shape and c.tokens == 6:
            self.batch_gates = c.batch >= 5
        elif c.tokens == 8 and c.batch >= 5:
            self.batch_gates = dt_board or (pr_board and c.batch in (9, 10))
            fast_math = self.batch_gates or (pr_board and c.batch >= 11)
        elif c.tokens != 8 and (dt_board or pr_board):
            fast_math = True
            self.batch_gates = c.tokens > 8 or c.batch >= (5 if dt_board else 3) or (c.tokens == 5 and c.batch == 4)
        self.projection_rows = rows
        self.output_rows = rows
        if c.tokens in (6, 8) and c.batch in (6, 7, 8):
            self.projection_rows = max(rows, 54)
        elif verify_shape and c.tokens == 6 and c.batch in EXTRA_REQUEST_BATCHES:
            self.projection_rows += c.tokens
        elif dt_board:
            # Paired end-to-end measurements include both padding and the GEMMs.
            self.projection_rows, self.output_rows = DT_PROJECTION_ROWS.get((c.tokens, c.batch), (rows, rows))
        self.wf = i["w_f"].reshape(h // 2, 2 * d, d)
        self.wg = i["w_g"].reshape(h // 2, 2 * d, d)
        if tuned and c.batch <= 80:
            # The sliding window reads all channels of each tap contiguously.
            self.cw = i["conv_w"].permute(1, 0, 3, 2).contiguous()
            kernel = small_batch_program(
                c,
                reuse_weights=reuse_weights and c.batch in WEIGHT_REUSE_BATCHES,
                batch_gates=self.batch_gates,
                fast_math=fast_math,
                # With a lower bound of -5 the reciprocal stays finite through 16 tokens.
                precompute_keys=(dt_board or pr_board)
                and -5 <= c.lower_bound <= 0
                and ((c.tokens == 9 and c.batch >= 11) or (c.tokens == 16 and c.batch >= 32)),
            )
        else:
            self.cw = i["conv_w"].permute(1, 0, 2, 3).contiguous()
            kernel = middle_program(c, unroll_taps=tuned and c.batch >= 41)
        if self.batch_gates:
            self.gate_kernel = tilelang.compile(gate_projection_program(c), target="ascend", execution_backend="cython")
        self.kernel = tilelang.compile(kernel, target="ascend", execution_backend="cython")

    def __call__(self):
        n = self.n
        c = n.c
        i = n.i
        rows = c.batch * c.tokens
        if self.projection_rows > rows:
            p = F.linear(F.pad(n.x, (0, 0, 0, self.projection_rows - rows)), i["w_in"])[:rows]
        else:
            p = n.project()
        gate_f, gate_g = self.wf, self.wg
        if self.batch_gates:
            padded_rows = (rows + GATE_TILE_ROWS - 1) // GATE_TILE_ROWS * GATE_TILE_ROWS
            shape = (padded_rows, c.heads * c.dim)
            gate_f, gate_g = p.new_empty(shape), p.new_empty(shape)
            self.gate_kernel(p, i["w_f"], i["w_g"], gate_f, gate_g)
            gate_f, gate_g = gate_f[:rows], gate_g[:rows]
        self.kernel(
            p,
            gate_f,
            gate_g,
            self.cw,
            n.cs,
            n.state.reshape(-1, c.dim),
            n.accepted,
            i["a_log"],
            i["dt_bias"],
            i["norm_w"],
            n.normalized.reshape(c.batch * c.tokens, -1),
            n.correction,
            n.kg,
        )
        normalized = n.normalized.reshape(rows, -1)
        if self.output_rows > rows:
            normalized = F.pad(normalized, (0, 0, 0, self.output_rows - rows))
            return F.linear(normalized, i["w_o"])[:rows]
        return F.linear(normalized, i["w_o"])
