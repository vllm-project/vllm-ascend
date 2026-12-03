# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor


@triton.jit
def has_prefill_rope_row(linear, req, is_prefill):
    if linear is not None:
        is_prefill = is_prefill & (tl.load(linear + req) == 0)
    return is_prefill


@triton.jit
def prefill_rope_position(row, absolute, delta, mask, use_table):
    if use_table:
        pos = tl.load(row + tl.maximum(absolute, 0), mask=mask, other=0).to(tl.int64)
    else:
        pos = absolute.to(tl.int64) + delta
    return pos


@triton.jit
def _prepare_hy4_rope_positions(
    positions,
    table,
    deltas,
    linear,
    mapping,
    starts,
    prefill_lens,
    input_positions,
    DIMS: tl.constexpr,
    STRIDE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    req = tl.load(mapping + batch)
    first = tl.load(starts + batch)
    end = tl.load(starts + batch + 1)
    first_position = tl.load(input_positions + first, mask=first < end, other=0)
    delta = tl.load(deltas + req)
    use_table = has_prefill_rope_row(linear, req, first_position < tl.load(prefill_lens + req))
    row = table + req.to(tl.int64) * DIMS * ROW
    for offset in range(0, end - first, BLOCK):
        lane = offset + tl.arange(0, BLOCK)
        mask = first + lane < end
        absolute = tl.load(input_positions + first + lane, mask=mask, other=0)
        for dim in tl.static_range(DIMS):
            pos = prefill_rope_position(row + dim * ROW, absolute, delta, mask, use_table)
            tl.store(positions + dim * STRIDE + first + lane, pos, mask)


class Hy4PrefillRopeState:
    """Preserve the upstream RoPE buffers and omit position writes for text requests."""

    def __init__(self, base):
        self._base = base
        self.prefill_linear = UvaBackedTensor(base.max_num_reqs, dtype=torch.int32)
        self._linear_dirty = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
        # The model state has already filtered out prompt_embeds passthrough features.
        linear = not mm_features and not position_delta
        self._set_linear(req_idx, linear)
        if not linear:
            self._base.init_prefill_positions(
                req_idx, model, prefill_token_ids, mm_features, position_delta=position_delta
            )
        else:
            self.prefill_delta.np[req_idx] = 0

    def apply_staged_writes(self):
        self._base.apply_staged_writes()
        if self._linear_dirty:
            self.prefill_linear.copy_to_uva()
            self._linear_dirty = False

    def _set_linear(self, req_idx, linear):
        if self.prefill_linear.np[req_idx] != linear:
            self.prefill_linear.np[req_idx] = linear
            self._linear_dirty = True

    def read_prefill_positions(self, req_idx, length):
        if self.prefill_linear.np[req_idx]:
            pos = torch.arange(length, dtype=self.prefill_positions.dtype, device=self.device)
            return pos.expand(self.num_dims, -1)
        return self._base.read_prefill_positions(req_idx, length)

    def update_prefill_positions(self, req_idx, positions, delta):
        self._base.update_prefill_positions(req_idx, positions, delta)
        self._set_linear(req_idx, False)

    def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
        _prepare_hy4_rope_positions[(idx_mapping.shape[0],)](
            self.positions,
            self.prefill_positions.gpu,
            self.prefill_delta.gpu,
            self.prefill_linear.gpu,
            idx_mapping,
            query_start_loc,
            prefill_lens,
            input_positions,
            DIMS=self.num_dims,
            STRIDE=self.positions.stride(0),
            ROW=self.max_model_len,
            BLOCK=1024,
        )
