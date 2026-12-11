# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 rotary positions, factors and input layouts."""

import torch

from vllm_ascend.ops.triton.hy_v4_flash.rope import _DECODE_ROTARY_HEAD_BLOCK as _DECODE_ROTARY_HEAD_BLOCK
from vllm_ascend.ops.triton.hy_v4_flash.rope import _DECODE_ROTARY_MAX_HEADS as _DECODE_ROTARY_MAX_HEADS
from vllm_ascend.ops.triton.hy_v4_flash.rope import _DECODE_ROTARY_WIDTH as _DECODE_ROTARY_WIDTH
from vllm_ascend.ops.triton.hy_v4_flash.rope import _gather_mrope_factors as _gather_mrope_factors
from vllm_ascend.ops.triton.hy_v4_flash.rope import _index_pool_rope_phase as _index_pool_rope_phase
from vllm_ascend.ops.triton.hy_v4_flash.rope import _index_pool_rotate_rows as _index_pool_rotate_rows
from vllm_ascend.ops.triton.hy_v4_flash.rope import _make_factors as _make_factors
from vllm_ascend.ops.triton.hy_v4_flash.rope import _pack_decode_rotary_inputs as _pack_decode_rotary_inputs
from vllm_ascend.ops.triton.hy_v4_flash.rope import _pack_rope_inputs as _pack_rope_inputs
from vllm_ascend.ops.triton.hy_v4_flash.rope import _prepare_hy4_rope_positions as _prepare_hy4_rope_positions
from vllm_ascend.ops.triton.hy_v4_flash.rope import apply_indexpool_rope_factors as apply_indexpool_rope_factors
from vllm_ascend.ops.triton.hy_v4_flash.rope import gather_mrope_factors as gather_mrope_factors
from vllm_ascend.ops.triton.hy_v4_flash.rope import has_prefill_rope_row as has_prefill_rope_row
from vllm_ascend.ops.triton.hy_v4_flash.rope import make_indexpool_rope_factors as make_indexpool_rope_factors
from vllm_ascend.ops.triton.hy_v4_flash.rope import mrope_channel_bits as mrope_channel_bits
from vllm_ascend.ops.triton.hy_v4_flash.rope import pack_decode_rotary_inputs as pack_decode_rotary_inputs
from vllm_ascend.ops.triton.hy_v4_flash.rope import pack_indexpool_rope_output as pack_indexpool_rope_output
from vllm_ascend.ops.triton.hy_v4_flash.rope import pack_rope_inputs as pack_rope_inputs
from vllm_ascend.ops.triton.hy_v4_flash.rope import prefill_rope_position as prefill_rope_position
from vllm_ascend.ops.triton.hy_v4_flash.rope import rope_constants as rope_constants


class Hy4PrefillRopeState:
    """Preserve the upstream RoPE buffers and omit position writes for text requests."""

    def __init__(self, base):
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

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
