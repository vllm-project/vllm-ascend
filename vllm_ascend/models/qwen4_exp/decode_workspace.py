# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Reuse only views of persistent GDN buffers, never their values."""


class DecodeViews:
    def __init__(self):
        self.key = None
        self.views = None

    def get(self, builder, rows, tokens):
        buffers = (
            builder.spec_state_indices_tensor,
            builder.non_spec_state_indices_tensor,
            builder.spec_query_start_loc,
            builder.non_spec_query_start_loc,
            builder.spec_actual_seq_lengths,
            builder.non_spec_actual_seq_lengths,
            builder.num_accepted_tokens,
            builder.spec_token_indx,
            builder.non_spec_token_indx,
        )
        key = (rows, tokens, *map(id, buffers))
        if self.key == key:
            return self.views
        sizes = (rows, 0, rows + 1, 1, rows + 1, 1, rows, tokens, 0)
        if any(buf is None or n > buf.shape[0] for buf, n in zip(buffers, sizes)):
            return None
        self.views = tuple(buf[:n] for buf, n in zip(buffers, sizes))
        self.key = key
        return self.views
