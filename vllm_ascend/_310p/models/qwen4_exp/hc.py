# SPDX-License-Identifier: Apache-2.0

import torch


def try_fused_hc_combine(hidden_states, block_output, injection, hc_count):
    op = getattr(torch.ops._C_ascend, "qwen4_hc_combine_310", None)
    if (
        op is not None
        and injection is not None
        and hc_count == 4
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= 128
        and hidden_states.shape[1] == 8192
        and block_output.shape == (hidden_states.shape[0], 2048)
        and injection.shape == (hidden_states.shape[0], 4)
        and hidden_states.device.type == "npu"
        and all(
            t.dtype == torch.float16 and t.is_contiguous() and t.device == hidden_states.device
            for t in (hidden_states, block_output, injection)
        )
        and torch.npu.is_current_stream_capturing()
    ):
        return op(hidden_states, block_output, injection)
    return None
