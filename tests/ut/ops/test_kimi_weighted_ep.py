# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import torch

from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather


def test_remote_routes_do_not_read_padding():
    dispatcher = SimpleNamespace(moe_config=SimpleNamespace(kimi_fp32_expert_combine=True))
    states = torch.tensor([[float("nan"), float("nan")], [2, 4], [6, 8]], dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        topk_weights=torch.tensor([[1.0, 0.0], [0.25, 0.75]]),
        expanded_row_idx=torch.tensor([1, -1, 1, 2]),
        restore_shape=(2, 2),
    )
    result = TokenDispatcherWithAllGather.token_combine(dispatcher, states, metadata)
    torch.testing.assert_close(result, torch.tensor([[2.0, 4.0], [5.0, 7.0]]))
