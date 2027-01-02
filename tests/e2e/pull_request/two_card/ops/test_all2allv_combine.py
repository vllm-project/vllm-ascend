# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoEAllToAllCombineMetadata
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MOE_UNPERMUTE_BF16_FP32_PROBS),
    reason="requires mixed BF16/FP32 token unpermute",
)
def test_all2allv_combine_preserves_fp32_routing_weights():
    # A BF16 cast rounds both perturbed weights to 1/8 and cancels the
    # contribution of the first two experts. All values are exact in FP32.
    tokens, top_k, hidden = 64, 8, 2048
    weights = torch.full((tokens, top_k), 1 / top_k, dtype=torch.float32)
    weights[:, 0] += 2**-12
    weights[:, 1] -= 2**-12
    experts = torch.zeros((tokens, top_k, hidden), dtype=torch.bfloat16)
    experts[:, 0] = 1
    experts[:, 1] = -1
    expected = (experts.float() * weights.unsqueeze(-1)).sum(1).bfloat16()

    # Recreate the expert-major layout at the end of the return AllToAll.
    permuted = experts.transpose(0, 1).reshape(-1, hidden).npu()
    inverse = torch.arange(tokens * top_k, dtype=torch.int32).view(top_k, tokens).T.contiguous().flatten()
    metadata = MoEAllToAllCombineMetadata(
        input_splits=np.array([tokens * top_k]),
        output_splits=np.array([tokens * top_k]),
        topk_weights=weights.npu(),
        reversed_local_input_permutation_mapping=inverse.npu(),
        reversed_global_input_permutation_mapping=None,
        hidden_shape=expected.shape,
        hidden_shape_before_permute=expected.shape,
    )
    dispatcher = object.__new__(TokenDispatcherWithAll2AllV)
    result = dispatcher._combine_postprocess(permuted, metadata)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
