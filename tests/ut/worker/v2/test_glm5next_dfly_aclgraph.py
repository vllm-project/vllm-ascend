# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_ascend.models.glm5next.dfly import AscendGlm5NextDFlySpeculator


@pytest.mark.parametrize(
    ("eager", "mode", "support", "capture"),
    [
        (False, CUDAGraphMode.FULL, AttentionCGSupport.UNIFORM_BATCH, True),
        (False, CUDAGraphMode.FULL_DECODE_ONLY, AttentionCGSupport.UNIFORM_BATCH, True),
        (True, CUDAGraphMode.FULL, AttentionCGSupport.UNIFORM_BATCH, False),
        (False, CUDAGraphMode.PIECEWISE, AttentionCGSupport.UNIFORM_BATCH, False),
        (False, CUDAGraphMode.FULL, AttentionCGSupport.NEVER, False),
    ],
)
def test_dfly_selects_full_aclgraph(eager, mode, support, capture):
    speculator = SimpleNamespace(
        speculative_config=SimpleNamespace(enforce_eager=eager),
        attn_cg_support=SimpleNamespace(min_cg_support=support),
        attn_vllm_config=object(),
        device=object(),
        num_query_per_req=6,
        max_num_reqs=16,
        max_num_tokens=31,
    )

    with patch("vllm_ascend.models.glm5next.dfly.AscendDFlyAclGraphManager") as manager:
        AscendGlm5NextDFlySpeculator.init_cudagraph_manager(speculator, mode)

    if capture:
        manager.assert_called_once_with(
            speculator.attn_vllm_config, speculator.device, CUDAGraphMode.FULL_DECODE_ONLY, decode_query_lens={6: 5}
        )
        assert speculator.cudagraph_manager is manager.return_value
    else:
        manager.assert_not_called()
        assert speculator.cudagraph_manager is None
