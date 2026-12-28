# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.gdn_projection import PackedGDNInputProjection


@pytest.mark.parametrize("rows", [1, 2, 4, 17])
def test_packed_projection_views_and_reload(rows):
    torch.manual_seed(7)
    module = PackedGDNInputProjection(32, 4)
    qkvz = torch.randn(32, 16, dtype=torch.bfloat16)
    ba = torch.randn(4, 16, dtype=torch.bfloat16)
    x = torch.randn(rows, 16, dtype=torch.bfloat16)
    # CPU check of packing, split boundaries and reload ownership. Device
    # layout conversion and ACLGraph remain separate NPU qualification.
    with (
        patch("torch_npu.npu_format_cast", side_effect=lambda value, _: value),
        patch("vllm_ascend.attention.gdn_projection.maybe_trans_nz", side_effect=lambda value: value),
        patch("torch_npu.get_npu_format", return_value=2),
    ):
        module.refresh(qkvz, ba)
        first, second = module(x)
        torch.testing.assert_close(first, torch.nn.functional.linear(x, qkvz), atol=0.0625, rtol=0.02)
        torch.testing.assert_close(second, torch.nn.functional.linear(x, ba), atol=0.0625, rtol=0.02)
        assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
        assert first.stride(-2) == 36
        assert not module.state_dict()
        address = module.weight.data_ptr()
        module.refresh(qkvz + 1, ba - 1)
        assert module.weight.data_ptr() == address
        torch.testing.assert_close(module.weight, torch.cat((qkvz + 1, ba - 1)))
        with pytest.raises(ValueError, match="changed shape"):
            module.refresh(qkvz[:16], ba)
