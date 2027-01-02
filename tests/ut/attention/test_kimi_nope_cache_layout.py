# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm_ascend.attention.sfa_v1 import _prepare_kimi_nope_cache_input


def test_nope_cache_writer_order():
    source = torch.arange(24, dtype=torch.bfloat16).reshape(2, 12)
    latent, key = _prepare_kimi_nope_cache_input(source, 4, 8).split([4, 8], dim=-1)
    torch.testing.assert_close(latent, source[:, :4])
    stored = torch.cat((key[:, ::2], key[:, 1::2]), dim=-1)
    torch.testing.assert_close(stored, source[:, 4:])
