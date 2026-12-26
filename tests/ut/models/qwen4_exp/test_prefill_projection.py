# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.prefill_projection import install_prefill_projection


@pytest.mark.parametrize("rows", [0, 1, 512, 1024, 1536, 2048, 3072])
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("ple", [False, True])
def test_short_projection(rows, pair, ple):
    shape = (10240, 2048) if ple else (2048, 4096)
    seen = []
    bias = object()

    def forward(x):
        seen.append(x.shape[0])
        return (x[:, :2], bias) if pair else x[:, :2]

    proj = SimpleNamespace(weight=torch.empty(shape, device="meta", dtype=torch.bfloat16), forward=forward)
    install_prefill_projection(proj, ple=ple)
    install_prefill_projection(proj, ple=ple)
    x = torch.arange(rows, dtype=torch.bfloat16)[:, None].expand(-1, shape[1])
    result = proj.forward(x)
    if pair:
        result, returned = result
        assert returned is bias
    assert torch.equal(result, x[:, :2])
    assert seen == [max(2048, rows) if rows else 0]


@pytest.mark.parametrize("dtype,shape", [(torch.float16, (2048, 4096)), (torch.bfloat16, (2048, 2048))])
def test_other_projection(dtype, shape):
    ple = False
    proj = SimpleNamespace(weight=torch.empty(shape, dtype=dtype, device="meta"), forward=id)
    install_prefill_projection(proj, ple=ple)
    assert proj.forward is id
