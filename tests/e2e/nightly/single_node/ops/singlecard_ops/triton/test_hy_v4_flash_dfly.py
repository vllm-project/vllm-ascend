# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows, rounded_add_rms_norm

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton-Ascend")


@pytest.mark.parametrize("batch", [1, 8, 16])
@torch.inference_mode()
def test_draft_c8_compaction_stable_order(batch):
    # The five-token draft proposes six query positions including the anchor.
    queries, history = 6, 1024
    candidates = history + queries
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, 656), dtype=torch.uint8, generator=generator)
    selected = torch.arange(candidates).expand(batch, queries, -1).clone()
    selected[:, :, :history:3] = -1
    offsets = torch.arange(queries)
    selected[..., -queries:].masked_fill_(offsets[None, :] > offsets[:, None], -1)
    selected[0] = -1
    rows_npu, selected_npu = rows.to("npu"), selected.to("npu")
    for sharing in (False, True):
        packed, indices, lengths, active = compact_draft_c8_rows(rows_npu, selected_npu, share_history=sharing)
        packed, indices, lengths, active = (x.cpu() for x in (packed, indices, lengths, active))
        for request in range(batch):
            for query in range(queries):
                output = request * queries + query
                valid = selected[request, query] >= 0
                count = int(valid.sum())
                assert lengths[output] == max(count, 1)
                assert active[output] == (count > 0)
                expected_indices = torch.arange(candidates, dtype=torch.int32)
                expected_indices[max(count, 1) :] = -1
                torch.testing.assert_close(indices[output, 0, 0], expected_indices, rtol=0, atol=0)
                if count:
                    actual_rows = packed[request if sharing else output, :count]
                    torch.testing.assert_close(actual_rows, rows[request, valid], rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 8, 16])
@torch.inference_mode()
def test_draft_add_rms_preserves_rounded_residual_and_inputs(batch):
    torch.manual_seed(1024)
    hidden = torch.randn(batch * 6, 4096, dtype=torch.bfloat16, device="npu")
    residual = torch.randn_like(hidden)
    weight = torch.randn(4096, dtype=torch.bfloat16, device="npu")
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    h, r, w = hidden.cpu(), residual.cpu(), weight.cpu()
    expected_residual = (h.float() + r.float()).to(h.dtype)
    values = expected_residual.float()
    expected_norm = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6) * w.float()).to(h.dtype)
    normalized, updated = rounded_add_rms_norm(hidden, residual, norm)
    torch.testing.assert_close(updated.cpu(), expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(normalized.cpu(), expected_norm, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(hidden.cpu(), h, rtol=0, atol=0)
    torch.testing.assert_close(residual.cpu(), r, rtol=0, atol=0)
