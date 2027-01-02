# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMMetadataBuilder as Builder,
)


def decode_metadata():
    return NS(
        num_spec_decodes=2,
        spec_state_indices_tensor=torch.tensor([[7, 11], [3, 12], [0, 0]], dtype=torch.int32)[:, :1],
        num_prefills=0,
        num_decodes=0,
        num_prefill_tokens=0,
        num_decode_tokens=0,
        num_spec_decode_tokens=5,
        spec_token_indx=torch.arange(5),
        non_spec_token_indx=None,
    )


@pytest.mark.parametrize("case", ["mixed", "padded_tokens", "padded_requests", "empty_request"])
def test_decode_padding_and_mixed_batches_skip_fast_path(case):
    meta = decode_metadata()
    batch = NS(num_reqs=2, num_actual_tokens=5, query_start_loc_cpu=torch.tensor([0, 4, 5]))
    if case == "mixed":
        meta.num_prefills = 1
    elif case == "padded_tokens":
        batch.num_actual_tokens = 6
    elif case == "padded_requests":
        batch.num_reqs = 3
    else:
        batch.query_start_loc_cpu = torch.tensor([0, 5, 5])
    Builder._mark_mega_decode_contiguous(meta, batch)
    assert not getattr(meta, "mega_decode_tokens_contiguous", False)
