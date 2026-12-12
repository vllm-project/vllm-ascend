# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMMetadataBuilder as Builder,
)
from vllm_ascend.attention.gdn_recoverssm_metadata import (
    prepare_mega_prefill_pages,
)


def test_prefill_pages_own_scheduler_storage():
    slots = torch.tensor([7, 3], dtype=torch.int32)
    starts = torch.tensor([0, 4, 5], dtype=torch.int32)
    pages = prepare_mega_prefill_pages(slots, starts)
    slots.fill_(99)
    starts.fill_(99)
    assert pages.slots.tolist() == [7, 3]
    assert pages.starts.tolist() == [0, 4, 5]
    assert pages.token_indices is None


@pytest.mark.parametrize("offsets", [[1, 4, 5], [0, 5, 4], [0, 4]])
def test_prefill_rejects_invalid_offsets(offsets):
    with pytest.raises(ValueError, match="query offsets"):
        prepare_mega_prefill_pages(torch.tensor([7, 3]), torch.tensor(offsets))


def test_prefill_omits_null_and_empty_slots():
    pages = prepare_mega_prefill_pages(torch.tensor([7, 0, 8, 3]), torch.tensor([0, 2, 5, 5, 8]))
    assert pages.slots.tolist() == [7, 3]
    assert pages.starts.tolist() == [0, 2, 5]
    assert pages.request_indices.tolist() == [0, 3]
    assert pages.token_indices.tolist() == [0, 1, 5, 6, 7]


def test_prefill_all_null_slots_leave_the_cache_untouched():
    pages = prepare_mega_prefill_pages(torch.tensor([0, -1]), torch.tensor([0, 1, 2]))
    assert pages.slots.numel() == pages.token_indices.numel() == 0
    assert pages.starts.tolist() == [0]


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


def test_decode_uses_stable_global_slots_across_batches():
    builder = NS(
        use_full_cuda_graph=True,
        spec_state_indices_tensor=torch.zeros((5, 4), dtype=torch.int32),
        _mega_decode_graph_pages=None,
    )
    first = decode_metadata()
    Builder._prepare_mega_decode_pages(builder, first)
    assert first.mega_decode_page_ids.tolist() == [7, 3]
    ptr = first.mega_decode_page_ids.data_ptr()
    second = decode_metadata()
    second.spec_state_indices_tensor[:, 0] = torch.tensor([19, 0, 0])
    second.num_spec_decodes = 1
    Builder._prepare_mega_decode_pages(builder, second)
    assert second.mega_decode_page_ids.data_ptr() == ptr
    assert second.mega_decode_page_ids.tolist() == [19]
    assert first.mega_decode_page_ids.tolist() == [19, 0]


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
