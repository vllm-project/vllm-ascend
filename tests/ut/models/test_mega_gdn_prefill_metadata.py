# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode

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


@pytest.mark.parametrize(
    "variant",
    ["exact", "padding", "token_padding", "request_padding", "mixed", "null_page", "duplicate_page", "uncaptured"],
)
def test_prefill_graph_metadata_requires_supported_pure_batch(variant):
    slots = [7, 3]
    builder = NS(
        spec_state_indices_tensor=torch.empty(2, dtype=torch.int32),
        _mega_prefill_graph_buffers={},
        vllm_config=NS(
            compilation_config=NS(cudagraph_mode=CUDAGraphMode.PIECEWISE, cudagraph_capture_sizes=[8]),
            scheduler_config=NS(max_num_seqs=4),
        ),
    )
    meta = NS(
        num_prefills=2,
        num_prefill_tokens=8,
        num_decodes=int(variant == "mixed"),
        num_spec_decodes=0,
        checkpoint=None,
        non_spec_token_indx=None,
        prefill_has_initial_state=torch.zeros(2, dtype=torch.bool),
        mega_prefill_graph={},
    )
    batch = NS(num_actual_tokens=8, num_input_tokens=8, num_reqs=3 if variant == "padding" else 2)
    if variant == "token_padding":
        meta.num_prefill_tokens = batch.num_actual_tokens = 7
    elif variant == "request_padding":
        meta.num_prefills = batch.num_reqs = 1
        meta.prefill_has_initial_state = meta.prefill_has_initial_state[:1]
        slots = [7]
    elif variant == "null_page":
        slots[1] = 0
    elif variant == "duplicate_page":
        slots[1] = slots[0]
    elif variant == "uncaptured":
        meta.num_prefill_tokens = batch.num_actual_tokens = batch.num_input_tokens = 9
    meta.mega_prefill_pages = prepare_mega_prefill_pages(
        torch.tensor(slots), torch.tensor([0, 3, meta.num_prefill_tokens] if len(slots) == 2 else [0, 8])
    )

    actual_reqs = 3 if variant == "padding" else batch.num_reqs
    Builder._prepare_mega_prefill_graph_metadata(builder, meta, batch, actual_reqs)
    if variant == "exact":
        first = meta.mega_prefill_graph[8]
        meta.mega_prefill_graph.clear()
        assert first.max_slot == 7
        assert first.uploaded is False
        meta.mega_prefill_pages = prepare_mega_prefill_pages(torch.tensor([5, 9]), torch.tensor([0, 4, 8]))
        Builder._prepare_mega_prefill_graph_metadata(builder, meta, batch, 2)
        assert meta.mega_prefill_graph[8].max_slot == 9
        assert meta.mega_prefill_graph[8].buffers is first.buffers
    elif variant in {"token_padding", "request_padding"}:
        assert meta.mega_prefill_graph[8].buffers.slots.numel() == meta.num_prefills
    else:
        assert not meta.mega_prefill_graph
        assert not builder._mega_prefill_graph_buffers
