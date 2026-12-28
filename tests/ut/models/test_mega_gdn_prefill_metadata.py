# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNAttentionMetadataBuilder,
    GDNAttentionMetadata,
    MegaPrefillGraphPool,
    PendingMegaPrefillPages,
    prepare_mega_prefill_pages,
)
from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMMetadataBuilder as Builder,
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
    [
        "exact",
        "padding",
        "token_padding",
        "request_padding",
        "mixed",
        "null_page",
        "duplicate_page",
        "uncaptured",
        "capture",
        "short_slots",
        "short_offsets",
        "wrong_end",
    ],
)
def test_prefill_graph_metadata_requires_supported_pure_batch(monkeypatch, variant):
    builder = Builder.__new__(Builder)
    builder.use_spec_decode = False
    builder._capturing = variant == "capture"
    builder.spec_state_indices_tensor = torch.empty(4, dtype=torch.int32)
    builder._mega_prefill_graph_pool = MegaPrefillGraphPool()
    builder._mega_prefill_graph_buffers = {}
    builder.vllm_config = NS(
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.PIECEWISE, cudagraph_capture_sizes=[8]),
        scheduler_config=NS(max_num_seqs=4),
    )
    tokens = {"token_padding": 7, "uncaptured": 9}.get(variant, 8)
    requests = 3 if variant == "request_padding" else 2
    parent = GDNAttentionMetadata(
        num_prefills=requests,
        num_prefill_tokens=tokens,
        num_decodes=int(variant == "mixed"),
        num_decode_tokens=int(variant == "mixed"),
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=tokens,
    )
    slots = {"short_slots": [7], "duplicate_page": [7, 7], "null_page": [7, 0]}.get(variant, [7, 3, 5][:requests])
    parent.prefill_state_indices = torch.tensor(slots, dtype=torch.int32)
    parent.prefill_has_initial_state = torch.zeros(requests, dtype=torch.bool)
    parent.checkpoint = None
    monkeypatch.setattr(AscendGDNAttentionMetadataBuilder, "build", lambda *args, **kwargs: parent)
    monkeypatch.setattr(torch.ops.vllm, "ascend_mega_gdn_prefill_with_output", object(), raising=False)
    starts = [0, 3, 5][:requests] + [tokens]
    if variant == "short_offsets":
        starts.pop()
    elif variant == "wrong_end":
        starts[-1] -= 1
    batch = NS(
        num_actual_tokens=tokens,
        num_input_tokens=tokens,
        num_reqs=3 if variant == "padding" else requests,
        slot_mapping=torch.empty(max(8, tokens)),
        query_start_loc_cpu=torch.tensor(starts),
    )
    meta = builder.build(0, batch, num_actual_reqs=batch.num_reqs)
    if variant == "exact":
        first = meta.mega_prefill_graph[8]
        assert first.max_slot == 7
        assert first.uploaded is False
        parent.prefill_state_indices.copy_(torch.tensor([5, 9]))
        second = builder.build(0, batch, num_actual_reqs=2).mega_prefill_graph[8]
        assert second.max_slot == 9
        assert second.buffers is first.buffers
        builder.vllm_config.compilation_config.cudagraph_capture_sizes.append(16)
        batch.slot_mapping = torch.empty(16)
        larger = builder.build(0, batch, num_actual_reqs=2).mega_prefill_graph[16]
        assert larger.buffers is not first.buffers
        assert larger.buffers.pool is first.buffers.pool
    elif variant in {"token_padding", "request_padding"}:
        assert meta.mega_prefill_graph[8].buffers.slots.numel() == (4 if requests == 3 else 2)
    else:
        if variant in {"capture", "mixed", "short_slots", "short_offsets", "wrong_end"}:
            assert meta.mega_prefill_pages is None
        assert not meta.mega_prefill_graph
        assert not builder._mega_prefill_graph_buffers


def test_pending_prefill_pages_wait_before_filtering_and_graph_setup():
    slots = torch.zeros(2, dtype=torch.int32)
    starts = torch.tensor([0, 3, 5], dtype=torch.int32)
    calls = []

    def complete_copy():
        calls.append("wait")
        slots[1] = 9

    def prepare_graph(meta):
        assert meta.mega_prefill_pages.slots.tolist() == [9]
        calls.append("graph")

    pending = PendingMegaPrefillPages(slots, starts, slots.device, NS(synchronize=complete_copy), prepare_graph)
    meta = NS(mega_prefill_pages=pending)
    pages = pending.finish(meta)
    assert meta.mega_prefill_pages is pages
    assert pages.token_indices.tolist() == [3, 4]
    assert calls == ["wait", "graph"]


def test_mega_prefill_pool_is_shared_only_on_its_replay_stream(monkeypatch):
    handles = iter([(1, 0), (2, 0)])
    stream = NS(npu_stream=10)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: stream, raising=False)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: next(handles), raising=False)
    device = torch.device("cpu", 0)
    pool = MegaPrefillGraphPool()
    assert pool.acquire(device) == (1, 0)
    assert pool.acquire(device) == (1, 0)
    assert pool.acquire(torch.device("cpu", 1)) is None
    stream.npu_stream = 11
    assert pool.acquire(device) is None
    assert MegaPrefillGraphPool().acquire(device) == (2, 0)
    stream.npu_stream = 10
    assert pool.acquire(device) == (1, 0)
