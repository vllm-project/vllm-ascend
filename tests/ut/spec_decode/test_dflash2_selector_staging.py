"""Selector input staging for the DFlash2 V1 proposer.

``ACLGraphWrapper`` replays an ACL graph with the input pointers recorded at
capture time, so the independently compiled ``CandidateSelector`` must always be
fed from buffers whose addresses never change. These tests pin the allocation
gate and the address/value contract on CPU.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.worker.v1.spec_decode.dflash2_proposer import AscendDflash2Proposer


def _make_proposer(
    *,
    use_cuda_graph: bool = True,
    cudagraph_mode: str = "PIECEWISE",
    max_batch_size: int = 4,
    num_steps: int = 8,
    top_k: int = 16,
    hidden_size: int = 32,
) -> AscendDflash2Proposer:
    """Build a proposer shell without running the heavyweight ``__init__``."""
    proposer = AscendDflash2Proposer.__new__(AscendDflash2Proposer)
    proposer.device = torch.device("cpu")
    proposer.dtype = torch.float32
    proposer.hidden_size = hidden_size
    proposer.max_batch_size = max_batch_size
    proposer.num_speculative_tokens = num_steps
    proposer.selector_top_k = top_k
    proposer.use_cuda_graph = use_cuda_graph
    proposer.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(has_piecewise_cudagraphs=lambda: cudagraph_mode == "PIECEWISE")
    )
    proposer.input_ids = torch.zeros(max_batch_size * (1 + num_steps), dtype=torch.int64)
    proposer._selector_input_buffers = proposer._allocate_selector_input_buffers()
    return proposer


def _inputs(proposer, num_reqs: int, num_steps: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    top_k = proposer.selector_top_k
    candidate_ids = torch.randint(0, 100, (num_reqs, num_steps, top_k), generator=generator, dtype=torch.int64)
    unary_logits = torch.randn(num_reqs, num_steps, top_k, generator=generator)
    hidden = torch.randn(num_reqs, num_steps, proposer.hidden_size, generator=generator)
    anchor_token_ids = torch.randint(0, 100, (num_reqs,), generator=generator, dtype=torch.int64)
    return candidate_ids, unary_logits, hidden, anchor_token_ids


@pytest.mark.parametrize(
    ("use_cuda_graph", "cudagraph_mode", "expect_buffers"),
    [
        (True, "PIECEWISE", True),
        (True, "FULL", False),
        (True, "NONE", False),
        (False, "PIECEWISE", False),
    ],
)
def test_buffers_allocated_only_for_piecewise_graph(use_cuda_graph, cudagraph_mode, expect_buffers):
    proposer = _make_proposer(use_cuda_graph=use_cuda_graph, cudagraph_mode=cudagraph_mode)
    assert (proposer._selector_input_buffers is not None) is expect_buffers


def test_buffers_match_selector_input_layout():
    proposer = _make_proposer()
    candidate_ids, unary_logits, hidden, anchor = proposer._selector_input_buffers
    expected = (proposer.max_batch_size, proposer.num_speculative_tokens, proposer.selector_top_k)
    assert tuple(candidate_ids.shape) == expected
    assert tuple(unary_logits.shape) == expected
    assert tuple(hidden.shape) == (*expected[:2], proposer.hidden_size)
    assert tuple(anchor.shape) == (proposer.max_batch_size,)
    assert candidate_ids.dtype == torch.int64
    assert unary_logits.dtype == torch.float32
    assert anchor.dtype == proposer.input_ids.dtype


def test_staged_addresses_stay_stable_and_values_are_refreshed():
    proposer = _make_proposer()
    first = proposer._stage_selector_inputs(*_inputs(proposer, 2, 8, seed=0))
    second = proposer._stage_selector_inputs(*_inputs(proposer, 2, 8, seed=1))

    for before, after in zip(first, second, strict=True):
        assert before.data_ptr() == after.data_ptr(), "selector inputs must keep their address"

    expected = _inputs(proposer, 2, 8, seed=1)
    for staged, fresh in zip(second, expected, strict=True):
        torch.testing.assert_close(staged, fresh)


def test_staging_slices_to_actual_batch_and_steps():
    """Dynamic speculative decoding schedules fewer steps than the capacity."""
    proposer = _make_proposer(max_batch_size=4, num_steps=8)
    candidate_ids, unary_logits, hidden, anchors = proposer._stage_selector_inputs(*_inputs(proposer, 1, 3, seed=2))
    assert tuple(candidate_ids.shape) == (1, 3, proposer.selector_top_k)
    assert tuple(unary_logits.shape) == (1, 3, proposer.selector_top_k)
    assert tuple(hidden.shape) == (1, 3, proposer.hidden_size)
    assert tuple(anchors.shape) == (1,)
    # The slice is a view of the persistent buffer, so the address is unchanged.
    assert candidate_ids.data_ptr() == proposer._selector_input_buffers[0].data_ptr()


@pytest.mark.parametrize(("num_reqs", "num_steps"), [(5, 8), (4, 9)])
def test_staging_rejects_inputs_larger_than_capacity(num_reqs, num_steps):
    proposer = _make_proposer(max_batch_size=4, num_steps=8)
    with pytest.raises(ValueError, match="staging buffers are too small"):
        proposer._stage_selector_inputs(*_inputs(proposer, num_reqs, num_steps, seed=3))


def test_eager_path_is_zero_copy():
    proposer = _make_proposer(use_cuda_graph=False)
    inputs = _inputs(proposer, 2, 8, seed=4)
    staged = proposer._stage_selector_inputs(*inputs)
    for before, after in zip(inputs, staged, strict=True):
        assert before is after
