# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Replay/parity tests for the ACL-graph rejection sampler.

Mirrors the pinned upstream fixture pattern of
``tests/v1/worker/test_gpu_rejection_sampler_chunking.py``: the batch is
verified in two chunks against a small logits cap, and the chunked results
must match a single full-batch eager run bit-exactly, with every chunk
going through the real ACL-graph dispatch (capture once, replay per chunk).
The draft input uses the unsharded ``DraftLogitsCache`` object MRV2 passes,
so the test exercises the production dispatch rather than the raw-tensor
shortcut.
"""

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as rsu

try:
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def _npu_available() -> bool:
    # Importing torch_npu registers the npu device namespace; ask it directly
    # instead of the vLLM platform proxy, which is unresolved in a bare
    # pytest process.
    return torch_npu is not None and torch.npu.is_available()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="Requires NPU")

STEPS = 3
VOCAB = 64
MAX_REQS = 4


def _make_batch(seed: int):
    """Fixed logits so greedy verification is deterministic."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    num_logits = MAX_REQS * (STEPS + 1)
    target_logits = torch.randn(num_logits, VOCAB, dtype=torch.float32, generator=g).npu()
    draft_logits = torch.randn(MAX_REQS, STEPS, VOCAB, dtype=torch.float32, generator=g).npu()
    draft_sampled = torch.randint(0, VOCAB, (num_logits,), dtype=torch.int64, generator=g).npu()
    cu_num_logits = torch.arange(0, num_logits + 1, STEPS + 1, dtype=torch.int32).npu()
    pos = torch.arange(num_logits, dtype=torch.int64).npu()
    idx_mapping = torch.arange(MAX_REQS, dtype=torch.int32).npu()
    expanded_idx_mapping = (torch.repeat_interleave(torch.arange(MAX_REQS, dtype=torch.int32), STEPS + 1)).npu()
    expanded_local_pos = torch.tile(torch.arange(STEPS + 1, dtype=torch.int32), (MAX_REQS,)).npu()
    temperature = torch.zeros(MAX_REQS, dtype=torch.float32).npu()
    seed = torch.arange(MAX_REQS, dtype=torch.int64).npu()
    return (
        target_logits,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
    )


def _call_rejection_sample(args, draft_logits):
    (
        target_logits,
        _draft_values,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
    ) = args
    return rsu.rejection_sample(
        target_logits,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
        STEPS,
        use_entropy_verify=False,
    )


def _slice_chunk(args, cu_np, start_req: int, end_req: int):
    """Cut one request range out of the batch, as the upstream chunking does."""
    (
        target_logits,
        _draft_values,
        draft_sampled,
        _cu,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
    ) = args
    lo = int(cu_np[start_req])
    hi = int(cu_np[end_req])
    chunk_cu = cu_np[start_req : end_req + 1] - lo
    return (
        target_logits[lo:hi],
        None,  # draft values are supplied separately as the cache object
        draft_sampled[lo:hi],
        torch.from_numpy(chunk_cu.copy()).npu(),
        pos[lo:hi],
        idx_mapping[start_req:end_req],
        expanded_idx_mapping[lo:hi],
        expanded_local_pos[lo:hi],
        temperature,
        seed,
    )


@pytest.fixture(autouse=True)
def _reset_graph_manager():
    manager = rsu._SAMPLER_ACLGRAPH
    manager._disabled = False
    manager._graph = None
    yield
    manager._disabled = False
    manager._graph = None


def _assert_parity(sampled, num_sampled, ref_sampled, ref_num_sampled):
    """Compare on the valid prefix: `sampled` rows are defined only up to
    `num_sampled[r]`, the tail is uninitialized on the eager path."""
    assert torch.equal(num_sampled, ref_num_sampled)
    for r in range(num_sampled.shape[0]):
        k = int(num_sampled[r])
        assert torch.equal(sampled[r, :k], ref_sampled[r, :k])


def test_chunked_replays_match_full_batch_eager(monkeypatch):
    args = _make_batch(seed=7)
    cu_np = np.arange(0, MAX_REQS * (STEPS + 1) + 1, STEPS + 1, dtype=np.int32)
    draft_cache = DraftLogitsCache(MAX_REQS, STEPS, VOCAB, dtype=torch.float32, fill=0.0, device="npu")
    draft_cache.values.copy_(args[1])

    # Eager reference: disable the graph and verify the full batch once.
    rsu._SAMPLER_ACLGRAPH._disabled = True
    eager_sampled, eager_num_sampled = _call_rejection_sample(args, draft_cache)

    # Graph path: re-enable, count the dispatches, verify in two chunks.
    rsu._SAMPLER_ACLGRAPH._disabled = False
    fill_calls = []
    real_fill = rsu._RejectionSamplerAclGraph._fill_static_inputs

    def counting_fill(self, *a, **kw):
        fill_calls.append(1)
        return real_fill(self, *a, **kw)

    monkeypatch.setattr(rsu._RejectionSamplerAclGraph, "_fill_static_inputs", counting_fill)

    # A small cap splits the 4-request batch after the third request.
    chunks = []
    for start, end in ((0, 3), (3, MAX_REQS)):
        chunks.append(_slice_chunk(args, cu_np, start, end))
    chunk_results = [_call_rejection_sample(chunk, draft_cache) for chunk in chunks]
    sampled = torch.cat([r[0] for r in chunk_results])
    num_sampled = torch.cat([r[1] for r in chunk_results])

    # Capture happens on the first chunk (one fill), then every chunk fills
    # before its replay: one fill per chunk in total.
    assert rsu._SAMPLER_ACLGRAPH._graph is not None
    assert not rsu._SAMPLER_ACLGRAPH._disabled
    assert len(fill_calls) == len(chunks)

    # Chunked replay must reproduce the eager full batch bit-exactly,
    # including after the second chunk (guards against a later chunk
    # overwriting an earlier chunk's results). Only the valid prefix of each
    # row is defined; the eager tail is uninitialized memory.
    _assert_parity(sampled, num_sampled, eager_sampled, eager_num_sampled)


def test_capture_failure_falls_back_to_eager(monkeypatch):
    args = _make_batch(seed=11)
    draft_cache = DraftLogitsCache(MAX_REQS, STEPS, VOCAB, dtype=torch.float32, fill=0.0, device="npu")
    draft_cache.values.copy_(args[1])

    def broken_fill(*a, **kw):
        raise RuntimeError("forced capture failure")

    monkeypatch.setattr(rsu._RejectionSamplerAclGraph, "_fill_static_inputs", broken_fill)
    sampled, num_sampled = _call_rejection_sample(args, draft_cache)
    assert rsu._SAMPLER_ACLGRAPH._disabled
    assert rsu._SAMPLER_ACLGRAPH._graph is None

    rsu._SAMPLER_ACLGRAPH._disabled = True
    eager_sampled, eager_num_sampled = _call_rejection_sample(args, draft_cache)
    _assert_parity(sampled, num_sampled, eager_sampled, eager_num_sampled)
