# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify processed target masks at the MRV2 chunk seam, including replacements and bonus tokens."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.sampling_mask import sampling_mask_from_logits_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.worker.v2.sample.logprob import compute_topk_scores
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


def _make_batch(device):
    # Persistent state order differs from batch order on both sides of the cut.
    mapping = np.array([2, 0, 3, 1], np.int32)
    cu: np.ndarray = np.arange(0, 17, 4, dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=4,
        cu_num_logits_np=cu,
        cu_num_logits=torch.tensor(cu, device=device),
        idx_mapping_np=mapping,
        idx_mapping=torch.tensor(mapping, device=device),
        expanded_idx_mapping=torch.tensor(mapping.repeat(4), device=device),
        expanded_local_pos=torch.arange(4, dtype=torch.int32, device=device).repeat(4),
        seq_lens_cpu_upper_bound=torch.full((4,), 16, dtype=torch.int32, device="cpu"),
    )
    # Distinct uniform supports make even the sampled logprobs position-specific.
    # A finite background distinguishes raw from processed logits.
    raw = torch.full((16, 8192), -4.0, device="cpu")
    for i, row in enumerate(raw):
        row[i % 4] = 0
        row[100 + i * 32 : 101 + i * 32 + i] = 0
    draft = torch.empty((4, 3, raw.shape[1]), device="cpu")
    proposed = raw.view(4, 4, -1)[:, :3]
    draft[mapping] = proposed.masked_fill(proposed < 0, -torch.inf)
    # p=q until the desired rejection. Swap one ID without changing the
    # partition function, so the positive residual has exactly one token.
    for r in range(3):
        reject_row = 4 * r + r
        raw[reject_row, r] = -4
        raw[reject_row, -1 - r] = 0
    return batch, raw, draft.to(device)


def _check_replay(device):
    batch, raw, draft = _make_batch(device)
    target = raw.masked_fill(raw < 0, -torch.inf)
    logits = raw.to(device)
    proposals = torch.tensor([0, 0, 1, 2] * 4, dtype=torch.int64, device=device)
    positions = torch.arange(16, dtype=torch.int32, device=device)
    temperature = SimpleNamespace(gpu=torch.ones(4, device=device))
    states = SimpleNamespace(
        temperature=temperature,
        draft_temperature=temperature,
        seeds=SimpleNamespace(gpu=torch.arange(4, dtype=torch.int64, device=device)),
        top_k=SimpleNamespace(np=np.full(4, 20, np.int32)),
    )
    chunks = []

    def process(x, *_):
        chunks.append(len(x))
        return x.masked_fill(x < 0, -torch.inf)

    sampler = SimpleNamespace(
        sampling_states=states,
        logprobs_mode="processed_logprobs",
        logprob_token_ids_state=None,
        trace_replay_state=None,
        use_fp64_gumbel=False,
        may_mask_logits=np.ones(4, dtype=bool),
        apply_sampling_params=process,
    )
    config = SimpleNamespace(
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
    )
    verifier = rs.RejectionSampler(sampler, config, device)
    reference = None
    for limit in (16, 8):
        for enabled in (False, True):
            sampler.return_sampling_mask = enabled
            chunks.clear()
            before = torch.npu.get_rng_state().clone()
            sampled, live, scores, masks = verifier._verify_in_chunks(
                logits, batch, draft, proposals, positions, limit, (0, 0)
            )
            # The next verification uses the same request seeds at new positions.
            following = verifier._verify_in_chunks(logits, batch, draft, proposals, positions + 16, limit, None)
            assert chunks == [limit] * (32 // limit)
            lengths = live.cpu().numpy()
            np.testing.assert_array_equal(lengths, [1, 2, 3, 4])
            np.testing.assert_array_equal(following[1].cpu().numpy(), lengths)
            assert (masks is not None) == enabled
            assert (following[3] is not None) == enabled
            assert torch.equal(before, torch.npu.get_rng_state())
            lp = scores.tolists()
            csr = masks.tolists(lengths) if enabled else None
            if enabled:
                assert csr.cu_num_generated_tokens == [0, 1, 3, 6, 10]
            observed = []
            for r, n in enumerate(lengths.tolist()):
                tokens = sampled[r, :n].tolist()
                assert tokens[:r] == list(range(r))
                if r < 3:
                    assert tokens[r] == raw.shape[1] - 1 - r
                # Slice each representation by its own request boundaries.
                local = lp.slice_request(r, n)
                np.testing.assert_array_equal(
                    local.logprob_token_ids[:, 0], tokens, err_msg=f"score token IDs for request {r}"
                )
                rows = target[4 * r : 4 * r + n]
                expected = [torch.where(row.isfinite())[0].tolist() for row in rows]
                if enabled:
                    assert csr.slice_request(r, n).to_nested_list() == expected, f"target mask for request {r}"
                expected_scores = rows.double().log_softmax(1)[range(n), tokens].numpy()
                assert np.isfinite(expected_scores).all()
                np.testing.assert_allclose(
                    local.logprobs[:, 0],
                    expected_scores,
                    atol=1e-4,
                    rtol=1e-5,
                    err_msg=f"target logprob for request {r}",
                )
                observed.append(
                    (
                        tokens,
                        following[0][r, :n].tolist(),
                        local.logprobs.tobytes(),
                        local.sampled_token_ranks.tobytes(),
                    )
                )
            if reference is None:
                reference = observed
            assert observed == reference


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_rejection_sampling_mask():
    """Request r accepts r drafts, then emits a replacement or (r=3) a bonus."""
    init_device_properties_triton()
    # Bind the three actual NPU operators locally, without global worker setup.
    with (
        patch.object(rs, "rejection_sample", partial(rejection_sample, use_entropy_verify=False)),
        patch.object(rs, "compute_topk_scores", compute_topk_scores),
        patch.object(rs.SamplingMaskTensors, "from_logits", staticmethod(sampling_mask_from_logits_npu)),
    ):
        _check_replay(torch.device("npu"))
