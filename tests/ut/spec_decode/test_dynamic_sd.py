# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression tests for the dynamic speculative-decoding schedule helpers."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.watermarking.spec_decode import DraftWatermarker
from vllm.v1.worker.gpu import cudagraph_utils as upstream_cg_mod
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as upstream_av_mod
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream_dflash_mod
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.ops.triton.spec_decode.dflash_candidate_sampler as dflash_cand_mod
import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as dflash_aclgraph_mod
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as ascend_dflash_mod
import vllm_ascend.worker.v2.spec_decode.dflash2.speculator as ascend_dflash2_mod
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as ascend_dspark_mod
from vllm_ascend.models.qwen3_dflash2 import _score_edges
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator


def _make_lookup(
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]],
    vllm_max_batch_size: int = 256,
    vllm_num_speculative_tokens: int = 3,
) -> list[int]:
    return build_dynamic_sd_schedule_lookup(
        num_speculative_tokens_per_batch_size=num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=vllm_max_batch_size,
        vllm_num_speculative_tokens=vllm_num_speculative_tokens,
    )


@pytest.mark.parametrize(
    ("batch_size", "expected_num_spec_tokens"),
    [
        (0, 0),
        (1, 3),
        (16, 3),
        (17, 3),
        (31, 3),
        (32, 2),
        (128, 2),
        (129, 2),
        (255, 2),
        (256, 0),
    ],
)
def test_dynamic_sd_schedule_boundaries_and_gaps(
    batch_size: int,
    expected_num_spec_tokens: int,
) -> None:
    """A gap inherits the speculative-token count from the prior range."""
    lookup = _make_lookup([(1, 16, 3), (32, 128, 2), (256, 256, 0)])

    assert lookup[batch_size] == expected_num_spec_tokens


def test_dynamic_sd_schedule_clamps_to_runtime_max() -> None:
    lookup = _make_lookup(
        [(1, 16, 4)],
        vllm_max_batch_size=16,
        vllm_num_speculative_tokens=3,
    )

    assert lookup[1:] == [3] * 16


@pytest.mark.parametrize(
    ("schedule", "error"),
    [
        ([(2, 16, 3)], "must start at 1"),
        ([(1, 16, 3), (16, 32, 2)], "non-overlapping and sorted"),
        ([(1, 16, -1)], "values must be >= 0"),
        ([], "must not be empty"),
    ],
)
def test_dynamic_sd_schedule_rejects_invalid_ranges(
    schedule: list[tuple[int, int, int]],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        _make_lookup(schedule)


def test_dynamic_sd_schedule_rejects_malformed_entry() -> None:
    with pytest.raises(ValueError, match="3-item sequence"):
        _make_lookup([(1, 16)])  # type: ignore[list-item]


def test_dynamic_sd_schedule_is_required() -> None:
    with pytest.raises(ValueError, match="is required"):
        build_dynamic_sd_schedule_lookup(
            num_speculative_tokens_per_batch_size=None,
            vllm_max_batch_size=256,
            vllm_num_speculative_tokens=5,
        )


def test_dynamic_sd_lookup_rejects_batch_size_above_max() -> None:
    lookup = _make_lookup([(1, 256, 3)])

    with pytest.raises(IndexError):
        _ = lookup[257]


def _make_dynamic_speculator(
    cls: type[Any],
    *,
    max_steps: int = 7,
    max_num_reqs: int = 64,
    schedule: list[tuple[int, int, int]] | None = None,
    sample_from_anchor: bool = False,
    dp_size: int = 1,
    attn_architecture: str | None = "GQA",
    model: object | None = None,
    context_kv_only: bool = False,
) -> Any:
    spec: Any = object.__new__(cls)
    spec.device = torch.device("cpu")
    spec.max_num_reqs = max_num_reqs
    spec.max_num_tokens = max_num_reqs * (max_steps + 1)
    spec.num_speculative_steps = max_steps
    spec.sample_from_anchor = sample_from_anchor
    spec.num_query_per_req = max_steps if sample_from_anchor else 1 + max_steps
    spec.dp_size = dp_size
    spec.context_kv_only = context_kv_only
    spec.pcp_manager = None
    spec.attn_architecture = attn_architecture
    spec.model = model if model is not None else SimpleNamespace()
    spec.sample_col = torch.arange(max_steps, dtype=torch.int32).repeat(max_num_reqs)
    spec.draft_tokens = torch.full((max_num_reqs, max_steps), -1, dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.zeros((max_num_reqs, max_steps), dtype=torch.float32)
    spec.speculative_config = SimpleNamespace(
        num_speculative_tokens=max_steps,
        num_speculative_tokens_per_batch_size=schedule,
        enforce_eager=False,
        uses_dynamic_speculative_decoding=lambda: schedule is not None,
    )
    spec._init_dynamic_draft_width()
    if issubclass(cls, AscendDSparkSpeculator):
        spec._step_cols = torch.arange(max_steps, dtype=torch.int32)
        spec._full_step_cols = spec._step_cols
        spec._anchor_idx = torch.arange(max_num_reqs, dtype=torch.int64) * spec.num_query_per_req
        spec._anchor_idxs = {
            spec._query_len_for_steps(k): torch.arange(max_num_reqs, dtype=torch.int64) * spec._query_len_for_steps(k)
            for k in spec._draft_block_steps
        }
        spec._anchor_idxs[spec._max_num_query_per_req] = spec._anchor_idx
    return spec


def test_dynamic_draft_width_schedule_query_lens_and_guards() -> None:
    schedule = [(1, 16, 7), (17, 48, 3), (49, 64, 1)]
    dflash = _make_dynamic_speculator(AscendDFlashSpeculator, schedule=schedule)
    assert dflash._can_narrow_draft_block() is True
    assert dflash._draft_decode_query_lens() == {8: 16, 4: 48, 2: 64}
    assert dflash._lmhead_tp_max_num_logits() == 64 * 8

    # Schedules omitting max_steps must still retain the max_query_len bucket for dummy/profile runs.
    dflash_omit_max = _make_dynamic_speculator(AscendDFlashSpeculator, max_steps=7, schedule=[(1, 32, 3), (33, 64, 1)])
    assert dflash_omit_max._draft_decode_query_lens() == {4: 32, 2: 64, 8: 64}

    # Narrowed finalize must zero trailing stale token columns beyond num_draft_steps.
    dflash._full_draft_tokens[:2].fill_(999)
    dflash._full_draft_tokens[:2, :3] = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.int32)
    finalized = dflash._finalize_narrowed_draft_outputs(dflash._full_draft_tokens[:2, :3], 3)
    assert finalized.shape == (2, 7)
    assert finalized[:, :3].tolist() == [[11, 12, 13], [21, 22, 23]]
    assert finalized[:, 3:].tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]

    dspark_anchor = _make_dynamic_speculator(AscendDSparkSpeculator, schedule=schedule, sample_from_anchor=True)
    assert dspark_anchor._can_narrow_draft_block() is True
    assert dspark_anchor._draft_decode_query_lens() == {7: 16, 3: 48, 1: 64}

    # DSA/SFA, model-fused sequential kernels, DP > 1, static SD, and all-zero schedules keep full width.
    dspark_dsa = _make_dynamic_speculator(
        AscendDSparkSpeculator, schedule=schedule, sample_from_anchor=True, attn_architecture=None
    )
    assert dspark_dsa._can_narrow_draft_block() is False
    assert dspark_dsa._draft_decode_query_lens() == {7: 64}

    dspark_fused = _make_dynamic_speculator(
        AscendDSparkSpeculator,
        schedule=schedule,
        sample_from_anchor=True,
        model=SimpleNamespace(sample_sequential=lambda *a: True),
    )
    assert dspark_fused._can_narrow_draft_block() is False

    dflash_dp = _make_dynamic_speculator(AscendDFlashSpeculator, schedule=schedule, dp_size=2)
    assert dflash_dp._can_narrow_draft_block() is False
    assert dflash_dp._draft_decode_query_lens() == {8: 64}

    dflash_static = _make_dynamic_speculator(AscendDFlashSpeculator, schedule=None)
    assert dflash_static._can_narrow_draft_block() is False
    assert dflash_static._draft_decode_query_lens() == {8: 64}

    dflash_zero = _make_dynamic_speculator(AscendDFlashSpeculator, schedule=[(1, 64, 0)])
    assert dflash_zero._can_narrow_draft_block() is False
    assert dflash_zero._draft_decode_query_lens() == {8: 64}

    dflash_ctx_only = _make_dynamic_speculator(AscendDFlashSpeculator, schedule=schedule, context_kv_only=True)
    assert dflash_ctx_only._can_narrow_draft_block() is False
    assert dflash_ctx_only._draft_decode_query_lens() == {8: 64}

    lilicorr = _make_dynamic_speculator(AscendLiLiCorrSpeculator, schedule=schedule)
    assert lilicorr._can_narrow_draft_block() is False
    assert lilicorr._draft_decode_query_lens() == {8: 64}
    from vllm_ascend.worker.v2.spec_decode.dspine.speculator import AscendDSpineSpeculator

    dspine = _make_dynamic_speculator(AscendDSpineSpeculator, schedule=schedule)
    assert dspine._can_narrow_draft_block() is False
    assert dspine._draft_decode_query_lens() == {8: 64}


@pytest.mark.parametrize(
    ("cls", "base_cls", "sample_from_anchor", "expected_q"),
    [
        (AscendDFlashSpeculator, DFlashSpeculator, False, 4),
        (AscendDSparkSpeculator, DSparkSpeculator, True, 3),
    ],
)
def test_propose_narrows_width_and_restores_state(monkeypatch, cls, base_cls, sample_from_anchor, expected_q) -> None:
    schedule = [(1, 2, 7), (3, 4, 3)]
    spec = _make_dynamic_speculator(
        cls, max_steps=7, max_num_reqs=4, schedule=schedule, sample_from_anchor=sample_from_anchor
    )
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(32, dtype=torch.int64))
    monkeypatch.setattr(
        cls,
        "attn_vllm_config",
        property(lambda self: SimpleNamespace(parallel_config=SimpleNamespace())),
    )
    monkeypatch.setattr(ascend_dspark_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(ascend_dspark_mod, "embedding_tp_enable", lambda: False)

    observed: list[tuple[int, int, tuple[int, ...], list[int], list[int] | None]] = []

    def fake_super_propose(self, input_batch, *args, **kwargs):
        anchor_head = self._anchor_idx[:2].tolist() if hasattr(self, "_anchor_idx") else None
        observed.append(
            (
                self.num_speculative_steps,
                self.num_query_per_req,
                tuple(self.draft_tokens.shape),
                self.sample_col[: 2 * self.num_speculative_steps].tolist(),
                anchor_head,
            )
        )
        if "raise" in args or kwargs.get("mm_inputs") == "raise":
            raise RuntimeError("boom")
        self.draft_tokens[: input_batch.num_reqs] = torch.arange(
            1, input_batch.num_reqs * self.num_speculative_steps + 1
        ).view(input_batch.num_reqs, self.num_speculative_steps)
        return self.draft_tokens[: input_batch.num_reqs]

    monkeypatch.setattr(base_cls, "propose", fake_super_propose)
    batch = SimpleNamespace(num_reqs=2, is_prefilling_np=torch.zeros(2, dtype=torch.bool).numpy())
    dummy_t = torch.zeros(2)

    out = spec.propose(
        batch,
        {},
        {},
        dummy_t,
        None,
        dummy_t,
        dummy_t,
        dummy_t,
        dummy_t,
        dummy_t,
        dummy_t,
        num_speculative_tokens=3,
    )
    assert observed[-1] == (3, expected_q, (4, 3), [0, 1, 2, 0, 1, 2], [0, 3] if sample_from_anchor else None)
    assert out.shape == (2, 7)
    assert out[:, :3].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert spec.num_speculative_steps == 7
    assert spec.num_query_per_req == (7 if sample_from_anchor else 8)
    assert spec.draft_tokens.shape == (4, 7)

    # Non-narrowed cases (K=0, bool, is_profile, dummy_run) keep max width.
    for kw in (
        {"num_speculative_tokens": 0},
        {"num_speculative_tokens": True},
        {"num_speculative_tokens": 3, "is_profile": True},
        {"num_speculative_tokens": 3, "dummy_run": True},
    ):
        spec.propose(batch, {}, {}, dummy_t, None, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, **kw)
        assert observed[-1][0] == 7

    with pytest.raises(RuntimeError, match="boom"):
        spec.propose(
            batch,
            {},
            {},
            dummy_t,
            None,
            dummy_t,
            dummy_t,
            dummy_t,
            dummy_t,
            dummy_t,
            dummy_t,
            mm_inputs="raise",
            num_speculative_tokens=3,
        )
    assert spec.num_speculative_steps == 7
    assert spec.num_query_per_req == (7 if sample_from_anchor else 8)


@pytest.mark.parametrize(
    ("cls", "base_cls", "sample_from_anchor"),
    [
        (AscendDFlashSpeculator, DFlashSpeculator, False),
        (AscendDSparkSpeculator, DSparkSpeculator, True),
    ],
)
def test_narrowed_propose_fills_unpredicted_confidences_for_k_growth_budget(
    monkeypatch, cls, base_cls, sample_from_anchor
) -> None:
    """K=1 -> K=3 growth must not inherit NaN or stale trailing confidences into verification budgeting."""
    schedule = [(1, 1, 3), (2, 4, 1)]
    spec = _make_dynamic_speculator(
        cls, max_steps=3, max_num_reqs=4, schedule=schedule, sample_from_anchor=sample_from_anchor
    )
    spec.enable_adaptive_verification = True
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(16, dtype=torch.int64))
    monkeypatch.setattr(
        cls,
        "attn_vllm_config",
        property(lambda self: SimpleNamespace(parallel_config=SimpleNamespace())),
    )
    monkeypatch.setattr(ascend_dspark_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(ascend_dspark_mod, "embedding_tp_enable", lambda: False)

    # Mark unwritten trailing columns with NaN on req 0 and stale low values on req 1.
    spec.draft_token_confidence_probs.fill_(float("nan"))
    spec.draft_token_confidence_probs[1, 1:] = 0.01

    def fake_super_propose(self, input_batch, *args, **kwargs):
        num_reqs = input_batch.num_reqs
        self.draft_tokens[:num_reqs] = 7
        # Narrowed K=1 view only updates column 0.
        self.draft_token_confidence_probs[:num_reqs] = 0.95
        return self.draft_tokens[:num_reqs]

    monkeypatch.setattr(base_cls, "propose", fake_super_propose)
    batch_k1 = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
        is_prefilling_np=np.zeros(2, dtype=bool),
    )
    dummy_t = torch.zeros(2)
    spec.propose(
        batch_k1, {}, {}, dummy_t, None, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, num_speculative_tokens=1
    )

    torch.testing.assert_close(
        spec.draft_token_confidence_probs[:2],
        torch.tensor([[0.95, 1.0, 1.0], [0.95, 1.0, 1.0]], dtype=torch.float32),
    )

    # Publish the K=1 snapshot through real AdaptiveVerificationManager.record_confidences()
    # across the ring-buffer delay, then grow K from 1 to 3 and verify the chosen budget.
    class _CpuSlot:
        def __init__(self, max_reqs: int, steps: int) -> None:
            self.gpu = torch.ones((max_reqs, steps), dtype=torch.float32)
            self.np: np.ndarray = np.ones((max_reqs, steps), dtype=np.float32)

        def copy_to_cpu(self) -> None:
            self.np[...] = self.gpu.numpy()

    class _NoopEvent:
        def synchronize(self) -> None:
            pass

        def record(self) -> None:
            pass

    class _NoopStream:
        def wait_stream(self, _other: Any) -> None:
            pass

    mgr = object.__new__(AdaptiveVerificationManager)
    mgr.req_states = SimpleNamespace(
        max_num_reqs=4,
        num_speculative_steps=3,
        max_num_batched_tokens=64,
        device=torch.device("cpu"),
        req_id_to_index={"r0": 0, "r1": 1},
        num_computed_tokens_np=np.array([10, 10, 0, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([10, 10, 0, 0], dtype=np.int32)),
    )
    mgr.num_speculative_steps = 3
    mgr.num_bonus_tokens = 1
    mgr._max_total_logits = 64
    mgr._confidence_probs = torch.ones((4, 3), dtype=torch.float32)
    mgr._stale_confidences = [_CpuSlot(4, 3), _CpuSlot(4, 3)]
    mgr._copy_events = [_NoopEvent(), _NoopEvent()]
    mgr._copy_stream = _NoopStream()
    mgr._pending_resets = [[], []]
    mgr._stale_idx = 0
    mgr.cost_tables = (np.full(5, 10.0), np.array([10.0 + 0.5 * t for t in range(65)]))

    monkeypatch.setattr(upstream_av_mod, "stream", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        upstream_av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda obj, src=0: obj),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: _NoopStream(), raising=False)
    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "current_stream", lambda *_a, **_kw: _NoopStream(), raising=False)

    # Step t (K=1): publish narrowed confidences into ring slot 0.
    mgr.record_confidences(spec.draft_token_confidence_probs, batch_k1)
    # Step t+1 (K=3): publish next step so slot 0 (the K=1 snapshot) becomes active for budgeting.
    batch_k3 = SimpleNamespace(num_reqs=1, idx_mapping=torch.tensor([0], dtype=torch.int64))
    mgr.record_confidences(torch.full((4, 3), 0.95, dtype=torch.float32), batch_k3)

    # Step t+2: K has grown to 3, reading the delayed K=1 snapshot from slot 0 (covering both NaN & stale rows).
    for slot, req_id in enumerate(("r0", "r1")):
        if vllm_version_is("0.35.0"):
            num_tokens = mgr.get_num_tokens({req_id: 4}, {req_id: [1, 2, 3]})
        else:
            num_tokens = mgr.get_num_tokens(
                np.array([4], dtype=np.int32),
                np.array([3], dtype=np.int32),
                np.array([slot], dtype=np.int32),
            )
        assert mgr._batch_budget is not None
        assert mgr._batch_budget[2] == 3
        assert num_tokens == 4


def test_aclgraph_multi_width_capture_and_run_fullgraph(monkeypatch) -> None:
    schedule = [(1, 2, 7), (3, 4, 3)]
    spec = _make_dynamic_speculator(AscendDFlashSpeculator, max_steps=7, max_num_reqs=4, schedule=schedule)
    spec.attn_backends = {"layer0": object}

    captured_init_lens: list[tuple[CUDAGraphMode, dict[int, int]]] = []

    class FakeMgr:
        def __init__(self, vllm_config, device, cudagraph_mode, decode_query_lens, speculator=None):
            self.speculator = speculator
            self.cudagraph_mode = cudagraph_mode
            captured_init_lens.append((cudagraph_mode, dict(decode_query_lens)))

    spec.vllm_config = None
    spec.attn_cg_support = SimpleNamespace(
        min_cg_support=AttentionCGSupport.UNIFORM_BATCH,
        min_cg_attn_backend="fake",
    )
    orig_upstream_mgr = upstream_dflash_mod.DFlashCudaGraphManager
    monkeypatch.setattr(ascend_dflash_mod, "DFlashAclGraphManager", FakeMgr)
    spec.update_stream = object()
    spec.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert captured_init_lens == [(CUDAGraphMode.FULL_DECODE_ONLY, {8: 2, 4: 4})]
    assert upstream_dflash_mod.DFlashCudaGraphManager is orig_upstream_mgr

    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = spec
    manager.max_num_reqs = 4
    manager.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    manager.decode_max_reqs = {4: 4, 8: 2}
    descs = [
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=16, num_reqs=4, uniform_token_count=4),
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=16, num_reqs=2, uniform_token_count=8),
    ]
    seen_prep: list[tuple[int, int]] = []
    seen_fwd: list[tuple[int, int, int, CUDAGraphMode]] = []

    def fake_prepare_capture(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        seen_prep.append((spec.num_query_per_req, spec.num_speculative_steps))
        return {}, {}

    monkeypatch.setattr(dflash_aclgraph_mod, "communicator_switch", nullcontext)
    monkeypatch.setattr(dflash_aclgraph_mod, "model_capture_wrapper", lambda *a: nullcontext())
    monkeypatch.setattr(dflash_aclgraph_mod, "_prepare_dflash_inputs_to_capture", fake_prepare_capture)
    # Exercise both 1-arg create_forward_fn(desc) and 2-arg warmup contracts.
    for capture_step, expected_modes in (
        (
            lambda create_fn, d: (create_fn(d)(CUDAGraphMode.NONE), create_fn(d)(CUDAGraphMode.FULL)),
            (CUDAGraphMode.NONE, CUDAGraphMode.FULL),
        ),
        (
            lambda create_fn, d: (
                create_fn(d, warmup=True)(CUDAGraphMode.NONE),
                create_fn(d, False)(CUDAGraphMode.NONE),
            ),
            (CUDAGraphMode.NONE, CUDAGraphMode.NONE),
        ),
    ):
        seen_prep.clear()
        seen_fwd.clear()
        monkeypatch.setattr(
            CudaGraphManager,
            "capture",
            lambda self, create_fn, desc, _step=capture_step: [_step(create_fn, d) for d in descs],
        )
        manager.capture(
            forward_fn=lambda nr, nt, _m, _s, _dp, cg_mode: seen_fwd.append(
                (nr, nt, spec.num_speculative_steps, cg_mode)
            ),
            input_buffers=SimpleNamespace(),
            block_tables=SimpleNamespace(),
            attn_groups=[],
            kv_cache_config=SimpleNamespace(),
            max_model_len=128,
            prepare_forward=lambda nr, meta: assert_width_matches(spec, nr),
        )
        assert seen_prep == [(4, 3), (4, 3), (8, 7), (8, 7)]
        assert seen_fwd == [
            (4, 16, 3, expected_modes[0]),
            (4, 16, 3, expected_modes[1]),
            (2, 16, 7, expected_modes[0]),
            (2, 16, 7, expected_modes[1]),
        ]
        assert spec.num_query_per_req == 8 and spec.num_speculative_steps == 7

    # Updatable-graph replay consumes the cached width-scoped metadata without rebuilding it.
    replay_meta = {"layer0": SimpleNamespace(query_len=4)}
    spec.draft_graph_replay_metadata = replay_meta
    replay_mock = MagicMock(return_value="ok")
    manager.graphs = {descs[0]: SimpleNamespace(tasks=[object()])}
    monkeypatch.setattr(manager, "_updatable_graph_replay", replay_mock)
    assert manager.run_fullgraph(descs[0]) == "ok"
    replay_mock.assert_called_once_with(descs[0], replay_meta)
    assert spec.num_query_per_req == 8

    # Non-updatable graphs key by BatchExecutionDescriptor so equal-token widths
    # (4x4=16 vs 2x8=16) replay distinct graphs without colliding.
    replayed: list[str] = []
    manager.graphs = {
        descs[0]: SimpleNamespace(replay=lambda: replayed.append("w4"), tasks=[]),
        descs[1]: SimpleNamespace(replay=lambda: replayed.append("w8"), tasks=[]),
    }
    monkeypatch.setattr(
        upstream_cg_mod,
        "get_offloader",
        lambda: SimpleNamespace(sync_prev_onload=lambda: None),
    )
    manager.run_fullgraph(descs[0])
    manager.run_fullgraph(descs[1])
    assert replayed == ["w4", "w8"]


def assert_width_matches(spec: AscendDFlashSpeculator, num_reqs: int) -> None:
    expected_steps = 3 if num_reqs == 4 else 7
    assert spec.num_speculative_steps == expected_steps
    assert spec.num_query_per_req == expected_steps + 1


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_dflash2_narrowed_score_and_generate_draft(monkeypatch, sample_from_anchor: bool) -> None:
    torch.manual_seed(0)
    num_reqs, max_steps, narrow_steps, top_k, rank = 2, 5, 2, 3, 4
    narrow_q = narrow_steps if sample_from_anchor else 1 + narrow_steps
    max_q = max_steps if sample_from_anchor else 1 + max_steps
    vocab_size = 16
    pred_table = torch.randn(vocab_size, rank)
    succ_table = torch.randn(vocab_size, rank)

    class FakeSelector:
        def __call__(self, cand_ids, unary, hidden, anchor):
            return _score_edges(pred_table, succ_table, cand_ids, unary, hidden, anchor, top_k)

    block_sizes: list[int] = []
    inner_model = SimpleNamespace(
        candidate_selector=FakeSelector(),
        set_draft_block_size=block_sizes.append,
    )
    spec = _make_dynamic_speculator(
        AscendDFlash2Speculator,
        max_steps=max_steps,
        max_num_reqs=4,
        schedule=[(1, 2, max_steps), (3, 4, narrow_steps)],
        sample_from_anchor=sample_from_anchor,
        model=SimpleNamespace(model=inner_model),
    )
    spec.top_k = top_k
    spec.enable_adaptive_verification = True
    input_ids = torch.full((4 * max_q,), 7, dtype=torch.int64)
    input_ids[: num_reqs * narrow_q] = 99
    input_ids[0], input_ids[narrow_q] = 11, 13
    spec.input_buffers = SimpleNamespace(input_ids=input_ids)
    cand_ids = torch.randint(0, vocab_size, (num_reqs, narrow_steps, top_k))
    unary = torch.randn(num_reqs, narrow_steps, top_k)
    hidden = torch.randn(num_reqs, narrow_steps, rank)

    with spec._draft_block_width(narrow_steps):
        narrow_scores = spec._score_candidates(cand_ids, unary, hidden)
    expected_scores = _score_edges(
        pred_table, succ_table, cand_ids, unary, hidden, torch.tensor([11, 13], dtype=torch.int64), top_k
    )
    torch.testing.assert_close(narrow_scores, expected_scores)

    # Narrowed and full-width dynamic-SD _generate_draft both update conv block size and
    # route through _sample_candidates_narrowed so both Triton kernels compile once at startup.
    spec.sample_indices = torch.arange(num_reqs * max_steps, dtype=torch.int64)
    spec.sample_idx_mapping = torch.arange(num_reqs, dtype=torch.int64).repeat_interleave(max_steps)
    spec.candidate_sampler = SimpleNamespace(scores=torch.zeros(4, max_steps, top_k))
    spec._run_model = lambda nt, *a: torch.randn(nt, rank)
    spec.model.compute_candidates = lambda h: (
        torch.zeros((h.shape[0], top_k), dtype=torch.int64),
        torch.zeros((h.shape[0], top_k), dtype=torch.float32),
    )
    narrowed_calls: list[tuple[int, int]] = []
    spec._sample_candidates_narrowed = lambda c, s, nr, ns: narrowed_calls.append((nr, ns))
    spec.acceptance_estimator = SimpleNamespace(num_speculative_steps=max_steps)
    adaptive_calls: list[tuple[int, int, int]] = []
    spec._maybe_predict_acceptance = lambda sc, idx, col: adaptive_calls.append(
        (sc.shape[0], col.shape[0], spec.acceptance_estimator.num_speculative_steps)
    )
    super_called: list[int] = []
    monkeypatch.setattr(
        DFlash2Speculator,
        "_generate_draft",
        lambda self, *a: super_called.append(self.num_speculative_steps),
    )

    with spec._draft_block_width(narrow_steps):
        spec._generate_draft(num_reqs, num_reqs * narrow_q, None, None, None)
    assert block_sizes == [narrow_q]
    assert narrowed_calls == [(num_reqs, narrow_steps)]
    assert adaptive_calls == [(num_reqs * narrow_steps, num_reqs * narrow_steps, narrow_steps)]
    assert spec.acceptance_estimator.num_speculative_steps == max_steps
    assert super_called == []

    # Dynamic-SD full-width pass (startup warmup / max-K serving) stays on _sample_candidates_narrowed.
    spec._generate_draft(num_reqs, num_reqs * max_q, None, None, None)
    assert block_sizes == [narrow_q, max_q]
    assert narrowed_calls == [(num_reqs, narrow_steps), (num_reqs, max_steps)]
    assert adaptive_calls[-1] == (num_reqs * max_steps, num_reqs * max_steps, max_steps)
    assert super_called == []

    # Static-SD DFlash2 delegates unchanged to upstream DFlash2Speculator._generate_draft.
    static_spec = _make_dynamic_speculator(
        AscendDFlash2Speculator,
        max_steps=max_steps,
        max_num_reqs=4,
        schedule=None,
        sample_from_anchor=sample_from_anchor,
        model=SimpleNamespace(model=inner_model),
    )
    static_spec._generate_draft(num_reqs, num_reqs * max_q, None, None, None)
    assert block_sizes == [narrow_q, max_q]
    assert super_called == [max_steps]


@pytest.mark.parametrize("num_reqs", [3, 5])
def test_draft_block_width_syncs_estimator_and_watermarker(num_reqs: int) -> None:
    max_steps, narrow_steps, vocab_size = 5, 2, 16
    spec = _make_dynamic_speculator(
        AscendDFlashSpeculator,
        max_steps=max_steps,
        max_num_reqs=8,
        schedule=[(1, 2, max_steps), (3, 8, narrow_steps)],
    )
    spec.acceptance_estimator = SimpleNamespace(num_speculative_steps=max_steps)

    class _FallbackWatermarker:
        context_width = 2

        def _try_sample_block(self, *args: Any, **kwargs: Any) -> None:
            # Mirrors NPU GumbelWatermarker fallback to DraftWatermarker.sample_block().
            return None

        def sample(
            self,
            logits: torch.Tensor,
            contexts: torch.Tensor,
            *,
            random_sampler: Any,
            skip_mask: torch.Tensor,
        ) -> Any:
            return SimpleNamespace(token_ids=logits.argmax(dim=-1))

    watermarker = DraftWatermarker(
        _FallbackWatermarker(),  # type: ignore[arg-type]
        max_num_reqs=8,
        device=torch.device("cpu"),
        num_speculative_steps=max_steps,
        deduplicate_contexts="none",
        deduplicate_contexts_max_history=None,
    )
    watermarker.state.contexts[:num_reqs] = torch.arange(num_reqs, dtype=torch.int64).unsqueeze(-1).repeat(1, 2)
    watermarker.state.enabled[:num_reqs] = True
    spec.draft_watermarker = watermarker

    # Distinct argmax per (req, step) detects both shape crashes (num_reqs=3, 6 % 5 != 0)
    # and silent cross-request reshape corruption (num_reqs=5, 10 % 5 == 0).
    expected_tokens = torch.tensor(
        [[(r * narrow_steps + s + 1) % vocab_size for s in range(narrow_steps)] for r in range(num_reqs)],
        dtype=torch.int64,
    )
    logits = torch.full((num_reqs, narrow_steps, vocab_size), -10.0)
    for r in range(num_reqs):
        for s in range(narrow_steps):
            logits[r, s, int(expected_tokens[r, s].item())] = 10.0

    idx_mapping = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int64), narrow_steps)
    temperature = torch.ones(8, dtype=torch.float32)
    seeds = torch.zeros(8, dtype=torch.int64)
    pos = torch.arange(num_reqs * narrow_steps, dtype=torch.int64)
    logits_cache = torch.zeros((8, max_steps, vocab_size), dtype=torch.float32)

    with spec._draft_block_width(narrow_steps):
        assert spec.acceptance_estimator.num_speculative_steps == narrow_steps
        assert spec.draft_watermarker.num_speculative_steps == narrow_steps
        sampled = spec.draft_watermarker.sample(
            logits.view(num_reqs * narrow_steps, vocab_size),
            idx_mapping,
            temperature,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=logits_cache,
            logits_cache_col=spec.sample_col[: num_reqs * narrow_steps],
            num_steps=narrow_steps,
        )

    assert sampled.view(num_reqs, narrow_steps).tolist() == expected_tokens.tolist()
    assert watermarker.state.contexts[:num_reqs].tolist() == expected_tokens.tolist()
    assert spec.acceptance_estimator.num_speculative_steps == max_steps
    assert spec.draft_watermarker.num_speculative_steps == max_steps

    with pytest.raises(RuntimeError, match="restore-check"), spec._draft_block_width(narrow_steps):
        assert spec.acceptance_estimator.num_speculative_steps == narrow_steps
        assert spec.draft_watermarker.num_speculative_steps == narrow_steps
        raise RuntimeError("restore-check")
    assert spec.acceptance_estimator.num_speculative_steps == max_steps
    assert spec.draft_watermarker.num_speculative_steps == max_steps


def test_dflash_candidate_sampler_specialization_contract() -> None:
    """Verify Triton constexpr naming, do_not_specialize, and pointer alignment controls."""
    repo_root = Path(__file__).resolve().parents[3]
    op_path = repo_root / "vllm_ascend/ops/triton/spec_decode/dflash_candidate_sampler.py"
    tree = ast.parse(op_path.read_text(encoding="utf-8"))
    kernels = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    expected_specs = {
        "_selector_walk_kernel_ascend": (
            {"BLOCK_K", "SAMPLE_PROBABILISTIC", "USE_FP64"},
            {"num_steps", "top_k", "tokens_stride"},
        ),
        "_cache_draft_logits_kernel_ascend": (
            {"BLOCK_K"},
            {"draft_logits_stride_0", "draft_logits_stride_1", "num_steps", "cache_steps", "top_k"},
        ),
    }
    for kernel_name, (expected_constexprs, expected_dns) in expected_specs.items():
        node = kernels[kernel_name]
        args = {arg.arg: arg for arg in node.args.args}
        constexprs = {
            name
            for name, arg in args.items()
            if arg.annotation is not None and ast.unparse(arg.annotation) == "tl.constexpr"
        }
        assert constexprs == expected_constexprs
        assert all(name == name.upper() for name in constexprs)
        decorator = node.decorator_list[0]
        assert isinstance(decorator, ast.Call)
        kw_map = {kw.arg: ast.literal_eval(kw.value) for kw in decorator.keywords if kw.arg is not None}
        assert expected_dns <= set(kw_map["do_not_specialize"])
        ptr_args = {name for name in args if name.endswith("_ptr")}
        assert ptr_args == set(kw_map["do_not_specialize_on_alignment"])
        for name in expected_dns:
            assert args[name].annotation is None

        runtime_kernel = getattr(dflash_cand_mod, kernel_name)
        if hasattr(runtime_kernel, "params"):
            params = {p.name: p for p in runtime_kernel.params}
            assert {n for n, p in params.items() if p.is_constexpr} == expected_constexprs
            for name in expected_dns:
                assert params[name].do_not_specialize
            for name in ptr_args:
                assert params[name].do_not_specialize_on_alignment

    # Verify worker module re-exports the extracted walk kernel and does not define inline cache kernels.
    assert ascend_dflash2_mod._selector_walk_kernel_ascend is dflash_cand_mod._selector_walk_kernel_ascend
    assert not hasattr(ascend_dflash2_mod, "_cache_draft_logits_kernel_ascend")
    assert not hasattr(dflash_cand_mod, "selector_walk")
    assert not hasattr(dflash_cand_mod, "cache_draft_logits")


def test_dflash_candidate_sampler_wrapper_validation_and_dispatch(monkeypatch) -> None:
    """Verify wrapper input validation, empty-batch no-op, and speculator launch wiring."""
    max_reqs, num_reqs, max_steps, num_steps, top_k, vocab = 4, 2, 7, 3, 5, 32
    cand_ids = torch.zeros((num_reqs, num_steps, top_k), dtype=torch.int64)
    scores = torch.zeros((num_reqs, num_steps, top_k, top_k), dtype=torch.float32)
    sample_pos = torch.arange(max_reqs * max_steps, dtype=torch.int64)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(num_steps)
    temperature = torch.zeros(max_reqs, dtype=torch.float32)
    seeds = torch.zeros(max_reqs, dtype=torch.int64)
    draft_tokens = torch.full((max_reqs, max_steps), -1, dtype=torch.int64)
    realized = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.float32)
    cached_ids = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.int64)
    draft_logits = torch.full((max_reqs, max_steps, vocab), -float("inf"), dtype=torch.float32)
    row_mapping = torch.arange(max_reqs, dtype=torch.int32)

    base_kw: dict[str, Any] = dict(
        candidate_ids=cand_ids,
        scores=scores,
        sample_pos=sample_pos,
        idx_mapping=idx_mapping,
        temperature=temperature,
        seeds=seeds,
        draft_tokens=draft_tokens,
        realized_scores=realized,
        num_reqs=num_reqs,
        num_steps=num_steps,
        top_k=top_k,
        cached_candidate_ids=cached_ids,
        cache_steps=max_steps,
        draft_logits=draft_logits,
        draft_logits_row_mapping=row_mapping,
        use_fp64=False,
    )

    # Validation guards reject bool scalars, invalid bounds, fp64, bad dtypes, and non-contiguous outputs.
    for overrides, pattern in (
        ({"num_steps": True}, "num_steps must be an integer"),
        ({"num_reqs": -1}, "num_reqs must be >= 0"),
        ({"num_steps": 0}, "num_steps must be >= 1"),
        ({"top_k": 0}, "top_k must be >= 1"),
        ({"use_fp64": True}, "fp64 gumbel is not supported on NPU"),
        ({"candidate_ids": cand_ids.to(torch.int16)}, "candidate_ids dtype"),
        ({"seeds": seeds.to(torch.int32)}, "seeds dtype"),
        ({"draft_tokens": draft_tokens[:, ::2]}, "2-D draft_tokens"),
        ({"realized_scores": realized.transpose(0, 1)}, "realized_scores must be contiguous"),
        ({"draft_logits": None, "draft_logits_row_mapping": row_mapping}, "draft_logits_row_mapping requires"),
        ({"cached_candidate_ids": None}, "cached_candidate_ids and cache_steps are required"),
        ({"cache_steps": num_steps - 1}, "cache_steps must be >= 3"),
        ({"draft_logits": draft_logits.to(torch.float16)}, "realized_scores dtype"),
        ({"cached_candidate_ids": cached_ids.transpose(0, 1)}, "cached_candidate_ids must be contiguous"),
    ):
        kw = dict(base_kw)
        kw.update(overrides)
        with pytest.raises(ValueError, match=pattern):
            dflash_cand_mod.sample_dflash_candidates(**kw)

    launches: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    def _recorder(name: str) -> Any:
        class _Rec:
            def __getitem__(self, grid: tuple[int, ...]) -> Any:
                def _call(*args: Any, **kwargs: Any) -> None:
                    launches.append((name, grid, {"args": args, **kwargs}))

                return _call

        return _Rec()

    monkeypatch.setattr(dflash_cand_mod, "_selector_walk_kernel_ascend", _recorder("walk"))
    monkeypatch.setattr(dflash_cand_mod, "_cache_draft_logits_kernel_ascend", _recorder("cache"))

    # Empty batch (num_reqs == 0) is a validated no-op.
    dflash_cand_mod.sample_dflash_candidates(**{**base_kw, "num_reqs": 0})
    assert launches == []

    # Speculator _sample_candidates_narrowed dispatches through sample_dflash_candidates with expected launch metadata.
    spec = _make_dynamic_speculator(
        AscendDFlash2Speculator, max_steps=max_steps, max_num_reqs=max_reqs, schedule=[(1, 4, max_steps)]
    )
    spec.top_k = top_k
    spec.sample_pos = sample_pos
    spec.sample_idx_mapping = idx_mapping
    spec.temperature = temperature
    spec.seeds = seeds
    spec.use_fp64_gumbel = False
    spec.candidate_sampler = SimpleNamespace(scores=realized, cached_candidate_ids=cached_ids, num_steps=max_steps)
    spec.draft_logits = SimpleNamespace(values=draft_logits, row_mapping=row_mapping)
    spec._sample_candidates_narrowed(cand_ids, scores, num_reqs, num_steps)

    assert [name for name, _, _ in launches] == ["walk", "cache"]
    assert launches[0][1] == (num_reqs,)
    assert launches[0][2]["BLOCK_K"] == 8
    assert launches[0][2]["SAMPLE_PROBABILISTIC"] is True
    assert launches[0][2]["tokens_stride"] == max_steps
    assert launches[0][2]["num_steps"] == num_steps
    assert launches[1][1] == (num_reqs * num_steps,)
    assert launches[1][2]["BLOCK_K"] == 8
    assert launches[1][2]["cache_steps"] == max_steps
    assert launches[1][2]["num_steps"] == num_steps
    assert launches[1][2]["args"][5] is row_mapping

    # Greedy path (draft_logits=None) runs only _selector_walk_kernel_ascend with SAMPLE_PROBABILISTIC=False.
    launches.clear()
    spec.draft_logits = None
    spec._sample_candidates_narrowed(cand_ids, scores, num_reqs, num_steps)
    assert [name for name, _, _ in launches] == ["walk"]
    assert launches[0][2]["SAMPLE_PROBABILISTIC"] is False
