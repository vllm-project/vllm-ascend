# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.ops.triton.spec_decode import suffix_cascade as cascade_ops
from vllm_ascend.worker.v2 import spec_decode as v2_spec_decode
from vllm_ascend.worker.v2.spec_decode import can_reuse_speculator, init_speculator
from vllm_ascend.worker.v2.spec_decode.suffix.cascade import AscendSuffixCascadeSpeculator


class _DummyDraftSpeculator(DraftModelSpeculator):
    """Minimal DraftModelSpeculator stub for CPU unit tests."""

    def __init__(self, vllm_config, device):
        self.vllm_config = vllm_config
        self.device = device
        self.num_speculative_steps = vllm_config.speculative_config.num_speculative_tokens
        self.enable_adaptive_verification = False
        self.supports_mm_inputs = False
        self.use_draft_logits = True
        self.vocab_size = 32
        self.draft_logits = None
        self.update_stream = None
        self.pcp_manager = None
        self.init_draft_logits_steps: list[int] = []
        self.propose_calls: list[dict] = []

    def _init_draft_logits(self, target_model):
        self.init_draft_logits_steps.append(self.num_speculative_steps)

    def load_model(self, target_model):
        self._init_draft_logits(target_model)

    def propose(self, **kwargs):
        self.propose_calls.append(kwargs)
        num_reqs = kwargs["input_batch"].num_reqs
        return torch.zeros((num_reqs, self.num_speculative_steps), dtype=torch.int64)


class _DummySuffixSpeculator:
    def __init__(self, vllm_config, device, req_states):
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.enable_adaptive_verification = False
        self.num_valid = torch.zeros(4, dtype=torch.int32)
        self.match_len = torch.zeros(4, dtype=torch.int32)
        self.draft_token_confidence_probs = torch.zeros((4, 8), dtype=torch.float32)
        self.last_bucket = torch.full((4,), -1, dtype=torch.int32)
        self.propose_calls: list[dict] = []

    def propose(self, **kwargs):
        self.propose_calls.append(kwargs)
        num_reqs = kwargs["input_batch"].num_reqs
        return torch.zeros((num_reqs, self.vllm_config.speculative_config.num_speculative_tokens), dtype=torch.int64)


def _make_cascade_vllm_config(
    *,
    num_speculative_tokens: int = 8,
    min_match: int = 4,
    min_valid: int = 4,
    neural_tokens: int | None = 3,
    schedule: list[tuple[int, int, int]] | None = None,
    enforce_eager: bool = False,
):
    recomputed = {"count": 0}

    def _set_cudagraph_sizes():
        recomputed["count"] += 1

    spec = SimpleNamespace(
        method="eagle3",
        enforce_eager=enforce_eager,
        custom_method=None,
        num_speculative_tokens=num_speculative_tokens,
        suffix_cascade_min_match=min_match,
        suffix_cascade_min_valid=min_valid,
        suffix_cascade_neural_tokens=neural_tokens,
        num_speculative_tokens_per_batch_size=schedule,
        speculator_config=SimpleNamespace(speculator_class=EagleSpeculatorConfig.speculator_class),
    )
    comp = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        cudagraph_capture_sizes=[8, 16],
        max_cudagraph_capture_size=16,
    )
    return SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        compilation_config=comp,
        _set_cudagraph_sizes=_set_cudagraph_sizes,
        _recomputed=recomputed,
    )


def test_can_reuse_speculator_returns_false_for_suffix_cascade():
    cfg = _make_cascade_vllm_config(min_match=4)
    assert not can_reuse_speculator(cfg)


def test_init_speculator_requires_request_states_for_suffix_cascade():
    cfg = _make_cascade_vllm_config(min_match=4)
    with pytest.raises(ValueError, match="requires request states"):
        init_speculator(cfg, torch.device("cpu"), req_states=None)


def test_init_speculator_wraps_ascend_neural_with_inner_k_neural(monkeypatch):
    cfg = _make_cascade_vllm_config(
        num_speculative_tokens=8,
        min_match=4,
        neural_tokens=3,
        schedule=[(1, 8, 8), (9, 32, 2)],
    )
    created: dict[str, object] = {}

    def _build_neural(inner_cfg, device):
        inst = _DummyDraftSpeculator(inner_cfg, device)
        created["neural"] = inst
        return inst

    monkeypatch.setitem(
        v2_spec_decode._UPSTREAM_TO_ASCEND_SPECULATOR,
        EagleSpeculatorConfig.speculator_class,
        "tests.ut.worker.v2.test_suffix_cascade._DummyDraftSpeculator",
    )
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.suffix.speculator.AscendSuffixSpeculator",
        _DummySuffixSpeculator,
    )
    monkeypatch.setattr(
        "tests.ut.worker.v2.test_suffix_cascade._DummyDraftSpeculator",
        _build_neural,
    )

    req_states = object()
    speculator = init_speculator(cfg, torch.device("cpu"), req_states)

    assert isinstance(speculator, AscendSuffixCascadeSpeculator)
    neural = speculator.neural
    assert neural is created["neural"]
    assert speculator.num_speculative_steps == 8
    assert speculator.neural_steps == 3
    assert neural.vllm_config.speculative_config.num_speculative_tokens == 3
    assert neural.vllm_config.speculative_config.suffix_cascade_min_match == 0
    assert neural.vllm_config.speculative_config.suffix_cascade_neural_tokens is None
    assert neural.vllm_config.speculative_config.num_speculative_tokens_per_batch_size == [(1, 8, 3), (9, 32, 2)]
    assert cfg.speculative_config.num_speculative_tokens == 8
    assert cfg.speculative_config.suffix_cascade_min_match == 4
    assert cfg._recomputed["count"] == 1


def test_update_stream_and_pcp_manager_propagate_to_neural():
    cfg = _make_cascade_vllm_config(num_speculative_tokens=8, neural_tokens=3)
    inner_cfg = _make_cascade_vllm_config(num_speculative_tokens=3, min_match=0, neural_tokens=None)
    neural = _DummyDraftSpeculator(inner_cfg, torch.device("cpu"))
    suffix = _DummySuffixSpeculator(cfg, torch.device("cpu"), object())
    cascade = AscendSuffixCascadeSpeculator(
        vllm_config=cfg,
        device=torch.device("cpu"),
        req_states=object(),
        neural=neural,
        suffix=suffix,
    )

    stream = object()
    pcp = object()
    cascade.update_stream = stream
    cascade.pcp_manager = pcp

    assert neural.update_stream is stream
    assert cascade.update_stream is stream
    assert neural.pcp_manager is pcp
    assert cascade.pcp_manager is pcp


def test_load_model_temporarily_widens_neural_steps_for_draft_logits():
    cfg = _make_cascade_vllm_config(num_speculative_tokens=8, neural_tokens=3)
    inner_cfg = _make_cascade_vllm_config(num_speculative_tokens=3, min_match=0, neural_tokens=None)
    neural = _DummyDraftSpeculator(inner_cfg, torch.device("cpu"))
    suffix = _DummySuffixSpeculator(cfg, torch.device("cpu"), object())
    cascade = AscendSuffixCascadeSpeculator(
        vllm_config=cfg,
        device=torch.device("cpu"),
        req_states=object(),
        neural=neural,
        suffix=suffix,
    )

    cascade.load_model(object())

    assert neural.init_draft_logits_steps == [8]
    assert neural.num_speculative_steps == 3


def test_propose_guards_empty_batch_and_zero_spec_tokens():
    cfg = _make_cascade_vllm_config(num_speculative_tokens=8, neural_tokens=3)
    inner_cfg = _make_cascade_vllm_config(num_speculative_tokens=3, min_match=0, neural_tokens=None)
    neural = _DummyDraftSpeculator(inner_cfg, torch.device("cpu"))
    suffix = _DummySuffixSpeculator(cfg, torch.device("cpu"), object())
    cascade = AscendSuffixCascadeSpeculator(
        vllm_config=cfg,
        device=torch.device("cpu"),
        req_states=object(),
        neural=neural,
        suffix=suffix,
    )

    empty_batch = SimpleNamespace(num_reqs=0, idx_mapping=torch.empty(0, dtype=torch.int32))
    common_kwargs = dict(
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0),
        aux_hidden_states=None,
        num_sampled=torch.empty(0, dtype=torch.int32),
        num_rejected=torch.empty(0, dtype=torch.int32),
        last_sampled=torch.empty(4, dtype=torch.int64),
        next_prefill_tokens=torch.empty(0, dtype=torch.int32),
        temperature=torch.empty(0),
        seeds=torch.empty(0, dtype=torch.int64),
    )

    out_empty = cascade.propose(input_batch=empty_batch, **common_kwargs)
    assert out_empty.shape == (0, 8)
    assert not neural.propose_calls
    assert not suffix.propose_calls

    non_empty_batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([0, 1], dtype=torch.int32))
    out_zero = cascade.propose(input_batch=non_empty_batch, num_speculative_tokens=0, **common_kwargs)
    assert out_zero.shape == (2, 8)
    assert len(neural.propose_calls) == 1
    assert neural.propose_calls[0]["num_speculative_tokens"] == 0
    assert not suffix.propose_calls


def test_cascade_launch_adapters_guard_empty_grid_and_min_vector_width(monkeypatch):
    merge_kernel = MagicMock()
    sparse_kernel = MagicMock()
    dense_kernel = MagicMock()
    monkeypatch.setattr(cascade_ops, "_suffix_cascade_merge_kernel", merge_kernel)
    monkeypatch.setattr(cascade_ops, "_suffix_cascade_sparse_logits_kernel", sparse_kernel)
    monkeypatch.setattr(cascade_ops, "_suffix_cascade_dense_logits_kernel", dense_kernel)

    empty_idx = SimpleNamespace(shape=(0,))
    cascade_ops.launch_suffix_cascade_merge(
        object(),
        1,
        object(),
        object(),
        object(),
        1,
        object(),
        empty_idx,
        object(),
        object(),
        1,
        object(),
        object(),
        object(),
        object(),
        object(),
        object(),
        0,
        1,
        min_match=2,
        min_valid=1,
        W=1,
        K_NEURAL=1,
        W_PO2=1,
        ADAPTIVE=False,
        HAS_NEURAL_VALID=False,
    )
    merge_kernel.__getitem__.assert_not_called()

    active_idx = SimpleNamespace(shape=(3,))
    cascade_ops.launch_suffix_cascade_merge(
        object(),
        1,
        object(),
        object(),
        object(),
        1,
        object(),
        active_idx,
        object(),
        object(),
        1,
        object(),
        object(),
        object(),
        object(),
        object(),
        object(),
        0,
        1,
        min_match=2,
        min_valid=1,
        W=1,
        K_NEURAL=1,
        W_PO2=1,
        ADAPTIVE=False,
        HAS_NEURAL_VALID=False,
        num_warps=2,
    )
    merge_kernel.__getitem__.assert_called_once_with((3,))
    assert merge_kernel.__getitem__.return_value.call_args.kwargs["W_PO2"] == 2

    cascade_ops.launch_suffix_cascade_sparse_logits(
        object(),
        32,
        32,
        32,
        None,
        active_idx,
        object(),
        object(),
        1,
        object(),
        object(),
        1,
        HAS_SPARSE_CAND=True,
        TOP_K=1,
        BLOCK_K=1,
        W=4,
        K_NEURAL=2,
        num_warps=1,
    )
    sparse_kernel.__getitem__.assert_called_once_with((12,))
    assert sparse_kernel.__getitem__.return_value.call_args.kwargs["BLOCK_K"] == 2

    cascade_ops.launch_suffix_cascade_dense_logits(
        object(),
        32,
        32,
        32,
        None,
        empty_idx,
        object(),
        object(),
        1,
        object(),
        1,
        W=4,
        K_NEURAL=2,
        BLOCK_V=1024,
        num_warps=4,
    )
    dense_kernel.__getitem__.assert_not_called()
