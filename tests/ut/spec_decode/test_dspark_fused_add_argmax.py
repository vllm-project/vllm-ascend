# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_ascend.ops.triton.sample.fused_add_argmax import TwoStageAddArgmax
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as speculator_module
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def make_spec(supported=True):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.draft_logits = None
    spec._draft_topk = None
    spec.acceptance_estimator = None
    spec.use_confidence_head = False
    spec.num_speculative_steps = 3
    spec._step_cols = torch.arange(3, dtype=torch.int32)
    spec._fuse_markov_bias = False
    spec.sample_indices = torch.arange(6)
    spec.sample_idx_mapping = torch.arange(6)
    spec.sample_pos = torch.arange(6)
    spec._anchor_idx = torch.tensor([0, 3])
    spec.input_buffers = SimpleNamespace(input_ids=torch.tensor([1, 0, 0, 2, 0, 0]))
    spec.draft_tokens = torch.full((2, 3), -1, dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.empty(2, 3)
    previous = []

    def embed(prev):
        previous.append(prev.clone())
        return prev

    def bias(prev):
        result = torch.zeros(prev.shape[0], 5)
        result[torch.arange(prev.shape[0]), ((prev + 1) % 5).long()] = 10
        return result

    spec.model = SimpleNamespace(
        compute_draft_logits=MagicMock(return_value=torch.zeros(6, 5)),
        markov_embed=embed,
        markov_bias=bias,
        map_draft_to_target=lambda x: x + 100,
        compute_confidence=MagicMock(return_value=torch.ones(6)),
    )

    def try_run(a, b, out):
        if not supported:
            return False
        logits = a + b
        logits = logits.masked_fill(logits.isnan(), -float("inf"))
        out.copy_(logits.argmax(-1))
        return True

    spec._add_argmax_workspace = SimpleNamespace(try_run=MagicMock(side_effect=try_run))
    # A spy calls the real parent sampler; its semantics must not be mocked.
    spec._sample_logits = MagicMock(wraps=spec._sample_logits)
    return spec, previous


@pytest.mark.parametrize(
    "enabled,context_only,probabilistic,expect_workspace",
    [
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, False, False, True),
    ],
)
def test_workspace_init_only_for_enabled_greedy_drafting(
    monkeypatch, enabled, context_only, probabilistic, expect_workspace
):
    def parent_init(self, vllm_config, device):
        self.context_kv_only = context_only
        self.use_draft_logits = probabilistic
        self.draft_logits = None  # Core allocates this later in load_model.
        self.max_num_reqs = 2
        self.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=5))

    monkeypatch.setattr(DSparkSpeculator, "__init__", parent_init)
    monkeypatch.setattr(AscendDSparkSpeculator, "_init_dcp", lambda self: None)
    monkeypatch.setattr(AscendDSparkSpeculator, "_lmhead_tp_validate_draft_sampling", lambda self: None)
    monkeypatch.setattr(
        speculator_module, "get_ascend_config", lambda: SimpleNamespace(enable_dspark_fused_add_argmax=enabled)
    )
    factory = MagicMock()
    monkeypatch.setattr(speculator_module, "TwoStageAddArgmax", factory)
    device = torch.device("cpu")
    spec = AscendDSparkSpeculator(MagicMock(), device)
    if expect_workspace:
        factory.assert_called_once_with(2, 5, device)
        assert spec._add_argmax_workspace is factory.return_value
    else:
        factory.assert_not_called()
        assert spec._add_argmax_workspace is None


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("confidence", [True, False])
def test_sequential_mapping_and_step_fallback(supported, confidence):
    spec, previous = make_spec(supported)
    spec.use_confidence_head = confidence
    spec._sample_sequential(2, torch.zeros(6, 2))
    assert spec.draft_tokens.tolist() == [[102, 103, 104], [103, 104, 100]]
    assert previous[1].tolist() == [102, 103]
    assert previous[2].tolist() == [103, 104]
    assert spec._add_argmax_workspace.try_run.call_count == 3
    assert spec._sample_logits.call_count == (0 if supported else 3)
    assert spec.model.compute_confidence.call_count == int(confidence)
    if confidence:
        torch.testing.assert_close(spec.draft_token_confidence_probs, torch.ones(2, 3))


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "probabilistic",
        "topk",
        "estimator",
        "fused_bias",
        "transform",
        "model_hook",
        "chain_hook",
        "recurrent",
    ],
)
def test_preserves_parent_sampling(monkeypatch, reason):
    spec, _ = make_spec()
    if reason == "disabled":
        spec._add_argmax_workspace = None
    elif reason == "probabilistic":
        spec.draft_logits = object()
    elif reason == "topk":
        spec._draft_topk = 10
    elif reason == "estimator":
        spec.acceptance_estimator = object()
    elif reason == "fused_bias":
        spec._fuse_markov_bias = True
    elif reason == "transform":
        spec.model.apply_output_logit_transform = lambda x: x
    elif reason == "model_hook":
        spec.model.sample_sequential = lambda *args: False
    elif reason == "chain_hook":
        spec.model.sample_markov_chain = lambda *args: None
    elif reason == "recurrent":
        spec.model.has_recurrent_markov_head = True
    parent = MagicMock(return_value=None)
    monkeypatch.setattr(DSparkSpeculator, "_sample_markov_chain", parent)
    base_logits = torch.zeros(2, 3, 5)
    hidden = torch.zeros(6, 2)
    args = (
        base_logits,
        hidden,
        spec.input_buffers.input_ids,
        spec.sample_idx_mapping.view(2, 3),
        spec.sample_pos.view(2, 3),
        spec.draft_tokens,
    )
    spec._sample_markov_chain(*args, prev_indices=spec._anchor_idx)
    parent.assert_called_once_with(*args, prev_indices=spec._anchor_idx)
    if spec._add_argmax_workspace is not None:
        spec._add_argmax_workspace.try_run.assert_not_called()


@pytest.mark.parametrize("reason", ["topk", "model_hook"])
def test_core_sequential_dispatch_is_preserved(reason):
    spec, _ = make_spec()
    hidden = torch.zeros(6, 2)
    if reason == "topk":
        spec._draft_topk = 3
        spec._sample_sequential_topk = MagicMock()
    else:
        spec.model.sample_sequential = MagicMock(return_value=True)
    spec._sample_sequential(2, hidden)
    if reason == "topk":
        spec._sample_sequential_topk.assert_called_once_with(2, hidden)
    else:
        spec.model.sample_sequential.assert_called_once_with(spec, 2, hidden)
    spec.model.compute_draft_logits.assert_not_called()
    spec._add_argmax_workspace.try_run.assert_not_called()


@pytest.mark.parametrize("supported", [False, True])
def test_workspace_try_run_checks_inputs_once(supported):
    ws = TwoStageAddArgmax.__new__(TwoStageAddArgmax)
    ws.supports = MagicMock(return_value=supported)
    ws._run_supported = MagicMock()
    a, b, out = object(), object(), object()
    assert ws.try_run(a, b, out) is supported
    ws.supports.assert_called_once_with(a, b, out)
    if supported:
        ws._run_supported.assert_called_once_with(a, b, out)
    else:
        ws._run_supported.assert_not_called()


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("confidence", [True, False])
@pytest.mark.parametrize("special_values", [False, True])
def test_matches_actual_parent_chain(supported, confidence, special_values):
    baseline, baseline_previous = make_spec()
    baseline._add_argmax_workspace = None
    fused, fused_previous = make_spec(supported)
    for spec in (baseline, fused):
        spec.use_confidence_head = confidence
        if special_values:
            logits = torch.full((6, 5), -float("inf"))
            logits[:, 4] = float("inf")
            logits[:, 2] = float("nan")
            spec.model.compute_draft_logits.return_value = logits
    hidden = torch.zeros(6, 2)
    DSparkSpeculator._sample_sequential(baseline, 2, hidden)
    fused._sample_sequential(2, hidden)
    torch.testing.assert_close(fused.draft_tokens, baseline.draft_tokens, rtol=0, atol=0)
    assert len(fused_previous) == len(baseline_previous) == fused.num_speculative_steps
    for actual, expected in zip(fused_previous, baseline_previous):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=False)
    if confidence:
        torch.testing.assert_close(
            fused.draft_token_confidence_probs, baseline.draft_token_confidence_probs, rtol=0, atol=0
        )


def test_empty_batch_does_not_infer_vocabulary_from_zero_elements():
    spec, _ = make_spec()
    spec.model.compute_draft_logits.return_value = torch.empty(0, 5)
    spec._sample_sequential(0, torch.empty(0, 2))
    assert spec.draft_tokens.tolist() == [[-1, -1, -1], [-1, -1, -1]]


def test_markov_chain_uses_caller_owned_output_and_anchor():
    spec, _ = make_spec()
    output = torch.empty_like(spec.draft_tokens)
    spec._sample_markov_chain(
        torch.zeros(2, 3, 5),
        torch.zeros(6, 2),
        torch.tensor([1, 2]),
        spec.sample_idx_mapping.view(2, 3),
        spec.sample_pos.view(2, 3),
        output,
    )
    assert output.tolist() == [[102, 103, 104], [103, 104, 100]]
    assert spec.draft_tokens.tolist() == [[-1, -1, -1], [-1, -1, -1]]
