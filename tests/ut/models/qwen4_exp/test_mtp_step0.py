# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import mtp
from vllm_ascend.ops.triton.qwen4_exp import hc
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


def _step0_adapter(**overrides):
    model = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    torch.nn.Module.__init__(model)
    model.do_not_compile = False
    layer = SimpleNamespace(layer_type="indexed_attention", use_sequence_parallel=False, ple=None)
    model.model = SimpleNamespace(
        num_mtp_layers=1, use_hc_sequence_parallel=False, do_not_compile=False, layers=[layer]
    )
    for name, value in overrides.items():
        setattr(layer if hasattr(layer, name) else model.model, name, value)
    return model


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_mtp_layers": 2},
        {"use_hc_sequence_parallel": True},
        {"use_sequence_parallel": True},
        {"layer_type": "linear_attention"},
        {"ple": object()},
    ],
)
def test_mtp_step0_rejects_incompatible_layer(overrides):
    assert _step0_adapter(**overrides).step0_early_slice(torch.arange(4)) is None


def test_mtp_step0_restores_nested_state_after_error():
    model = _step0_adapter()
    model.do_not_compile = True
    previous = torch.arange(2)
    model.model._step0_early_slice_indices = previous
    with pytest.raises(RuntimeError, match="boom"), model.step0_early_slice(torch.arange(4)):
        assert model.model.do_not_compile
        raise RuntimeError("boom")
    assert model.do_not_compile is True
    assert model.model.do_not_compile is False
    assert model.model._step0_early_slice_indices is previous


@pytest.mark.parametrize(
    ("override", "expected_enabled"),
    [
        ({}, True),
        ({"skip_sample": True}, False),
        ({"skip_sample": True, "allow_kv_only": True}, False),
        ({"skip_sample": True, "allow_kv_only": True, "supports_kv_only": True, "for_capture": True}, False),
        ({"num_tokens": 4}, False),
        ({"pcp_manager": object()}, False),
        ({"use_dcp": True}, False),
        ({"dp_size": 2}, False),
        ({"enable_eplb": True}, False),
        ({"no_hook": True}, False),
        ({"dummy_run": True}, False),
        ({"dummy_run": True, "for_capture": True}, True),
        ({"dummy_run": True, "for_capture": True, "enable_eplb": True}, False),
        ({"tp_size": 4, "num_reqs": 6}, False),
        ({"is_last_rank": False}, False),
    ],
)
def test_speculator_early_slice_guards_and_model_unwrap(monkeypatch, override, expected_enabled) -> None:
    raw_model = SimpleNamespace() if override.get("no_hook") else SimpleNamespace(step0_early_slice=Mock())
    raw_model.supports_step0_kv_only = override.get("supports_kv_only", False)
    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.pcp_manager = override.get("pcp_manager", None)
    spec.use_dcp = override.get("use_dcp", False)
    spec.dp_size = override.get("dp_size", 1)
    spec._eplb_dummy_run = override.get("dummy_run", False)
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=override.get("enable_eplb", False)))
    spec.model = SimpleNamespace(get_original_model=lambda: raw_model)

    monkeypatch.setattr(
        "vllm.distributed.get_tp_group",
        lambda: SimpleNamespace(world_size=override.get("tp_size", 2)),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=override.get("is_last_rank", True)),
    )

    spec.last_token_indices = torch.arange(16)
    result = spec._step0_early_slice_context(
        num_reqs=override.get("num_reqs", 4),
        num_tokens=override.get("num_tokens", 16),
        skip_sample=override.get("skip_sample", False),
        for_capture=override.get("for_capture", False),
        allow_kv_only=override.get("allow_kv_only", False),
    )
    assert (result is not None) is expected_enabled
    if expected_enabled:
        torch.testing.assert_close(raw_model.step0_early_slice.call_args.args[0], spec.last_token_indices[:4])


@pytest.mark.parametrize("skip_sample", [False, True])
def test_speculator_prefill_early_slice_restores_compile_flags_and_skips_tail_index(monkeypatch, skip_sample) -> None:
    raw_model = _step0_adapter()
    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.draft_attn_layer_names = None
    spec._eplb_dummy_run = False
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.dp_size = 1
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False))
    spec.model = SimpleNamespace(get_original_model=lambda: raw_model)
    spec.last_token_indices = torch.tensor([3, 7, 11, 15], dtype=torch.int64)
    spec.input_buffers = SimpleNamespace(positions=torch.arange(16, dtype=torch.int32))
    spec.idx_mapping = torch.arange(4, dtype=torch.int32)
    spec.draft_tokens = torch.zeros((4, 3), dtype=torch.int32)
    spec.hidden_states = torch.zeros((4, 8), dtype=torch.bfloat16)
    spec.sample_src_positions = torch.zeros(4, dtype=torch.int32)
    spec.temperature = None
    spec.seeds = None
    spec.current_draft_step = 0
    spec.draft_logits = None

    @contextmanager
    def _noop_ctx(**_kwargs):
        yield

    spec._lmhead_pad_size_context = _noop_ctx
    observed_during_run: dict[str, object] = {}
    sliced_last = torch.randn((4, 8), dtype=torch.bfloat16)
    sliced_multi = torch.randn((4, 8), dtype=torch.bfloat16)

    def _fake_run_model(*args, **kwargs):
        observed_during_run["outer"] = raw_model.do_not_compile
        observed_during_run["inner"] = raw_model.model.do_not_compile
        observed_during_run["indices"] = raw_model.model._step0_early_slice_indices
        return sliced_last, sliced_multi

    spec._run_model = _fake_run_model
    sampled = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    spec.sample_draft = Mock(return_value=sampled)
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: SimpleNamespace(is_last_rank=True))

    spec._prefill(
        num_reqs=1 if skip_sample else 4,
        num_tokens=16,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
        skip_sample=skip_sample,
    )

    assert observed_during_run["outer"] is True
    assert observed_during_run["inner"] is True
    assert raw_model.do_not_compile is False
    assert raw_model.model.do_not_compile is False
    assert raw_model.model._step0_early_slice_indices is None
    if skip_sample:
        torch.testing.assert_close(observed_during_run["indices"], spec.last_token_indices[:0])
        spec.sample_draft.assert_not_called()
        torch.testing.assert_close(spec.input_buffers.positions, torch.arange(16, dtype=torch.int32))
        assert not spec.hidden_states.any() and not spec.draft_tokens.any() and not spec.sample_src_positions.any()
        return
    torch.testing.assert_close(observed_during_run["indices"], spec.last_token_indices)
    assert spec.sample_draft.call_args.args[0] is sliced_last
    torch.testing.assert_close(spec.hidden_states, sliced_multi)
    torch.testing.assert_close(spec.draft_tokens[:, 0], sampled)
    torch.testing.assert_close(spec.input_buffers.positions[:4], torch.tensor([3, 7, 11, 15], dtype=torch.int32))
    torch.testing.assert_close(spec.sample_src_positions, torch.tensor([4, 8, 12, 16], dtype=torch.int32))


@pytest.mark.parametrize("cache_only", [False, True])
def test_kv_only_prefill_updates_all_rows_without_mlp(cache_only):
    model = _step0_adapter()
    inner = model.model
    inner.hc_count, inner.hidden_size = 2, 4
    layer = inner.layers[0]
    hidden = torch.arange(64).reshape(8, 8)
    positions = torch.arange(8)
    cache = torch.zeros(8, 4, dtype=hidden.dtype)

    def write_cache(hidden_states, positions):
        cache[positions] = hidden_states
        return hidden_states

    layer.attn_hyper_connection = SimpleNamespace(mix=lambda h: (h, h[:, :4], None))
    layer.self_attn = write_cache
    if cache_only:
        layer.self_attn = Mock(side_effect=AssertionError("unexpected full attention"))
        layer.self_attn.try_mtp_kv_only = lambda h, p: write_cache(h, p) is h
    with model.step0_early_slice(positions[:0]):
        last, multi = mtp.AscendQwen4ExpMultiTokenPredictor.forward(
            inner, None, positions, intermediate_tensors={"hidden_states": hidden}
        )
    torch.testing.assert_close(cache, hidden[:, :4])
    assert last.shape == (0, 4) and multi.shape == (0, 8)
    assert inner._step0_early_slice_indices is None


@pytest.mark.parametrize("with_injection", [True, False])
def test_gather_mtp_step0_rows_cpu_fallback(with_injection) -> None:
    hidden = torch.arange(80, dtype=torch.bfloat16).reshape(10, 8)
    attn_out = torch.arange(40, dtype=torch.bfloat16).reshape(10, 4)
    injection = torch.arange(40, dtype=torch.bfloat16).reshape(10, 4) if with_injection else None
    indices = torch.tensor([1, 4, 9], dtype=torch.int64)

    got_h, got_a, got_i = hc.gather_mtp_step0_rows(hidden, attn_out, injection, indices)
    torch.testing.assert_close(got_h, hidden[indices], rtol=0, atol=0)
    torch.testing.assert_close(got_a, attn_out[indices], rtol=0, atol=0)
    if with_injection:
        assert got_i is not None
        torch.testing.assert_close(got_i, injection[indices], rtol=0, atol=0)
    else:
        assert got_i is None


def test_mtp_step0_rejects_malformed_gather_inputs():
    hidden, attn = torch.zeros(4, 8), torch.zeros(4, 2)
    with pytest.raises(ValueError, match="indices"):
        hc.gather_mtp_step0_rows(hidden, attn, None, torch.tensor([0.5]))
    with pytest.raises(ValueError, match="row counts"):
        hc.gather_mtp_step0_rows(hidden, attn[:2], None, torch.tensor([3]))
