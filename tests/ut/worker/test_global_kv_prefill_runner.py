# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for GlobalKVPrefillScheduler, platform config, EngineCore guard, and MRV2 zero-output."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

from vllm_ascend.ascend_config import LayerPrunedKVPrefillConfig
from vllm_ascend.core.global_kv_prefill_scheduler import GlobalKVPrefillScheduler
from vllm_ascend.core.kv_cache_interface import LayerPrunedKVHandoffCapability
from vllm_ascend.patch.platform import patch_engine_core as pe_mod
from vllm_ascend.platform import _configure_layer_pruned_kv_handoff
from vllm_ascend.worker.v2 import model_runner as model_runner_mod
from vllm_ascend.worker.v2.model_runner import NPUModelRunner, _GlobalKVPrefillOutput
from vllm_ascend.worker.v2.model_states.default import AscendModelState

_NS, _M = SimpleNamespace, MagicMock
_MR = "vllm_ascend.worker.v2.model_runner."


def _valid_configs(**kw: Any) -> tuple[SimpleNamespace, SimpleNamespace]:
    g = kw.get
    role, prefill = g("kv_role", "kv_producer"), g("layer_pruned_kv_prefill", LayerPrunedKVPrefillConfig(enabled=True))
    hf = _NS(num_hidden_layers=40, kv_source_layer_ids=[0, 5, 10, 15, 20], index_source_layer_ids=[0, 5, 10, 15, 20])
    hf.engram_layer_ids, hf.sliding_window = [1, 15], g("sliding_window", 128)
    kt = _NS(kv_role=role, is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer")
    kt.kv_connector = g("kv_connector", "MooncakeConnectorV2")
    kt.kv_connector_extra_config = g("kv_connector_extra_config", {})
    sc = _NS(disable_hybrid_kv_cache_manager=g("disable_hybrid", False), async_scheduling=g("async_scheduling", False))
    sc.scheduler_cls = g("scheduler_cls", "auto")
    mc = _NS(architecture=g("architecture", "DeepseekV41ForCausalLM"), enforce_eager=g("enforce_eager", True))
    mc.hf_config = hf
    pc = _NS(pipeline_parallel_size=g("pp", 1), prefill_context_parallel_size=g("pcp", 1))
    pc.decode_context_parallel_size, pc.enable_dbo, pc.ubatch_size = (
        g("dcp", 1),
        g("enable_dbo", False),
        g("ubatch_size", 0),
    )
    vc = _NS(additional_config={"layer_pruned_kv_prefill": prefill}, is_mm_encoder_only=g("is_mm_encoder_only", False))
    vc.kv_transfer_config, vc.cache_config = kt, _NS(swa_bounded_replay=g("swa_bounded_replay", True))
    vc.scheduler_config, vc.model_config, vc.parallel_config = sc, mc, pc
    vc.speculative_config = g("speculative_config", None)
    ac = _NS(layer_pruned_kv_prefill=prefill, finegrained_tp_config=_NS(lmhead_tensor_parallel_size=g("lmhead_tp", 1)))
    return vc, ac


def test_platform_configure_layer_pruned_kv_handoff_and_model_agnostic_capability() -> None:
    sched_cls = "vllm_ascend.core.global_kv_prefill_scheduler.GlobalKVPrefillScheduler"
    with patch("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", return_value=False):
        for pcp in (1, 2, 4):
            vc, ac = _valid_configs(pcp=pcp)
            _configure_layer_pruned_kv_handoff(vc, ac)
            assert vc.scheduler_config.scheduler_cls == sched_cls

        c_vc, c_ac = _valid_configs(kv_role="kv_consumer", pcp=1)
        _configure_layer_pruned_kv_handoff(c_vc, c_ac)
        assert c_vc.scheduler_config.scheduler_cls == "auto"

        for kwargs, pat in (
            ({"is_mm_encoder_only": True}, "text generation model"),
            ({"architecture": "DeepseekV3ForCausalLM"}, "layer-pruned KV handoff capability"),
            ({"kv_role": "kv_both"}, "dedicated role"),
            ({"kv_role": "kv_consumer", "pcp": 2}, "kv_consumer requires PCP=1"),
            ({"kv_connector_extra_config": {"transfer_backend": "memfabric"}}, "memfabric"),
            ({"swa_bounded_replay": False}, "swa-bounded-replay"),
            ({"disable_hybrid": True}, "hybrid KV cache manager"),
            ({"async_scheduling": True}, "no-async-scheduling"),
            ({"enforce_eager": False}, "enforce-eager"),
            ({"pp": 2}, "PP=1"),
            ({"pcp": 0}, "prefill_context_parallel_size>=1"),
            ({"enable_dbo": True}, "microbatching/DBO"),
            ({"ubatch_size": 2}, "microbatching/DBO"),
            ({"dcp": 2}, "decode_context_parallel_size=1"),
            ({"lmhead_tp": 2}, "LM-head TP"),
            ({"sliding_window": 0}, "positive integer sliding_window"),
            ({"scheduler_cls": "custom.Scheduler"}, "custom scheduler_cls"),
        ):
            with pytest.raises(ValueError, match=pat):
                _configure_layer_pruned_kv_handoff(*_valid_configs(**kwargs))

    validated: list[Any] = []

    def _custom_validate(cfg: Any) -> None:
        if not getattr(cfg.model_config.hf_config, "ok", True):
            raise ValueError("custom checkpoint rejected")
        validated.append(cfg)

    class _Synth:
        layer_pruned_kv_handoff_capability = LayerPrunedKVHandoffCapability(
            supports_producer_pcp=False, validate_config=_custom_validate
        )

    reg = _NS(
        resolve_model_cls=lambda archs, _mc: (
            (_Synth, "SyntheticHybridForCausalLM")
            if archs == ["SyntheticHybridForCausalLM"]
            else (_ for _ in ()).throw(ValueError("unsupported"))
        )
    )
    synth_cases: tuple[tuple[int, bool, str | None], ...] = (
        (1, True, None),
        (2, True, "kv_producer requires PCP=1"),
        (1, False, "custom checkpoint"),
    )
    for pcp, ok, expected_err in synth_cases:
        vc, ac = _valid_configs(architecture="SyntheticHybridForCausalLM", pcp=pcp)
        vc.model_config.registry, vc.model_config.model_impl, vc.model_config.hf_config = reg, "auto", _NS(ok=ok)
        if expected_err is None:
            _configure_layer_pruned_kv_handoff(vc, ac)
            assert validated == [vc] and vc.scheduler_config.scheduler_cls == sched_cls
        else:
            with pytest.raises(ValueError, match=expected_err):
                _configure_layer_pruned_kv_handoff(vc, ac)


def test_global_kv_prefill_scheduler_and_engine_core_request_validation() -> None:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    sched = GlobalKVPrefillScheduler.__new__(GlobalKVPrefillScheduler)
    sched.is_mm_encoder_only = False
    flags: list[bool] = []

    def _fake_update(self: Any, _so: Any, _mro: Any) -> dict[int, Any]:
        flags.append(self.is_mm_encoder_only)
        return {0: _NS(outputs=[])}

    with patch("vllm.v1.core.sched.scheduler.Scheduler.update_from_output", new=_fake_update):
        res = sched.update_from_output(MagicMock(), ModelRunnerOutput(req_ids=["r0", "r1"], sampled_token_ids=[[], []]))
    assert flags == [True] and not sched.is_mm_encoder_only and 0 in res
    with pytest.raises(RuntimeError, match="zero sampled tokens"):
        sched.update_from_output(MagicMock(), ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[42]]))

    def _req(kv: dict[str, Any] | None = None, sp: Any = None, **kw: Any) -> EngineCoreRequest:
        if sp is None and kw.get("pooling_params") is None:
            sp = SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": kv} if kv is not None else None)
        return EngineCoreRequest(
            request_id="req-p1",
            prompt_token_ids=[1, 2, 3, 4],
            mm_features=kw.get("mm_features"),
            sampling_params=sp,
            pooling_params=kw.get("pooling_params"),
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            prompt_embeds=kw.get("prompt_embeds"),
            resumable=kw.get("resumable", False),
        )

    sched.get_kv_connector = lambda: None  # type: ignore[method-assign]
    ec = _NS(scheduler=sched)
    ok_kv = {"do_remote_decode": True, "cache_only": True, "do_remote_prefill": False, "do_virtual": False}
    with patch.object(pe_mod, "_OriginalPreprocessAddRequest", side_effect=lambda _s, r: r) as orig:
        valid = _req(kv=ok_kv)
        assert not hasattr(valid, "kv_transfer_params") and pe_mod._preprocess_add_request_patch(ec, valid) is valid
        orig.assert_called_once()

    bad_reqs = [
        _req(pooling_params=object()),
        _req(kv=ok_kv, mm_features=[object()]),
        _req(kv=ok_kv, prompt_embeds=torch.zeros(1, 4)),
        _req(kv=ok_kv, resumable=True),
        _req(sp=SamplingParams(max_tokens=1, prompt_logprobs=1, extra_args={"kv_transfer_params": ok_kv})),
        _req(kv={"do_remote_decode": True}),
        _req(kv=None),
        *[
            _req(kv={"do_remote_decode": True, "cache_only": True, k: v})
            for k in ("do_remote_prefill", "do_virtual")
            for v in (True, 1, "false")
        ],
    ]
    for bad in bad_reqs:
        with pytest.raises(VLLMValidationError):
            pe_mod._preprocess_add_request_patch(ec, bad)


def test_mrv2_validate_global_kv_prefill_runner() -> None:
    def _runner(**kw: Any) -> Any:
        r: Any = NPUModelRunner.__new__(NPUModelRunner)
        r.check_ep_fault, r.use_pp = kw.pop("check_ep_fault", False), kw.pop("use_pp", False)
        r.pcp_manager, r.dcp_size = kw.pop("pcp_manager", None), kw.pop("dcp_size", 1)
        r.parallel_config = _NS(
            prefill_context_parallel_size=kw.pop("pcp", 1), use_ubatching=kw.pop("use_ubatching", False)
        )
        r.speculative_config, r.speculator = kw.pop("speculative_config", None), kw.pop("speculator", None)
        r.scheduler_config = _NS(async_scheduling=kw.pop("async_scheduling", False))
        r.ascend_config = _NS(finegrained_tp_config=_NS(lmhead_tensor_parallel_size=kw.pop("lmhead_tp", 1)))
        r.model_config = _NS(enforce_eager=kw.pop("enforce_eager", True))
        return r

    _runner()._validate_global_kv_prefill_runner()
    _runner(pcp=2, pcp_manager=object())._validate_global_kv_prefill_runner()
    for bad, pat in (
        ({"check_ep_fault": True}, "check_ep_fault"),
        ({"use_pp": True}, "PP=1"),
        ({"pcp": 2, "pcp_manager": None}, "consistent PCP manager"),
        ({"pcp": 1, "pcp_manager": object()}, "consistent PCP manager"),
        ({"dcp_size": 2}, "DCP=1"),
        ({"speculator": object()}, "speculator"),
        ({"async_scheduling": True}, "sync scheduling"),
        ({"use_ubatching": True}, "microbatching"),
        ({"lmhead_tp": 2}, "LM-head TP"),
        ({"enforce_eager": False}, "eager execution"),
    ):
        with pytest.raises(ValueError, match=pat):
            _runner(**bad)._validate_global_kv_prefill_runner()


@pytest.mark.parametrize("local_req_ids", [None, ["req-0", "req-0"], []], ids=["no-pcp", "pcp-dup", "pcp-empty"])
def test_mrv2_output_pcp_and_dp_dummy_run(local_req_ids: list[str] | None) -> None:
    """Verify MRV2 zero-token output across PCP ranks and DP dummy runs."""
    runner: Any = NPUModelRunner.__new__(NPUModelRunner)
    events: list[str] = []

    class _Ev:
        def __init__(self, blocking: bool = False) -> None:
            assert blocking is True

        def record(self, stream: Any) -> None:
            events.append(f"record:{stream}")

        def synchronize(self) -> None:
            events.append("sync")

    def _taker(mro: ModelRunnerOutput) -> None:
        events.append("take_kv")
        mro.kv_connector_output = KVConnectorOutput(finished_sending={"req-0"})

    g_batch = _NS(req_ids=["req-0", "req-1"], idx_mapping=torch.tensor([3, 7]))
    s_idx = torch.tensor([3] * len(local_req_ids)) if local_req_ids is not None else g_batch.idx_mapping
    s_batch = g_batch if local_req_ids is None else _NS(req_ids=local_req_ids, idx_mapping=s_idx)
    no_res, no_log = _M(side_effect=AssertionError("no restore")), _M(side_effect=AssertionError("no compute_logits"))
    pcp_mgr = None if local_req_ids is None else _NS(global_batch=g_batch, restore_for_sampling=no_res)
    runner._global_kv_prefill, runner.device = True, torch.device("cpu")
    runner.is_last_pp_rank, runner.is_pooling_model = True, False
    runner.vllm_config, runner.eplb, runner.pcp_manager = _NS(), _NS(step=_M()), pcp_mgr
    runner.model = _NS(language_model=_NS(model=_NS(_global_kv_prefill_pruned=True)), compute_logits=no_log)
    pf, trt = _M(return_value=KVConnectorOutput()), _M(return_value=_taker)
    runner.kv_connector = _NS(post_forward=pf, transfer_results_taker=trt)
    runner.kvpp, runner.postprocess_num_computed_tokens = _NS(complete_forward=_M()), _M()
    runner.model_state = _NS(postprocess_state=_M())
    runner._start_dump_data, runner._finalize_dump_data, runner._maybe_send_draft_kv = _M(), _M(), _M()
    ems = _NS(input_batch=s_batch, finished_req_ids=set(), ec_connector_output=None, cudagraph_stats=None)
    runner.execute_model_state = ems
    runner._dummy_sampler_run(torch.zeros(2, 8))

    fake_npu = _NS(current_stream=_M(return_value="npu-stream"), Event=_Ev)
    with (
        patch(f"{_MR}d2h_record_source_ready"),
        patch.object(model_runner_mod.torch, "npu", fake_npu, create=True),
    ):
        async_out = runner.sample_tokens(None)
        assert isinstance(async_out, _GlobalKVPrefillOutput)
        mro = async_out.get_output()

    assert mro.req_ids == ["req-0", "req-1"] and mro.sampled_token_ids == [[], []]
    assert runner.execute_model_state is None
    runner.eplb.step.assert_called_once_with(is_dummy=False, is_profile=False)
    runner.postprocess_num_computed_tokens.assert_called_once_with(g_batch)
    assert torch.equal(runner.model_state.postprocess_state.call_args.args[0], g_batch.idx_mapping)
    assert events == ["record:npu-stream", "sync", "take_kv"]

    if local_req_ids is None:
        state: Any = AscendModelState.__new__(AscendModelState)
        state.global_kv_prefill, state.kvpp_is_dummy_run, state.finish_execution, state.model = (
            False,
            False,
            _M(),
            _NS(),
        )
        runner.model_state = state
        observed: dict[str, Any] = {}
        dummy_target = "vllm.v1.worker.gpu.model_states.default.DefaultModelState.prepare_dummy_inputs"

        def _fake_exec(self: Any, _so: Any, **_kw: Any) -> None:
            observed["flag"] = self.model_state.global_kv_prefill
            with patch(dummy_target, return_value={}):
                observed["dummy_inputs"] = self.model_state.prepare_dummy_inputs(1, 1)

        kv_grp, real_meta = _NS(handle_preemptions=_M()), object()
        idle_so = _NS(total_num_scheduled_tokens=1, kv_connector_metadata=None, preempted_req_ids=None)
        real_so = _NS(total_num_scheduled_tokens=4, num_scheduled_tokens={"r0": 4}, kv_connector_metadata=real_meta)
        real_so.preempted_req_ids = None
        with (
            patch(f"{_MR}has_kv_transfer_group", return_value=True),
            patch(f"{_MR}get_kv_transfer_group", return_value=kv_grp),
            patch(f"{_MR}should_skip_allreduce_across_dp_group", return_value=False),
            patch(f"{_MR}d2h_retire"),
            patch(f"{_MR}lmhead_tp_enable", return_value=False),
            patch("vllm.v1.worker.gpu.model_runner.GPUModelRunner.execute_model", new=_fake_exec),
        ):
            runner.execute_model(idle_so, dummy_run=True)
            kv_grp.handle_preemptions.assert_not_called()
            assert observed == {"flag": True, "dummy_inputs": {"global_kv_prefill": True}}
            assert not runner.model_state.global_kv_prefill
            runner.execute_model(real_so, dummy_run=False)
            kv_grp.handle_preemptions.assert_called_once_with(real_meta)
