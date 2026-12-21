# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for GlobalKVPrefillScheduler, platform config, KV metadata, EngineCore guard, and MRV2."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace as _NS
from typing import Any, cast
from unittest.mock import MagicMock as _M
from unittest.mock import patch

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

import vllm_ascend.core.kv_cache_interface as kvi
from vllm_ascend.ascend_config import LayerPrunedKVPrefillConfig
from vllm_ascend.core.global_kv_prefill_scheduler import GlobalKVPrefillScheduler
from vllm_ascend.core.kv_cache_config_builder import _attach_transfer_and_speculation_metadata
from vllm_ascend.patch.platform import patch_engine_core as pe_mod
from vllm_ascend.patch.platform import patch_kv_cache_owner_map
from vllm_ascend.platform import _configure_layer_pruned_kv_handoff
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import model_runner as mr_mod
from vllm_ascend.worker.v2.model_runner import NPUModelRunner, _GlobalKVPrefillOutput
from vllm_ascend.worker.v2.model_states.default import AscendModelState

_MR = "vllm_ascend.worker.v2.model_runner."


def _cfg(**kw: Any) -> tuple[_NS, _NS]:
    g = kw.get
    role, pf = g("kv_role", "kv_producer"), g("layer_pruned_kv_prefill", LayerPrunedKVPrefillConfig(enabled=True))
    hf = _NS(num_hidden_layers=40, engram_layer_ids=[1, 15], sliding_window=g("sliding_window", 128))
    hf.kv_source_layer_ids = hf.index_source_layer_ids = [0, 5, 10, 15, 20]
    kt = _NS(kv_role=role, is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer")
    kt.kv_connector, kt.kv_connector_extra_config = (
        g("kv_connector", "MooncakeConnectorV2"),
        g("kv_connector_extra_config", {}),
    )
    sc = _NS(disable_hybrid_kv_cache_manager=g("disable_hybrid", False), async_scheduling=g("async_scheduling", False))
    sc.scheduler_cls = g("scheduler_cls", "auto")
    mc = _NS(architecture=g("architecture", "DeepseekV41ForCausalLM"), enforce_eager=g("enforce_eager", True))
    mc.model_impl, mc.hf_config = "auto", hf
    pc = _NS(pipeline_parallel_size=g("pp", 1), prefill_context_parallel_size=g("pcp", 1))
    pc.decode_context_parallel_size, pc.enable_dbo, pc.ubatch_size = (
        g("dcp", 1),
        g("enable_dbo", False),
        g("ubatch_size", 0),
    )
    vc = _NS(additional_config={"layer_pruned_kv_prefill": pf}, is_mm_encoder_only=g("is_mm_encoder_only", False))
    vc.kv_transfer_config, vc.cache_config = kt, _NS(swa_bounded_replay=g("swa_bounded_replay", True))
    vc.scheduler_config, vc.model_config, vc.parallel_config = sc, mc, pc
    vc.load_config, vc.speculative_config = _NS(load_format=g("load_format", "auto")), g("speculative_config")
    return vc, _NS(layer_pruned_kv_prefill=pf, finegrained_tp_config=_NS(lmhead_tensor_parallel_size=g("lmhead_tp", 1)))


def test_platform_config_kv_metadata_and_capability() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    class _CS(Scheduler):
        pass

    sc_cls = "vllm_ascend.core.global_kv_prefill_scheduler.GlobalKVPrefillScheduler"
    ok_cases = [
        ({"pcp": 1}, sc_cls),
        ({"pcp": 2}, sc_cls),
        ({"pcp": 4}, sc_cls),
        ({"scheduler_cls": Scheduler}, sc_cls),
    ]
    bad_cases: list[tuple[dict[str, Any], str]] = [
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
        ({"load_format": "sharded_state"}, "pre-sharded load_format"),
        ({"load_format": "runai_streamer_sharded"}, "pre-sharded load_format"),
        ({"scheduler_cls": "custom.Scheduler"}, "custom scheduler_cls"),
        ({"scheduler_cls": _CS}, "custom scheduler_cls"),
    ]
    with patch("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", return_value=False):
        for kw, exp in (*ok_cases, ({"kv_role": "kv_consumer", "pcp": 1}, "auto")):
            vc, ac = _cfg(**kw)
            _configure_layer_pruned_kv_handoff(vc, ac)
            assert vc.scheduler_config.scheduler_cls == exp
        for kw, pat in bad_cases:
            with pytest.raises(ValueError, match=pat):
                _configure_layer_pruned_kv_handoff(*_cfg(**kw))

    _check_synth_capability(sc_cls)
    sp_kw: dict[str, Any] = {"block_size": 64, "num_kv_heads": 1, "head_size": 512, "dtype": torch.bfloat16}
    mla = kvi.AscendMLAAttentionSpec(**sp_kw)
    bk = kvi.declared_kwarg(kvi.AscendSlidingWindowMLASpec, "bounded_replay", True)
    swa = kvi.AscendSlidingWindowMLASpec(**sp_kw, sliding_window=128, alignment=None, **bk)
    g0 = KVCacheGroup.from_layers({"l0.kv": FullAttentionManager.layer_config(mla)})
    g1 = KVCacheGroup.from_layers(
        {"l0.swa": SlidingWindowManager.layer_config(swa, sliding_window=128, bounded_replay=True)}
    )
    nar = kvi.select_partial_kv_transfer_groups([g0, g1])
    sd = kvi.build_strict_partial_kv_handoff_descriptor(nar)
    vc_on, _ = _cfg()
    kc_on = _attach_transfer_and_speculation_metadata(
        vc_on, cast(Any, _NS(kv_cache_groups=nar, transfer_group_ids=(0,), hash_block_size=64))
    )
    assert getattr(kc_on, "partial_kv_handoff", None) == sd
    assert {"kv_transfer_config", "partial_kv_handoff"}.issubset(kc_on.scheduler_metadata_fields)
    if not vllm_version_is("0.35.0"):
        with patch("vllm.v1.core.kv_cache_planning.plan_kv_cache", return_value=(_NS(), [kc_on])):
            skc, _ = patch_kv_cache_owner_map._plan_kv_cache(vc_on, {}, 0, [])
        assert skc.partial_kv_handoff == sd and skc.kv_transfer_config is vc_on.kv_transfer_config
    vc_off = _NS(
        additional_config={"layer_pruned_kv_prefill": False},
        kv_transfer_config=vc_on.kv_transfer_config,
        speculative_config=None,
    )
    kc_off = _attach_transfer_and_speculation_metadata(
        vc_off, cast(Any, _NS(kv_cache_groups=nar, transfer_group_ids=(0,), hash_block_size=64))
    )
    assert not hasattr(kc_off, "partial_kv_handoff") and kc_off.scheduler_metadata_fields == ("kv_transfer_config",)


def _check_synth_capability(sc_cls: str) -> None:
    val: list[Any] = []

    def _cval(c: Any) -> None:
        if not getattr(c.model_config.hf_config, "ok", True):
            raise ValueError("custom checkpoint rejected")
        val.append(c)

    class _Synth:
        layer_pruned_kv_handoff_capability = kvi.LayerPrunedKVHandoffCapability(
            supports_producer_pcp=False, validate_config=_cval
        )

    def _resolve(archs: Any, _m: Any) -> Any:
        if archs == ["SyntheticHybridForCausalLM"]:
            return _Synth, "SyntheticHybridForCausalLM"
        raise ValueError("unsupported")

    reg = _NS(resolve_model_cls=_resolve)
    for pcp, ok, err in ((1, True, None), (2, True, "kv_producer requires PCP=1"), (1, False, "custom checkpoint")):
        vc, ac = _cfg(architecture="SyntheticHybridForCausalLM", pcp=pcp)
        vc.model_config.registry, vc.model_config.hf_config = reg, _NS(ok=ok)
        if err is None:
            _configure_layer_pruned_kv_handoff(vc, ac)
            assert val == [vc] and vc.scheduler_config.scheduler_cls == sc_cls
        else:
            with pytest.raises(ValueError, match=err):
                _configure_layer_pruned_kv_handoff(vc, ac)


def _rec_upd(flags: list[bool]) -> Any:
    def _upd(self: Any, _s: Any, _m: Any) -> dict[int, Any]:
        flags.append(self.is_mm_encoder_only)
        return {0: _NS(outputs=[])}

    return _upd


def test_scheduler_engine_core_and_mrv2_validation() -> None:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    s = GlobalKVPrefillScheduler.__new__(GlobalKVPrefillScheduler)
    s.is_mm_encoder_only = False
    flags: list[bool] = []
    with patch("vllm.v1.core.sched.scheduler.Scheduler.update_from_output", new=_rec_upd(flags)):
        res = s.update_from_output(_M(), ModelRunnerOutput(req_ids=["r0", "r1"], sampled_token_ids=[[], []]))
    assert 0 in res and flags == [True] and not s.is_mm_encoder_only
    with pytest.raises(RuntimeError, match="zero sampled tokens"):
        s.update_from_output(_M(), ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[42]]))

    def _rq(kv: dict[str, Any] | None = None, sp: Any = None, **kw: Any) -> EngineCoreRequest:
        if sp is None and kw.get("pooling_params") is None:
            sp = SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": kv} if kv is not None else None)
        return EngineCoreRequest(
            "req-p1",
            [1, 2, 3, 4],
            kw.get("mm_features"),
            sp,
            kw.get("pooling_params"),
            0.0,
            None,
            None,
            None,
            prompt_embeds=kw.get("prompt_embeds"),
            resumable=kw.get("resumable", False),
        )

    s.get_kv_connector = lambda: None  # type: ignore[method-assign]
    ec, ok_kv = (
        _NS(scheduler=s),
        {"do_remote_decode": True, "cache_only": True, "do_remote_prefill": False, "do_virtual": False},
    )
    with patch.object(pe_mod, "_OriginalPreprocessAddRequest", side_effect=lambda _s, r: r) as orig:
        valid = _rq(kv=ok_kv)
        assert not hasattr(valid, "kv_transfer_params") and pe_mod._preprocess_add_request_patch(ec, valid) is valid
        orig.assert_called_once()
    bad_rqs = [
        _rq(pooling_params=object()),
        _rq(kv=ok_kv, mm_features=[object()]),
        _rq(kv=ok_kv, prompt_embeds=torch.zeros(1, 4)),
        _rq(kv=ok_kv, resumable=True),
        _rq(sp=SamplingParams(max_tokens=1, prompt_logprobs=1, extra_args={"kv_transfer_params": ok_kv})),
        _rq(kv={"do_remote_decode": True}),
        _rq(kv=None),
        *(
            _rq(kv={"do_remote_decode": True, "cache_only": True, k: v})
            for k in ("do_remote_prefill", "do_virtual")
            for v in (True, 1, "false")
        ),
    ]
    for bad in bad_rqs:
        with (
            patch.object(pe_mod, "_OriginalPreprocessAddRequest", side_effect=lambda _s, r: r),
            pytest.raises(VLLMValidationError),
        ):
            pe_mod._preprocess_add_request_patch(ec, bad)

    def _run(**kw: Any) -> Any:
        r: Any = NPUModelRunner.__new__(NPUModelRunner)
        r.check_ep_fault, r.use_pp, r.pcp_manager, r.dcp_size = (
            kw.get("check_ep_fault", False),
            kw.get("use_pp", False),
            kw.get("pcp_manager"),
            kw.get("dcp_size", 1),
        )
        r.parallel_config = _NS(
            prefill_context_parallel_size=kw.get("pcp", 1), use_ubatching=kw.get("use_ubatching", False)
        )
        r.speculative_config, r.speculator = kw.get("speculative_config"), kw.get("speculator")
        r.scheduler_config, r.model_config = (
            _NS(async_scheduling=kw.get("async_scheduling", False)),
            _NS(enforce_eager=kw.get("enforce_eager", True)),
        )
        r.ascend_config = _NS(finegrained_tp_config=_NS(lmhead_tensor_parallel_size=kw.get("lmhead_tp", 1)))
        return r

    _run()._validate_global_kv_prefill_runner()
    _run(pcp=2, pcp_manager=object())._validate_global_kv_prefill_runner()
    bad_runs: list[tuple[dict[str, Any], str]] = [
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
    ]
    for bad_kw, pat in bad_runs:
        with pytest.raises(ValueError, match=pat):
            _run(**bad_kw)._validate_global_kv_prefill_runner()


@pytest.mark.parametrize("local_req_ids", [None, ["req-0", "req-0"], []], ids=["no-pcp", "pcp-dup", "pcp-empty"])
def test_mrv2_output_pcp_and_dp_dummy_run(local_req_ids: list[str] | None) -> None:
    r: Any = NPUModelRunner.__new__(NPUModelRunner)
    ev: list[str] = []

    class _Ev:
        def __init__(self, blocking: bool = False) -> None:
            assert blocking is True

        def record(self, stream: Any) -> None:
            ev.append(f"record:{stream}")

        def synchronize(self) -> None:
            ev.append("sync")

    def _taker(mro: ModelRunnerOutput) -> None:
        ev.append("take_kv")
        mro.kv_connector_output = KVConnectorOutput(finished_sending={"req-0"})

    gb = _NS(req_ids=["req-0", "req-1"], idx_mapping=torch.tensor([3, 7]))
    sb = gb if local_req_ids is None else _NS(req_ids=local_req_ids, idx_mapping=torch.tensor([3] * len(local_req_ids)))
    r._global_kv_prefill, r.device, r.is_last_pp_rank, r.is_pooling_model = True, torch.device("cpu"), True, False
    r.vllm_config, r.eplb = _NS(speculative_config=None), _NS(step=_M())
    r.pcp_manager = (
        None
        if local_req_ids is None
        else _NS(global_batch=gb, restore_for_sampling=_M(side_effect=AssertionError("no restore")))
    )
    r.model = _NS(
        language_model=_NS(model=_NS(_global_kv_prefill_pruned=True)),
        compute_logits=_M(side_effect=AssertionError("no logits")),
    )
    r.kv_connector = _NS(
        post_forward=_M(return_value=KVConnectorOutput()), transfer_results_taker=_M(return_value=_taker)
    )
    r.kvpp, r.postprocess_num_computed_tokens, r.model_state = (
        _NS(complete_forward=_M()),
        _M(),
        _NS(postprocess_state=_M()),
    )
    r._start_dump_data, r._finalize_dump_data, r._maybe_send_draft_kv = _M(), _M(), _M()
    r.execute_model_state = _NS(input_batch=sb, finished_req_ids=set(), ec_connector_output=None, cudagraph_stats=None)
    r._dummy_sampler_run(torch.zeros(2, 8))
    fake_npu = _NS(current_stream=_M(return_value="npu-stream"), Event=_Ev)
    with patch(f"{_MR}d2h_record_source_ready"), patch.object(mr_mod.torch, "npu", fake_npu, create=True):
        out = r.sample_tokens(None)
        assert isinstance(out, _GlobalKVPrefillOutput)
        mro = out.get_output()
    assert mro.req_ids == ["req-0", "req-1"] and mro.sampled_token_ids == [[], []] and r.execute_model_state is None
    assert ev == ["record:npu-stream", "sync", "take_kv"]
    r.eplb.step.assert_called_once_with(is_dummy=False, is_profile=False)
    r.postprocess_num_computed_tokens.assert_called_once_with(gb)
    assert torch.equal(r.model_state.postprocess_state.call_args.args[0], gb.idx_mapping)
    if local_req_ids is None:
        st: Any = AscendModelState.__new__(AscendModelState)
        st.global_kv_prefill, st.kvpp_is_dummy_run, st.finish_execution, st.model = False, False, _M(), _NS()
        r.model_state, obs, kvg, rm = st, {}, _NS(handle_preemptions=_M()), object()

        def _fexec(self: Any, _so: Any, **_kw: Any) -> None:
            obs["flag"] = self.model_state.global_kv_prefill
            with patch(
                "vllm.v1.worker.gpu.model_states.default.DefaultModelState.prepare_dummy_inputs", return_value={}
            ):
                obs["dummy_inputs"] = self.model_state.prepare_dummy_inputs(1, 1)

        p_vals = {
            f"{_MR}has_kv_transfer_group": True,
            f"{_MR}get_kv_transfer_group": kvg,
            f"{_MR}should_skip_allreduce_across_dp_group": False,
            f"{_MR}d2h_retire": None,
            f"{_MR}lmhead_tp_enable": False,
        }
        with ExitStack() as es:
            for k, v in p_vals.items():
                es.enter_context(patch(k, return_value=v))
            es.enter_context(patch("vllm.v1.worker.gpu.model_runner.GPUModelRunner.execute_model", new=_fexec))
            r.execute_model(
                _NS(total_num_scheduled_tokens=1, kv_connector_metadata=None, preempted_req_ids=None), dummy_run=True
            )
            kvg.handle_preemptions.assert_not_called()
            assert (
                obs == {"flag": True, "dummy_inputs": {"global_kv_prefill": True}}
                and not r.model_state.global_kv_prefill
            )
            so = _NS(
                total_num_scheduled_tokens=4,
                num_scheduled_tokens={"r0": 4},
                kv_connector_metadata=rm,
                preempted_req_ids=None,
            )
            r.execute_model(so, dummy_run=False)
            kvg.handle_preemptions.assert_called_once_with(rm)
