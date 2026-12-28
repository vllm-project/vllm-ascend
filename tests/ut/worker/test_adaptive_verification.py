from contextlib import nullcontext
from functools import partial
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode import acceptance_estimator as estimator_module
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive
from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream_dflash

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadataBuilder
from vllm_ascend.attention.dsa_v1 import AscendDSABackend, AscendDSAMetadataBuilder
from vllm_ascend.attention.dsa_v41 import DeepseekV41StateBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAMetadataBuilder
from vllm_ascend.patch.worker import patch_adaptive_verification as adaptive_patch
from vllm_ascend.patch.worker import patch_model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as dflash_module
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


@pytest.mark.parametrize(
    "builder_cls",
    [AscendDSAMetadataBuilder, AscendSFAIndexerMetadataBuilder, AscendSFAMetadataBuilder, AscendDSAPCPMetadataBuilder],
)
@pytest.mark.parametrize(
    "method,adaptive,num_speculative_tokens,expected_bound",
    [
        (None, False, None, 1),
        ("mtp", True, None, 1),
        ("mtp", True, 1, 2),
        ("mtp", False, 5, 6),
        ("mtp", True, 5, 6),
        ("dflash2", True, 5, 6),
        ("dspark", True, 5, 6),
    ],
)
def test_adaptive_verification_backend_capabilities(
    builder_cls, method, adaptive, num_speculative_tokens, expected_bound
):
    speculative_config = (
        None
        if method is None
        else SimpleNamespace(
            method=method,
            enable_adaptive_verification=adaptive,
            num_speculative_tokens=num_speculative_tokens,
            parallel_drafting=method in ("dflash2", "dspark"),
            max_num_new_slots_for_drafting=0,
        )
    )
    config = SimpleNamespace(speculative_config=speculative_config)
    spec = Mock()
    assert builder_cls.get_cudagraph_support(config, spec) is AttentionCGSupport.UNIFORM_BATCH
    assert builder_cls.get_varlen_cudagraph_max_query_len(config, spec) == expected_bound


@pytest.mark.parametrize(
    ("adaptive_verification", "context_len", "expected"),
    [
        (object(), 8192, True),
        (object(), 0, False),
        (None, 8192, False),
    ],
)
def test_adaptive_tail_dummy_run_balances_moe_routing(adaptive_verification, context_len, expected):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_block_zeroer = None
    runner.input_buffers = SimpleNamespace(dummy_num_tokens=None)  # type: ignore[assignment]
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    runner.debugger = None
    runner.adaptive_verification = adaptive_verification
    runner.ascend_config = SimpleNamespace(xlite_graph_config=SimpleNamespace(enabled=False))
    runner.eplb = Mock()
    observed = []

    def fake_dummy_run(*args, **kwargs):
        observed.append(get_mrv2_in_profile_run())
        return None, None

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=fake_dummy_run),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
    ):
        runner._dummy_run(256, context_len=context_len)

    assert observed == [expected]
    runner.eplb.step.assert_called_once_with(is_dummy=True, is_profile=False)
    assert get_mrv2_in_profile_run() is False


@pytest.mark.parametrize(
    "local_reqs,dp_reqs,target_capacity,expected_reqs",
    [(1, 3, 16, 1), (0, 3, 16, 3), (0, 1, 8, 1)],
    ids=["real-rank", "idle-rank", "idle-rank-single-request"],
)
def test_adaptive_draft_uses_its_own_request_count(monkeypatch, local_reqs, dp_reqs, target_capacity, expected_reqs):
    dummy = local_reqs == 0
    batch_reqs = target_capacity if dummy else local_reqs
    batch = SimpleNamespace(
        num_reqs=batch_reqs,
        num_tokens=target_capacity,
        is_prefilling_np=np.zeros(batch_reqs, dtype=bool),
        seq_lens_cpu_upper_bound=torch.ones(batch_reqs, dtype=torch.int32),
    )
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model_state = SimpleNamespace(force_draft=False, prepare_draft_inputs=lambda shared, groups: False)
    spec.context_kv_only = False
    spec.attn_groups = [[SimpleNamespace(kernel_block_stride=0, kernel_block_size=32)]]
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.enable_adaptive_verification = True
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(), model_config=SimpleNamespace(max_model_len=128)
    )
    spec.input_buffers = SimpleNamespace(positions=torch.arange(80))
    spec.max_num_reqs, spec.max_num_tokens = 16, 80
    spec.num_query_per_req = spec.num_speculative_steps = 5
    spec.dp_size, spec.dp_rank, spec.dcp_size = 3, 0 if local_reqs else 2, 1
    spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, [0]
    spec.block_tables = SimpleNamespace(
        slot_mappings=[None], input_block_tables=[None], block_sizes=[32], cp_rank=0, cp_interleave=1
    )
    spec._context_slot_mappings = [None]
    spec.parallel_drafting_token_id, spec.sample_from_anchor = 0, False
    spec.query_cudagraph_manager = None
    for name in ("context_positions", "sample_indices", "sample_pos", "sample_idx_mapping", "temperature", "seeds"):
        setattr(spec, name, None)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(dspark_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(dspark_module, "build_attn_metadata_factory", lambda *args, **kwargs: nullcontext())
    # Inspect final launcher arguments after the main-only block_stride adapter.
    prepare_inputs_signature = signature(dflash_module.prepare_dflash_inputs_triton)
    prepare_inputs = Mock()
    monkeypatch.setattr(dflash_module, "prepare_dflash_inputs_triton", prepare_inputs)
    prepare_entry = dflash_module._prepare_dflash_inputs_with_block_stride
    monkeypatch.setattr(upstream_dflash, "prepare_dflash_inputs", prepare_entry)

    class InputsPrepared(Exception):
        pass

    # Stop after real propose() prepares inputs and constructs the draft DP
    # agreement, before dispatch can enter graph/device/collective execution.
    dispatch = Mock(side_effect=InputsPrepared)
    monkeypatch.setattr(upstream_dflash, "dispatch_cg_and_sync_dp", dispatch)
    target_sync = DPSyncState(
        num_tokens_across_dp=torch.full((3,), target_capacity),
        uniform_token_count=None,
        eager=False,
        num_reqs=dp_reqs,
        max_query_len=None,
    )
    with pytest.raises(InputsPrepared):
        spec.propose(
            batch,
            {},
            {},
            torch.empty(0),
            None,
            *[torch.zeros(16) for _ in range(6)],
            dp_sync_state=target_sync,
            dummy_run=dummy,
        )

    prepare_inputs.assert_called_once()
    args = prepare_inputs_signature.bind(*prepare_inputs.call_args.args, **prepare_inputs.call_args.kwargs).arguments
    assert args["block_size"] == 32
    assert args["num_query_per_req"] == 5
    assert args["num_reqs_override"] == expected_reqs
    assert dispatch.call_args.args[1:3] == (expected_reqs, dp_reqs * 5)
    draft_sync = dispatch.call_args.kwargs["dp_sync_state"]
    assert draft_sync is not None
    torch.testing.assert_close(draft_sync.num_tokens_across_dp, torch.full((3,), dp_reqs * 5))
    assert batch.num_reqs == batch_reqs


@pytest.fixture
def cpu_manager_resources(monkeypatch):
    # Replace only device resources so the real manager and budget logic still run.
    empty = torch.empty

    def unpinned_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", unpinned_empty)
    monkeypatch.setattr(adaptive, "new_d2h_stream", Mock())
    monkeypatch.setattr(torch, "Event", Mock())
    monkeypatch.setattr(torch.accelerator, "current_stream", Mock())
    monkeypatch.setattr(adaptive, "stream", lambda *args: nullcontext())
    monkeypatch.setattr(adaptive, "CpuGpuBuffer", partial(adaptive.CpuGpuBuffer, pin_memory=False))


def _attn_group(backend, builder):
    return SimpleNamespace(
        backend=backend,
        get_metadata_builder=lambda _: builder,
        metadata_builders=[builder],
        kv_cache_spec=Mock(),
        layer_names=[backend.__name__],
    )


@pytest.mark.parametrize("fail", [False, True])
def test_c2_calibration_scopes_scratch_pages_without_replacing_step_timing(monkeypatch, fail):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.model_state = SimpleNamespace(c2_calibration=None)
    runner.attn_groups = [[_attn_group(DeepseekV41StateBackend, Mock())]]
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    valid = StepTimingSample(1.0, 0.5, 4, 2, True)
    oversized = StepTimingSample(0.1, 0.1, 6, 3, False)
    timings = [valid, oversized]
    collector = Mock()
    collector.collect.return_value = nullcontext(timings)
    runner.step_timing = collector
    runner.cudagraph_manager = Mock()
    runner.adaptive_verification = manager = Mock()
    manager.batches_to_profile.return_value = [{"num_tokens": 4}, {"num_tokens": 6}]
    seen = []

    def run(num_tokens, **kwargs):
        count = num_tokens // 2
        seen.append(count)
        table = torch.arange(count, dtype=torch.int32).view(-1, 1)
        assert runner.step_timing is collector
        calibration = runner.model_state.c2_calibration
        assert calibration is not None
        calibration.prepare((table,), count)
        assert table.flatten().tolist() == ([1, 2] if count == 2 else [0, 0, 0])
        if fail:
            raise RuntimeError("dummy forward failed")

    monkeypatch.setattr(runner, "_dummy_run", run)
    if fail:
        with pytest.raises(RuntimeError, match="dummy forward failed"):
            runner.profile_adaptive_verification()
        manager.set_initial_cost_curves.assert_not_called()
    else:
        runner.profile_adaptive_verification()
        assert seen == [2, 3]
        manager.set_initial_cost_curves.assert_called_once_with([valid])
    assert runner.step_timing is collector
    assert runner.model_state.c2_calibration is None


def _adaptive_manager_kwargs(groups, enabled=True, steps=3):
    req_states = SimpleNamespace(
        num_speculative_steps=steps,
        device=torch.device("cpu"),
        max_num_reqs=2,
        max_num_batched_tokens=16,
        req_id_to_index={"a": 0, "b": 1},
        num_computed_tokens_np=np.zeros(2, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.zeros(2, dtype=np.int32)),
    )
    config = SimpleNamespace(
        use_v2_model_runner=True,
        max_concurrent_batches=2,
        speculative_config=SimpleNamespace(
            method="mtp", num_speculative_tokens=3, parallel_drafting=False, max_num_new_slots_for_drafting=0
        ),
    )
    return dict(
        enable_adaptive_verification=enabled,
        attn_groups=[groups],
        req_states=req_states,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=16,
        vllm_config=config,
    )


@pytest.mark.parametrize(
    "enabled,steps,unsupported,error",
    [
        (False, 3, "host", None),
        (True, 3, None, None),
        (True, 4, None, "vary up to 5"),
        (True, 3, "host", "does not support"),
        (True, 3, AscendDSAMetadataBuilder, "AscendDSABackend allows none"),
        (True, 3, AscendSFAMetadataBuilder, "AscendSFABackend allows none"),
        (True, 3, AscendSFAIndexerMetadataBuilder, "AscendSFAIndexerBackend allows none"),
    ],
    ids=["off", "supported", "over-bound", "host-lengths", "dsa", "sfa", "indexer"],
)
def test_adaptive_verification_admission(cpu_manager_resources, monkeypatch, enabled, steps, unsupported, error):
    groups = [
        _attn_group(AscendDSABackend, AscendDSAMetadataBuilder),
        _attn_group(AscendSFABackend, AscendSFAMetadataBuilder),
        _attn_group(AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder),
    ]
    if unsupported == "host":
        monkeypatch.setattr(AscendSFABackend, "supports_device_cpu_query_lens_mismatch", classmethod(lambda cls: False))
    elif unsupported is not None:
        monkeypatch.setattr(unsupported, "get_varlen_cudagraph_max_query_len", classmethod(lambda *args: None))
    kwargs = _adaptive_manager_kwargs(groups, enabled=enabled, steps=steps)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        manager = adaptive.maybe_create_adaptive_verification_manager(**kwargs)
        if enabled:
            assert isinstance(manager, adaptive.AdaptiveVerificationManager)
        else:
            assert manager is None


@pytest.mark.parametrize(
    "pcp_size,dcp_size,shard_sampling", [(1, 1, False), (1, 1, True), (2, 1, False), (2, 2, False)]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_adaptive_verification_manager_initialization(
    cpu_manager_resources, monkeypatch, enabled, pcp_size, dcp_size, shard_sampling
):
    kwargs = _adaptive_manager_kwargs([_attn_group(AscendSFABackend, AscendSFAMetadataBuilder)], enabled=enabled)
    group = kwargs["attn_groups"][0][0]
    group.layer_names = ["target"]
    speculator = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    speculator.speculative_config = kwargs["vllm_config"].speculative_config
    speculator.speculative_config.prefill_context_kv_only = False
    speculator.draft_attn_layer_names = {"draft"}
    speculator.enable_adaptive_verification = enabled
    cache_spec = SimpleNamespace(
        block_size=128,
        uses_slot_mapping=True,
        dcp_sharded=False,
        block_table_token_alignment=1,
        max_num_blocks_per_req=lambda *args: 1,
    )
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(
            cp_kv_cache_interleave_size=1,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pcp_shard_decode_requests=pcp_size > 1 and dcp_size == 1,
        ),
        is_encoder_decoder=False,
        max_model_len=128,
        speculator=speculator,
        vllm_config=kwargs["vllm_config"],
        device=torch.device("cpu"),
        jit_warmup_registry=SimpleNamespace(activate=nullcontext),
        model_state=SimpleNamespace(
            get_additional_cg_support=lambda: (AttentionCGSupport.ALWAYS, None),
            num_new_sampled_tokens_per_step=1,
        ),
        req_states=kwargs["req_states"],
        input_buffers=SimpleNamespace(query_start_loc=kwargs["query_start_loc"]),
        vocab_size=128,
        max_num_reqs=2,
        max_num_tokens=16,
        dcp_size=dcp_size,
        dcp_rank=0,
        batch_sharder=object() if shard_sampling else None,
    )
    upstream = patch_model_runner.upstream
    monkeypatch.setattr(
        upstream,
        "init_attn_backend",
        lambda *args, **kw: (kwargs["attn_groups"], attn_utils.AttentionCGSupportInfo(), [128]),
    )
    manager_call = Mock(wraps=upstream.maybe_create_adaptive_verification_manager)
    monkeypatch.setattr(upstream, "maybe_create_adaptive_verification_manager", manager_call)

    class BeforeCacheAllocation(Exception):
        pass

    # Stop after the real manager call, before device cache allocation or graph setup.
    monkeypatch.setattr(upstream, "BlockTables", Mock(side_effect=BeforeCacheAllocation))
    cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=cache_spec,
                layer_names=["target", "draft"],
                block_size=128,
                block_table_width=lambda *args: 128,
                uses_slot_mapping=True,
                dcp_sharded=False,
                sliding_window_reach=0,
            )
        ]
    )
    with pytest.raises(BeforeCacheAllocation):
        GPUModelRunner.initialize_kv_cache(runner, cache_config)
    manager_call.assert_called_once()
    assert manager_call.call_args.kwargs["enable_adaptive_verification"] is enabled
    copy_counts = shard_sampling or runner.parallel_config.pcp_shard_decode_requests
    assert manager_call.call_args.kwargs["copy_admitted_drafts_to_host"] is copy_counts
    assert manager_call.call_args.kwargs["target_layer_names"] == {"target"}
    assert "pcp_group" not in manager_call.call_args.kwargs
    assert (runner.adaptive_verification is not None) is enabled
    if enabled:
        assert isinstance(runner.adaptive_verification, adaptive.AdaptiveVerificationManager)
        assert runner.adaptive_verification.req_states is runner.req_states


@pytest.mark.parametrize("speculator_cls", [AscendMTPSpeculator, AscendDFlash2Speculator])
@pytest.mark.parametrize("enabled", [False, True])
def test_adaptive_verification_estimator_lifecycle(monkeypatch, speculator_cls, enabled):
    # CPU-only vLLM exposes a Triton placeholder without these host utilities.
    monkeypatch.setattr(estimator_module.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)
    monkeypatch.setattr(estimator_module.triton, "cdiv", lambda a, b: (a + b - 1) // b, raising=False)
    speculator = speculator_cls.__new__(speculator_cls)
    draft_config = SimpleNamespace(get_hidden_size=lambda: 8, get_vocab_size=lambda: 8)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp" if speculator_cls is AscendMTPSpeculator else "dflash2",
            enable_adaptive_verification=enabled,
            num_speculative_tokens=3,
            draft_model_config=draft_config,
            draft_decode_context_parallel_size=1,
            use_local_argmax_reduction=False,
            draft_sample_method="greedy",
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        model_config=SimpleNamespace(
            supports_multimodal_inputs=False, max_model_len=128, dtype=torch.float32, use_fp64_gumbel=False
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
    )
    monkeypatch.setattr(upstream_speculator, "_target_feeds_hc_residual", lambda config: False)
    # Exercise the shared constructor's config -> enable -> estimator policy,
    # without method-specific attention/graph buffers or model discovery.
    upstream_speculator.DraftModelSpeculator.__init__(speculator, config, torch.device("cpu"))
    assert speculator.enable_adaptive_verification is enabled
    assert speculator.use_acceptance_estimator is enabled
    # Skip only checkpoint loading. Inherited load_model must create the real estimator.
    monkeypatch.setattr(speculator, "load_draft_model", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(upstream_speculator, "get_layers_from_vllm_config", lambda *args: {})
    speculator.load_model(torch.nn.Identity())
    assert isinstance(speculator.acceptance_estimator, estimator_module.OnlineAcceptanceEstimator) is enabled
    kernels = {}
    for name in ("_local_max_sumexp_kernel", "_predict_kernel", "_accumulate_kernel"):
        kernel = Mock()
        kernel.__getitem__ = Mock(return_value=Mock())
        monkeypatch.setattr(estimator_module, name, kernel)
        kernels[name] = kernel.__getitem__.return_value
    logits, mapping, step = torch.zeros(2, 8), torch.tensor([1, 0]), torch.tensor([0, 1])
    sampled, rejected = torch.tensor([2, 1]), torch.tensor([1, 2])
    if speculator_cls is AscendMTPSpeculator:
        speculator.model.compute_logits = Mock(return_value=logits)
        speculator.sample_draft(
            torch.zeros(2, 8), torch.zeros(2), mapping, speculator.temperature, speculator.seeds, step, None
        )
        prediction_mapping, prediction_step = mapping, step
    else:
        # Model forward and candidate walk are device boundaries. Keep the real
        # DFlash2 generation method that hands realized candidate scores to AV.
        speculator._run_model = Mock(return_value=torch.zeros(6, 8))
        speculator.sample_indices = torch.arange(6)
        speculator.sample_pos = torch.arange(6)
        speculator.sample_idx_mapping = mapping.repeat_interleave(3)
        speculator.sample_col = torch.arange(3).repeat(2)
        speculator.top_k = 2
        candidate_scores = torch.zeros(2, 3, 2)
        speculator.model.compute_candidates = Mock(
            return_value=(torch.zeros(6, 2, dtype=torch.int64), torch.zeros(6, 2))
        )
        speculator._score_candidates = Mock(return_value=candidate_scores)
        speculator.candidate_sampler = SimpleNamespace(sample=Mock(), scores=candidate_scores)
        speculator._generate_draft(2, 6, {}, {}, None)
        speculator.candidate_sampler.sample.assert_called_once()
        prediction_mapping, prediction_step = speculator.sample_idx_mapping, speculator.sample_col
    speculator.observe_verification(mapping, sampled, rejected)
    for kernel in kernels.values():
        assert kernel.call_count == int(enabled)
    if enabled:
        prediction_args = kernels["_predict_kernel"].call_args.args
        assert prediction_args[4] is speculator.acceptance_estimator.valid
        assert prediction_args[6] is speculator.draft_token_confidence_probs
        torch.testing.assert_close(prediction_args[14], prediction_mapping)
        torch.testing.assert_close(prediction_args[16], prediction_step)
        feedback_args = kernels["_accumulate_kernel"].call_args.args
        assert feedback_args[2] is mapping
        assert feedback_args[3] is sampled
        assert feedback_args[4] is rejected
        assert speculator.acceptance_estimator._steps_since_refit == 1


def _budget_inputs():
    return (np.array([4, 4]), np.array([3, 3]), np.array([0, 1]))


def test_adaptive_verification_budget(cpu_manager_resources, monkeypatch):
    kwargs = _adaptive_manager_kwargs([_attn_group(AscendSFABackend, AscendSFAMetadataBuilder)])
    manager = adaptive.maybe_create_adaptive_verification_manager(**kwargs)
    tp_group = SimpleNamespace(broadcast_object=lambda value, src: value)
    monkeypatch.setattr(adaptive, "get_tp_group", lambda: tp_group)
    # Supply a deterministic profile through the real cost-table builder.
    manager.set_cost_curves([(1, 1.0), (2, 1.0)], [(n, float(n)) for n in range(1, 17)])
    budget_inputs = _budget_inputs()
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([1, 0]))
    high = torch.full((2, 3), 0.99)
    low = torch.tensor([[0.01, 0.02, 0.03], [0.02, 0.01, 0.03]])
    manager.record_confidences(high, batch)
    assert manager.get_num_tokens(*budget_inputs) == 8
    manager.record_confidences(low, batch)
    torch.testing.assert_close(manager._confidence_probs, low.flip(0))
    # The double buffer reads the preceding step, not the just-recorded values.
    assert manager.get_num_tokens(*budget_inputs) == 8
    manager.record_confidences(low, batch)
    assert manager.get_num_tokens(*budget_inputs) == 2
    drafts, non_drafts, budget = manager._batch_budget
    np.testing.assert_array_equal(drafts, [3, 3])
    np.testing.assert_array_equal(non_drafts, [1, 1])
    assert budget == 0
    descriptor = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=5, max_query_len=4)
    assert manager.refill_draft_budget(descriptor, SimpleNamespace(), 2, decode_graph_eligible=True) == 5
    assert manager._batch_budget[2] == 3


@pytest.mark.parametrize("budget", [0, 3, 6])
def test_adaptive_verification_pcp_consensus(cpu_manager_resources, monkeypatch, budget):
    """Rank-local estimates and rankings must yield the PCP leader's boundaries."""
    kwargs = _adaptive_manager_kwargs([_attn_group(AscendSFABackend, AscendSFAMetadataBuilder)])
    leader_curves = ([(1, 1.0), (2, 1.0)], [(n, float(n)) for n in range(1, 17)])
    tp_group = Mock()
    tp_group.broadcast_object.side_effect = lambda value, src: value
    pcp_group = Mock()
    pcp_group.world_size = 2
    pcp_group.broadcast_object.side_effect = [(*leader_curves, 0.25), (budget, 0.5)]

    def receive_leader_counts(capacities, src):
        capacities.copy_(torch.tensor([1, 2], dtype=torch.int32))

    pcp_group.broadcast.side_effect = receive_leader_counts
    monkeypatch.setattr(adaptive_patch, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(adaptive_patch, "get_pcp_group", lambda: pcp_group)
    manager = adaptive.maybe_create_adaptive_verification_manager(**kwargs, copy_admitted_drafts_to_host=True)
    manager.set_cost_curves([(1, 100.0), (2, 200.0)], [(1, 200.0), (16, 300.0)])
    expected = adaptive.build_cost_tables_from_curves(*leader_curves, 2, 16)
    for actual_table, expected_table in zip(manager.cost_tables, expected):
        np.testing.assert_array_equal(actual_table, expected_table)

    assert manager.get_num_tokens(*_budget_inputs()) == 2 + budget
    assert tp_group.broadcast_object.call_count == pcp_group.broadcast_object.call_count == 2
    assert manager.kv_cost_ms_per_token == 0.25
    assert manager._draft_stop_threshold == 0.5

    # Substitute only the device-ranking kernel and async transfer. The real
    # reallocation method must broadcast counts before building both offsets.
    rank_drafts = Mock(
        side_effect=lambda probs, stride, mapping, counts, *args, **kwargs: counts.copy_(torch.tensor([3, 0]))
    )
    monkeypatch.setattr(adaptive, "_assign_draft_token_budget_kernel", Mock(__getitem__=Mock(return_value=rank_drafts)))
    monkeypatch.setattr(adaptive, "async_tensor_h2d", lambda value, out: out.copy_(torch.as_tensor(value)))
    mapping = torch.tensor([0, 1])
    logits, queries, actual_budget, admitted = manager.reallocate_drafts(mapping)
    expected_offsets = {0: [0, 1, 2], 3: [0, 2, 5], 6: [0, 4, 8]}[budget]
    torch.testing.assert_close(queries, torch.tensor(expected_offsets, dtype=torch.int32))
    torch.testing.assert_close(logits, queries)
    assert actual_budget == budget
    if budget == 3:
        np.testing.assert_array_equal(admitted.wait(), [1, 2])
    else:
        assert admitted is None
    assert rank_drafts.call_count == tp_group.broadcast.call_count == pcp_group.broadcast.call_count == int(budget == 3)


def test_adaptive_verification_without_pcp_preserves_tp_group(monkeypatch):
    tp_group = Mock()
    monkeypatch.setattr(adaptive_patch, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(adaptive_patch, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    assert adaptive_patch.get_adaptive_verification_group() is tp_group
