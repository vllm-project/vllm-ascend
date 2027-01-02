import ast
from collections import deque
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pytest
import torch
from vllm import envs
from vllm.config import CompilationMode, CUDAGraphMode, ParallelConfig
from vllm.config.attention import AttentionConfig
from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.offloader.base import NoopOffloader, get_offloader, set_offloader
from vllm.model_executor.offloader.base import create_offloader as create_vllm_offloader
from vllm.sequence import IntermediateTensors
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.worker.gpu import model_runner as vllm_model_runner
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import BatchReqState, ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig

from tests.ut.worker.mxfp_utils import make_mxfp_layer
from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.attention.attention_c8_mxfp import (
    mxfp_paged_cache_views,
    mxfp_v_scale_cache_shape,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.mxfp_v_scale import (
    MXFPVScale,
    QSAMXFPVScale,
    bound_mxfp_v_scales,
    fill_mxfp_v_scale_cache,
    restore_mxfp_v_scales,
)
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.model_executor.offloader import AscendPrefetchOffloader
from vllm_ascend.observability.msprobe_dumper import MsProbeDumper
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.pcp_manager import AscendPCPDecodeBalanceManager, AscendPCPManager
from vllm_ascend.worker.v2.spec_decode import pcp_utils as draft_pcp_utils
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as ascend_dflash
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as ascend_dspark


def _make_runner():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.model = torch.nn.Module()
    runner._is_diffusion_gemma = False
    runner.ascend_config = SimpleNamespace(
        pcp_decode_balance_policy="round_robin",
        pcp_decode_balance_flatten_guard_tau=0.10,
        scheduler_config=SimpleNamespace(),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        kvpp_config=SimpleNamespace(size=1),
    )
    runner.vllm_config = SimpleNamespace(
        speculative_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pcp_shard_decode_requests=False,
        ),
    )
    runner.max_num_tokens = 16
    runner.max_num_reqs = 16
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="other_model"),
        # GPUModelRunner.load_model reads this on main (sleep-mode memory pool).
        enable_sleep_mode=False,
        use_mla=False,
    )
    runner.kv_cache_config = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    runner.kvpp = SimpleNamespace(complete_forward=lambda: None)  # type: ignore[assignment]
    runner.model_state = SimpleNamespace(kvpp_is_dummy_run=False, finish_execution=Mock(), postprocess_state=Mock())
    runner.prompt_logprobs_worker = None
    runner.execute_model_state = None
    runner.dcp_size = 1
    runner.pcp_manager = None
    runner.use_pp = False
    runner.is_last_pp_rank = False
    runner.is_pooling_model = False
    # Dump contract from the production initializer; helpers no-op on None.
    runner._msprobe = None
    runner.attn_groups = []
    runner._target_uses_flashmla = False
    runner.pcp_manager = None
    runner.adaptive_verification = None
    runner.input_buffers = SimpleNamespace(dummy_num_tokens=None)  # type: ignore[assignment]
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    runner.use_fia = False
    runner.sync_spec_pp_cpu_counts = False
    runner.speculative_config = None
    runner.speculator = None
    # vLLM main suppresses EPLB even for `skip_eplb` dummy runs, so the
    # attribute must exist on every runner built here.
    runner.eplb = SimpleNamespace(suppress=nullcontext, step=Mock())  # type: ignore[assignment]
    # Set by NPUModelRunner.__init__ on real instances.
    runner._finegrained_tp_requires_graph = False
    # Empty groups keep prepare_dummy_attn's V4.1 ring-state prep a no-op;
    # these tests focus on buffer refresh / upstream passthrough only.
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    return runner


# Original suite cross-multiplied the hand-enumerated (dummy, profile, fail)
# tuples (6) x lmhead_tp (2) x dcp_size (2) x base_can_skip (2) into 48
# identical-body cases; the boolean axes keep dedicated sweeps over a fixed
# tuple instead of the full cross product.
_SKIP_SCOPES_FULL_TUPLES = [
    (False, False, False),
    (False, False, True),
    (True, False, False),
    (True, False, True),
    (False, True, False),
    (False, True, True),
]


def _run_metadata_and_dp_skip_scopes(monkeypatch, dummy, profile, fail, lmhead_tp, dcp_size, base_can_skip):
    runner = _make_runner()
    runner.dcp_size = dcp_size
    runner.vllm_config.speculative_config = SimpleNamespace(
        method="dspark", uses_dynamic_speculative_decoding=lambda: False
    )
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={}, skip_drafts=True)
    active = set()
    events: list[str | tuple[str, bool]] = []

    @contextmanager
    def scope(name):
        active.add(name)
        try:
            yield
        finally:
            active.remove(name)

    module = "vllm_ascend.worker.v2.model_runner."
    monkeypatch.setattr(module + "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(module + "requires_collective_draft_step", lambda _: True)
    monkeypatch.setattr(
        module + "should_skip_allreduce_across_dp_group",
        lambda _config, *, require_fused_mc2_for_decode, **kwargs: require_fused_mc2_for_decode and base_can_skip,
    )
    monkeypatch.setattr(module + "lmhead_tp_enable", lambda: lmhead_tp)
    monkeypatch.setattr(module + "requires_lmhead_dp_sync", lambda _config: lmhead_tp and dcp_size == 1)
    monkeypatch.setattr(module + "skip_dp_coordination", lambda: scope("dp_skip"))
    runner.model_state.finish_execution.side_effect = lambda *, failed: events.append(("finish", failed))

    def send_draft_kv(_output):
        assert active == set()
        events.append("draft")

    draft_sender = Mock(side_effect=send_draft_kv)
    monkeypatch.setattr(runner, "_maybe_send_draft_kv", draft_sender)

    def forward(_self, _output, **kwargs):
        expected_skip = base_can_skip and (not lmhead_tp or dcp_size > 1)
        assert active == ({"dp_skip"} if expected_skip else set())
        assert runner.model_state.force_draft is (expected_skip and not profile)
        assert scheduler_output.skip_drafts is (not (dummy and expected_skip and not profile))
        assert kwargs["dummy_run"] is dummy
        assert kwargs["is_profile"] is profile
        events.append("forward")
        if fail:
            raise ValueError("forward failed")
        return "output"

    monkeypatch.setattr(GPUModelRunner, "execute_model", forward)
    if fail:
        with pytest.raises(ValueError, match="forward failed"):
            runner.execute_model(scheduler_output, dummy_run=dummy, is_profile=profile)
    else:
        assert runner.execute_model(scheduler_output, dummy_run=dummy, is_profile=profile) == "output"
    assert active == set()
    runner.model_state.finish_execution.assert_called_once_with(failed=fail)

    expected = ["forward", ("finish", fail)]
    if not (fail or dummy or profile):
        expected.append("draft")
        draft_sender.assert_called_once_with(scheduler_output)
    else:
        draft_sender.assert_not_called()
    assert events == expected


@pytest.mark.parametrize(
    ("dummy", "profile", "fail"),
    _SKIP_SCOPES_FULL_TUPLES,
)
def test_skip_scopes_tuple_matrix(monkeypatch, dummy, profile, fail):
    _run_metadata_and_dp_skip_scopes(monkeypatch, dummy, profile, fail, lmhead_tp=False, dcp_size=1, base_can_skip=True)


@pytest.mark.parametrize("base_can_skip", [False, True])
@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("lmhead_tp", [False, True])
def test_skip_scopes_boolean_sweeps(monkeypatch, lmhead_tp, dcp_size, base_can_skip):
    _run_metadata_and_dp_skip_scopes(monkeypatch, False, False, True, lmhead_tp, dcp_size, base_can_skip)


@pytest.mark.parametrize("legacy_worker", [False, True])
@pytest.mark.parametrize("ordinary_logprobs,fixed_token_scores", [(True, False), (False, True), (True, True)])
def test_lmhead_tp_rejects_unpadded_prompt_scoring(ordinary_logprobs, fixed_token_scores, legacy_worker):
    runner = _make_runner()
    runner.prompt_logprobs_worker = SimpleNamespace(
        uses_prompt_logprobs=np.array([ordinary_logprobs]),
        token_id_scores={"request": object()} if fixed_token_scores else {},
    )
    if legacy_worker:
        if not ordinary_logprobs:
            pytest.skip("fixed token scoring does not exist on verified main")
        del runner.prompt_logprobs_worker.token_id_scores
    with (
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=True),
        pytest.raises(NotImplementedError, match="not supported with lmhead TP"),
    ):
        runner.sample_tokens(None)


def _make_batch_state(
    computed: list[int], scheduled: list[int], prefill_lens: list[int], draft_tokens: int = 0
) -> BatchReqState:
    num_reqs = len(computed)
    is_prefilling = np.array(computed) < np.array(prefill_lens)
    prefill_runs_as_decode = is_prefilling & (np.array(scheduled) - draft_tokens == 1) & (np.array(computed) > 0)
    return BatchReqState(
        req_ids=[f"req-{i}" for i in range(num_reqs)],
        num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
        num_tokens=sum(scheduled),
        num_draft_tokens_np=np.full(num_reqs, draft_tokens, dtype=np.int32) if draft_tokens else None,
        idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
        prefill_len_np=np.array(prefill_lens, dtype=np.int32),
        num_computed_prefill_tokens_np=np.array(computed, dtype=np.int32),
        is_prefilling_np=is_prefilling,
        has_prefill=bool(is_prefilling.any()),
        max_seq_len_np=None,
        prefill_runs_as_decode_np=prefill_runs_as_decode,
        decode_graph_eligible=bool((prefill_runs_as_decode | ~is_prefilling).all()),
    )


@pytest.mark.parametrize(
    ("group_specs", "expected_target_flashmla"),
    [
        pytest.param(
            [(("target.0",), False), (("draft.0",), True)],
            False,
            id="draft-only-flashmla",
        ),
        pytest.param(
            [(("target.0",), False), (("draft.0",), False)],
            False,
            id="no-flashmla",
        ),
        pytest.param(
            [(("target.0",), True), (("draft.0",), False)],
            True,
            id="target-only-flashmla",
        ),
        pytest.param(
            [(("target.0",), True), (("draft.0",), True)],
            True,
            id="target-and-draft-flashmla",
        ),
        pytest.param(
            [(("target.0", "draft.0"), True)],
            True,
            id="shared-group-containing-target",
        ),
    ],
)
@pytest.mark.parametrize("batch_kind", ["pd_tail", "decode", "prefill"])
def test_flashmla_target_graph_gate_preserves_batch_semantics(group_specs, expected_target_flashmla, batch_kind):
    runner = _make_runner()
    runner.speculator = SimpleNamespace(draft_attn_layer_names={"draft.0"})
    runner.attn_groups = [
        [
            SimpleNamespace(
                layer_names=layer_names,
                get_metadata_builder=Mock(return_value=SimpleNamespace(flashmla_state=object() if flashmla else None)),
            )
            for layer_names, flashmla in group_specs
        ]
    ]
    runner._target_uses_flashmla = runner._has_target_flashmla_attention()
    assert runner._target_uses_flashmla is expected_target_flashmla
    runner.decode_query_len = 4
    runner.vllm_config.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    if batch_kind == "pd_tail":
        batch_state = _make_batch_state([127, 128], [4, 4], [128, 128], draft_tokens=3)
        upstream_uniform = 4
    elif batch_kind == "decode":
        batch_state = _make_batch_state([128, 128], [4, 4], [128, 128], draft_tokens=3)
        upstream_uniform = 4
    else:
        batch_state = _make_batch_state([0, 128], [4, 1], [128, 128])
        upstream_uniform = None

    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, upstream_uniform)):
        gathered, uniform = runner.gather_batch_req_state(SimpleNamespace(), False)

    # Cached PD tails carry an explicit decode override. Fresh prefill still
    # uses FIA, and draft-only FlashMLA must not reorder target requests.
    target_prefill = expected_target_flashmla and batch_kind == "prefill"
    order = [1, 0] if target_prefill else [0, 1]
    assert gathered.req_ids == [batch_state.req_ids[index] for index in order]
    for field in batch_state._fields:
        values = getattr(batch_state, field)
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(getattr(gathered, field), values[order])
    assert gathered.has_prefill is batch_state.has_prefill
    assert gathered.decode_graph_eligible is (batch_state.decode_graph_eligible and not target_prefill)
    assert uniform == (None if target_prefill else upstream_uniform)
    if not expected_target_flashmla:
        assert gathered is batch_state


@pytest.mark.parametrize("uses_flashmla", [False, True])
@pytest.mark.parametrize("draft_tokens", [0, 3])
def test_gather_batch_preserves_pd_tail_and_flashmla_request_order(uses_flashmla, draft_tokens):
    runner = _make_runner()
    runner._target_uses_flashmla = uses_flashmla
    runner.decode_query_len = 1 + draft_tokens
    runner.vllm_config.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    batch_state = _make_batch_state([127, 128], [runner.decode_query_len] * 2, [128, 128], draft_tokens)
    scheduler_output = SimpleNamespace()

    with patch.object(
        GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, runner.decode_query_len)
    ) as parent:
        gathered, uniform = runner.gather_batch_req_state(scheduler_output, False)

    parent.assert_called_once_with(scheduler_output, False)
    order = [0, 1]
    assert gathered.req_ids == [batch_state.req_ids[index] for index in order]
    for field in batch_state._fields:
        values = getattr(batch_state, field)
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(getattr(gathered, field), values[order])
    assert gathered.has_prefill is True
    assert gathered.decode_graph_eligible is True
    assert uniform == runner.decode_query_len
    np.testing.assert_array_equal(batch_state.is_prefilling_np, [True, False])
    if not uses_flashmla:
        assert gathered is batch_state


@pytest.mark.parametrize(
    "dcp_size,computed_prefill,draft_tokens,expected_mask,expected_graph_eligible,expected_dispatch_tokens",
    [
        (1, 127, 0, [True, False], True, 1),
        (1, 127, 3, [True, False], True, 4),
        (1, 0, 0, None, False, 2),
        (1, 0, 3, None, False, 6),
        (2, 127, 0, [True, False], True, 2),
        (2, 127, 5, [True, False], True, 12),
        (2, 0, 5, None, False, 10),
    ],
)
@pytest.mark.parametrize("backend", ["mla", "flashmla", "other"])
def test_gather_pcp_classifies_only_cached_one_token_prefill_as_decode(
    dcp_size,
    computed_prefill,
    expected_mask,
    expected_graph_eligible,
    expected_dispatch_tokens,
    backend,
    draft_tokens,
):
    runner = _make_runner()
    runner.dcp_size = dcp_size
    runner.model_config.use_mla = backend != "other"
    runner._target_uses_flashmla = backend == "flashmla"
    runner.vllm_config = SimpleNamespace(
        model_config=runner.model_config,
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp_size,
        ),
    )
    runner.pcp_manager = AscendPCPManager(
        2,
        0,
        torch.device("cpu"),
        shard_decode_requests=dcp_size == 1,
        dcp_world_size=dcp_size,
    )
    runner.pcp_manager.vllm_config = runner.vllm_config
    batch_state = _make_batch_state(
        [computed_prefill, 128],
        [1 + draft_tokens] * 2,
        [128 if computed_prefill else 1, 128],
        draft_tokens,
    )._replace(
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=False,
    )

    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, None)):
        gathered, uniform = runner.gather_batch_req_state(SimpleNamespace(), False)

    order = [1, 0] if backend == "flashmla" and computed_prefill == 0 else [0, 1]
    np.testing.assert_array_equal(gathered.is_prefilling_np, batch_state.is_prefilling_np[order])
    if expected_mask is None:
        assert gathered.prefill_runs_as_decode_np is None
        if backend != "flashmla":
            assert gathered is batch_state
    else:
        np.testing.assert_array_equal(gathered.prefill_runs_as_decode_np, np.array(expected_mask)[order])
    assert gathered.decode_graph_eligible is expected_graph_eligible
    assert uniform == (1 + draft_tokens if expected_graph_eligible else None)
    assert (
        runner.pcp_manager.get_num_tokens_for_dispatch(
            gathered.num_scheduled_tokens,
            gathered.is_prefilling_np,
        )
        == expected_dispatch_tokens
    )


def test_gather_pcp_flashmla_keeps_dispatch_mask_in_final_request_order():
    runner = _make_runner()
    runner._target_uses_flashmla = True
    runner.vllm_config = SimpleNamespace(
        model_config=runner.model_config,
        parallel_config=ParallelConfig(prefill_context_parallel_size=2, decode_context_parallel_size=1),
    )
    manager = AscendPCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
    manager.vllm_config = runner.vllm_config
    runner.pcp_manager = manager
    assert not hasattr(runner, "req_states")
    batch_state = _make_batch_state([0, 64, 127, 128], [1, 9, 4, 4], [1, 73, 128, 128])._replace(
        num_draft_tokens_np=np.array([0, 0, 3, 3], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=False,
    )

    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, None)):
        gathered, uniform = runner.gather_batch_req_state(SimpleNamespace(), False)

    assert gathered.req_ids == ["req-2", "req-3", "req-0", "req-1"]
    np.testing.assert_array_equal(gathered.prefill_runs_as_decode_np, [True, False, False, False])
    np.testing.assert_array_equal(batch_state.is_prefilling_np, [True, True, True, False])
    assert uniform is None
    assert not gathered.decode_graph_eligible
    # Rank 0 owns four decode tokens plus 1+3 prefill tokens; rank 1 owns
    # four decode tokens plus six prefill tokens. The stale mask sizes to 9.
    assert manager.get_num_tokens_for_dispatch(gathered.num_scheduled_tokens, gathered.is_prefilling_np) == 10


def test_flashmla_reorders_adaptive_budget_with_requests():
    runner = _make_runner()
    runner._target_uses_flashmla = True
    # Upstream sorts rows with drafts first, then favors the full decode length (4).
    # The fresh one-token prompt has three placeholders but remains a FlashMLA prefill.
    batch = _make_batch_state([0, 64, 0, 128], [4, 2, 4, 1], [1, 64, 4, 128])._replace(
        num_tokens=9,  # Seven base tokens plus two of the four scheduled drafts.
        num_draft_tokens_np=np.array([3, 1, 0, 0], dtype=np.int32),
    )
    runner.adaptive_verification = SimpleNamespace(
        _batch_budget=(batch.num_draft_tokens_np, np.array([1, 1, 4, 1], dtype=np.int32), 2)
    )

    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch, None)):
        gathered, _ = runner.gather_batch_req_state(SimpleNamespace(), False)

    assert gathered.req_ids == ["req-1", "req-3", "req-0", "req-2"]
    scheduled, base, budget = runner.adaptive_verification._batch_budget
    assert budget == 2
    np.testing.assert_array_equal(scheduled, [1, 0, 3, 0])
    np.testing.assert_array_equal(base, [1, 1, 1, 4])


@pytest.mark.parametrize("uses_flashmla", [False, True])
@pytest.mark.parametrize("graph_eligible", [False, True])
def test_gather_decode_batch_preserves_upstream_graph_gate(uses_flashmla, graph_eligible):
    runner = _make_runner()
    runner._target_uses_flashmla = uses_flashmla
    batch_state = _make_batch_state([128, 64], [1, 1], [128, 64])._replace(decode_graph_eligible=graph_eligible)
    expected_uniform = 1 if graph_eligible else None
    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, expected_uniform)):
        gathered, uniform = runner.gather_batch_req_state(SimpleNamespace(), False)

    assert gathered.req_ids == batch_state.req_ids
    assert gathered.has_prefill is False
    np.testing.assert_array_equal(gathered.is_prefilling_np, [False, False])
    assert gathered.decode_graph_eligible is graph_eligible
    assert uniform == expected_uniform


@pytest.mark.parametrize("uses_flashmla", [False, True])
def test_gather_dummy_batch_bypasses_flashmla(uses_flashmla):
    runner = _make_runner()
    runner._target_uses_flashmla = uses_flashmla
    scheduler_output = SimpleNamespace()
    with (
        patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(None, 4)) as parent,
        patch("vllm_ascend.worker.v2.model_runner.prepare_flashmla_batch_req_state") as prepare,
    ):
        assert runner.gather_batch_req_state(scheduler_output, True) == (None, 4)

    parent.assert_called_once_with(scheduler_output, True)
    prepare.assert_not_called()


@pytest.mark.parametrize("recompute", [False, True])
def test_flashmla_recompute_routes_single_token_prompt_as_decode(monkeypatch, recompute):
    runner = _make_runner()
    runner._target_uses_flashmla = False
    runner.vllm_config.attention_config = AttentionConfig(backend="FLASHMLA_MEGA_ATTN_DSV41")
    state = _make_batch_state([0, 0, 8], [1, 2, 1], [1, 2, 9])
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.is_pd_decode_recompute_scheduler_enabled", lambda _: recompute
    )

    with patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(state, None)):
        gathered, _ = runner.gather_batch_req_state(SimpleNamespace(), False)

    np.testing.assert_array_equal(gathered.prefill_runs_as_decode_np, [recompute, False, True])
    np.testing.assert_array_equal(gathered.is_prefilling_np, [True, True, True])
    assert not gathered.decode_graph_eligible


def test_no_zeroer_before_cache_initialization():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_block_zeroer = None
    runner._zero_null_block()


def test_capture_skips_memory_profile_and_cleans_each_recapture():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    events = Mock()
    runner.kv_block_zeroer = events

    def capture(self, *, profile_only):
        events.capture(profile_only)
        return 42

    with (
        patch.object(GPUModelRunner, "capture_model", capture),
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper"),
        patch("vllm_ascend.worker.v2.model_runner.communicator_switch"),
    ):
        assert runner.capture_model(profile_only=True) == 42
        assert runner.capture_model() == 42
        assert runner.capture_model() == 42
    assert events.mock_calls == [call.capture(True)] + [call.capture(False), call.zero_block_ids([0])] * 2


def test_capture_model_uses_ascend_context_and_encoder_update_stream():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_block_zeroer = Mock()
    manager = SimpleNamespace(update_stream=None)
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=True,
        encoder_runner=SimpleNamespace(cudagraph_manager=manager),
    )
    runner.update_stream = object()

    with (
        patch.object(GPUModelRunner, "capture_model", return_value=42) as parent_capture,
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper") as cuda_wrapper,
        patch("vllm_ascend.worker.v2.model_runner.communicator_switch") as switch,
    ):
        result = runner.capture_model()

    assert result == 42
    assert manager.update_stream is runner.update_stream
    parent_capture.assert_called_once_with()
    runner.kv_block_zeroer.zero_block_ids.assert_called_once_with([0])
    cuda_wrapper.assert_called_once_with()
    switch.assert_called_once_with()


@pytest.mark.parametrize("prefill_runs_as_decode", [False, True])
def test_pd_recompute_preserves_decode_graph_eligible_prefill(prefill_runs_as_decode):
    runner = _make_runner()
    runner.decode_query_len = 1
    batch_state = _make_batch_state([127, 0], [1, 1], [128, 1])
    batch_state = batch_state._replace(
        prefill_runs_as_decode_np=np.array([True, prefill_runs_as_decode]),
        decode_graph_eligible=prefill_runs_as_decode,
    )
    expected_uniform = 1 if prefill_runs_as_decode else None

    with (
        patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, expected_uniform)),
        patch.object(
            runner.vllm_config,
            "kv_transfer_config",
            SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        ),
    ):
        gathered, uniform = runner.gather_batch_req_state(SimpleNamespace(), False)

    np.testing.assert_array_equal(gathered.is_prefilling_np, [True, True])
    assert gathered.has_prefill is True
    assert gathered.decode_graph_eligible is prefill_runs_as_decode
    assert uniform == expected_uniform


def test_execute_model_skips_dp_coordination_when_safe():
    runner = _make_runner()
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
    coordination_context = MagicMock()

    with (
        patch.object(GPUModelRunner, "execute_model", return_value=None) as mock_execute_model,
        patch(
            "vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group",
            return_value=True,
        ) as mock_should_skip,
        patch(
            "vllm_ascend.worker.v2.model_runner.skip_dp_coordination",
            return_value=coordination_context,
        ) as mock_skip_context,
    ):
        runner.execute_model(scheduler_output)

    mock_should_skip.assert_called_once_with(runner.vllm_config, require_fused_mc2_for_decode=False)
    mock_skip_context.assert_called_once_with()
    coordination_context.__enter__.assert_called_once_with()
    coordination_context.__exit__.assert_called_once()
    mock_execute_model.assert_called_once()


def test_full_decode_only_keeps_graph_descriptor_request_count():
    runner = _make_runner()
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    runner.decode_query_len = 1
    query_start_loc_np = np.array([0, 1, 2, 2, 2, 2], dtype=np.int32)

    actual, num_reqs_padded = runner._pad_query_start_loc_for_fia(
        num_tokens_padded=4,
        num_reqs_padded=4,
        num_reqs=2,
        query_start_loc_np=query_start_loc_np,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_desc_num_reqs=4,
    )

    assert num_reqs_padded == 4
    np.testing.assert_array_equal(actual[:5], np.array([0, 1, 2, 3, 4], dtype=np.int32))


@pytest.mark.parametrize(
    "decode_query_len, query_lens, num_tokens_padded, descriptor_num_reqs, expected_query_start_loc",
    [
        (1, [4], 8, 8, [0, 4, 8]),
        (4, [4, 5], 16, 4, [0, 4, 9, 16]),
        (4, [2, 6], 16, 4, [0, 2, 8, 16]),
        (4, [2, 4], 8, 2, [0, 2, 6, 8]),
    ],
    ids=["non-mtp-prefill", "mtp-mixed", "mtp-uniform-average", "mtp-no-request-padding"],
)
def test_full_graph_non_uniform_queries_use_mixed_padding(
    decode_query_len, query_lens, num_tokens_padded, descriptor_num_reqs, expected_query_start_loc
):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.decode_query_len = decode_query_len
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL)
    num_reqs = len(query_lens)
    query_start_loc = np.full(descriptor_num_reqs + 2, sum(query_lens), dtype=np.int32)
    query_start_loc[: num_reqs + 1] = np.cumsum([0, *query_lens])

    padded_query_start_loc, num_reqs_padded = runner._pad_query_start_loc_for_fia(
        num_tokens_padded=num_tokens_padded,
        num_reqs_padded=descriptor_num_reqs,
        num_reqs=num_reqs,
        query_start_loc_np=query_start_loc,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_desc_num_reqs=descriptor_num_reqs,
    )

    assert num_reqs_padded == num_reqs + 1
    np.testing.assert_array_equal(padded_query_start_loc[: num_reqs_padded + 1], expected_query_start_loc)
    assert padded_query_start_loc[num_reqs_padded] == num_tokens_padded


@pytest.mark.parametrize(
    "query_lens,num_tokens_padded,num_reqs_padded,expected,expected_num_reqs",
    [
        ([3, 1], 8, 4, [0, 3, 4, 6, 8], 4),
        ([2, 3], 8, 2, [0, 2, 5, 8], 3),
        ([2, 3], 5, 2, [0, 2, 5], 2),
    ],
    ids=["spread-padding", "extra-padding-request", "no-padding"],
)
def test_adaptive_verification_pads_fia_query_boundaries(
    query_lens, num_tokens_padded, num_reqs_padded, expected, expected_num_reqs
):
    """Device-reallocated DSpark queries still match the FULL graph shape."""
    runner = NPUModelRunner.__new__(NPUModelRunner)
    num_reqs = len(query_lens)
    query_start_loc = np.full(max(num_reqs_padded + 2, 5), sum(query_lens), dtype=np.int32)
    query_start_loc[: num_reqs + 1] = np.cumsum([0, *query_lens])

    actual, actual_num_reqs = runner._pad_adaptive_query_start_loc_for_fia(
        num_tokens_padded,
        num_reqs_padded,
        num_reqs,
        query_start_loc,
    )

    assert actual_num_reqs == expected_num_reqs
    np.testing.assert_array_equal(actual[: len(expected)], expected)


def test_prepare_inputs_preserves_pcp_tokens_and_forwards_graph_padding():
    source_path = Path(__file__).parents[3] / "vllm_ascend" / "worker" / "v2" / "model_runner.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    padding_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "num_tokens_after_padding" for target in node.targets)
    ]
    partition_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "partition_batch"
    ]

    # prepare_inputs keeps the real global PCP batch when it is larger than the
    # graph descriptor, and forwards the whole descriptor through the retained
    # PCPManager API (vLLM #57980).
    assert len(padding_assignments) == 2
    assert ast.unparse(padding_assignments[0].value) == "max(num_tokens, batch_desc.num_tokens)"
    assert ast.unparse(padding_assignments[1].value) == "global_graph_num_reqs * batch_desc.uniform_token_count"

    assert len(partition_calls) == 1
    partition_call = partition_calls[0]
    assert ast.unparse(partition_call.func) == "self.pcp_manager.partition_batch"
    assert [ast.unparse(arg) for arg in partition_call.args] == ["input_batch", "batch_desc"]
    assert partition_call.keywords == []


def _make_dump_runner(debugger=None, *, started=False):
    runner = _make_runner()
    runner._msprobe = None if debugger is None else MsProbeDumper(debugger)
    if runner._msprobe is not None:
        # Graph-mode dumping opens its window in load_model(); tests that do not
        # get there seed the open window directly.
        runner._msprobe._started = started
    runner.model = Mock()
    runner.prompt_logprobs_worker = None
    return runner


def test_dump_helpers_forward_model_and_kwargs_to_dumper():
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger)

    runner._start_dump_data(scheduled_tokens={0: 4})
    runner._finalize_dump_data(dump=False)

    debugger.start.assert_called_once_with(runner.model, scheduled_tokens={0: 4})
    debugger.step.assert_called_once_with(dump=False)


def test_dump_helpers_noop_without_debugger():
    # No dump config: helpers must be safe no-ops (no AttributeError).
    runner = _make_dump_runner(None)

    runner._start_dump_data()
    runner._finalize_dump_data(dump=False)


@pytest.fixture
def stub_dp_skip_gate(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group",
        lambda _config, *, require_fused_mc2_for_decode: False,
    )


def test_execute_model_opens_dump_window_for_real_step(stub_dp_skip_gate):
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={0: 4},
    )

    with patch.object(GPUModelRunner, "execute_model", return_value=None):
        output = runner.execute_model(scheduler_output)

    assert output is None
    debugger.start.assert_called_once_with(runner.model, scheduled_tokens={0: 4})
    # Last-PP-rank path: the cycle is closed later in sample_tokens().
    debugger.step.assert_not_called()


def test_execute_model_skips_dump_when_no_tokens_scheduled(stub_dp_skip_gate):
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=0,
        num_scheduled_tokens={},
    )

    with patch.object(GPUModelRunner, "execute_model", return_value=None):
        runner.execute_model(scheduler_output)

    debugger.start.assert_not_called()
    debugger.step.assert_not_called()


@pytest.mark.parametrize("depth", [3, 4, 8])
def test_aiv_sample_sender_matches_deferred_receive_steps(depth, monkeypatch, stub_dp_skip_gate):
    from vllm.distributed import parallel_state

    from vllm_ascend.worker.v2.pp_transport import AivSampleSender

    if not hasattr(parallel_state, "get_pp_broadcast_group"):
        pytest.skip("Upstream has no per-group deferred receives")
    from vllm.distributed.pp_transport import NcclBroadcast

    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "AIV")
    group = SimpleNamespace(device_group=Mock())
    monkeypatch.setattr(parallel_state, "get_pp_broadcast_group", lambda: group)
    runner = _make_runner()
    runner.use_pp = runner.is_last_pp_rank = True
    runner.req_states = SimpleNamespace(req_id_to_index={"r": 0})
    channel = Mock(spec=NcclBroadcast)
    handler = runner.pp_handler = SimpleNamespace(
        broadcasts={"sampled": channel, "drafts": Mock(spec=NcclBroadcast)}, broadcast_stream=Mock(), queue=deque()
    )
    runner._sample_tx = AivSampleSender.install(handler, depth)
    first, tokens, drafts, last = {"tokens": 0}, {"tokens": 1}, {"drafts": 2}, {"tokens": 3}
    step = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"r": 1})
    gap = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})

    with (
        patch.object(GPUModelRunner, "execute_model", return_value=None),
        patch("torch.npu.stream", return_value=nullcontext()),
    ):
        runner.execute_model(step)
        handler.broadcasts["sampled"].send(first)
        channel.send.assert_called_once_with(first)
        runner.execute_model(step)
        handler.broadcasts["sampled"].send(tokens)
        handler.broadcasts["drafts"].send(drafts)
        runner.execute_model(gap, dummy_run=True)
        runner.execute_model(gap, is_profile=True)
        for _ in range(depth - 2):
            runner.execute_model(gap)
        channel.send.assert_called_once_with(first)
        runner.execute_model(step)
        assert channel.send.call_args_list == [call(first), call(tokens), call(drafts)]
        handler.broadcasts["sampled"].send(last)
        runner.req_states.req_id_to_index.clear()
        runner.execute_model(gap)
        assert channel.send.call_args_list == [call(first), call(tokens), call(drafts), call(last)]
        group.device_group = Mock()
        runner.execute_model(step)
        handler.broadcasts["sampled"].send(first)
        assert channel.send.call_args_list[-1] == call(first)


@pytest.mark.parametrize("depth,mode", [(2, "AIV"), (4, "AICPU"), (4, "AIV_ONLY")])
def test_aiv_sender_preserves_other_broadcasts(depth, mode, monkeypatch):
    from vllm_ascend.worker.v2.pp_transport import AivSampleSender

    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", mode)
    channel = Mock()
    handler = SimpleNamespace(broadcasts={"sampled": channel})
    assert AivSampleSender.install(handler, depth) is None
    assert handler.broadcasts["sampled"] is channel


@pytest.mark.parametrize("depth", [2, 3, 4, 8])
def test_pp_cleanup_posts_deferred_tail_in_order(depth, stub_dp_skip_gate):
    from vllm.v1.worker.gpu import pp_utils

    if not hasattr(pp_utils.PPHandler, "_post_recvs"):
        pytest.skip("Upstream does not defer receives")
    runner = _make_runner()
    runner.use_pp = True
    handler = runner.pp_handler = pp_utils.PPHandler.__new__(pp_utils.PPHandler)
    deferred = [Mock(spec=pp_utils.DeferredRecv) for _ in range(depth - 1)]
    handler.queue = deque([None, *deferred])
    posted = [Mock(spec=pp_utils.PendingRecv) for _ in deferred]
    handler._post_recv = Mock(side_effect=posted)
    runner.req_states = SimpleNamespace(req_id_to_index={"last": 0})
    cleanup = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})

    def finish(*args, **kwargs):
        handler.get_prev_sampled_outputs(has_forward=False)
        runner.req_states.req_id_to_index.clear()

    with patch.object(GPUModelRunner, "execute_model", side_effect=finish):
        runner.execute_model(cleanup)

    assert handler._post_recv.call_args_list == [call(slot) for slot in deferred]
    assert list(handler.queue) == [*posted, None]


@pytest.mark.parametrize(
    "tokens,active,dummy,profile",
    [(4, False, False, False), (0, True, False, False), (0, False, True, False), (0, False, False, True)],
)
def test_pp_keeps_deferred_receives_outside_drain(tokens, active, dummy, profile, stub_dp_skip_gate):
    runner = _make_runner()
    runner.use_pp = True
    runner.pp_handler = Mock(queue=[None] * 4)
    runner.req_states = SimpleNamespace(req_id_to_index={"running": 0} if active else {})
    step = SimpleNamespace(total_num_scheduled_tokens=tokens, num_scheduled_tokens={"r": tokens} if tokens else {})

    with patch.object(GPUModelRunner, "execute_model", return_value=None):
        runner.execute_model(step, dummy_run=dummy, is_profile=profile)

    runner.pp_handler._post_recvs.assert_not_called()


def test_execute_model_skips_eager_dump_for_dummy_run(stub_dp_skip_gate):
    debugger = Mock(spec=["start", "stop", "step"])
    runner = _make_dump_runner(debugger)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"_dummy_req_0": 4},
    )

    with patch.object(GPUModelRunner, "execute_model", return_value=None):
        runner.execute_model(scheduler_output, dummy_run=True)

    debugger.start.assert_not_called()
    debugger.step.assert_not_called()


def test_execute_model_closes_graph_dummy_run_without_writing(stub_dp_skip_gate):
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger, started=True)
    # Graph dumping starts in load_model() before capture/profile dummy runs.
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"_dummy_req_0": 4},
    )

    with patch.object(GPUModelRunner, "execute_model", return_value=None):
        runner.execute_model(scheduler_output, dummy_run=True)

    debugger.start.assert_not_called()
    debugger.step.assert_called_once_with(dump=False)


@pytest.mark.parametrize("graph_dump", [False, True])
def test_pp_decoding_dump_finalizes_once_per_sampled_step(graph_dump, stub_dp_skip_gate):
    debugger = Mock(spec=["start", "step"] if graph_dump else ["start", "stop", "step"])
    runner = _make_dump_runner(debugger, started=graph_dump)
    runner.pcp_manager = None
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={0: 4},
    )
    intermediate = IntermediateTensors({"hidden": torch.zeros(1, 2)})

    with (
        patch.object(GPUModelRunner, "execute_model", return_value=intermediate),
        patch.object(GPUModelRunner, "sample_tokens", return_value="out"),
    ):
        for step in range(2):
            assert runner.execute_model(scheduler_output) is intermediate
            assert debugger.step.call_count == step
            assert runner.sample_tokens(None) == "out"
            assert debugger.step.call_count == step + 1

    assert debugger.start.call_count == (0 if graph_dump else 2)
    if not graph_dump:
        assert debugger.stop.call_count == 2


@pytest.mark.parametrize("graph_dump", [False, True])
def test_pp_pooling_dump_finalizes_once_per_step(graph_dump, stub_dp_skip_gate):
    debugger = Mock(spec=["start", "step"] if graph_dump else ["start", "stop", "step"])
    runner = _make_dump_runner(debugger, started=graph_dump)
    runner.is_pooling_model = True
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={0: 4},
    )
    intermediate = IntermediateTensors({"hidden": torch.zeros(1, 2)})

    with (
        patch.object(GPUModelRunner, "execute_model", return_value=intermediate),
        patch.object(GPUModelRunner, "pool", return_value="pooled"),
    ):
        for step in range(2):
            assert runner.execute_model(scheduler_output) is intermediate
            assert debugger.step.call_count == step
            assert runner.pool() == "pooled"
            assert debugger.step.call_count == step + 1

    assert debugger.start.call_count == (0 if graph_dump else 2)
    if not graph_dump:
        assert debugger.stop.call_count == 2


def test_sample_tokens_closes_dump_cycle_on_last_rank():
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger, started=True)
    runner.pcp_manager = None

    with patch.object(GPUModelRunner, "sample_tokens", return_value="out"):
        result = runner.sample_tokens("grammar")

    assert result == "out"
    debugger.step.assert_called_once_with()


@pytest.mark.parametrize("load_dummy_weights,with_kda", [(False, True), (True, False)])
def test_load_model_starts_dump_before_capture_in_graph_mode(load_dummy_weights, with_kda):
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger)
    layers = {"kda": SimpleNamespace(_requires_kda_state_copy=True)} if with_kda else {}
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL, static_forward_context=layers)
    runner.device = torch.device("cpu")
    runner.model_memory_usage = 1000

    aux_layers = (2, 4)
    with (
        patch.object(GPUModelRunner, "load_model") as parent_load_model,
        patch("vllm_ascend.worker.v2.model_runner.HAS_TILELANG", True),
        patch("vllm_ascend.ops.tilelang.kimi.kda_recoverssm.prepare_kda_verify") as prepare_verify,
        patch.object(torch.npu, "memory_allocated", side_effect=[100, 148]) as memory_allocated,
        patch("vllm_ascend.worker.v2.model_runner.get_pd_dspark_aux_layer_ids", return_value=aux_layers),
        patch("vllm_ascend.model_executor.warmup.nz_warmup.start_nz_warm_thread") as start_nz,
        patch("vllm_ascend.model_executor.warmup.nz_warmup.join_nz_warm_thread") as join_nz,
    ):
        order = Mock()
        order.attach_mock(start_nz, "start_nz")
        order.attach_mock(parent_load_model, "parent_load")
        order.attach_mock(join_nz, "join_nz")
        order.attach_mock(prepare_verify, "prepare_verify")
        runner.load_model(load_dummy_weights, "load_arg", load_option=True)

    parent_load_model.assert_called_once_with(load_dummy_weights, "load_arg", load_option=True)
    assert runner.pd_dspark_aux_layer_ids == aux_layers
    debugger.start.assert_called_once_with(runner.model)
    # The warmups must be started before weight I/O and joined before the
    # method returns, which is before memory profiling.
    start_nz.assert_called_once_with("thread")
    join_nz.assert_called_once_with()
    assert prepare_verify.call_args_list == ([((list(layers.values()),), {})] if with_kda else [])
    assert memory_allocated.call_count == 2 * int(with_kda)
    assert runner.model_memory_usage == 1000 + 48 * int(with_kda)
    assert [entry[0] for entry in order.mock_calls] == [
        "start_nz",
        "parent_load",
        "join_nz",
    ] + (["prepare_verify"] if with_kda else [])


def test_load_model_skips_dump_in_eager_mode():
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger)
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)

    with patch.object(GPUModelRunner, "load_model"):
        runner.load_model()

    debugger.start.assert_not_called()


def test_load_model_joins_warmups_when_weight_loading_fails():
    # The background warmup threads touch the NPU device, so a failed load must
    # not leave them running.
    runner = _make_runner()

    with (
        patch.object(GPUModelRunner, "load_model", side_effect=RuntimeError("OOM")),
        patch("vllm_ascend.worker.v2.model_runner.get_pd_dspark_aux_layer_ids", return_value=()),
        patch("vllm_ascend.model_executor.warmup.nz_warmup.start_nz_warm_thread") as start_nz,
        patch("vllm_ascend.model_executor.warmup.nz_warmup.join_nz_warm_thread") as join_nz,
        pytest.raises(RuntimeError),
    ):
        runner.load_model()

    start_nz.assert_called_once_with("thread")
    join_nz.assert_called_once_with()


@pytest.mark.parametrize("with_draft", [False, True])
def test_load_model_original_profiler_counts_post_load_weights(monkeypatch, with_draft):
    runner = _make_runner()
    runner.device = torch.device("cpu")
    runner.load_config = SimpleNamespace(load_format="auto")
    runner.pp_handler = None
    runner.vllm_config.load_config = runner.load_config
    runner.model_config.dtype = torch.bfloat16
    runner.model_config.logits_processors = None
    runner.model_config.hf_config = SimpleNamespace()
    runner.model_config.hf_text_config = SimpleNamespace()
    runner.vllm_config.model_config = runner.model_config
    runner.vllm_config.cache_config = SimpleNamespace(block_size=128)
    runner.vllm_config.compilation_config = runner.compilation_config
    runner.compilation_config.static_forward_context = {}
    runner.compilation_config.mode = CompilationMode.NONE
    runner.req_states = Mock()
    runner.parallel_config = SimpleNamespace(
        enable_batch_sharded_sampling=False,
        _pcp_attention_auto=False,
        decode_context_parallel_size=1,
        decode_context_parallel_group_sizes={},
    )
    runner.eplb = Mock(
        maybe_register_model=Mock(return_value=False), maybe_register_speculator=Mock(return_value=False)
    )
    runner.jit_warmup_registry = SimpleNamespace(activate=nullcontext)
    runner.lora_config = None
    runner.use_aux_hidden_state_outputs = False
    runner.encoder_cache = None
    runner.num_speculative_steps = int(with_draft)
    runner.vllm_config.num_spec_tokens_for_verification = int(with_draft)
    runner.speculative_config = (
        SimpleNamespace(prefill_context_kv_only=False, draft_model_config=SimpleNamespace(model="draft"))
        if with_draft
        else None
    )
    runner.is_first_pp_rank = True
    runner._draft_workspace_lane = object()
    model = SimpleNamespace(modules=lambda: ())
    allocated_bytes = 0
    profiling = False
    profile_count = 0
    layers = runner.compilation_config.static_forward_context
    runner.get_kv_cache_spec = Mock(side_effect=AssertionError("Loading must not inspect cache allocation"))

    def load_attention(name):
        layer = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(layer)
        layer.attn_backend = AscendMLABackend
        impl = AscendMLAImpl.__new__(AscendMLAImpl)
        impl.layer_name = name
        impl.vllm_config = runner.vllm_config
        impl.kv_b_proj = SimpleNamespace(
            quant_method=UnquantizedLinearMethod(), weight=torch.nn.Parameter(torch.empty(2, 2))
        )
        impl.kv_lora_rank = 2
        impl.num_heads = 1
        impl.qk_nope_head_dim = 1
        impl.v_head_dim = 1
        impl.enable_mlapo = False
        impl.fa_quant_layer = False
        impl.use_flashmla = False
        impl.use_pcp = False
        impl.is_pcp_decode_sharded = False
        impl.use_dcp = False
        impl.dcp_q_replicate_enabled = False
        impl.supports_prolog_v3_writer = lambda: True  # type: ignore[method-assign]
        layer.impl = impl
        layer.indexer = None
        layer.kv_cache_dtype = "auto"
        layer.head_size = 3
        # Set by ``MLAAttention.__init__`` on vLLM main; this stub bypasses
        # ``__init__`` but ``get_kv_cache_spec`` reads it.
        layer.topk_buffer_width = None
        layer.sliding_window = None
        layer.non_causal_multi_token_decode = False

        def build_weights():
            nonlocal allocated_bytes
            assert profiling, "Post-load PROLOG weights must be allocated inside the original profiler"
            weight = torch.empty(16, dtype=torch.bfloat16)
            allocated_bytes += weight.numel() * weight.element_size()
            return {"weight_dq": weight}

        impl._build_prolog_v3_weights = Mock(side_effect=build_weights)  # type: ignore[method-assign]
        layers[name] = layer
        impl.process_weights_after_loading(torch.bfloat16)

    def load_target(**_kwargs):
        nonlocal allocated_bytes
        allocated_bytes += 1024
        load_attention("target.attn")
        return model

    runner.speculator = Mock(spec=vllm_model_runner.DraftModelSpeculator) if with_draft else None
    if runner.speculator:
        # vLLM main reads the draft-logits cache while loading the model.
        runner.speculator.draft_logits = None
        runner.speculator.model = torch.nn.Module()
        runner.speculator.load_model.side_effect = lambda _target: load_attention("draft.attn")

    @contextmanager
    def profile():
        nonlocal profiling, profile_count
        assert not profiling
        profiling = True
        profile_count += 1
        before = allocated_bytes
        memory = SimpleNamespace(consumed_memory=0)
        yield memory
        memory.consumed_memory = allocated_bytes - before
        profiling = False

    # Execute the real parent load_model: target and draft hooks must both be
    # covered by its one existing profiler, without an Ascend-only second pass.
    monkeypatch.setattr(vllm_model_runner, "DeviceMemoryProfiler", profile)
    monkeypatch.setattr(vllm_model_runner, "get_model_loader", lambda _config: SimpleNamespace(load_model=load_target))
    monkeypatch.setattr(
        vllm_model_runner,
        "init_model_state",
        lambda *_args: SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    monkeypatch.setattr(vllm_model_runner, "use_workspace_lane", lambda _lane: nullcontext())
    monkeypatch.setattr(vllm_model_runner, "get_offloader", NoopOffloader)
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.get_offloader", NoopOffloader)
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.maybe_trans_nz", lambda tensor: tensor)
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.torch_npu.npu_format_cast", lambda tensor, _format: tensor)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.get_pd_dspark_aux_layer_ids", lambda _config: ())

    runner.load_model()

    assert set(layers) == ({"target.attn", "draft.attn"} if with_draft else {"target.attn"})
    assert profile_count == 1
    assert runner.model_memory_usage == 1024 + 32 * len(layers)
    runner.get_kv_cache_spec.assert_not_called()
    for layer in layers.values():
        layer.impl._build_prolog_v3_weights.assert_called_once_with()


@pytest.mark.parametrize("use_pcp", [False, True])
def test_pool_non_last_pp_rank_counts_each_chunk_once(monkeypatch, use_pcp):
    runner = _make_runner()
    runner.use_pp = runner.is_pooling_model = True
    counts = torch.zeros(1, dtype=torch.int32)
    runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=counts))
    kv_output = KVConnectorOutput(finished_sending={"done"})
    runner.kv_connector = Mock()
    runner.kv_connector.post_forward.return_value = kv_output
    runner.kv_connector.add_kv_checksums.side_effect = lambda output: output
    if use_pcp:
        runner.pcp_manager = Mock()

    def update_counts(indices, counts, offsets):
        counts.index_add_(0, indices, offsets.diff())

    monkeypatch.setattr(vllm_model_runner, "post_update_num_computed_tokens", update_counts)
    for chunk_size, expected in [(64, 64), (64, 128), (28, 156)]:
        batch = SimpleNamespace(
            idx_mapping=torch.tensor([0]), query_start_loc=torch.tensor([0, chunk_size], dtype=torch.int32)
        )
        if use_pcp:
            runner.pcp_manager.global_batch = batch
            # The two local segments belong to the same global request.
            batch = SimpleNamespace(
                idx_mapping=torch.tensor([0, 0]),
                query_start_loc=torch.tensor([0, chunk_size // 4, chunk_size // 2], dtype=torch.int32),
            )
        runner.execute_model_state = ExecuteModelState(batch, None, None, None, None, None, {"done"}, None, None, 0)

        output = runner.pool()

        assert counts.tolist() == [expected]
        assert runner.execute_model_state is None
        assert output.kv_connector_output is kv_output

    assert runner.kv_connector.post_forward.call_args_list == [call({"done"})] * 3
    if use_pcp:
        runner.pcp_manager.restore_hidden_states.assert_not_called()


def test_pool_last_pp_rank_restores_pcp_token_order(monkeypatch):
    runner = _make_runner()
    runner.use_pp = runner.is_pooling_model = runner.is_last_pp_rank = True
    runner.req_states = Mock()
    runner.kv_connector = Mock()
    runner.kv_connector.add_kv_checksums.side_effect = lambda output: output
    runner.main_stream = runner.output_copy_stream = Mock()
    runner.pooling_runner = Mock()
    runner.pooling_runner.pool.return_value = ([], [True])
    runner.postprocess_num_computed_tokens = Mock()
    monkeypatch.setattr(
        vllm_model_runner, "AsyncPoolingOutput", lambda model_runner_output, **kwargs: model_runner_output
    )

    manager = AscendPCPManager(2, 0, torch.device("cpu"))
    runner.pcp_manager = manager
    global_batch = SimpleNamespace(req_ids=["q"], num_tokens=7, num_tokens_after_padding=7)
    manager._global_batch = global_batch
    manager._hidden_restore_idx = torch.tensor([0, 1, 4, 5, 6, 7, 2])
    local_batch = SimpleNamespace(req_ids=["q", "q"])
    local_hidden = torch.tensor([[0.0], [1.0], [6.0], [-1.0]])
    runner.execute_model_state = ExecuteModelState(
        local_batch, None, None, local_hidden, None, None, set(), None, None, 0
    )

    with patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group") as group:
        gather = group.return_value.all_gather
        gather.return_value = torch.cat([local_hidden, torch.arange(2, 6).float().view(-1, 1)])
        output = runner.pool()
        assert runner.execute_model_state is None
        assert runner.pool() is None

    gather.assert_called_once_with(local_hidden, dim=0)
    runner.pooling_runner.pool.assert_called_once()
    hidden, batch, req_states = runner.pooling_runner.pool.call_args.args
    torch.testing.assert_close(hidden, torch.arange(7).float().view(-1, 1))
    assert batch is global_batch
    assert req_states is runner.req_states
    assert output.req_ids == ["q"]
    runner.postprocess_num_computed_tokens.assert_called_once_with(global_batch)


def test_pool_closes_dump_cycle_for_pooling_models():
    # Pooling models never reach sample_tokens(): the worker calls pool()
    # directly, so the dump cycle must be closed there.
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger, started=True)

    with patch.object(GPUModelRunner, "pool", return_value="pooled") as parent_pool:
        result = runner.pool()

    assert result == "pooled"
    parent_pool.assert_called_once_with()
    debugger.step.assert_called_once_with()


@pytest.mark.parametrize("is_profile", [False, True])
@pytest.mark.parametrize("lmhead_tp", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
def test_dummy_run_flushes_dump_window_without_writing(is_profile, lmhead_tp, capturing):
    debugger = Mock(spec=["start", "step"])
    runner = _make_dump_runner(debugger, started=True)
    runner.max_num_tokens = runner.max_num_reqs = 8
    runner.speculator = None
    runner.kv_block_zeroer = Mock()
    outputs = (Mock(), Mock())

    with (
        patch.object(GPUModelRunner, "_dummy_run", return_value=outputs) as parent_dummy_run,
        patch.object(torch.npu, "is_current_stream_capturing", return_value=capturing),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=lmhead_tp),
    ):
        result = runner._dummy_run(8, is_profile=is_profile, skip_eplb=True)

    assert result[0] is outputs[0]
    assert result[1] is outputs[1]
    if is_profile or capturing:
        runner.kv_block_zeroer.zero_block_ids.assert_not_called()
    else:
        runner.kv_block_zeroer.zero_block_ids.assert_called_once_with([0])
    parent_dummy_run.assert_called_once_with(
        8,
        skip_attn=False,
        uniform_decode=False,
        context_len=0,
        skip_eplb=True,
        is_profile=is_profile,
    )
    # Capture/profiling forwards must not leak into the first real step.
    debugger.step.assert_called_once_with(dump=False)
    # The lmhead TP join happens inside execute_model; do not repeat it here.
    runner.model.compute_logits.assert_not_called()


@pytest.mark.parametrize("speculator_cls", [ascend_dflash.AscendDFlashSpeculator, ascend_dspark.AscendDSparkSpeculator])
@pytest.mark.parametrize(
    "pcp,is_profile,skip_attn,expected,fail",
    [
        (8, True, True, 32, False),
        (2, True, True, 16, False),
        (1, True, True, 8, False),
        (8, False, False, 8, False),
        (8, True, False, 8, False),
        (8, True, True, 32, True),
    ],
)
def test_replicated_draft_profile_keeps_target_sampling_local(
    monkeypatch, speculator_cls, pcp, is_profile, skip_attn, expected, fail
):
    runner = _make_runner()
    runner.device = torch.device("cpu")
    runner.is_first_pp_rank = runner.is_last_pp_rank = True
    runner.max_num_tokens, runner.max_num_reqs = 8, 2
    runner.max_model_len = runner.max_num_tokens
    runner.vllm_config.parallel_config.prefill_context_parallel_size = pcp
    runner.speculative_config = SimpleNamespace(max_num_new_slots_for_drafting=0)
    runner.num_speculative_steps = 3
    runner.input_buffers = InputBuffers(2, 32, runner.device)
    runner.kv_connector = Mock()
    runner.lora_config = None
    runner.maybe_dummy_run_with_lora = Mock(return_value=nullcontext())
    runner.step_timing = Mock()
    runner.model = torch.nn.Identity()
    runner.draft_context = nullcontext
    runner._draft_workspace_lane = int(speculator_cls is ascend_dspark.AscendDSparkSpeculator)
    speculator = object.__new__(speculator_cls)
    speculator.num_query_per_req, speculator.supports_mm_inputs = 3, False
    speculator.pcp_manager = None
    if not is_profile:
        speculator.model_state = SimpleNamespace(force_draft=False)
    speculator.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    speculator.use_dcp, speculator.max_num_tokens = False, 32
    speculator.input_buffers = InputBuffers(2, 32, runner.device)
    speculator.input_buffers.is_padding.fill_(True)
    runner.speculator = speculator
    runner.req_states = Mock()
    runner.sampler = Mock()
    local_batch = InputBatch.make_dummy(2, 8, runner.input_buffers, is_padding=False)
    local_hidden = torch.arange(32, dtype=torch.float32).reshape(4, 8).T
    state = ExecuteModelState(local_batch, None, None, local_hidden, [local_hidden + 1], None, set(), None, None, 3)

    def target_forward(scheduler_output, **kwargs):
        assert scheduler_output.total_num_scheduled_tokens == 8
        runner.execute_model_state = state

    runner.execute_model = target_forward

    def gather(hidden, dim):
        assert hidden.is_contiguous() and dim == 0
        if fail:
            raise RuntimeError("profile gather failed")
        return torch.cat([hidden] * pcp, dim=dim)

    collective = Mock(side_effect=gather)
    group = SimpleNamespace(world_size=pcp, all_gather=collective)
    monkeypatch.setattr(draft_pcp_utils, "get_pcp_group", lambda: group)
    propose = Mock()
    monkeypatch.setattr(DFlashSpeculator, "propose", propose)
    if fail:
        with pytest.raises(RuntimeError, match="profile gather failed"):
            GPUModelRunner._dummy_run(runner, 8, skip_attn=skip_attn, is_profile=is_profile)
        assert runner.execute_model_state is None
        propose.assert_not_called()
        return

    hidden, sample = GPUModelRunner._dummy_run(runner, 8, skip_attn=skip_attn, is_profile=is_profile)
    assert collective.call_count == (2 if expected > 8 else 0)
    draft_batch, _, _, draft_hidden, draft_aux, *_ = propose.call_args.args
    assert draft_batch.num_tokens == expected
    assert draft_batch.num_reqs == 2
    if expected > 8:
        assert draft_batch is not local_batch
        assert not speculator.input_buffers.is_padding[:expected].any()
        torch.testing.assert_close(draft_hidden, local_hidden.repeat(pcp, 1)[:expected])
    else:
        assert draft_batch is local_batch
        assert draft_hidden is local_hidden
    torch.testing.assert_close(draft_aux[0], draft_hidden + 1)
    assert hidden is local_hidden
    torch.testing.assert_close(local_batch.query_start_loc, torch.tensor([0, 4, 8], dtype=torch.int32))
    torch.testing.assert_close(sample, hidden[local_batch.logits_indices])
    assert runner.execute_model_state is None


@pytest.mark.parametrize("num_reqs,num_tokens", [(4, 4), (2, 6)])
def test_pcp_dummy_refreshes_captured_buffers_after_real_batch(num_reqs, num_tokens):
    runner = _make_runner()
    runner.input_buffers = AscendInputBuffers(4, 8, torch.device("cpu"))
    runner.block_tables = Mock()
    manager = AscendPCPManager(2, 1, torch.device("cpu"), max_num_reqs=4, max_num_tokens=8)
    runner.pcp_manager = manager
    manager._local_block_tables = (torch.full((8, 2), 99, dtype=torch.int32),)
    manager._gathered_kv_slot_mappings = torch.full((1, 16), 99, dtype=torch.int64)
    input_buffers = manager._input_buffers
    assert input_buffers is not None
    captured = {
        name: getattr(input_buffers, name)
        for name in ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens")
    }
    for name, value in captured.items():
        value.fill_(False if name == "is_padding" else 99)
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        dummy = AscendInputBatch.make_dummy(num_reqs, num_tokens, runner.input_buffers)

    # execute_model stages dummy inputs before preparing attention metadata.
    if vllm_version_is("0.36.0"):
        staged = manager.prepare_inputs_for_capture_or_profile(dummy)
    else:
        assert not manager.should_partition_profile(is_profile=True)
        staged, sync_state = manager.prepare_inputs_for_capture_or_profile(dummy)
        assert sync_state is None
    block_tables, slots = runner.prepare_dummy_attn(staged)

    for name, value in captured.items():
        expected = getattr(dummy, name)
        assert getattr(staged, name).data_ptr() == value.data_ptr()
        torch.testing.assert_close(value[: len(expected)], expected)
    # Attention metadata consumes the returned batch's CPU lengths.
    np.testing.assert_array_equal(staged.seq_lens_np, dummy.seq_lens_np)
    np.testing.assert_array_equal(staged.seq_lens_np, staged.seq_lens.numpy())
    assert staged.attn_state == dummy.attn_state
    assert staged.is_dummy
    assert block_tables[0].data_ptr() == manager._local_block_tables[0].data_ptr()
    assert torch.count_nonzero(block_tables[0]) == 0
    assert slots.data_ptr() == manager._gathered_kv_slot_mappings.data_ptr()
    assert slots.shape == (1, 2 * num_tokens)
    assert torch.all(slots == -1)


@pytest.mark.parametrize("valid_state_slots", [False, True])
def test_prepare_dummy_attn_without_pcp_uses_upstream(valid_state_slots):
    runner = _make_runner()
    runner.pcp_manager = None
    dummy = SimpleNamespace(num_reqs=0, num_tokens=0, num_tokens_after_padding=0)
    with patch.object(GPUModelRunner, "prepare_dummy_attn", return_value=((), None)) as parent:
        assert runner.prepare_dummy_attn(dummy, valid_state_slots=valid_state_slots) == ((), None)
    parent.assert_called_once_with(dummy, valid_state_slots=valid_state_slots)


@pytest.mark.parametrize("promised,padded,expected", [(6, 16, 6), (6, 1, 6), (None, 16, 1)])
def test_default_model_state_preserves_varlen_capture_query_bound(monkeypatch, promised, padded, expected):
    from vllm_ascend.worker.v2.model_states import default

    state = default.AscendModelState.__new__(default.AscendModelState)
    state.model = torch.nn.Module()
    state.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    state.model_config = SimpleNamespace(max_model_len=2048)
    state.kvpp_runtime = None
    state.decoder_replay = None
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=1,
        num_tokens_after_padding=padded,
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        query_start_loc=torch.tensor([0, 1]),
        num_scheduled_tokens=torch.tensor([1]),
        max_query_len=promised,
        is_prefilling_np=np.array([False]),
        prefill_runs_as_decode_np=None,
        seq_lens=torch.tensor([1]),
        seq_lens_np=np.array([1]),
        dcp_local_seq_lens=None,
        positions=torch.zeros(padded, dtype=torch.int64),
        attn_state=None,
    )
    build = Mock(return_value={})
    monkeypatch.setattr(default, "build_attn_metadata", build)
    monkeypatch.setattr(default, "get_ascend_config", lambda: SimpleNamespace(xlite_graph_config=None))
    state.prepare_attn(batch, CUDAGraphMode.FULL, (), torch.empty(0), [], None, for_capture=True)
    assert build.call_args.kwargs["max_query_len"] == expected


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "computed,dummy_run,is_profile,expected",
    [
        ([0, 0, 99, 99], False, False, False),
        ([0, 4, 0, 0], False, False, True),
        ([0, 4, 0, 0], True, False, False),
        ([0, 4, 0, 0], False, True, False),
    ],
)
@pytest.mark.parametrize("prefill_as_decode", [False, True])
def test_kvpp_history_ignores_padding_and_dummy_work(
    monkeypatch, computed, dummy_run, is_profile, expected, enabled, prefill_as_decode
):
    from vllm_ascend.worker.v2.model_states import default

    runner = _make_runner()
    events: list[object] = []
    runner.kvpp = SimpleNamespace(
        scheduler=object() if enabled else None,
        prepare_forward=lambda history: events.append(("prepare", history)),
        complete_forward=lambda: events.append("complete"),
    )
    state = default.AscendModelState.__new__(default.AscendModelState)
    state.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    # Since vLLM 0.31 (#58149), max_model_len is exposed as a read-only property backed by
    # model_config.
    state.model_config = SimpleNamespace(max_model_len=32)
    state.kvpp_runtime = runner.kvpp  # type: ignore[assignment]
    state.decoder_replay = None
    runner.model_state = state
    batch: Any = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens=2,
        num_tokens_after_padding=4,
        num_computed_tokens_np=np.array(computed),
        query_start_loc_np=np.array([0, 1, 2, 2, 2], dtype=np.int32),
        query_start_loc=torch.tensor([0, 1, 2, 2, 2]),
        num_scheduled_tokens=torch.tensor([1, 1]),
        max_query_len=None,
        is_prefilling_np=np.array([True, False, False, False]),
        prefill_runs_as_decode_np=np.array([True, False, False, False]) if prefill_as_decode else None,
        seq_lens=torch.tensor([1, 5]),
        seq_lens_np=np.array([1, 5]),
        dcp_local_seq_lens=None,
        positions=torch.arange(2),
        attn_state=None,
    )
    if not enabled:
        batch.num_computed_tokens_np = None  # Disabled KVPP must not inspect history.
    metadata = object()

    def build_attn_metadata(**kwargs):
        assert kwargs["is_prefilling"].tolist() == [not prefill_as_decode, False, False, False]
        np.testing.assert_array_equal(batch.is_prefilling_np, [True, False, False, False])
        return metadata

    monkeypatch.setattr(default, "build_attn_metadata", build_attn_metadata)

    def forward(_self, _scheduler_output, **_kwargs):
        assert state.kvpp_is_dummy_run is (dummy_run or is_profile)
        assert state.prepare_attn(batch, CUDAGraphMode.NONE, (), torch.empty(0), [], None) is metadata
        events.append("forward")
        return metadata

    monkeypatch.setattr(GPUModelRunner, "execute_model", forward)
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group",
        lambda _config, *, require_fused_mc2_for_decode: False,
    )
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
    assert runner.execute_model(scheduler_output, dummy_run=dummy_run, is_profile=is_profile) is metadata
    assert events == ([("prepare", expected)] if enabled else []) + ["forward", "complete"]
    assert state.kvpp_is_dummy_run is False


@pytest.mark.parametrize(
    "policy,dcp_size,expected",
    [
        ("round_robin", 1, AscendPCPManager),
        ("load_balance", 1, AscendPCPDecodeBalanceManager),
        ("load_balance", 2, AscendPCPManager),
    ],
)
def test_pcp_manager_cls(policy, dcp_size, expected):
    runner = _make_runner()
    runner.ascend_config.pcp_decode_balance_policy = policy
    runner.vllm_config.parallel_config = ParallelConfig(
        prefill_context_parallel_size=2,
        decode_context_parallel_size=dcp_size,
    )
    assert runner.pcp_manager_cls is expected


def _pp_handler_with_group(group):
    from vllm.distributed.pp_transport import NcclBroadcast

    device = torch.device("cpu")
    sampled = {"tokens": (torch.int64, 4), "counts": (torch.int32, 4)}
    drafts = {"drafts": (torch.int64, 4)}
    if vllm_version_is("0.36.0"):
        # v0.36.0 binds every broadcast to the PP broadcast device group and source rank.
        return SimpleNamespace(
            broadcasts={
                "sampled": NcclBroadcast(group, 1, sampled, device),
                "drafts": NcclBroadcast(group, 1, drafts, device),
            },
        )
    return SimpleNamespace(
        broadcasts={
            "sampled": NcclBroadcast(sampled, device),
            "drafts": NcclBroadcast(drafts, device),
        },
    )


def _parent_init(self, vllm_config, device, *, full_graph=False, speculative=False, use_pp=False):
    assert vllm_config.parallel_config.pipeline_parallel_size == (2 if use_pp else 1)
    self.vllm_config = vllm_config
    self.device = device
    self.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL if full_graph else CUDAGraphMode.NONE,
        mode=SimpleNamespace(),
        has_full_cudagraphs=lambda: full_graph,
    )
    self.model_config = SimpleNamespace(enforce_eager=not full_graph, architecture="Qwen3_5ForConditionalGeneration")
    self.speculative_config = SimpleNamespace(method="mtp") if speculative else None
    self.use_pp = use_pp
    self.is_last_pp_rank = True
    self.pp_handler = SimpleNamespace() if use_pp else None
    self.max_num_reqs = 2
    self.max_model_len = 32
    self.max_num_tokens = 8
    self.num_speculative_steps = 1 if speculative else 0
    vllm_config.num_spec_tokens_for_verification = self.num_speculative_steps
    self.vocab_size = 16
    self.dtype = torch.float16
    self.req_states = SimpleNamespace(num_computed_tokens_np=np.zeros(self.max_num_reqs, dtype=np.int32))
    self.input_buffers = object()
    self.speculator = object() if speculative else None


@pytest.mark.parametrize(
    ("enforce_eager", "offload_backend", "use_ascend_offloader"),
    [
        pytest.param(True, "prefetch", True, id="eager-prefetch"),
        pytest.param(False, "prefetch", False, id="graph-prefetch"),
        pytest.param(True, "auto", False, id="eager-auto"),
    ],
)
def test_init_selects_prefetch_offloader(enforce_eager, offload_backend, use_ascend_offloader):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False, pipeline_parallel_size=1),
        speculative_config=None,
        offload_config=OffloadConfig(
            offload_backend=offload_backend,
            prefetch=PrefetchOffloadConfig(offload_group_size=2, offload_num_in_group=1),
        ),
    )
    ascend_config = SimpleNamespace(
        finegrained_tp_config=FinegrainedTPConfig(),
        dump_config_path=None,
        tree_spec_config=None,
    )
    copy_stream = object()
    parent_offloader = None

    @contextmanager
    def cuda_wrapper():
        # Model the CUDA-to-NPU stream mapping only for the duration of the wrapper.
        stream_target = torch.cuda if vllm_version_is("0.36.0") else torch
        with patch.object(stream_target, "Stream", return_value=copy_stream):
            yield

    def parent_init(self, config, device):
        nonlocal parent_offloader
        _parent_init(self, config, device, full_graph=not enforce_eager)
        parent_offloader = create_vllm_offloader(config.offload_config)
        set_offloader(parent_offloader)

    previous_offloader = get_offloader()
    try:
        with (
            patch.object(torch.cuda, "Stream"),
            patch("vllm_ascend.worker.v2.model_runner.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper", side_effect=cuda_wrapper),
            patch.object(GPUModelRunner, "__init__", parent_init),
            patch("vllm_ascend.worker.v2.model_runner.AscendEPLBController"),
            patch("vllm_ascend.worker.v2.model_runner.set_cos_and_sin"),
            patch("vllm_ascend.worker.v2.model_runner.set_mc2_tokens_capacity"),
            patch("vllm_ascend.worker.v2.model_runner.set_mc2_mask"),
            patch("vllm_ascend.worker.v2.model_runner.RuntimeGuardProcessor.bind"),
            patch(
                "vllm_ascend.worker.v2.model_runner.breakable_cudagraph.is_breakable_cudagraph_enabled",
                return_value=False,
            ),
            patch("torch.npu.Event"),
            patch("torch.npu.Stream"),
            patch("torch.empty"),
        ):
            NPUModelRunner(vllm_config, torch.device("cpu"))
            offloader = get_offloader()
            if use_ascend_offloader:
                assert isinstance(offloader, AscendPrefetchOffloader)
                assert offloader.copy_stream is copy_stream
            else:
                assert offloader is parent_offloader
    finally:
        set_offloader(previous_offloader)


@pytest.mark.parametrize(
    ("use_pp", "backend_name", "env_buffer_size"),
    [
        pytest.param(False, None, None, id="pp1"),
        pytest.param(True, "gloo", None, id="gloo"),
        pytest.param(True, "hccl", None, id="hccl-default-buffer"),
        pytest.param(True, "hccl", "64", id="hccl-small-buffer"),
        pytest.param(True, "hccl", "512", id="hccl-large-buffer"),
    ],
)
def test_init_without_speculation(monkeypatch, use_pp, backend_name, env_buffer_size):
    if env_buffer_size is None:
        monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    else:
        monkeypatch.setenv("HCCL_BUFFSIZE", env_buffer_size)

    vllm_config = SimpleNamespace(
        num_scheduled_spec_tokens=0,
        parallel_config=SimpleNamespace(enable_eplb=False, pipeline_parallel_size=2 if use_pp else 1),
        offload_config=OffloadConfig(),
    )
    ascend_config = SimpleNamespace(
        eplb_config=SimpleNamespace(load_collection_phase="all"),
        dump_config_path=None,
        tree_spec_config=None,
    )

    # Complete the fake with the fields NPUModelRunner reads (mirrors FinegrainedTPConfig).
    ascend_config.finegrained_tp_config = FinegrainedTPConfig(
        oproj_tensor_parallel_size=0,
        lmhead_tensor_parallel_size=0,
        embedding_tensor_parallel_size=0,
        mlp_tensor_parallel_size=0,
    )
    # The old group exposes no private backend API.
    old_group = object()
    new_group = object()
    pp_handler = _pp_handler_with_group(old_group)
    group_ranks = [[0, 2], [1, 3]]
    timeout = timedelta(seconds=30)

    def parent_init(self, cfg, dev):
        _parent_init(self, cfg, dev, use_pp=use_pp)
        if use_pp:
            self.pp_handler = pp_handler

    get_backend = Mock(return_value=backend_name)
    new_subgroups = Mock(return_value=(new_group, [new_group, torch.distributed.GroupMember.NON_GROUP_MEMBER]))
    destroy_group = Mock()
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "get_backend", get_backend)
    monkeypatch.setattr(torch.distributed, "new_subgroups_by_enumeration", new_subgroups)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroy_group)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.get_pp_group", lambda: SimpleNamespace(group_ranks=group_ranks)
    )
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.get_distributed_timeout_or_none", lambda: timeout)
    monkeypatch.setattr("vllm_ascend.utils.calculate_dp_buffer_size", lambda: 50)

    with (
        patch("vllm_ascend.worker.v2.model_runner.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.worker.v2.model_runner.resolve_spec_pp_support", return_value=None),
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper", return_value=nullcontext()),
        patch.object(GPUModelRunner, "__init__", parent_init),
        patch("vllm_ascend.worker.v2.model_runner.AscendEPLBController", return_value="eplb"),
        patch("vllm_ascend.worker.v2.model_runner.AscendInputBuffers", return_value="buf"),
        patch("vllm_ascend.worker.v2.model_runner.set_cos_and_sin"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_tokens_capacity"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_mask"),
        patch(
            "vllm_ascend.worker.v2.model_runner.breakable_cudagraph.is_breakable_cudagraph_enabled",
            return_value=False,
        ),
        patch("torch.npu.Event", return_value="event"),
        patch("torch.npu.Stream", return_value="stream"),
        patch("torch.empty", return_value=torch.zeros(2, dtype=torch.int32)),
        patch(
            "vllm_ascend.observability.runtime_guard.processor.RuntimeGuardProcessor.bind",
            return_value=MagicMock(name="runtime_guard"),
        ),
    ):
        runner = NPUModelRunner(vllm_config, torch.device("cpu"))
    assert runner.eplb == "eplb"
    assert not hasattr(runner.req_states, "num_computed_tokens_cpu")
    assert runner.input_buffers == "buf"
    assert runner.speculator is None
    assert runner.pd_dspark_aux_layer_ids == ()
    assert runner._dspark_prefill_progress == {}
    assert runner.sync_spec_pp_cpu_counts is False
    assert runner.decode_query_len == 1
    broadcast.assert_not_called()
    if vllm_version_is("0.36.0") and backend_name == "hccl":
        # v0.36.0 builds pp_broadcast outside Ascend's GroupCoordinator patch,
        # so the runner re-creates it with the HCCL options.
        options = new_subgroups.call_args.kwargs["pg_options"]
        new_subgroups.assert_called_once_with(
            group_ranks, timeout=timeout, backend="hccl", pg_options=options, group_desc="pp_broadcast"
        )
        assert options.hccl_config == {"group_name": "pp_broadcast", "hccl_buffer_size": 200}
        destroy_group.assert_called_once_with(old_group)
        assert pp_handler.broadcasts["sampled"].group is new_group
    else:
        # Main creates pp_broadcast through a GroupCoordinator that already
        # applies the Ascend HCCL options, so nothing is rebuilt.
        new_subgroups.assert_not_called()
        destroy_group.assert_not_called()
        if vllm_version_is("0.36.0"):
            assert pp_handler.broadcasts["sampled"].group is old_group
    if use_pp and vllm_version_is("0.36.0"):
        get_backend.assert_called_once_with(old_group)
    else:
        get_backend.assert_not_called()
    assert runner.pp_handler is (pp_handler if use_pp else None)
    if use_pp:
        tokens = torch.tensor([1])
        if vllm_version_is("0.36.0"):
            # Release broadcasts over the sibling device group bound at build time,
            # which the runner swaps for the HCCL-optioned one under PP.
            expected_group = new_group if backend_name == "hccl" else old_group
            with patch("torch.distributed.broadcast") as dist_broadcast:
                runner.pp_handler.broadcasts["sampled"].send({"tokens": tokens})
            dist_broadcast.assert_called_once_with(tokens, src=1, group=expected_group)
        else:
            coordinator = Mock(world_size=2)
            with patch("vllm.distributed.parallel_state.get_pp_broadcast_group", return_value=coordinator):
                runner.pp_handler.broadcasts["sampled"].send({"tokens": tokens})
            coordinator.broadcast.assert_called_once_with(tokens, src=1)


@pytest.mark.parametrize(
    ("method", "scheduled_tokens"),
    [("mtp", 1), ("ngram", 1), ("ngram_gpu", 1), ("dspark", 1), ("dspark", 0), ("custom", 1)],
)
def test_init_spec_pp_full_graph_and_speculator(method, scheduled_tokens):
    vllm_config = SimpleNamespace(
        num_scheduled_spec_tokens=scheduled_tokens,
        parallel_config=SimpleNamespace(enable_eplb=True, pipeline_parallel_size=2),
        offload_config=OffloadConfig(),
    )
    ascend_config = SimpleNamespace(
        eplb_config=SimpleNamespace(load_collection_phase="decode"),
        dump_config_path=None,
        tree_spec_config=None,
    )

    # Complete the fake with the fields NPUModelRunner reads (mirrors FinegrainedTPConfig).
    ascend_config.finegrained_tp_config = FinegrainedTPConfig(
        oproj_tensor_parallel_size=0,
        lmhead_tensor_parallel_size=0,
        embedding_tensor_parallel_size=0,
        mlp_tensor_parallel_size=0,
    )
    spec_pp = SimpleNamespace(needs_aux_hidden_states=True)
    speculator = SimpleNamespace()
    broadcast_group = object()
    pp_handler = _pp_handler_with_group(broadcast_group)

    # vLLM selects both buffers before Ascend initializes its speculator.
    history = torch.zeros((2, 32), dtype=torch.int32)
    lookahead = torch.zeros((2 if method == "mtp" else 1, 2), dtype=torch.int32)

    registrations = []

    def custom_constructor(config, device, req_states):
        registrations.append(req_states)
        return speculator

    def parent_init(self, cfg, dev):
        _parent_init(self, cfg, dev, full_graph=True, speculative=True, use_pp=True)
        self.req_states.all_token_ids = history
        self.req_states.next_prefill_tokens = lookahead
        self.speculative_config.method = method
        cfg.speculative_config = self.speculative_config
        self.speculative_config.custom_method = "custom" if method == "custom" else None
        self.speculative_config.enforce_eager = False
        if method == "custom":
            self.speculative_config.speculator_config = SimpleNamespace(speculator_class="custom.Speculator")
            self.speculator = custom_constructor(cfg, dev, self.req_states)
        elif method in ("ngram", "ngram_gpu"):
            self.speculative_config.speculator_config = NgramSpeculatorConfig
            self.speculator = speculator
        elif method == "dspark":
            self.speculative_config.speculator_config = DSparkSpeculatorConfig
            self.model_config.architecture = "KimiK3ForCausalLM"
        else:
            self.speculative_config.speculator_config = MTPSpeculatorConfig
        self.pp_handler = pp_handler

    with (
        patch("vllm_ascend.worker.v2.model_runner.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.worker.v2.model_runner.resolve_spec_pp_support", return_value=spec_pp),
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper", return_value=nullcontext()),
        patch.object(
            GPUModelRunner,
            "__init__",
            parent_init,
        ),
        patch("torch.distributed.get_backend", return_value="gloo"),
        patch("vllm_ascend.worker.v2.model_runner.AscendEPLBController", return_value="eplb") as eplb_cls,
        patch(
            "vllm_ascend.worker.v2.model_runner.init_speculator",
            side_effect=custom_constructor if method == "custom" else None,
            return_value=speculator,
        ) as speculator_factory,
        patch("vllm_ascend.worker.v2.model_runner.AscendInputBuffers", return_value="buf"),
        patch("vllm_ascend.worker.v2.model_runner.set_cos_and_sin"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_tokens_capacity"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_mask"),
        patch("torch.npu.Stream", return_value="stream"),
        patch("torch.npu.Event", return_value="event"),
        patch("torch.empty", return_value=torch.zeros(2, dtype=torch.int32)),
        patch(
            "vllm_ascend.observability.runtime_guard.processor.RuntimeGuardProcessor.bind",
            return_value=MagicMock(name="runtime_guard"),
        ),
        patch(
            "vllm_ascend.worker.v2.model_runner.breakable_cudagraph.is_breakable_cudagraph_enabled",
            return_value=True,
        ),
    ):
        runner = NPUModelRunner(vllm_config, torch.device("cpu"))
    assert eplb_cls.call_args.args[2] is ascend_config.eplb_config
    assert runner.use_aclgraph is True
    assert runner.use_aux_hidden_state_outputs is True
    assert runner.speculator is speculator
    assert runner.pd_dspark_aux_layer_ids == ()
    assert runner._dspark_prefill_progress == {}
    if method == "custom":
        assert len(registrations) == 1 and registrations[0] is runner.req_states
    elif method in ("ngram", "ngram_gpu"):
        speculator_factory.assert_not_called()
    else:
        speculator_factory.assert_called_once_with(vllm_config, runner.device, runner.req_states)
    assert runner.req_states.all_token_ids is history
    assert runner.req_states.next_prefill_tokens is lookahead
    assert speculator.update_stream is runner.update_stream
    assert runner.sync_spec_pp_cpu_counts is (scheduled_tokens > 0)
    with (
        patch.object(GPUModelRunner, "postprocess_num_computed_tokens"),
        patch.object(runner, "_copy_num_computed_tokens_to_cpu") as copy_counts,
    ):
        runner.postprocess_num_computed_tokens(SimpleNamespace())
    assert copy_counts.call_count == int(scheduled_tokens > 0)
    assert runner.pp_handler is pp_handler
    assert set(runner.pp_handler.broadcasts) == {"sampled", "drafts"}
    assert runner.update_stream is not None
    assert runner.decode_query_len == 2


def test_sample_tokens_leaves_draft_broadcast_to_upstream():
    runner = _make_runner()
    runner.is_last_pp_rank = True
    runner.speculator = None
    runner.pcp_manager = None
    runner.pp_handler = MagicMock()
    with patch.object(GPUModelRunner, "sample_tokens", return_value="out"):
        assert runner.sample_tokens("g") == "out"
    runner.pp_handler.broadcast_drafts.assert_not_called()


@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize("architecture", ["DeepseekV41ForCausalLM", "OtherModel"])
def test_initialize_kv_cache_installs_aclgraph_factory_and_pcp(a5, architecture):
    """Cache binding precedes KDA preparation and preserves PCP setup."""
    runner = _make_runner()
    runner.input_buffers = object()
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        compilation_config=runner.compilation_config,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=None,
    )
    runner.max_num_reqs = runner.vllm_config.scheduler_config.max_num_seqs
    runner.pcp_manager = MagicMock(spec=AscendPCPDecodeBalanceManager)
    runner.pcp_manager.input_buffers = SimpleNamespace(max_num_reqs=16)
    runner.ascend_config.pcp_decode_balance_policy = "load_balance"
    runner.ascend_config.pcp_decode_balance_flatten_guard_tau = 0.10
    runner.model_state = SimpleNamespace(pcp_manager=None, kvpp_runtime=None)
    runner.speculator = SimpleNamespace()
    runner.model_config = SimpleNamespace(architecture=architecture, hf_config=SimpleNamespace())
    runner.vllm_config.model_config = runner.model_config
    kv_cache_config = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    original = vllm_model_runner.ModelCudaGraphManager
    seen = {}
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    def _super(self, kv_cache_config, kv_cache_allocation_context=None):
        self.kv_cache_config = kv_cache_config
        self.attn_groups = []
        self.block_tables = SimpleNamespace(block_tables=[])
        seen["factory"] = vllm_model_runner.ModelCudaGraphManager
        seen["cfg"] = kv_cache_config

    def _prepare_kda(context, maximum):
        """Check that the parent bound cache before the startup hook runs."""
        assert runner.kv_cache_config == kv_cache_config
        assert runner.kv_cache_config is not kv_cache_config
        assert context is runner.compilation_config.static_forward_context
        assert maximum == 8

    with (
        patch("vllm_ascend.worker.v2.model_runner.uses_a5_packed_cache", return_value=a5),
        patch("vllm_ascend.worker.v2.model_runner.TargetDeviceMetadata", return_value="metadata") as metadata_cls,
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy", side_effect=_prepare_kda) as prepare_kda,
        patch.object(GPUModelRunner, "initialize_kv_cache", _super),
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager", return_value="acl") as acl_cls,
        patch(
            "vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache",
            return_value="kvpp",
        ) as create_kvpp,
    ):
        runner.initialize_kv_cache(kv_cache_config)
        query_kwargs: dict[str, Any] = {"decode_query_lens": {1: 8}}
        seen["factory"](runner.vllm_config, torch.device("cpu"), CUDAGraphMode.FULL, **query_kwargs)

    prepare_kda.assert_called_once_with(runner.compilation_config.static_forward_context, 8)
    assert runner.model_state.device_metadata == (
        "metadata" if a5 and architecture == "DeepseekV41ForCausalLM" else None
    )
    assert metadata_cls.call_count == int(a5 and architecture == "DeepseekV41ForCausalLM")
    assert seen["cfg"] == kv_cache_config
    assert seen["cfg"] is not kv_cache_config
    assert vllm_model_runner.ModelCudaGraphManager is original
    acl_cls.assert_called_once()
    create_kvpp.assert_called_once()
    assert runner.kvpp == "kvpp"
    assert runner.model_state.kvpp_runtime == "kvpp"
    runner.pcp_manager.set_runner_state.assert_called_once_with(
        runner.vllm_config, seen["cfg"], runner.input_buffers, runner.ascend_config
    )
    runner.pcp_manager.set_speculator.assert_not_called()
    assert runner.model_state.pcp_manager is runner.pcp_manager


@pytest.mark.parametrize("warmup_enabled", [False, True])
def test_initialize_kv_cache_registers_kimi_verify_after_binding(warmup_enabled):
    """The runner supplies the bound layout and warmup flag to the backend."""
    runner = _make_runner()
    layer = SimpleNamespace(_requires_kda_state_copy=True)
    layers = {"kda": layer}
    runner.compilation_config = SimpleNamespace(static_forward_context=layers)
    runner.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        compilation_config=runner.compilation_config,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=None,
        kernel_config=SimpleNamespace(enable_jit_warmup=warmup_enabled),
    )
    runner.max_num_reqs = 8
    runner.model_config = SimpleNamespace(architecture="KimiK31ForConditionalGeneration", hf_config=SimpleNamespace())
    runner.vllm_config.model_config = runner.model_config
    runner.model_state = SimpleNamespace(pcp_manager=None, kvpp_runtime=None)
    runner.jit_warmup_registry = SimpleNamespace(activate=nullcontext)
    config = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
    checkpoint = object()
    order = []

    def bind_cache(self, bound_config, kv_cache_allocation_context=None):
        self.kv_cache_config = bound_config
        self.attn_groups = []
        self.block_tables = SimpleNamespace(block_tables=[])
        layer.kv_cache = (None, checkpoint)
        order.append("bind")

    def register(context, *, warmup):
        assert layer.kv_cache[1] is checkpoint
        order.append("register")

    with (
        patch.object(GPUModelRunner, "initialize_kv_cache", bind_cache),
        patch("vllm_ascend.worker.v2.model_runner.HAS_TILELANG", True),
        patch("vllm_ascend.worker.v2.model_runner.uses_a5_packed_cache", return_value=False),
        patch(
            "vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy",
            side_effect=lambda *_args: order.append("state_copy"),
        ),
        patch(
            "vllm_ascend.ops.tilelang.kimi.kda_recoverssm.register_kda_verify", side_effect=register
        ) as register_verify,
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager", return_value="acl"),
        patch("vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache", return_value="kvpp"),
    ):
        runner.initialize_kv_cache(config)

    register_verify.assert_called_once_with(layers, warmup=warmup_enabled)
    assert order == ["bind", "state_copy", "register"]


def test_initialize_kv_cache_forwards_allocation_context():
    """Forward allocation context before preparing KDA state-copy plans."""
    runner = _make_runner()
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        compilation_config=runner.compilation_config,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=None,
    )
    runner.max_num_reqs = runner.vllm_config.scheduler_config.max_num_seqs
    runner.pcp_manager = None
    runner.model_state = SimpleNamespace(pcp_manager=None, kvpp_runtime=None)
    runner.speculator = None
    runner.model_config = SimpleNamespace(architecture="OtherModel", hf_config=SimpleNamespace())
    runner.vllm_config.model_config = runner.model_config
    called = False
    captured_kwargs: dict[str, object] = {}
    allocation_context = object()
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    def _super(self, kv_cache_config, **kwargs):
        nonlocal called
        called = True
        captured_kwargs.update(kwargs)
        self.kv_cache_config = kv_cache_config
        self.attn_groups = []
        self.block_tables = SimpleNamespace(block_tables=[])

    def _prepare_kda(context, maximum):
        """Check cache binding and configuration at the startup boundary."""
        assert runner.kv_cache_config == kv_cache_config
        assert runner.kv_cache_config is not kv_cache_config
        assert context is runner.compilation_config.static_forward_context
        assert maximum == 8

    with (
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy", side_effect=_prepare_kda) as prepare_kda,
        patch.object(GPUModelRunner, "initialize_kv_cache", _super),
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager", return_value="acl"),
        patch(
            "vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache",
            return_value="kvpp",
        ),
    ):
        runner.initialize_kv_cache(kv_cache_config, kv_cache_allocation_context=allocation_context)

    prepare_kda.assert_called_once_with(runner.compilation_config.static_forward_context, 8)
    assert called is True
    assert captured_kwargs["kv_cache_allocation_context"] is allocation_context


@pytest.mark.parametrize(
    ("manager_cls", "expected_prepared"),
    [
        (CircularBufferManager, True),
        (AscendCircularBufferManager, True),
        (FullAttentionManager, False),
    ],
)
def test_initialize_kv_cache_prepares_v41_ring_compressor_for_circular_managers(manager_cls, expected_prepared):
    """Prepare C2 ring compressors for both CircularBufferManager (A3) and AscendCircularBufferManager (A5)."""
    from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor

    runner = _make_runner()
    runner.device = torch.device("cpu")
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        compilation_config=runner.compilation_config,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=None,
    )
    runner.max_num_reqs = 8
    runner.model_state = SimpleNamespace(pcp_manager=None, kvpp_runtime=None)
    runner.model_config = SimpleNamespace(architecture="DeepseekV41ForCausalLM", hf_config=SimpleNamespace())
    runner.vllm_config.model_config = runner.model_config
    compressor = DeepseekV41Compressor.__new__(DeepseekV41Compressor)
    torch.nn.Module.__init__(compressor)
    compressor.ratio = 2
    runner.model.add_module("compressor", compressor)
    spec = AttentionSpec(
        block_size=32, num_kv_heads=1, head_size=64, dtype=torch.float32, head_size_v=0, dcp_sharded=False
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {"model.layers.2.self_attn.compressor.state_cache": manager_cls.layer_config(spec)}
            )
        ],
    )

    def _super(self, cfg, kv_cache_allocation_context=None):
        self.kv_cache_config = cfg
        self.attn_groups = []
        self.block_tables = SimpleNamespace(block_tables=[])

    with (
        patch("vllm_ascend.worker.v2.model_runner.uses_a5_packed_cache", return_value=False),
        patch("vllm_ascend.ops.triton.compressor.compressor_triton._cube_core_num", return_value=24),
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy"),
        patch.object(GPUModelRunner, "initialize_kv_cache", _super),
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager", return_value="acl"),
        patch("vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache", return_value="kvpp"),
    ):
        runner.initialize_kv_cache(kv_cache_config)

    if expected_prepared:
        assert compressor._ring_num_cores == 24
    else:
        assert not hasattr(compressor, "_ring_num_cores")


@pytest.mark.parametrize("moe_type", [MoECommType.MC2, MoECommType.FUSED_MC2])
@pytest.mark.parametrize("randomize_inputs", [False, True])
def test_profile_run_dummy_reserves_mc2(moe_type, randomize_inputs):
    runner = _make_runner()
    runner.max_num_tokens = 16
    runner.get_model = MagicMock(return_value="m")
    runner._dummy_run = MagicMock()
    with (
        patch("vllm_ascend.worker.v2.model_runner.get_mc2_tokens_capacity", return_value=4),
        patch("vllm_ascend.worker.v2.model_runner.select_moe_comm_method", return_value=moe_type),
        patch("vllm_ascend.worker.v2.model_runner.override_mrv2_in_profile_run", return_value=nullcontext()),
        patch("vllm_ascend.worker.v2.model_runner.disable_compilation", return_value=nullcontext()),
        patch.object(GPUModelRunner, "profile_run") as parent,
    ):
        runner.profile_run(randomize_inputs=randomize_inputs)
    profile_kwargs = {"randomize_inputs": randomize_inputs}
    runner._dummy_run.assert_called_once_with(4, skip_attn=True, skip_eplb=True, is_profile=True, **profile_kwargs)
    parent.assert_called_once_with(**profile_kwargs)


@pytest.mark.parametrize("fail_warmup", [False, True])
@pytest.mark.parametrize("moe_type", [MoECommType.MC2, MoECommType.FUSED_MC2])
def test_profile_run_disables_nested_backbone_compilation(fail_warmup, moe_type):
    runner = _make_runner()
    runner.max_num_tokens = 2048

    # Match V4.1's wrapper -> language_model -> model structure.
    backbone = torch.nn.Module()
    backbone.do_not_compile = False
    language_model = torch.nn.Module()
    language_model.model = backbone
    model = torch.nn.Module()
    model.language_model = language_model
    runner.get_model = MagicMock(return_value=model)
    calls = []

    def warmup(num_tokens, **kwargs):
        calls.append(("warmup", num_tokens))
        assert num_tokens == 1
        assert backbone.do_not_compile is True
        if fail_warmup:
            raise RuntimeError("warmup failed")

    def profile(*args, **kwargs):
        calls.append(("profile", runner.max_num_tokens))
        assert runner.max_num_tokens == 2048
        assert backbone.do_not_compile is False

    runner._dummy_run = MagicMock(side_effect=warmup)
    with (
        patch("vllm_ascend.worker.v2.model_runner.get_mc2_tokens_capacity", return_value=1),
        patch("vllm_ascend.worker.v2.model_runner.select_moe_comm_method", return_value=moe_type),
        patch("vllm_ascend.worker.v2.model_runner.override_mrv2_in_profile_run", return_value=nullcontext()),
        patch.object(GPUModelRunner, "profile_run", side_effect=profile),
    ):
        if fail_warmup:
            with pytest.raises(RuntimeError, match="warmup failed"):
                runner.profile_run()
        else:
            runner.profile_run()

    assert backbone.do_not_compile is False
    expected = [("warmup", 1)]
    if not fail_warmup:
        expected.append(("profile", 2048))
    assert calls == expected


def test_profile_run_skips_mc2_dummy_without_capacity():
    runner = _make_runner()
    runner.max_num_tokens = 16
    runner._dummy_run = MagicMock()
    with (
        patch("vllm_ascend.worker.v2.model_runner.get_mc2_tokens_capacity", return_value=None),
        patch("vllm_ascend.worker.v2.model_runner.override_mrv2_in_profile_run", return_value=nullcontext()),
        patch.object(GPUModelRunner, "profile_run"),
    ):
        runner.profile_run()
    runner._dummy_run.assert_not_called()


def test_profile_run_reserves_sparse_offload_topk_buffers():
    runner = _make_runner()
    sparse_cfg = SimpleNamespace(enabled=True)
    runner.ascend_config.sparse_kv_offload_config = sparse_cfg
    runner.get_kv_cache_spec = MagicMock(return_value={"layer.0": "host-spec"})
    with (
        patch("vllm_ascend.worker.v2.model_runner.allocate_kv_offload_topk_profile_buffers") as reserve,
        patch("vllm_ascend.worker.v2.model_runner.get_mc2_tokens_capacity", return_value=None),
        patch("vllm_ascend.worker.v2.model_runner.override_mrv2_in_profile_run", return_value=nullcontext()),
        patch.object(GPUModelRunner, "profile_run"),
    ):
        runner.profile_run()

    reserve.assert_called_once_with({"layer.0": "host-spec"}, runner.vllm_config, sparse_cfg)


def test_register_sparse_kv_caches_binds_fused_target_and_draft_layers():
    class FakeSFAOffloadImpl:
        def __init__(self, shared, skip_topk):
            self.topk_indices_buffer = shared
            self.skip_topk = skip_topk
            self.lim_indexer_owner = None
            self.bind_copy_sfa_kv_cache = MagicMock()

    runner = _make_runner()
    manager = MagicMock()
    manager.offload_layer_names = ["target.layer", "draft.layer"]
    runner.sparse_kv_offload_manager = manager
    runner.ascend_config.sparse_kv_offload_config.use_fused_copy_sfa = True
    shared = torch.zeros(1, dtype=torch.int32)
    owner = FakeSFAOffloadImpl(shared, False)
    follower = FakeSFAOffloadImpl(shared, True)
    runner.compilation_config = SimpleNamespace(
        static_forward_context={
            "target.layer": SimpleNamespace(impl=owner),
            "draft.layer": SimpleNamespace(impl=follower),
        }
    )
    caches = {"target.layer": object(), "draft.layer": object()}

    with patch("vllm_ascend.attention.sfa_kv_offload.AscendSFAKVOffloadImpl", FakeSFAOffloadImpl):
        runner._register_sparse_kv_caches(caches)

    manager.register_kv_caches.assert_called_once_with(caches)
    assert follower.lim_indexer_owner is owner
    owner.bind_copy_sfa_kv_cache.assert_called_once_with(manager, "target.layer")
    follower.bind_copy_sfa_kv_cache.assert_called_once_with(manager, "draft.layer")


def _prepare_inputs_runner(*, draft=False, full_cg=False, use_dcp=False, use_pp=False, rswa=False, speculator=False):
    runner = _make_runner()
    runner.max_num_reqs = 4
    runner.device = torch.device("cpu")
    runner.decode_query_len = 1
    runner.use_dcp = use_dcp
    runner.dcp_size = 2
    runner.dcp_rank = 0
    runner.cp_interleave = False
    runner.use_pp = use_pp
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL if full_cg else CUDAGraphMode.NONE)
    runner.model_config = SimpleNamespace(
        rswa_window=(4 if rswa else None), hf_config=SimpleNamespace(model_type="other_model"), use_mla=False
    )
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1, postprocess_state=Mock())
    runner.eplb = SimpleNamespace(set_batch_phase=MagicMock())
    runner.pcp_manager = None
    runner.speculator = object() if speculator else None
    runner.num_computed_tokens_event = MagicMock()
    runner.num_computed_tokens_cpu = torch.tensor([3, 4, 0, 0], dtype=torch.int32)
    runner.input_buffers = AscendInputBuffers(4, 16, runner.device)
    runner.input_buffers.dcp_local_seq_lens = torch.zeros(4, dtype=torch.int32)
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 0, "r1": 1},
        num_computed_tokens_np=np.array([1, 2, 0, 0], dtype=np.int32),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32)),
        next_prefill_tokens=MagicMock(),
        all_token_ids=SimpleNamespace(gpu=MagicMock()),
        prefill_len=SimpleNamespace(gpu=MagicMock()),
        last_sampled_tokens=MagicMock(),
        draft_tokens=MagicMock(),
        max_seq_len=np.array([8, 8, 0, 0], dtype=np.int32),
        prompt_len=SimpleNamespace(gpu=torch.tensor([4, 4, 0, 0], dtype=torch.int32)),
    )
    draft_tokens = {"r0": [9], "r1": [8, 7]} if draft else {}
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens=draft_tokens,
        has_structured_output_requests=False,
        num_scheduled_tokens={"r0": 2, "r1": 2},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"] if speculator else []),
        mamba_prefill_checkpoints=None,
    )
    batch_req_state = SimpleNamespace(
        num_tokens=4,
        req_ids=["r0", "r1"],
        num_scheduled_tokens=np.array([2, 2], dtype=np.int32),
        num_draft_tokens_np=np.array([1, 2], dtype=np.int32) if draft else None,
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        has_prefill=True,
        decode_graph_eligible=False,
        prefill_runs_as_decode_np=None,
        max_seq_len_np=None,
        prefill_len_np=np.array([2, 2], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0, 0], dtype=np.int32),
        is_prefilling_np=np.array([True, True]),
    )
    batch_desc = SimpleNamespace(
        num_tokens=8 if full_cg else 4,
        num_reqs=2,
        uniform_token_count=None,
        cg_mode=CUDAGraphMode.FULL if full_cg else CUDAGraphMode.NONE,
    )
    return runner, scheduler_output, batch_req_state, batch_desc


def _fake_async_copy(src, device=None, out=None):
    tensor = torch.as_tensor(src, dtype=torch.int32)
    if out is not None:
        n = min(out.numel(), tensor.numel())
        out.view(-1)[:n].copy_(tensor.view(-1)[:n])
        return out
    return tensor


def _run_prepare_inputs(
    runner,
    scheduler_output,
    batch_req_state,
    batch_desc,
    *,
    prefill_inputs=None,
    combine_tokens=None,
):
    batch = SimpleNamespace(positions=torch.zeros(4, dtype=torch.int32))

    def _partition(_pcp_manager, input_batch, **_kwargs):
        return input_batch

    with (
        patch("vllm_ascend.worker.v2.model_runner.async_copy_to_gpu", side_effect=_fake_async_copy),
        patch("vllm_ascend.worker.v2.model_runner.build_attn_state", return_value="attn"),
        patch("vllm_ascend.worker.v2.model_runner.prepare_prefill_inputs", side_effect=prefill_inputs),
        patch("vllm_ascend.worker.v2.model_runner.prepare_pos_seq_lens"),
        patch("vllm_ascend.worker.v2.model_runner.prepare_dcp_local_seq_lens", create=True),
        patch(
            "vllm_ascend.worker.v2.model_runner.combine_sampled_and_draft_tokens",
            return_value=torch.tensor([0, 1], dtype=torch.int32),
            side_effect=combine_tokens,
        ),
        patch(
            "vllm_ascend.worker.v2.model_runner.expand_idx_mapping",
            return_value=(torch.tensor([0, 1], dtype=torch.int32), torch.zeros(2, dtype=torch.int32)),
        ),
        patch("vllm_ascend.worker.v2.model_runner.AscendInputBatch", return_value=batch) as make_batch,
        patch.object(
            vllm_model_runner,
            "pcp",
            SimpleNamespace(maybe_partition_pcp_batch=_partition),
        ),
        patch("vllm_ascend.worker.v2.model_runner.update_cos_sin"),
    ):
        prepared = runner.prepare_inputs(scheduler_output, batch_req_state, batch_desc, 0)
        batch.constructor_kwargs = make_batch.call_args.kwargs
        batch.is_padding = make_batch.call_args.kwargs["is_padding"]
        batch.mamba_prefill_checkpoints = make_batch.call_args.kwargs["mamba_prefill_checkpoints"]
        assert make_batch.call_args.kwargs["decode_graph_eligible"] == batch_req_state.decode_graph_eligible
        assert make_batch.call_args.kwargs["prefill_runs_as_decode_np"] is batch_req_state.prefill_runs_as_decode_np
        assert make_batch.call_args.kwargs["max_seq_len_np"] is batch_req_state.max_seq_len_np
        return prepared, batch


def test_prepare_inputs_common_path():
    runner, scheduler_output, batch_req_state, batch_desc = _prepare_inputs_runner()
    scheduler_output.mamba_prefill_checkpoints = {1: {"r1": (2, 7)}}
    batch_req_state.prefill_runs_as_decode_np = np.array([False, False])
    batch_req_state.max_seq_len_np = np.array([8, 8], dtype=np.int32)
    out, partitioned = _run_prepare_inputs(runner, scheduler_output, batch_req_state, batch_desc)
    assert out is partitioned
    assert out.mamba_prefill_checkpoints == {1: {1: (2, 7)}}
    runner.eplb.set_batch_phase.assert_called_once_with(True)
    np.testing.assert_array_equal(runner.input_buffers.seq_lens_cpu[:2], np.array([3, 4], dtype=np.int32))


@pytest.mark.parametrize(
    ("mode", "dispatch_num_reqs", "dispatch_num_tokens", "has_prefill", "expected_tokens"),
    [
        pytest.param(CUDAGraphMode.NONE, 1, 2, False, 4, id="eager-local-rows"),
        pytest.param(CUDAGraphMode.NONE, 2, 4, True, 4, id="eager-global-rows"),
        pytest.param(CUDAGraphMode.PIECEWISE, None, 6, True, 6, id="piecewise"),
        pytest.param(CUDAGraphMode.FULL, 3, 6, False, 8, id="full"),
    ],
)
def test_prepare_inputs_validates_dispatch_and_sizes_global_request_arrays(
    mode, dispatch_num_reqs, dispatch_num_tokens, has_prefill, expected_tokens
):
    full_graph = mode == CUDAGraphMode.FULL
    runner, scheduler, state, desc = _prepare_inputs_runner(full_cg=full_graph)
    desc.cg_mode = mode
    desc.num_reqs = dispatch_num_reqs
    desc.num_tokens = dispatch_num_tokens
    state.has_prefill = has_prefill
    state.is_prefilling_np[:] = has_prefill
    state.decode_graph_eligible = not has_prefill
    if not has_prefill:
        state.num_computed_prefill_tokens_np[:] = state.prefill_len_np
    if full_graph:
        desc.uniform_token_count = 2
    manager = MagicMock(spec=AscendPCPDecodeBalanceManager)
    manager.get_global_graph_num_reqs = Mock(return_value=4 if full_graph else None)
    manager.partition_batch = Mock(side_effect=lambda batch, descriptor: batch)
    runner.pcp_manager = manager
    out, batch = _run_prepare_inputs(runner, scheduler, state, desc)
    assert out is batch
    manager.partition_batch.assert_called_once_with(batch, desc)
    # Retain the two global requests or pad to the global FULL graph capacity.
    assert batch.constructor_kwargs["num_reqs_after_padding"] == (4 if full_graph else 2)
    assert batch.constructor_kwargs["num_tokens_after_padding"] == expected_tokens


@pytest.mark.parametrize("enabled", [True, False])
def test_prepare_inputs_refreshes_captured_padding_storage(monkeypatch, enabled):
    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", enabled)
    runner, scheduler_output, state, desc = _prepare_inputs_runner()
    buffers = AscendInputBuffers(4, 13, runner.device)
    runner.input_buffers = buffers
    captured = buffers.is_padding[:]
    assert captured.shape == (13,)
    captured.fill_(True)  # Graph capture marks all dummy rows as padding.

    for valid, padded in ((13, 13), (6, 8), (4, 7), (8, 8)):
        buffers.input_ids.fill_(-1)
        buffers.positions.fill_(-1)
        scheduler_output.num_scheduled_tokens = {"r0": valid - 1, "r1": 1}
        state.num_scheduled_tokens = np.array([valid - 1, 1], dtype=np.int32)
        state.num_tokens = valid
        desc.num_tokens = padded
        batch, _ = _run_prepare_inputs(runner, scheduler_output, state, desc)
        assert batch.is_padding.shape == (padded,)
        assert batch.is_padding.data_ptr() == captured.data_ptr()
        torch.testing.assert_close(captured[:padded], torch.arange(padded) >= valid)
        assert not buffers.input_ids[valid:padded].count_nonzero()
        assert not buffers.positions[valid:padded].count_nonzero()


@pytest.mark.parametrize("num_spec_tokens", [0, 1, 5])
@pytest.mark.parametrize("full_cg", [False, True])
def test_pd_tail_input_survives_upstream_decode_graph_classification(num_spec_tokens, full_cg):
    runner, scheduler_output, _, batch_desc = _prepare_inputs_runner(full_cg=full_cg)
    query_len = 1 + num_spec_tokens
    runner.decode_query_len = query_len
    batch_state = _make_batch_state([127, 128], [query_len, query_len], [128, 128], num_spec_tokens)
    batch_state = batch_state._replace(req_ids=["r0", "r1"])
    scheduler_output.num_scheduled_tokens = dict.fromkeys(batch_state.req_ids, query_len)
    scheduler_output.scheduled_spec_decode_tokens = (
        {req_id: [-1] * num_spec_tokens for req_id in batch_state.req_ids} if num_spec_tokens else {}
    )
    batch_desc.num_tokens = 2 * query_len
    runner.input_buffers.input_ids.fill_(-999)
    runner.req_states.num_computed_tokens.gpu = torch.tensor([127, 128], dtype=torch.int32)
    runner.req_states.prefill_len.gpu = torch.tensor([128, 128], dtype=torch.int32)
    runner.req_states.all_token_ids.gpu = torch.arange(2 * 144, dtype=torch.int32).reshape(2, 144)
    runner.req_states.last_sampled_tokens = torch.tensor([700, 701], dtype=torch.int32)
    runner.req_states.draft_tokens = torch.full((2, num_spec_tokens), 702, dtype=torch.int32)
    runner.req_states.next_prefill_tokens = torch.full((1, 2), -999, dtype=torch.int32)

    with (
        patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(batch_state, query_len)),
        patch.object(
            runner.vllm_config,
            "kv_transfer_config",
            SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        ),
    ):
        gathered, uniform = runner.gather_batch_req_state(scheduler_output, False)
    assert gathered.has_prefill
    assert gathered.is_prefilling_np.tolist() == [True, False]
    assert gathered.decode_graph_eligible
    assert uniform == query_len

    def prepare_prefill(input_ids, next_tokens, idx_mapping, query_start, all_tokens, prefill_len, computed):
        # CPU reference for the upstream kernel: prepare actual prompt tails,
        # independently of the graph-dispatch classification.
        for row, idx in enumerate(idx_mapping.tolist()):
            pos = int(computed[idx])
            if pos >= int(prefill_len[idx]):
                continue
            start, end = query_start[row : row + 2].tolist()
            input_ids[start:end] = all_tokens[idx, pos : pos + end - start]
            next_tokens[:, idx] = 0  # This step reaches the end of the prompt.

    def combine(input_ids, idx_mapping, sampled, query_start, seq_lens, prefill_len, drafts, *args):
        # The upstream combine kernel preserves the prompt-tail position.
        # It must already contain the real token, never the stale buffer value
        # or last_sampled_tokens for this newly admitted request.
        assert input_ids[0].item() == 127
        assert runner.req_states.next_prefill_tokens[0, 0].item() == 0
        input_ids[query_len] = sampled[1]
        for row in range(2):
            start = row * query_len + 1
            input_ids[start : start + num_spec_tokens] = drafts[row]
        return torch.arange(2 * query_len, dtype=torch.int32)

    _run_prepare_inputs(
        runner, scheduler_output, gathered, batch_desc, prefill_inputs=prepare_prefill, combine_tokens=combine
    )
    expected = [127] + [702] * num_spec_tokens + [701] + [702] * num_spec_tokens
    assert runner.input_buffers.input_ids[: 2 * query_len].tolist() == expected
    assert gathered.has_prefill  # Keep prompt-tail metadata for replay.


def test_decode_without_prompt_tail_skips_prefill_preparation():
    runner, scheduler_output, batch_state, batch_desc = _prepare_inputs_runner()
    batch_state.has_prefill = False
    batch_state.num_computed_prefill_tokens_np = batch_state.prefill_len_np.copy()
    prepare = Mock()
    _run_prepare_inputs(runner, scheduler_output, batch_state, batch_desc, prefill_inputs=prepare)
    prepare.assert_not_called()


def test_prepare_inputs_covers_draft_full_dcp_pp_and_rswa():
    runner, scheduler_output, batch_req_state, batch_desc = _prepare_inputs_runner(
        draft=True, full_cg=True, use_dcp=True, use_pp=True, rswa=True, speculator=True
    )
    out, partitioned = _run_prepare_inputs(runner, scheduler_output, batch_req_state, batch_desc)
    assert out is partitioned
    runner.num_computed_tokens_event.synchronize.assert_called_once_with()
    assert runner.req_states.num_computed_tokens_np[0] == 3


def test_postprocess_sampled_copies_only_with_speculator():
    runner = _make_runner()
    runner.speculator = object()
    runner._copy_num_computed_tokens_to_cpu = MagicMock()
    with patch.object(GPUModelRunner, "postprocess_sampled") as parent:
        runner.postprocess_sampled("idx", "tok", 1, 0, query_start_loc="q")
    parent.assert_called_once_with("idx", "tok", 1, 0, "q", None)
    runner._copy_num_computed_tokens_to_cpu.assert_called_once_with()

    runner.speculator = None
    runner._copy_num_computed_tokens_to_cpu.reset_mock()
    with patch.object(GPUModelRunner, "postprocess_sampled"):
        runner.postprocess_sampled("idx", "tok", 1, 0)
    runner._copy_num_computed_tokens_to_cpu.assert_not_called()


def test_copy_num_computed_tokens_to_cpu_records_event():
    import vllm_ascend.worker.v2.model_runner as model_runner_mod

    runner = _make_runner()
    stream = MagicMock()
    runner.num_computed_tokens_stream = stream
    runner.num_computed_tokens_cpu = MagicMock()
    runner.num_computed_tokens_event = MagicMock()
    runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=torch.zeros(2, dtype=torch.int32)))
    npu_cm = MagicMock()
    npu_cm.__enter__.return_value = None
    npu_cm.__exit__.return_value = False
    default_stream = MagicMock()
    with (
        patch.object(model_runner_mod.torch.cuda, "current_stream", return_value=default_stream),
        patch.object(model_runner_mod.torch.npu, "stream", return_value=npu_cm) as npu_stream,
    ):
        runner._copy_num_computed_tokens_to_cpu()
    npu_stream.assert_called_once_with(stream)
    stream.wait_stream.assert_called_once_with(default_stream)
    runner.num_computed_tokens_cpu.copy_.assert_called_once()


def _c8_mxfp_runner(layers: dict, num_blocks: int = 2) -> NPUModelRunner:
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.speculator = None
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks, kv_cache_groups=[SimpleNamespace(layer_names=list(layers))]
    )
    runner.compilation_config = SimpleNamespace(static_forward_context=layers)
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp8"),
        compilation_config=runner.compilation_config,
    )
    return runner


def _c8_packet(ratio: int, k_dim: int = 64, v_dim: int = 64, num_pages: int = 2):
    """Real packet views with padding, a nonzero offset and registered entries."""
    heads, block = 2, 512
    kernel_blocks = num_pages * ratio
    pitch = heads * block * (k_dim + v_dim + (k_dim + v_dim) // 32) + 256
    raw = torch.full((128 + kernel_blocks * pitch + 128,), 37, dtype=torch.int8)
    views = mxfp_paged_cache_views(raw[128:-128], kernel_blocks, heads, k_dim, v_dim, block, page_stride_bytes=pitch)
    layer = make_mxfp_layer(heads, v_dim)
    runner = _c8_mxfp_runner({"attn": layer}, num_blocks=num_pages)
    bind_kv_cache_to_layers({"attn": views}, runner.compilation_config.static_forward_context)
    return raw, views, layer, runner, pitch


def test_binding_c8_v_scales_initializes_only_page_owners():
    backing = torch.zeros((2, *mxfp_v_scale_cache_shape(2, 128, 2, 64)), dtype=torch.uint8)
    first, second, alias = (make_mxfp_layer() for _ in range(3))
    second.v_cache_scale.fill_(17)
    alias.kv_sharing_target_layer_name = "first"
    alias.v_cache_scale.fill_(42)
    layers = {"first": first, "alias": alias, "second": second}
    shared = (None, None, None, backing[0])
    bind_kv_cache_to_layers({"first": shared, "alias": shared, "second": (None, None, None, backing[1])}, layers)

    assert alias.kv_cache is first.kv_cache is shared
    entries = bound_mxfp_v_scales(layers.values())
    for entry, layer in zip(entries, (first, second), strict=True):
        assert isinstance(entry, MXFPVScale)
        assert entry.value_scale is layer.v_cache_scale
        assert entry.value_scale_cache is layer.kv_cache[3]
        assert entry.value_scale_cpu.device.type == "cpu"
        assert torch.equal(entry.value_scale_cpu, layer.v_cache_scale)
        assert torch.equal(entry.value_scale_cache[0, :, :, 0, :, 0].reshape(-1), layer.v_cache_scale)


def test_binding_plain_cache_skips_scale_setup():
    layer = SimpleNamespace(impl=object())
    bind_kv_cache_to_layers({"plain": (MagicMock(), MagicMock())}, {"plain": layer})
    assert list(bound_mxfp_v_scales([layer])) == []


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize(("k_dim", "v_dim"), [(64, 64), (64, 128)])
def test_restore_c8_mxfp_v_scale_caches_refills_all_pages(ratio, k_dim, v_dim):
    raw, _, layer, runner, pitch = _c8_packet(ratio, k_dim, v_dim)
    raw.zero_()
    expected = raw.clone()
    expected_views = mxfp_paged_cache_views(
        expected[128:-128], 2 * ratio, 2, k_dim, v_dim, 512, page_stride_bytes=pitch
    )
    fill_mxfp_v_scale_cache(layer.v_cache_scale, expected_views[3])

    layer.mxfp_v_scale.restore_cache()

    assert torch.equal(raw, expected)


def test_restore_c8_mxfp_v_scale_caches_survives_discarded_or_unmapped_weight_scale():
    raw, _, layer, runner, pitch = _c8_packet(ratio=1, k_dim=64, v_dim=64)
    expected = raw.clone()
    expected.zero_()
    expected_views = mxfp_paged_cache_views(expected[128:-128], 2, 2, 64, 64, 512, page_stride_bytes=pitch)
    fill_mxfp_v_scale_cache(layer.v_cache_scale.clone(), expected_views[3])

    cpu_copy = layer.mxfp_v_scale.value_scale_cpu
    assert cpu_copy.device.type == "cpu"
    assert cpu_copy.untyped_storage().data_ptr() != layer.v_cache_scale.untyped_storage().data_ptr()

    # Simulate discarded weight scale (level-2 sleep) and released KV pages.
    raw.zero_()
    layer.v_cache_scale.zero_()
    layer.mxfp_v_scale.restore_cache()
    assert torch.equal(raw, expected)

    # Simulate unmapped weight storage (partial KV wake while weights stay asleep).
    raw.zero_()
    layer.v_cache_scale.untyped_storage().resize_(0)
    layer.mxfp_v_scale.restore_cache()
    assert torch.equal(raw, expected)


def test_refresh_c8_mxfp_v_scale_cpu_copies_updates_nonzero_and_preserves_on_zero():
    raw, views, layer, runner, pitch = _c8_packet(ratio=1, k_dim=64, v_dim=64)
    updated_scale = ((torch.arange(layer.v_cache_scale.numel(), dtype=torch.int32) + 17) % 250 + 1).to(torch.uint8)
    layer.v_cache_scale.copy_(updated_scale)

    layer.mxfp_v_scale.refresh(kv_resident=False)

    expected = torch.zeros_like(raw)
    expected_views = mxfp_paged_cache_views(expected[128:-128], 2, 2, 64, 64, 512, page_stride_bytes=pitch)
    fill_mxfp_v_scale_cache(updated_scale, expected_views[3])

    # After refreshing with valid non-zero scales, even if the weight tensor is
    # later zeroed, restore_c8_mxfp_v_scale_caches publishes the refreshed scales.
    raw.zero_()
    layer.v_cache_scale.zero_()
    layer.mxfp_v_scale.restore_cache()
    assert torch.equal(raw, expected)

    # A subsequent refresh while the live tensor is still all-zero (e.g. a
    # level-2 discarded page untouched by a partial update) must keep the
    # previous valid CPU snapshot instead of overwriting it with zeros.
    layer.mxfp_v_scale.refresh(kv_resident=False)
    raw.zero_()
    layers = runner.compilation_config.static_forward_context
    restore_mxfp_v_scales(layers.values(), ["kv_cache"])
    assert torch.equal(raw, expected)

    # Recycle one page after wake-up. Refills read the live parameter.
    views[3][1].fill_(73)
    _init_c8_zeroer(runner)
    runner.kv_block_zeroer.zero_block_ids([1])
    assert torch.equal(raw, expected)
    assert torch.equal(layer.v_cache_scale, updated_scale)


def _init_c8_zeroer(runner):
    runner.device = torch.device("cpu")
    runner.attn_groups = []
    runner.kernel_block_sizes = [512]
    with patch("vllm_ascend.worker.v2.model_runner.AscendV2KVBlockZeroer") as generic:
        runner._init_kv_zero_meta()
    return generic.return_value


@pytest.mark.parametrize(
    ("ratio", "v_dim", "block_ids"),
    [(1, 64, [0]), (1, 128, [1, 0]), (2, 64, [0, 1]), (2, 128, [1]), (4, 64, [1, 0]), (4, 128, [0])],
)
def test_zero_block_ids_refills_whole_blocks_vectorized(ratio, v_dim, block_ids):
    raw, views, layer, runner, pitch = _c8_packet(ratio, v_dim=v_dim)
    # A Mamba group may overwrite the entire shared packet.
    raw[128:-128].fill_(73)
    expected = raw.clone()
    expected_views = mxfp_paged_cache_views(expected[128:-128], 2 * ratio, 2, 64, v_dim, 512, page_stride_bytes=pitch)
    for block_id in block_ids:
        fill_mxfp_v_scale_cache(layer.v_cache_scale, expected_views[3][block_id * ratio : (block_id + 1) * ratio])

    def zero_overlapping_pages(ids):
        # Clearing these bytes would erase a refill performed before the delegate.
        views[3].unflatten(0, (-1, ratio))[ids] = 0

    delegate = _init_c8_zeroer(runner)
    delegate.zero_block_ids.side_effect = zero_overlapping_pages
    runner.kv_block_zeroer.zero_block_ids(block_ids)

    delegate.zero_block_ids.assert_called_once_with(block_ids)
    assert torch.equal(raw, expected)


def test_zero_block_ids_refills_all_entries_with_shared_indices():
    # Multiple C8 layers share one H2D index transfer; each entry must be
    # refilled from its own scale source onto its own cache.
    raw1, _, layer1, runner1, pitch1 = _c8_packet(ratio=2, k_dim=64, v_dim=64)
    raw2, _, layer2, runner2, pitch2 = _c8_packet(ratio=2, k_dim=64, v_dim=128)
    raws, pitches = [raw1, raw2], [pitch1, pitch2]
    for raw, pitch in zip(raws, pitches):
        raw[128:-128].fill_(73)
    expecteds = []
    for layer, raw, pitch in zip([layer1, layer2], raws, pitches):
        expected = raw.clone()
        expected_views = mxfp_paged_cache_views(
            expected[128:-128], 4, 2, 64, layer.v_cache_scale.numel() // 2, 512, page_stride_bytes=pitch
        )
        fill_mxfp_v_scale_cache(layer.v_cache_scale, expected_views[3])
        expecteds.append(expected)

    runner = _c8_mxfp_runner({"first": layer1, "second": layer2})
    _init_c8_zeroer(runner)
    runner.kv_block_zeroer.zero_block_ids([0, 1])

    for raw, expected in zip(raws, expecteds):
        assert torch.equal(raw, expected)


def test_zero_block_ids_with_empty_ids_is_noop():
    _, _, _, runner, _ = _c8_packet(ratio=1)
    delegate = _init_c8_zeroer(runner)

    runner.kv_block_zeroer.zero_block_ids([])

    delegate.zero_block_ids.assert_not_called()


@pytest.mark.parametrize(("block_ids", "bad_id"), [([-1], -1), ([2], 2), ([0, 2], 2)])
def test_zero_block_ids_validates_ids_before_writes(block_ids, bad_id):
    raw, _, _, runner, _ = _c8_packet(ratio=1)
    before = raw.clone()
    delegate = _init_c8_zeroer(runner)

    num_blocks = runner.kv_cache_config.num_blocks
    with pytest.raises(IndexError, match=rf"out of range: {bad_id} \(num_blocks={num_blocks}\)"):
        runner.kv_block_zeroer.zero_block_ids(block_ids)

    delegate.zero_block_ids.assert_not_called()
    assert torch.equal(raw, before)


@pytest.mark.parametrize("with_shared", [False, True])
def test_init_kv_zero_meta_refills_only_shared_mxfp8_pages(with_shared):
    class DedicatedMXFPVScale(MXFPVScale):
        shared_pages = False

    _, views, layer, _, _ = _c8_packet(ratio=1)
    key, value, key_scale, dense = views
    dedicated = torch.zeros_like(dense)
    dedicated_layer = torch.nn.Module()
    dedicated_layer.v_cache_scale = layer.v_cache_scale
    DedicatedMXFPVScale.bind(dedicated_layer, (key, value, key_scale, dedicated))
    assert torch.equal(dedicated, dense)
    dedicated.fill_(37)

    qsa_scales = torch.zeros_like(dense)
    owner = torch.nn.Module()
    owner.attn = layer
    owner._v_scale_view = lambda cache: cache[3]
    QSAMXFPVScale.bind(owner, (key, value, key_scale, qsa_scales))
    assert owner.mxfp_v_scale.shared_pages is True
    assert torch.equal(qsa_scales, dense)

    layers = {"dedicated": dedicated_layer}
    if with_shared:
        layers["dense"] = layer
        layers["qsa"] = owner
    runner = _c8_mxfp_runner(layers)
    delegate = _init_c8_zeroer(runner)
    if not with_shared:
        assert runner.kv_block_zeroer is delegate

    expected = dense[1].clone() if with_shared else torch.zeros_like(dense[1])
    dense.zero_()
    qsa_scales.zero_()
    runner.kv_block_zeroer.warmup(2)
    delegate.warmup.assert_called_once_with(2)
    runner.kv_block_zeroer.zero_block_ids([1])
    assert torch.equal(dense[1], expected)
    assert torch.equal(qsa_scales[1], expected)
    assert not dense[0].any()
    assert not qsa_scales[0].any()
    assert torch.all(dedicated == 37)
    runner._zero_null_block()
    delegate.zero_block_ids.assert_called_with([0])
    assert torch.equal(dense[0], expected)
    assert torch.equal(dense[1], expected)
    assert torch.equal(qsa_scales[0], expected)
    assert torch.equal(qsa_scales[1], expected)
    assert torch.all(dedicated == 37)


def test_init_kv_zero_meta_uses_tuple_aware_zeroer_without_mxfp8():
    import vllm_ascend.worker.v2.model_runner as model_runner_mod

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto"))
    runner.device = torch.device("cpu")
    runner.speculator = None
    runner.attn_groups = []
    runner.kernel_block_sizes = [512]
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.kv_cache_config = SimpleNamespace(num_blocks=2)
    runner.cache_config = SimpleNamespace(cache_dtype="auto")

    with patch.object(model_runner_mod, "AscendV2KVBlockZeroer") as generic_cls:
        runner._init_kv_zero_meta()

    generic_cls.assert_called_once()
    assert runner.kv_block_zeroer is generic_cls.return_value


def test_init_kv_zero_meta_excludes_only_registered_topk_components():
    import vllm_ascend.worker.v2.model_runner as model_runner_mod

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto"))
    runner.device = torch.device("cpu")
    runner.speculator = None
    runner.attn_groups = []
    runner.kernel_block_sizes = [128]
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.kv_cache_config = SimpleNamespace(num_blocks=5856)
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    exclusions = {("target", 4), ("target", 5), ("draft", 4), ("draft", 5)}
    runner.sparse_kv_offload_manager = SimpleNamespace(get_topk_cache_components=Mock(return_value=exclusions))

    with patch.object(model_runner_mod, "AscendV2KVBlockZeroer") as cls:
        runner._init_kv_zero_meta()

    runner.sparse_kv_offload_manager.get_topk_cache_components.assert_called_once_with()
    assert cls.call_args.kwargs["excluded_cache_components"] == exclusions
    assert "runner_only_attn_layers" not in cls.call_args.kwargs


def test_invalid_dense_c8_binding_preserves_existing_cache():
    layer = make_mxfp_layer()
    layers = {"attn": layer}
    pages = torch.empty(mxfp_v_scale_cache_shape(2, 128, 2, 64), dtype=torch.uint8)
    cache = (None, None, None, pages)
    bind_kv_cache_to_layers({"attn": cache}, layers)
    state = layer.mxfp_v_scale
    expected = pages.clone()

    for invalid in (torch.empty(4), cache[:2], (*cache, None)):
        with pytest.raises(ValueError, match="K/V and two scale caches"):
            bind_kv_cache_to_layers({"attn": invalid}, layers)
        assert layer.kv_cache is cache
        assert layer.mxfp_v_scale is state

    # The tuple is valid, but its V-scale view requires 256 channels instead of 128.
    incompatible = torch.empty(mxfp_v_scale_cache_shape(2, 128, 2, 128), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="shape"):
        bind_kv_cache_to_layers({"attn": (None, None, None, incompatible)}, layers)
    assert layer.kv_cache is cache
    assert layer.mxfp_v_scale is state

    pages.zero_()
    restore_mxfp_v_scales(layers.values(), ["kv_cache"])
    assert torch.equal(pages, expected)


def test_c8_scale_state_releases_pages_on_rebind_and_detach():
    from weakref import ref

    layer = make_mxfp_layer()
    first = torch.empty(mxfp_v_scale_cache_shape(2, 128, 2, 64), dtype=torch.uint8)
    second = torch.empty_like(first)
    bind_kv_cache_to_layers({"attn": (None, None, None, first)}, {"attn": layer})
    runner = _c8_mxfp_runner({"attn": layer})
    _init_c8_zeroer(runner)
    old_pages = ref(first)
    del first
    bind_kv_cache_to_layers({"attn": (None, None, None, second)}, {"attn": layer})
    assert old_pages() is None
    assert torch.equal(second[0, :, :, 0, :, 0].reshape(-1), layer.v_cache_scale)
    new_pages = ref(second)
    del second
    layer.kv_cache = []
    assert new_pages() is None
    assert list(bound_mxfp_v_scales([layer])) == []
    runner.kv_block_zeroer.zero_block_ids([0])


@pytest.mark.parametrize("failure", [None, "parent", "unsynchronized", "synchronized"])
def test_vmm_shutdown_orders_and_retains_failures(failure):
    from vllm_ascend.models.deepseek_v41.engram.local_shared_vmm import EngramSharedReleaseError

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    events = []
    first = SimpleNamespace(local_vmm=True, close_host_offload=Mock(side_effect=lambda: events.append("first")))
    error = EngramSharedReleaseError("sync") if failure == "synchronized" else RuntimeError("peer")
    last = SimpleNamespace(local_vmm=True, close_host_offload=Mock())

    def close_last():
        events.append("last")
        if failure in ("unsynchronized", "synchronized"):
            raise error

    last.close_host_offload.side_effect = close_last
    runner.model = SimpleNamespace(modules=lambda: [first, last])
    runner._shared_engram_shutdown_pending = [first]

    def parent(_runner):
        events.append("parent")
        if failure == "parent":
            raise RuntimeError("parent")

    with patch.object(GPUModelRunner, "shutdown", parent):
        if failure:
            with pytest.raises(RuntimeError):
                runner.shutdown()
        else:
            runner.shutdown()
    assert events[0] == "parent"
    assert events[1:] == ([] if failure == "parent" else ["last"] if failure == "unsynchronized" else ["last", "first"])
    if failure in ("unsynchronized", "synchronized"):
        assert runner._shared_engram_shutdown_pending == ([first, last] if failure == "unsynchronized" else [last])
        last.close_host_offload.side_effect = lambda: events.append("retry")
        runner.model = None
        with patch.object(GPUModelRunner, "shutdown"):
            runner.shutdown()
        assert runner._shared_engram_shutdown_pending == []
        assert first.close_host_offload.call_count == 1
    elif failure == "parent":
        assert runner._shared_engram_shutdown_pending == [first, last]
    else:
        assert runner._shared_engram_shutdown_pending == []


def test_shutdown_releases_shared_engram_after_parent_cleanup():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    embedding = MagicMock()
    embedding._shared_pool_client = object()
    runner.model = MagicMock()
    runner.model.modules.return_value = [embedding]
    calls = []
    embedding.close_host_offload.side_effect = lambda: calls.append("release")
    with patch.object(GPUModelRunner, "shutdown", side_effect=lambda: calls.append("parent")):
        runner.shutdown()
    assert calls == ["parent", "release"]


def test_shutdown_keeps_shared_engram_if_parent_cleanup_fails():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    embedding = MagicMock()
    embedding._shared_pool_client = object()
    runner.model = MagicMock()
    runner.model.modules.return_value = [embedding]
    with patch.object(GPUModelRunner, "shutdown", side_effect=RuntimeError("cleanup failed")):
        error = pytest.raises(RuntimeError, runner.shutdown)
    assert str(error.value) == "cleanup failed"
    embedding.close_host_offload.assert_not_called()


def test_shutdown_retries_failed_engram_and_closes_other_clients():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    failing, other = MagicMock(), MagicMock()
    failing._shared_pool_client = other._shared_pool_client = object()
    failing.close_host_offload.side_effect = [RuntimeError("failed"), None]
    runner.model = MagicMock()
    runner.model.modules.return_value = [failing, other]
    with patch.object(GPUModelRunner, "shutdown") as parent:
        pytest.raises(RuntimeError, runner.shutdown)
        other.close_host_offload.assert_called_once()
        runner.shutdown()
        parent.assert_called_once()
    assert failing.close_host_offload.call_count == 2


def test_shutdown_retains_engram_when_parent_fails_after_deleting_model():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    embedding = MagicMock()
    embedding._shared_pool_client = object()
    runner.model = MagicMock()
    runner.model.modules.return_value = [embedding]
    calls = []

    def parent_shutdown():
        calls.append("parent")
        if hasattr(runner, "model"):
            del runner.model
            raise RuntimeError("parent failed after model deletion")

    embedding.close_host_offload.side_effect = lambda: calls.append("release")
    with patch.object(GPUModelRunner, "shutdown", side_effect=parent_shutdown):
        pytest.raises(RuntimeError, runner.shutdown)
        assert calls == ["parent"]
        runner.shutdown()
    assert calls == ["parent", "parent", "release"]


@pytest.mark.parametrize("model_type", ["deepseek_v41", "other_model"])
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("pp_sync", [False, True])
def test_cpu_length_sync_preserves_original_condition_except_v41(model_type, speculative, pp_sync):
    runner, output, batch, _ = _prepare_inputs_runner(speculator=speculative)
    output.scheduled_cached_reqs.req_ids = batch.req_ids
    runner.model_config.hf_config.model_type = model_type
    runner.sync_spec_pp_cpu_counts = pp_sync
    runner.num_computed_tokens_stream = MagicMock()
    expected = pp_sync or (speculative and model_type != "deepseek_v41")
    with (
        patch.object(GPUModelRunner, "postprocess_sampled"),
        patch("torch.cuda.current_stream"),
        patch("torch.npu.stream", return_value=nullcontext()),
    ):
        runner.postprocess_sampled("idx", "tok", 3, 2)
    assert runner.num_computed_tokens_event.record.call_count == int(expected)
    runner._update_seq_lens_cpu(output, batch)
    assert runner.num_computed_tokens_event.synchronize.call_count == int(expected)
    if expected:
        np.testing.assert_array_equal(
            runner.req_states.num_computed_tokens_np[:2], runner.num_computed_tokens_cpu[:2].numpy()
        )


def test_device_only_postprocess_keeps_device_update_without_d2h():
    runner = _make_runner()
    runner.speculator = object()
    runner.model_config.hf_config.model_type = "deepseek_v41"
    runner.num_computed_tokens_event = MagicMock()
    with patch.object(GPUModelRunner, "postprocess_sampled") as parent:
        runner.postprocess_sampled("idx", "tok", 3, 2, query_start_loc="q")
    parent.assert_called_once_with("idx", "tok", 3, 2, "q", None)
    runner.num_computed_tokens_event.record.assert_not_called()


def test_device_only_cpu_lengths_remain_upper_bounds_without_event_wait():
    runner, output, batch, _ = _prepare_inputs_runner(speculator=True)
    runner.model_config.hf_config.model_type = "deepseek_v41"
    before = runner.req_states.num_computed_tokens_np.copy()
    runner._update_seq_lens_cpu(output, batch)
    runner.num_computed_tokens_event.synchronize.assert_not_called()
    np.testing.assert_array_equal(runner.req_states.num_computed_tokens_np, before)
    for i, req_id in enumerate(batch.req_ids):
        index = runner.req_states.req_id_to_index[req_id]
        assert runner.input_buffers.seq_lens_cpu[i] == before[index] + output.num_scheduled_tokens[req_id]


@pytest.mark.parametrize(
    "connector,role,colocated",
    [(None, None, True), ("AscendStoreConnector", "kv_both", True), ("MooncakeHybridConnector", "kv_consumer", False)],
)
def test_flashmla_async_dspark_syncs_rejected_lengths_for_colocated_batches(connector, role, colocated):
    runner, output, batch, _ = _prepare_inputs_runner(speculator=True)
    runner.model_config.hf_config.model_type = "deepseek_v41"
    runner.speculative_config = SimpleNamespace(method="dspark")
    runner.vllm_config.attention_config = AttentionConfig(backend="FLASHMLA_MEGA_ATTN_DSV41")
    runner.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True)
    runner.vllm_config.kv_transfer_config = (
        None if connector is None else SimpleNamespace(kv_connector=connector, kv_role=role)
    )
    before = runner.req_states.num_computed_tokens_np.copy()

    runner._update_seq_lens_cpu(output, batch)

    if colocated:
        runner.num_computed_tokens_event.synchronize.assert_called_once()
    else:
        runner.num_computed_tokens_event.synchronize.assert_not_called()
    cached = output.scheduled_cached_reqs.req_ids
    for i, req_id in enumerate(batch.req_ids):
        index = runner.req_states.req_id_to_index[req_id]
        counts = runner.num_computed_tokens_cpu if colocated and req_id in cached else before
        assert runner.input_buffers.seq_lens_cpu[i] == counts[index] + output.num_scheduled_tokens[req_id]


def _device_length_runner(model_type="glm_moe_dsa"):
    runner, output, batch, _ = _prepare_inputs_runner(speculator=True)
    runner.model_config.hf_text_config = SimpleNamespace(model_type=model_type)
    runner.speculative_config = SimpleNamespace(
        method="dflash",
        draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
    )
    return runner, output, batch


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next_text"])
def test_glm_dflash2_device_lengths_do_not_require_attention_groups(model_type):
    runner, _, _ = _device_length_runner(model_type)
    del runner.attn_groups
    assert runner._can_skip_spec_cpu_length_sync() is True


@pytest.mark.parametrize(
    "target_arch,draft_arch,draft_uses_fa3,kv_transfer,expected",
    [
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", True, None, True),
        ("Qwen3_5ForConditionalGeneration", "LiLiCorrDraftModel", True, None, True),
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", False, None, False),
        ("Qwen3_5ForConditionalGeneration", "LiLiCorrDraftModel", False, None, False),
        ("Qwen3_5MoeForConditionalGeneration", "DFlash2DraftModel", True, None, False),
        ("Qwen3_5ForConditionalGeneration", "Qwen3DFlashForCausalLM", True, None, False),
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", True, SimpleNamespace(), False),
    ],
)
def test_qwen_dflash2_cpu_length_sync(target_arch, draft_arch, draft_uses_fa3, kv_transfer, expected):
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    fa3 = SimpleNamespace(
        full_cls_name=lambda: ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")
    )
    runner, _, _ = _device_length_runner("qwen3_5_text")
    runner.model_config.architecture = target_arch
    runner.model_state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    runner.speculative_config.draft_model_config.architectures = [draft_arch]
    runner.vllm_config.kv_transfer_config = kv_transfer
    draft_backend = fa3 if draft_uses_fa3 else AscendAttentionBackend
    runner.speculator = SimpleNamespace(attn_groups=[[SimpleNamespace(backend=draft_backend)]])
    runner.initialize_spec_cpu_length_sync()
    for target_backend in (AscendAttentionBackend, fa3):
        runner.attn_groups = [[SimpleNamespace(backend=target_backend)]]
        assert runner._can_skip_spec_cpu_length_sync() is expected


@pytest.mark.parametrize(
    "unsupported",
    ["no_spec_config", "no_speculator", "method", "no_draft_config", "draft_arch", "target_arch"],
)
def test_dflash_device_length_policy_falls_back(unsupported):
    runner, _, _ = _device_length_runner()
    if unsupported == "no_spec_config":
        runner.speculative_config = None
    elif unsupported == "no_speculator":
        runner.speculator = None
    elif unsupported == "method":
        runner.speculative_config.method = "eagle"
    elif unsupported == "no_draft_config":
        runner.speculative_config.draft_model_config = None
    elif unsupported == "draft_arch":
        runner.speculative_config.draft_model_config.architectures = ["OtherDraftModel"]
    elif unsupported == "target_arch":
        runner.model_config.hf_text_config.model_type = "other_model"
    assert runner._can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize("model_type", ["deepseek_v41", "glm_moe_dsa"])
def test_pp_exact_counts_override_device_length_exemption(model_type):
    runner, _, _ = _device_length_runner()
    runner.model_config.hf_config.model_type = model_type
    runner.sync_spec_pp_cpu_counts = True
    assert runner._can_skip_spec_cpu_length_sync() is False


def _kimi_dflash_device_length_runner(draft_backend=AscendMLABackend, dcp_size=1):
    from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAMetadataBuilder
    from vllm_ascend.models.kimi_k3.model_state import AscendKimiModelState
    from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBackend, KimiKDAHostMetadataBuilder
    from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

    runner, output, batch = _device_length_runner("kimi_linear")
    runner.num_computed_tokens_stream = Mock()
    runner.model_config.architecture = "KimiK31ForConditionalGeneration"
    runner.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=dcp_size
    )
    runner.speculative_config.enable_adaptive_verification = False
    runner.model_state = AscendKimiModelState.__new__(AscendKimiModelState)
    runner.speculator = AscendDFlash2Speculator.__new__(AscendDFlash2Speculator)
    runner.speculator.attn_backends = {"draft": draft_backend}
    runner.speculator.attn_groups = [
        [SimpleNamespace(backend=draft_backend, layer_names=["draft"], metadata_builders=[])]
    ]
    sfa_builder = AscendSFADCPMetadataBuilder if dcp_size > 1 else AscendSFAMetadataBuilder
    runner.attn_groups = [
        [
            SimpleNamespace(
                backend=KimiKDAHostMetadataBackend,
                layer_names=["kda"],
                metadata_builders=[object.__new__(KimiKDAHostMetadataBuilder)],
            )
        ],
        [
            SimpleNamespace(
                backend=AscendSFABackend, layer_names=["sfa"], metadata_builders=[object.__new__(sfa_builder)]
            )
        ],
        [
            SimpleNamespace(
                backend=AscendSFAIndexerBackend,
                layer_names=["indexer"],
                metadata_builders=[object.__new__(AscendSFAIndexerMetadataBuilder)],
            )
        ],
        *runner.speculator.attn_groups,
    ]
    return runner, output, batch


@pytest.mark.parametrize("draft_backend", [AscendMLABackend, AscendFlashAttentionBackend])
@pytest.mark.parametrize("dcp_size", [1, 2])
def test_kimi_dflash2_device_lengths_skip_cpu_sync(draft_backend, dcp_size):
    runner, _, _ = _kimi_dflash_device_length_runner(draft_backend, dcp_size)
    assert runner._can_skip_spec_cpu_length_sync() is False
    runner.initialize_spec_cpu_length_sync()
    assert runner._can_skip_spec_cpu_length_sync() is True
    runner.speculator.attn_backends = {}
    runner.initialize_spec_cpu_length_sync()
    assert runner._can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize(
    "unsupported",
    [
        "target_arch",
        "drafter_type",
        "target_backend",
        "draft_backend",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "dcp_target_builder",
        "non_dcp_target_builder",
        "kv_transfer",
        "sparse_offload",
        "adaptive",
    ],
)
def test_kimi_dflash2_device_length_policy_falls_back(unsupported):
    runner, _, _ = _kimi_dflash_device_length_runner()
    if unsupported == "target_arch":
        runner.model_config.architecture = "OtherModel"
    elif unsupported == "drafter_type":
        runner.speculator = SimpleNamespace(attn_groups=runner.speculator.attn_groups)
    elif unsupported == "target_backend":
        runner.attn_groups.append(
            [SimpleNamespace(backend=AscendMLABackend, layer_names=["other_target"], metadata_builders=[object()])]
        )
    elif unsupported == "draft_backend":
        runner.speculator.attn_backends["draft"] = AscendAttentionBackend
        runner.speculator.attn_groups[0][0].backend = AscendAttentionBackend
    elif unsupported.endswith("parallel_size"):
        setattr(runner.parallel_config, unsupported, 2)
    elif unsupported == "dcp_target_builder":
        runner.parallel_config.decode_context_parallel_size = 2
    elif unsupported == "non_dcp_target_builder":
        from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder

        runner.attn_groups[1][0].metadata_builders = [object.__new__(AscendSFADCPMetadataBuilder)]
    elif unsupported == "kv_transfer":
        runner.vllm_config.kv_transfer_config = object()
    elif unsupported == "sparse_offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif unsupported == "adaptive":
        runner.speculative_config.enable_adaptive_verification = True
    runner.initialize_spec_cpu_length_sync()
    assert runner._can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize("mooncake_consumer", [False, True])
def test_kimi_dflash2_device_lengths_skip_cpu_sync_for_supported_pd(mooncake_consumer):
    runner, output, batch = _kimi_dflash_device_length_runner(dcp_size=2)
    if mooncake_consumer:
        runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2", is_kv_consumer=True)
    runner.initialize_spec_cpu_length_sync()

    runner._copy_num_computed_tokens_to_cpu()
    runner._update_seq_lens_cpu(output, batch)

    assert runner._can_skip_spec_cpu_length_sync() is True
    runner.num_computed_tokens_event.record.assert_not_called()
    runner.num_computed_tokens_event.synchronize.assert_not_called()


@pytest.mark.parametrize(
    "transfer",
    [
        SimpleNamespace(kv_connector="MooncakeConnectorV2", is_kv_consumer=False),
        SimpleNamespace(kv_connector="MultiConnector", is_kv_consumer=True),
        SimpleNamespace(kv_connector="OtherConnector", is_kv_consumer=True),
    ],
)
def test_kimi_dflash2_device_lengths_keep_cpu_sync_for_other_pd(transfer):
    runner, _, _ = _kimi_dflash_device_length_runner(dcp_size=2)
    runner.vllm_config.kv_transfer_config = transfer
    runner.initialize_spec_cpu_length_sync()
    assert runner._can_skip_spec_cpu_length_sync() is False


def _m3_device_length_runner():
    runner, output, batch, _ = _prepare_inputs_runner(speculator=True)
    runner.speculator = SimpleNamespace(
        attn_backends={"draft.0": AscendFlashAttentionBackend, "draft.1": AscendFlashAttentionBackend}
    )
    runner.model_config.architecture = "MiniMaxM3SparseForConditionalGeneration"
    runner.model_config.hf_config.model_type = "minimax_m3"
    runner.model_config.hf_text_config = SimpleNamespace(model_type="minimax_m3")
    runner.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.speculative_config = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(architectures=["Qwen3DSparkModel"], dtype=torch.bfloat16),
        kv_cache_dtype=None,
        enable_adaptive_verification=False,
        enforce_eager=False,
    )
    runner.use_fia = True
    return runner, output, batch


@pytest.fixture
def m3_device_length_runner():
    return _m3_device_length_runner()


@pytest.mark.parametrize(
    "architecture", ["MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration", "GlmMoeDsaForCausalLM"]
)
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer"])
def test_m3_dspark_device_length_policy(m3_device_length_runner, architecture, eager, kv_role):
    runner, _, _ = m3_device_length_runner
    runner.model_config.architecture = architecture
    runner.speculative_config.enforce_eager = eager
    runner.vllm_config.kv_transfer_config = None if kv_role is None else SimpleNamespace(kv_role=kv_role)
    assert runner._can_skip_spec_cpu_length_sync() is True


@pytest.mark.parametrize(
    "unsupported",
    [
        "no_spec_config",
        "no_speculator",
        "method",
        "target_arch",
        "no_draft_config",
        "draft_arch",
        "no_backends",
        "empty_backends",
        "draft_backend",
        "mixed_backends",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
        "sparse_offload",
        "adaptive",
        "pp_exact_counts",
    ],
)
@pytest.mark.parametrize("architecture", ["MiniMaxM3SparseForCausalLM", "GlmMoeDsaForCausalLM"])
def test_m3_dspark_device_length_policy_falls_back(m3_device_length_runner, unsupported, architecture):
    runner, _, _ = m3_device_length_runner
    runner.model_config.architecture = architecture
    runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    spec = runner.speculative_config
    if unsupported == "no_spec_config":
        runner.speculative_config = None
    elif unsupported == "no_speculator":
        runner.speculator = None
    elif unsupported == "method":
        spec.method = "eagle3"
    elif unsupported == "target_arch":
        runner.model_config.architecture = "OtherModel"
    elif unsupported == "no_draft_config":
        spec.draft_model_config = None
    elif unsupported == "draft_arch":
        spec.draft_model_config.architectures = ["OtherDraftModel"]
    elif unsupported == "no_backends":
        del runner.speculator.attn_backends
    elif unsupported == "empty_backends":
        runner.speculator.attn_backends = {}
    elif unsupported == "draft_backend":
        runner.speculator.attn_backends = {"draft.0": AscendAttentionBackend}
    elif unsupported == "mixed_backends":
        runner.speculator.attn_backends["draft.1"] = AscendAttentionBackend
    elif unsupported.endswith("parallel_size"):
        setattr(runner.parallel_config, unsupported, 2)
    elif unsupported == "sparse_offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif unsupported == "adaptive":
        spec.enable_adaptive_verification = True
    elif unsupported == "pp_exact_counts":
        runner.sync_spec_pp_cpu_counts = True
    assert runner._can_skip_spec_cpu_length_sync() is False


def _glm_mla_device_length_runner():
    runner, output, batch = _m3_device_length_runner()
    runner.model_config.architecture = "GlmMoeDsaForCausalLM"
    runner.model_config.use_mla = True
    runner.model_config.hf_config = SimpleNamespace(model_type="glm_moe_dsa", index_topk=2048)
    runner.model_config.hf_text_config = runner.model_config.hf_config
    runner.vllm_config.model_config = runner.model_config
    runner.vllm_config.parallel_config = runner.parallel_config
    runner.speculator.use_flashmla = True
    runner.speculator.attn_backends = {"draft.0": AscendMLABackend}
    runner.speculative_config.draft_model_config.architectures = ["Glm5DSparkForCausalLM"]
    return runner, output, batch


@pytest.mark.parametrize(
    "case,skip",
    [("sfa", True), ("kv_consumer", True), ("dense_mla", False), ("mla_disabled", False), ("draft_fia", False)],
)
def test_glm_dcp_length_snapshot(case, skip):
    runner, output, batch = _glm_mla_device_length_runner()
    runner.parallel_config.decode_context_parallel_size = 2
    if case == "kv_consumer":
        runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    elif case == "dense_mla":
        del runner.model_config.hf_text_config.index_topk
    elif case == "mla_disabled":
        runner.model_config.use_mla = False
    elif case == "draft_fia":
        runner.speculator.use_flashmla = False

    # Rejection crosses a KV block boundary. Only host consumers need the corrected count.
    runner.req_states.num_computed_tokens_np[0] = 129
    runner.req_states.num_computed_tokens.gpu[0] = 124
    runner.num_computed_tokens_stream = Mock()
    with patch("torch.cuda.current_stream"), patch("torch.npu.stream", return_value=nullcontext()):
        runner._copy_num_computed_tokens_to_cpu()
    runner._update_seq_lens_cpu(output, batch)
    assert runner.num_computed_tokens_event.record.call_count == int(not skip)
    assert runner.num_computed_tokens_event.synchronize.call_count == int(not skip)
    assert runner.input_buffers.seq_lens_cpu[0] == (131 if skip else 126)


@pytest.mark.parametrize(
    "architecture", ["MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration", "GlmMoeDsaForCausalLM"]
)
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer"])
def test_glm_mla_dspark_flashmla_can_skip_cpu_length_sync(architecture, eager, kv_role):
    runner, _, _ = _glm_mla_device_length_runner()
    runner.model_config.architecture = architecture
    runner.speculative_config.enforce_eager = eager
    runner.vllm_config.kv_transfer_config = None if kv_role is None else SimpleNamespace(kv_role=kv_role)
    assert runner._can_skip_spec_cpu_length_sync() is True


@pytest.mark.parametrize(
    "unsupported",
    [
        "no_spec_config",
        "no_speculator",
        "method",
        "target_arch",
        "draft_arch",
        "no_draft_config",
        "no_backends",
        "draft_fia",
        "minimax_dcp",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "sparse_offload",
        "adaptive",
        "pp_exact_counts",
    ],
)
def test_glm_mla_dspark_requires_cpu_length_sync(unsupported):
    runner, _, _ = _glm_mla_device_length_runner()
    runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    if unsupported == "no_spec_config":
        runner.speculative_config = None
    elif unsupported == "no_speculator":
        runner.speculator = None
    elif unsupported == "method":
        runner.speculative_config.method = "eagle3"
    elif unsupported == "target_arch":
        runner.model_config.architecture = "KimiK3ForCausalLM"
    elif unsupported == "draft_arch":
        runner.speculative_config.draft_model_config.architectures = ["OtherDraftModel"]
    elif unsupported == "no_draft_config":
        runner.speculative_config.draft_model_config = None
    elif unsupported == "no_backends":
        runner.speculator.attn_backends = {}
    elif unsupported == "draft_fia":
        runner.speculator.use_flashmla = False
    elif unsupported == "minimax_dcp":
        runner.model_config.architecture = "MiniMaxM3SparseForCausalLM"
        runner.parallel_config.decode_context_parallel_size = 2
    elif unsupported.endswith("parallel_size"):
        setattr(runner.parallel_config, unsupported, 2)
    elif unsupported == "sparse_offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif unsupported == "adaptive":
        runner.speculative_config.enable_adaptive_verification = True
    elif unsupported == "pp_exact_counts":
        runner.sync_spec_pp_cpu_counts = True
    assert runner._can_skip_spec_cpu_length_sync() is False


def _kimi_k31_device_length_runner(*, local_tp=False):
    runner, output, batch = _glm_mla_device_length_runner()
    runner.model_config.architecture = "KimiK31ForConditionalGeneration"
    runner.speculative_config.draft_model_config.architectures = ["K3DSparkModel"]
    runner.parallel_config.decode_context_parallel_size = 1 if local_tp else 8
    runner.model_state.device_metadata = None if local_tp else object()
    runner._finegrained_tp_requires_graph = local_tp
    runner.cache_config.cache_dtype = "fp8"
    runner.ascend_config.enable_sparse_li_c8 = True
    runner.vllm_config.attention_config = SimpleNamespace(indexer_kv_dtype="fp8", hisparse_config=None)
    return runner, output, batch


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer"])
@pytest.mark.parametrize("local_tp", [False, True])
def test_kimi_k31_dspark_flashmla_device_lengths(eager, kv_role, local_tp):
    runner, _, _ = _kimi_k31_device_length_runner(local_tp=local_tp)
    runner.speculative_config.enforce_eager = eager
    runner.vllm_config.kv_transfer_config = None if kv_role is None else SimpleNamespace(kv_role=kv_role)
    assert runner._can_skip_spec_cpu_length_sync() is True


@pytest.mark.parametrize(
    "unsupported",
    [
        "draft_arch",
        "draft_fia",
        "no_device_metadata",
        "no_backends",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "sparse_offload",
        "adaptive",
        "pp_exact_counts",
    ],
)
@pytest.mark.parametrize("local_tp", [False, True])
def test_kimi_k31_dspark_keeps_exact_cpu_lengths_for_unsupported_consumers(unsupported, local_tp):
    runner, _, _ = _kimi_k31_device_length_runner(local_tp=local_tp)
    runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    if unsupported == "draft_arch":
        runner.speculative_config.draft_model_config.architectures = ["Qwen3DSparkModel"]
    elif unsupported == "draft_fia":
        runner.speculator.use_flashmla = False
    elif unsupported == "no_device_metadata":
        runner.model_state.device_metadata = None
        runner._finegrained_tp_requires_graph = False
    elif unsupported == "no_backends":
        runner.speculator.attn_backends = {}
    elif unsupported.endswith("parallel_size"):
        setattr(runner.parallel_config, unsupported, 2)
    elif unsupported == "sparse_offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif unsupported == "adaptive":
        runner.speculative_config.enable_adaptive_verification = True
    elif unsupported == "pp_exact_counts":
        runner.sync_spec_pp_cpu_counts = True
    assert runner._can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize("unsupported", ["sharded", "kv_dtype", "indexer_backend", "indexer_dtype", "hisparse"])
def test_kimi_local_tp_keeps_cpu_lengths_for_other_target_paths(unsupported):
    runner, _, _ = _kimi_k31_device_length_runner(local_tp=True)
    if unsupported == "sharded":
        runner.parallel_config.decode_context_parallel_size = 2
    elif unsupported == "kv_dtype":
        runner.cache_config.cache_dtype = "auto"
    elif unsupported == "indexer_backend":
        runner.ascend_config.enable_sparse_li_c8 = False
    elif unsupported == "indexer_dtype":
        runner.vllm_config.attention_config.indexer_kv_dtype = "int8"
    else:
        runner.vllm_config.attention_config.hisparse_config = object()
    assert runner._can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize("target", ["glm", "kimi_k31"])
def test_mla_dspark_fallback_copies_and_waits(target):
    runner, output, batch = _glm_mla_device_length_runner() if target == "glm" else _kimi_k31_device_length_runner()
    runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    runner.speculator.use_flashmla = False
    runner.req_states.num_computed_tokens.gpu[:] = torch.tensor([98, 195, 0, 0])
    runner.num_computed_tokens_stream = Mock()
    with (
        patch.object(GPUModelRunner, "postprocess_sampled"),
        patch("torch.cuda.current_stream"),
        patch("torch.npu.stream", return_value=nullcontext()),
    ):
        runner.postprocess_sampled(None, None, 2, 1)
    runner._update_seq_lens_cpu(output, batch)
    runner.num_computed_tokens_event.record.assert_called_once_with()
    runner.num_computed_tokens_event.synchronize.assert_called_once_with()
    assert runner.req_states.num_computed_tokens_np[0] == 98
    assert runner.input_buffers.seq_lens_cpu[0] == 100


# Original suite cross-multiplied rejected position (3) x draft config (6) x
# kv_role (3) into 54 identical-body cases; orthogonal sweeps below.
_DEVICE_LENGTH_DRAFTS = ["dflash", "m3_dspark", "glm_dspark", "glm_mla_dspark", "kimi_k31_dspark", "kimi_k31_local_tp"]


def _run_rejection_reorder_and_padding(rejected, draft, kv_role):
    runner, output, _ = _device_length_runner() if draft == "dflash" else _m3_device_length_runner()
    if draft == "glm_dspark":
        runner.model_config.architecture = "GlmMoeDsaForCausalLM"
    elif draft == "glm_mla_dspark":
        runner, output, _ = _glm_mla_device_length_runner()
    elif draft in ("kimi_k31_dspark", "kimi_k31_local_tp"):
        runner, output, _ = _kimi_k31_device_length_runner(local_tp=draft == "kimi_k31_local_tp")
    runner.vllm_config.kv_transfer_config = None if kv_role is None else SimpleNamespace(kv_role=kv_role)
    runner.num_computed_tokens_cpu.fill_(-99)  # An old staging snapshot must never be read.
    runner.input_buffers.seq_lens_cpu.fill_(777)
    runner.req_states.num_computed_tokens_np[:] = [100, 200, 0, 0]
    runner.req_states.num_computed_tokens.gpu[:] = torch.tensor([98, 195, 0, 0])
    expected_device = runner.req_states.num_computed_tokens.gpu.clone()

    def reject(_self, idx_mapping, _tokens, _num_sampled, num_rejected, _query_start_loc, _draft_tokens=None):
        runner.req_states.num_computed_tokens.gpu[idx_mapping] -= num_rejected

    for req_ids in (["r1", "r0"], ["r0", "r1"]):
        expected_device[:2] -= rejected
        before = runner.req_states.num_computed_tokens_np.copy()
        with patch.object(GPUModelRunner, "postprocess_sampled", reject):
            runner.postprocess_sampled(torch.tensor([1, 0]), None, 1, rejected)
        batch_req_state = SimpleNamespace(
            req_ids=req_ids,
            idx_mapping_np=np.array([runner.req_states.req_id_to_index[req_id] for req_id in req_ids], dtype=np.intp),
            num_scheduled_tokens=np.array([output.num_scheduled_tokens[req_id] for req_id in req_ids], dtype=np.int32),
        )
        runner._update_seq_lens_cpu(output, batch_req_state)
        torch.testing.assert_close(runner.req_states.num_computed_tokens.gpu, expected_device)
        np.testing.assert_array_equal(runner.req_states.num_computed_tokens_np, before)
        assert runner.input_buffers.seq_lens_cpu[:2].tolist() == [
            int(before[runner.req_states.req_id_to_index[req_id]]) + output.num_scheduled_tokens[req_id]
            for req_id in req_ids
        ]
        assert runner.input_buffers.seq_lens_cpu[2:].tolist() == [777, 777]
        # Simulate the upstream optimistic host count advancing to the next step.
        runner.req_states.num_computed_tokens_np[:2] += 6
        runner.req_states.num_computed_tokens.gpu[:2] += 6
        expected_device[:2] += 6
    runner.num_computed_tokens_event.record.assert_not_called()
    runner.num_computed_tokens_event.synchronize.assert_not_called()
    assert runner.num_computed_tokens_cpu.tolist() == [-99] * 4


@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer"])
@pytest.mark.parametrize("draft", _DEVICE_LENGTH_DRAFTS)
def test_device_length_draft_and_kv_role_matrix(draft, kv_role):
    _run_rejection_reorder_and_padding(0, draft, kv_role)


@pytest.mark.parametrize("rejected", [0, 1, 5])
def test_device_length_rejected_position_sweep(rejected):
    _run_rejection_reorder_and_padding(rejected, "kimi_k31_dspark", "kv_consumer")


@pytest.mark.parametrize(
    "scheduled,admitted,host,device,expected_sync",
    [
        (8, 8, [0, 5, 10], [0, 5, 10], False),
        (8, 0, [0, 1, 2], [0, 1, 2], False),
        (0, 0, [0, 9, 15], [0, 9, 15], False),
        (8, 4, [0, 3, 6], [0, 1, 6], True),
    ],
)
def test_adaptive_fia_syncs_only_partial_budget(scheduled, admitted, host, device, expected_sync):
    num_reqs = len(host) - 1
    host_queries: np.ndarray = np.full(num_reqs + 3, -1, dtype=np.int32)
    host_queries[: num_reqs + 1] = host
    device_queries = MagicMock()
    transfer = device_queries.__getitem__.return_value.cpu
    transfer.return_value.numpy.return_value = np.array(device, dtype=np.int32)

    NPUModelRunner._sync_adaptive_fia_query_start_loc(host_queries, device_queries, num_reqs, scheduled, admitted)

    np.testing.assert_array_equal(host_queries, [*device, device[-1], device[-1]])
    if expected_sync:
        transfer.assert_called_once()
    else:
        device_queries.__getitem__.assert_not_called()


def test_adaptive_cost_diagnostics_reads_only_cpu_budget_inputs():
    manager = SimpleNamespace(
        _batch_budget=(np.array([2, 1]), np.array([1, 4]), 1),
        req_states=SimpleNamespace(req_id_to_index={"a": 1, "b": 0}),
        _stale_confidences=[SimpleNamespace(np=np.array([[0.5, 0.01], [0.9, 0.8]]))],
        _stale_idx=0,
        num_speculative_steps=2,
        _max_total_logits=5,
        num_bonus_tokens=1,
        cost_tables=(np.array([0.0, 0.5, 1.0]), np.arange(20, dtype=float) + 1),
    )
    with patch("vllm_ascend.worker.v2.model_runner.logger") as log:
        log.isEnabledFor.return_value = True
        NPUModelRunner._log_adaptive_verification_costs(manager, np.array([1, 0]))

    args = log.debug.call_args.args
    assert args[1:5] == (1, 3, 5, 1.0)
    assert args[5] == [6.0, 7.0, 9.0]
    np.testing.assert_allclose(args[6], [0.9, 2.12])
    np.testing.assert_allclose(args[7], [0.7, 0.8])


@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("tokens,expected", [(None, 16), ([4, 8], 8), ([32, 64], 16)])
def test_lmhead_padding_reads_versioned_dp_sync_state(dcp_size, tokens, expected):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.max_num_reqs = 16
    runner.decode_query_len = 1
    runner.dcp_size = dcp_size
    dp_sync = None if tokens is None else SimpleNamespace(num_tokens_across_dp=torch.tensor(tokens))
    state = SimpleNamespace(dp_sync_state=dp_sync)
    assert runner._get_lmhead_pad_size(state) == (expected if dcp_size == 1 else 16)
    assert runner._get_lmhead_pad_size(None) == 16


@pytest.mark.parametrize("lmhead_tp", [False, True])
@pytest.mark.parametrize("first_call_fails", [False, True])
def test_sample_tokens_refreshes_lmhead_padding_each_step(monkeypatch, lmhead_tp, first_call_fails):
    runner = _make_runner()
    runner.pcp_manager = None
    runner.max_num_reqs = 16
    runner.decode_query_len = 1
    runner.dcp_size = 1
    runner._lmhead_pad_size = 123  # Must never leak into this step's sampling.
    observed = []

    def parent_sample_tokens(self, grammar_output):
        # Upstream consumes the state before invoking sample(). The cached
        # padding must survive that consumption and refresh on the next step.
        self.execute_model_state = None
        observed.append(self._lmhead_pad_size)
        if first_call_fails and len(observed) == 1:
            raise RuntimeError("sampling failed")
        return "sampled"

    module = "vllm_ascend.worker.v2.model_runner."
    monkeypatch.setattr(module + "lmhead_tp_enable", lambda: lmhead_tp)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", parent_sample_tokens)

    for step, tokens in enumerate(([2, 4], [8, 6], None)):
        runner.execute_model_state = (
            SimpleNamespace(dp_sync_state=SimpleNamespace(num_tokens_across_dp=torch.tensor(tokens)))
            if tokens is not None
            else None
        )
        if first_call_fails and step == 0:
            with pytest.raises(RuntimeError, match="sampling failed"):
                runner.sample_tokens(None)
        else:
            assert runner.sample_tokens(None) == "sampled"
            assert runner._lmhead_pad_size is None

    assert observed == ([4, 8, None] if lmhead_tp else [None, None, None])


def test_shutdown_releases_uva_owner_without_shared_pool_client():
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    embedding = torch.nn.Module()
    calls = []
    embedding.close_host_offload = lambda: calls.append("release")
    runner.model = embedding
    with patch.object(GPUModelRunner, "shutdown", side_effect=lambda: calls.append("parent")):
        runner.shutdown()
    assert calls == ["parent", "release"]


@pytest.mark.parametrize("published_model,cleanup_fails", [(False, False), (False, True), (True, True)])
def test_load_failure_closes_unpublished_host_owners(published_model, cleanup_fails):
    from vllm_ascend.model_executor.warmup import nz_warmup
    from vllm_ascend.models.host_offload import register_host_offload_owner

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_static_kernel=False))
    runner.vllm_config = MagicMock()
    first, second = MagicMock(), MagicMock()
    if cleanup_fails:
        first.close_host_offload.side_effect = [RuntimeError("unregister failed"), None]
    load_error = ValueError("later layer or checkpoint failed")

    def fail_load(*args, **kwargs):
        register_host_offload_owner(first)
        register_host_offload_owner(second)
        if published_model:
            runner.model = MagicMock()
            runner.model.modules.return_value = [first, second]
        raise load_error

    with (
        patch.object(nz_warmup, "start_nz_warm_thread"),
        patch.object(nz_warmup, "join_nz_warm_thread") as join,
        patch("vllm_ascend.worker.v2.model_runner.get_pd_dspark_aux_layer_ids"),
        patch.object(GPUModelRunner, "load_model", side_effect=fail_load),
        pytest.raises(ValueError) as caught,
    ):
        runner.load_model()
    assert caught.value is load_error
    join.assert_called_once()
    first.close_host_offload.assert_called_once()
    second.close_host_offload.assert_called_once()
    assert runner._shared_engram_shutdown_pending == ([first] if cleanup_fails else [])
    if cleanup_fails:
        with patch.object(GPUModelRunner, "shutdown"):
            runner.shutdown()
        assert first.close_host_offload.call_count == 2
        assert runner._shared_engram_shutdown_pending == []


def test_supports_v2_triton_warmup():
    """The two V2 Triton warmup skip conditions live on NPUModelRunner.

    Moving them here keeps the pre-capture call site from reaching into the
    runner's private ``_finegrained_tp_requires_graph`` flag.
    """
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = object.__new__(NPUModelRunner)
    cases = (
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (True, True, False),
    )
    for lmhead_tp, finegrained_graph, expected in cases:
        runner._finegrained_tp_requires_graph = finegrained_graph
        with patch(
            "vllm_ascend.worker.v2.model_runner.lmhead_tp_enable",
            return_value=lmhead_tp,
        ):
            assert runner.supports_v2_triton_warmup() is expected, (
                f"lmhead_tp={lmhead_tp} finegrained_graph={finegrained_graph}"
            )
