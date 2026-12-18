# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regressions for replicated DSpark DP capacity and PCP proposal consistency."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

import vllm_ascend.worker.v2.pcp_manager as pcp_module
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as module
from vllm_ascend.attention import dsa_v41, dsa_v41_flashmla
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.model_states.default import AscendModelState


@pytest.mark.parametrize("embedding_tp,lmhead_tp", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("skip_drafts", [False, True, None])
@pytest.mark.parametrize("is_profile,sync_present", [(False, True), (True, True), (False, False)])
def test_dspark_vocab_tp_agrees_on_query_pass(
    monkeypatch, embedding_tp, lmhead_tp, skip_drafts, is_profile, sync_present
):
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.draft_logits = None
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(4, dtype=torch.int64))
    spec.max_num_tokens = 4
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.zeros(1, dtype=np.bool_))
    # A missing field is the supported release lane's pre-skip_drafts state.
    sync = SimpleNamespace(num_reqs=1)
    if skip_drafts is not None:
        sync.skip_drafts = skip_drafts
    monkeypatch.setattr(module, "embedding_tp_enable", lambda: embedding_tp)
    monkeypatch.setattr(module, "lmhead_tp_enable", lambda: lmhead_tp)
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(module, "build_attn_metadata_factory", lambda *a, **k: nullcontext())
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    query_passes = []
    forwarded_k = []

    def parent(self, *args, **kwargs):
        # Upstream only skips the query branch for exactly K=0.
        forwarded_k.append(kwargs["num_speculative_tokens"])
        query_passes.append(kwargs["num_speculative_tokens"] != 0)
        return torch.zeros(1, 3, dtype=torch.int64)

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    applies = (embedding_tp or lmhead_tp) and sync_present and not is_profile
    # Exercise active K0, active K3, and idle arguments against the shared
    # decision, including when it overrides a caller's local default.
    peers = [(0, False), (3, False), (None, True)]
    for local_k, dummy in peers:
        spec.propose(
            batch,
            {},
            {},
            torch.empty(0),
            None,
            *[torch.empty(0) for _ in range(6)],
            dp_sync_state=sync if sync_present else None,
            dummy_run=dummy,
            is_profile=is_profile,
            num_speculative_tokens=local_k,
        )
    expected_k: list[int | None] = ([0, 0, 0] if skip_drafts is True else [None, 3, None]) if applies else [0, 3, None]
    assert forwarded_k == expected_k
    assert query_passes == [k != 0 for k in expected_k]


@pytest.mark.parametrize("lockstep_without_dp_sync", [False, True])
@pytest.mark.parametrize("is_profile", [False, True])
def test_dspark_lockstep_without_dp_sync_normalizes_num_spec_tokens(monkeypatch, lockstep_without_dp_sync, is_profile):
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.draft_logits = None
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(4, dtype=torch.int64))
    spec.max_num_tokens = 4
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.zeros(1, dtype=np.bool_))
    monkeypatch.setattr(module, "embedding_tp_enable", lambda: False)
    monkeypatch.setattr(module, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(
        module,
        "can_force_lockstep_draft_without_dp_sync",
        lambda cfg: lockstep_without_dp_sync,
    )
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(module, "build_attn_metadata_factory", lambda *a, **k: nullcontext())
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    forwarded_k = []

    def parent(self, *args, **kwargs):
        forwarded_k.append(kwargs["num_speculative_tokens"])
        return torch.zeros(1, 3, dtype=torch.int64)

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    peers = [(0, False), (1, False), (3, False), (None, True)]
    for local_k, dummy in peers:
        spec.propose(
            batch,
            {},
            {},
            torch.empty(0),
            None,
            *[torch.empty(0) for _ in range(6)],
            dp_sync_state=None,
            dummy_run=dummy,
            is_profile=is_profile,
            num_speculative_tokens=local_k,
        )
    expected_k: list[int | None] = (
        [None, None, None, None] if (lockstep_without_dp_sync and not is_profile) else [0, 1, 3, None]
    )
    assert forwarded_k == expected_k


@pytest.mark.parametrize("runner_skip_dp_sync", [True, False])
def test_dspark_dcp_mismatch_uses_runner_skip_dp_sync_over_local_skip_drafts(monkeypatch, runner_skip_dp_sync):
    """When LMHead TP is enabled with target DCP > 1 and draft DCP == 1, the
    runner can skip DP voting (requires_lmhead_dp_sync(target) is False) while
    draft-config evaluation would see requires_lmhead_dp_sync(draft) as True.
    Propose must follow the runner's actual skip_dp_metadata_sync decision so
    ranks with disagreeing local skip_drafts flags stay in EP lockstep."""
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.draft_logits = None
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(4, dtype=torch.int64))
    spec.max_num_tokens = 4
    # Draft config has DCP=1 while target runner had DCP>1.
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=64,
            enable_expert_parallel=True,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(),
            uses_dynamic_speculative_decoding=lambda: False,
        ),
    )
    spec._skip_dp_metadata_sync = runner_skip_dp_sync
    batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.zeros(1, dtype=np.bool_))
    monkeypatch.setattr(module, "embedding_tp_enable", lambda: False)
    monkeypatch.setattr(module, "lmhead_tp_enable", lambda: True)
    # Re-evaluating on draft DCP=1 would wrongly say False because of LMHead TP.
    monkeypatch.setattr(module, "can_force_lockstep_draft_without_dp_sync", lambda cfg: False)
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(module, "build_attn_metadata_factory", lambda *a, **k: nullcontext())
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    forwarded_k: list[int | None] = []

    def parent(self, *args, **kwargs):
        forwarded_k.append(kwargs["num_speculative_tokens"])
        return torch.zeros(1, 3, dtype=torch.int64)

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)

    # Ranks disagree on local skip_drafts when DP sync was skipped; when DP sync
    # was performed, all ranks share the agreed skip_drafts=True decision.
    rank_inputs = (
        [
            (0, False, SimpleNamespace(num_reqs=1, skip_drafts=True)),
            (3, False, SimpleNamespace(num_reqs=1, skip_drafts=False)),
            (None, True, SimpleNamespace(num_reqs=1, skip_drafts=True)),
        ]
        if runner_skip_dp_sync
        else [
            (0, False, SimpleNamespace(num_reqs=1, skip_drafts=True)),
            (3, False, SimpleNamespace(num_reqs=1, skip_drafts=True)),
            (None, True, SimpleNamespace(num_reqs=1, skip_drafts=True)),
        ]
    )
    for local_k, dummy, sync in rank_inputs:
        spec.propose(
            batch,
            {},
            {},
            torch.empty(0),
            None,
            *[torch.empty(0) for _ in range(6)],
            dp_sync_state=sync,
            dummy_run=dummy,
            is_profile=False,
            num_speculative_tokens=local_k,
        )
    expected_k: list[int | None] = [None, None, None] if runner_skip_dp_sync else [0, 0, 0]
    assert forwarded_k == expected_k


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("is_profile", [False, True])
def test_dspark_global_requests_do_not_reuse_local_pcp_dp_capacity(monkeypatch, pcp_enabled, is_profile):
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = object.__new__(pcp_module.AscendPCPManager) if pcp_enabled else None
    spec.draft_logits = None
    spec.enable_adaptive_verification = False
    spec.use_dcp = False
    spec.attn_architecture = "MLA"
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(64, dtype=torch.int64))
    spec.max_num_tokens = 64
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    # A target batch can have four PCP-local requests while the replicated
    # DSpark drafter consumes the restored 32-request batch.
    draft_reqs = 32 if pcp_enabled else 4
    batch = SimpleNamespace(
        num_reqs=draft_reqs,
        idx_mapping=torch.arange(draft_reqs),
        is_prefilling_np=np.zeros(draft_reqs, dtype=np.bool_),
    )
    sync_kwargs = {"max_query_len": None}
    target_sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([20, 20]), uniform_token_count=5, eager=False, num_reqs=4, **sync_kwargs
    )
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", lambda: nullcontext())
    monkeypatch.setattr(module, "build_attn_metadata_factory", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.pcp_manager.get_pcp_group", lambda: SimpleNamespace(broadcast=lambda tensor, src: tensor)
    )
    seen = []

    def parent(self, *args, **kwargs):
        sync = args[11]
        seen.append(sync)
        if sync is not None:
            # Use the real upstream request-capacity check, rather than
            # duplicating its assertion in this probe.
            DraftModelSpeculator._build_uniform_batch_dp_sync(self, sync, batch.num_reqs, 5)
        return torch.empty(batch.num_reqs, 5, dtype=torch.int64)

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    spec.propose(
        batch,
        {},
        {},
        torch.empty(0),
        None,
        *[torch.empty(0) for _ in range(6)],
        dp_sync_state=target_sync,
        is_profile=is_profile,
    )
    assert seen[0] is (None if pcp_enabled else target_sync)


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("dummy_run", [False, True])
@pytest.mark.parametrize("logits_kind", ["none", "cache"])
def test_dspark_syncs_finished_proposals_once_across_runner_versions(monkeypatch, pcp_enabled, dummy_run, logits_kind):
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = object.__new__(pcp_module.AscendPCPManager) if pcp_enabled else None
    spec.enable_adaptive_verification = False
    spec.use_dcp = False
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(4, dtype=torch.int64))
    spec.max_num_tokens = 4
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    logits_buffer = torch.arange(24, dtype=torch.float32).reshape(6, 2, 2) if logits_kind != "none" else None
    spec.draft_logits = SimpleNamespace(values=logits_buffer) if logits_kind == "cache" else logits_buffer
    original_logits = logits_buffer.clone() if logits_buffer is not None else None
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([4, 1]), is_prefilling_np=np.zeros(2, dtype=np.bool_))
    token_buffer = torch.tensor([[9, 8], [7, 6], [5, 4]])
    local_tokens = token_buffer[:2]
    assert local_tokens.is_contiguous()
    shared_tokens = torch.tensor([[1, 2], [3, 4]])
    shared_logits = torch.full((2, 2, 2), 0.5)
    calls = []
    drafted = False

    def parent(self, *args, **kwargs):
        nonlocal drafted
        drafted = True
        return local_tokens

    def broadcast(tensor, src):
        assert drafted  # Synchronize completed proposals, not backbone hidden states.
        assert src == 0
        assert tensor.is_contiguous()
        calls.append(tensor)
        tensor.copy_(shared_tokens if len(calls) == 1 else shared_logits)
        return tensor

    sync_method = pcp_module.AscendPCPManager.sync_drafts
    assert "sync_drafts" not in pcp_module.AscendPCPManager.__dict__
    assert sync_method is pcp_module.PCPManager.sync_drafts
    monkeypatch.setitem(sync_method.__globals__, "get_pcp_group", lambda: SimpleNamespace(broadcast=broadcast))
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", lambda: nullcontext())
    monkeypatch.setattr(module, "build_attn_metadata_factory", lambda *a, **k: nullcontext())
    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    result = spec.propose(batch, {}, {}, torch.empty(0), None, *[torch.empty(0) for _ in range(6)], dummy_run=dummy_run)

    broadcasts = 1 + int(logits_buffer is not None)
    assert len(calls) == 0
    if pcp_enabled and not dummy_run:
        # The upstream runner invokes the inherited method after propose returns.
        assert spec.pcp_manager.sync_drafts(result, batch.idx_mapping, spec.draft_logits) is None
    needs_sync = pcp_enabled and not dummy_run
    assert len(calls) == (broadcasts if needs_sync else 0)
    assert result is local_tokens
    assert result.is_contiguous()
    if needs_sync:
        assert calls[0] is local_tokens
    torch.testing.assert_close(token_buffer[2], torch.tensor([5, 4]))
    torch.testing.assert_close(result, shared_tokens if needs_sync else torch.tensor([[9, 8], [7, 6]]))
    if logits_buffer is not None:
        if needs_sync:
            original_logits[batch.idx_mapping] = shared_logits
        # Noncontiguous request slots must be written back; unrelated slots stay intact.
        torch.testing.assert_close(logits_buffer, original_logits)


@pytest.mark.parametrize("has_base_metadata", [False, True])
@pytest.mark.parametrize("idle_dp", [False, True])
def test_dspark_draft_metadata_preserves_base_and_marks_idle_dp(monkeypatch, has_base_metadata, idle_dp):
    spec = object.__new__(module.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.attn_architecture = "MLA"
    spec.use_flashmla = True
    spec.input_buffers = SimpleNamespace(positions=torch.arange(2))
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    spec.model_state = object.__new__(AscendModelState)
    spec.model_state.is_runtime_idle_dp_run = idle_dp
    monkeypatch.setattr(module.AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(module, "lmhead_tp_enable", lambda: True)
    sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([0, 8]), uniform_token_count=None, eager=True, num_reqs=1, max_query_len=None
    )

    swa = SimpleNamespace(num_actual_tokens=2, num_prefills=0, num_decodes=1, is_runtime_idle_dp=False)
    builder = object.__new__(dsa_v41.AscendDSAV41MetadataBuilder)
    monkeypatch.setattr(builder, "build_req_metadata", Mock(return_value=swa))
    base_metadata = (
        SimpleNamespace(
            get_extra_common_attn_kwargs=Mock(return_value={"base_common": True}),
            get_extra_attn_kwargs=Mock(return_value={"base_layer": True}),
        )
        if has_base_metadata
        else None
    )

    def build_draft_metadata(*, model_specific_attn_metadata=None, **kwargs):
        common = SimpleNamespace(num_reqs=1, seq_lens=torch.tensor([2]), slot_mapping=torch.full((2,), -1))
        if not idle_dp:
            assert model_specific_attn_metadata is base_metadata
        if model_specific_attn_metadata is None:
            assert not idle_dp
            extra = {}
        else:
            common_extra = model_specific_attn_metadata.get_extra_common_attn_kwargs(0, 1)
            assert common_extra == ({"base_common": True} if has_base_metadata else {})
            extra = model_specific_attn_metadata.get_extra_attn_kwargs(builder, 1)
        assert extra.get("base_layer", False) == has_base_metadata
        metadata = builder.build(0, common, common_v41_batch_metadata={"batch": None, "request_counts": {}}, **extra)
        return {"draft": metadata}

    monkeypatch.setattr(attn_utils, "build_attn_metadata", build_draft_metadata)
    monkeypatch.setattr(
        DSparkSpeculator,
        "_build_attn_metadata",
        lambda self, **kwargs: attn_utils._BUILD_ATTN_METADATA_MODULE.build_attn_metadata(
            model_specific_attn_metadata=base_metadata
        ),
    )

    def parent(self, *args, **kwargs):
        # A busy peer still needs the draft query pass and its synchronized inputs.
        assert args[11] is sync
        assert kwargs["num_speculative_tokens"] is None
        return self._build_attn_metadata(
            num_reqs=1,
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=2, num_reqs=1),
            query_start_loc_np=np.array([0, 2], dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.tensor([2], dtype=torch.int32),
            step=2,
        )

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    metadata = spec.propose(
        SimpleNamespace(num_reqs=1),
        {},
        {},
        torch.empty(0),
        None,
        *[torch.empty(0) for _ in range(6)],
        dp_sync_state=sync,
        dummy_run=True,
        num_speculative_tokens=0,
    )
    assert metadata["draft"].is_runtime_idle_dp is idle_dp
    if not idle_dp:
        return

    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    impl._get_layer_metadata = Mock(return_value=SimpleNamespace(swa=metadata["draft"]))
    impl._prepare_inputs_and_caches = Mock(return_value=(None, None))
    impl._select_sparse_indices = Mock()
    impl._decode = Mock()
    monkeypatch.setattr(
        dsa_v41_flashmla,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata, cudagraph_runtime_mode=CUDAGraphMode.NONE),
    )
    monkeypatch.setattr(dsa_v41_flashmla, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(dsa_v41_flashmla, "maybe_save_kv_layer_to_connector", Mock())
    attn = SimpleNamespace(
        v41_layer_name="draft",
        is_native_flashmla_draft=True,
        dsa_attn=SimpleNamespace(
            dsa_attn=SimpleNamespace(impl=SimpleNamespace(wo_a=None)), swa_cache_layer=SimpleNamespace(kv_cache=None)
        ),
    )
    output = impl.forward(attn, None, torch.ones(2, 8))

    impl._prepare_inputs_and_caches.assert_called_once()
    impl._select_sparse_indices.assert_not_called()
    impl._decode.assert_not_called()
    assert torch.count_nonzero(output) == 0
