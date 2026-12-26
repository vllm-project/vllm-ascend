# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.flashmla import FlashMLAMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.models.kimi_k3.model_state import AscendKimiModelState
from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.fixture
def runner():
    state = object.__new__(AscendKimiModelState)
    state.recoverssm = object.__new__(RecoverSSMState)
    state.device_metadata = None
    draft = SimpleNamespace(
        use_a3_mla_sink=True,
        attn_architecture="MLA",
        draft_attn_layer_names={"draft"},
        use_flashmla=False,
        attn_backends={"draft": object},
    )
    target = SimpleNamespace(
        layer_names=["target"], metadata_builders=[object.__new__(AscendKimiKDARecoverSSMMetadataBuilder)]
    )
    draft_group = SimpleNamespace(layer_names=["draft"], metadata_builders=[object()])
    runner = SimpleNamespace(
        model_state=state,
        speculator=draft,
        attn_groups=[[target, draft_group]],
        sync_spec_pp_cpu_counts=False,
        num_computed_tokens_stream=Mock(),
        model_config=SimpleNamespace(
            architecture="KimiK31ForConditionalGeneration", hf_config=SimpleNamespace(model_type="kimi_k31")
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=8
        ),
        ascend_config=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(architectures=["K3DSparkModel"]),
            enable_adaptive_verification=False,
        ),
    )
    runner._can_skip_spec_cpu_length_sync = lambda: NPUModelRunner._can_skip_spec_cpu_length_sync(runner)
    runner._sync_num_computed_tokens = lambda: NPUModelRunner._sync_num_computed_tokens(runner)
    return runner


def use_gqa_draft(runner):
    runner.speculative_config.draft_model_config.architectures = ["Qwen3DSparkModel"]
    runner.speculator.use_a3_mla_sink = False
    runner.speculator.use_dcp = False
    runner.speculator.attn_backends = {"draft": AscendFlashAttentionBackend}
    runner.model_state.device_metadata = object()


def use_k3_dcp_target(runner):
    runner.model_config.architecture = "KimiK3ForConditionalGeneration"
    runner.model_config.hf_config.model_type = "kimi_k3"
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    mla = object.__new__(AscendMlaDCPMetadataBuilder)
    mla.use_a3_mla_sink = True
    mla.flashmla_state = object.__new__(FlashMLAMetadataBuilder)
    name = f"mla_{len(runner.attn_groups[0])}"
    runner.attn_groups[0].append(SimpleNamespace(layer_names=[name], metadata_builders=[mla]))
    return mla


@pytest.mark.parametrize("use_a3,has_state", [(True, True), (False, True), (True, False), (False, False)])
def test_mla_dcp_device_lengths_require_active_a3(use_a3, has_state):
    builder = object.__new__(AscendMlaDCPMetadataBuilder)
    builder.use_a3_mla_sink = use_a3
    builder.flashmla_state = object.__new__(FlashMLAMetadataBuilder) if has_state else None
    assert builder.supports_device_lengths is (use_a3 and has_state)


@pytest.mark.parametrize("draft,recover", [("mla", False), ("mla", True), ("gqa", True), ("k3", False), ("k3", True)])
@pytest.mark.parametrize("dcp", [1, 8])
@pytest.mark.parametrize("supported", [True, False])
def test_copy_and_wait_after_rejection(runner, monkeypatch, draft, recover, dcp, supported):
    runner.parallel_config.decode_context_parallel_size = dcp
    if draft == "gqa":
        use_gqa_draft(runner)
        if not supported:
            runner.speculator.attn_backends["fallback"] = object
    else:
        if not recover:
            runner.model_state.recoverssm = None
            runner.attn_groups[0][0].metadata_builders = [object.__new__(KimiKDAHostMetadataBuilder)]
        if draft == "k3":
            use_k3_dcp_target(runner)
            runner.speculator.use_a3_mla_sink = supported
            supported = supported and dcp > 1
        else:
            sfa = AscendSFAMetadataBuilder if dcp == 1 else AscendSFADCPMetadataBuilder
            runner.attn_groups[0][0].metadata_builders.append(object.__new__(sfa))
            runner.speculator.use_a3_mla_sink = supported
    runner.use_fia = True
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert runner.use_fia is not (draft == "k3" and supported)
    assert runner._can_skip_spec_cpu_length_sync() is supported
    assert runner.num_computed_tokens_stream.synchronize.call_count == int(supported)
    runner.num_computed_tokens_event = Mock()
    runner.req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([98, 195])),
        num_computed_tokens_np=np.array([100, 200], dtype=np.int32),
        req_id_to_index={"a": 0, "b": 1},
    )
    runner.num_computed_tokens_cpu = torch.full((2,), -1)
    seq_lens_cpu = torch.zeros(2, dtype=torch.int32)
    runner.input_buffers = SimpleNamespace(seq_lens_cpu=seq_lens_cpu, seq_lens_np=seq_lens_cpu.numpy())
    scheduler = SimpleNamespace(
        num_scheduled_tokens={"a": 4, "b": 4}, scheduled_cached_reqs=SimpleNamespace(req_ids=["b", "a"])
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(stream=lambda _: nullcontext()), raising=False)
    NPUModelRunner._copy_num_computed_tokens_to_cpu(runner)
    batch_req_state = SimpleNamespace(
        req_ids=["b", "a"],
        idx_mapping_np=np.array([1, 0], dtype=np.intp),
        num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
    )
    NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch_req_state)
    assert runner.num_computed_tokens_event.record.call_count == int(not supported)
    assert runner.num_computed_tokens_event.synchronize.call_count == int(not supported)
    assert runner.num_computed_tokens_cpu.tolist() == ([-1, -1] if supported else [98, 195])
    assert runner.input_buffers.seq_lens_cpu.tolist() == ([204, 104] if supported else [199, 102])
    assert runner.req_states.num_computed_tokens.gpu.tolist() == [98, 195]


@pytest.mark.parametrize("change", ["mixed_builders", "empty_builders", "missing_names", "sfa", "k31"])
def test_target_length_policy_keeps_architectures_isolated(runner, change):
    use_k3_dcp_target(runner)
    group = runner.attn_groups[0][-1]
    if change == "mixed_builders":
        fia = object.__new__(AscendMlaDCPMetadataBuilder)
        fia.use_a3_mla_sink = False
        fia.flashmla_state = None
        group.metadata_builders.append(fia)
    elif change == "empty_builders":
        runner.attn_groups[0][0].metadata_builders = []
    elif change == "missing_names":
        runner.attn_groups[0][0].layer_names = []
    elif change == "sfa":
        group.metadata_builders.append(object.__new__(AscendSFADCPMetadataBuilder))
    else:
        runner.model_config.architecture = "KimiK31ForConditionalGeneration"

    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert not runner.model_state.can_skip_spec_cpu_length_sync()


@pytest.mark.parametrize(
    "draft,change",
    [(draft, change) for draft in ("mla", "gqa") for change in ("offload", "adaptive", "pcp", "pp")]
    + [("gqa", change) for change in ("metadata", "uninitialized", "mixed", "fia", "draft_dcp", "draft", "target")]
    + [("mla", change) for change in ("unknown_target", "draft_only", "custom_recover", "a5")]
    + [("k3", change) for change in ("target_fia", "no_state", "no_mla", "unknown_target", "transfer", "draft")],
)
def test_reinitialize_length_policy(runner, draft, change):
    if draft == "k3":
        use_k3_dcp_target(runner)
    if draft == "gqa":
        use_gqa_draft(runner)
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert runner._can_skip_spec_cpu_length_sync()
    if change == "target_fia":
        # A second group falls back even though the first group stays on the sink.
        use_k3_dcp_target(runner).use_a3_mla_sink = False
    elif change == "no_state":
        runner.attn_groups[0][-1].metadata_builders[0].flashmla_state = None
    elif change == "no_mla":
        runner.attn_groups[0].pop()
    elif change == "transfer":
        runner.vllm_config.kv_transfer_config = object()
    elif change == "metadata":
        runner.model_state.device_metadata = None
    elif change == "uninitialized":
        runner.speculator.attn_backends = {}
    elif change == "mixed":
        runner.speculator.attn_backends["fallback"] = object
    elif change == "fia":
        runner.speculator.attn_backends = {"draft": object}
    elif change == "draft_dcp":
        runner.speculator.use_dcp = True
    elif change == "draft":
        runner.speculative_config.draft_model_config.architectures = ["OtherDraft"]
    elif change == "target":
        runner.model_config.architecture = "OtherTarget"
    elif change == "unknown_target":
        runner.attn_groups[0][0].metadata_builders.append(object())
    elif change == "draft_only":
        runner.attn_groups[0].pop(0)
    elif change == "custom_recover":
        runner.model_state.recoverssm = object()
    elif change == "offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif change == "adaptive":
        runner.speculative_config.enable_adaptive_verification = True
    elif change == "pcp":
        runner.parallel_config.prefill_context_parallel_size = 2
    elif change == "pp":
        runner.parallel_config.pipeline_parallel_size = 2
    else:
        runner.speculator.use_a3_mla_sink = False
        runner.speculator.use_flashmla = True
        runner.model_state.device_metadata = object()
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert not runner.model_state.can_skip_spec_cpu_length_sync()
    assert runner._can_skip_spec_cpu_length_sync() is (change == "a5")
    runner.num_computed_tokens_stream.synchronize.assert_called_once()


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("pcp", [1, 2])
def test_k3_parallel_length_consumers(runner, last, pcp):
    runner.parallel_config.pipeline_parallel_size = 2
    runner.parallel_config.prefill_context_parallel_size = pcp
    runner.sync_spec_pp_cpu_counts = True
    runner.is_last_pp_rank = last
    target = use_k3_dcp_target(runner)
    if not last:
        runner.speculator = None
        runner.attn_groups[0].pop(1)
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert runner._can_skip_spec_cpu_length_sync()
    assert not runner.sync_spec_pp_cpu_counts
    target.flashmla_state = None
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert runner.sync_spec_pp_cpu_counts
    assert not runner._can_skip_spec_cpu_length_sync()


def test_k3_last_pipeline_rank_requires_initialized_draft(runner):
    use_k3_dcp_target(runner)
    runner.parallel_config.pipeline_parallel_size = 2
    runner.is_last_pp_rank = True
    runner.speculator = None
    NPUModelRunner.initialize_spec_cpu_length_sync(runner)
    assert runner.sync_spec_pp_cpu_counts
    assert not runner._can_skip_spec_cpu_length_sync()
