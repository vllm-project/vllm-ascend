# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Key regressions for the initialization-time CPU length policy."""

import sys
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.qwen4_exp import cpu_length_sync as policy


@pytest.fixture
def runner():
    try:
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAMetadataBuilder
        from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
    except ModuleNotFoundError as exc:
        if exc.name == "vllm.models.qwen4_exp" or (exc.name or "").startswith("vllm.models.qwen4_exp."):
            pytest.skip("This vLLM version does not provide Qwen4Exp.")
        raise

    group = NS(
        backend=AscendQSABackend,
        get_metadata_builder=lambda _: object.__new__(AscendQSAMetadataBuilder),
    )
    draft = object.__new__(AscendMTPSpeculator)
    draft.attn_groups = [[group]]
    draft.attn_architecture, draft.attn_backend = "QSA", AscendQSABackend
    return NS(
        model_state=object.__new__(AscendQwen4ExpModelState),
        model_config=NS(architecture="Qwen4ExpForCausalLM"),
        ascend_config=NS(sparse_kv_offload_config=NS(enabled=False)),
        parallel_config=NS(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        speculator=draft,
        attn_groups=[[group]],
        num_computed_tokens_stream=NS(synchronize=Mock()),
        supports_mm_inputs=False,
    )


def test_incomplete_runtime_keeps_exact_lengths():
    for runtime in (NS(), NS(ascend_config=NS())):
        assert policy.can_skip_qwen_cpu_length_sync(runtime) is False


def test_ple_context_uses_each_pcp_segment_start(runner):
    state = runner.model_state
    state.ngram_context = torch.empty((3, 2), dtype=torch.int32)
    state.ngram_context_offsets = torch.tensor([-2, -1])
    state.ngram_eos_token_id = 99
    batch = NS(
        pcp=object(),
        num_reqs=2,
        num_reqs_after_padding=3,
        seq_lens=torch.tensor([2, 8]),
        query_start_loc=torch.tensor([0, 2, 4]),
        idx_mapping=torch.tensor([0, 0]),
    )
    req_states = NS(all_token_ids=NS(gpu=torch.arange(10, 18, dtype=torch.int32).view(1, -1)))

    context = state._prepare_ngram_context(batch, req_states)

    torch.testing.assert_close(context, torch.tensor([[99, 99], [14, 15], [99, 99]], dtype=torch.int32))


def test_supported_model_enables_policy_by_default(runner):
    runner.model_state.initialize_spec_cpu_length_sync(runner)
    assert runner.model_state.can_skip_spec_cpu_length_sync() is True


def test_hisparse_device_lengths_only_for_target(runner):
    from vllm_ascend.models.qwen4_exp.hisparse import AscendQSAHiSparseBackend, AscendQSAHiSparseMetadataBuilder

    group = NS(
        backend=AscendQSAHiSparseBackend,
        get_metadata_builder=lambda _: object.__new__(AscendQSAHiSparseMetadataBuilder),
    )
    runner.attn_groups = [[group]]
    assert policy.can_skip_qwen_cpu_length_sync(runner)
    runner.speculator.attn_groups.append([group])
    assert not policy.can_skip_qwen_cpu_length_sync(runner)


def test_hisparse_target_with_dense_mtp_layout_backend(runner):
    from vllm_ascend.models.qwen4_exp import hisparse, qsa

    def group(backend):
        return NS(backend=backend, get_metadata_builder=lambda _: object.__new__(backend.get_builder_cls()))

    target = group(hisparse.AscendQSAHiSparseBackend)
    draft = group(qsa.AscendQSAHiSparseDraftBackend)
    indexer = group(qsa.AscendQSAIndexerBackend)
    runner.attn_groups = [[target, indexer, draft]]
    runner.speculator.attn_groups = [[draft]]
    runner.speculator.attn_backend = draft.backend
    assert policy.can_skip_qwen_cpu_length_sync(runner)

    runner.attn_groups = [[draft, indexer]]
    assert not policy.can_skip_qwen_cpu_length_sync(runner)
    runner.attn_groups = [[target, indexer]]
    draft.get_metadata_builder = target.get_metadata_builder
    assert not policy.can_skip_qwen_cpu_length_sync(runner)


def test_upstream_qsa_builder_remains_supported(runner):
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAMetadataBuilder

    group = runner.attn_groups[0][0]
    group.get_metadata_builder = lambda _: object.__new__(Qwen4ExpQSAMetadataBuilder)
    assert policy.can_skip_qwen_cpu_length_sync(runner) is True


@pytest.mark.parametrize(
    ("architecture", "multimodal"),
    [
        ("Qwen4ExpForCausalLM", False),
        ("Qwen4ExpForConditionalGeneration", True),
        ("Qwen4MoeForConditionalGeneration", True),
    ],
)
def test_text_and_ordinary_multimodal_use_device_lengths(runner, architecture, multimodal):
    runner.model_config.architecture = architecture
    if multimodal:
        runner.supports_mm_inputs = True
        runner.model_state.encoder_runner = NS(is_realtime=False)
    assert policy.can_skip_qwen_cpu_length_sync(runner) is True


@pytest.mark.parametrize(
    "unsupported",
    [
        "model",
        "architecture",
        "speculator",
        "target",
        "draft",
        "realtime",
        "dcp",
        "pcp",
        "offload",
        "empty_target",
        "empty_draft",
    ],
)
def test_unsupported_consumers_keep_exact_lengths(runner, unsupported):
    if unsupported == "model":
        runner.model_state = NS()
    elif unsupported == "architecture":
        runner.model_config.architecture = "LlamaForCausalLM"
    elif unsupported == "speculator":
        runner.speculator = NS()
    elif unsupported == "realtime":
        runner.supports_mm_inputs = True
        runner.model_state.encoder_runner = NS(is_realtime=True)
    elif unsupported == "dcp":
        runner.parallel_config.decode_context_parallel_size = 2
    elif unsupported == "pcp":
        runner.parallel_config.prefill_context_parallel_size = 2
    elif unsupported == "offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif unsupported in ("empty_target", "empty_draft"):
        owner = runner if unsupported == "empty_target" else runner.speculator
        owner.attn_groups = []
    else:
        owner = runner if unsupported == "target" else runner.speculator
        owner.attn_groups = [[NS(backend=runner.attn_groups[0][0].backend, get_metadata_builder=lambda _: object())]]
    assert policy.can_skip_qwen_cpu_length_sync(runner) is False


@pytest.mark.parametrize("eligible", [False, True])
def test_policy_is_frozen_until_reinitialization(runner, monkeypatch, eligible):
    state = runner.model_state
    runner.ascend_config.sparse_kv_offload_config.enabled = not eligible
    state.initialize_spec_cpu_length_sync(runner)
    assert state.can_skip_spec_cpu_length_sync() is eligible
    runner.ascend_config.sparse_kv_offload_config.enabled = eligible
    with monkeypatch.context() as patch:
        patch.setattr(policy, "can_skip_qwen_cpu_length_sync", Mock(side_effect=AssertionError("per-step check")))
        assert state.can_skip_spec_cpu_length_sync() is eligible
    state.initialize_spec_cpu_length_sync(runner)
    assert state.can_skip_spec_cpu_length_sync() is not eligible


def test_pending_snapshot_is_drained_before_enabling(runner):
    state = runner.model_state
    assert state.can_skip_spec_cpu_length_sync() is False

    def synchronize():
        assert state.can_skip_spec_cpu_length_sync() is False

    runner.num_computed_tokens_stream.synchronize.side_effect = synchronize
    state.initialize_spec_cpu_length_sync(runner)
    runner.num_computed_tokens_stream.synchronize.assert_called_once_with()
    assert state.can_skip_spec_cpu_length_sync() is True
    runner.ascend_config.sparse_kv_offload_config.enabled = True
    runner.num_computed_tokens_stream.synchronize.reset_mock()
    state.initialize_spec_cpu_length_sync(runner)
    runner.num_computed_tokens_stream.synchronize.assert_not_called()
    assert state.can_skip_spec_cpu_length_sync() is False


@pytest.mark.parametrize("stream", [None, NS(synchronize=None)])
def test_missing_snapshot_stream_keeps_exact_lengths(runner, stream):
    runner.num_computed_tokens_stream = stream
    runner.model_state.initialize_spec_cpu_length_sync(runner)
    assert runner.model_state.can_skip_spec_cpu_length_sync() is False


def test_failed_snapshot_drain_keeps_policy_disabled(runner):
    runner.num_computed_tokens_stream.synchronize.side_effect = RuntimeError("D2H failed")
    with pytest.raises(RuntimeError, match="D2H failed"):
        runner.model_state.initialize_spec_cpu_length_sync(runner)
    assert runner.model_state.can_skip_spec_cpu_length_sync() is False


@pytest.fixture(params=["fa_v1", "flash_attention_v3"])
def dflash_backend(request):
    # Use the real backend and builder without requiring the optional FA3 kernels.
    with patch.dict(sys.modules, {"flash_attn_npu_3": Mock()}):
        yield import_module(f"vllm_ascend.attention.{request.param}").AscendFlashAttentionBackend


def test_dflash2_requires_device_length_draft_and_supported_target(runner, dflash_backend):
    from vllm_ascend.attention import fa_v1
    from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

    # Both inventories may contain the same backend with independent builders.
    def flash_group(backend=dflash_backend):
        return NS(backend=backend, get_metadata_builder=lambda _: object.__new__(backend.get_builder_cls()))

    runner_group = flash_group()
    runner.attn_groups.append([runner_group])
    assert not policy.can_skip_qwen_cpu_length_sync(runner)  # MTP must not inherit the DFlash2 allowance.

    draft = object.__new__(AscendDFlash2Speculator)
    draft_group = flash_group()
    draft.attn_groups = [[draft_group]]
    runner.speculator = draft
    runner.vllm_config = NS(kv_transfer_config=None)
    runner.model_state.initialize_spec_cpu_length_sync(runner)
    assert runner.model_state.can_skip_spec_cpu_length_sync() is True

    # A valid QSA builder is still wrong for a FlashAttention backend.
    qsa_group = runner.attn_groups[0][0]
    for group in (runner_group, draft_group):
        with patch.object(group, "get_metadata_builder", qsa_group.get_metadata_builder):
            assert not policy.can_skip_qwen_cpu_length_sync(runner)
        with patch.object(group, "backend", object()):
            assert not policy.can_skip_qwen_cpu_length_sync(runner)

    runner.vllm_config.kv_transfer_config = object()
    assert not policy.can_skip_qwen_cpu_length_sync(runner)
    runner.vllm_config.kv_transfer_config = None
    draft.attn_groups = []
    assert not policy.can_skip_qwen_cpu_length_sync(runner)

    if dflash_backend is not fa_v1.AscendFlashAttentionBackend:
        draft.attn_groups = [[draft_group, flash_group(fa_v1.AscendFlashAttentionBackend)]]
        assert not policy.can_skip_qwen_cpu_length_sync(runner)
    draft.attn_groups = [[draft_group, qsa_group]]
    assert not policy.can_skip_qwen_cpu_length_sync(runner)
    draft.attn_groups = [[draft_group]]
    runner.attn_groups = [[runner_group]]
    assert not policy.can_skip_qwen_cpu_length_sync(runner)


@pytest.mark.parametrize("consumer", ["gdn", "ple"])
def test_recovery_only_skips_cpu_lengths_for_audited_builders(runner, consumer):
    from vllm_ascend.attention.gdn_recoverssm_metadata import (
        AscendGDNRecoverSSMAttentionBackend,
        AscendGDNRecoverSSMMetadataBuilder,
    )
    from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLEMetadataBuilder

    backend, builder = {
        "gdn": (AscendGDNRecoverSSMAttentionBackend, AscendGDNRecoverSSMMetadataBuilder),
        "ple": (AscendPLEBackend, AscendPLEMetadataBuilder),
    }[consumer]
    group = NS(backend=backend, get_metadata_builder=lambda _: object.__new__(builder))
    runner.attn_groups[0].append(group)
    runner.cache_config = NS(use_replayssm=False)
    assert not policy.can_skip_qwen_cpu_length_sync(runner)
    runner.cache_config.use_replayssm = True
    assert policy.can_skip_qwen_cpu_length_sync(runner)
    group.get_metadata_builder = lambda _: object.__new__(type("Unaudited", (builder,), {}))
    assert not policy.can_skip_qwen_cpu_length_sync(runner)


def test_missing_optional_upstream_qsa_modules_keep_ascend_builders_enabled(runner, monkeypatch):
    import importlib

    missing = {
        "vllm.models.qwen4_exp.common.qsa_indexer",
        "vllm.models.qwen4_exp.amd.qsa",
    }
    for name in missing:
        monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name in missing:
            raise ModuleNotFoundError(name, name=name)
        return real_import(name, package)

    monkeypatch.setattr(policy.importlib, "import_module", fake_import)
    assert policy.can_skip_qwen_cpu_length_sync(runner) is True

    # Unknown builders must still be rejected when optional upstream entries are absent.
    group = runner.attn_groups[0][0]
    group.get_metadata_builder = lambda _: object()
    assert policy.can_skip_qwen_cpu_length_sync(runner) is False
