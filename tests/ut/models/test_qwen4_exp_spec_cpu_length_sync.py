# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Key regressions for the initialization-time CPU length policy."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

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


def test_upstream_qsa_builder_remains_supported(runner):
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAMetadataBuilder

    group = runner.attn_groups[0][0]
    group.get_metadata_builder = lambda _: object.__new__(Qwen4ExpQSAMetadataBuilder)
    assert policy.can_skip_qwen_cpu_length_sync(runner) is True


@pytest.mark.parametrize("multimodal", [False, True])
def test_text_and_ordinary_multimodal_use_device_lengths(runner, multimodal):
    if multimodal:
        runner.model_config.architecture = "Qwen4ExpForConditionalGeneration"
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


def _make_dflash_backend(module_name: str, cls_name: str):
    class _Backend:
        @classmethod
        def full_cls_name(cls) -> tuple[str, str]:
            return (module_name, cls_name)

    return _Backend


@pytest.mark.parametrize("spec_kind", ["dflash", "dflash2"])
@pytest.mark.parametrize(
    "draft_backend_id",
    [
        ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"),
        ("vllm_ascend.attention.fa_v1", "AscendFlashAttentionBackend"),
    ],
)
def test_dflash_device_tiling_draft_enables_policy(runner, spec_kind, draft_backend_id):
    from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
    from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

    spec_cls = AscendDFlash2Speculator if spec_kind == "dflash2" else AscendDFlashSpeculator
    draft_backend = _make_dflash_backend(*draft_backend_id)
    draft_names = {"model.draft.layers.0.self_attn.attn", "model.draft.layers.1.self_attn.attn"}
    draft_group = NS(
        backend=draft_backend,
        layer_names=sorted(draft_names),
        get_metadata_builder=lambda _: object(),
    )
    draft = object.__new__(spec_cls)
    draft.attn_groups = [[draft_group]]
    draft.draft_attn_layer_names = draft_names
    runner.speculator = draft
    runner.attn_groups = [runner.attn_groups[0], [draft_group]]

    runner.model_state.initialize_spec_cpu_length_sync(runner)
    assert runner.model_state.can_skip_spec_cpu_length_sync() is True


@pytest.mark.parametrize("fault", ["fia_draft", "mixed_draft_group", "sparse_offload", "dcp", "pcp", "lilicorr"])
def test_dflash_unsupported_guards_keep_exact_lengths(runner, fault):
    from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
    from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

    fa3_backend = _make_dflash_backend("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")
    fia_backend = _make_dflash_backend("vllm_ascend.attention.attention_v1", "AscendAttentionBackend")
    draft_names = {"model.draft.layers.0.self_attn.attn"}
    draft_group = NS(
        backend=fia_backend if fault == "fia_draft" else fa3_backend,
        layer_names=(
            ["model.draft.layers.0.self_attn.attn", "model.layers.3.self_attn.attn"]
            if fault == "mixed_draft_group"
            else sorted(draft_names)
        ),
        get_metadata_builder=lambda _: object(),
    )
    draft = object.__new__(AscendLiLiCorrSpeculator if fault == "lilicorr" else AscendDFlash2Speculator)
    draft.attn_groups = [[draft_group]]
    draft.draft_attn_layer_names = draft_names
    runner.speculator = draft
    runner.attn_groups = [runner.attn_groups[0], [draft_group]]
    if fault == "sparse_offload":
        runner.ascend_config.sparse_kv_offload_config.enabled = True
    elif fault == "dcp":
        runner.parallel_config.decode_context_parallel_size = 2
    elif fault == "pcp":
        runner.parallel_config.prefill_context_parallel_size = 2

    assert policy.can_skip_qwen_cpu_length_sync(runner) is False
