# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A5 RecoverSSM contracts and backend binding."""

from contextlib import contextmanager
from functools import lru_cache, partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext, prepare_gdn_recoverssm
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as provider


def _config(tp=8):
    hf = NS(
        model_type="qwen4_exp_text",
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    return NS(
        model_config=NS(architecture="Qwen4ExpForConditionalGeneration", hf_text_config=hf, dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=True,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="bfloat16",
            mamba_cache_mode="align",
            enable_prefix_caching=True,
        ),
        parallel_config=NS(tensor_parallel_size=tp),
        speculative_config=NS(num_speculative_tokens=3),
    )


def _qwen35_config(tp=2, drafts=3):
    config = _config(tp)
    config.model_config.architecture = "Qwen3_5MoeForConditionalGeneration"
    config.model_config.hf_text_config.model_type = "qwen3_5_moe_text"
    config.model_config.hf_text_config.linear_num_value_heads = 32
    config.speculative_config.method = "mtp"
    config.speculative_config.num_speculative_tokens = drafts
    return config


@pytest.mark.parametrize(
    "device_type,has_tilelang",
    [(AscendDeviceType.A5, True), (AscendDeviceType.A5, False), (AscendDeviceType.A2, True)],
)
@pytest.mark.parametrize("drafts,tp,qwen35", [(3, 8, False), (1, 2, True), (2, 2, True), (3, 2, True), (7, 2, True)])
def test_verify_and_commit_share_cache_backend(monkeypatch, device_type, has_tilelang, drafts, tp, qwen35):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(provider, "HAS_TILELANG", has_tilelang)
    cfg = _qwen35_config(tp, drafts) if qwen35 else _config(tp)
    if drafts == 7:
        cfg.speculative_config.method = "dflash"
        cfg.speculative_config.draft_model_config = NS(architectures=["DFlash2DraftModel"])
    hf = cfg.model_config.hf_text_config
    hk, hv = hf.linear_num_key_heads // tp, hf.linear_num_value_heads // tp
    window = drafts + 1
    conv = torch.empty(4, window + 2, (2 * hk + hv) * 128, dtype=torch.bfloat16)
    checkpoint = torch.empty(4, hv, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(4, hv, window, 257)
    layer = NS(
        vllm_config=cfg,
        use_gdn_recoverssm=True,
        num_k_heads=hf.linear_num_key_heads,
        tp_size=tp,
        kv_cache=(conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint, replay),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv, dtype=torch.bfloat16),
    )
    cfg.compilation_config = NS(static_forward_context={"gdn": layer, "ple": NS()})
    cfg.scheduler_config = NS(max_num_seqs=16)
    tilelang, triton = Mock(), Mock()
    resolve = Mock(return_value=tilelang)
    monkeypatch.setattr(provider, "resolve_tilelang_ops", resolve)
    monkeypatch.setattr(provider, "_triton_verify", triton.verify)
    monkeypatch.setattr(provider, "_triton_commit", triton.commit)
    monkeypatch.setattr(provider, "prepare_commit_plan", triton.plan)
    monkeypatch.setattr(provider, "compact_conv_state", triton.compact)
    monkeypatch.setattr(provider, "_tilelang_ops", lru_cache(provider._tilelang_ops.__wrapped__))
    # Main stores the block size on the group, vLLM 0.34 on its spec.
    for group in (NS(block_size=1024), NS(kv_cache_spec=NS(block_size=512))):
        group.layer_names = ["gdn", "ple"]
        prepare_gdn_recoverssm(cfg, NS(kv_cache_groups=[group]))

    packed = torch.empty(1, window, 2 * hk + hv, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((hk, hk, hv), dim=2)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    gates = torch.empty(window, hv, dtype=torch.bfloat16)
    indices, offsets, accepted = (torch.tensor(values, dtype=torch.int32) for values in ([1], [0, window], [2]))
    selected = tilelang if device_type == AscendDeviceType.A5 and has_tilelang else triton
    tilelang.can_use_chunked_verify.return_value = True
    tilelang.verify.return_value = triton.verify.return_value = out
    verify = partial(
        provider.gdn_recoverssm_verify,
        layer.A_log,
        gates,
        gates,
        layer.dt_bias,
        q,
        k,
        v,
        checkpoint_state=checkpoint,
        replay_cache=replay.view_as(replay),
        query_start_loc=offsets,
        state_indices=indices,
        spec_query_len=window,
        out=out,
    )
    assert verify(use_tilelang=provider.uses_tilelang_gdn_recovery(cfg)) is out
    assert selected.verify.call_args.args[4] is q
    assert selected.verify.call_args.kwargs["out"] is out
    context = GDNRecoverSSMCommitContext.create([layer], spec_query_len=window, max_num_reqs=16)
    mapping = torch.tensor([0], dtype=torch.int32)
    context.commit(accepted, indices, offsets, request_indices=mapping, commit_conv=False)
    if selected is tilelang:
        # With CPU tensors, leave both defaults to the operator contract.
        resolve.assert_called_once()
        options = resolve.call_args.args[0]
        assert (options["local_num_k_heads"], options["local_num_v_heads"]) == (hk, hv)
        assert options["spec_query_len"] == window
        assert options["state_dtype"] == "bfloat16"
        assert "max_cube_blocks" not in options and "max_vector_blocks" not in options
        calls = tilelang.register_warmup.call_args_list
        assert [call.kwargs["block_sizes"] for call in calls] == [(1024,), (512,)]
        assert all(call.kwargs["replay_stride"] == replay.stride() for call in calls)
        assert tilelang.commit.call_args.args[0] is tilelang.prepare_commit.return_value
        assert tilelang.commit.call_args.kwargs["mapping"] is mapping
        assert not tilelang.commit.call_args.kwargs["commit_conv"]
        assert not triton.mock_calls
        tilelang.can_use_chunked_verify.return_value = False
        assert verify(use_tilelang=True) is out
        triton.verify.assert_called_once()
        # A fresh operator cache must not leave the context calling stale kernels.
        provider._tilelang_ops.cache_clear()
        replacement = Mock()
        resolve.return_value = replacement
        context.commit(accepted, indices, offsets, commit_conv=False)
        assert replacement.commit.call_args.args[0] is tilelang.prepare_commit.return_value
    else:
        resolve.assert_not_called()
        assert triton.plan.call_args.kwargs["request_indices"] is mapping
        triton.commit.assert_called_once()
        triton.compact.assert_not_called()


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("drafts", range(1, 8))
def test_qwen35_bf16_target_dispatch(monkeypatch, tp, drafts):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _qwen35_config(tp, drafts)
    assert provider.uses_tilelang_gdn_recovery(config)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("cache_config", "use_replayssm", False),
        ("cache_config", "mamba_ssm_cache_dtype", "float32"),
        ("cache_config", "mamba_ssm_cache_dtype", "auto"),
        ("speculative_config", "num_speculative_tokens", 0),
        ("speculative_config", "num_speculative_tokens", 8),
        ("speculative_config", "method", "eagle3"),
        ("model_config", "architecture", "Qwen3_5MoeMTP"),
        ("model_config", "dtype", torch.float16),
        ("model_config.hf_text_config", "linear_key_head_dim", 64),
        ("model_config.hf_text_config", "linear_num_value_heads", 128),
        ("parallel_config", "tensor_parallel_size", 3),
    ],
)
def test_qwen35_tilelang_selector_boundaries(monkeypatch, section, field, value):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _qwen35_config()
    target = config
    for name in section.split("."):
        target = getattr(target, name)
    setattr(target, field, value)
    assert not provider.uses_tilelang_gdn_recovery(config)


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_dflash2_seven_drafts_allocate_eight_target_records(monkeypatch, tp):
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    from vllm_ascend.models.qwen3_dflash2 import _resolve_dflash_query_width
    from vllm_ascend.models.qwen_gdn_recoverssm import (
        gdn_mamba_state_dtype_from_config,
        gdn_mamba_state_shape_from_config,
    )

    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _qwen35_config(tp, drafts=7)
    config.model_config.hf_text_config.linear_conv_kernel_dim = 4
    spec = config.speculative_config
    spec.method = "dflash"
    spec.draft_model_config = NS(architectures=["DFlash2DraftModel"], hf_config=NS())
    spec.speculator_config = DFlash2SpeculatorConfig(spec)
    assert _resolve_dflash_query_width(spec) == 8
    assert provider.uses_tilelang_gdn_recovery(config)
    conv, state, replay = gdn_mamba_state_shape_from_config(config)
    assert sorted(conv) == [10, 8192 // tp]
    assert state == (32 // tp, 128, 128)
    assert replay == (32 // tp, 8, 257)
    assert gdn_mamba_state_dtype_from_config(config) == (torch.bfloat16, torch.bfloat16, torch.float32)


@pytest.mark.parametrize("drafts", range(1, 8))
def test_dflash2_target_verification_width(monkeypatch, drafts):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _qwen35_config(drafts=drafts)
    spec = config.speculative_config
    spec.method = "dflash"
    assert not provider.uses_tilelang_gdn_recovery(config)
    spec.draft_model_config = NS(architectures=["DFlashDraftModel"])
    assert not provider.uses_tilelang_gdn_recovery(config)
    spec.draft_model_config.architectures = ["DFlash2DraftModel"]
    config.num_spec_tokens_for_verification = drafts
    assert provider.uses_tilelang_gdn_recovery(config)
    if drafts > 3:
        config.model_config.hf_text_config.linear_num_value_heads = 48
        assert not provider.uses_tilelang_gdn_recovery(config)
        config.model_config.hf_text_config.linear_num_value_heads = 32
    config.num_spec_tokens_for_verification = 0
    assert not provider.uses_tilelang_gdn_recovery(config)
    spec.num_speculative_tokens = config.num_spec_tokens_for_verification = 8
    assert not provider.uses_tilelang_gdn_recovery(config)


def test_qwen35_draft_model_identity_is_excluded(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _qwen35_config()
    config.speculative_config.draft_model_config = config.model_config
    assert not provider.uses_tilelang_gdn_recovery(config)


@pytest.mark.parametrize(
    "qwen35,graph_mode,jit_warmup,lifecycle",
    [
        (False, True, False, True),
        (True, True, True, True),
        (True, False, False, True),
        (True, True, False, True),
        (True, True, True, False),
    ],
)
def test_qwen35_runner_registers_after_binding_inside_warmup_registry(
    monkeypatch, qwen35, graph_mode, jit_warmup, lifecycle
):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_ascend.attention import recoverssm_gdn
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    events = []
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))

    @contextmanager
    def registry_window():
        events.append("activate")
        try:
            yield
        finally:
            events.append("deactivate")

    cache_config, attn_groups = object(), [[object()]]

    def initialize(runner, config, **kwargs):
        events.append("bind")
        runner.kv_cache_config = cache_config
        runner.attn_groups = attn_groups
        runner.model_state = NS(recoverssm=object() if lifecycle else None)
        runner.cudagraph_manager = NS(cudagraph_mode=CUDAGraphMode.FULL if graph_mode else CUDAGraphMode.NONE)

    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", initialize)
    register = Mock(side_effect=lambda *args, **kwargs: events.append("warmup"))
    monkeypatch.setattr(recoverssm_gdn, "prepare_gdn_recoverssm", register)
    runner = object.__new__(NPUModelRunner)
    runner.vllm_config = _qwen35_config() if qwen35 else _config()
    runner.vllm_config.kernel_config = NS(enable_jit_warmup=jit_warmup)
    runner.jit_warmup_registry = NS(activate=registry_window)
    if qwen35 and not lifecycle:
        with pytest.raises(RuntimeError, match="requires the RecoverSSM model-state lifecycle"):
            runner._initialize_kv_cache_upstream(cache_config, None)
        assert events == ["activate", "bind", "deactivate"]
        register.assert_not_called()
        return
    if qwen35 and graph_mode and not jit_warmup:
        with pytest.raises(ValueError, match="ACL Graph requires JIT warmup"):
            runner._initialize_kv_cache_upstream(cache_config, None)
        assert events == ["activate", "bind", "deactivate"]
        register.assert_not_called()
        return
    runner._initialize_kv_cache_upstream(cache_config, None)

    if qwen35:
        assert events == ["activate", "bind", "warmup", "deactivate"]
        register.assert_called_once_with(runner.vllm_config, cache_config, attn_groups=attn_groups)
    else:
        assert events == ["activate", "bind", "deactivate"]
        register.assert_not_called()


def test_qwen35_warmup_requires_all_target_gdn_layers(monkeypatch):
    from vllm_ascend.attention import recoverssm_gdn
    from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder

    config = _qwen35_config()
    monkeypatch.setattr(provider, "uses_tilelang_gdn_recovery", lambda _: True)
    register = Mock()
    monkeypatch.setattr(recoverssm_gdn, "_register_gdn_group_warmup", register)
    config.compilation_config = NS(
        static_forward_context={name: NS(use_gdn_recoverssm=True) for name in ("gdn0", "gdn1")}
    )
    builder = object.__new__(AscendGDNRecoverSSMMetadataBuilder)
    builder.layer_names = ["gdn0"]
    builder.num_spec = 3
    builder.kv_cache_spec = NS(block_size=1024)
    group = NS(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    with pytest.raises(ValueError, match="missing target layers.*gdn1"):
        recoverssm_gdn.prepare_gdn_recoverssm(config, NS(), attn_groups=[[group]])
    register.assert_called_once()


@pytest.mark.parametrize("bad_layout", ["checkpoint", "replay"])
def test_qwen35_bf16_warmup_rejects_a_silent_operator_fallback(monkeypatch, bad_layout):
    from vllm_ascend.attention import recoverssm_gdn

    config = _qwen35_config(drafts=1)
    config.scheduler_config = NS(max_num_seqs=4)
    monkeypatch.setattr(recoverssm_gdn, "is_conv_state_dim_first", lambda: True)
    kernels = Mock()
    monkeypatch.setattr(provider, "_resolve_ops", lambda *args: kernels)
    checkpoint = torch.empty(2, 16, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(2, 16, 2, 257, dtype=torch.float32)
    if bad_layout == "checkpoint":
        raw = torch.empty(2, 16 * 128 * 128 + 1, dtype=torch.bfloat16)
        checkpoint = raw[:, :-1].view_as(checkpoint)
        error = "Chunked Verify layout"
    else:
        replay = torch.empty(2, 16, 2, 514, dtype=torch.float32)[..., ::2]
        error = "TileLang Commit requires contiguous"
    layer = NS(
        num_k_heads=16,
        tp_size=2,
        kv_cache=(torch.empty(2, 4096, 4, dtype=torch.bfloat16), checkpoint, replay),
    )
    cache = recoverssm_gdn.GDNRecoverSSMLayerCache.from_layer(layer)
    with pytest.raises(ValueError, match=error):
        provider.register_gdn_warmup(config, 1024, [layer], (cache,), 2, 3, cache.conv_dim_stride)
    kernels.register_warmup.assert_not_called()


def test_short_windows_use_tilelang_for_bf16(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _config()
    state = torch.empty(1, 8, 128, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(provider, "_tilelang_ops", lambda *args: "selected")
    for drafts in (1, 2):
        config.speculative_config.num_speculative_tokens = drafts
        assert provider.uses_tilelang_gdn_recovery(config)
        assert provider._resolve_ops(state, 2, drafts + 1) == "selected"
        assert provider._resolve_ops(state.float(), 2, drafts + 1) is None
    config.speculative_config.num_speculative_tokens = 4
    assert not provider.uses_tilelang_gdn_recovery(config)
    config.speculative_config.num_speculative_tokens = 3
    config.model_config.architecture = "Qwen3NextForCausalLM"
    config.model_config.hf_text_config.model_type = "qwen3_next"
    assert not provider.uses_tilelang_gdn_recovery(config)
    monkeypatch.setattr(provider, "HAS_TILELANG", False)
    for window in (2, 3):
        assert provider._resolve_ops(state, 2, window) is None


def test_checkpoint_contract_and_invalid_geometry(monkeypatch):
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    with pytest.raises(ValueError, match="TP must divide"):
        provider.register_gdn_warmup(_config(tp=3), 1024, [], (), 4, 3, None)
    with pytest.raises(ValueError, match="BF16 or FP32"):
        provider._resolve_ops(torch.empty(1, 8, 128, 128, dtype=torch.float16), 2, 4)
