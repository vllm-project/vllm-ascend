# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU unit tests for the optional FlashQLA-NPU GDN prefill backend.

Runs purely on CPU without requiring NPU hardware or TileLang. Every test passes
valid chunk metadata (`prebuilt_meta`) and exercises the real adapter, config
precedence, backward compatibility, SOC/graph-capture/TileLang eligibility,
mutual-exclusion guards, and `AscendGatedDeltaNetAttention._forward_core`
execution paths with real state-index and per-slot tensor write verification.
"""

from __future__ import annotations

import builtins
import inspect
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from torch import nn

import vllm_ascend.ops.flashqla_gdn as flashqla_gdn


def _valid_chunk_meta(total_tokens: int = 2048, seq_lens: list[int] | None = None):
    lens = seq_lens if seq_lens is not None else [total_tokens]
    cu = [0]
    for seg in lens:
        cu.append(cu[-1] + seg)
    return SimpleNamespace(
        cu_seqlens_host=cu,
        keep_meta=None,
        cu_seqlens_kern=None,
    )


def _base_plan_kwargs(total_tokens: int = 2048, seq_lens: list[int] | None = None):
    return dict(
        num_k_heads=8,
        num_v_heads=16,
        head_k_dim=128,
        head_v_dim=128,
        total_tokens=total_tokens,
        prebuilt_meta=_valid_chunk_meta(total_tokens, seq_lens),
        dtype=torch.bfloat16,
        device_type="npu",
        can_use_bnsd_conv=True,
        has_spec_decode=False,
        use_recoverssm=False,
        use_checkpoint_prefill=False,
        pcp_world_size=1,
        mixed_decode_prefill_unsplit=False,
    )


@pytest.fixture(autouse=True)
def _reset_flashqla_cache():
    flashqla_gdn._import_flashqla.cache_clear()
    yield
    flashqla_gdn._import_flashqla.cache_clear()


def test_default_fla_mode_never_imports_flashqla(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", raising=False)
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)
    with patch.object(flashqla_gdn, "_import_flashqla") as m_imp:
        assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096)) is None
        m_imp.assert_not_called()

    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "fla")
    with patch.object(flashqla_gdn, "_import_flashqla") as m_imp:
        assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096)) is None
        m_imp.assert_not_called()


def test_additional_config_backward_compat_auto_and_explicit_opt_in(monkeypatch):
    """Existing additional_config['gdn_prefill_backend']='auto' stays on FLA; opt-in is explicit."""
    # 1. Existing additional_config="auto" stays "fla" (even if env is set) and never imports flashqla
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "flashqla")
    cfg_legacy_auto = SimpleNamespace(gdn_prefill_backend="auto")
    assert flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=cfg_legacy_auto) == "fla"
    with patch.object(flashqla_gdn, "_import_flashqla") as m_imp:
        kw = _base_plan_kwargs(4096)
        kw["ascend_config"] = cfg_legacy_auto
        assert flashqla_gdn.plan_flashqla_prefill(**kw) is None
        m_imp.assert_not_called()

    # 2. Explicit opt-in additional_config="flashqla" or "flashqla_auto" overrides env="fla"
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "fla")
    assert flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=SimpleNamespace(gdn_prefill_backend="flashqla")) == (
        "flashqla"
    )
    assert (
        flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=SimpleNamespace(gdn_prefill_backend="flashqla_auto"))
        == "auto"
    )

    # 3. additional_config="triton" overrides env="flashqla" -> "fla"
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "flashqla")
    assert flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=SimpleNamespace(gdn_prefill_backend="triton")) == (
        "fla"
    )

    # 4. additional_config=None defers to Ascend env var ("auto" / "flashqla_auto" / "flashqla")
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "auto")
    assert flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=SimpleNamespace(gdn_prefill_backend=None)) == "auto"

    # 5. Unsupported CUDA-only value warns and falls back to "fla"
    assert (
        flashqla_gdn.get_gdn_prefill_backend_mode(ascend_config=SimpleNamespace(gdn_prefill_backend="flashinfer"))
        == "fla"
    )

    # 6. Verify ascend_config.py keeps kda_prefill_backend strictly untouched
    from vllm_ascend import ascend_config as ac

    assert "gdn_prefill_backend" in ac.AscendConfig.__dataclass_fields__
    init_src = inspect.getsource(ac.init_ascend_config)
    assert '_TRITON_COMPATIBLE_VALUES = ("auto", "triton")' in init_src
    assert 'additional_config.get("kda_prefill_backend")' in init_src
    assert '_GDN_COMPATIBLE_VALUES = ("auto", "triton", "fla", "flashqla", "flashqla_auto")' in init_src


def test_missing_flashqla_package_actually_attempts_import_and_falls_back(monkeypatch):
    """Valid metadata MUST reach _import_flashqla() and attempt `import flashqla`."""
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "auto")
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)

    orig_import = builtins.__import__
    flashqla_import_attempts = []

    def _failing_import(name, *args, **kwargs):
        if name == "flashqla" or name.startswith("flashqla."):
            flashqla_import_attempts.append(name)
            raise ModuleNotFoundError("No module named 'flashqla'")
        return orig_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_failing_import):
        dec = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096))

    assert dec is None
    assert len(flashqla_import_attempts) == 1


@pytest.mark.parametrize(
    "guard_overrides",
    [
        {"has_spec_decode": True},  # MTP / speculative decode
        {"use_recoverssm": True},  # RecoverSSM
        {"use_checkpoint_prefill": True},  # Prefix cache / checkpoint export
        {"pcp_world_size": 2},  # Prefill Context Parallel (PCP)
        {"mixed_decode_prefill_unsplit": True},  # Unsplit mixed decode + prefill
        {"dtype": torch.float16},  # Non-BF16 dtype
        {"device_type": "cpu"},  # Non-NPU device
        {"total_tokens": 0},  # Empty prefill
        {"prebuilt_meta": None},  # Missing prebuilt chunk metadata
    ],
)
def test_mutual_exclusion_guards_decline_before_import_and_safe_case_accepts(monkeypatch, guard_overrides):
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "flashqla")
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)

    accepted = SimpleNamespace(backend="flashqla", reason="forced_flashqla")
    fake_fq = SimpleNamespace(select_gdn_backend=MagicMock(return_value=accepted))

    with patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_fq) as m_imp:
        kw = _base_plan_kwargs(4096)
        kw.update(guard_overrides)
        assert flashqla_gdn.plan_flashqla_prefill(**kw) is None
        m_imp.assert_not_called()
        fake_fq.select_gdn_backend.assert_not_called()

        # Baseline safe kwargs MUST reach select_gdn_backend and accept (proves no false early return)
        dec = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096))
        assert dec is accepted
        m_imp.assert_called_once()
        fake_fq.select_gdn_backend.assert_called_once()
        call_kw = fake_fq.select_gdn_backend.call_args.kwargs
        assert call_kw["allow_graph_capture"] is False
        assert call_kw["enable_wy_cp"] is False


@pytest.mark.parametrize(
    "soc_name,expect_eligible",
    [
        ("Ascend910_9382", True),
        ("Ascend910B", False),
        ("Ascend910B4", False),
        ("Ascend950PR", False),
        ("Ascend310P3", False),
        ("unknown", False),
    ],
)
def test_soc_eligibility_graph_capture_and_missing_tilelang(monkeypatch, soc_name, expect_eligible):
    """Verify SOC gating, ACLGraph capture decline, and missing TileLang decline cleanly."""
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "flashqla")
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)

    try:
        import flashqla.compatibility as fq_compat  # type: ignore[import-not-found]
        import flashqla.dispatch as fq_dispatch  # type: ignore[import-not-found]
    except Exception:
        # Pure CPU CI without flashqla installed: verify adapter honors ineligible backend decisions
        # returned for unsupported SOC, active stream capture, or missing TileLang.
        reasons = {
            "soc": "unsupported_soc",
            "capture": "graph_capture_disabled",
            "tilelang": "tilelang_unavailable",
        }
        fake_soc_fq = SimpleNamespace(
            get_npu_device_name=lambda: soc_name,
            is_supported_ascend_soc=lambda: True,
            select_gdn_backend=MagicMock(return_value=SimpleNamespace(backend="flashqla", reason="mock_ok")),
        )
        with patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_soc_fq):
            dec = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096))
            if expect_eligible:
                assert dec is not None and dec.backend == "flashqla"
            else:
                assert dec is None
                fake_soc_fq.select_gdn_backend.assert_not_called()
        for reason in reasons.values():
            declined = SimpleNamespace(backend="fla_npu", reason=reason)
            fake_fq = SimpleNamespace(
                get_npu_device_name=lambda: "Ascend910_9382",
                is_supported_ascend_soc=lambda: True,
                select_gdn_backend=MagicMock(return_value=declined),
            )
            with patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_fq):
                assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096)) is None
                fake_fq.select_gdn_backend.assert_called_once()
        return

    fq_compat.is_tilelang_available.cache_clear()
    fq_compat.get_npu_device_name.cache_clear()
    fq_wrapper = SimpleNamespace(
        get_npu_device_name=lambda: fq_compat.get_npu_device_name(),
        is_supported_ascend_soc=fq_compat.is_supported_ascend_soc,
        select_gdn_backend=fq_dispatch.select_gdn_backend,
    )
    with (
        patch.object(fq_compat, "is_npu_available", return_value=True),
        patch.object(fq_compat, "get_npu_device_name", return_value=soc_name),
        patch.object(fq_compat, "is_tilelang_available", return_value=True),
        patch.object(fq_dispatch, "is_current_stream_capturing", return_value=False),
        patch.object(flashqla_gdn, "_import_flashqla", return_value=fq_wrapper),
    ):
        dec = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096))
        if expect_eligible:
            assert dec is not None and dec.backend == "flashqla"
        else:
            assert dec is None

    # Active ACLGraph / NPU stream capture MUST decline cleanly pre-conv1d even on Atlas A3
    with (
        patch.object(fq_compat, "is_npu_available", return_value=True),
        patch.object(fq_compat, "get_npu_device_name", return_value="Ascend910_9382"),
        patch.object(fq_compat, "is_tilelang_available", return_value=True),
        patch.object(fq_dispatch, "is_current_stream_capturing", return_value=True),
        patch.object(flashqla_gdn, "_import_flashqla", return_value=fq_wrapper),
    ):
        assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096)) is None

    # Missing TileLang MUST decline cleanly pre-conv1d even when flashqla is importable
    with (
        patch.object(fq_compat, "is_npu_available", return_value=True),
        patch.object(fq_compat, "get_npu_device_name", return_value="Ascend910_9382"),
        patch.object(fq_compat, "is_tilelang_available", return_value=False),
        patch.object(fq_dispatch, "is_current_stream_capturing", return_value=False),
        patch.object(flashqla_gdn, "_import_flashqla", return_value=fq_wrapper),
    ):
        assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(4096)) is None


def test_real_auto_threshold_1536_boundary_and_no_wy_cp(monkeypatch):
    """Verify exact unified auto threshold (1536) and enable_wy_cp=False."""
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", "auto")
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)

    try:
        import flashqla.compatibility as fq_compat  # type: ignore[import-not-found]
        import flashqla.dispatch as fq_dispatch  # type: ignore[import-not-found]

        has_real_dispatch = True
    except Exception:
        has_real_dispatch = False

    if has_real_dispatch:
        fake_elig = fq_compat.EligibilityResult(eligible=True, reason="cpu_ci_mock_a3")
        with (
            patch.object(fq_dispatch, "check_flashqla_eligibility", return_value=fake_elig),
            patch.object(
                flashqla_gdn,
                "_import_flashqla",
                return_value=SimpleNamespace(
                    get_npu_device_name=lambda: "Ascend910_9382",
                    is_supported_ascend_soc=lambda: True,
                    select_gdn_backend=fq_dispatch.select_gdn_backend,
                ),
            ),
        ):
            assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(1024)) is None
            assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(1535)) is None
            d_1536 = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(1536))
            assert d_1536 is not None and d_1536.backend == "flashqla" and d_1536.use_wy_cp is False
            d_2048 = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(2048))
            assert d_2048 is not None and d_2048.backend == "flashqla" and d_2048.use_wy_cp is False
            tp1_kw = _base_plan_kwargs(8192)
            tp1_kw.update(num_k_heads=16, num_v_heads=32)
            assert flashqla_gdn.plan_flashqla_prefill(**tp1_kw) is None
    else:

        def _fake_select(**kw):
            assert kw["enable_wy_cp"] is False
            assert kw["allow_graph_capture"] is False
            if kw["total_tokens"] < 1536:
                return SimpleNamespace(backend="fla_npu_bnsd", reason="auto_small_chunk_bnsd_fla")
            return SimpleNamespace(backend="flashqla", reason="auto_flashqla")

        fake_fq = SimpleNamespace(select_gdn_backend=MagicMock(side_effect=_fake_select))
        with patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_fq):
            assert flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(1535)) is None
            d = flashqla_gdn.plan_flashqla_prefill(**_base_plan_kwargs(1536))
            assert d is not None and d.backend == "flashqla"
            assert fake_fq.select_gdn_backend.call_count == 2


def _make_forward_core_layer(hk: int = 8, hv: int = 16, d: int = 128, num_slots: int = 5):
    key_dim = hk * d
    val_dim = hv * d
    conv_dim = 2 * key_dim + val_dim

    def _rearrange(mixed_qkv):
        if mixed_qkv is None:
            return None, None, None
        q, k, v = mixed_qkv.split([key_dim, key_dim, val_dim], dim=-1)
        t = mixed_qkv.shape[0]
        return q.reshape(1, t, hk, d), k.reshape(1, t, hk, d), v.reshape(1, t, hv, d)

    conv1d = nn.Module()
    conv1d.weight = nn.Parameter(torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16))
    conv1d.bias = None

    return SimpleNamespace(
        prefix="layers.0.linear_attn",
        activation="silu",
        head_k_dim=d,
        head_v_dim=d,
        num_k_heads=hk,
        num_v_heads=hv,
        tp_size=1,
        key_dim=key_dim,
        value_dim=val_dim,
        num_spec=1,
        conv_kernel_size=4,
        conv1d=conv1d,
        A_log=torch.zeros(hv, dtype=torch.float32),
        dt_bias=torch.zeros(hv, dtype=torch.float32),
        _recurrent_dt_bias_fp32=torch.zeros(hv, dtype=torch.float32),
        use_gdn_recoverssm=False,
        _ascend_internal_checkpoint_enabled=False,
        _exports_checkpoints=False,
        rearrange_mixed_qkv=_rearrange,
        kv_cache=(
            torch.zeros((num_slots, 3, conv_dim), dtype=torch.bfloat16),
            torch.zeros((num_slots, hv, d, d), dtype=torch.float32),
        ),
    )


def _run_forward_core_scenario(
    monkeypatch,
    *,
    mode: str,
    num_decodes: int = 0,
    prefill_tokens: int = 16,
    prefill_slot: int | None = None,
    pcp_world_size: int = 1,
    has_checkpoint: bool = False,
    use_recoverssm: bool = False,
    has_spec_decode: bool = False,
):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    import vllm_ascend.attention.gdn as gdn_mod
    from vllm_ascend.attention.gdn_attn_builder import (
        GDNCausalConv1dMetadata,
        GDNDecodeMetadata,
        GDNPrefillMetadata,
        GDNSpecCausalConv1dMetadata,
        GDNSpecDecodeMetadata,
    )

    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_BACKEND", mode)
    monkeypatch.setattr(flashqla_gdn, "_get_initialized_ascend_config", lambda: None)

    hk, hv, d = 8, 16, 128
    layer = _make_forward_core_layer(hk=hk, hv=hv, d=d, num_slots=5)
    layer.use_gdn_recoverssm = use_recoverssm
    if use_recoverssm:
        layer.kv_cache = (*layer.kv_cache, torch.zeros((5, 2, hv, d), dtype=torch.bfloat16))

    num_spec_tokens = 2 if has_spec_decode else 0
    num_non_spec_tokens = num_decodes + prefill_tokens
    total_tokens = num_spec_tokens + num_non_spec_tokens
    conv_dim = 2 * hk * d + hv * d

    mixed_qkv = torch.randn((total_tokens, conv_dim), dtype=torch.bfloat16)
    b = torch.randn((total_tokens, hv), dtype=torch.bfloat16)
    a = torch.randn((total_tokens, hv), dtype=torch.bfloat16)
    core_attn_out = torch.zeros((total_tokens, hv, d), dtype=torch.bfloat16)

    decode_slots = list(range(1, num_decodes + 1))
    pf_slot = prefill_slot if prefill_slot is not None else (num_decodes + 1)
    non_spec_starts = [0] + list(range(1, num_decodes + 1)) + [num_non_spec_tokens]
    non_spec_states = decode_slots + [pf_slot]
    meta = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=prefill_tokens,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_spec_decodes=1 if has_spec_decode else 0,
        num_spec_decode_tokens=num_spec_tokens,
        num_actual_tokens=total_tokens,
        non_spec_query_start_loc=torch.tensor(non_spec_starts, dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor(non_spec_states, dtype=torch.int32),
        spec_sequence_masks=torch.tensor([True, False]) if has_spec_decode else None,
        spec_token_indx=torch.arange(num_spec_tokens, dtype=torch.int64) if has_spec_decode else None,
        non_spec_token_indx=torch.arange(num_spec_tokens, total_tokens, dtype=torch.int64) if has_spec_decode else None,
        spec_state_indices_tensor=torch.tensor([[4, 4]], dtype=torch.int32) if has_spec_decode else None,
    )
    meta.prefill_query_start_loc = torch.tensor([0, prefill_tokens], dtype=torch.int32)
    meta.prefill_state_indices = torch.tensor([pf_slot], dtype=torch.int64)
    meta.prefill_has_initial_state = torch.tensor([True])
    meta.checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([0, prefill_tokens])) if has_checkpoint else None
    meta.non_spec_prefill_metadata = GDNPrefillMetadata(
        causal_conv1d=GDNCausalConv1dMetadata(
            query_start_loc=torch.tensor(non_spec_starts, dtype=torch.int32),
            cache_indices=torch.tensor(non_spec_states, dtype=torch.int32),
            initial_state_mode=torch.ones(num_decodes + 1, dtype=torch.int32),
        ),
        chunk=_valid_chunk_meta(prefill_tokens),
    )
    if num_decodes > 0:
        meta.non_spec_decode_metadata = GDNDecodeMetadata(
            causal_conv1d=GDNCausalConv1dMetadata(
                query_start_loc=torch.tensor(list(range(num_decodes + 1)), dtype=torch.int32),
                cache_indices=torch.tensor(decode_slots, dtype=torch.int32),
                initial_state_mode=None,
            ),
            actual_seq_lengths=torch.arange(num_decodes + 1, dtype=torch.int32),
        )
    if has_spec_decode:
        meta.spec_decode_metadata = GDNSpecDecodeMetadata(
            spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                query_start_loc=torch.tensor([0, num_spec_tokens], dtype=torch.int32),
                cache_indices=torch.tensor([4], dtype=torch.int32),
                num_accepted_tokens=torch.tensor([1], dtype=torch.int32),
            ),
            actual_seq_lengths=torch.tensor([0, num_spec_tokens], dtype=torch.int32),
            use_upstream_conv=False,
            use_upstream_recurrent=False,
            use_native_2d_state_indices=True,
        )

    plan_calls = []
    orig_plan = flashqla_gdn.plan_flashqla_prefill

    def _plan_with_npu_device(**kw):
        plan_calls.append(dict(kw))
        kw["device_type"] = "npu"
        return orig_plan(**kw)

    conv_fn_write_slots = []
    conv_upd_write_slots = []

    def _fake_conv_fn(x, *a_args, **kw):
        idx = kw["cache_indices"].tolist()
        conv_fn_write_slots.append(idx)
        for slot in idx:
            kw["conv_states"][slot].fill_(3.0)
        return x

    def _fake_conv_upd(x, conv_states, *a_args, **kw):
        idx = kw["conv_state_indices"].tolist()
        conv_upd_write_slots.append(idx)
        for slot in idx:
            conv_states[slot].fill_(4.0)
        return kw["out"].copy_(x)

    conv_fn_mock = Mock(side_effect=_fake_conv_fn)
    conv_upd_mock = Mock(side_effect=_fake_conv_upd)
    gating_mock = Mock(
        side_effect=lambda A_log, a_in, b_in, dt_bias, **kw: (
            torch.zeros((1, a_in.shape[0], hv), dtype=torch.float32),
            torch.zeros((1, b_in.shape[0], hv), dtype=torch.float32),
        )
    )
    packed_calls = []

    def _fake_packed_exec(mixed_qkv_in, g, beta, **kw):
        packed_calls.append((mixed_qkv_in, kw))
        return (
            torch.zeros((1, mixed_qkv_in.shape[0], hv, d), dtype=torch.bfloat16),
            torch.full((1, hv, d, d), 1.0, dtype=torch.float32),
        )

    fake_fq_pkg = SimpleNamespace(
        select_gdn_backend=MagicMock(return_value=SimpleNamespace(backend="flashqla", reason="mock_a3")),
        execute_flashqla_prefill_packed=MagicMock(side_effect=_fake_packed_exec),
    )
    fla_op_mock = Mock(name="fla_op")
    fla_prefill_mock = Mock(
        side_effect=lambda **kw: (
            torch.zeros((1, prefill_tokens, hv, d), dtype=torch.bfloat16),
            torch.full((1, hv, d, d), 5.0, dtype=torch.float32),
        )
    )
    ckpt_prefill_mock = Mock(
        side_effect=lambda *a_args, **kw: (
            torch.zeros((1, prefill_tokens, hv, d), dtype=torch.bfloat16),
            torch.full((1, hv, d, d), 6.0, dtype=torch.float32),
        )
    )

    def _fake_recurrent(q, k, v, ssm_st, *a_args, **kw):
        indices = kw["ssm_state_indices"].reshape(-1).tolist()
        for slot in indices:
            ssm_st[slot].fill_(2.0)
        return torch.zeros_like(v)

    recurrent_mock = Mock(side_effect=_fake_recurrent)
    recoverssm_mock = Mock(
        side_effect=lambda *a_args, **kw: torch.zeros((1, num_spec_tokens, hv, d), dtype=torch.bfloat16)
    )
    gather_mock = Mock(side_effect=lambda st, idx, has_init, **kw: st[idx].clone())
    chunk_fallback_mock = Mock(
        side_effect=lambda **kw: (
            torch.zeros((1, prefill_tokens, hv, d), dtype=torch.bfloat16),
            torch.full((1, hv, d, d), 7.0, dtype=torch.float32),
        )
    )

    def _real_scatter(ssm_st, indices, values):
        ssm_st[indices] = values

    scatter_mock = Mock(side_effect=_real_scatter)
    pcp_group = SimpleNamespace(
        world_size=pcp_world_size,
        rank_in_group=0,
        all_gather=lambda x, dim: torch.cat([x] * pcp_world_size, dim=dim),
    )
    hw_profile = SimpleNamespace(supports=lambda cap: cap.name == "FLA_GDN_PREFILL")

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                gdn_mod,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata={layer.prefix: meta}),
            )
        )
        stack.enter_context(patch.object(gdn_mod, "plan_flashqla_prefill", side_effect=_plan_with_npu_device))
        stack.enter_context(patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_fq_pkg))
        stack.enter_context(patch.object(gdn_mod, "get_pcp_group", return_value=pcp_group))
        stack.enter_context(
            patch.object(
                gdn_mod,
                "_get_packed_conv_weights",
                return_value=torch.zeros((4, conv_dim), dtype=torch.bfloat16),
            )
        )
        stack.enter_context(patch.object(gdn_mod, "causal_conv1d_fn", conv_fn_mock))
        stack.enter_context(patch.object(gdn_mod, "causal_conv1d_update", conv_upd_mock))
        stack.enter_context(patch.object(gdn_mod, "_supports_fused_recurrent_gdn", return_value=True))
        stack.enter_context(patch.object(gdn_mod, "recurrent_gated_delta_rule", recurrent_mock))
        stack.enter_context(patch.object(gdn_mod, "gdn_recoverssm_verify", recoverssm_mock))
        stack.enter_context(patch.object(gdn_mod, "run_gdn_checkpoint_prefill", ckpt_prefill_mock))
        stack.enter_context(patch.object(gdn_mod, "gather_ssm_states", gather_mock))
        stack.enter_context(patch.object(gdn_mod, "chunk_gated_delta_rule", chunk_fallback_mock))
        stack.enter_context(patch.object(gdn_mod, "scatter_ssm_states_", scatter_mock))
        stack.enter_context(patch.object(gdn_mod, "_get_fla_gdn_prefill_op", return_value=fla_op_mock))
        stack.enter_context(patch.object(gdn_mod, "get_current_hardware_profile", return_value=hw_profile))
        stack.enter_context(patch.object(gdn_mod, "clear_ssm_states"))
        stack.enter_context(patch.object(gdn_mod, "maybe_save_kv_layer_to_connector"))
        stack.enter_context(patch.object(gdn_mod.DeviceOperator, "fused_gdn_gating", gating_mock))
        stack.enter_context(patch.object(gdn_mod.DeviceOperator, "fla_gdn_prefill", fla_prefill_mock))
        stack.enter_context(
            patch.object(
                gdn_mod,
                "_split_head_first_conv_output",
                side_effect=lambda x, nhk, nhv: (
                    torch.zeros((1, nhk, x.shape[0], d), dtype=torch.bfloat16),
                    torch.zeros((1, nhk, x.shape[0], d), dtype=torch.bfloat16),
                    torch.zeros((1, nhv, x.shape[0], d), dtype=torch.bfloat16),
                ),
            )
        )
        gdn_mod.AscendGatedDeltaNetAttention._forward_core(layer, mixed_qkv, b, a, core_attn_out)

    return SimpleNamespace(
        mixed_qkv=mixed_qkv,
        conv_state=layer.kv_cache[0],
        ssm_state=layer.kv_cache[1],
        conv_fn_write_slots=conv_fn_write_slots,
        conv_upd_write_slots=conv_upd_write_slots,
        plan_calls=plan_calls,
        conv_fn=conv_fn_mock,
        conv_upd=conv_upd_mock,
        packed_calls=packed_calls,
        fla_prefill=fla_prefill_mock,
        chunk_fallback=chunk_fallback_mock,
        recurrent=recurrent_mock,
        scatter=scatter_mock,
    )


def test_forward_core_pure_prefill_zero_copy_and_exact_slot_write(monkeypatch):
    """Pure prefill writes ONLY prefill slot (2) in conv_state & ssm_state; untouched slots stay 0."""
    res = _run_forward_core_scenario(monkeypatch, mode="flashqla", num_decodes=0, prefill_tokens=16, prefill_slot=2)
    assert len(res.plan_calls) == 1
    assert res.conv_fn.call_count == 1
    assert res.conv_fn.call_args.kwargs["head_num"] == 0
    assert res.conv_fn_write_slots == [[2]]
    assert len(res.packed_calls) == 1
    passed_mixed, passed_kw = res.packed_calls[0]
    assert passed_mixed.data_ptr() == res.mixed_qkv.data_ptr()
    assert passed_kw["require_zero_copy"] is True
    assert passed_kw["use_wy_cp"] is False
    assert res.fla_prefill.call_count == 0
    assert res.scatter.call_count == 1
    # Exact per-slot state verification: slot 2 written, slots 0/1/3/4 strictly untouched
    assert torch.all(res.conv_state[2] == 3.0)
    assert torch.all(res.ssm_state[2] == 1.0)
    for untouched in (0, 1, 3, 4):
        assert torch.all(res.conv_state[untouched] == 0.0)
        assert torch.all(res.ssm_state[untouched] == 0.0)


def test_forward_core_mixed_decode_prefill_disjoint_slot_writes(monkeypatch):
    """Mixed decode+prefill writes decode slots [1, 2] and prefill slot [3] disjointly once each."""
    res = _run_forward_core_scenario(monkeypatch, mode="flashqla", num_decodes=2, prefill_tokens=16, prefill_slot=3)
    assert res.conv_upd.call_count == 1
    assert res.conv_upd.call_args.args[0].shape[0] == 2
    assert res.conv_upd_write_slots == [[1, 2]]
    assert res.conv_fn.call_count == 1
    assert res.conv_fn.call_args.args[0].shape[0] == 16
    assert res.conv_fn.call_args.kwargs["head_num"] == 0
    assert res.conv_fn_write_slots == [[3]]
    assert res.recurrent.call_count == 1
    assert len(res.packed_calls) == 1
    assert res.packed_calls[0][0].shape[0] == 16
    assert res.fla_prefill.call_count == 0
    assert res.scatter.call_count == 1
    # Exact per-slot write isolation across decode [1, 2], prefill [3], and untouched [0, 4]
    assert torch.all(res.conv_state[1] == 4.0) and torch.all(res.conv_state[2] == 4.0)
    assert torch.all(res.conv_state[3] == 3.0)
    assert torch.all(res.ssm_state[1] == 2.0) and torch.all(res.ssm_state[2] == 2.0)
    assert torch.all(res.ssm_state[3] == 1.0)
    for untouched in (0, 4):
        assert torch.all(res.conv_state[untouched] == 0.0)
        assert torch.all(res.ssm_state[untouched] == 0.0)


@pytest.mark.parametrize(
    "scenario_kw,expect_head_num",
    [
        ({"mode": "fla"}, 32),
        ({"mode": "flashqla", "has_checkpoint": True}, 32),
        ({"mode": "flashqla", "pcp_world_size": 2}, 32),
        ({"mode": "flashqla", "has_spec_decode": True}, 32),
        ({"mode": "flashqla", "has_spec_decode": True, "use_recoverssm": True}, 32),
    ],
)
def test_forward_core_mutual_exclusion_falls_back_to_upstream_bnsd(monkeypatch, scenario_kw, expect_head_num):
    """Whenever mode='fla' or any mutually exclusive feature is active, FlashQLA declines pre-conv1d."""
    res = _run_forward_core_scenario(monkeypatch, num_decodes=0, prefill_tokens=16, prefill_slot=2, **scenario_kw)
    assert res.conv_fn.call_count == 1
    assert res.conv_fn.call_args.kwargs["head_num"] == expect_head_num
    assert len(res.packed_calls) == 0
    if scenario_kw.get("pcp_world_size", 1) > 1:
        assert res.chunk_fallback.call_count == 1
        assert res.fla_prefill.call_count == 0
        assert torch.all(res.ssm_state[2] == 7.0)
    else:
        assert res.fla_prefill.call_count == 1
        assert res.chunk_fallback.call_count == 0
        assert res.scatter.call_count == 1
        assert torch.all(res.ssm_state[2] == 5.0)
    assert torch.all(res.ssm_state[0] == 0.0)


def test_flashqla_active_log_deduplicates_across_shapes_and_reasons():
    """Active log uses a static logger.info_once string and emits once across shapes/strides/reasons."""
    assert not hasattr(flashqla_gdn, "_LOGGED_FLASHQLA_ACTIVE")

    fake_fq = SimpleNamespace(
        execute_flashqla_prefill_packed=Mock(
            side_effect=lambda mixed_qkv, g, beta, **kw: (
                torch.zeros((1, mixed_qkv.shape[0], kw["num_v_heads"], kw["head_v_dim"]), dtype=mixed_qkv.dtype),
                kw["initial_state"].clone(),
            )
        )
    )
    seen_keys: set[str] = set()
    emitted_messages: list[str] = []
    raw_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _dedup_info_once(msg: str, *args: object, **kwargs: object) -> None:
        raw_calls.append(((msg, *args), kwargs))
        formatted = msg % args if args else msg
        if formatted not in seen_keys:
            seen_keys.add(formatted)
            emitted_messages.append(formatted)

    # Exercise three distinct shapes, strides (including non-contiguous view), and dispatch reasons
    cases = [
        (torch.empty((1536, 4096), dtype=torch.bfloat16), 8, 16, "auto_tp2"),
        (torch.empty((2048, 4224), dtype=torch.bfloat16)[:, :4096], 8, 16, "forced_flashqla"),
        (torch.empty((4096, 2048), dtype=torch.bfloat16), 4, 8, "auto_tp4"),
    ]

    with (
        patch.object(flashqla_gdn, "_import_flashqla", return_value=fake_fq),
        patch.object(flashqla_gdn.logger, "info_once", side_effect=_dedup_info_once),
    ):
        for mixed_qkv, num_k_heads, num_v_heads, reason in cases:
            total_tokens = mixed_qkv.shape[0]
            flashqla_gdn.flashqla_gdn_prefill_packed(
                mixed_qkv=mixed_qkv,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=128,
                head_v_dim=128,
                g=torch.zeros((1, total_tokens, num_v_heads), dtype=torch.float32),
                beta=torch.zeros((1, total_tokens, num_v_heads), dtype=torch.float32),
                initial_state=torch.zeros((1, num_v_heads, 128, 128), dtype=torch.float32),
                scale=1.0,
                prebuilt_meta=_valid_chunk_meta(total_tokens),
                decision=SimpleNamespace(backend="flashqla", reason=reason),
            )

    assert len(raw_calls) == 3
    for call_args, call_kwargs in raw_calls:
        assert len(call_args) == 1
        assert call_kwargs == {}
        assert isinstance(call_args[0], str)
    assert emitted_messages == ["FlashQLA-NPU GDN prefill active (packed zero-copy)."]
