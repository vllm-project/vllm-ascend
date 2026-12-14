# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend import ascend_config as ascend_config_mod
from vllm_ascend.patch.worker import patch_kda_checkpoint as mod


@pytest.fixture(autouse=True)
def _reset_ascend_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)


def _legacy_modules(forward_fn: Any):
    def _align(backend: str) -> int | None:
        return 16 if backend == "flashkda" else None

    class _BaseMamba:
        def get_prefill_checkpoint_alignment(self) -> int | None:
            return None

    class _LegacyKimiGDN(_BaseMamba):
        def __init__(self, prefix: str, vllm_config: Any) -> None:
            self.prefix, self.vllm_config = prefix, vllm_config
            self.head_dim, self.conv_size, self.local_num_heads = 16, 4, 2
            self.kv_cache = (
                torch.zeros((2, 6, 3), dtype=torch.bfloat16),
                torch.zeros((2, 2, 16, 16), dtype=torch.bfloat16),
            )

        def get_state_dtype(self):
            return (torch.bfloat16, torch.bfloat16)

        def get_kv_cache_spec(self, vllm_config: Any):
            return "base-spec"

        _forward = forward_fn

    def _base_kda(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw):
        return q, v

    kda_ckpt = types.ModuleType("vllm.model_executor.layers.mamba.kda_checkpoint")
    kda_ckpt.kda_prefill_checkpoint_alignment = _align  # type: ignore[attr-defined]
    nv_kda = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
    nv_kda.chunk_kda_with_fused_gate = _base_kda  # type: ignore[attr-defined]
    kimi_gdn = types.ModuleType("vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn")
    kimi_gdn.KimiGatedDeltaNetAttention = _LegacyKimiGDN  # type: ignore[attr-defined]
    kimi_gdn.chunk_kda_with_fused_gate = nv_kda.chunk_kda_with_fused_gate  # type: ignore[attr-defined]
    return {
        "vllm.model_executor.layers.mamba.kda_checkpoint": kda_ckpt,
        "vllm.models.kimi_k3.nvidia.ops.third_party.kda": nv_kda,
        "vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn": kimi_gdn,
    }


def _align_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=None,
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        additional_config={"kda_internal_prefill_checkpoints": True},
    )


def test_patch_kda_checkpoint_mixed_zero_pad_and_contextvar_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: True)
    should_raise = False

    def _fwd(self: Any, mixed_qkv: Any, g1: Any, g2: Any, beta: Any, core_attn_out: Any):
        if should_raise:
            raise RuntimeError("boom")
        return mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"].chunk_kda_with_fused_gate(
            q=core_attn_out,
            k=core_attn_out,
            v=core_attn_out,
            raw_g=core_attn_out,
            raw_beta=torch.zeros((1, core_attn_out.shape[1], 2), dtype=torch.bfloat16),
            A_log=torch.zeros((2,)),
            g_bias=None,
            initial_state=torch.zeros((g1.numel() - 1, 2, 16, 16)),
            cu_seqlens=g1,
        )

    mods = _legacy_modules(_fwd)
    orig_align = mods["vllm.model_executor.layers.mamba.kda_checkpoint"].kda_prefill_checkpoint_alignment
    with patch("importlib.import_module", side_effect=lambda n: mods[n]):
        mod.apply_patch()
        mod.apply_patch()

    assert mods["vllm.model_executor.layers.mamba.kda_checkpoint"].kda_prefill_checkpoint_alignment is orig_align
    assert orig_align("triton") is None
    with patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False):
        layer_cls = mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"].KimiGatedDeltaNetAttention
        layer = layer_cls("l0", _align_cfg())
        opt_out_cfg = _align_cfg()
        opt_out_cfg.additional_config = {}
        opt_out_layer = layer_cls("l1", opt_out_cfg)
    assert layer.get_prefill_checkpoint_alignment() == 64
    assert layer.get_cache_checkpoint_alignment() == 64
    assert opt_out_layer.get_prefill_checkpoint_alignment() is None
    assert opt_out_layer.get_cache_checkpoint_alignment() is None

    cu_mixed = torch.tensor([0, 1, 2, 66, 66, 194], dtype=torch.int32)
    meta = SimpleNamespace(
        num_prefills=2,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=194,
        spec_sequence_masks=None,
        non_spec_token_indx=None,
        non_spec_query_start_loc_cpu=cu_mixed,
        checkpoint=SimpleNamespace(
            checkpoint_offsets=torch.tensor([64, 128], dtype=torch.int32),
            state_indices=torch.tensor([5, 9], dtype=torch.int64),
            offsets=[64, 128],
            query_lens=[64, 128],
        ),
    )
    calls: list[dict[str, Any]] = []

    def _record_kda(**kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(kw)
        return kw["q"], torch.ones((5, 2, 16, 16))

    mixed_qkv = torch.zeros((194, 32), dtype=torch.bfloat16)
    with (
        patch("vllm.forward_context.get_forward_context", return_value=SimpleNamespace(attn_metadata={"l0": meta})),
        patch("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=False),
        patch.object(mod, "ascend_chunk_kda_with_fused_gate", side_effect=_record_kda),
        patch.object(mod, "export_kda_prefill_checkpoint") as mock_export,
    ):
        layer._forward(mixed_qkv, cu_mixed, None, None, mixed_qkv.view(1, 194, 2, 16))
        assert calls[0]["checkpoint_offsets"].tolist() == [0, 0, 64, 0, 128]
        expected_indices = [NULL_BLOCK_ID, NULL_BLOCK_ID, 5, NULL_BLOCK_ID, 9]
        assert mock_export.call_args.args[1].state_indices.tolist() == expected_indices
        should_raise = True
        with pytest.raises(RuntimeError, match="boom"):
            layer._forward(mixed_qkv, cu_mixed, None, None, mixed_qkv.view(1, 194, 2, 16))
        kda_fn = mods["vllm.models.kimi_k3.nvidia.ops.third_party.kda"].chunk_kda_with_fused_gate
        assert getattr(kda_fn, mod._KDA_CKPT_HOOK_VAR_ATTR).get() is None


def test_patch_kda_checkpoint_keeps_eager_break_outermost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: True)
    fwd_ctx: list[Any] = []

    class _FakeGraph:
        def capture_begin(self, pool: Any = None) -> None: ...
        def capture_end(self) -> None: ...
        def replay(self) -> None: ...

    @eager_break_during_capture
    def _eager_fwd(self: Any, mixed_qkv: Any, g1: Any, g2: Any, beta: Any, core_attn_out: Any) -> None:
        m = fwd_ctx[0].attn_metadata[self.prefix]
        if m.num_prefills <= 0:
            return
        q = mixed_qkv[2:66].view(1, 64, 2, 16)
        mods["vllm.models.kimi_k3.nvidia.ops.third_party.kda"].chunk_kda_with_fused_gate(
            q=q,
            k=q,
            v=q,
            raw_g=q,
            raw_beta=torch.zeros((1, 64, 2), dtype=torch.bfloat16),
            A_log=torch.zeros((2,)),
            g_bias=None,
            initial_state=torch.zeros((1, 2, 16, 16)),
            cu_seqlens=torch.tensor([0, 64], dtype=torch.int32),
        )

    vllm_cfg = VllmConfig()
    vllm_cfg.additional_config = {"kda_internal_prefill_checkpoints": True}
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        ascend_config_mod.init_ascend_config(vllm_cfg)

    mods = _legacy_modules(_eager_fwd)
    with patch("importlib.import_module", side_effect=lambda n: mods[n]):
        mod.apply_patch()
    cls = mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"].KimiGatedDeltaNetAttention
    assert "BreakableCUDAGraphCapture" in cls._forward.__code__.co_names
    with patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False):
        layer = cls("l0", _align_cfg())

    qkv = torch.ones((66, 32), dtype=torch.bfloat16)
    decode_meta = SimpleNamespace(
        num_prefills=0, num_decodes=2, num_decode_tokens=2, num_actual_tokens=66, checkpoint=None
    )
    mixed_meta = SimpleNamespace(
        num_prefills=1,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=66,
        spec_sequence_masks=None,
        non_spec_token_indx=None,
        checkpoint=SimpleNamespace(
            checkpoint_offsets=torch.tensor([0, 0, 64], dtype=torch.int32),
            state_indices=torch.tensor([-1, -1, 5]),
        ),
    )
    with (
        patch("torch.cuda.CUDAGraph", _FakeGraph),
        patch("vllm.compilation.breakable_cudagraph.weak_ref_tensor", side_effect=lambda x: x),
        patch("vllm.compilation.breakable_cudagraph.is_forward_context_available", return_value=True),
        patch("vllm.compilation.breakable_cudagraph.get_forward_context", side_effect=lambda: fwd_ctx[0]),
        patch("vllm.forward_context.get_forward_context", side_effect=lambda: fwd_ctx[0]),
        patch("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=False),
        patch.object(
            mod,
            "ascend_chunk_kda_with_fused_gate",
            side_effect=lambda **kw: (kw["q"], torch.ones((1, 2, 16, 16))),
        ),
        patch.object(mod, "export_kda_prefill_checkpoint") as mock_export,
    ):
        fwd_ctx.append(
            SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE, attn_metadata={"l0": decode_meta})
        )
        cap = BreakableCUDAGraphCapture()
        with cap:
            layer._forward(qkv, None, None, None, qkv)
        assert cap.num_eager_breaks == 1 and mock_export.call_count == 0
        fwd_ctx[0] = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE, attn_metadata={"l0": mixed_meta})
        cap.replay()
        assert mock_export.call_count == 1


def test_patch_kda_checkpoint_main_routing_opt_out_single_export_and_failsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    should_raise = False
    nvidia_calls: list[Any] = []
    upstream_export_calls: list[Any] = []
    fwd_meta: list[Any] = []

    class _MainKimiGDN:
        def __init__(self, prefix: str, vllm_config: Any) -> None:
            self.prefix, self.vllm_config = prefix, vllm_config
            self.head_dim, self.conv_size, self.local_num_heads = 16, 4, 2
            self.kv_cache = (
                torch.zeros((2, 6, 3), dtype=torch.bfloat16),
                torch.zeros((2, 2, 16, 16), dtype=torch.bfloat16),
            )
            # Upstream vLLM main unconditionally pre-populates exporter and spec under prefix caching.
            self._triton_checkpoint_spec = ((8, 2, 16, 16), torch.bfloat16)
            self._checkpoint_exporter = SimpleNamespace(export=lambda *a, **kw: upstream_export_calls.append((a, kw)))

        def get_state_dtype(self):
            return (torch.bfloat16, torch.bfloat16)

        def get_cache_checkpoint_alignment(self) -> int | None:
            return 64

        def get_kv_cache_spec(self, vllm_config: Any):
            return "base-spec"

        def _forward(self, mixed_qkv: Any, g1: Any, g2: Any, beta: Any, core_attn_out: Any):
            if should_raise:
                raise RuntimeError("boom")
            meta = fwd_meta[0]
            checkpoint = meta.checkpoint
            out = nv_mod.chunk_kda_with_fused_gate(
                q=core_attn_out,
                k=core_attn_out,
                v=core_attn_out,
                raw_g=core_attn_out,
                raw_beta=torch.zeros((1, core_attn_out.shape[1], 2), dtype=torch.bfloat16),
                A_log=torch.zeros((2,)),
                g_bias=None,
                initial_state=torch.zeros((g1.numel() - 1, 2, 16, 16)),
                cu_seqlens=g1,
                checkpoint_state=None,
                checkpoint_offsets=None,
            )
            if checkpoint is not None:
                self._checkpoint_exporter.export(checkpoint)
            return out

    class _MainBailingKDA:
        def __init__(self) -> None:
            self._triton_checkpoint_spec = ((8, 2, 16, 16), torch.bfloat16)

        def get_cache_checkpoint_alignment(self) -> int | None:
            return 64

    def _nvidia_kda(**kw: Any):
        nvidia_calls.append(kw)
        return kw["q"], kw["initial_state"]

    nv_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
    nv_mod.chunk_kda_with_fused_gate = _nvidia_kda  # type: ignore[attr-defined]
    kimi_gdn = types.ModuleType("vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn")
    kimi_gdn.KimiGatedDeltaNetAttention = _MainKimiGDN  # type: ignore[attr-defined]
    bailing = types.ModuleType("vllm.model_executor.models.bailing_moe_v3")
    bailing.BailingMoeV3KimiDeltaAttention = _MainBailingKDA  # type: ignore[attr-defined]
    mods = {
        "vllm.models.kimi_k3.nvidia.ops.third_party.kda": nv_mod,
        "vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn": kimi_gdn,
        "vllm.model_executor.models.bailing_moe_v3": bailing,
    }

    monkeypatch.setattr(mod, "vllm_version_is", lambda _: False)
    with patch("importlib.import_module", side_effect=lambda n: mods[n]):
        mod.apply_patch()
        mod.apply_patch()

    assert getattr(nv_mod.chunk_kda_with_fused_gate, mod._KDA_CKPT_PATCH_ATTR, False) is True
    assert getattr(_MainKimiGDN.get_kv_cache_spec, mod._KDA_CKPT_PATCH_ATTR, False) is False

    opt_out_cfg = _align_cfg()
    opt_out_cfg.additional_config = {}
    with patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False):
        opt_out_kimi: Any = _MainKimiGDN("l0", opt_out_cfg)
        opt_in_kimi: Any = _MainKimiGDN("l1", _align_cfg())
        bailing_layer: Any = _MainBailingKDA()

    assert opt_out_kimi._ascend_internal_checkpoint_enabled is False
    assert opt_out_kimi._triton_checkpoint_spec is None
    assert opt_out_kimi.get_cache_checkpoint_alignment() is None
    assert opt_out_kimi.get_prefill_checkpoint_alignment() is None
    assert bailing_layer._ascend_internal_checkpoint_enabled is False
    assert bailing_layer._triton_checkpoint_spec is None
    assert bailing_layer.get_cache_checkpoint_alignment() is None
    assert bailing_layer.get_prefill_checkpoint_alignment() is None
    assert opt_in_kimi._ascend_internal_checkpoint_enabled is True
    assert opt_in_kimi.get_cache_checkpoint_alignment() == 64

    cu_mixed = torch.tensor([0, 1, 2, 66, 66, 194], dtype=torch.int32)
    orig_ckpt = SimpleNamespace(
        checkpoint_offsets=torch.tensor([64, 128], dtype=torch.int32),
        state_indices=torch.tensor([5, 9], dtype=torch.int64),
        offsets=[64, 128],
        query_lens=[64, 128],
    )
    meta = SimpleNamespace(
        num_prefills=2,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=194,
        spec_sequence_masks=None,
        non_spec_token_indx=None,
        non_spec_query_start_loc_cpu=cu_mixed,
        checkpoint=orig_ckpt,
    )
    fwd_meta.append(meta)
    ascend_calls: list[dict[str, Any]] = []

    def _record_ascend(**kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        ascend_calls.append(kw)
        return kw["q"], torch.ones((5, 2, 16, 16))

    mixed_qkv = torch.zeros((194, 32), dtype=torch.bfloat16)
    with (
        patch("vllm.forward_context.get_forward_context", return_value=SimpleNamespace(attn_metadata={"l1": meta})),
        patch("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=False),
        patch.object(mod, "ascend_chunk_kda_with_fused_gate", side_effect=_record_ascend),
        patch.object(mod, "export_kda_prefill_checkpoint") as mock_export,
    ):
        opt_in_kimi._forward(mixed_qkv, cu_mixed, None, None, mixed_qkv.view(1, 194, 2, 16))
        assert nvidia_calls == []
        assert upstream_export_calls == []
        assert mock_export.call_count == 1
        assert ascend_calls[0]["checkpoint_offsets"].tolist() == [0, 0, 64, 0, 128]
        expected_indices = [NULL_BLOCK_ID, NULL_BLOCK_ID, 5, NULL_BLOCK_ID, 9]
        assert mock_export.call_args.args[1].state_indices.tolist() == expected_indices
        assert meta.checkpoint is orig_ckpt
        should_raise = True
        with pytest.raises(RuntimeError, match="boom"):
            opt_in_kimi._forward(mixed_qkv, cu_mixed, None, None, mixed_qkv.view(1, 194, 2, 16))
        assert meta.checkpoint is orig_ckpt
        assert getattr(nv_mod.chunk_kda_with_fused_gate, mod._KDA_CKPT_HOOK_VAR_ATTR).get() is None

    assert mod._non_bool_int(True) == 0 and mod._non_bool_int(3) == 3
    uninspectable = object()
    fail_mods = _legacy_modules(lambda *a, **kw: None)
    fail_nv = fail_mods["vllm.models.kimi_k3.nvidia.ops.third_party.kda"]
    fail_gdn = fail_mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"]
    fail_nv.chunk_kda_with_fused_gate = uninspectable  # type: ignore[attr-defined]
    fail_gdn.chunk_kda_with_fused_gate = uninspectable  # type: ignore[attr-defined]
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: True)
    with patch("importlib.import_module", side_effect=lambda n: fail_mods[n]):
        mod.apply_patch()
    assert fail_nv.chunk_kda_with_fused_gate is uninspectable


class _FakeDevTensor(torch.Tensor):
    _fake_dev: Any = None
    _forbid_tolist: bool = False

    @property
    def device(self) -> Any:  # type: ignore[override]
        return self._fake_dev if self._fake_dev is not None else super().device

    def to(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
        if a and getattr(a[0], "type", None) == "npu":
            return self
        return super().to(*a, **kw)

    def tolist(self) -> Any:
        if self._forbid_tolist:
            raise AssertionError("unexpected D2H .tolist() sync")
        return super().tolist()


def test_align_checkpoint_rows_device_only_zero_pad() -> None:
    cu_dev = torch.tensor([0, 1, 2, 66, 66, 194], dtype=torch.int32).as_subclass(_FakeDevTensor)
    cu_dev._fake_dev = SimpleNamespace(type="npu", index=0)
    cu_dev._forbid_tolist = True
    ckpt = SimpleNamespace(
        checkpoint_offsets=torch.tensor([64, 128], dtype=torch.int32),
        state_indices=torch.tensor([5, 9], dtype=torch.int64),
        offsets=[64, 128],
        query_lens=[64, 128],
    )
    aligned = mod._align_checkpoint_rows(ckpt, 5, 2, False, cu_seqlens=cu_dev, cu_seqlens_cpu=None)
    assert aligned.checkpoint_offsets.tolist() == [0, 0, 64, 0, 128]
    assert aligned.state_indices.tolist() == [NULL_BLOCK_ID, NULL_BLOCK_ID, 5, NULL_BLOCK_ID, 9]
    assert aligned.offsets is None and aligned.query_lens is None

    # Missing compact rows (base_len=1 vs live mask [True, True, False]) must NOT map both
    # live requests to the same slot on either CPU or device-only paths.
    cu_two_live_cpu = torch.tensor([0, 64, 128, 128], dtype=torch.int32)
    cu_two_live_dev = cu_two_live_cpu.clone().as_subclass(_FakeDevTensor)
    cu_two_live_dev._fake_dev = SimpleNamespace(type="npu", index=0)
    cu_two_live_dev._forbid_tolist = True
    one_row_ckpt = SimpleNamespace(
        checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
        state_indices=torch.tensor([7], dtype=torch.int64),
        offsets=[64],
        query_lens=[64],
    )
    assert mod._align_checkpoint_rows(one_row_ckpt, 3, 0, False, cu_seqlens=cu_two_live_cpu) is None
    suppressed_missing = mod._align_checkpoint_rows(
        one_row_ckpt, 3, 0, False, cu_seqlens=cu_two_live_dev, cu_seqlens_cpu=None
    )
    assert suppressed_missing.checkpoint_offsets.tolist() == [0, 0, 0]
    assert suppressed_missing.state_indices.tolist() == [NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID]
    assert suppressed_missing.offsets is None and suppressed_missing.query_lens is None

    # Excess compact rows (base_len=2 vs live mask [True, False, False], and base_len > num_seqs)
    # must also be suppressed without D2H sync or partial exports.
    cu_one_live_cpu = torch.tensor([0, 64, 64, 64], dtype=torch.int32)
    cu_one_live_dev = cu_one_live_cpu.clone().as_subclass(_FakeDevTensor)
    cu_one_live_dev._fake_dev = SimpleNamespace(type="npu", index=0)
    cu_one_live_dev._forbid_tolist = True
    assert mod._align_checkpoint_rows(ckpt, 3, 0, False, cu_seqlens=cu_one_live_cpu) is None
    assert mod._align_checkpoint_rows(ckpt, 1, 0, False, cu_seqlens=torch.tensor([0, 64], dtype=torch.int32)) is None
    suppressed_excess = mod._align_checkpoint_rows(ckpt, 3, 0, False, cu_seqlens=cu_one_live_dev, cu_seqlens_cpu=None)
    assert suppressed_excess.checkpoint_offsets.tolist() == [0, 0, 0]
    assert suppressed_excess.state_indices.tolist() == [NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID]


def test_patch_kda_dispatch_compat_positional_raw_beta_out_opt_out_and_cached_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: False)
    orig_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    out_buf = torch.zeros((1, 64, 2, 16), dtype=torch.bfloat16)

    def _orig_nvidia_kda(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        orig_calls.append((args, kwargs))
        return args[0], torch.zeros((1, 2, 16, 16))

    def _positional_fwd(self: Any, mixed_qkv: Any, g1: Any, g2: Any, beta: Any, core_attn_out: Any):
        q = core_attn_out
        return mods["vllm.models.kimi_k3.nvidia.ops.third_party.kda"].chunk_kda_with_fused_gate(
            q,
            q,
            q,
            q,
            torch.zeros((1, q.shape[1], 2), dtype=torch.bfloat16),  # 5th positional = raw_beta
            torch.zeros((2,)),
            None,
            None,
            torch.zeros((g1.numel() - 1, 2, 16, 16)),
            True,
            None,
            True,
            g1,
            out_buf,
        )

    mods = _legacy_modules(_positional_fwd)
    nv_mod = mods["vllm.models.kimi_k3.nvidia.ops.third_party.kda"]
    nv_mod.chunk_kda_with_fused_gate = _orig_nvidia_kda  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"].chunk_kda_with_fused_gate = _orig_nvidia_kda  # type: ignore[attr-defined]

    def _import_mod(name: str) -> Any:
        if name not in mods:
            raise ImportError(name)
        return mods[name]

    with patch("importlib.import_module", side_effect=_import_mod):
        mod.apply_patch()

    # Opt-out / direct call delegates untouched to the original upstream implementation.
    q_t = torch.ones((1, 64, 2, 16), dtype=torch.bfloat16)
    cu_cpu = torch.tensor([0, 64], dtype=torch.int32)
    res_o, _ = nv_mod.chunk_kda_with_fused_gate(q_t, q_t, q_t, q_t, torch.zeros((1, 64, 2)), torch.zeros((2,)), None)
    assert res_o is q_t and len(orig_calls) == 1

    with patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False):
        layer_cls = mods["vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn"].KimiGatedDeltaNetAttention
        opt_out_cfg = _align_cfg()
        opt_out_cfg.additional_config = {}
        opt_out_layer = layer_cls("l_off", opt_out_cfg)
        opt_in_layer = layer_cls("l_on", _align_cfg())

    # Opt-out layer delegates to original implementation.
    opt_out_layer._forward(torch.zeros((64, 32), dtype=torch.bfloat16), cu_cpu, None, None, q_t)
    assert len(orig_calls) == 2

    # Active checkpoint layer translates 5th positional arg as raw_beta -> sigmoid(0)=0.5,
    # honors out buffer identity, and caches prebuilt_meta across layers with zero device .tolist().
    cu_dev = cu_cpu.clone().as_subclass(_FakeDevTensor)
    cu_dev._forbid_tolist = True
    meta = SimpleNamespace(
        num_prefills=1,
        num_decodes=0,
        num_decode_tokens=0,
        num_actual_tokens=64,
        spec_sequence_masks=None,
        non_spec_token_indx=None,
        non_spec_query_start_loc_cpu=cu_cpu,
        checkpoint=SimpleNamespace(
            checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
            state_indices=torch.tensor([3], dtype=torch.int64),
            offsets=[64],
            query_lens=[64],
        ),
    )
    # Also verify _resolve_cu_seqlens_cpu falls back to non_spec_prefill_metadata.chunk.cu_seqlens_host
    # when non_spec_query_start_loc_cpu is absent (without calling cu_dev.tolist()).
    host_only_meta = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(chunk=SimpleNamespace(cu_seqlens_host=(0, 64)))
    )
    resolved_host = mod._resolve_cu_seqlens_cpu(host_only_meta, cu_dev, 1, 0, False)
    assert resolved_host is not None and resolved_host.tolist() == [0, 64]
    captured_chunk_calls: list[dict[str, Any]] = []

    def _fake_chunk_kda(**kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        captured_chunk_calls.append(kw)
        out = kw["out"]
        assert out is out_buf
        out.fill_(1.0)
        return out, torch.ones((1, 2, 16, 16))

    import vllm_ascend.ops.triton.kda.kda as kda_triton

    mixed_qkv = torch.zeros((64, 32), dtype=torch.bfloat16)
    with (
        patch("vllm.forward_context.get_forward_context", return_value=SimpleNamespace(attn_metadata={"l_on": meta})),
        patch("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=False),
        patch.object(kda_triton, "apply_kda_gate", return_value=q_t),
        patch.object(kda_triton, "chunk_kda", side_effect=_fake_chunk_kda),
        patch.object(mod, "export_kda_prefill_checkpoint"),
    ):
        o1, _ = opt_in_layer._forward(mixed_qkv, cu_dev, None, None, q_t)
        o2, _ = opt_in_layer._forward(mixed_qkv, cu_dev, None, None, q_t)

    assert len(orig_calls) == 2 and len(captured_chunk_calls) == 2
    assert o1 is out_buf and o2 is out_buf
    # Positional raw_beta=0 must become sigmoid(0)=0.5, NOT raw 0.0.
    assert torch.allclose(captured_chunk_calls[0]["beta"], torch.full((1, 64, 2), 0.5))
    pre0, pre1 = captured_chunk_calls[0]["prebuilt_meta"], captured_chunk_calls[1]["prebuilt_meta"]
    assert pre0 is not None and pre0 is pre1
    assert pre0.chunk_indices_chunk64.tolist() == [[0, 0]] and pre0.chunk_offsets_chunk64.tolist() == [0, 1]
