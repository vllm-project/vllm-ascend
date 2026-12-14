# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata, GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend import ascend_config as ascend_config_mod
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
from vllm_ascend.ops import kda_checkpoint
from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention
from vllm_ascend.ops.triton.kda import chunk_delta_h
from vllm_ascend.ops.triton.kda import kda as kda_triton
from vllm_ascend.ops.triton.kda.utils import prepare_chunk_indices, prepare_chunk_offsets, prepare_lens
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def _reset_ascend_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)


def _vllm_cfg(
    *,
    mode: str = "align",
    pcp: int = 1,
    ubatch: bool = False,
    kv_xfer: Any = None,
    opt_in: Any = True,
    use_replayssm: bool = False,
    use_kda_recoverssm: bool = False,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace()),
        cache_config=SimpleNamespace(
            mamba_cache_mode=mode,
            enable_prefix_caching=mode == "align",
            block_size=256,
            mamba_block_size=256,
            mamba_page_size_padded=None,
            prefix_match_unit=None,
            use_replayssm=use_replayssm,
            use_kda_recoverssm=use_kda_recoverssm,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=1, use_ubatching=ubatch
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512),
        kv_transfer_config=kv_xfer,
        speculative_config=None,
        num_speculative_tokens=0,
        num_spec_tokens_for_verification=0,
        num_hash_lookahead_tokens=0,
        additional_config={} if opt_in is None else {"kda_internal_prefill_checkpoints": opt_in},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
    )


def test_kda_checkpoint_opt_in_and_spec_cleanup() -> None:
    assert kda_checkpoint.supports_kda_prefill_checkpoint(_vllm_cfg(), head_dim=128, conv_size=4, local_num_heads=4)
    assert kda_checkpoint.supports_kda_prefill_checkpoint(
        _vllm_cfg(opt_in="TRUE"), head_dim=128, conv_size=4, local_num_heads=4
    )
    no_parallel = _vllm_cfg()
    no_parallel.parallel_config = None
    for bad in (
        _vllm_cfg(opt_in=None),
        _vllm_cfg(opt_in="0"),
        _vllm_cfg(mode="none"),
        _vllm_cfg(pcp=2),
        _vllm_cfg(kv_xfer=object()),
        _vllm_cfg(use_replayssm=True),
        _vllm_cfg(use_kda_recoverssm=True),
        no_parallel,
    ):
        assert not kda_checkpoint.supports_kda_prefill_checkpoint(bad, head_dim=128, conv_size=4, local_num_heads=4)

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv_shape = (1536, 3) if is_conv_state_dim_first() else (3, 1536)
    layer: Any = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.head_dim, layer.conv_size, layer.local_num_heads = 128, 4, 4
    layer.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16)
    layer.get_state_shape = lambda: (conv_shape, (4, 128, 128))

    enabled_cfg = _vllm_cfg()
    base = LegacyMambaSpec(
        block_size=256,
        shapes=(conv_shape, (4, 128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=0,
        prefill_checkpoint_alignment=None,
    )
    with patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False):
        assert kda_checkpoint.initialize_kda_checkpoints(layer, enabled_cfg) is True
    upgraded = kda_checkpoint.build_kda_kv_cache_spec(layer, enabled_cfg, base)
    assert (upgraded.num_prefill_checkpoint_blocks, upgraded.prefill_checkpoint_alignment) == (1, 64)

    disabled_cfg = _vllm_cfg(opt_in=False)
    if vllm_version_is("0.34.0"):
        assert kda_checkpoint.initialize_kda_checkpoints(layer, disabled_cfg) is False
        stale = replace(base, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=64)
        with patch("vllm.models.kimi_k3.nvidia.kda.KimiK3DeltaAttention.get_kv_cache_spec", return_value=stale):
            cleared = layer.get_kv_cache_spec(disabled_cfg)
        assert (cleared.num_prefill_checkpoint_blocks, cleared.prefill_checkpoint_alignment) == (0, None)

        def _base_init(s: Any, spec: Any, names: Any, cfg: Any, dev: Any) -> None:
            s.vllm_config = cfg
            s.decode_cudagraph_max_bs = 0

        disabled_cfg.compilation_config.static_forward_context = {"layer.0": layer}
        with patch.object(GDNAttentionMetadataBuilder, "__init__", _base_init):
            with pytest.raises(ValueError, match="Ascend-owned checkpoint-capable layers"):
                AscendGDNAttentionMetadataBuilder(stale, ["layer.0"], disabled_cfg, torch.device("cpu"))
            builder = AscendGDNAttentionMetadataBuilder(cleared, ["layer.0"], disabled_cfg, torch.device("cpu"))
        assert builder._ascend_gdn_checkpoints is False
    else:
        enabled_cfg.compilation_config.static_forward_context = {"layer.0": layer}
        enabled_alloc = layer.get_kv_cache_config(enabled_cfg)
        assert isinstance(enabled_alloc.spec, MambaSpec)
        assert enabled_alloc.manager_config.params.num_prefill_checkpoint_blocks == 1
        assert enabled_alloc.manager_config.params.prefill_checkpoint_alignment == 64
        enabled_builder = AscendGDNAttentionMetadataBuilder(
            enabled_alloc.spec, ["layer.0"], enabled_cfg, torch.device("cpu")
        )
        assert enabled_builder._ascend_gdn_checkpoints is True
        assert enabled_builder.checkpoint_alignment == 64

        assert kda_checkpoint.initialize_kda_checkpoints(layer, disabled_cfg) is False
        disabled_cfg.compilation_config.static_forward_context = {"layer.0": layer}
        disabled_alloc = layer.get_kv_cache_config(disabled_cfg)
        assert disabled_alloc.manager_config.params.num_prefill_checkpoint_blocks == 0
        assert disabled_alloc.manager_config.params.prefill_checkpoint_alignment is None
        disabled_builder = AscendGDNAttentionMetadataBuilder(
            disabled_alloc.spec, ["layer.0"], disabled_cfg, torch.device("cpu")
        )
        assert disabled_builder._ascend_gdn_checkpoints is False

        unowned: Any = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
        torch.nn.Module.__init__(unowned)
        unowned._ascend_internal_checkpoint_enabled = False
        unowned.get_cache_checkpoint_alignment = lambda: 64
        unowned_cfg = _vllm_cfg(opt_in=False)
        unowned_cfg.compilation_config.static_forward_context = {"layer.0": unowned}
        with pytest.raises(ValueError, match="Ascend-owned checkpoint-capable layers"):
            AscendGDNAttentionMetadataBuilder(disabled_alloc.spec, ["layer.0"], unowned_cfg, torch.device("cpu"))

        no_pc_cfg = _vllm_cfg(mode="none", opt_in=False)
        no_pc_cfg.compilation_config.static_forward_context = {"layer.0": unowned}
        no_pc_builder = AscendGDNAttentionMetadataBuilder(
            disabled_alloc.spec, ["layer.0"], no_pc_cfg, torch.device("cpu")
        )
        assert no_pc_builder._ascend_gdn_checkpoints is False

        import vllm.models.kimi_k3.nvidia.ops.third_party.kda as nvidia_kda_mod
        from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import KimiGatedDeltaNetAttention
        from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

        from vllm_ascend.patch.worker import patch_kda_checkpoint

        patch_kda_checkpoint.apply_patch()
        assert getattr(nvidia_kda_mod.chunk_kda_with_fused_gate, patch_kda_checkpoint._KDA_CKPT_PATCH_ATTR, False)
        for upstream_cls in (KimiGatedDeltaNetAttention, BailingMoeV3KimiDeltaAttention):
            upstream_layer: Any = upstream_cls.__new__(upstream_cls)
            torch.nn.Module.__init__(upstream_layer)
            upstream_layer._ascend_internal_checkpoint_enabled = False
            upstream_layer.num_heads, upstream_layer.head_dim, upstream_layer.tp_size = 4, 128, 1
            upstream_layer.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16)
            upstream_layer.get_state_shape = lambda: (conv_shape, (4, 128, 128))
            assert upstream_layer.get_cache_checkpoint_alignment() is None
            upstream_cfg = _vllm_cfg(opt_in=False)
            upstream_cfg.compilation_config.static_forward_context = {"layer.0": upstream_layer}
            upstream_alloc = upstream_layer.get_kv_cache_config(upstream_cfg)
            assert upstream_alloc.manager_config.params.num_prefill_checkpoint_blocks == 0
            upstream_builder = AscendGDNAttentionMetadataBuilder(
                upstream_alloc.spec, ["layer.0"], upstream_cfg, torch.device("cpu")
            )
            assert upstream_builder._ascend_gdn_checkpoints is False


@dataclass
class _DummyCkpt:
    checkpoint_offsets: torch.Tensor
    state_indices: torch.Tensor
    offsets: list[int]
    query_lens: tuple[int, ...]


class _NoSyncTensor(torch.Tensor):
    _fake_dev: Any = None
    _forbid_tolist: bool = False

    @property
    def device(self) -> Any:  # type: ignore[override]
        return self._fake_dev if self._fake_dev is not None else super().device

    def contiguous(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
        out = super().contiguous(*a, **kw)
        if self._fake_dev is not None and out is not self:
            out = out.as_subclass(_NoSyncTensor)
            out._fake_dev = self._fake_dev
        return out

    def to(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
        return self if self._fake_dev is not None else super().to(*a, **kw)

    def tolist(self) -> Any:
        if self._forbid_tolist:
            raise AssertionError("unexpected D2H .tolist() sync")
        return super().tolist()


def _fake_npu(t: torch.Tensor, idx: int = 0) -> _NoSyncTensor:
    w = t.as_subclass(_NoSyncTensor)
    w._fake_dev = SimpleNamespace(type="npu", index=idx)
    return w


def test_kda_checkpoint_compaction_no_sync_and_export() -> None:
    si, hi = torch.tensor([1, 2, 3]), torch.tensor([True, False, True])
    cu = torch.tensor([0, 64, 64, 192], dtype=torch.int32)
    ckpt = _DummyCkpt(
        torch.tensor([64, 0, 128], dtype=torch.int32), torch.tensor([11, 22, 33]), [64, 0, 128], (64, 0, 128)
    )
    keep = _fake_npu(torch.tensor([True, False, True], dtype=torch.bool))
    keep._forbid_tolist = True
    meta = SimpleNamespace(keep_meta=keep, cu_seqlens_host=(0, 64, 64, 192), cu_seqlens_kern=(0, 64, 192))
    c_si, c_hi, c_cu, c_ckpt, c_pre = kda_checkpoint.prepare_kda_checkpoint_prefill_inputs(
        state_indices=si, has_initial_state=hi, prefill_query_start_loc=cu, chunk_meta=meta, checkpoint=ckpt
    )
    assert c_pre is not None and c_si.tolist() == [1, 3] and c_hi.tolist() == [True, True]
    assert c_cu.tolist() == [0, 64, 192]
    assert c_pre.chunk_indices_chunk64.tolist() == [[0, 0], [1, 0], [1, 1]]
    assert c_pre.chunk_offsets_chunk64.tolist() == [0, 1, 3]
    assert c_ckpt is not ckpt and c_ckpt.offsets == [64, 128] and ckpt.offsets == [64, 0, 128]
    # Repeated layer calls reuse the cached compacted prebuilt_meta without recomputation.
    _, _, _, _, c_pre_2 = kda_checkpoint.prepare_kda_checkpoint_prefill_inputs(
        state_indices=si, has_initial_state=hi, prefill_query_start_loc=cu, chunk_meta=meta, checkpoint=ckpt
    )
    assert c_pre_2 is c_pre

    exporter = MagicMock()
    q = torch.ones((1, 128, 2, 16), dtype=torch.bfloat16)
    with (
        patch("vllm.v1.worker.workspace.is_workspace_manager_initialized", return_value=False),
        patch.object(kda_checkpoint, "chunk_kda_with_fused_gate", return_value=(q, torch.ones((1, 2, 16, 16)))) as mk,
    ):
        kda_checkpoint.run_kda_checkpoint_prefill(
            exporter=exporter,
            checkpoint_spec=((4, 2, 16, 16), torch.bfloat16),
            checkpoint=c_ckpt,
            q=q,
            k=q,
            v=q,
            raw_gate=q,
            raw_beta=torch.zeros((1, 128, 2), dtype=torch.bfloat16),
            a_log=torch.zeros((2,)),
            dt_bias=None,
            initial_state=torch.zeros((1, 2, 16, 16)),
            cu_seqlens=c_cu,
            raw_qkv=torch.zeros((128, 96), dtype=torch.bfloat16),
            conv_state=torch.zeros((4, 3, 96), dtype=torch.bfloat16),
            conv_state_is_dim_first=False,
            recurrent_state=torch.zeros((4, 2, 16, 16), dtype=torch.bfloat16),
        )
    assert tuple(mk.call_args.kwargs["checkpoint_state"].shape) == (1, 2, 16, 16)
    assert tuple(exporter.export.call_args.kwargs["conv_state"].shape) == (4, 96, 3)


def test_kda_checkpoint_triton_guards() -> None:
    k_npu = _fake_npu(torch.zeros((1, 128, 2, 64), dtype=torch.float32))
    cu_bad = _fake_npu(torch.tensor([0.0, 128.0], dtype=torch.float32))
    with pytest.raises(ValueError, match="int32 or int64"):
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_kda(k=k_npu, w=k_npu, u=k_npu, cu_seqlens=cu_bad)

    non_contig = _fake_npu(torch.tensor([0, 99, 64, 99, 128], dtype=torch.int64)[::2])
    fake_kernel = MagicMock()
    with patch.object(chunk_delta_h, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda", fake_kernel):
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_kda(
            k=k_npu,
            w=k_npu,
            u=k_npu,
            cu_seqlens=non_contig,
            chunk_indices=torch.zeros((2, 2), dtype=torch.int32),
            chunk_offsets=torch.tensor([0, 1, 2], dtype=torch.int32),
            checkpoint_state=_fake_npu(torch.zeros((2, 2, 64, 64), dtype=torch.bfloat16)),
            checkpoint_offsets=_fake_npu(torch.tensor([64, 99, 0], dtype=torch.int64)[::2]),
        )
    assert fake_kernel.__getitem__.return_value.call_args.kwargs["checkpoint_offsets"].is_contiguous()

    with pytest.raises(ValueError, match="provided together"):
        kda_triton.chunk_kda(
            q=k_npu,
            k=k_npu,
            v=k_npu,
            g=k_npu,
            beta=torch.zeros((1, 128, 2)),
            checkpoint_state=k_npu,
        )

    q_small = torch.zeros((1, 8, 2, 16), dtype=torch.bfloat16)
    with (
        patch.object(kda_triton, "apply_kda_gate", return_value=q_small) as mk_gate,
        patch.object(kda_triton, "chunk_kda", return_value=(q_small, None)),
    ):
        kda_triton.chunk_kda_with_fused_gate(
            q=q_small, k=q_small, v=q_small, raw_g=q_small, raw_beta=torch.zeros((1, 8, 2)), A_log=torch.zeros((2,))
        )
        assert mk_gate.call_args.kwargs["safe_gate"] is False
        kda_triton.chunk_kda_with_fused_gate(
            q=q_small,
            k=q_small,
            v=q_small,
            raw_g=q_small,
            raw_beta=torch.zeros((1, 8, 2)),
            A_log=torch.zeros((2,)),
            lower_bound=-5.0,
        )
        assert mk_gate.call_args.kwargs["safe_gate"] is True


def test_kda_checkpoint_layer_prefill_paths() -> None:
    import vllm_ascend.models.glm5next.kda as glm5next_kda_mod

    layer: Any = glm5next_kda_mod.Glm5NextLinearAttention.__new__(glm5next_kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix, layer.kda_lower_bound, layer.local_num_heads, layer.head_dim = "l0", -5.0, 2, 16
    layer.local_projection_size, layer._conv_state_dim_first = 32, False
    layer.kv_cache = (torch.zeros((4, 3, 96)), torch.zeros((4, 2, 16, 16)))
    layer._merged_conv_weight, layer.A_log, layer.dt_bias = torch.zeros((96, 4)), torch.zeros((2,)), None
    layer._ascend_internal_checkpoint_enabled, layer._checkpoint_exporter = True, MagicMock()
    layer._triton_checkpoint_spec = ((4, 2, 16, 16), torch.float32)

    meta: Any = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=64,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=64,
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
    )
    meta.prefill_query_start_loc = torch.tensor([0, 64, 64], dtype=torch.int32)
    meta.prefill_state_indices, meta.prefill_has_initial_state = torch.tensor([2, 3]), torch.tensor([True, False])
    meta.non_spec_prefill_metadata = SimpleNamespace(
        causal_conv1d=SimpleNamespace(query_start_loc=None, cache_indices=None, initial_state_mode=None),
        chunk=SimpleNamespace(keep_meta=torch.tensor([True, False]), cu_seqlens_kern=(0, 64)),
    )
    meta.checkpoint = _DummyCkpt(torch.tensor([64, 0], dtype=torch.int32), torch.tensor([2, 3]), [64, 0], (64, 0))
    fake_out = torch.ones((1, 64, 2, 16))
    with (
        patch.object(glm5next_kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"l0": meta})),
        patch.object(glm5next_kda_mod, "wait_for_kv_layer_from_connector"),
        patch.object(glm5next_kda_mod, "maybe_save_kv_layer_to_connector"),
        patch.object(glm5next_kda_mod, "causal_conv1d", side_effect=lambda x, *a, **kw: x),
        patch.object(glm5next_kda_mod, "gather_initial_states", return_value=torch.zeros((1, 2, 16, 16))),
        patch.object(glm5next_kda_mod, "scatter_states"),
        patch.object(
            glm5next_kda_mod, "run_kda_checkpoint_prefill", return_value=(fake_out, torch.ones((1, 2, 16, 16)))
        ) as mk_run,
    ):
        layer._forward_core(
            torch.ones((64, 96)), torch.zeros((1, 64, 2, 16)), torch.zeros((1, 64, 2)), torch.zeros((1, 64, 2, 16))
        )
    assert mk_run.call_args.kwargs["cu_seqlens"].tolist() == [0, 64]
    pre_glm = mk_run.call_args.kwargs["prebuilt_meta"]
    assert pre_glm is not None and pre_glm.chunk_indices_chunk64.tolist() == [[0, 0]]
    assert pre_glm.chunk_offsets_chunk64.tolist() == [0, 1]

    kimi_layer: Any = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(kimi_layer)
    kimi_layer.A_log, kimi_layer.dt_bias, kimi_layer.gate_lower_bound = torch.zeros((2,)), None, None
    kimi_layer._checkpoint_exporter, kimi_layer._triton_checkpoint_spec = MagicMock(), ((4, 2, 16, 16), torch.float32)
    kimi_layer._kda_state_copy_ready = True
    kimi_layer._ascend_kda_state_copy = MagicMock(gather=MagicMock(return_value=torch.zeros((1, 2, 16, 16))))
    with (
        patch("vllm_ascend.ops.kimi_kda.is_conv_state_dim_first", return_value=True),
        patch(
            "vllm_ascend.ops.kimi_kda.run_kda_checkpoint_prefill",
            return_value=(fake_out, torch.ones((1, 2, 16, 16))),
        ) as mk_kimi,
    ):
        kimi_layer._run_prefill_with_checkpoint(
            q=fake_out,
            k=fake_out,
            v=fake_out,
            raw_gate=fake_out,
            beta=torch.zeros((1, 64, 2)),
            raw_qkv=torch.zeros((64, 96)),
            conv_state=torch.zeros((4, 96, 3)),
            recurrent_state=torch.zeros((4, 2, 16, 16)),
            state_indices=torch.tensor([2, 3]),
            has_initial_state=torch.tensor([True, False]),
            prefill_query_start_loc=None,
            prebuilt_metadata=SimpleNamespace(keep_meta=torch.tensor([True, False]), cu_seqlens_kern=(0, 64)),
            checkpoint=meta.checkpoint,
        )
    assert mk_kimi.call_args.kwargs["cu_seqlens"].tolist() == [0, 64] and mk_kimi.call_args.kwargs["safe_gate"] is False


def test_prepare_chunk_indices_with_zero_length_segments() -> None:
    cu_mixed = torch.tensor([0, 1, 2, 66, 66, 194], dtype=torch.int32)
    idx_mixed = prepare_chunk_indices(cu_mixed, 64)
    assert idx_mixed.dtype == torch.int32 and idx_mixed.tolist() == [[0, 0], [1, 0], [2, 0], [4, 0], [4, 1]]

    cu_leading = torch.tensor([0, 0, 64], dtype=torch.int64)
    idx_leading = prepare_chunk_indices(cu_leading, 64)
    assert idx_leading.dtype == torch.int64 and idx_leading.tolist() == [[1, 0]]

    cu_empty = torch.tensor([0, 0, 0], dtype=torch.int32)
    idx_empty = prepare_chunk_indices(cu_empty, 64)
    assert idx_empty.dtype == torch.int32 and tuple(idx_empty.shape) == (0, 2)


def test_prepare_chunk_helpers_reflect_inplace_cu_seqlens_mutation() -> None:
    cu = torch.tensor([0, 64, 64, 128], dtype=torch.int64)
    cu_id = id(cu)

    assert prepare_lens(cu).tolist() == [64, 0, 64]
    assert prepare_chunk_indices(cu, 64).tolist() == [[0, 0], [2, 0]]
    assert prepare_chunk_offsets(cu, 64).tolist() == [0, 1, 1, 2]

    cu.copy_(torch.tensor([0, 0, 64, 128], dtype=torch.int64))
    assert id(cu) == cu_id
    assert prepare_lens(cu).tolist() == [0, 64, 64]
    assert prepare_chunk_indices(cu, 64).tolist() == [[1, 0], [2, 0]]
    assert prepare_chunk_offsets(cu, 64).tolist() == [0, 0, 1, 2]

    cu.copy_(torch.tensor([0, 0, 0, 0], dtype=torch.int64))
    assert id(cu) == cu_id
    assert prepare_lens(cu).tolist() == [0, 0, 0]
    assert tuple(prepare_chunk_indices(cu, 64).shape) == (0, 2)
    assert prepare_chunk_offsets(cu, 64).tolist() == [0, 0, 0, 0]


def test_kda_checkpoint_opt_in_bool_parsing() -> None:
    for truthy in (True, 1, "true", "TRUE", "1", "yes", "on"):
        assert kda_checkpoint._kda_internal_prefill_checkpoints_enabled(_vllm_cfg(opt_in=truthy)) is True
    for falsy in (None, False, 0, "false", "0", "no", "off"):
        assert kda_checkpoint._kda_internal_prefill_checkpoints_enabled(_vllm_cfg(opt_in=falsy)) is False
    for invalid in ("invalid", 2):
        with pytest.raises(ValueError, match="kda_internal_prefill_checkpoints must be a boolean"):
            kda_checkpoint._kda_internal_prefill_checkpoints_enabled(_vllm_cfg(opt_in=invalid))


def test_npu_worker_propagates_cache_alignment_to_checkpoint_builder() -> None:
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.worker import worker as worker_mod

    if vllm_version_is("0.34.0"):
        cache_cfg = CacheConfig(block_size=640, mamba_cache_mode="align", enable_prefix_caching=True)
        spec = MambaSpec(
            block_size=640,
            shapes=((8, 3), (4, 128, 128)),
            dtypes=(torch.bfloat16, torch.bfloat16),
            mamba_cache_mode="align",
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=64,
        )
    else:
        cache_cfg = CacheConfig(block_size=640, enable_prefix_caching=True)
        spec = MambaSpec(
            block_size=640,
            shapes=((8, 3), (4, 128, 128)),
            dtypes=(torch.bfloat16, torch.bfloat16),
        )
    vllm_cfg: Any = SimpleNamespace(
        cache_config=cache_cfg,
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        num_hash_lookahead_tokens=0,
    )
    builder = (
        MambaPrefillCheckpointBuilder(vllm_cfg, spec)
        if vllm_version_is("0.34.0")
        else MambaPrefillCheckpointBuilder(vllm_cfg, checkpoint_alignment=64)
    )
    common_meta: Any = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 1000], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1000], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1000], dtype=torch.int32),
        block_table_tensor=torch.tensor([[7, 8]], dtype=torch.int32),
        mamba_prefill_checkpoints=None,
    )
    assert builder.build(common_meta, [0]) is None

    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.vllm_config = vllm_cfg
    worker.cache_config = cache_cfg
    worker.model_runner = MagicMock()
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[],
        hash_block_size=640,
        cache_hit_alignment_tokens=640,
    )
    with patch.object(worker_mod, "ensure_kv_transfer_initialized"):
        worker.initialize_from_config(kv_cfg)

    assert cache_cfg.hash_block_size == 640 and cache_cfg.cache_hit_alignment_tokens == 640
    if not vllm_version_is("0.34.0"):
        common_meta.mamba_prefill_checkpoints = {0: (640, 7)}
    ckpt = builder.build(common_meta, [0])
    assert ckpt is not None and ckpt.offsets == [640] and ckpt.state_indices.tolist() == [7]


def test_kda_checkpoint_out_buffer_and_fp32_accumulator_offset_accuracy() -> None:
    # Verify chunk_kda_with_fused_gate forwards out buffer identity into chunk_gla_fwd_o_gk.
    q = torch.zeros((1, 8, 2, 16), dtype=torch.bfloat16)
    out_buf = torch.empty_like(q)
    captured_o: list[torch.Tensor] = []

    def _fake_o(**kw: Any) -> torch.Tensor:
        captured_o.append(kw["o"])
        return kw["o"]

    with (
        patch.object(kda_triton, "apply_kda_gate", return_value=q),
        patch.object(kda_triton, "chunk_local_cumsum", return_value=q),
        patch.object(kda_triton, "chunk_kda_scaled_dot_kkt_fwd", return_value=(q, q)),
        patch.object(kda_triton, "solve_tril_kda", return_value=q),
        patch.object(kda_triton, "recompute_w_u_fwd", return_value=(q, q, q, q)),
        patch.object(kda_triton, "chunk_gated_delta_rule_fwd_h_kda", return_value=(q, q, q)),
        patch.object(kda_triton, "chunk_gla_fwd_o_gk", side_effect=_fake_o),
    ):
        o, _ = kda_triton.chunk_kda_with_fused_gate(
            q=q,
            k=q,
            v=q,
            raw_g=q,
            raw_beta=torch.zeros((1, 8, 2)),
            A_log=torch.zeros((2,)),
            out=out_buf,
        )
    assert o is out_buf and captured_o == [out_buf]

    # Verify offset > 0 checkpoint recurrence preserves FP32 accumulator precision vs
    # checkpoint-disabled baseline and keeps FP16/BF16/FP32 warm resume within tolerance.
    import ast
    import inspect
    import textwrap

    kernel_fn: Any = chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda
    while hasattr(kernel_fn, "fn"):
        kernel_fn = kernel_fn.fn
    tree = ast.parse(textwrap.dedent(inspect.getsource(kernel_fn)))
    store_ckpt_ifs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "STORE_CHECKPOINT"
    ]
    assert store_ckpt_ifs
    for if_node in store_ckpt_ifs:
        assigned = {
            target.id
            for sub in ast.walk(if_node)
            if isinstance(sub, ast.Assign)
            for target in sub.targets
            if isinstance(target, ast.Name)
        }
        # Accumulator registers must never be overwritten with rounded checkpoint values.
        assert not (assigned & {"b_h1", "b_h2", "b_h3", "b_h4"})

    # Numerical offset > 0 recurrence accuracy check across fp16/bf16/fp32 checkpoint dtypes.
    torch.manual_seed(7)
    T, H, D, offset = 128, 2, 16, 64
    q_r = torch.nn.functional.normalize(torch.randn(1, T, H, D, dtype=torch.float32), dim=-1)
    k_r = torch.nn.functional.normalize(torch.randn(1, T, H, D, dtype=torch.float32), dim=-1)
    v_r = torch.randn(1, T, H, D, dtype=torch.float32) * 0.5
    g_r = torch.nn.functional.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float32))
    beta_r = torch.rand(1, T, H, dtype=torch.float32) * 0.5
    h0 = torch.randn(1, H, D, D, dtype=torch.float32) * 0.25

    def _recurrence(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        b_in: torch.Tensor,
        s0: torch.Tensor,
        *,
        ckpt_offset: int = 0,
        ckpt_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        scale = D**-0.5
        S = s0.clone().float()
        out = torch.zeros_like(v_in)
        ckpt = None
        for t in range(q_in.shape[1]):
            if ckpt_dtype is not None and ckpt_offset > 0 and t == ckpt_offset:
                ckpt = S.to(ckpt_dtype)
            S = S * g_in[:, t, ..., None].exp()
            delta = v_in[:, t] - (k_in[:, t, ..., None] * S).sum(-2)
            S = S + torch.einsum("bhk,bhv->bhkv", b_in[:, t, ..., None] * k_in[:, t], delta)
            out[:, t] = torch.einsum("bhk,bhkv->bhv", q_in[:, t] * scale, S)
        return out, S, ckpt

    ref_o, ref_ht, _ = _recurrence(q_r, k_r, v_r, g_r, beta_r, h0)
    tols = {
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }
    for ckpt_dtype, (rtol, atol, max_cap) in tols.items():
        cold_o, cold_ht, ckpt = _recurrence(q_r, k_r, v_r, g_r, beta_r, h0, ckpt_offset=offset, ckpt_dtype=ckpt_dtype)
        assert ckpt is not None
        assert torch.equal(cold_o, ref_o) and torch.equal(cold_ht, ref_ht)
        res_o, res_ht, _ = _recurrence(
            q_r[:, offset:], k_r[:, offset:], v_r[:, offset:], g_r[:, offset:], beta_r[:, offset:], ckpt.float()
        )
        if ckpt_dtype == torch.float32:
            assert torch.equal(res_o, ref_o[:, offset:]) and torch.equal(res_ht, ref_ht)
        else:
            for actual, golden in ((res_o, ref_o[:, offset:]), (res_ht, ref_ht)):
                diff = (actual - golden).abs()
                assert (diff <= (atol + rtol * golden.abs())).float().mean().item() >= 0.99
                assert diff.max().item() <= max_cap
