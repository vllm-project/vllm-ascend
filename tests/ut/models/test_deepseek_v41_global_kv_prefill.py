# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for layer-pruned global-KV prefill foundation."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace as _NS
from typing import Any
from unittest.mock import MagicMock as _M
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheGroup

import vllm_ascend.ascend_config as ac_m
import vllm_ascend.attention.dsa_v41 as dsa41_m
import vllm_ascend.core.kv_cache_config_builder as builder_m
import vllm_ascend.core.kv_cache_interface as kvi_m
import vllm_ascend.models.deepseek_v41.cache_config as cc41
import vllm_ascend.models.deepseek_v41.model as m41
import vllm_ascend.platform as platform_m
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    legacy_manager_config,
)

_M41 = "vllm_ascend.models.deepseek_v41.model."
_PACKED = "vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache"


def _v41(**ov: Any) -> _NS:
    base = {"num_hidden_layers": 40, "kv_source_layer_ids": [0, 5, 10, 15, 20], "sliding_window": 128}
    return _NS(**(base | {"index_source_layer_ids": [0, 5, 10, 15, 20], "engram_layer_ids": [1, 15]} | ov))


def _vc(
    *,
    opt: Any = True,
    role: str | None = "kv_producer",
    kv_connector: str | None = "MooncakeConnectorV2",
    extra_config: Any = None,
    text: Any = None,
    archs: tuple[str, ...] = ("DeepseekV41ForCausalLM",),
    bounded_replay: bool = True,
    pp: int = 1,
    pcp: int = 1,
    dbo: bool = False,
    async_sched: bool = False,
    spec: Any = None,
    load_format: str = "safetensors",
) -> Any:
    kt = (
        None
        if role is None
        else _NS(
            kv_role=role,
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
            is_kv_producer=role != "kv_consumer",
            is_kv_consumer=role != "kv_producer",
        )
    )
    pc = _NS(
        pipeline_parallel_size=pp, prefill_context_parallel_size=pcp, decode_context_parallel_size=1, enable_dbo=dbo
    )
    mc = _NS(hf_config=text or _v41(), architectures=list(archs))
    return _NS(
        additional_config={} if opt is None else {"layer_pruned_kv_prefill": opt},
        kv_transfer_config=kt,
        model_config=mc,
        cache_config=_NS(swa_bounded_replay=bounded_replay),
        parallel_config=pc,
        scheduler_config=_NS(async_scheduling=async_sched),
        speculative_config=spec,
        load_config=_NS(load_format=load_format),
    )


def _patch_all(patches: dict[str, Any]) -> ExitStack:
    stack = ExitStack()
    for target, val in patches.items():
        stack.enter_context(patch(target, side_effect=val) if callable(val) else patch(target, return_value=val))
    return stack


def _group(layers: tuple[str, ...], spec: Any) -> KVCacheGroup:
    return KVCacheGroup(
        kv_cache_specs=dict.fromkeys(layers, spec),
        manager_config=legacy_manager_config(spec),
        block_size=spec.block_size,
    )


def test_config_and_native_partial_kv_handoff_descriptor() -> None:
    """Verify LayerPrunedKVPrefillConfig, native KVCacheGroup descriptor, and builder wiring."""
    assert ac_m.uses_layer_pruned_kv_prefill_handoff(_vc()) and ac_m.is_layer_pruned_kv_prefill_producer(_vc())
    assert not any(ac_m.is_layer_pruned_kv_prefill_producer(_vc(role=r)) for r in ("kv_both", "kv_consumer"))
    assert not ac_m.is_layer_pruned_kv_prefill_producer(_vc(opt=False))
    parse = ac_m.LayerPrunedKVPrefillConfig.from_additional_config
    assert parse({"layer_pruned_kv_prefill": True}).enabled
    assert parse({"layer_pruned_kv_prefill": {"enabled": True, "boundary_layer": 22}}).boundary_layer == 22
    bads = ({"enabled": False, "boundary_layer": 20}, {"enabled": True, "boundary_layer": True})
    for bad in (*bads, {"enabled": True, "boundary_layer": -1}, {"enabled": True, "unknown": 1}, 123):
        with pytest.raises(ValueError):
            parse({"layer_pruned_kv_prefill": bad})

    g_full = _group(("l0.long",), FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=64, dtype=torch.bfloat16))
    g_swa = _group(
        ("l0.swa",),
        SlidingWindowSpec(
            block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, sliding_window=128, bounded_replay=True
        ),
    )
    g_mamba = _group(("l0.mamba",), LegacyMambaSpec(shapes=((4, 8),), dtypes=(torch.bfloat16,), block_size=16))

    selected = kvi_m.select_partial_kv_transfer_groups([g_full, g_swa])
    assert [g.enable_kv_transfer for g in selected] == [True, False]
    desc = kvi_m.build_strict_partial_kv_handoff_descriptor(selected)
    assert desc.transferable_group_ids == (0,) and desc.rebuild_group_ids == (1,) and desc.block_size == 32
    assert desc.strict_outbound and desc.align_tokens(65) == 64
    with pytest.raises(ValueError):
        desc.align_tokens(-1)
    with pytest.raises(ValueError, match="Mamba"):
        kvi_m.build_strict_partial_kv_handoff_descriptor([g_full, g_mamba])

    assert kvi_m.resolve_partial_kv_handoff_descriptor(_NS(kv_cache_groups=selected)) == desc
    refiner = kvi_m.resolve_partial_kv_handoff_descriptor(_NS(kv_cache_groups=[g_full, g_swa]))
    assert refiner is not None and not refiner.strict_outbound and refiner.transferable_group_ids == (0,)
    assert kvi_m.resolve_partial_kv_handoff_descriptor(_NS(kv_cache_groups=[g_full, g_mamba])) is None

    kvc = _NS(kv_cache_groups=selected, kv_cache_tensors=[])
    with patch.object(builder_m, "plan_layerwise_cache_reuse", return_value=None):
        out = builder_m._attach_transfer_and_speculation_metadata(_vc(), kvc)
    assert out.partial_kv_handoff == desc and "partial_kv_handoff" in out.scheduler_metadata_fields


@pytest.mark.parametrize(
    ("kwargs", "packed", "match"),
    [
        ({"archs": ("Qwen3ForCausalLM",)}, False, "only supported for"),
        ({"role": None}, False, "requires kv_transfer_config"),
        ({"role": "kv_both"}, False, "dedicated kv_producer or kv_consumer"),
        ({"kv_connector": None}, False, "MooncakeConnectorV2"),
        ({"kv_connector": "MultiConnector"}, False, "MooncakeConnectorV2"),
        ({"kv_connector": "AscendStoreConnector"}, False, "MooncakeConnectorV2"),
        ({"extra_config": {"transfer_backend": "memfabric"}}, False, "memfabric"),
        ({"extra_config": "invalid"}, False, "mapping or None"),
        ({"bounded_replay": False}, False, "bounded replay"),
        ({"pp": 2}, False, "pipeline_parallel_size == 1"),
        ({"pcp": 2}, False, "prefill_context_parallel_size == 1"),
        ({"dbo": True}, False, "enable_dbo"),
        ({"async_sched": True}, False, "async_scheduling"),
        ({"spec": _NS(method="dspark")}, False, "speculative decoding"),
        ({"load_format": "sharded_state"}, False, "load_format"),
        ({"load_format": "runai_streamer_sharded"}, False, "load_format"),
        ({"text": _v41(sliding_window=0)}, False, "positive integer sliding_window"),
        ({}, True, "unpacked"),
    ],
)
def test_startup_gate_rejects_unsupported_configurations(kwargs: dict[str, Any], packed: bool, match: str) -> None:
    """Verify fail-closed startup domain validation across all unsupported boundaries."""
    with patch(_PACKED, return_value=packed), pytest.raises(ValueError, match=match):
        platform_m.validate_layer_pruned_kv_prefill_config(_vc(**kwargs))


def test_startup_gate_default_off_and_p1_handoff_guard() -> None:
    """Verify default-off is a no-op and valid P1 startup fails closed with NotImplementedError."""
    for disabled in (_vc(opt=None, archs=("Qwen3ForCausalLM",), role=None), _vc(opt=False, role=None)):
        platform_m._validate_layer_pruned_kv_prefill(disabled)

    valid_cfg = _vc()
    with patch(_PACKED, return_value=False):
        platform_m.validate_layer_pruned_kv_prefill_config(valid_cfg)
        with pytest.raises(NotImplementedError, match="runtime handoff is not yet wired"):
            platform_m._validate_layer_pruned_kv_prefill(valid_cfg)


def test_deepseek_v41_boundary_forward_and_write_kv() -> None:
    """Verify boundary derivation, SP write_kv, attn_metadata=None guard, and pruned forward."""
    asym = _v41(
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14, 30],
    )
    assert cc41.resolve_deepseek_v41_global_kv_boundary(asym) == 20
    assert cc41.resolve_deepseek_v41_global_kv_boundary(asym, requested_boundary=24) == 24
    for cfg, rb, pat in (
        (_v41(num_hidden_layers=1), None, "num_hidden_layers >= 2"),
        (_v41(index_source_layer_ids=[0, 5]), None, "cover all kv_source_layer_ids"),
        (_v41(kv_source_layer_ids=[0, 39], index_source_layer_ids=[0, 39]), None, "at least one"),
        (_v41(engram_layer_ids=[1, 20]), None, "Engram layer on boundary"),
        (asym, 19, "boundary_layer must be in"),
    ):
        with pytest.raises(ValueError, match=pat):
            cc41.resolve_deepseek_v41_global_kv_boundary(cfg, requested_boundary=rb)

    exec_ids: list[int] = []

    class _L:
        def __init__(self, idx: int) -> None:
            self.layer_idx, self.engram, self.wrote = idx, None, False

        def __call__(self, _p: Any, h: Any, pm: Any, *_a: Any, **_kw: Any) -> tuple[Any, Any]:
            exec_ids.append(self.layer_idx)
            return h, pm

        def write_kv(self, _h: Any, _pm: Any, pos: torch.Tensor, input_ids: Any = None) -> torch.Tensor:
            del input_ids
            self.wrote = True
            return torch.full((pos.shape[0], 8), 7.0)

    model: Any = m41.DeepseekV41Model.__new__(m41.DeepseekV41Model)
    model.config, model._global_kv_prefill_cut, model._global_kv_prefill_pruned = asym, 20, True
    model.use_sequence_parallel, model.hc_mult, model.start_layer, model.end_layer = False, 2, 0, 21
    model.decoder_replay_layers, model.decoder_replay_start, model.aux_hidden_state_layers = None, 21, ()
    model.engram_rotated, model.shared_attention_state, model.pp_cache_transport = False, _M(), None
    model.embed_input_ids = lambda ids: torch.zeros(ids.shape[0], 8)
    model.prepare_engram = lambda *_a, **_kw: ({}, torch.zeros(0, dtype=torch.bool))
    model.norm, model.layers = _M(side_effect=AssertionError("norm")), [_L(i) for i in range(21)]
    assert model.local_engram_layer_ids == (1, 14)
    with patch(f"{_M41}get_pp_group", return_value=_NS(world_size=1, is_first_rank=True, is_last_rank=True)):
        out = model.forward(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), None, global_kv_prefill=True)
        assert out.shape == (3, 8) and exec_ids == list(range(20)) and model.layers[20].wrote
        with pytest.raises(RuntimeError, match="cannot execute full-model forward"):
            model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]), None, global_kv_prefill=False)

    layer: Any = m41.DeepseekV41DecoderLayer.__new__(m41.DeepseekV41DecoderLayer)
    layer.use_sequence_parallel, layer.prefill_context_parallel_size = True, 1
    layer._prepare_attention_input, layer.self_attn = _M(return_value=(torch.ones(2, 8), None)), _NS(write_kv=_M())
    with patch(f"{_M41}sp_all_gather", return_value=torch.ones(4, 8)) as gm:
        assert layer.write_kv(torch.zeros(2, 2, 8), torch.zeros(2, 2), torch.arange(3)).shape == (3, 8)
    gm.assert_called_once()
    layer.self_attn.write_kv.assert_called_once()

    # Profile-run guard: attn_metadata is None during determine_available_memory() -> profile_run().
    mock_attn = _NS(v41_impl=_NS(_get_layer_metadata=_M(side_effect=AssertionError("should return early"))))
    fake_ctx = _NS(attn_metadata=None, no_compile_layers={"l20": mock_attn})
    with patch.object(dsa41_m, "get_forward_context", return_value=fake_ctx):
        dsa41_m.dsa_v41_write_kv(torch.zeros(2, 8), "l20")


def test_deepseek_v41_pruned_weight_loading(tmp_path: Any) -> None:
    """Verify pruned layers/norm/lm_head are filtered during safetensors weight loading."""
    from safetensors.torch import save_file
    from vllm.config import LoadConfig, set_current_vllm_config
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    orig_get_all = DefaultModelLoader.get_all_weights
    orig_flag = getattr(DefaultModelLoader, "_ascend_external_weight_filter", None)
    try:
        from vllm_ascend.patch.worker import patch_external_weight_filter

        patch_external_weight_filter.install()
        ws = {"model.embed_tokens.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        ws |= {"model.layers.21.mlp.weight": torch.full((4, 4), 2.0), "model.norm.weight": torch.full((4,), 4.0)}
        ws["lm_head.weight"] = torch.full((4, 4), 3.0)
        save_file(ws, tmp_path / "m.safetensors")
        cfg = _v41(vocab_size=4, hidden_size=4, num_attention_heads=1, n_routed_experts=0, n_shared_experts=0)
        cfg.num_nextn_predict_layers = 0
        lc = LoadConfig(load_format="safetensors")
        mc: Any = _NS(model=str(tmp_path), revision=None, hf_config=cfg, quantization=None, is_multimodal_model=False)
        mc.is_moe, mc.multimodal_config = False, None
        vc2: Any = _NS(model_config=mc, quant_config=None, attention_config=_NS(backend=None), load_config=lc)
        vc2.parallel_config = _NS(enable_expert_parallel=False, tensor_parallel_size=1)

        class _BB(torch.nn.Module):
            def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
                super().__init__()
                self._global_kv_prefill_pruned, self._global_kv_prefill_cut = True, 20
                self.has_engram, self.make_empty_intermediate_tensors = False, None
                self.embed_tokens = torch.nn.Embedding(4, 4)

        class _LM(m41.AscendDeepseekV41LLMForCausalLM):
            model_cls = _BB

            def set_moe_parameters(self) -> None:
                self.moe_layers: list[Any] = []
                self.num_redundant_experts = 0

        lm_p: dict[str, Any] = {
            f"{_M41}get_ascend_config": _NS(shared_engram=None),
            f"{_M41}normalize_deepseek_v41_config": cfg,
        }
        lm_p |= {
            f"{_M41}DeviceOperator.get_dsv41_packed_cache_ops": None,
            f"{_M41}get_pp_group": _NS(is_last_rank=True),
        }
        lm_p |= {f"{_M41}LogitsProcessor": torch.nn.Identity(), f"{_M41}fused_moe_make_expert_params_mapping": []}
        lm_p |= {f"{_M41}get_tensor_model_parallel_rank": 0, f"{_M41}get_tensor_model_parallel_world_size": 1}
        lm_p["vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method"] = None
        seen: list[str] = []

        def _rec(m_c: Any, mod: Any) -> Any:
            for name, tensor in orig(m_c, mod):
                seen.append(name)
                yield name, tensor

        with set_current_vllm_config(vc2), _patch_all(lm_p):
            lm = _LM(vllm_config=vc2)
            loader = DefaultModelLoader(lc)
            loader.enable_weights_track = True
            orig = loader.get_all_weights
            with patch.object(loader, "get_all_weights", side_effect=_rec):
                loader.load_weights(lm, mc)
        assert lm.filter_unused_checkpoint_weights and set(seen) == {"model.embed_tokens.weight"}
        torch.testing.assert_close(lm.model.embed_tokens.weight, ws["model.embed_tokens.weight"])
    finally:
        DefaultModelLoader.get_all_weights = orig_get_all
        if orig_flag is None:
            if hasattr(DefaultModelLoader, "_ascend_external_weight_filter"):
                delattr(DefaultModelLoader, "_ascend_external_weight_filter")
        else:
            DefaultModelLoader._ascend_external_weight_filter = orig_flag
