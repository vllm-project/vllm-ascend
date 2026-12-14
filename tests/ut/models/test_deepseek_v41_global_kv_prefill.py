# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for DeepSeek-V4.1 Layer-Pruned Global-KV Prefill."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import (
    LayerPrunedKVPrefillConfig,
    SharedEngramConfig,
    is_layer_pruned_kv_prefill_producer,
    uses_layer_pruned_kv_prefill_handoff,
)
from vllm_ascend.attention.context_parallel.dsa_v41_cp import (
    AscendDSAV41PCPImpl,
    AscendDSAV41PCPMetadata,
    V41PCPC2Metadata,
)
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41Metadata,
    DeepseekV41CompressorMetadata,
    DeepseekV41IndexerMetadata,
    DeepseekV41LayerMetadata,
    dsa_v41_write_kv,
)
from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl
from vllm_ascend.core.kv_cache_interface import LayerPrunedKVHandoffCapability
from vllm_ascend.models.deepseek_v41.cache_config import (
    DEEPSEEK_V41_LAYER_PRUNED_KV_HANDOFF_CAPABILITY,
    resolve_deepseek_v41_global_kv_boundary,
)
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41DecoderLayer,
    DeepseekV41Model,
    _is_global_kv_prefill_pruned_weight,
    _resolve_global_kv_prefill_cut,
)
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

_NS = SimpleNamespace
_DSA = "vllm_ascend.attention.dsa_v41."
_PACKED = "vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache"


def _v41_cfg(**ov: Any) -> SimpleNamespace:
    base = {
        "num_hidden_layers": 40,
        "kv_source_layer_ids": [0, 5, 10, 15, 20],
        "index_source_layer_ids": [0, 5, 10, 15, 20],
        "engram_layer_ids": [1, 15],
        "sliding_window": 128,
    }
    return _NS(**(base | ov))


def _vllm_cfg(*, opt: Any = True, role: str = "kv_producer", pp: int = 1, pcp: int = 1, dcp: int = 1, text: Any = None):
    kt = _NS(
        kv_role=role,
        is_kv_producer=role in ("kv_producer", "kv_both"),
        is_kv_consumer=role in ("kv_consumer", "kv_both"),
    )
    pc = _NS(pipeline_parallel_size=pp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp)
    return _NS(
        additional_config={"layer_pruned_kv_prefill": opt},
        kv_transfer_config=kt,
        model_config=_NS(hf_config=text or _v41_cfg()),
        parallel_config=pc,
    )


def _dsa_meta(n: int, s0: int, ratio: int, ln: str, cv: float | None, c2v: float | None = None) -> AscendDSAV41Metadata:
    m = max(n, 1)
    slots = torch.arange(s0, s0 + m, dtype=torch.int32).reshape(-1, 1)
    qsl, sl = torch.tensor([0, n], dtype=torch.int32), torch.tensor([n], dtype=torch.int32)
    sm = slots[:n] if n else torch.empty((0, 1), dtype=torch.int32)
    kw: dict[str, Any] = dict(
        flat_slot_mapping=sm.reshape(-1), cache_kind="swa", positions=torch.arange(n, dtype=torch.int64)
    )
    kw.update(num_actual_tokens=n, num_input_tokens=n, num_reqs=1, logical_block_size=16 * ratio)
    kw.update(
        query_start_loc_cpu=qsl, seq_lens_cpu=sl, cache_seq_lens=sl, c2_ring_metadata=torch.zeros(5, dtype=torch.int32)
    )
    if cv is not None:
        kw.update(cos={ln: torch.full((m, 1, 1, 2), cv)}, sin={ln: torch.full((m, 1, 1, 2), -cv)})
    if c2v is not None:
        kw.update(c2_source_cos=torch.full((m, 1, 1, 2), c2v), c2_source_sin=torch.full((m, 1, 1, 2), -c2v))
    return AscendDSAV41Metadata(torch.zeros((1, 4), dtype=torch.int32), qsl, sl, sm, ratio, 16, False, **kw)


def test_config_predicates_and_dynamic_boundary_derivation() -> None:
    assert uses_layer_pruned_kv_prefill_handoff(_vllm_cfg())
    assert is_layer_pruned_kv_prefill_producer(_vllm_cfg(role="kv_producer"))
    off_cfgs = (_vllm_cfg(role="kv_both"), _vllm_cfg(role="kv_consumer"), _vllm_cfg(opt=False))
    assert not any(is_layer_pruned_kv_prefill_producer(c) for c in off_cfgs)
    parse = LayerPrunedKVPrefillConfig.from_additional_config
    assert parse({"layer_pruned_kv_prefill": True}) == LayerPrunedKVPrefillConfig(True, None)
    assert parse({"layer_pruned_kv_prefill": {"enabled": True, "boundary_layer": 22}}) == LayerPrunedKVPrefillConfig(
        True, 22
    )
    bad_opts: tuple[Any, ...] = (
        {"enabled": False, "boundary_layer": 20},
        {"enabled": True, "boundary_layer": True},
        {"enabled": True, "boundary_layer": -1},
        {"enabled": True, "unknown": 1},
        123,
    )
    for bad in bad_opts:
        with pytest.raises(ValueError):
            parse({"layer_pruned_kv_prefill": bad})

    assert resolve_deepseek_v41_global_kv_boundary(_v41_cfg()) == 20
    alt = _v41_cfg(num_hidden_layers=24, kv_source_layer_ids=[0, 6, 12], index_source_layer_ids=[0, 6, 12])
    assert resolve_deepseek_v41_global_kv_boundary(alt) == 12
    assert resolve_deepseek_v41_global_kv_boundary(_v41_cfg(), requested_boundary=24) == 24
    for cfg, req_b, pat in (
        (_v41_cfg(num_hidden_layers=1), None, "num_hidden_layers >= 2"),
        (_v41_cfg(index_source_layer_ids=[0, 5, 10]), None, "cover all kv_source_layer_ids"),
        (_v41_cfg(kv_source_layer_ids=[0, 39], index_source_layer_ids=[0, 39]), None, "at least one"),
        (_v41_cfg(engram_layer_ids=[1, 20]), None, "Engram layer on boundary"),
        (_v41_cfg(), 19, "boundary_layer must be in"),
        (_v41_cfg(), 39, "boundary_layer must be in"),
    ):
        with pytest.raises(ValueError, match=pat):
            resolve_deepseek_v41_global_kv_boundary(cfg, requested_boundary=req_b)


def test_cut_resolution_weight_pruning_and_forward_cutoff() -> None:
    assert [_resolve_global_kv_prefill_cut(_v41_cfg(), _vllm_cfg(pcp=p)) for p in (1, 2, 4)] == [20, 20, 20]
    assert _resolve_global_kv_prefill_cut(_v41_cfg(), _vllm_cfg(opt={"enabled": True, "boundary_layer": 24})) == 24
    assert _resolve_global_kv_prefill_cut(_v41_cfg(), _vllm_cfg(opt=False)) is None
    for pp, pcp, dcp in ((2, 1, 1), (1, 0, 1), (1, 2, 2)):
        with pytest.raises(ValueError, match="PP=1, PCP>=1, and DCP=1"):
            _resolve_global_kv_prefill_cut(_v41_cfg(), _vllm_cfg(pp=pp, pcp=pcp, dcp=dcp))

    for name, exp in (
        ("model.embed_tokens.weight", False),
        ("model.layers.20.self_attn.kv_a_proj.weight", False),
        ("model.layers.21.mlp.gate.weight", True),
        ("layers.39.self_attn.o_proj.weight", True),
        ("model.norm.weight", True),
        ("lm_head.weight", True),
    ):
        assert _is_global_kv_prefill_pruned_weight(name, 20) is exp

    causal = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    causal._filter_engram_checkpoint_weights, causal.filter_unused_checkpoint_weights = False, True
    causal.config, causal.model = _v41_cfg(), _NS(_global_kv_prefill_pruned=True, _global_kv_prefill_cut=20)
    assert causal.is_unused_checkpoint_weight("model.layers.21.mlp.weight") is True
    assert causal.is_unused_checkpoint_weight("model.layers.1.engram.embed.weight") is False

    layer: Any = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    layer.use_sequence_parallel, layer.prefill_context_parallel_size = True, 2
    layer._prepare_attention_input = MagicMock(return_value=(torch.ones(2, 8), None))
    layer.self_attn = _NS(write_kv=MagicMock())
    with patch("vllm_ascend.models.deepseek_v41.model.sp_all_gather", return_value=torch.ones(4, 8)) as gm:
        assert layer.write_kv(torch.zeros(2, 2, 8), torch.zeros(2, 2), torch.arange(3)).shape == (3, 8)
    gm.assert_called_once()
    layer.self_attn.write_kv.assert_called_once()

    executed: list[int] = []

    class _L:
        def __init__(self, idx: int) -> None:
            self.layer_idx, self.engram, self.wrote = idx, None, False

        def __call__(self, _p, h, pm, *_a, **_kw):
            executed.append(self.layer_idx)
            return h, pm

        def write_kv(self, _h, _pm, pos, input_ids=None):
            del input_ids
            self.wrote = True
            return torch.full((pos.shape[0], 8), 7.0)

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    model.config, model._global_kv_prefill_cut, model._global_kv_prefill_pruned = _v41_cfg(), 20, True
    model.use_sequence_parallel, model.hc_mult, model.start_layer, model.end_layer = False, 2, 0, 21
    model.decoder_replay_layers, model.decoder_replay_start, model.aux_hidden_state_layers = None, 21, ()
    model.engram_rotated, model.shared_attention_state, model.pp_cache_transport = False, MagicMock(), None
    model.embed_input_ids = lambda ids: torch.zeros(ids.shape[0], 8)
    model.prepare_engram = lambda *_a, **_kw: ({}, torch.zeros(0, dtype=torch.bool))
    model.norm = MagicMock(side_effect=AssertionError("norm must not execute"))
    model.layers = [_L(i) for i in range(21)]
    pp_grp = _NS(world_size=1, is_first_rank=True, is_last_rank=True)
    with patch("vllm_ascend.models.deepseek_v41.model.get_pp_group", return_value=pp_grp):
        out = model.forward(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), None, global_kv_prefill=True)
        assert out.shape == (3, 8) and executed == list(range(20)) and model.layers[20].wrote
        with pytest.raises(RuntimeError, match="cannot execute full-model forward"):
            model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]), None, global_kv_prefill=False)

    causal.use_flashmla, causal.model = False, MagicMock()
    with pytest.raises(RuntimeError, match="captured graph Engram"):
        causal.forward(
            torch.tensor([1]), torch.tensor([0]), engram_query_start_loc=torch.tensor([0, 1]), global_kv_prefill=True
        )


@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("local_tokens", [2, 0], ids=["busy-rank", "empty-pcp-rank"])
def test_dsa_v41_write_kv_pcp_collectives_and_save_hook(compress_ratio: int, local_tokens: int) -> None:
    """Verify PCP collective participation (including empty-token ranks) and write_kv save hook."""
    prefix, ln = "model.layers.20", "model.layers.20.attn"
    swa_p, long_p, idx_p = f"{prefix}.swa_cache", f"{prefix}.long_kv_cache", f"{prefix}.indexer.k_cache"
    state_p = f"{prefix}.compressor.state_cache" if compress_ratio == 2 else None
    impl: Any = AscendDSAV41PCPImpl.__new__(AscendDSAV41PCPImpl)
    impl.multistream_dsv4_dsa_overlap, impl.prefix, impl.layer_name, impl.topology = False, prefix, ln, None
    impl.role = _NS(is_kv_source=True, is_index_source=True, compress_ratio=compress_ratio)
    impl.swa_prefix, impl.long_kv_source_prefix = swa_p, long_p
    impl.index_k_source_prefix, impl.compressor_state_prefix = idx_p, state_p

    z = torch.tensor([0], dtype=torch.int64)
    c2 = V41PCPC2Metadata(z, torch.tensor([local_tokens > 0]), torch.tensor([-1], dtype=torch.int64), z, z, z)
    restore = torch.arange(4, dtype=torch.int64)
    specs: list[tuple[str, int, int, float | None, float | None]] = [
        (swa_p, 10, 100, 1.0 if local_tokens else None, None),
        (long_p, 20, 200, None, None),
        (idx_p, 30, 300, None, None),
    ]
    if state_p is not None:
        specs.append((state_p, 40, 400, None, 3.0))
    from_local = AscendDSAV41PCPMetadata.from_local_metadata
    meta_map: dict[str, Any] = {}
    for p, ls, gs, lc, gc2 in specs:
        loc_m, glob_m = (
            _dsa_meta(local_tokens, ls, compress_ratio, ln, lc),
            _dsa_meta(4, gs, compress_ratio, ln, 2.0, gc2),
        )
        meta_map[p] = from_local(loc_m, glob_m, 2, restore, c2)

    comp: Any = DeepseekV41Compressor.__new__(DeepseekV41Compressor)
    torch.nn.Module.__init__(comp)
    comp.ratio, comp.width = compress_ratio, 4
    comp.wkv, comp.wgate = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.eye_(comp.wkv.weight)
    torch.nn.init.eye_(comp.wgate.weight)

    class _StrictNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape[0] > 0, "RMSNorm must not be invoked on 0-row tensors"
            return x

    comp.norm, comp.state_cache = _StrictNorm(), _NS(kv_cache=torch.zeros(4, 32, 1, 8))
    comp.pool_projected = MagicMock(side_effect=lambda kv, *_a, **_kw: kv.to(torch.float32))
    idx_update = MagicMock()
    attn = _NS(head_dim=4, nope_head_dim=2, rotary_emb=_NS(layername=ln), wkv=torch.nn.Identity())
    attn.kv_norm, attn.compressor, attn.indexer = torch.nn.Identity(), comp, _NS(update_keys=idx_update)
    attn.long_kv_cache, attn.dsa_attn = _NS(kv_cache="long-cache"), _NS(swa_cache_layer=_NS(kv_cache="swa-cache"))
    attn.v41_impl, attn._save_kv_on_write_kv = impl, True
    gathers: list[tuple[int, ...]] = []
    scatters: list[tuple[str, list[int], tuple[int, ...]]] = []

    def _all_gather(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        gathers.append(tuple(t.shape))
        return torch.cat([t, t], dim=dim)

    def _scatter(c: Any, s: Any, v: Any) -> None:
        scatters.append((str(c), s.reshape(-1).tolist(), tuple(v.shape)))

    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    ctx, pcp_grp = _NS(attn_metadata=meta_map, no_compile_layers={ln: attn}), _NS(all_gather=_all_gather)
    pcp_target = "vllm_ascend.attention.context_parallel.dsa_v41_cp.get_pcp_group"
    with (
        patch(f"{_DSA}get_forward_context", return_value=ctx),
        patch(f"{_DSA}wait_for_kv_layer_from_connector"),
        patch(f"{_DSA}maybe_save_kv_layer_to_connector") as save_mock,
        patch(f"{_DSA}scatter_cache_sk", side_effect=_scatter),
        patch(f"{_DSA}DeviceOperator.apply_partial_rotary_inplace", side_effect=lambda v, *_a, **_kw: v),
        patch(pcp_target, return_value=pcp_grp),
        patch("vllm_ascend.ops.triton.compressor.compressor_triton.write_pcp_ring_rows") as ring_mock,
    ):
        dsa_v41_write_kv(hidden, torch.empty_like(hidden), ln)
    save_mock.assert_called_once_with(ln, "swa-cache")
    assert gathers == ([(2, 4), (2, 4)] if compress_ratio == 1 else [(2, 4), (1, 8), (2, 4)])
    assert scatters == [("swa-cache", [100, 101, 102, 103], (4, 4)), ("long-cache", [200, 201, 202, 203], (4, 4))]
    _, idx_slots, idx_cos, _ = idx_update.call_args.args
    assert idx_slots.reshape(-1).tolist() == [300, 301, 302, 303]
    assert torch.all(idx_cos == (2.0 if compress_ratio == 1 else 3.0))
    if compress_ratio == 2:
        ring_mock.assert_called_once()

    cm = DeepseekV41CompressorMetadata(meta_map[long_p], meta_map[state_p] if state_p else None)
    lm = DeepseekV41LayerMetadata(meta_map[long_p], meta_map[swa_p], cm, DeepseekV41IndexerMetadata(meta_map[idx_p]))
    with pytest.raises(RuntimeError, match="full attention metadata"):
        impl._update_caches_with_metadata(attn, hidden[:local_tokens], lm, None)


def test_adapter_capability_save_toggle_and_flashmla_dispatch() -> None:
    cap = AscendDeepseekV41ForCausalLM.layer_pruned_kv_handoff_capability
    assert isinstance(cap, LayerPrunedKVHandoffCapability) and cap is DEEPSEEK_V41_LAYER_PRUNED_KV_HANDOFF_CAPABILITY
    assert AscendDeepseekV41LLMForCausalLM.layer_pruned_kv_handoff_capability is cap and cap.validate_config is not None

    with patch(_PACKED, return_value=False):
        cap.validate_config(_vllm_cfg())
        cap.validate_config(_vllm_cfg(text=_v41_cfg(sliding_window=256)))
        with pytest.raises(ValueError, match="positive integer sliding_window"):
            cap.validate_config(_vllm_cfg(text=_v41_cfg(sliding_window=0)))
    with patch(_PACKED, return_value=True), pytest.raises(ValueError, match="unpacked"):
        cap.validate_config(_vllm_cfg())

    empty_ctx = _NS(attn_metadata=None, no_compile_layers={})
    with patch(f"{_DSA}get_forward_context", return_value=empty_ctx):
        assert dsa_v41_write_kv(torch.zeros(2, 4), torch.zeros(2, 4), "layer.20") is None

    v41_impl = _NS(
        _get_layer_metadata=lambda _am: _NS(swa=_NS(num_actual_tokens=2)), _update_caches_with_metadata=MagicMock()
    )
    attn = _NS(
        v41_impl=v41_impl, dsa_attn=_NS(swa_cache_layer=_NS(kv_cache=torch.zeros(2, 4))), _save_kv_on_write_kv=False
    )
    no_save_ctx = _NS(attn_metadata=object(), no_compile_layers={"layer.20": attn})
    with (
        patch(f"{_DSA}get_forward_context", return_value=no_save_ctx),
        patch(f"{_DSA}wait_for_kv_layer_from_connector"),
        patch(f"{_DSA}maybe_save_kv_layer_to_connector") as save_mock,
    ):
        dsa_v41_write_kv(torch.zeros(3, 4), torch.zeros(3, 4), "layer.20")
    save_mock.assert_not_called()
    AscendDSAV41FlashMLAImpl.__new__(AscendDSAV41FlashMLAImpl)._update_caches_with_metadata(
        object(), torch.empty((0, 4)), object(), {}
    )


@pytest.mark.parametrize(
    ("load_format", "strategy", "multithread", "shared_engram", "expected"),
    [
        ("auto", None, False, None, False),
        ("safetensors", None, False, None, True),
        ("safetensors", "lazy", False, None, True),
        ("fastsafetensors", None, False, None, False),
        ("safetensors", "eager", False, None, False),
        ("safetensors", "lazy", True, None, False),
        ("fastsafetensors", "eager", True, SharedEngramConfig(backend="a2", endpoints=["127.0.0.1:5000"]), True),
    ],
)
def test_global_kv_prefill_lazy_weight_filter_gating(
    load_format: str,
    strategy: str | None,
    multithread: bool,
    shared_engram: SharedEngramConfig | None,
    expected: bool,
) -> None:
    """Only enable per-tensor lazy weight filtering for explicit single-threaded lazy safetensors."""

    class _FakePrunedModel(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            super().__init__()
            del vllm_config, prefix
            self._global_kv_prefill_pruned = True
            self.make_empty_intermediate_tensors = None

    class _TestCausalLM(AscendDeepseekV41LLMForCausalLM):
        model_cls = _FakePrunedModel

        def set_moe_parameters(self) -> None:
            self.moe_layers: list[Any] = []

    cfg = _v41_cfg(vocab_size=32, hidden_size=8)
    vllm_config: Any = _NS(
        model_config=_NS(hf_config=cfg),
        quant_config=None,
        attention_config=_NS(backend=None),
        load_config=_NS(
            load_format=load_format,
            safetensors_load_strategy=strategy,
            model_loader_extra_config={"enable_multithread_load": multithread},
        ),
    )
    ascend_cfg = _NS(shared_engram=shared_engram)
    pp_grp = _NS(is_last_rank=True)
    with (
        patch("vllm_ascend.models.deepseek_v41.model.get_ascend_config", return_value=ascend_cfg),
        patch("vllm_ascend.models.deepseek_v41.model.normalize_deepseek_v41_config", return_value=cfg),
        patch("vllm_ascend.models.deepseek_v41.model.DeviceOperator.get_dsv41_packed_cache_ops", return_value=None),
        patch("vllm_ascend.models.deepseek_v41.model.get_pp_group", return_value=pp_grp),
        patch("vllm_ascend.models.deepseek_v41.model.LogitsProcessor", return_value=torch.nn.Identity()),
        patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", return_value=None),
    ):
        model = _TestCausalLM(vllm_config=vllm_config)

    assert model.filter_unused_checkpoint_weights is expected


@pytest.mark.parametrize(
    ("load_format", "filename", "expect_pre_filtered"),
    [
        ("auto", "pytorch_model.bin", False),
        ("auto", "model.pt", False),
        ("auto", "model.safetensors", False),
        ("safetensors", "model.safetensors", True),
    ],
)
def test_global_kv_prefill_default_loader_format_gating(
    tmp_path: Any,
    load_format: str,
    filename: str,
    expect_pre_filtered: bool,
) -> None:
    """End-to-end constructor gating -> DefaultModelLoader -> model.load_weights across disk formats."""
    from safetensors.torch import save_file
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_ascend.patch.worker import patch_external_weight_filter

    patch_external_weight_filter.install()
    weights = {
        "model.embed_tokens.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "model.layers.21.mlp.weight": torch.full((4, 4), 2.0),
        "lm_head.weight": torch.full((4, 4), 3.0),
    }
    ckpt_path = tmp_path / filename
    if filename.endswith(".safetensors"):
        save_file(weights, ckpt_path)
    else:
        torch.save(weights, ckpt_path)

    class _PrunedBackbone(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            super().__init__()
            del vllm_config, prefix
            self.embed_tokens = torch.nn.Embedding(4, 4)
            self.has_engram = False
            self._global_kv_prefill_pruned = True
            self._global_kv_prefill_cut = 20
            self.make_empty_intermediate_tensors = None

    class _TestCausalLM(AscendDeepseekV41LLMForCausalLM):
        model_cls = _PrunedBackbone

        def set_moe_parameters(self) -> None:
            self.moe_layers: list[Any] = []
            self.num_redundant_experts = 0

    cfg = _v41_cfg(
        vocab_size=4,
        hidden_size=4,
        num_attention_heads=1,
        n_routed_experts=0,
        n_shared_experts=0,
        num_nextn_predict_layers=0,
    )
    load_config = LoadConfig(load_format=load_format)
    model_config: Any = _NS(model=str(tmp_path), revision=None, hf_config=cfg)
    vllm_config: Any = _NS(
        model_config=model_config,
        quant_config=None,
        attention_config=_NS(backend=None),
        load_config=load_config,
    )
    ascend_cfg = _NS(shared_engram=None)
    pp_grp = _NS(is_last_rank=True)
    with (
        patch("vllm_ascend.models.deepseek_v41.model.get_ascend_config", return_value=ascend_cfg),
        patch("vllm_ascend.models.deepseek_v41.model.normalize_deepseek_v41_config", return_value=cfg),
        patch("vllm_ascend.models.deepseek_v41.model.DeviceOperator.get_dsv41_packed_cache_ops", return_value=None),
        patch("vllm_ascend.models.deepseek_v41.model.get_pp_group", return_value=pp_grp),
        patch("vllm_ascend.models.deepseek_v41.model.LogitsProcessor", return_value=torch.nn.Identity()),
        patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", return_value=None),
    ):
        model = _TestCausalLM(vllm_config=vllm_config)

    assert model.filter_unused_checkpoint_weights is expect_pre_filtered
    loader = DefaultModelLoader(load_config)
    yielded_by_loader: list[str] = []

    def _recording_iter():
        for name, tensor in loader.get_all_weights(model_config, model):
            yielded_by_loader.append(name)
            yield name, tensor

    with (
        patch("vllm_ascend.models.deepseek_v41.model.get_ascend_config", return_value=ascend_cfg),
        patch("vllm_ascend.models.deepseek_v41.model.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm_ascend.models.deepseek_v41.model.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm_ascend.models.deepseek_v41.model.fused_moe_make_expert_params_mapping", return_value=[]),
    ):
        loaded = model.load_weights(_recording_iter())

    if expect_pre_filtered:
        assert set(yielded_by_loader) == {"model.embed_tokens.weight"}
    else:
        assert set(yielded_by_loader) == set(weights)
    assert loaded == {"model.embed_tokens.weight"}
    torch.testing.assert_close(model.model.embed_tokens.weight, weights["model.embed_tokens.weight"])
