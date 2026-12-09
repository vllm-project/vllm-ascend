# mypy: disable-error-code="annotation-unchecked, arg-type, assignment, attr-defined, misc"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused CPU unit tests for prefill_context_kv_only across Ascend MRV2."""

from contextlib import nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.models.deepseek_v4 import dspark as dsv4
from vllm_ascend.models.deepseek_v41 import dspark as dsv41
from vllm_ascend.models.glm5_dspark import Glm5DSparkForCausalLM
from vllm_ascend.ops.triton.spec_decode import prepare_dflash_inputs as dflash_ops
from vllm_ascend.patch.worker import patch_model_runner, patch_qwen3_dflash  # noqa: F401
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
from vllm_ascend.worker.v2 import attn_utils, model_runner
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState, _partition_gdn_groups
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as df_spec
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as ds_spec
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

_MR, _CPU = "vllm_ascend.worker.v2.model_runner", torch.device("cpu")
_SPEC_CLSES = [df_spec.AscendDFlashSpeculator, ds_spec.AscendDSparkSpeculator, AscendLiLiCorrSpeculator]
_AttnCfg = make_dataclass("_AttnCfg", [("use_non_causal", bool, False), ("backend", object, None)])
_VllmCfg = make_dataclass("_VllmCfg", ["speculative_config", "attention_config", "cache_config", "load_config"])
_lin = lambda o=4, i=4: nn.Linear(i, o, bias=False)
_mod = lambda **kw: _new(nn.Module, **kw)
_fn = lambda val=None: (lambda *_a, **_kw: val)
_z = lambda *s, dtype=torch.int32: torch.zeros(*s, dtype=dtype)
_t = lambda v, dtype=torch.int32: torch.tensor(v, dtype=dtype)


def _new(cls: Any, **attrs: object):
    obj = cls.__new__(cls)
    if isinstance(obj, nn.Module):
        nn.Module.__init__(obj)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def _pfn(mp: pytest.MonkeyPatch, target: object, items: list[tuple[str, object]]) -> None:
    for k, v in items:
        if isinstance(target, str):
            mp.setattr(f"{target}.{k}" if target else k, _fn(v))
        else:
            mp.setattr(target, k, _fn(v))


def _attn_kw(groups: list[list[object]], **extra: object) -> dict[str, object]:
    t1, z11, o1 = _t([0, 1]), _z(1, 1), torch.ones(1, dtype=torch.int32)
    kw: dict[str, object] = {"attn_groups": groups, "num_reqs": 1, "num_tokens": 1, "query_start_loc_gpu": t1}
    kw |= {"query_start_loc_cpu": t1, "max_query_len": 1, "seq_lens": o1, "seq_lens_np": np.ones(1, dtype=np.int32)}
    kw |= {"max_seq_len": 1, "positions": _z(1, dtype=torch.int64), "block_tables": (z11,), "slot_mappings": z11}
    return kw | {"kv_cache_config": NS(kv_cache_groups=[NS()])} | extra


def _assert_retained(wrap: nn.Module, kept: tuple[torch.Tensor, ...], freed: tuple[torch.Tensor, ...]) -> None:
    if not vllm_version_is("0.34.0"):
        _new(DFlashSpeculator, context_kv_only=True, model=wrap).free_unused_weights(nn.Module())
        assert all(t.numel() > 0 for t in kept) and all(t.numel() == 0 for t in freed)
        return
    kept_ids = {id(p) for mod in wrap.context_kv_modules() for p in mod.parameters()}
    assert all(id(t) in kept_ids for t in kept) and all(id(t) not in kept_ids for t in freed)


@pytest.mark.parametrize("spec_cls", _SPEC_CLSES)
@pytest.mark.parametrize("ckv", [False, True, "mock"])
def test_lilicorr_sampling_reads_upstream_context_kv_only(monkeypatch, spec_cls: type, ckv: bool | str):
    val = MagicMock() if ckv == "mock" else ckv
    hf = NS(hidden_size=4, dflash_config={"selector_top_k": 2, "lilicorr_candidate_topk": 2}, dspark_draft_topk=None)

    def _stub(self, vc, dev):
        self.vllm_config, self.device, self.context_kv_only, self.use_local_argmax_reduction = vc, dev, val, True
        self.max_num_reqs, self.max_num_tokens, self.num_speculative_steps, self.num_query_per_req = 2, 8, 3, 4
        self.dtype, self.draft_model_config = torch.float16, NS(get_hidden_size=_fn(4), hf_config=hf)

    monkeypatch.setattr(DFlashSpeculator, "__init__", _stub)
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils.lmhead_tp_enable", _fn(True))
    if spec_cls is ds_spec.AscendDSparkSpeculator:
        monkeypatch.setattr(ds_spec, "build_dspark_draft_config", lambda c: c)
        monkeypatch.setattr(ds_spec.AscendDSparkSpeculator, "_init_dcp", _fn())
        assert DSparkSpeculator.__mro__[1] is DFlashSpeculator
    if ckv is True:
        assert spec_cls(NS(), _CPU).context_kv_only is True
    else:
        with pytest.raises(NotImplementedError):
            spec_cls(NS(), _CPU)


@pytest.mark.parametrize("proj", ["fused", "per_layer", "dedicated"])
def test_qwen3_dflash_context_projection_after_pruning(proj: str):
    qkv = type("_QKV", (nn.Linear,), {"forward": lambda s, x: (nn.Linear.forward(s, x), None)})
    sa = _mod(k_norm=nn.LayerNorm(4), qkv_proj=qkv(4, 12, bias=False), o_proj=_lin(), attn=_lin())
    lay = _mod(self_attn=sa, mlp=_lin())
    qm = _new(DFlashQwen3Model, hidden_norm=nn.LayerNorm(4), norm=nn.LayerNorm(4), fc=_lin())
    qm.layers, qm.use_aux_hidden_state, qm._num_attn_layers = nn.ModuleList([lay]), True, 1
    qm._attn_layers, qm._context_qkv_projs, qm._context_q_sizes, qm._fused_kv_bias = [sa.attn], [sa.qkv_proj], [4], None
    qm._fused_kv_weight = torch.randn(8, 4) if proj == "fused" else None
    qm._context_kv_proj = _lin(8) if proj == "dedicated" else None
    lm, states = _new(DFlashQwen3ForCausalLM, model=qm), torch.randn(3, 4)
    kept = (qm.hidden_norm.weight, qm.fc.weight, sa.k_norm.weight, sa.attn.weight)
    freed, normed = (qm.norm.weight, sa.o_proj.weight, lay.mlp.weight), qm.hidden_norm(states)
    if proj == "per_layer":
        kept, exp = (*kept, sa.qkv_proj.weight), sa.qkv_proj(normed)[0][:, 4:]
    else:
        freed = (*freed, sa.qkv_proj.weight)
        fused = torch.nn.functional.linear(normed, qm._fused_kv_weight) if proj == "fused" else None
        exp = qm._context_kv_proj(normed) if proj == "dedicated" else fused
        kept = (*kept, qm._context_kv_proj.weight) if proj == "dedicated" else kept
    if not vllm_version_is("0.34.0"):
        _assert_retained(lm, kept, freed)
    key, value = qm._project_context_kv(states, 3, 1, 1, 4)
    torch.testing.assert_close(key[0, :, 0], exp[:, :4])
    torch.testing.assert_close(value[0, :, 0], exp[:, 4:])


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="requires upstream weight pruning")
def test_qwen3_dflash_unannotated_fallbacks():
    glm5 = _new(Glm5DSparkForCausalLM, model=_mod(context_proj=_lin(), mlp=_lin()))
    _assert_retained(glm5, (glm5.model.context_proj.weight, glm5.model.mlp.weight), ())
    no_fused = type("_NoFused", (DFlashQwen3Model,), {"_build_fused_kv_buffers": _fn()})
    q_sub = _new(no_fused, hidden_norm=nn.LayerNorm(4), mlp=_lin())
    _assert_retained(q_sub, (q_sub.hidden_norm.weight, q_sub.mlp.weight), ())


@pytest.mark.parametrize("cls", _SPEC_CLSES)
@pytest.mark.parametrize(("ckv", "eager"), [(False, False), (False, True), (True, False)])
def test_draft_graph_mode(cls, ckv: bool, eager: bool):
    if ckv and vllm_version_is("0.34.0"):
        pytest.skip("requires upstream context-KV-only graph selection")
    sp = _new(cls, vllm_config=NS(), speculative_config=NS(enforce_eager=eager), context_kv_only=ckv)
    sp.device, sp.update_stream, sp._replicated_pcp_draft = _CPU, object(), False
    sp.num_query_per_req, sp.max_num_reqs, sp.attn_cg_support = 4, 8, NS(min_cg_support=AttentionCGSupport.ALWAYS)
    if cls is AscendLiLiCorrSpeculator and not (ckv or eager):
        with pytest.raises(NotImplementedError, match="enforce_eager"):
            sp.init_cudagraph_manager(CUDAGraphMode.FULL)
        return
    with patch("vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashCudaGraphManager") as mgr:
        sp.init_cudagraph_manager(CUDAGraphMode.FULL)
    assert mgr.call_args.args[2] == (CUDAGraphMode.NONE if ckv or eager else CUDAGraphMode.FULL_DECODE_ONLY)
    assert sp.query_cudagraph_manager.speculator is sp and sp.query_cudagraph_manager.update_stream is sp.update_stream


@pytest.mark.parametrize("ckv", [False, True])
def test_context_kv_only_draft_loading_and_lm_head(monkeypatch, ckv: bool):
    ds = _new(ds_spec.AscendDSparkSpeculator, context_kv_only=ckv, max_num_reqs=2, num_speculative_steps=3)
    orig, dm = MagicMock(name="compute_draft_logits"), NS()
    dm.compute_draft_logits = orig
    monkeypatch.setattr(ds_spec, "lmhead_tp_enable", _fn(True))
    ds._lmhead_tp_wrap_draft_logits(dm)
    assert (dm.compute_draft_logits is orig) is ckv

    class _LoRA(BaseLayerWithLoRA):
        def __init__(self, base: nn.Module) -> None:
            super().__init__()
            self.base_layer = base

    ve = lambda **kw: _new(
        VocabParallelEmbedding, weight=nn.Parameter(torch.zeros(8, 4)), shard_indices=NS(num_added_elements=0), **kw
    )
    base_e = ve(embedding_dim=4)
    tgt = _mod(model=_mod(embed_tokens=_LoRA(base_e)), lm_head=ve())
    dft = _mod(model=_mod(embed_tokens=None), config=NS(hidden_size=4, has_own_lm_head=False), lm_head=None)
    dft.has_own_embed_tokens, dft.has_own_lm_head, dft.post_process = False, False, MagicMock()
    sc = NS(draft_model_config=NS(hf_config=NS(dflash_config={}, num_hidden_layers=1)), attention_backend=None)
    sc.kv_cache_dtype, sc.apply_draft_eplb_overrides = None, lambda cfg: cfg
    lc = _new(AscendLiLiCorrSpeculator, context_kv_only=ckv, vllm_config=_VllmCfg(sc, _AttnCfg(), NS(), NS()))
    monkeypatch.setattr("vllm.v1.worker.gpu.spec_decode.eagle.utils.get_pp_group", _fn(NS(world_size=1)), raising=False)
    _pfn(monkeypatch, dflash_utils, [("get_model", dft), ("get_draft_load_config", lc.vllm_config.load_config)])
    monkeypatch.setattr(dflash_utils, "get_pp_safe_draft_load_config", lambda cfg: cfg, raising=False)
    if ckv:
        assert lc.load_draft_model(tgt, set()) is dft and dft.model.embed_tokens is base_e
        dft.post_process.assert_called_once_with(lc.vllm_config)
    else:
        with pytest.raises(ValueError, match="target input embedding"):
            lc.load_draft_model(tgt, set())


@pytest.mark.parametrize("ckv", [False, True])
def test_dspark_propose_context_kv_only(monkeypatch, ckv: bool):
    if ckv and vllm_version_is("0.34.0"):
        pytest.skip("requires upstream context-KV-only proposal")
    ds = _new(ds_spec.AscendDSparkSpeculator, context_kv_only=ckv, use_dcp=True, attn_architecture="MLA")
    ds.use_flashmla, ds.pcp_manager, ds.dp_size, ds.dp_rank = False, None, 1, 0
    ds.max_num_reqs, ds.max_num_tokens, ds.num_query_per_req, ds.num_speculative_steps = 2, 8, 4, 3
    ds.arange_np, ds.draft_kv_cache_group_id, ds.draft_kv_cache_group_ids = np.arange(8, dtype=np.int32), 0, []
    ds._group_causal, ds.supports_decode_metadata_update, ds._proposal_host_lengths = True, False, None
    ds.vllm_config = NS(parallel_config=NS(), model_config=NS(max_model_len=128))
    ds.kv_cache_config, ds.block_tables, ds.draft_tokens = NS(kv_cache_groups=[]), NS(slot_mappings=_z(1, 8)), _z(2, 3)
    ds.input_buffers = NS(positions=torch.arange(8), seq_lens=_t([5, 0]))
    ds.query_cudagraph_manager = NS(dispatch=lambda r, t, *a, **kw: BatchExecutionDescriptor(CUDAGraphMode.NONE, t, r))
    for a in ["_store_hidden_states", "_precompute_context_kv", "prepare_context_anchor", "_prepare_eplb_forward"]:
        setattr(ds, a, _fn())
    ds._generate_draft = MagicMock()
    ds._prepare_draft_dcp_metadata_inputs = MagicMock(return_value=(_t([5]), _z(1, dtype=torch.bool)))
    monkeypatch.setattr(ds_spec.AscendDSparkSpeculator, "attn_vllm_config", property(lambda s: s.vllm_config))
    b = NS(num_reqs=1, num_tokens=4, is_prefilling_np=np.array([True], dtype=np.bool_))
    b.seq_lens_cpu_upper_bound, b.query_start_loc = _t([5]), _t([0, 4])
    monkeypatch.setattr(ds_spec, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(ds_spec, "build_attn_metadata_factory", _fn(nullcontext()))
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", _fn({}))
    z1 = _z(1)
    empty: dict[str, object] = {}
    out = ds.propose(b, empty, empty, torch.zeros(4, 4), None, z1, z1, z1, z1, torch.ones(1), _z(1, dtype=torch.int64))
    assert out.shape == (1, 3) and (ds._generate_draft.called is (not ckv))
    assert ds._prepare_draft_dcp_metadata_inputs.called is (not ckv)


def test_empty_builders_and_triton_clamp(monkeypatch):
    eg = NS(metadata_builders=[], backend=AscendMLABackend, layer_names=["draft.0"], get_metadata_builder=MagicMock())
    o1 = torch.ones(1, dtype=torch.int32)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", _fn())
    assert attn_utils.build_attn_metadata(**_attn_kw([[eg]], dcp_local_seq_lens=o1)) == {}
    with pytest.raises(AssertionError, match="DCP metadata requires"):
        attn_utils.build_attn_metadata(**_attn_kw([], dcp_local_seq_lens=o1))
    with patch.object(AscendMLABackend, "get_impl_cls", return_value=object):
        assert df_spec.detect_draft_attn_architecture([[eg]]) == ("MLA", False, False)
    assert _partition_gdn_groups([[eg]]) == ([[eg]], [])
    dm = _new(TargetDeviceMetadata, _failed=False, _tasks=(), executor=NS(submission_in_flight=False))
    with dm.build([[eg]], full_graph=True):
        pass
    assert dm._tasks == () and not eg.get_metadata_builder.called

    km = MagicMock()
    _pfn(monkeypatch, dflash_ops, [("init_device_properties_triton", None), ("get_vectorcore_num", 16)])
    monkeypatch.setattr(dflash_ops, "_prepare_dflash_inputs_kernel", km)
    monkeypatch.setattr(dflash_ops.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)
    zt, zr, f4, q5 = _z(16), _z(4), torch.zeros(4), _z(5)
    bufs = NS(input_ids=zt, positions=zt, query_start_loc=q5, seq_lens=zr, is_padding=torch.ones(16, dtype=torch.bool))
    b = NS(num_reqs=4, num_scheduled_tokens=np.full(4, 2, dtype=np.int32), positions=zt, query_start_loc=q5)
    b.idx_mapping = zr
    args = (bufs, zt, zt, zt, zr, zr, zr, f4, zr, b, zr, zr, zr, zr, f4, zr, _z(4, 2))
    dflash_ops.prepare_dflash_inputs_triton(*args, 16, 0, 1, 1, 0, 4, 3, 4, 10, 64)
    assert torch.all(~bufs.is_padding[:10]) and torch.all(bufs.is_padding[10:])
    assert km.__getitem__.return_value.call_args.args[29] == 10


@pytest.mark.parametrize("prefill_only", [True, False, None])
def test_initialize_kv_cache_forwards_no_attn_metadata_layer_names(monkeypatch, prefill_only: bool | None):
    is_main = not vllm_version_is("0.34.0")
    expect_draft = 0 if (is_main and prefill_only is True) else 1
    bldr = type(
        "_Bldr",
        (),
        {
            "requires_block_table_width": False,
            "__init__": lambda s, _k, ln, _v, _d: setattr(s, "ln", ln),
            "build": lambda s, *_a, **_w: f"meta:{','.join(s.ln)}",
        },
    )
    bk = type("_Bk", (), {"get_builder_cls": classmethod(_fn(bldr)), "get_impl_cls": classmethod(_fn(object))})
    spec = NS(block_size=16, uses_slot_mapping=True, dcp_sharded=False, block_table_token_alignment=1)
    spec.max_num_blocks_per_req, spec.copy_with_new_block_size = _fn(4), lambda _bs: spec
    gkw = {"kv_cache_spec": spec, "block_size": 16, "uses_slot_mapping": True, "dcp_sharded": False}
    gkw |= {"sliding_window_reach": 0, "block_table_width": _fn(4)}
    kv_g = [NS(layer_names=[n], **gkw) for n in ("draft.0", "target.0")]
    captured: list[set[str] | tuple[str, ...]] = []

    def _init_backend(kv_cfg, vllm_cfg, dev, active_layer_names=None, draft_layer_names=None, **kw):
        assert draft_layer_names == {"draft.0"} and (is_main or not kw)
        no_meta = kw.get("no_attn_metadata_layer_names", ())
        captured.append(no_meta)
        groups = []
        for idx, gs in enumerate(kv_cfg.kv_cache_groups):
            g = AttentionGroup(bk, list(gs.layer_names), gs.kv_cache_spec, idx)
            nb = 0 if set(g.layer_names).issubset(no_meta) else 1
            g.create_metadata_builders(vllm_config=vllm_cfg, device=dev, num_metadata_builders=nb)
            groups.append([g])
        return groups, AttentionCGSupportInfo(), [16, 16]

    sc = NS() if prefill_only is None else NS(prefill_context_kv_only=prefill_only)
    sp = _new(df_spec.AscendDFlashSpeculator, draft_attn_layer_names={"draft.0"}, speculative_config=sc)
    cg = (AttentionCGSupport.ALWAYS, None)
    r = MagicMock(is_encoder_decoder=False, max_model_len=64, speculator=sp, device=_CPU, vocab_size=16, max_num_reqs=2)
    r.parallel_config, r.vllm_config = NS(cp_kv_cache_interleave_size=1), MagicMock(speculative_config=sc)
    r.jit_warmup_registry = NS(activate=nullcontext)
    r.model_state = NS(get_additional_cg_support=_fn(cg), num_new_sampled_tokens_per_step=1)
    r.max_num_tokens, r.dcp_size, r.dcp_rank, r.pcp_manager, r.batch_sharder = 8, 1, 0, None, None
    r.cache_config = NS(kv_sharing_fast_prefill=False, use_replayssm=False)

    def _set_attn(*args, **kw):
        assert (
            (not kw and len(args) == 6)
            if not is_main
            else (kw.get("kernel_block_sizes", args[6] if len(args) > 6 else None) is r.kernel_block_sizes)
        )
        raise StopIteration

    up = patch_model_runner.upstream
    monkeypatch.setattr(up, "init_attn_backend", _init_backend)
    monkeypatch.setattr(up, "maybe_create_adaptive_verification_manager", _fn())
    up_mocks = ["BlockTables", "maybe_build_ubatch_runner", "initialize_mamba_ssu_backend"]
    up_mocks += ["is_breakable_cudagraph_enabled", "ModelCudaGraphManager", "check_attention_cp_compatibility"]
    for n in up_mocks:
        monkeypatch.setattr(up, n, MagicMock())
    monkeypatch.setattr(up.DraftModelSpeculator, "set_attn", _set_attn)
    monkeypatch.setattr(DFlashSpeculator, "set_attn", _set_attn)
    with pytest.raises(StopIteration):
        patch_model_runner.initialize_kv_cache(r, NS(kv_cache_groups=kv_g))

    assert [len(g[0].metadata_builders) for g in r.attn_groups] == [expect_draft, 1]
    assert captured == [{"draft.0"} if expect_draft == 0 else ()]
    assert model_runner.NPUModelRunner._has_target_flashmla_attention(r) is False
    built_ids, z11 = [], _z(1, 1)
    extra = {"block_tables": (z11, z11), "slot_mappings": _z(2, 1), "kv_cache_config": r.kv_cache_config}
    extra["common_metadata_callback"] = lambda g, _: built_ids.append(g)
    with patch("vllm_ascend.worker.v2.attn_utils.uses_turboquant_groups", return_value=False):
        meta = attn_utils.build_attn_metadata(**_attn_kw(r.attn_groups, **extra))
    exp = {"target.0": "meta:target.0", "draft.0": "meta:draft.0"} if expect_draft else {"target.0": "meta:target.0"}
    assert built_ids == ([0, 1] if expect_draft else [1]) and meta == exp


@pytest.mark.parametrize("has_draft", [False, True])
def test_model_runner_flashmla_filter_skips_builderless_draft_groups(monkeypatch, has_draft: bool):
    tgt = NS(backend=AscendMLABackend, layer_names=["target.0"], metadata_builders=[object()])
    tgt.get_metadata_builder = _fn(NS(use_a3_mla_sink=False, flashmla_state=None))
    db = NS(use_a3_mla_sink=True)
    dft = NS(backend=AscendMLABackend, layer_names=["draft.0"], metadata_builders=[db] if has_draft else [])
    dft.get_metadata_builder = _fn(db) if has_draft else MagicMock(side_effect=AssertionError("builderless"))
    cc = NS(static_forward_context={})
    r = _new(model_runner.NPUModelRunner, compilation_config=cc, is_last_pp_rank=True, max_num_reqs=2, device=_CPU)
    r.vllm_config = NS(attention_config=NS(hisparse_config=None), compilation_config=cc)
    r.vllm_config.scheduler_config = NS(max_num_seqs=2)
    r.vllm_config.speculative_config = NS(prefill_context_kv_only=not has_draft)
    r.ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
    r.model_config, r.pcp_manager = NS(architecture="DeepseekV41ForCausalLM"), None
    r.speculator, r.model_state, r.kv_connector = NS(draft_attn_layer_names={"draft.0"}, attn_groups=[]), NS(), object()
    r.block_tables, r.kv_cache_config = NS(block_tables=[]), NS(kv_cache_groups=[], num_blocks=0)
    r._initialize_kv_cache_upstream = lambda *_a, **_kw: setattr(r, "attn_groups", [[tgt], [dft]])
    noops = ["configure_dspark_kv_transfer", "initialize_kernel_block_table_buffers", "bind_dspark_context_receiver"]
    noops += ["prepare_v41_source_rope", "get_layerwise_reuse_layout"]
    falses = ["is_hisparse_ascendstore_enabled", "uses_a5_packed_cache", "has_kv_transfer_group"]
    items: list[tuple[str, object]] = [(n, None) for n in noops] + [(n, False) for n in falses]
    items += [("get_resident_dspark_layer_names", set()), ("graph_manager_wrapper", nullcontext())]
    _pfn(monkeypatch, _MR, items)
    monkeypatch.setattr(f"{_MR}.KVPPRuntime", MagicMock())
    monkeypatch.setattr("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy", _fn())
    orig_flt = model_runner.target_attn_groups_without_draft_flashmla
    with patch(f"{_MR}.target_attn_groups_without_draft_flashmla", wraps=orig_flt) as flt:
        r.initialize_kv_cache(NS(kv_cache_groups=[], num_blocks=0))
    assert flt.called is has_draft and r.attn_groups == ([[tgt], []] if has_draft else [[tgt], [dft]])


@pytest.mark.parametrize(
    ("scheduled", "fallback", "expect_spec"), [(0, 3, False), (3, 0, False), (True, 0, False), (False, 3, True)]
)
def test_mamba_hybrid_and_runner_sync_guards(scheduled: object, fallback: int, expect_spec: bool):
    st = _new(AscendMambaHybridModelState, _align_mode=False, prefix_caching=False, model_config=NS(max_model_len=128))
    st.vllm_config = NS(
        num_speculative_tokens=fallback,
        num_spec_tokens_for_verification=fallback,
        num_scheduled_spec_tokens=scheduled,
        speculative_config=None,
    )
    st.vllm_config.parallel_config, st.num_accepted_tokens_gpu = NS(), _z(4)
    t2, a2 = _t([0, 4]), np.array([0, 4], dtype=np.int32)
    b = NS(num_reqs=1, num_tokens=4, is_prefilling_np=np.array([True], dtype=np.bool_), prefill_runs_as_decode_np=None)
    b.num_draft_tokens_per_req, b.num_scheduled_tokens, b.max_query_len = None, np.array([4], dtype=np.int32), 4
    b.query_start_loc, b.query_start_loc_np, b.seq_lens, b.seq_lens_np = t2, a2, t2[1:], a2[1:]
    b.dcp_local_seq_lens, b.positions, b.attn_state = None, torch.arange(4), None
    b.idx_mapping, b.mamba_prefill_checkpoints = t2[:1], None
    args = (b, CUDAGraphMode.NONE, (_z(1, 1),), _z(1, 4), [[NS(layer_names=[])]], NS(kv_cache_groups=[]), False)
    with patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata", return_value={"ok": True}) as mk:
        res = st._build_attn_metadata_for_batch(*args, use_pcp_padding=False)
    assert res == {"ok": True}
    assert (mk.call_args.kwargs["model_specific_attn_metadata"].num_accepted_tokens is not None) is expect_spec


_PP_CASES = [("attr", 0, 3, False), ("attr", 2, 0, True), ("absent", None, 3, True), ("absent", None, 0, False)]
_PP_CASES += [("attr", None, 3, True), ("mock", None, 3, True), ("attr", True, 0, False), ("attr", False, 3, True)]


@pytest.mark.parametrize(("kind", "sched", "fallback", "expected"), _PP_CASES)
def test_npu_model_runner_init_sync_spec_pp_cpu_counts(monkeypatch, kind: str, sched, fallback: int, expected: bool):
    pp = NS(enable_eplb=False, pipeline_parallel_size=2, data_parallel_size=1)
    vc: object = MagicMock() if kind == "mock" else NS(parallel_config=pp, offload_config=NS(offload_backend="auto"))
    vc.num_spec_tokens_for_verification = fallback
    if kind == "attr":
        vc.num_scheduled_spec_tokens = sched
    acfg = NS(eplb_config=None, dump_config_path=None, finegrained_tp_config=NS(requires_graph=_fn(False)))

    def _make_pp(g: object) -> NS:
        if vllm_version_is("0.34.0"):
            return NS(broadcast_group=g)
        from vllm.distributed.pp_transport import NcclBroadcast

        s_ch = NcclBroadcast(g, 0, {"tokens": (torch.int64, 4), "counts": (torch.int32, 4)}, _CPU)
        return NS(broadcasts={"sampled": s_ch, "drafts": NcclBroadcast(g, 0, {"drafts": (torch.int64, 4)}, _CPU)})

    def _pinit(self, cfg, dev):
        self.vllm_config, self.device, self.use_pp, self.is_last_pp_rank = cfg, dev, True, True
        self.compilation_config = NS(cudagraph_mode=CUDAGraphMode.NONE, mode=NS())
        self.model_config = NS(enforce_eager=False, architecture="KimiK3ForCausalLM", hf_config=NS())
        self.speculative_config, self.parallel_config = NS(method="dspark"), pp
        self.pp_handler, self.max_num_reqs, self.max_model_len, self.max_num_tokens = _make_pp(object()), 2, 32, 8
        self.num_speculative_steps, self.vocab_size, self.dtype = fallback, 16, torch.float16
        self.req_states, self.input_buffers, self.speculator = object(), object(), object()

    with monkeypatch.context() as mp:
        mr_noops = ["set_potential_max_tokens", "resolve_spec_pp_support", "set_cos_and_sin"]
        mr_noops += ["set_mc2_tokens_capacity", "set_mc2_mask"]
        mr_items: list[tuple[str, object]] = [(n, None) for n in mr_noops]
        mr_items += [("get_ascend_config", acfg), ("torch_cuda_wrapper", nullcontext())]
        mr_items += [("AscendEPLBController", "eplb"), ("init_speculator", NS(context_kv_only=True))]
        mr_items += [("AscendRequestState", "req"), ("AscendInputBuffers", "buf")]
        mr_items += [("breakable_cudagraph.is_breakable_cudagraph_enabled", False)]
        _pfn(mp, _MR, mr_items)
        mp.setattr(GPUModelRunner, "__init__", _pinit)
        ext: list[tuple[str, object]] = [
            ("torch.distributed.get_backend", "gloo"),
            ("torch.npu.Event", "event"),
            ("torch.npu.Stream", "stream"),
            ("torch.empty", _z(2)),
            ("vllm_ascend.observability.runtime_guard.processor.RuntimeGuardProcessor.bind", MagicMock()),
        ]
        _pfn(mp, "", ext)
        r = model_runner.NPUModelRunner(vc, _CPU)

    assert r.sync_spec_pp_cpu_counts is expected
    with patch(f"{_MR}.is_deepseek_v41", return_value=False):
        assert r._can_skip_spec_cpu_length_sync() is (not expected)
    with (
        patch.object(GPUModelRunner, "postprocess_num_computed_tokens"),
        patch.object(r, "_copy_num_computed_tokens_to_cpu") as mc,
    ):
        r.postprocess_num_computed_tokens(NS())
    assert mc.called is expected


_DS_MODELS = [
    (dsv4, "DeepseekV4DSparkModel", "DSparkDeepseekV4ForCausalLM", "DeepseekV4DecoderLayer"),
    (dsv41, "DeepseekV41DSparkModel", "DSparkDeepseekV41ForCausalLM", "DeepseekV41DSparkDecoderLayer"),
]


@pytest.mark.parametrize(("mod", "m_name", "l_name", "lattr"), _DS_MODELS)
@pytest.mark.parametrize("flag", [False, True])
def test_deepseek_v4_and_v41_dspark_context_kv_and_oproj_gating(monkeypatch, mod, m_name, l_name, lattr: str, flag):
    cfg = NS(hc_mult=2, hidden_size=4, vocab_size=8, draft_vocab_size=None, dspark_block_size=4, num_hidden_layers=2)
    cfg.dspark_target_layer_ids, cfg.dspark_markov_rank, cfg.n_mtp_layers, cfg.head_dim = [0], 2, 1, 4
    cfg.rms_norm_eps, cfg.hc_eps, cfg.quantization_config = 1e-6, 1e-5, None
    sc = NS(prefill_context_kv_only=flag, draft_model_config=NS(hf_config=cfg, hf_text_config=cfg))
    vc = NS(speculative_config=sc, parallel_config=NS(use_sequence_parallel_moe=False), quant_config=None)
    vc.model_config = NS(dtype=torch.float16)
    impls: list[MagicMock] = []

    def _mk(*_a, **_kw):
        m_im = MagicMock(spec=mod.AscendDSAImpl)
        impls.append(m_im)
        ca = _mod(impl=m_im, k_scale=nn.Parameter(torch.ones(1)))
        sa_d = _mod(kv_norm=nn.LayerNorm(4), wq_a=_lin(), dsa_attn=_mod(swa_cache_layer=_lin(), dsa_attn=ca))
        return _mod(use_sequence_parallel_moe=False, self_attn=sa_d, mlp=_lin())

    if hasattr(mod, "normalize_deepseek_v41_config"):
        monkeypatch.setattr(mod, "normalize_deepseek_v41_config", lambda c: c)
    attrs = ["VocabParallelEmbedding", "MergedColumnParallelLinear", "ColumnParallelLinear", "RMSNorm"]
    for attr in (*attrs, "DSparkMarkovHead", "DSparkConfidenceHead"):
        monkeypatch.setattr(mod, attr, lambda *_a, **_kw: _lin())
    monkeypatch.setattr(mod, lattr, _mk)
    dm = getattr(mod, m_name)(vllm_config=vc, prefix="model")
    assert len(impls) == 1 and (impls[0].reserve_oproj_buffers.called is (not flag))
    lm, sa = _new(getattr(mod, l_name), model=dm), dm.layers["2"].self_attn
    kept = (dm.main_proj.weight, dm.main_norm.weight, dm.context_wkv_proj.weight, sa.kv_norm.weight)
    kept = (*kept, sa.dsa_attn.swa_cache_layer.weight, sa.dsa_attn.dsa_attn.k_scale)
    _assert_retained(lm, kept, (dm.embed_tokens.weight, sa.wq_a.weight, dm.layers["2"].mlp.weight))
