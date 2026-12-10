# mypy: disable-error-code="annotation-unchecked, arg-type, assignment, attr-defined, misc"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused CPU unit tests for prefill_context_kv_only across Ascend MRV2."""

from contextlib import nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn
from vllm.config import AttentionConfig, LoadConfig
from vllm.lora.layers.vocab_parallel_embedding import VocabParallelEmbeddingWithLoRA
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadataBuilder
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.deepseek_v4 import dspark as dsv4
from vllm_ascend.models.deepseek_v41 import dspark as dsv41
from vllm_ascend.models.glm5_dspark import Glm5DSparkForCausalLM
from vllm_ascend.ops.triton.spec_decode import prepare_dflash_inputs as dflash_ops
from vllm_ascend.patch.worker import patch_model_runner, patch_qwen3_dflash  # noqa: F401
from vllm_ascend.worker.v2 import attn_utils, model_runner
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as df_spec
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

_CPU = torch.device("cpu")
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


def _assert_retained(wrap: nn.Module, kept: tuple[torch.Tensor, ...], freed: tuple[torch.Tensor, ...]) -> None:
    _new(DFlashSpeculator, context_kv_only=True, model=wrap).free_unused_weights(nn.Module())
    assert all(t.numel() > 0 for t in kept) and all(t.numel() == 0 for t in freed)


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
    freed = (qm.norm.weight, sa.o_proj.weight, lay.mlp.weight)
    if proj != "per_layer":
        freed += (sa.qkv_proj.weight,)
    torch.testing.assert_close(qm._normalize_context_states(states), qm.hidden_norm(states))
    expected = qm._project_context_kv(states, 3, 1, 1, 4)
    _assert_retained(lm, kept, freed)
    torch.testing.assert_close(qm._project_context_kv(states, 3, 1, 1, 4), expected)


def test_qwen3_dflash_unannotated_fallbacks():
    glm5 = _new(Glm5DSparkForCausalLM, model=_mod(context_proj=_lin(), mlp=_lin()))
    _assert_retained(glm5, (glm5.model.context_proj.weight, glm5.model.mlp.weight), ())
    no_fused = type("_NoFused", (DFlashQwen3Model,), {"_build_fused_kv_buffers": _fn()})
    q_sub = _new(no_fused, hidden_norm=nn.LayerNorm(4), mlp=_lin())
    _assert_retained(q_sub, (q_sub.hidden_norm.weight, q_sub.mlp.weight), ())


@pytest.mark.parametrize("ckv", [False, True])
def test_lilicorr_draft_loading_with_lora_embedding(monkeypatch, ckv: bool):
    ve = lambda **kw: _new(
        VocabParallelEmbedding, weight=nn.Parameter(torch.zeros(8, 4)), shard_indices=NS(num_added_elements=0), **kw
    )
    base_e = ve(embedding_dim=4)
    tgt = _mod(model=_mod(embed_tokens=VocabParallelEmbeddingWithLoRA(base_e)), lm_head=ve())
    dft = _mod(model=_mod(embed_tokens=None), config=NS(hidden_size=4, has_own_lm_head=False), lm_head=None)
    dft.has_own_embed_tokens, dft.has_own_lm_head, dft.post_process = False, False, MagicMock()
    sc = NS(
        draft_model_config=NS(hf_config=NS(dflash_config={}, num_hidden_layers=1)),
        attention_backend=None,
        draft_load_config=None,
    )
    sc.kv_cache_dtype, sc.apply_draft_eplb_overrides = None, lambda cfg: cfg
    lc = _new(
        AscendLiLiCorrSpeculator, context_kv_only=ckv, vllm_config=_VllmCfg(sc, AttentionConfig(), NS(), LoadConfig())
    )
    monkeypatch.setattr(dflash_utils, "get_model", _fn(dft))
    if ckv:
        assert lc.load_draft_model(tgt, set()) is dft and dft.model.embed_tokens is base_e
        dft.post_process.assert_called_once_with(lc.vllm_config)
    else:
        with pytest.raises(ValueError, match="target input embedding"):
            lc.load_draft_model(tgt, set())


def test_prepare_dflash_inputs_clamps_query_capacity(monkeypatch):
    km = MagicMock()
    monkeypatch.setattr(dflash_ops, "init_device_properties_triton", _fn())
    monkeypatch.setattr(dflash_ops, "get_vectorcore_num", _fn(16))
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


@pytest.mark.parametrize("prefill_only", [True, False])
def test_initialize_kv_cache_forwards_no_attn_metadata_layer_names(monkeypatch, prefill_only: bool):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    expect_draft = 0 if prefill_only else 1

    class Builder(AttentionMetadataBuilder):
        def __init__(self, *args):
            super().__init__(*args)

        def build(self, common_prefix_len, common_attn_metadata, **_kwargs):
            return common_attn_metadata.block_table_tensor.item(), common_attn_metadata.slot_mapping.item()

    class Backend(AttentionBackend):
        get_builder_cls = staticmethod(_fn(Builder))
        get_impl_cls = staticmethod(_fn(object))

    names = ("draft.0", "target.0")
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16)
    groups = [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)}) for name in names]

    sc = NS(prefill_context_kv_only=prefill_only)
    sp = _new(df_spec.AscendDFlashSpeculator, draft_attn_layer_names={"draft.0"}, speculative_config=sc)
    r = MagicMock(is_encoder_decoder=False, max_model_len=64, speculator=sp, device=_CPU, vocab_size=16, max_num_reqs=2)
    r.parallel_config = NS(cp_kv_cache_interleave_size=1, use_ubatching=False, decode_context_parallel_size=1)
    r.jit_warmup_registry = NS(activate=nullcontext)
    r.vllm_config = MagicMock(speculative_config=sc, cache_config=r.cache_config, parallel_config=r.parallel_config)
    r.vllm_config.compilation_config.static_forward_context = {
        name: MagicMock(
            spec=AttentionLayerBase, get_attn_backend=_fn(Backend), num_heads=1, kv_sharing_target_layer_name=None
        )
        for name in names
    }

    up = patch_model_runner.upstream
    init_backend = MagicMock(wraps=up.init_attn_backend)
    monkeypatch.setattr(up, "init_attn_backend", init_backend)
    r.model_state.get_additional_cg_support.side_effect = StopIteration("built attention groups")
    with pytest.raises(StopIteration, match="built attention groups"):
        patch_model_runner.initialize_kv_cache(
            r, KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
        )

    assert [len(g[0].metadata_builders) for g in r.attn_groups] == [expect_draft, 1]
    assert init_backend.call_args.kwargs["draft_layer_names"] == {"draft.0"}
    assert model_runner.NPUModelRunner._has_target_flashmla_attention(r) is False
    starts = _t([0, 1])
    kwargs = dict(
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=starts,
        query_start_loc_cpu=starts,
        max_query_len=1,
        seq_lens=_t([1]),
        max_seq_len=1,
        block_tables=(_t([[10]]), _t([[20]])),
        slot_mappings=_t([[3], [7]]),
        kv_cache_config=r.kv_cache_config,
    )
    if prefill_only:
        assert attn_utils.build_attn_metadata(attn_groups=r.attn_groups[:1], dcp_local_seq_lens=_t([1]), **kwargs) == {}
    meta = attn_utils.build_attn_metadata(attn_groups=r.attn_groups, **kwargs)
    assert meta == ({"draft.0": (10, 3), "target.0": (20, 7)} if expect_draft else {"target.0": (20, 7)})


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
        m_im = MagicMock(spec=AscendDSAImpl)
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
