# mypy: disable-error-code="annotation-unchecked, arg-type, assignment, attr-defined, misc"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused CPU unit tests for prefill_context_kv_only across Ascend MRV2."""

from contextlib import nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock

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
from vllm_ascend.patch.worker import patch_model_runner, patch_qwen3_dflash  # noqa: F401
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as df_spec
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

_MAIN_ONLY = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="prefill_context_kv_only requires vLLM main")

_CPU = torch.device("cpu")
_VllmCfg = make_dataclass(
    "_VllmCfg", ["speculative_config", "attention_config", "cache_config", "load_config", "model_config"]
)
_lin = lambda o=4, i=4: nn.Linear(i, o, bias=False)
_mod = lambda **kw: _new(nn.Module, **kw)
_fn = lambda val=None: lambda *_a, **_kw: val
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


@_MAIN_ONLY
def test_qwen3_dflash_keeps_ascend_k_norm():
    attn = _mod(k_norm=nn.LayerNorm(4), o_proj=_lin())
    model = _new(
        DFlashQwen3Model,
        layers=nn.ModuleList([_mod(self_attn=attn)]),
        hidden_norm=nn.LayerNorm(4),
        use_aux_hidden_state=False,
        _num_attn_layers=1,
        _attn_layers=[],
        _context_qkv_projs=[],
        _fused_kv_weight=torch.ones(8, 4),
    )
    states = torch.randn(3, 4)
    torch.testing.assert_close(model._normalize_context_states(states), model.hidden_norm(states))
    _assert_retained(
        _new(DFlashQwen3ForCausalLM, model=model), (attn.k_norm.weight, model.hidden_norm.weight), (attn.o_proj.weight,)
    )


@_MAIN_ONLY
def test_qwen3_dflash_unannotated_fallbacks():
    glm5 = _new(Glm5DSparkForCausalLM, model=_mod(context_proj=_lin(), mlp=_lin()))
    _assert_retained(glm5, (glm5.model.context_proj.weight, glm5.model.mlp.weight), ())
    no_fused = type("_NoFused", (DFlashQwen3Model,), {"_build_fused_kv_buffers": _fn()})
    q_sub = _new(no_fused, hidden_norm=nn.LayerNorm(4), mlp=_lin())
    _assert_retained(q_sub, (q_sub.hidden_norm.weight, q_sub.mlp.weight), ())


@_MAIN_ONLY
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
        draft_model_config=NS(dtype=base_e.weight.dtype, hf_config=NS(dflash_config={}, num_hidden_layers=1)),
        attention_backend=None,
        draft_load_config=None,
    )
    sc.kv_cache_dtype, sc.apply_draft_eplb_overrides = None, lambda cfg: cfg
    lc = _new(
        AscendLiLiCorrSpeculator,
        context_kv_only=ckv,
        vllm_config=_VllmCfg(sc, AttentionConfig(), NS(), LoadConfig(), NS(dtype=base_e.weight.dtype)),
    )
    monkeypatch.setattr(dflash_utils, "get_model", _fn(dft))
    if ckv:
        assert lc.load_draft_model(tgt, set()) is dft and dft.model.embed_tokens is base_e
        dft.post_process.assert_called_once_with(lc.vllm_config)
    else:
        with pytest.raises(ValueError, match="target input embedding"):
            lc.load_draft_model(tgt, set())


def _run_kv_cache_init(monkeypatch, names: tuple[str, ...], speculator: Any, spec_cfg: Any):
    class Builder(AttentionMetadataBuilder):
        def __init__(self, *args):
            super().__init__(*args)

        def build(self, common_prefix_len, common_attn_metadata, **_kwargs):
            return common_attn_metadata.block_table_tensor.item(), common_attn_metadata.slot_mapping.item()

    class Backend(AttentionBackend):
        get_builder_cls = staticmethod(_fn(Builder))
        get_impl_cls = staticmethod(_fn(object))

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16)
    if vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroupSpec

        groups = [KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name in names]
    else:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import KVCacheGroup

        groups = [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)}) for name in names]

    r = MagicMock(
        is_encoder_decoder=False, max_model_len=64, speculator=speculator, device=_CPU, vocab_size=16, max_num_reqs=2
    )
    r.parallel_config = NS(cp_kv_cache_interleave_size=1, use_ubatching=False, decode_context_parallel_size=1)
    r.jit_warmup_registry = NS(activate=nullcontext)
    r.vllm_config = MagicMock(
        speculative_config=spec_cfg, cache_config=r.cache_config, parallel_config=r.parallel_config
    )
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
    return r, init_backend


def test_mrv2_import_and_kv_init_without_speculation(monkeypatch):
    """MRV2 modules import cleanly and KV init preserves the option-off path on both pins."""
    import importlib

    for module_name in (
        "vllm_ascend.model_executor.warmup.kernel_warmup",
        "vllm_ascend.worker.device_metadata",
        "vllm_ascend.worker.v2.attn_utils",
        "vllm_ascend.worker.v2.model_runner",
        "vllm_ascend.worker.v2.model_states.mamba_hybrid",
        "vllm_ascend.worker.v2.spec_decode.dflash.speculator",
    ):
        assert importlib.import_module(module_name) is not None

    r, init_backend = _run_kv_cache_init(monkeypatch, ("target.0",), speculator=None, spec_cfg=None)
    assert [len(g[0].metadata_builders) for g in r.attn_groups] == [1]
    if vllm_version_is("0.34.0"):
        assert "no_attn_metadata_layer_names" not in init_backend.call_args.kwargs
    else:
        assert init_backend.call_args.kwargs["no_attn_metadata_layer_names"] == set()
    starts = _t([0, 1])
    meta = attn_utils.build_attn_metadata(
        attn_groups=r.attn_groups,
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=starts,
        query_start_loc_cpu=starts,
        max_query_len=1,
        seq_lens=_t([1]),
        max_seq_len=1,
        block_tables=(_t([[20]]),),
        slot_mappings=_t([[7]]),
        kv_cache_config=r.kv_cache_config,
    )
    assert meta == {"target.0": (20, 7)}


@_MAIN_ONLY
@pytest.mark.parametrize(
    ("prefill_only", "skip_verify", "expect_target_spec", "expect_draft_spec"),
    [
        (False, False, 3, 3),
        (True, False, 0, 0),
        (False, True, 0, 3),
    ],
)
def test_initialize_kv_cache_forwards_no_attn_metadata_layer_names(
    monkeypatch, prefill_only: bool, skip_verify: bool, expect_target_spec: int, expect_draft_spec: int
):
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

    sc = NS(
        num_speculative_tokens=3,
        prefill_context_kv_only=prefill_only,
        prefill_skip_draft_verification=skip_verify,
    )
    sc.speculator_config = DFlashSpeculatorConfig(sc)
    vc = _new(VllmConfig, speculative_config=sc, diffusion_config=None)
    assert vc.num_scheduled_spec_tokens == expect_target_spec
    assert sc.speculator_config.num_scheduled_spec_tokens == expect_draft_spec

    sp = _new(df_spec.AscendDFlashSpeculator, draft_attn_layer_names={"draft.0"}, speculative_config=sc)
    r, init_backend = _run_kv_cache_init(monkeypatch, ("draft.0", "target.0"), speculator=sp, spec_cfg=sc)

    expect_draft = 0 if prefill_only else 1
    assert [len(g[0].metadata_builders) for g in r.attn_groups] == [expect_draft, 1]
    assert init_backend.call_args.kwargs["draft_layer_names"] == {"draft.0"}
    assert init_backend.call_args.kwargs["no_attn_metadata_layer_names"] == ({"draft.0"} if prefill_only else set())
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


@_MAIN_ONLY
@pytest.mark.parametrize(("mod", "m_name", "l_name", "lattr"), _DS_MODELS)
def test_deepseek_dspark_prefill_keeps_context_kv_without_oproj(monkeypatch, mod, m_name, l_name, lattr: str):
    cfg = NS(hc_mult=2, hidden_size=4, vocab_size=8, draft_vocab_size=None, dspark_block_size=4, num_hidden_layers=2)
    cfg.dspark_target_layer_ids, cfg.dspark_markov_rank, cfg.n_mtp_layers, cfg.head_dim = [0], 2, 1, 4
    cfg.rms_norm_eps, cfg.hc_eps, cfg.quantization_config = 1e-6, 1e-5, None
    sc = NS(prefill_context_kv_only=True, draft_model_config=NS(hf_config=cfg, hf_text_config=cfg))
    vc = NS(speculative_config=sc, parallel_config=NS(use_sequence_parallel_moe=False), quant_config=None)
    vc.model_config = NS(dtype=torch.float16)
    impl = MagicMock(spec=AscendDSAImpl)
    cache = _mod(impl=impl, k_scale=nn.Parameter(torch.ones(1)))
    attn = _mod(kv_norm=nn.LayerNorm(4), wq_a=_lin(), dsa_attn=_mod(swa_cache_layer=_lin(), dsa_attn=cache))
    layer = _mod(use_sequence_parallel_moe=False, self_attn=attn, mlp=_lin())

    if hasattr(mod, "normalize_deepseek_v41_config"):
        monkeypatch.setattr(mod, "normalize_deepseek_v41_config", lambda c: c)
    attrs = ["VocabParallelEmbedding", "MergedColumnParallelLinear", "ColumnParallelLinear", "RMSNorm"]
    for attr in (*attrs, "DSparkMarkovHead", "DSparkConfidenceHead"):
        monkeypatch.setattr(mod, attr, lambda *_a, **_kw: _lin())
    monkeypatch.setattr(mod, lattr, _fn(layer))
    dm = getattr(mod, m_name)(vllm_config=vc, prefix="model")
    impl.reserve_oproj_buffers.assert_not_called()
    lm = _new(getattr(mod, l_name), model=dm)
    kept = (dm.main_proj.weight, dm.main_norm.weight, dm.context_wkv_proj.weight, attn.kv_norm.weight)
    kept = (*kept, attn.dsa_attn.swa_cache_layer.weight, cache.k_scale)
    _assert_retained(lm, kept, (dm.embed_tokens.weight, attn.wq_a.weight, layer.mlp.weight))
