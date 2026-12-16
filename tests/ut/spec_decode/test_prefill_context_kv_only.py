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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.deepseek_v4 import dspark as dsv4
from vllm_ascend.models.deepseek_v41 import dspark as dsv41
from vllm_ascend.models.glm5_dspark import Glm5DSparkForCausalLM
from vllm_ascend.patch.worker import patch_model_runner, patch_qwen3_dflash  # noqa: F401
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as df_spec
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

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


def test_qwen3_dflash_keeps_ascend_k_norm():
    attn = _mod(k_norm=nn.LayerNorm(4), o_proj=_lin())
    model = _new(
        DFlashQwen3Model,
        layers=nn.ModuleList([_mod(self_attn=attn)]),
        hidden_norm=nn.LayerNorm(4),
        use_aux_hidden_state=False,
        _attn_layers=[],
        _fused_kv_weight=torch.ones(8, 4),
    )
    states = torch.randn(3, 4)
    torch.testing.assert_close(model._normalize_context_states(states), model.hidden_norm(states))
    _assert_retained(
        _new(DFlashQwen3ForCausalLM, model=model), (attn.k_norm.weight, model.hidden_norm.weight), (attn.o_proj.weight,)
    )


def test_glm5_keeps_all_draft_weights():
    glm5 = _new(Glm5DSparkForCausalLM, model=_mod(context_proj=_lin(), mlp=_lin()))
    _assert_retained(glm5, (glm5.model.context_proj.weight, glm5.model.mlp.weight), ())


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


def _build_metadata(r, blocks, slots):
    starts = _t([0, 1])
    return attn_utils.build_attn_metadata(
        attn_groups=r.attn_groups,
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=starts,
        query_start_loc_cpu=starts,
        max_query_len=1,
        seq_lens=_t([1]),
        max_seq_len=1,
        block_tables=tuple(_t([[block]]) for block in blocks),
        slot_mappings=_t(slots).view(-1, 1),
        kv_cache_config=r.kv_cache_config,
    )


@pytest.mark.parametrize(
    "mode,target_steps,draft_steps",
    [
        ("no-draft", 0, 0),
        ("decode", 3, 3),
        ("context-only", 0, 0),
        pytest.param(
            "skip-verify",
            0,
            3,
            marks=pytest.mark.skipif(
                vllm_version_is("0.35.0"), reason="prefill_skip_draft_verification requires vLLM main"
            ),
        ),
    ],
)
def test_initialize_kv_cache_preserves_target_mapping(monkeypatch, mode, target_steps, draft_steps):
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

    context_only = mode == "context-only"
    sc = speculator = None
    names = ("target.0",)
    blocks, slots = [20], [7]
    if mode != "no-draft":
        sc = NS(
            num_speculative_tokens=3,
            prefill_context_kv_only=context_only,
            prefill_skip_draft_verification=mode == "skip-verify",
        )
        sc.speculator_config = DFlashSpeculatorConfig(sc)
        assert sc.speculator_config.num_scheduled_spec_tokens == draft_steps
        speculator = _new(df_spec.AscendDFlashSpeculator, draft_attn_layer_names={"draft.0"}, speculative_config=sc)
        names = ("draft.0", "target.0")
        blocks, slots = [10, 20], [3, 7]

    assert _new(VllmConfig, speculative_config=sc, diffusion_config=None).num_scheduled_spec_tokens == target_steps
    runner, init = _run_kv_cache_init(monkeypatch, names, speculator, sc)
    assert init.call_args.kwargs["draft_layer_names"] == ({"draft.0"} if speculator else None)
    assert init.call_args.kwargs["no_attn_metadata_layer_names"] == ({"draft.0"} if context_only else set())
    # Filtering draft group 0 must leave the target at its original block and slot.
    expected_counts = [int(not context_only), 1] if speculator else [1]
    assert [len(groups[0].metadata_builders) for groups in runner.attn_groups] == expected_counts
    meta = _build_metadata(runner, blocks, slots)
    assert meta == ({"draft.0": (10, 3), "target.0": (20, 7)} if draft_steps else {"target.0": (20, 7)})


@pytest.mark.parametrize(
    "model_cls,lm_cls",
    [
        (dsv4.DeepseekV4DSparkModel, dsv4.DSparkDeepseekV4ForCausalLM),
        (dsv41.DeepseekV41DSparkModel, dsv41.DSparkDeepseekV41ForCausalLM),
    ],
)
def test_deepseek_dspark_prefill_keeps_context_kv(model_cls, lm_cls):
    cache = _mod(swa_cache_layer=_lin(), k_scale=nn.Parameter(torch.ones(1)))
    attn = _mod(kv_norm=nn.LayerNorm(4), wq_a=_lin(), dsa_attn=_mod(dsa_attn=cache))
    layer = _mod(self_attn=attn, mlp=_lin())
    model = _new(
        model_cls,
        layers=nn.ModuleDict({"0": layer}),
        main_proj=_lin(),
        main_norm=_lin(),
        context_wkv_proj=_lin(),
        embed_tokens=_lin(),
    )
    kept = (
        model.main_proj.weight,
        model.main_norm.weight,
        model.context_wkv_proj.weight,
        attn.kv_norm.weight,
        cache.swa_cache_layer.weight,
        cache.k_scale,
    )
    _assert_retained(_new(lm_cls, model=model), kept, (model.embed_tokens.weight, attn.wq_a.weight, layer.mlp.weight))
