# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""CPU tests for DFlash-family speculators and grouped-conv query block width."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import vllm.model_executor.models.qwen3_dflash2 as upstream_qwen3_dflash2_module
import vllm.v1.worker.gpu.spec_decode.speculator as upstream_speculator_module
from torch import nn
from vllm.config import AttentionConfig, CacheConfig, ParallelConfig, SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlashQwen3DecoderLayer
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator

_SPEC_PKG = "vllm.v1.worker.gpu.spec_decode"


class _LinearProjStub(nn.Linear):
    def __init__(
        self, input_size: int, output_size: int, bias: bool = False, params_dtype: Any = None, **_: Any
    ) -> None:
        super().__init__(input_size, output_size, bias=bias, dtype=params_dtype)


def _patch_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _init_base(self: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        nn.Module.__init__(self)
        norm = lambda x, residual=None: x if residual is None else (x, residual)  # noqa: E731
        self.input_layernorm, self.post_attention_layernorm = norm, norm
        self.self_attn = lambda positions, hidden_states: hidden_states
        self.mlp = nn.Identity()

    monkeypatch.setattr(DFlashQwen3DecoderLayer, "__init__", _init_base)
    monkeypatch.setattr(upstream_qwen3_dflash2_module, "ReplicatedLinear", _LinearProjStub)
    monkeypatch.setattr(upstream_speculator_module, "_target_feeds_hc_residual", lambda _: False)
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils.lmhead_tp_enable", lambda: False)


def _make_cfg(
    num_spec: Any,
    dflash_flag: bool | None = None,
    top_flag: bool | None = None,
    method: str = "dflash",
    arch: str = "DFlash2DraftModel",
    subpath: str | None = None,
    cls_name: str | None = None,
    has_draft: bool = True,
) -> tuple[Any, Any]:
    dflash_cfg: dict[str, Any] = {
        "conv_kernel_size": 4,
        "conv_group_size": 4,
        "selector_top_k": 2,
        "lilicorr_candidate_topk": 2,
    }
    if dflash_flag is not None:
        dflash_cfg["sample_from_anchor"] = dflash_flag
    hf_cfg = SimpleNamespace(
        hidden_size=8,
        vocab_size=32,
        mask_token_id=0,
        num_hidden_layers=1,
        dflash_config=dflash_cfg,
        **({} if top_flag is None else {"sample_from_anchor": top_flag}),
    )
    declared = (
        f"{_SPEC_PKG}.{subpath}.{cls_name}"
        if subpath and cls_name and cls_name not in ("DFlashSpeculatorConfig", "DSparkSpeculatorConfig")
        else None
    )
    draft = (
        SimpleNamespace(
            model="test/draft",
            dtype=torch.float32,
            architectures=[arch],
            hf_config=hf_cfg,
            speculator_config_class=declared,
            get_hidden_size=lambda: 8,
            get_vocab_size=lambda: 32,
        )
        if has_draft
        else None
    )
    spec: Any = object.__new__(SpeculativeConfig)
    spec.custom_method = None
    spec.draft_model_config = draft
    spec.prefill_context_kv_only = False
    spec.method = method
    spec.num_speculative_tokens = num_spec
    spec.draft_decode_context_parallel_size = 1
    spec.use_local_argmax_reduction = False
    spec.enable_adaptive_verification = False
    spec.draft_sample_method = "greedy"
    spec.attention_backend = None
    spec.kv_cache_dtype = None
    spec.enforce_eager = False
    vllm_cfg = SimpleNamespace(
        speculative_config=spec,
        model_config=SimpleNamespace(
            dtype=torch.float32,
            max_model_len=64,
            use_fp64_gumbel=False,
            get_hidden_size=lambda: 8,
        ),
        parallel_config=ParallelConfig(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        attention_config=AttentionConfig(),
        cache_config=CacheConfig(),
        watermark_config=None,
        engram_config=None,
    )
    return vllm_cfg, hf_cfg


def test_lilicorr_context_only_allows_lmhead_tp(monkeypatch):
    config, _ = _make_cfg(3, arch="LiLiCorrDraftModel")
    config.speculative_config.prefill_context_kv_only = True
    monkeypatch.setattr(upstream_speculator_module, "_target_feeds_hc_residual", lambda _: False)
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils.lmhead_tp_enable", lambda: True)
    spec = AscendLiLiCorrSpeculator(config, torch.device("cpu"))
    assert spec.context_kv_only


def test_dspark_prefill_propose_stores_context_kv(monkeypatch):
    config, _ = _make_cfg(3, method="dspark", arch="Qwen3DSparkForCausalLM")
    config.speculative_config.prefill_context_kv_only = True
    monkeypatch.setattr(upstream_speculator_module, "_target_feeds_hc_residual", lambda _: False)
    spec = AscendDSparkSpeculator(config, torch.device("cpu"))
    spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, []
    spec.use_dcp, spec.attn_architecture = True, "MLA"
    spec._precompute_context_kv = MagicMock()
    spec._prepare_draft_dcp_metadata_inputs = MagicMock()
    lengths = torch.tensor([4], dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=1, num_tokens=4, is_prefilling_np=lengths.numpy() > 0, seq_lens_cpu_upper_bound=lengths
    )
    spec.propose(batch, {}, {}, torch.zeros(4, 8), None, *[torch.zeros_like(lengths)] * 6)
    spec._precompute_context_kv.assert_called_once_with(0, 4, False)
    spec._prepare_draft_dcp_metadata_inputs.assert_not_called()


@pytest.mark.parametrize("num_query_tokens", [1, 7])
def test_decoder_layer_prefers_num_query_tokens_when_available(
    monkeypatch: pytest.MonkeyPatch, num_query_tokens: int
) -> None:
    _patch_deps(monkeypatch)
    dflash2_cls = importlib.import_module(f"{_SPEC_PKG}.dflash2.config").DFlash2SpeculatorConfig
    with monkeypatch.context() as mp:
        mp.setattr(dflash2_cls, "num_query_tokens", property(lambda self: num_query_tokens), raising=False)
        vllm_cfg, layer_cfg = _make_cfg(7, top_flag=True, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
        layer = DFlash2Qwen3DecoderLayer(vllm_cfg, config=layer_cfg, layer_idx=0)
    assert layer.attention_conv.block_size == layer.mlp_conv.block_size == num_query_tokens


@pytest.mark.parametrize(
    "target_type,device,expected",
    [
        ("qwen3_5_text", "A2", True),
        ("qwen3_5_text", "A3", True),
        ("qwen3", "A5", False),
        ("llama", "A2", False),
    ],
)
def test_qwen_dflash2_grouped_conv_dispatch(monkeypatch, target_type, device, expected):
    _patch_deps(monkeypatch)
    cfg, draft = _make_cfg(7, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
    cfg.speculative_config.target_model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=target_type))
    monkeypatch.setattr(dflash2, "get_ascend_device_type", lambda: getattr(dflash2.AscendDeviceType, device))
    layer = DFlash2Qwen3DecoderLayer(cfg, config=draft, layer_idx=0)
    monkeypatch.setattr(dflash2, "ascend_dflash2_grouped_conv", lambda x, *args: x + 1)
    monkeypatch.setattr(dflash2, "dflash2_grouped_conv", lambda x, *args: x)
    x = torch.zeros(8, 8)
    for conv in (layer.attention_conv, layer.mlp_conv):
        hidden, delta = conv.prepare(x)
        torch.testing.assert_close(conv.finish(hidden, delta), x + 2 * int(expected))


def test_decoder_layer_accepts_null_target_model_type(monkeypatch):
    _patch_deps(monkeypatch)
    cfg, draft = _make_cfg(7, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
    cfg.speculative_config.target_model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=None))
    monkeypatch.setattr(dflash2, "get_ascend_device_type", lambda: pytest.fail("unexpected device query"))
    layer = DFlash2Qwen3DecoderLayer(cfg, config=draft, layer_idx=0)
    assert not layer.attention_conv.use_qwen_two_tap
    assert not layer.mlp_conv.use_qwen_two_tap


def test_decoder_layer_query_width_validation_and_missing_draft_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_deps(monkeypatch)
    no_draft_vllm, no_draft_cfg = _make_cfg(
        7, top_flag=True, subpath="dflash.config", cls_name="DFlashSpeculatorConfig", has_draft=False
    )
    assert DFlash2Qwen3DecoderLayer(no_draft_vllm, config=no_draft_cfg, layer_idx=0).attention_conv.block_size == 8

    eagle_vllm, eagle_cfg = _make_cfg(7, method="eagle", arch="LlamaForCausalLM")
    with pytest.raises(TypeError, match="DFlashSpeculatorConfig"):
        DFlash2Qwen3DecoderLayer(eagle_vllm, config=eagle_cfg, layer_idx=0)

    bad_vllm, bad_cfg = _make_cfg(0, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
    with pytest.raises(ValueError, match="must be a positive integer"):
        DFlash2Qwen3DecoderLayer(bad_vllm, config=bad_cfg, layer_idx=0)

    bool_vllm, bool_cfg = _make_cfg(True, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
    with pytest.raises(ValueError, match="must be a positive integer"):
        DFlash2Qwen3DecoderLayer(bool_vllm, config=bool_cfg, layer_idx=0)

    dflash2_cls = importlib.import_module(f"{_SPEC_PKG}.dflash2.config").DFlash2SpeculatorConfig
    for bad_query in (0, True):

        def _get_bad_query(_self: Any, value: Any = bad_query) -> Any:
            return value

        with monkeypatch.context() as mp:
            mp.setattr(dflash2_cls, "num_query_tokens", property(_get_bad_query), raising=False)
            vllm_cfg, layer_cfg = _make_cfg(7, subpath="dflash2.config", cls_name="DFlash2SpeculatorConfig")
            with pytest.raises(ValueError, match="must be a positive integer"):
                DFlash2Qwen3DecoderLayer(vllm_cfg, config=layer_cfg, layer_idx=0)
