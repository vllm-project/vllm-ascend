# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for DeepSeek-V4.1 local logits, hooks, and patch compatibility."""

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu.sample.batch_shard import batch_sharded_sampling_enabled

from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode
from vllm_ascend.patch.platform import patch_speculative_config
from vllm_ascend.patch.worker import patch_dspark


def _new_v41_llm() -> AscendDeepseekV41LLMForCausalLM:
    llm = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(llm)
    return llm


def _new_v41_vl(llm: AscendDeepseekV41LLMForCausalLM) -> AscendDeepseekV41ForCausalLM:
    vl = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(vl)
    vl.language_model = llm
    return vl


def _make_processor(vocab_size: int, org_vocab_size: int, head_dtype: torch.dtype | None = None):
    config = VllmConfig()
    with set_current_vllm_config(config):
        processor = AscendLogitsProcessor(vocab_size=vocab_size, org_vocab_size=org_vocab_size)
    processor.projection_hook = None
    processor.head_dtype = head_dtype
    return processor


def test_deepseek_v41_llm_and_vl_compute_logits_local_forward_skip_gather():
    llm = _new_v41_llm()
    llm.lm_head = object()
    expected = torch.randn(3, 8)
    llm.logits_processor = MagicMock(return_value=expected)
    vl = _new_v41_vl(llm)

    hidden = torch.randn(3, 4)
    assert vl.compute_logits_local(hidden) is expected
    llm.logits_processor.assert_called_once_with(llm.lm_head, hidden, skip_gather=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_deepseek_v41_vl_satisfies_batch_sharded_sampling_gate(enabled):
    vl = _new_v41_vl(_new_v41_llm())
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=enabled),
    )
    assert batch_sharded_sampling_enabled(vllm_config, vl) is enabled


@pytest.mark.parametrize("shared_head", [False, True])
def test_tp1_compute_logits_local_matches_compute_logits_after_org_vocab_trim(shared_head):
    # Padded vocab (8) > org_vocab_size (6): skip_gather=True keeps padding
    # columns while compute_logits trims to org_vocab_size on TP1.
    processor = _make_processor(vocab_size=8, org_vocab_size=6)
    weight = torch.randn(8, 4)
    lm_head = SimpleNamespace(
        tp_size=1,
        parallel_mode=VocabParallelMode.STANDARD,
        projection_hook=None,
        quant_method=SimpleNamespace(apply=lambda layer, x, bias=None: x @ weight.t()),
        bias=None,
    )

    llm = _new_v41_llm()
    llm.lm_head = lm_head
    llm.logits_processor = processor
    vl = _new_v41_vl(llm)

    hidden = torch.randn(3, 4)
    local_logits = vl.compute_logits_local(hidden)
    full_logits = vl.compute_logits(hidden)

    assert local_logits.shape == (3, 8)
    assert full_logits.shape == (3, 6)
    torch.testing.assert_close(local_logits[..., : processor.org_vocab_size], full_logits, rtol=0, atol=0)

    if shared_head:
        # A draft or auxiliary processor sharing the same lm_head must produce
        # identical local logits under skip_gather=True.
        shared_processor = _make_processor(vocab_size=8, org_vocab_size=6)
        shared_local = shared_processor(lm_head, hidden, skip_gather=True)
        torch.testing.assert_close(shared_local, local_logits, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("hook_owner", ["head", "processor"])
def test_ascend_logits_processor_hook_layering(monkeypatch, tp_size, hook_owner):
    processor = _make_processor(vocab_size=8, org_vocab_size=8)
    hook_out = torch.full((2, 4), 7.0)
    fallback_out = torch.full((2, 4), 3.0)
    hook = MagicMock(return_value=hook_out)

    processor.projection_hook = hook if hook_owner == "processor" else None
    lm_head = SimpleNamespace(
        tp_size=tp_size,
        projection_hook=hook if hook_owner == "head" else None,
    )
    monkeypatch.setattr(LogitsProcessor, "_apply_head", lambda self, head, x, bias: fallback_out)

    hidden = torch.randn(2, 4)
    result = processor._apply_head(lm_head, hidden, None)

    if hook_owner == "processor" or tp_size == 1:
        assert result is hook_out
        hook.assert_called_once_with(lm_head, hidden, processor.head_dtype)
    else:
        assert result is fallback_out
        hook.assert_not_called()


def test_logits_processor_quantized_head_dtype_contract():
    class _FakeQuantMethod:
        def apply(self, layer, x, bias=None):
            return torch.ones((x.shape[0], 4), dtype=x.dtype)

    assert not isinstance(_FakeQuantMethod(), UnquantizedLinearMethod)
    lm_head = SimpleNamespace(
        tp_size=2,
        projection_hook=None,
        quant_method=_FakeQuantMethod(),
    )
    hidden = torch.randn(2, 4, dtype=torch.bfloat16)

    # Default target processor rejects a quantized head when head_dtype != hidden_states.dtype.
    processor = _make_processor(vocab_size=4, org_vocab_size=4, head_dtype=torch.float32)
    with pytest.raises(ValueError, match="unquantized"):
        processor._get_logits(hidden, lm_head, skip_gather=True)

    # Newer upstream pins expose allow_quantized_head as an instance attribute on
    # LogitsProcessor (set to True for quantized draft heads).
    if hasattr(processor, "allow_quantized_head"):
        processor.allow_quantized_head = True
        out = processor._get_logits(hidden, lm_head, skip_gather=True)
        assert out.dtype == torch.float32
        assert out.shape == (2, 4)


def test_deepseek_v41_plain_sampling_toggle_dispatch_and_parity():
    """Toggling enable_batch_sharded_sampling without DSpark routes through compute_logits_local."""
    processor = _make_processor(vocab_size=8, org_vocab_size=6)
    weight = torch.randn(8, 4)
    lm_head = SimpleNamespace(
        tp_size=1,
        parallel_mode=VocabParallelMode.STANDARD,
        projection_hook=None,
        quant_method=SimpleNamespace(apply=lambda layer, x, bias=None: x @ weight.t()),
        bias=None,
    )
    llm = _new_v41_llm()
    llm.lm_head = lm_head
    llm.logits_processor = processor
    vl = _new_v41_vl(llm)

    calls: list[str] = []
    orig_full = vl.compute_logits
    orig_local = vl.compute_logits_local
    vl.compute_logits = lambda h: (calls.append("full"), orig_full(h))[1]
    vl.compute_logits_local = lambda h: (calls.append("local"), orig_local(h))[1]

    hidden = torch.randn(4, 4)
    outputs = {}
    for enabled in (False, True):
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_batch_sharded_sampling=enabled),
        )
        if batch_sharded_sampling_enabled(vllm_config, vl):
            logits = vl.compute_logits_local(hidden)[..., : processor.org_vocab_size]
        else:
            logits = vl.compute_logits(hidden)
        outputs[enabled] = logits.argmax(dim=-1)

    assert calls == ["full", "local"]
    assert torch.equal(outputs[True], outputs[False])


def test_patch_speculative_config_and_patch_dspark_preserve_deepseek_v41_contracts(monkeypatch):
    """Verify patch_speculative_config normalization and patch_dspark target quant inheritance."""

    @dataclass
    class _ArchConfig:
        architectures: list[str]
        model_type: str
        is_mm_prefix_lm: bool = True
        num_experts: int = 0
        text_model_type: str | None = None
        num_experts_per_token: int | None = None

    class _Cfg:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def update(self, updates):
            self.__dict__.update(updates)

    text_cfg = _Cfg(
        model_type="deepseek_v41_text",
        dspark_target_layer_ids=[0, 1, 2],
        dspark_n_routed_experts=16,
        dspark_num_experts_per_tok=2,
        num_nextn_predict_layers=3,
    )
    hf_cfg = _Cfg(
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        text_config=text_cfg,
    )
    registry = SimpleNamespace(
        inspect_model_cls=lambda archs, cfg: ("model_info", archs[0]),
    )
    draft_model_cfg = SimpleNamespace(
        hf_config=hf_cfg,
        model_arch_config=_ArchConfig(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41"),
        registry=registry,
    )
    patch_speculative_config._normalize_deepseek_dspark_draft(draft_model_cfg)
    assert hf_cfg.architectures == ["DeepseekV41DSparkModel"]
    assert draft_model_cfg._architecture == "DeepseekV41DSparkModel"
    assert draft_model_cfg.model_arch_config.num_experts == 16

    # Same-checkpoint DeepSeek-V4.1 DSpark inherits target quant_config via patch_dspark.
    target_quant = object()
    observed_quant = []

    def _fake_load(target_model, vllm_config):
        observed_quant.append(patch_dspark.model_utils.get_draft_quant_config(vllm_config))
        return "loaded_draft"

    monkeypatch.setattr(patch_dspark, "_original_load_dspark_model", _fake_load)
    monkeypatch.setattr(patch_dspark, "resolve_spec_pp_support", lambda _: None)
    monkeypatch.setattr(patch_dspark, "draft_config_context", lambda: nullcontext())
    vllm_config = SimpleNamespace(
        quant_config=target_quant,
        model_config=SimpleNamespace(model="/ckpt/deepseek-v41"),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model="/ckpt/deepseek-v41",
                architectures=["DeepseekV41DSparkModel"],
            )
        ),
    )
    assert patch_dspark._load_dspark_model_with_target_quant(object(), vllm_config) == "loaded_draft"
    assert observed_quant == [target_quant]
