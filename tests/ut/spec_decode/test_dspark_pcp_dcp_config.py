# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import ParallelConfig
from vllm.v1.attention import selector as selector_module
from vllm.v1.attention.selector import AttentionSelectorConfig
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.patch.worker import patch_dflash_speculator
from vllm_ascend.worker.v2 import model_runner
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.pcp_utils import build_dspark_draft_config


@dataclass
class _FakeEngramConfig:
    dp_shared_memory: bool = True


def _config(*, pp=1, pcp=8, dcp=8, dp=1, use_mla=True, method="dspark", model_type="k3_dspark", engram_shared=False):
    parallel = ParallelConfig(
        tensor_parallel_size=1,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
        cp_kv_cache_interleave_size=128,
    )
    draft = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type), use_mla=use_mla)
    speculative = SimpleNamespace(
        method=method,
        draft_model_config=draft,
        target_parallel_config=parallel,
        draft_decode_context_parallel_size=dcp if use_mla else 1,
        enable_adaptive_verification=False,
    )
    speculator_config_cls = DSparkSpeculatorConfig if method == "dspark" else DFlashSpeculatorConfig
    speculative.speculator_config = speculator_config_cls(speculative)
    engram_config = _FakeEngramConfig() if engram_shared else None
    return SimpleNamespace(parallel_config=parallel, engram_config=engram_config, speculative_config=speculative)


@pytest.mark.parametrize(
    ("speculator_cls", "method", "pcp", "dcp", "use_mla"),
    [
        (AscendDSparkSpeculator, "dspark", 2, 2, True),
        (AscendDSparkSpeculator, "dspark", 8, 8, True),
        (AscendDSparkSpeculator, "dspark", 4, 1, False),
        (AscendDFlashSpeculator, "dflash", 4, 1, False),
        (AscendDFlashSpeculator, "dflash", 4, 4, True),
    ],
)
def test_replicated_draft_constructor_keeps_physical_pcp_topology(
    monkeypatch, speculator_cls, method, pcp, dcp, use_mla
):
    # TODO(vllm-project/vllm#65643): Drop this patch-binding assertion once
    # upstream DFlashSpeculator.__init__ stops rewriting prefill_context_parallel_size=1.
    assert dflash_speculator.replace is patch_dflash_speculator._preserve_pcp_replace
    config = _config(pcp=pcp, dcp=dcp, use_mla=use_mla, method=method)
    observed = []

    class Constructed(Exception):
        pass

    def parent_init(self, draft_config, device):
        observed.append(draft_config.parallel_config)
        raise Constructed

    monkeypatch.setattr(DraftModelSpeculator, "__init__", parent_init)
    with pytest.raises(Constructed):
        speculator_cls(config, torch.device("cpu"))
    (parallel,) = observed
    assert parallel.prefill_context_parallel_size == pcp
    assert parallel.decode_context_parallel_size == (dcp if use_mla else 1)
    assert parallel.cp_kv_cache_interleave_size == 128
    assert config.parallel_config.prefill_context_parallel_size == pcp
    # Outside DFlashSpeculator.__init__, ParallelConfig validation remains strict.
    if dcp > 1:
        with pytest.raises(ValueError, match="must be divisible"):
            dflash_speculator.replace(config.parallel_config, prefill_context_parallel_size=1)


def test_runner_parent_constructs_upstream_dspark_with_preserved_pcp_and_dcp(monkeypatch):
    config = _config(pp=2, pcp=8, dcp=8)
    observed = []

    class DraftBaseReached(Exception):
        pass

    def construct_upstream_draft(self, runner_config, device):
        # On the last PP stage the parent constructs DSpark before Ascend's
        # own speculator factory is called.
        DSparkSpeculator(runner_config, device)

    def stop_at_draft_base(self, draft_config, device):
        observed.append(draft_config.parallel_config)
        raise DraftBaseReached

    monkeypatch.setattr(model_runner, "get_ascend_config", lambda: SimpleNamespace())
    monkeypatch.setattr(model_runner, "set_potential_max_tokens", lambda config: None)
    monkeypatch.setattr(model_runner, "resolve_spec_pp_support", lambda config: None)
    monkeypatch.setattr(model_runner, "torch_cuda_wrapper", nullcontext)
    monkeypatch.setattr(model_runner.GPUModelRunner, "__init__", construct_upstream_draft)
    monkeypatch.setattr(DraftModelSpeculator, "__init__", stop_at_draft_base)

    with pytest.raises(DraftBaseReached):
        model_runner.NPUModelRunner(config, torch.device("cpu"))

    (draft_parallel,) = observed
    assert draft_parallel.pipeline_parallel_size == 2
    assert draft_parallel.prefill_context_parallel_size == 8
    assert draft_parallel.decode_context_parallel_size == 8
    assert config.parallel_config.prefill_context_parallel_size == 8


# TODO(vllm-project/vllm#65643): Remove once patch_dflash_speculator._preserve_pcp_replace is deleted.
def test_preserve_pcp_replace_keeps_other_validation_and_thread_isolation():
    config = _config(pcp=8, dcp=8)

    def unrelated_thread():
        with pytest.raises(ValueError, match="must be divisible"):
            dflash_speculator.replace(config.parallel_config, prefill_context_parallel_size=1)

    token = patch_dflash_speculator._IN_DFLASH_INIT.set(True)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(unrelated_thread).result()
        with pytest.raises(ValueError):
            dflash_speculator.replace(config.parallel_config, prefill_context_parallel_size=1, tensor_parallel_size=0)
        with pytest.raises(ValueError):
            dflash_speculator.replace(
                config.parallel_config, prefill_context_parallel_size=1, decode_context_parallel_size=3
            )
    finally:
        patch_dflash_speculator._IN_DFLASH_INIT.reset(token)
    unrelated_thread()


def test_build_dspark_draft_config_clears_engram_dp_shared_memory_only():
    config = _config(pcp=4, dcp=4, dp=1, engram_shared=True)
    draft = build_dspark_draft_config(config)
    assert draft is not config
    assert draft.parallel_config is config.parallel_config
    assert draft.parallel_config.prefill_context_parallel_size == 4
    assert draft.parallel_config.decode_context_parallel_size == 4
    assert draft.engram_config.dp_shared_memory is False
    assert config.engram_config.dp_shared_memory is True


# TODO(vllm-project/vllm#65643): Switch these selector tests to upstream
# vllm.v1.attention.selector.get_attn_backend once _ReplicatedDraftAwareBackendCache is deleted.
@pytest.mark.parametrize(
    ("model_tag", "expected_use_pcp"),
    [
        ("backbone", True),
        ("dflash_head", False),
        ("dspark_head", False),
    ],
)
def test_selector_clears_use_pcp_for_replicated_draft_tags(monkeypatch, model_tag, expected_use_pcp):
    seen_use_pcp: list[bool] = []

    def fake_cached(backend, attn_selector_config, num_heads=None, *, _run_kv_cache_dtype=None):
        seen_use_pcp.append(attn_selector_config.use_pcp)
        return f"backend-pcp-{attn_selector_config.use_pcp}"

    monkeypatch.setattr(patch_dflash_speculator, "_original_cached_get_attn_backend", fake_cached)
    selector_cfg = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=128,
        use_mla=False,
        use_pcp=True,
    )
    tag_ctx = nullcontext() if model_tag == "backbone" else set_model_tag(model_tag)
    with tag_ctx:
        result = selector_module._cached_get_attn_backend(None, selector_cfg, num_heads=8)
    assert seen_use_pcp == [expected_use_pcp]
    assert result == f"backend-pcp-{expected_use_pcp}"


def test_selector_cache_isolates_backbone_and_replicated_draft(monkeypatch):
    from functools import cache

    calls: list[bool] = []

    @cache
    def memoized(backend, attn_selector_config, num_heads=None, *, _run_kv_cache_dtype=None):
        calls.append(attn_selector_config.use_pcp)
        return f"backend-pcp-{attn_selector_config.use_pcp}"

    monkeypatch.setattr(patch_dflash_speculator, "_original_cached_get_attn_backend", memoized)
    selector_cfg = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=128,
        use_mla=False,
        use_pcp=True,
    )
    assert selector_module._cached_get_attn_backend(None, selector_cfg, num_heads=8) == "backend-pcp-True"
    with set_model_tag("dspark_head"):
        assert selector_module._cached_get_attn_backend(None, selector_cfg, num_heads=8) == "backend-pcp-False"
    with set_model_tag("dflash_head"):
        assert selector_module._cached_get_attn_backend(None, selector_cfg, num_heads=8) == "backend-pcp-False"
    assert calls == [True, False]
    assert selector_module._cached_get_attn_backend.cache_info().currsize == 2
