# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Make unsupported combinations fail at configuration, before weight loading."""

import sys
from copy import copy
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_ascend.attention.tree_attention.common_tree import (
    enforce_tree_scheduler,
    get_tree_spec_config,
    max_decode_width,
)


def glm_config():
    return NS(
        speculative_config=NS(
            method="dflash",
            draft_model_config=NS(architectures=["DFlash2DraftModel"]),
            num_speculative_tokens=15,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
            prefill_context_kv_only=False,
            draft_decode_context_parallel_size=None,
        ),
        model_config=NS(
            architectures=["GlmMoeDsaForCausalLM"],
            dtype=torch.bfloat16,
            hf_text_config=NS(index_topk=2048),
            max_model_len=16384,
            logits_processors=None,
        ),
        parallel_config=NS(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=NS(async_scheduling=False, max_num_seqs=8),
        kv_transfer_config=None,
        cache_config=NS(use_replayssm=False, block_size=128, enable_prefix_caching=False),
        attention_config=NS(indexer_kv_dtype="fp8"),
        additional_config={
            "tree_spec_config": dict(budget=15, candidate_size=16, draft_lm_head="/weights/head.safetensors")
        },
    )


def qwen_config():
    config = glm_config()
    config.model_config.architectures = ["Qwen3_5ForConditionalGeneration"]
    config.scheduler_config.async_scheduling = True
    config.additional_config = {"tree_spec_config": {"budget": 32}}
    return config


@pytest.mark.parametrize("budget,depth", [(3, 3), (7, 7), (15, 15), (31, 15), (63, 15)])
@pytest.mark.parametrize("batch_size,max_model_len", [(1, 1024), (3, 2048), (5, 8192), (8, 16384), (8, 2**20 + 128)])
def test_glm_tree_config(batch_size, max_model_len, budget, depth):
    config = glm_config()
    config.additional_config["tree_spec_config"]["budget"] = budget
    config.speculative_config.num_speculative_tokens = config.num_speculative_tokens = depth
    config.scheduler_config.scheduler_cls = None
    config.scheduler_config.max_num_seqs = batch_size
    config.model_config.max_model_len = max_model_len
    tree = get_tree_spec_config(config)
    assert tree is not None
    tree.validate_runtime(config)
    assert max_decode_width(config) == budget + 1
    assert tree.indexer_scratch_blocks(batch_size) == 2 * (budget + 1) * batch_size
    enforce_tree_scheduler(config)
    scheduler = "vllm_ascend.core.tree_scheduler.TreeScheduler" if budget != depth else None
    assert config.scheduler_config.scheduler_cls == scheduler
    assert tree.target_config(config).speculative_config.num_speculative_tokens == budget
    assert config.speculative_config.num_speculative_tokens == depth


def test_glm_tree_sampling_options():
    config = glm_config()
    tree = get_tree_spec_config(config)
    for temperature in (0.0, 0.5, 1.0):
        tree.validate_sampling_params(SamplingParams(temperature=temperature))
    for params in (SamplingParams(top_k=16), SamplingParams(top_p=0.9), SamplingParams(logprobs=1)):
        with pytest.raises(VLLMValidationError):
            tree.validate_sampling_params(params)
    config.additional_config.clear()
    assert get_tree_spec_config(config) is None


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("tree", "candidate_size", 64),
        ("tree", "budget", 0),
        ("tree", "budget", 7),
        ("tree", "budget", 14),
        ("tree", "budget", 16),
        ("tree", "budget", 64),
        ("tree", "budget", "15"),
        ("tree", "draft_lm_head", ""),
        ("tree", "unknown", 1),
        ("cache_config", "enable_prefix_caching", True),
        ("cache_config", "use_replayssm", True),
        ("cache_config", "block_size", 64),
        ("attention_config", "indexer_kv_dtype", "int8"),
        ("attention_config", "indexer_kv_dtype", "auto"),
        ("model_config", "logits_processors", ["example:BanToken"]),
        ("speculative_config", "enable_adaptive_verification", True),
        ("speculative_config", "draft_model_config", NS(architectures=["DFlashDraftModel"])),
        ("speculative_config", "prefill_context_kv_only", True),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "max_dcp_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("tree", "draft_lm_head", None),
        ("scheduler_config", "async_scheduling", True),
        ("scheduler_config", "max_num_seqs", 9),
        ("parallel_config", "tensor_parallel_size", 4),
        ("model_config", "architectures", ["Qwen3_5ForConditionalGeneration"]),
        ("speculative_config", "num_speculative_tokens", 0),
        ("speculative_config", "num_speculative_tokens", 16),
    ],
)
def test_glm_rejects_incompatible_config(group, key, value):
    config = glm_config()
    if group == "tree":
        config.additional_config["tree_spec_config"][key] = value
    else:
        setattr(getattr(config, group), key, value)
    with pytest.raises(ValueError):
        get_tree_spec_config(config).validate_runtime(config)


def test_glm_rejects_insufficient_lattice():
    config = glm_config()
    config.additional_config["tree_spec_config"]["budget"] = 63
    config.speculative_config.num_speculative_tokens = 1
    with pytest.raises(ValueError, match="at least two draft levels"):
        get_tree_spec_config(config).validate_runtime(config)


@pytest.mark.parametrize(
    "limit,mode,expected",
    [(64, "FULL_DECODE_ONLY", [16, 32, 64]), (8, "FULL_DECODE_ONLY", [32, 64]), (64, "NONE", [32, 64])],
)
def test_capture_sizes_respect_graph_limits(limit, mode, expected):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.attention.tree_attention.common_tree import ensure_tree_capture_sizes

    config = glm_config()
    config.scheduler_config.max_num_batched_tokens = 128
    config.compilation_config = NS(
        cudagraph_mode=CUDAGraphMode[mode], max_cudagraph_capture_size=limit, cudagraph_capture_sizes=[32, 64]
    )
    ensure_tree_capture_sizes(config)
    assert config.compilation_config.cudagraph_capture_sizes == expected
    config.additional_config.clear()
    config.compilation_config.cudagraph_capture_sizes = [32]
    ensure_tree_capture_sizes(config)
    assert config.compilation_config.cudagraph_capture_sizes == [32]


def test_tree_attention_backend_is_selected_per_engine(monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_ascend.attention import backend_selector
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.platform import NPUPlatform

    glm, qwen = glm_config(), qwen_config()
    glm_tree, qwen_tree = get_tree_spec_config(glm), get_tree_spec_config(qwen)
    assert glm_tree.is_glm and glm_tree.candidate_size == 16
    assert not qwen_tree.is_glm and qwen_tree.candidate_size == 64
    qwen_tree.validate_runtime(qwen)
    qwen.quant_config = None

    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setattr(backend_selector, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "_validate_flash_attn_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "_validate_flash_attn_npu_3", lambda *_: False)
    monkeypatch.setattr(backend_selector, "util", NS(find_spec=lambda _: None))

    dense = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    sparse = dense._replace(use_mla=True, use_sparse=True, kv_cache_dtype="fp8")
    with set_current_vllm_config(glm):
        assert NPUPlatform.get_attn_backend_cls(None, sparse) == "vllm_ascend.attention.sfa_v1.AscendSFABackend"
    with set_current_vllm_config(qwen), pytest.raises(ValueError, match="fa3_custom_mask"):
        NPUPlatform.get_attn_backend_cls(None, dense)

    mask = ModuleType("flash_attn_npu_3.custom_mask")
    mask.fa3_custom_mask = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, mask.__name__, mask)
    monkeypatch.setattr(backend_selector, "util", NS(find_spec=lambda _: object()))
    with set_current_vllm_config(qwen):
        assert NPUPlatform.get_attn_backend_cls(None, dense) == (
            "vllm_ascend.attention.tree_attention.fa3_tree.AscendTreeDraftFA3AttentionBackend"
        )
    with set_current_vllm_config(glm):
        assert NPUPlatform.get_attn_backend_cls(None, sparse) == "vllm_ascend.attention.sfa_v1.AscendSFABackend"


@pytest.mark.parametrize("tree_first", [True, False])
def test_tree_admission_is_engine_local(tree_first, monkeypatch):
    from vllm.config import DeviceConfig
    from vllm.v1.engine.input_processor import InputProcessor

    from tests.ut.config.test_ascend_config import VllmConfig
    from vllm_ascend import ascend_config
    from vllm_ascend.platform import NPUPlatform

    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    for field in ("_ASCEND_CONFIG", "_INIT_VLLM_CONFIG", "_MEGA_MOE_SUPPORTED"):
        monkeypatch.setattr(ascend_config, field, None)

    # The linear and GLM engines share model settings before initialization.
    # Each tree engine installs its own guard without affecting the linear one.
    sample = glm_config()
    configs = {kind: VllmConfig(device_config=DeviceConfig(device="cpu")) for kind in ("linear", "glm", "qwen")}
    shared = configs["linear"].model_config
    shared.runner_type = "generate"
    for field, value in vars(sample.model_config).items():
        setattr(shared, field, value)
    qwen = qwen_config()
    qwen_model = copy(shared)
    qwen_model.architectures = qwen.model_config.architectures
    validators = {}
    order = ("glm", "qwen", "linear") if tree_first else ("linear", "qwen", "glm")
    for kind in order:
        config = configs[kind]
        config.model_config = qwen_model if kind == "qwen" else shared
        config.speculative_config = sample.speculative_config
        config.parallel_config.tensor_parallel_size = 8
        config.cache_config.block_size = 128
        config.cache_config.enable_prefix_caching = False
        config.scheduler_config.async_scheduling = kind == "qwen"
        config.scheduler_config.max_num_seqs = 8
        config.attention_config.indexer_kv_dtype = "fp8"
        config.additional_config = {"linear": {}, "glm": sample.additional_config, "qwen": qwen.additional_config}[kind]
        ascend_config.init_ascend_config(config)
        frontend = InputProcessor.__new__(InputProcessor)
        frontend.model_config = config.model_config
        validators[kind] = frontend._build_logits_processors_params_validator()
        assert shared.logits_processors is qwen_model.logits_processors is None

    for params in (SamplingParams(logprobs=1), SamplingParams(top_k=32), SamplingParams(top_p=0.9)):
        validators["linear"](params)
        # The platform callback has no engine argument.
        NPUPlatform.validate_request({}, params)
        for kind in ("glm", "qwen"):
            with pytest.raises(VLLMValidationError):
                validators[kind](params)
    for kind in ("glm", "qwen"):
        for temp in (0.0, 0.5):
            validators[kind](SamplingParams(temperature=temp))


def test_tree_rejects_installed_logits_processor(monkeypatch):
    config = glm_config()
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kwargs: [NS(name="example")])
    with pytest.raises(ValueError, match="logits processor"):
        get_tree_spec_config(config).validate_runtime(config)


def test_tree_worker_guard_keeps_logits_and_rejects_bypassed_requests():
    from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors

    from vllm_ascend.attention.tree_attention.sampling import register_tree_sampling_guard

    config = glm_config()
    register_tree_sampling_guard(config)
    get_tree_spec_config(config).validate_runtime(config)
    register_tree_sampling_guard(config)
    assert len(config.model_config.logits_processors) == 1
    states = NS(
        device=torch.device("cpu"),
        max_num_reqs=1,
        vocab_size=2,
        all_token_ids=None,
        prompt_len=None,
        prefill_len=None,
        total_len=None,
    )
    [guard] = build_custom_logits_processors(config, states, False, config.model_config.logits_processors)
    logits = torch.tensor([[0.0, 100.0]])
    for temp in (0.0, 0.5):
        assert guard.add_request(0, SamplingParams(temperature=temp)) is False
        assert guard.apply(logits, None) is logits
    with pytest.raises(VLLMValidationError):
        guard.add_request(0, SamplingParams(logit_bias={1: -100.0}))
