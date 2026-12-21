# SPDX-License-Identifier: Apache-2.0
"""Check that the experimental FA3 selector never changes the verifier."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.compilation import backends
from vllm.v1.attention.backend import AttentionType

from vllm_ascend import platform
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.fixture
def selection(monkeypatch):
    hf = NS(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=6,
        sliding_window=4096,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        dflash_config={},
    )
    target = NS(hf_text_config=NS(model_type="qwen3_5_moe_text"))
    spec = NS(
        method="dflash",
        num_speculative_tokens=5,
        target_model_config=target,
        draft_tensor_parallel_size=8,
        draft_model_config=NS(hf_text_config=hf, architectures=["DFlashDraftModel"]),
    )
    config = NS(
        model_config=target,
        speculative_config=spec,
        cache_config=NS(cache_dtype="auto", block_size=4608),
        parallel_config=NS(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    selector = NS(head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", attn_type=AttentionType.DECODER)
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(platform.util, "find_spec", lambda name: True)
    monkeypatch.setattr(platform, "_load_dflash_fa3", Mock())
    monkeypatch.setattr(platform, "get_ascend_config", lambda: NS(enable_dflash_fa3=True))
    return selector, config, spec, hf


@pytest.mark.parametrize("width", [3, 5])
@pytest.mark.parametrize(("tp", "dp"), [(8, 1), (8, 2), (4, 1), (4, 2), (2, 4), (2, 8)])
def test_draft_only(selection, monkeypatch, width, tp, dp):
    selector, config, spec, hf = selection
    config.parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = tp
    config.parallel_config.data_parallel_size = dp
    spec.num_speculative_tokens = width
    assert platform._select_dflash_fa3(selector)
    monkeypatch.setattr(backends, "model_tag", "backbone")
    assert not platform._select_dflash_fa3(selector)


@pytest.mark.parametrize(
    ("which", "field", "invalid"),
    [
        (0, "kv_cache_dtype", "int8"),
        (0, "head_size", 256),
        (0, "has_sink", True),
        (0, "use_dcp", True),
        (2, "num_speculative_tokens", 7),
        (2, "method", "qwen3_5_mtp"),
        (2, "draft_tensor_parallel_size", 2),
        (3, "head_dim", 256),
        (3, "layer_types", ["sliding_attention"] * 6),
        (3, "is_causal", True),
        (3, "dflash_config", {"causal": False}),
        (3, "sliding_window", 2048),
    ],
)
def test_incompatible_drafts(selection, which, field, invalid):
    setattr(selection[which], field, invalid)
    assert not platform._select_dflash_fa3(selection[0])
    platform._load_dflash_fa3.assert_not_called()


@pytest.mark.parametrize(
    ("field", "size"),
    [
        ("tensor_parallel_size", 1),
        ("tensor_parallel_size", 3),
        ("tensor_parallel_size", 16),
        ("pipeline_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
    ],
)
def test_unsupported_parallel_layouts(selection, field, size):
    selector, config, spec, _ = selection
    setattr(config.parallel_config, field, size)
    spec.draft_tensor_parallel_size = config.parallel_config.tensor_parallel_size
    assert not platform._select_dflash_fa3(selector)
    platform._load_dflash_fa3.assert_not_called()


def test_missing_extension(selection):
    platform._load_dflash_fa3.side_effect = ImportError("missing wheel")
    assert not platform._select_dflash_fa3(selection[0])


def test_opt_in(selection, monkeypatch):
    monkeypatch.setattr(platform, "get_ascend_config", lambda: NS(enable_dflash_fa3=False))
    assert not platform._select_dflash_fa3(selection[0])
    platform._load_dflash_fa3.assert_not_called()


def test_fa3_graph_replay_skips_host_fia_update(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager, DFlashCudaGraphManager

    manager = object.__new__(DFlashAclGraphManager)
    backend = NS(dflash_device_schedule=True)
    manager.speculator = NS(attn_backends={"swa": backend, "full": backend})
    replay = Mock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = NS(num_tokens=96)
    assert manager.run_fullgraph(desc) is replay.return_value
    replay.assert_called_once_with(desc)
