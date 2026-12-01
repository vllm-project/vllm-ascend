# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from vllm.config import LoadConfig
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

from vllm_ascend.patch.worker import patch_engram_weight_loader

CODES = "layers.1.engram.embed.weight"
SCALES = "layers.1.engram.embed.scale"
PROJECTION = "layers.1.self_attn.q_weight"
LOCAL_EXPERT = "layers.1.mlp.experts.0.gate_proj.weight"
REMOTE_EXPERT = "layers.1.mlp.experts.1.gate_proj.weight"


def _save_weights(path, *names):
    save_file({name: torch.ones(2) for name in names}, path)


@pytest.mark.parametrize(
    ("load_format", "strategy", "use_vl"),
    [("auto", None, False), ("auto", "lazy", True), ("safetensors", "lazy", True)],
)
def test_mixed_shard_filters_engram_before_get_tensor(tmp_path, monkeypatch, load_format, strategy, use_vl):
    from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM
    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

    assert DefaultModelLoader.get_all_weights is patch_engram_weight_loader._get_all_weights_with_node_shared_engram
    mixed = str(tmp_path / "primary.safetensors")
    owner_only = str(tmp_path / "scales.safetensors")
    prefixed = f"model.{CODES}"
    _save_weights(mixed, CODES, PROJECTION, LOCAL_EXPERT, REMOTE_EXPERT, prefixed)
    _save_weights(owner_only, SCALES)
    secondary = tmp_path / "secondary"
    secondary.mkdir()
    draft = str(secondary / "draft.safetensors")
    _save_weights(draft, CODES)
    opened = []
    reads = []

    @contextmanager
    def record_safe_open(path, **kwargs):
        opened.append(path)
        with safe_open(path, **kwargs) as reader:

            def get_tensor(name):
                reads.append((path, name))
                return reader.get_tensor(name)

            yield SimpleNamespace(keys=reader.keys, get_tensor=get_tensor)

    monkeypatch.setattr(patch_engram_weight_loader, "safe_open", record_safe_open)
    monkeypatch.setattr(weight_utils, "safe_open", record_safe_open)
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    loader = DefaultModelLoader(
        LoadConfig(load_format=load_format, safetensors_load_strategy=strategy, use_tqdm_on_load=False)
    )
    loader.local_expert_ids = {0}
    language_model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(language_model)
    language_model.model = SimpleNamespace(node_shared_engram_weight_names=frozenset((CODES, SCALES)))
    model = language_model
    if use_vl:
        model = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
        torch.nn.Module.__init__(model)
        model.language_model = language_model
    model.secondary_weights = (DefaultModelLoader.Source(str(secondary), None, prefix="draft."),)

    weights = dict(loader.get_all_weights(config, model))

    assert sorted(opened) == sorted((mixed, owner_only, draft))
    assert set(reads) == {(mixed, PROJECTION), (mixed, LOCAL_EXPERT), (mixed, prefixed), (draft, CODES)}
    assert set(weights) == {PROJECTION, LOCAL_EXPERT, prefixed, f"draft.{CODES}"}


def test_unshared_model_uses_original_loader(tmp_path):
    _save_weights(tmp_path / "primary.safetensors", CODES, SCALES, PROJECTION)
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors", use_tqdm_on_load=False))

    weights = dict(loader.get_all_weights(config, SimpleNamespace()))

    assert set(weights) == {CODES, SCALES, PROJECTION}


def test_node_shared_respects_core_shard_shuffle(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_utils, "get_world_group", lambda: SimpleNamespace(rank=0))
    owner_only = str(tmp_path / "primary-0.safetensors")
    _save_weights(owner_only, CODES)
    projections = {}
    for i in range(1, 4):
        path = tmp_path / f"primary-{i}.safetensors"
        _save_weights(path, f"projection.{i}")
        projections[str(path)] = f"projection.{i}"
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors", shuffle_safetensors_files=True))
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    model = SimpleNamespace(node_shared_engram_weight_names={CODES})

    expected = [projections[p] for p in weight_utils._shuffle_files(list(projections))]
    assert expected != [
        projections[p] for p in weight_utils._shuffle_files([owner_only, *projections]) if p in projections
    ]
    assert [name for name, _ in loader.get_all_weights(config, model)] == expected


@pytest.mark.parametrize(
    "load_options",
    [
        {"safetensors_load_strategy": "eager"},
        {"safetensors_load_strategy": "prefetch"},
        {"model_loader_extra_config": {"enable_multithread_load": True}},
    ],
)
def test_node_shared_engram_rejects_nonlazy_loaders(tmp_path, load_options):
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors", **load_options))
    model = SimpleNamespace(node_shared_engram_weight_names={CODES, SCALES})

    with pytest.raises(ValueError, match="default lazy safetensors"):
        list(loader.get_all_weights(config, model))
