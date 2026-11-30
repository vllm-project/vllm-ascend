# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from types import SimpleNamespace

from torch import nn
from vllm.config import CompilationMode
from vllm.model_executor.models import qwen3_vl as upstream

from vllm_ascend.models import qwen3_vl as ascend


def test_vision_block_installation_preserves_weights_and_scope(monkeypatch):
    cfg = SimpleNamespace(compilation_config=SimpleNamespace(mode=CompilationMode.NONE, compile_mm_encoder=False))
    # Use actual block construction without initializing tensor parallelism.
    monkeypatch.setattr(upstream, "Qwen2_5_VisionAttention", lambda **kwargs: nn.Linear(4, 4))
    monkeypatch.setattr(upstream, "Qwen3_VisionMLP", lambda *args, **kwargs: nn.Linear(4, 4))
    monkeypatch.setattr(ascend, "HAS_TRITON", True)
    original_forward = upstream.Qwen3_VisionBlock.forward
    block = upstream.Qwen3_VisionBlock(dim=4, num_heads=1, mlp_hidden_dim=4, vllm_config=cfg)

    class Tower(nn.Module):
        pass

    class Model(nn.Module):
        @contextmanager
        def _mark_tower_model(self, *args):
            yield

    class AscendModel(ascend.AscendQwen3VisionMixin, Model):
        pass

    monkeypatch.setattr(ascend, "Qwen3_VisionTransformer", Tower)
    model = AscendModel()
    with model._mark_tower_model(cfg, {"image", "video"}):
        model.visual = Tower()
        model.visual.blocks = nn.ModuleList([block])
        before = dict(model.named_parameters())

    assert type(model.visual.blocks[0]) is ascend.AscendQwen3VisionBlock
    assert dict(model.named_parameters()).keys() == before.keys()
    assert all(before[name] is value for name, value in model.named_parameters())
    assert upstream.Qwen3_VisionBlock.forward is original_forward

    # A stage without a vision tower must be left alone.
    placeholder = nn.Identity()
    with model._mark_tower_model(cfg, {"image", "video"}):
        model.visual = placeholder
    assert model.visual is placeholder
