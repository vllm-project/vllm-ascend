# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ordinary entrypoint contracts; synthetic block is not a FIA accuracy test."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.distributed import parallel_state
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE, image_token_types

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41Aligner, DeepseekV41ViT
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


class PatchEmbed(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.input_norm = SimpleNamespace(input_dtype=None)
        self.proj = nn.Linear(3, 8).to(dtype)

    def forward(self, x):
        return self.proj(x.flatten(1))


class IsolatedBlock(nn.Module):
    """A position-sensitive reduction with explicit per-image boundaries."""

    def __init__(self):
        super().__init__()
        self.attn = SimpleNamespace(hidden_size=8, tp_size=1, attn=SimpleNamespace(attn_backend=None))
        self.calls = 0
        self.cu_seqlens: torch.Tensor | None = None

    def forward(self, x, cos, sin, cu_seqlens=None, max_seqlen=None):
        self.calls += 1
        self.cu_seqlens = None if cu_seqlens is None else cu_seqlens.clone()
        assert cos.dtype == sin.dtype == torch.float32
        endpoints = [0, len(x)] if cu_seqlens is None else cu_seqlens.tolist()
        chunks = [x[a:b] + x[a:b].mean(0) for a, b in zip(endpoints[:-1], endpoints[1:])]
        return torch.cat(chunks) + (cos.mean((1, 2)) + sin.mean((1, 2))).to(x.dtype)[:, None]


def make_model(dtype=torch.float32):
    torch.manual_seed(12)
    model = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(model)
    model.use_pcp_vision = False
    model.config = SimpleNamespace(vision_downsample_ratio=2, vision_dim=8, hidden_size=6)
    model.vision = DeepseekV41ViT.__new__(DeepseekV41ViT)
    nn.Module.__init__(model.vision)
    model.vision.rope_dim = 4
    model.vision.rope_theta = 10000.0
    model.vision.patch_embed = PatchEmbed(dtype)
    model.vision.blocks = nn.ModuleList([IsolatedBlock()])
    model.vision.norm = nn.Identity()
    model.aligner = DeepseekV41Aligner(model.config).to(dtype)
    for name, value in [("image_start", 11), ("image_newline", 22), ("image_end", 33)]:
        setattr(model, name, nn.Parameter(torch.full((6,), float(value))))
    return model


def inputs(grids):
    llm = [[-(-h // 2), -(-w // 2)] for h, w in grids]
    return dict(
        patches=torch.randn(sum(h * w for h, w in grids), 3, 1, 1, dtype=torch.float32),
        vit_grid=torch.tensor(grids, dtype=torch.int64).reshape(-1, 2),
        llm_grid=torch.tensor(llm, dtype=torch.int64).reshape(-1, 2),
        types=torch.cat([image_token_types(h, w) for h, w in llm]) if llm else torch.empty(0, dtype=torch.int64),
    )


def serial(model, data):
    outputs = []
    p = 0
    for (h, w), (lh, lw) in zip(data["vit_grid"].tolist(), data["llm_grid"].tolist(), strict=True):
        rows = model._encode_image(data["patches"][p : p + h * w].to(model.aligner.w1.weight.dtype), h, w)
        # Assemble the reference independently of the production span helper.
        grid = rows.reshape(lh, lw, -1)
        newline = model.image_newline.to(rows.dtype).expand(lh, 1, -1)
        payload = torch.cat([grid, newline], dim=1).flatten(0, 1)
        outputs.append(
            torch.cat([model.image_start[None].to(rows.dtype), payload, model.image_end[None].to(rows.dtype)])
        )
        p += h * w
    return tuple(outputs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("grids", [[[3, 5], [2, 4], [1, 1]], [[3, 5]]])
@torch.inference_mode()
def test_entrypoint_matches_serial_and_owns_storage(grids, dtype):
    model = make_model(dtype)
    # Processor patches can be FP32 even when the vision weights are BF16.
    data = inputs(grids)
    patches_before = data["patches"].clone()
    expected = serial(model, data)
    model.vision.blocks[0].calls = 0
    actual = model.embed_multimodal(**data)
    block = model.vision.blocks[0]
    assert block.calls == 1
    if len(grids) == 1:
        assert block.cu_seqlens is None
    else:
        expected_cu_seqlens = [sum(h * w for h, w in grids[:i]) for i in range(len(grids) + 1)]
        torch.testing.assert_close(block.cu_seqlens, torch.tensor(expected_cu_seqlens, dtype=torch.int32))
    assert len(actual) == len(grids)
    token_types = data["types"].split([len(item) for item in expected])
    for a, b, kinds in zip(actual, expected, token_types, strict=True):
        torch.testing.assert_close(
            a, b, rtol=0.02 if dtype == torch.bfloat16 else 1e-5, atol=0.02 if dtype == torch.bfloat16 else 1e-6
        )
        torch.testing.assert_close(a[kinds != IMAGE], b[kinds != IMAGE], rtol=0, atol=0)
        assert a.untyped_storage().nbytes() == a.numel() * a.element_size()
    assert len({a.untyped_storage().data_ptr() for a in actual}) == len(actual)
    torch.testing.assert_close(data["patches"], patches_before, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 1, 2])
@torch.inference_mode()
def test_pcp_restores_image_order_on_active_and_idle_ranks(monkeypatch, rank):
    model = make_model(torch.bfloat16)
    model.use_pcp_vision = True
    data = inputs([[1, 1], [3, 5]])
    expected = serial(model, data)
    # The larger image goes to rank 0. Rank 1 pads one row to six, and ranks 2 and 3 are idle.
    gathered = expected[0].new_zeros((4, 6, model.config.hidden_size))
    gathered[0] = expected[1][image_token_types(2, 3) == IMAGE]
    gathered[1, 0] = expected[0][1]

    def all_gather(local, dim):
        assert dim == 0
        torch.testing.assert_close(local, gathered[rank])
        return gathered.flatten(0, 1)

    group = SimpleNamespace(world_size=4, rank_in_group=rank, all_gather=all_gather)
    monkeypatch.setattr(parallel_state, "_PCP", group)
    model.vision.blocks[0].calls = 0
    actual = model.embed_multimodal(**data)
    assert model.vision.blocks[0].calls == int(rank < 2)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("rank", [0, 1])
@torch.inference_mode()
def test_pcp_packs_local_images_before_gather(monkeypatch, rank):
    model = make_model()
    model.use_pcp_vision = True
    data = inputs([[1, 1], [3, 5], [2, 4]])
    expected = serial(model, data)
    # Rank 0 owns image 1. Rank 1 packs images 2 and 0, then pads three rows.
    gathered = expected[0].new_zeros((2, 6, model.config.hidden_size))
    gathered[0] = expected[1][image_token_types(2, 3) == IMAGE]
    gathered[1, :2] = expected[2][image_token_types(1, 2) == IMAGE]
    gathered[1, 2] = expected[0][1]

    def all_gather(local, dim):
        assert dim == 0
        torch.testing.assert_close(local, gathered[rank])
        return gathered.flatten(0, 1)

    group = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=all_gather)
    monkeypatch.setattr(parallel_state, "_PCP", group)
    block = model.vision.blocks[0]
    block.calls = 0
    torch.testing.assert_close(model.embed_multimodal(**data), expected)
    assert block.calls == 1
    if rank == 1:
        assert block.cu_seqlens.tolist() == [0, 8, 9]


@torch.inference_mode()
def test_isolation_live_weights_and_cached_output():
    model = make_model()
    data = inputs([[3, 5], [2, 4]])
    first = model.embed_multimodal(**data)
    saved = first[0].clone()
    data["patches"][15:] += 7
    second = model.embed_multimodal(**data)
    torch.testing.assert_close(first[0], second[0])
    assert not torch.equal(first[1], second[1])
    with torch.no_grad():
        for name in ("image_start", "image_newline", "image_end"):
            getattr(model, name).add_(3)
        model.aligner.w2.bias.add_(2)
    third = model.embed_multimodal(**data)
    torch.testing.assert_close(third[0], serial(model, data)[0])
    torch.testing.assert_close(first[0], saved, rtol=0, atol=0)


@torch.inference_mode()
def test_empty_disabled_and_bad_pairing():
    model = make_model()
    assert model.embed_multimodal(**inputs([])) == ()
    assert model.embed_multimodal() == []
    assert model.vision.blocks[0].calls == 0
    data = inputs([[1, 1]])
    data["llm_grid"] = torch.empty(0, 2, dtype=torch.int64)
    with pytest.raises(ValueError):
        model.embed_multimodal(**data)
    model.vision = None
    assert model.embed_multimodal(**inputs([[1, 1]])) == []


@torch.inference_mode()
def test_combined_requests_and_duplicate_images_keep_order():
    model = make_model()
    left = inputs([[3, 5]])
    right = inputs([[2, 4], [3, 5]])
    right["patches"][8:] = left["patches"]
    expected = (*model.embed_multimodal(**left), *model.embed_multimodal(**right))
    batched = {key: torch.cat([left[key], right[key]]) for key in left}
    actual = model.embed_multimodal(**batched)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
