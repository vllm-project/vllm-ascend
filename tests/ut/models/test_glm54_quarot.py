# SPDX-License-Identifier: Apache-2.0
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.models.glm54_quarot import align_glm54_projection_, is_glm54_quarot, load_glm54_rotations
from vllm_ascend.models.glm54_spec_decode import check_c8_draft_cache, validate_ascend_draft


def target(path):
    desc = {
        "model_quant_type": "W8A8_DYNAMIC",
        "is_rot_used": True,
        "optional": {"quarot": {"rotation_map": {"global_rotation": "optional/quarot.safetensors"}}},
    }
    text = SimpleNamespace(model_type="glm_loop_text", hidden_size=4)
    return SimpleNamespace(
        quant_config=SimpleNamespace(quant_description=desc),
        model_config=SimpleNamespace(model=str(path), hf_text_config=text),
    )


def save_pair(path, gamma, scale=1.0):
    # Non-symmetric to expose transposition errors.
    r = torch.tensor([[1, 1, 1, 1], [-1, 1, -1, 1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32) / 2
    r *= scale
    (path / "optional").mkdir()
    save_file({"global_rotation": r}, path / "optional/quarot.safetensors")
    save_file({"rot.weight": ((r.T * gamma) @ r).bfloat16()}, path / "rot.safetensors")
    return r


def test_modelslim_head_and_features(tmp_path):
    cfg = target(tmp_path)
    gamma = torch.tensor([0.5, 1.5, 2.0, 1.0])
    r = save_pair(tmp_path, gamma)
    assert is_glm54_quarot(cfg)
    rotation, head = load_glm54_rotations(cfg, shared_head=True)
    weights = torch.arange(20).float().view(5, 4)
    torch.testing.assert_close((weights * gamma @ r) @ head.T, weights)
    torch.testing.assert_close(weights @ r @ rotation.T, weights)
    assert load_glm54_rotations(cfg, shared_head=False)[1] is None
    cfg.model_config.hf_text_config.model_type = "other"
    assert not is_glm54_quarot(cfg)


def test_missing_or_invalid_rotation(tmp_path):
    cfg = target(tmp_path)
    save_pair(tmp_path, torch.ones(4))
    path = tmp_path / "optional/quarot.safetensors"
    path.unlink()
    with pytest.raises(ValueError, match="cannot replace"):
        load_glm54_rotations(cfg, shared_head=True)
    save_file({"global_rotation": 2 * torch.eye(4)}, path)
    with pytest.raises(ValueError, match="orthogonality"):
        load_glm54_rotations(cfg, shared_head=True)
    save_file({"global_rotation": torch.eye(4)}, path)
    save_file({"rot.weight": torch.ones(4, 4)}, tmp_path / "rot.safetensors")
    with pytest.raises(ValueError, match="disagree"):
        load_glm54_rotations(cfg, shared_head=True)


def test_singular_head(tmp_path):
    save_pair(tmp_path, torch.tensor([1.0, 0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="singular"):
        load_glm54_rotations(target(tmp_path), shared_head=True)


@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_c8_cache_isolation(method):
    options = runpy.run_path(str(Path(__file__).parents[3] / "examples/offline_glm54_spec_decode.py"))["target_options"]
    spec = {"method": method}
    assert options(False, spec) == {}
    engine = options(True, spec)
    assert engine == options(True, None)
    assert engine["kv_cache_dtype"] == engine["attention_config"]["indexer_kv_dtype"] == "int8"
    assert engine["quantization"] == "ascend" and spec["kv_cache_dtype"] == "auto"
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="int8"),
        speculative_config=SimpleNamespace(method=method, kv_cache_dtype=None),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
    )
    with pytest.raises(ValueError, match="independent"):
        validate_ascend_draft(cfg, None)
    cfg.speculative_config.kv_cache_dtype = "auto"
    cfg.speculative_config.draft_model_config = SimpleNamespace(quantization="ascend")
    with pytest.raises(ValueError, match="inherit"):
        validate_ascend_draft(cfg, None)
    pages = {"target": SimpleNamespace(dtype=torch.int8), "draft": SimpleNamespace(dtype=torch.bfloat16)}
    check_c8_draft_cache(cfg, pages, ["draft"])
    with pytest.raises(ValueError, match="BF16"):
        check_c8_draft_cache(cfg, pages, ["target"])


def test_rounded_hadamard_transform(tmp_path):
    # The official global rotation is stored as FP32 but its entries were rounded.
    r = save_pair(tmp_path, torch.ones(4), scale=0.9985)
    inverse_t, head = load_glm54_rotations(target(tmp_path), shared_head=True)
    torch.testing.assert_close(r @ inverse_t.T, torch.eye(4))
    torch.testing.assert_close(r @ head.T, torch.eye(4), atol=0.002, rtol=0.002)


def test_eco_glm54_weights():
    """Optional CPU check using real ModelSlim rotations and Inferact's full context FC."""
    import json
    import os

    from safetensors import safe_open

    root = os.getenv("GLM54_QUAROT_TARGET")
    draft = os.getenv("GLM54_DFLASH2_DRAFT")
    if not root or not draft:
        pytest.skip("Set GLM54_QUAROT_TARGET and GLM54_DFLASH2_DRAFT to local model directories")
    path = Path(root)
    cfg = target(path)
    cfg.model_config.hf_text_config = SimpleNamespace(**json.loads((path / "config.json").read_bytes())["text_config"])
    cfg.quant_config.quant_description = json.loads((path / "quant_model_description.json").read_bytes())
    assert is_glm54_quarot(cfg)
    inverse_t, head = load_glm54_rotations(cfg, shared_head=True)
    with safe_open(path / "optional/quarot.safetensors", framework="pt", device="cpu") as f:
        r = f.get_tensor("global_rotation").float()
    with safe_open(path / "rot.safetensors", framework="pt", device="cpu") as f:
        norm = f.get_tensor("rot.weight").float()
    width = r.size(0)
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(32, width, generator=gen)
    # M @ head.T = R.T for M = R.T diag(gamma) R.
    # Test the inverse identity on sampled rows without inverting the matrix.
    # BF16 rounding in M is amplified by small RMSNorm channels. Check
    # every row and bound the worst channel independently.
    expected = x @ r.T
    delta = x @ norm @ head.T - expected
    assert (delta.norm(dim=1) / expected.norm(dim=1)).max() < 1e-3
    assert (delta.norm(dim=0) / expected.norm(dim=0)).max() < 0.02
    torch.testing.assert_close(x @ r @ inverse_t.T, x, atol=1e-4, rtol=1e-4)
    with safe_open(Path(draft) / "model.safetensors", framework="pt", device="cpu") as f:
        weight = f.get_tensor("fc.weight")
        assert weight.shape == (width, 5 * width)
        aligned = weight.clone()
        align_glm54_projection_(aligned, inverse_t)
        reference = torch.zeros(4, width)
        actual = torch.zeros_like(reference)
        for i, chunk in enumerate(weight.split(width, dim=1)):
            features = x[i : i + 4]
            reference += features @ chunk.float().T
            rotated = (chunk.float() @ inverse_t).bfloat16()
            actual += (features @ r).bfloat16().float() @ rotated.float().T
        error = (actual - reference).norm() / reference.norm()
        print(f"GLM-5.4 BF16 DFlash2 projection relative L2 error {error.item():.6g}")
        assert error < 0.01


@pytest.mark.parametrize("features", [1, 3, 5])
def test_dense_and_mla_draft_projections(tmp_path, features):
    r = save_pair(tmp_path, torch.ones(4))
    inv, _ = load_glm54_rotations(target(tmp_path), shared_head=False)
    w = torch.arange(8 * features).float().reshape(2, -1)
    x = torch.arange(4 * features).float().view(features, 4)
    expected = x.flatten() @ w.T
    align_glm54_projection_(w, inv)
    torch.testing.assert_close((x @ r).flatten() @ w.T, expected)


@pytest.mark.parametrize("backbone", ["dflash2", "dspark", "glm_mla"])
@pytest.mark.parametrize("own_embed,own_head", [(False, False), (False, True), (True, False), (True, True)])
def test_glm54_draft_post_process(tmp_path, monkeypatch, backbone, own_embed, own_head):
    """Exercise the same post-share hook used by GLM-5.3 with a fused GLM Loop head."""
    from vllm_ascend.models import quarot_utils
    from vllm_ascend.models.glm5_dspark import Glm5DSparkForCausalLM
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
    from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM

    cls, name = {
        "dflash2": (DFlash2Qwen3ForCausalLM, "fc"),
        "dspark": (AscendQwen3DSparkForCausalLM, "fc"),
        "glm_mla": (Glm5DSparkForCausalLM, "context_proj"),
    }[backbone]
    cfg = target(tmp_path)
    cfg.model_config.hf_text_config.vocab_size = 8
    gamma = torch.tensor([0.5, 1.5, 2.0, 1.0])
    r = save_pair(tmp_path, gamma)
    if own_head:
        (tmp_path / "rot.safetensors").unlink()
    embed = torch.arange(32).float().view(8, 4)
    head = embed.flip(0)
    save_file(
        {"model.language_model.embed_tokens.weight": embed @ r, "lm_head.weight": (head * gamma) @ r},
        tmp_path / "model.safetensors",
    )

    def make_layer(vocab, hidden, params_dtype, *, prefix):
        assert vocab == 8
        layer = torch.nn.Embedding(4, hidden, dtype=params_dtype)
        layer.shard_indices = SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=7)
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda layer: None)
        return layer

    monkeypatch.setattr(quarot_utils, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(quarot_utils, "VocabParallelEmbedding", make_layer)
    monkeypatch.setattr(quarot_utils, "ParallelLMHead", make_layer)
    draft = cls.__new__(cls)
    torch.nn.Module.__init__(draft)
    draft.model = torch.nn.Module()
    proj = torch.nn.Linear(8, 4, bias=False)
    original = proj.weight.detach().clone()
    setattr(draft.model, name, proj)
    draft.has_own_embed_tokens, draft.has_own_lm_head = own_embed, own_head
    old_embed = draft.model.embed_tokens = torch.nn.Embedding(4, 4)
    old_head = draft.lm_head = torch.nn.Linear(4, 4, bias=False)
    before = [x.weight.detach().clone() for x in (old_embed, old_head)]
    draft.post_process(cfg)
    x = torch.arange(8).float().view(2, 4)
    torch.testing.assert_close(proj((x @ r).flatten()), original @ x.flatten())
    assert draft.has_own_embed_tokens and draft.has_own_lm_head
    for own, layer, old, initial, source in (
        (own_embed, draft.model.embed_tokens, old_embed, before[0], embed),
        (own_head, draft.lm_head, old_head, before[1], head),
    ):
        assert (layer is old) == own
        torch.testing.assert_close(old.weight, initial)
        if not own:
            torch.testing.assert_close(layer.weight[:3], source[4:7])
            assert not layer.weight[3].count_nonzero()
