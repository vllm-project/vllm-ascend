# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from examples.glm54_dflash2.prepare_draft import prepare
from vllm_ascend.models.glm54_dflash2 import forward_dflash2_coda, validate_dflash2

BOUNDARIES = (82, 88, 94, 100, 106)
LAYOUT = SimpleNamespace(coda_start=82, effective_layers=106)


def config():
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        hidden_size=6144,
        num_attention_heads=96,
        num_key_value_heads=12,
        eagle_aux_hidden_state_layer_ids=BOUNDARIES,
        dflash_config={"target_layer_ids": [81, 87, 93, 99, 105]},
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash", draft_model_config=SimpleNamespace(hf_config=draft)),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=4,
        ),
        kv_transfer_config=None,
        model_config=SimpleNamespace(enforce_eager=True, hf_text_config=SimpleNamespace(hidden_size=6144)),
    )


def test_config():
    cfg = config()
    validate_dflash2(cfg, LAYOUT)
    cfg.speculative_config.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids = None
    validate_dflash2(cfg, LAYOUT)
    cfg.speculative_config = SimpleNamespace(method="mtp")
    validate_dflash2(cfg, LAYOUT)
    cfg.speculative_config = None
    validate_dflash2(cfg, LAYOUT)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("architectures", ["DFlashDraftModel"], "DFlash2 draft"),
        ("hidden_size", 4096, "width"),
        ("eagle_aux_hidden_state_layer_ids", [81, 88], "boundaries in"),
        ("eagle_aux_hidden_state_layer_ids", [82, 107], "boundaries in"),
        ("eagle_aux_hidden_state_layer_ids", [82, 82], "strictly increasing"),
        ("eagle_aux_hidden_state_layer_ids", [106, 82], "strictly increasing"),
        ("eagle_aux_hidden_state_layer_ids", [82, 89, 94, 100, 106], "disagree"),
        ("dflash_config", {"target_layer_ids": ["81"]}, "integers"),
    ],
)
def test_incompatible_draft(field, value, message):
    cfg = config()
    setattr(cfg.speculative_config.draft_model_config.hf_config, field, value)
    with pytest.raises(ValueError, match=message):
        validate_dflash2(cfg, LAYOUT)


@pytest.mark.parametrize("tp", [8, 16])
def test_incompatible_target_tp(tp):
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = tp
    with pytest.raises(ValueError, match="12 KV"):
        validate_dflash2(cfg, LAYOUT)


def test_local_eager_only():
    cfg = config()
    cfg.kv_transfer_config = object()
    with pytest.raises(ValueError, match="local cache"):
        validate_dflash2(cfg, LAYOUT)
    cfg.kv_transfer_config = None
    cfg.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="PP=PCP=DCP"):
        validate_dflash2(cfg, LAYOUT)


class Decoder:
    loop_layout = LAYOUT
    end_layer = 106

    def __init__(self, ids, sharded):
        self.aux_hidden_state_layers = ids
        self.sharded = sharded
        self.calls = []

    def _run_layers(self, positions, hidden, residual, start, end):
        for i in range(start, end):
            self.calls.append(i)
            if residual is None:
                residual = hidden[:1] if self.sharded else hidden
            else:
                residual.add_(hidden)
            hidden = torch.full_like(residual, i)
        return hidden, residual

    @staticmethod
    def _finish_region(hidden, residual, rows):
        stream = hidden if residual is None else hidden + residual
        # Simulate two identical shards. Keep local tensors sharded between captures.
        return stream.repeat(rows, 1) if stream.shape[0] != rows else stream

    def norm(self, hidden, residual):
        assert hidden.shape[0] == (1 if self.sharded else 2)
        residual.add_(hidden)
        return -residual, residual


@pytest.mark.parametrize("ids", [BOUNDARIES, (88, 100), (106,), (82,)])
@pytest.mark.parametrize("sharded", [False, True])
def test_capture_and_unchanged_output(ids, sharded):
    decoder = Decoder(ids, sharded)
    stream = torch.full((2, 4), 53.0)
    output, aux = forward_dflash2_coda(decoder, torch.arange(2), stream)
    assert decoder.calls == list(range(82, 106))
    assert len(aux) == len(ids)
    for state, boundary in zip(aux, ids):
        torch.testing.assert_close(state, torch.full_like(output, 53 + sum(range(82, boundary))))
    torch.testing.assert_close(output, torch.full((2, 4), -float(53 + sum(range(82, 106)))))


@pytest.mark.parametrize(("tp", "expanded"), [(8, 24), (16, 48)])
def test_replicated_kv_preserves_grouped_attention(tmp_path, tp, expanded):
    text = dict(num_attention_heads=96, num_key_value_heads=12, head_dim=4, num_hidden_layers=1)
    raw = dict(architectures=["DFlash2DraftModel"], transformer_layer_config=text)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    generator = torch.Generator().manual_seed(42)
    weights = {
        f"layers.0.self_attn.{p}_proj.weight": torch.randn(n * 4, 8, generator=generator).bfloat16()
        for p, n in [("q", 96), ("k", 12), ("v", 12)]
    }
    save_file(weights, tmp_path / "model.safetensors")
    dest = tmp_path / "expanded"
    prepare(tmp_path, dest, tp)
    config = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    assert config["transformer_layer_config"]["num_key_value_heads"] == expanded
    inputs = torch.randn(5, 8, generator=generator)

    def attention(state, ranks):
        def project(p):
            weight = state[f"layers.0.self_attn.{p}_proj.weight"].float()
            return (inputs @ weight.T).view(5, -1, 4).transpose(0, 1).chunk(ranks)

        outputs = []
        for q, k, v in zip(project("q"), project("k"), project("v"), strict=True):
            copies = len(q) // len(k)
            outputs.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q, k.repeat_interleave(copies, 0), v.repeat_interleave(copies, 0)
                )
            )
        return torch.cat(outputs)

    torch.testing.assert_close(attention(load_file(dest / "model.safetensors"), tp), attention(weights, 1))
    with pytest.raises(FileExistsError):
        prepare(tmp_path, dest, tp)
