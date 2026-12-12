# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm import ModelRegistry
from vllm.config import ParallelConfig, SpeculativeConfig
from vllm.model_executor.models.qwen3_xpress import Qwen3XPressForCausalLM, XPressRefinerHead
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator, DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.models import quarot_utils, qwen3_xpress, register_model
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.xpress.speculator import AscendXPressSpeculator


def make_config(steps):
    spec = object.__new__(SpeculativeConfig)
    cls = qwen3_xpress.AscendQwen3XPressForCausalLM.speculator_config_class
    spec.enable_adaptive_verification = False
    spec.draft_decode_context_parallel_size = 1
    spec.method = "dflash"
    spec.custom_method = None
    spec.enforce_eager = False
    spec.num_speculative_tokens = steps
    spec.draft_sample_method = "greedy"
    spec.use_local_argmax_reduction = False
    spec.draft_model_config = SimpleNamespace(
        architectures=["DFlashQwen3XPressModel"],
        hf_config=SimpleNamespace(block_size=16, xpress_block_size=16),
        speculator_config_class=f"{cls.__module__}.{cls.__name__}",
    )
    return SimpleNamespace(speculative_config=spec, parallel_config=SimpleNamespace(prefill_context_parallel_size=1))


def test_xpress_dispatches_to_ascend(monkeypatch):
    def init_dflash(self, config, device):
        self.draft_model_config = config.speculative_config.draft_model_config
        self.num_speculative_steps = config.speculative_config.num_speculative_tokens
        self.max_num_reqs = 2

    monkeypatch.setattr(DFlashSpeculator, "__init__", init_dflash)
    validate = Mock()
    monkeypatch.setattr(AscendDFlashSpeculator, "_lmhead_tp_validate_draft_sampling", validate)
    config = make_config(3)
    config.speculative_config.use_local_argmax_reduction = True
    spec = init_speculator(config, torch.device("cpu"))
    assert type(spec) is AscendXPressSpeculator
    assert spec._anchor_idx.tolist() == [0, 4]
    assert spec.init_cudagraph_manager.__func__ is AscendDFlashSpeculator.init_cudagraph_manager
    validate.assert_called_once_with()


PCP_CASES: list[tuple[int, bool, str | None]] = (
    [(1, False, "MRV2 PCP only supports DSpark or single-module MTP")]
    if vllm_version_is("0.34.0")
    else [(1, False, None), (2, False, "DCP=1"), (1, True, "fixed-length")]
)


@pytest.mark.parametrize(("dcp", "adaptive", "reason"), PCP_CASES)
def test_xpress_pcp_policy(monkeypatch, dcp, adaptive, reason):
    config = make_config(3)
    config.parallel_config = ParallelConfig(prefill_context_parallel_size=2)
    config.parallel_config.decode_context_parallel_size = dcp
    config.speculative_config.enable_adaptive_verification = adaptive
    if reason:
        with pytest.raises(ValueError, match=reason):
            init_speculator(config, torch.device("cpu"))
        return

    # Stop after upstream has selected the policy and built the rank-local draft config.
    class DraftReady(Exception):
        pass

    def check_draft(self, draft_config, device):
        assert self._replicated_pcp_draft
        assert draft_config.parallel_config.prefill_context_parallel_size == 1
        raise DraftReady

    monkeypatch.setattr(DraftModelSpeculator, "__init__", check_draft)
    with pytest.raises(DraftReady):
        init_speculator(config, torch.device("cpu"))


@pytest.mark.parametrize(
    ("field", "value", "exception", "message"),
    [
        ("num_speculative_tokens", 16, ValueError, "block_size=16"),
        ("xpress_block_size", 3, ValueError, "xpress_block_size=3"),
        ("draft_sample_method", "probabilistic", NotImplementedError, "greedy"),
    ],
)
def test_xpress_rejects_unsupported_config(monkeypatch, field, value, exception, message):
    monkeypatch.setattr(DFlashSpeculator, "__init__", lambda *args: pytest.fail("guard ran after DFlash init"))
    config = make_config(3)
    spec = config.speculative_config
    target = spec.draft_model_config.hf_config if field == "xpress_block_size" else spec
    setattr(target, field, value)
    with pytest.raises(exception, match=message):
        AscendXPressSpeculator(config, torch.device("cpu"))


def test_xpress_model_registration(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", {})
    register_model()
    for arch in ("Qwen3XPressModel", "DFlashQwen3XPressModel"):
        assert ModelRegistry.models[arch].load_model_cls() is qwen3_xpress.AscendQwen3XPressForCausalLM


def test_xpress_post_process_after_upstream_draft_loading(monkeypatch):
    spec = AscendXPressSpeculator.__new__(AscendXPressSpeculator)
    spec.vllm_config = make_config(3)
    target, names, draft = nn.Module(), {"target.attn"}, nn.Module()
    draft.post_process = Mock()

    def load(self, target_model, target_attn_layer_names):
        assert (self, target_model, target_attn_layer_names) == (spec, target, names)
        assert is_draft_config_context()
        draft.post_process.assert_not_called()
        return draft

    monkeypatch.setattr(XPressSpeculator, "load_draft_model", load)
    assert spec.load_draft_model(target, names) is draft
    draft.post_process.assert_called_once_with(spec.vllm_config)


def test_xpress_quarot_aligns_aux_layers_and_shared_vocab(tmp_path, monkeypatch):
    # Match the 32B ModelSlim checkpoint: explicit rotation_map, no is_rot_used.
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    embed = torch.tensor([[1.0, 2.0], [3.0, 4.0], [-2.0, 3.0]])
    head = embed + 5
    relative_path = "quarot.safetensors"
    save_file({"global_rotation": rotation}, tmp_path / relative_path)
    save_file(
        {"model.embed_tokens.weight": embed @ rotation, "lm_head.weight": head @ rotation},
        tmp_path / "vocab.safetensors",
    )
    config = SimpleNamespace(
        quant_config=SimpleNamespace(
            quant_description={"optional": {"quarot": {"rotation_map": {"global_rotation": relative_path}}}}
        ),
        model_config=SimpleNamespace(model=str(tmp_path), hf_text_config=SimpleNamespace(hidden_size=2, vocab_size=3)),
    )

    def vocab_layer(vocab_size, hidden_size, params_dtype, prefix):
        layer = nn.Embedding(vocab_size, hidden_size, dtype=params_dtype)
        layer.quant_method = Mock()
        return layer

    monkeypatch.setattr(quarot_utils, "VocabParallelEmbedding", vocab_layer)
    monkeypatch.setattr(quarot_utils, "ParallelLMHead", vocab_layer)
    monkeypatch.setattr(quarot_utils, "lmhead_tp_enable", lambda: False)
    cls = qwen3_xpress.AscendQwen3XPressForCausalLM
    draft = cls.__new__(cls)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    draft.model.fc = nn.Linear(4, 2, bias=False)
    draft.has_own_embed_tokens = draft.has_own_lm_head = False
    loaded_embed = draft.model.embed_tokens = nn.Embedding.from_pretrained(embed @ rotation)
    loaded_head = draft.lm_head = nn.Embedding.from_pretrained(head @ rotation)
    aux = torch.tensor([[1.0, 3.0], [-2.0, 4.0]])
    expected = draft.model.fc(aux.flatten()).detach()
    draft.post_process(config)

    torch.testing.assert_close(draft.model.fc((aux @ rotation).flatten()), expected)
    torch.testing.assert_close(draft.model.embed_tokens.weight, embed)
    torch.testing.assert_close(draft.lm_head.weight, head)
    assert draft.has_own_embed_tokens and draft.has_own_lm_head
    torch.testing.assert_close(loaded_embed.weight, embed @ rotation)
    torch.testing.assert_close(loaded_head.weight, head @ rotation)


def test_xpress_quarot_requires_fc_only_for_rotated_targets(monkeypatch):
    monkeypatch.setattr(qwen3_xpress, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    rotation_path = Mock(return_value=None)
    monkeypatch.setattr(qwen3_xpress, "get_rotation_path", rotation_path)
    config = SimpleNamespace(quant_config=None)
    draft = SimpleNamespace(model=nn.Module())
    align = qwen3_xpress.AscendQwen3XPressForCausalLM.post_process
    align(draft, config)
    config.quant_config = SimpleNamespace(quant_description={"is_rot_used": True})
    with pytest.raises(ValueError, match="global_rotation"):
        align(draft, config)
    rotation_path.return_value = "rotation.safetensors"
    with pytest.raises(ValueError, match="auxiliary hidden-state projection"):
        align(draft, config)


def test_xpress_post_process_aligns_unrotated_embedding_on_later_pp_stage(monkeypatch):
    config = SimpleNamespace(quant_config=None)
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=nn.Embedding(2, 2)))
    monkeypatch.setattr(qwen3_xpress, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False))
    align = Mock()
    monkeypatch.setattr(qwen3_xpress, "align_draft_weights", align)
    qwen3_xpress.AscendQwen3XPressForCausalLM.post_process(draft, config)
    align.assert_called_once_with(draft, draft.model.embed_tokens, config)


@pytest.mark.parametrize(("topc", "steps"), [(0, 3), (0, 15), (2, 3)])
def test_xpress_uses_upstream_refiner_and_active_scratch(monkeypatch, topc, steps):
    head = XPressRefinerHead(3, 1, 16, rank=1, mlp_hidden=1, max_num_reqs=2, topc=topc)

    def init_model(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        model.model = nn.Module()
        model.model.xpress_head = head

    monkeypatch.setattr(Qwen3XPressForCausalLM, "__init__", init_model)
    qwen3_xpress.AscendQwen3XPressForCausalLM(vllm_config=make_config(steps))
    assert head.jacobi_refine_greedy.__func__ is XPressRefinerHead.jacobi_refine_greedy
    assert head.block_size == 16
    assert head._scratch is None
    if topc or steps == 15:
        assert head._scratch_buffers.__func__ is XPressRefinerHead._scratch_buffers
    else:
        buffers = head._scratch_buffers(torch.bfloat16, torch.device("cpu"))
        assert head._scratch_buffers(torch.bfloat16, torch.device("cpu")) is buffers
        assert buffers["lat"].shape == (2, steps, 1)
        assert buffers["base"].shape == buffers["bias"].shape == (2 * steps, 3)
        assert buffers["ov"].shape == buffers["oi"].shape == (2 * steps, 1)


def test_xpress_projects_flat_token_rows():
    model = qwen3_xpress.AscendQwen3XPressForCausalLM.__new__(qwen3_xpress.AscendQwen3XPressForCausalLM)
    nn.Module.__init__(model)
    hidden = torch.randn(2, 4, 3)
    model.lm_head = nn.Identity()
    model.logits_processor = Mock(return_value=torch.arange(40).reshape(8, 5))
    logits = model.compute_draft_logits(hidden)
    passed_head, rows = model.logits_processor.call_args.args
    assert passed_head is model.lm_head
    torch.testing.assert_close(rows, hidden.reshape(8, 3))
    torch.testing.assert_close(logits, torch.arange(40).reshape(2, 4, 5))
