# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch
from vllm.models.qwen4_exp.amd import hyperconnection

from vllm_ascend.models.qwen4_exp import hc_fused, mtp


@torch.no_grad()
def test_mtp_mixer_is_local_to_ascend_predictor(monkeypatch) -> None:
    upstream = mtp.AscendQwen4ExpMultiTokenPredictor.__bases__[0]
    original = hc_fused.GatedResidual

    def init_mixer(self, config):
        torch.nn.Module.__init__(self)
        self.config = config
        self.use_combine = False
        self.input_mix_weight_down = torch.nn.Linear(4, 2)
        self.input_mix_weight_up = torch.nn.Linear(2, 4)

    def init_predictor(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.hyper_connection_mixer = mtp.upstream_mtp.GatedResidual(vllm_config)
        self.original_weights = {}
        for projection in ("down", "up"):
            name = f"hyper_connection_mixer.input_mix_weight_{projection}.weight"
            weight = self.get_parameter(name)
            weight.weight_loader = Mock(wraps=torch.Tensor.copy_)
            self.original_weights[name] = weight, weight.weight_loader

    monkeypatch.setattr(original, "__init__", init_mixer)
    monkeypatch.setattr(upstream, "__init__", init_predictor)
    config = SimpleNamespace(hc_per_branch_norm=True)
    predictor = mtp.AscendQwen4ExpMultiTokenPredictor(vllm_config=config)
    mixer = predictor.hyper_connection_mixer
    assert isinstance(mixer, hc_fused.AscendTextGatedResidual)
    params = dict(predictor.named_parameters())
    for name, (weight, loader) in predictor.original_weights.items():
        param = params[name]
        assert param is weight and param.weight_loader is loader
        value = torch.ones_like(param)
        param.weight_loader(param, value)
        torch.testing.assert_close(param, value)
    assert mixer.input_mix_weight_down.skip_weight_nz_conversion
    assert mixer.input_mix_weight_up.skip_weight_nz_conversion
    assert mtp.upstream_mtp.GatedResidual is hyperconnection.GatedResidual is original
    assert type(upstream(vllm_config=config).hyper_connection_mixer) is original


def _make_long_context_config(
    *,
    draft_rope_type: str = "default",
    draft_max_position_embeddings: int = 262144,
    draft_architecture: str = "Qwen4ExpMTP",
) -> tuple[SimpleNamespace, SimpleNamespace, dict[str, object]]:
    target_rope_parameters: dict[str, object] = {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
    }
    target_model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            rope_parameters=target_rope_parameters,
        ),
        max_model_len=1010000,
    )
    draft_rope_parameters: dict[str, object] = {
        "rope_type": draft_rope_type,
    }
    draft_model_config = SimpleNamespace(
        architectures=[draft_architecture],
        hf_text_config=SimpleNamespace(
            rope_parameters=draft_rope_parameters,
            max_position_embeddings=draft_max_position_embeddings,
        ),
        max_model_len=draft_max_position_embeddings,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=False, use_kda_recoverssm=False),
        model_config=draft_model_config,
        speculative_config=SimpleNamespace(
            target_model_config=target_model_config,
            draft_model_config=draft_model_config,
        ),
    )
    return vllm_config, draft_model_config, target_rope_parameters


def test_qwen4_exp_mtp_position_cache_matches_long_context_target() -> None:
    vllm_config, draft_model_config, target_rope_parameters = _make_long_context_config()
    draft_rope_parameters = draft_model_config.hf_text_config.rope_parameters

    mtp._align_qwen4_exp_mtp_position_cache(vllm_config)

    assert draft_model_config.hf_text_config.max_position_embeddings == 1010000
    assert draft_model_config.max_model_len == 1010000
    assert draft_model_config.hf_text_config.rope_parameters is draft_rope_parameters
    assert draft_rope_parameters == {"rope_type": "default"}
    assert draft_rope_parameters is not target_rope_parameters


def test_qwen4_exp_mtp_position_cache_preserves_non_default_rope() -> None:
    vllm_config, draft_model_config, _ = _make_long_context_config(
        draft_rope_type="yarn",
    )

    mtp._align_qwen4_exp_mtp_position_cache(vllm_config)

    assert draft_model_config.hf_text_config.max_position_embeddings == 262144
    assert draft_model_config.max_model_len == 262144


def test_qwen4_exp_mtp_position_cache_does_not_shrink() -> None:
    vllm_config, draft_model_config, _ = _make_long_context_config(
        draft_max_position_embeddings=1048576,
    )

    mtp._align_qwen4_exp_mtp_position_cache(vllm_config)

    assert draft_model_config.hf_text_config.max_position_embeddings == 1048576
    assert draft_model_config.max_model_len == 1048576


def test_qwen4_exp_mtp_position_cache_ignores_other_architectures() -> None:
    vllm_config, draft_model_config, _ = _make_long_context_config(
        draft_architecture="OtherMTP",
    )

    mtp._align_qwen4_exp_mtp_position_cache(vllm_config)

    assert draft_model_config.hf_text_config.max_position_embeddings == 262144
    assert draft_model_config.max_model_len == 262144


def _rope_model_config(uses_mrope: bool) -> SimpleNamespace:
    rope_parameters = {"mrope_section": [24, 20, 20], "mrope_interleaved": True} if uses_mrope else {}
    hf_config = SimpleNamespace(rope_parameters=rope_parameters)
    return SimpleNamespace(
        uses_mrope=uses_mrope,
        hf_config=hf_config,
        hf_text_config=hf_config,
    )


def test_modelslim_mtp_layer_ids_are_remapped_by_qwen_model_adapter() -> None:
    quant_config = SimpleNamespace(
        quant_description={
            "mtp.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            "mtp.layers.1.mlp.experts.gate_up_proj": "FLOAT",
            "model.embed_tokens.weight": "FLOAT",
        }
    )

    mtp._remap_modelslim_mtp_layer_ids(
        quant_config,
        mtp_start_layer_idx=48,
        num_mtp_layers=2,
    )

    assert quant_config.quant_description == {
        "mtp.layers.48.self_attn.q_proj.weight": "W8A8_DYNAMIC",
        "mtp.layers.49.mlp.experts.gate_up_proj": "FLOAT",
        "model.embed_tokens.weight": "FLOAT",
    }


def test_modelslim_mtp_layer_remap_is_idempotent() -> None:
    quant_config = SimpleNamespace(
        quant_description={
            "mtp.layers.48.self_attn.q_proj.weight": "W8A8_DYNAMIC",
        }
    )

    mtp._remap_modelslim_mtp_layer_ids(
        quant_config,
        mtp_start_layer_idx=48,
        num_mtp_layers=1,
    )

    assert "mtp.layers.48.self_attn.q_proj.weight" in quant_config.quant_description


def test_draft_config_remaps_modelslim_description(monkeypatch) -> None:
    draft_config = SimpleNamespace(
        quant_config=SimpleNamespace(
            quant_description={
                "mtp.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            }
        )
    )
    target_config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=False, use_kda_recoverssm=False),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(mtp_num_hidden_layers=1),
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(
        mtp,
        "_upstream_make_draft_vllm_config",
        lambda _config, _start: draft_config,
    )

    actual = mtp._make_draft_vllm_config(target_config, mtp_start_layer_idx=48)

    assert actual is draft_config
    assert draft_config.quant_config.quant_description == {
        "mtp.layers.48.self_attn.q_proj.weight": "W8A8_DYNAMIC",
    }


def test_position_cache_is_aligned_before_upstream_draft_config(monkeypatch) -> None:
    vllm_config, draft_model_config, _ = _make_long_context_config()
    draft_model_config.hf_text_config.mtp_num_hidden_layers = 1
    draft_config = SimpleNamespace(quant_config=None)

    def make_draft_config(_config, _start, num_mtp_layers):
        assert num_mtp_layers == 1
        assert draft_model_config.hf_text_config.max_position_embeddings == 1010000
        assert draft_model_config.max_model_len == 1010000
        return draft_config

    monkeypatch.setattr(
        mtp,
        "_upstream_make_draft_vllm_config",
        make_draft_config,
    )

    actual = mtp._make_draft_vllm_config(
        vllm_config,
        mtp_start_layer_idx=48,
        num_mtp_layers=1,
    )

    assert actual is draft_config


def test_text_target_preserves_mtp_rope(monkeypatch) -> None:
    target_model_config = _rope_model_config(uses_mrope=False)
    draft_model_config = _rope_model_config(uses_mrope=True)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=False, use_kda_recoverssm=False),
        model_config=target_model_config,
        speculative_config=SimpleNamespace(
            target_model_config=target_model_config,
            draft_model_config=draft_model_config,
        ),
    )

    draft_model_config.architectures = ["Qwen4ExpMTP"]
    target_model_config.max_model_len = 4096
    upstream_config = SimpleNamespace(quant_config=None)
    monkeypatch.setattr(mtp, "_upstream_make_draft_vllm_config", lambda *_: upstream_config)
    assert mtp._make_draft_vllm_config(config, 48, 1) is upstream_config

    assert draft_model_config.hf_text_config.rope_parameters == {
        "mrope_section": [24, 20, 20],
        "mrope_interleaved": True,
    }


def test_mrope_target_preserves_mrope_on_mtp_draft(monkeypatch) -> None:
    target_model_config = _rope_model_config(uses_mrope=True)
    draft_model_config = _rope_model_config(uses_mrope=True)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=False, use_kda_recoverssm=False),
        model_config=target_model_config,
        speculative_config=SimpleNamespace(
            target_model_config=target_model_config,
            draft_model_config=draft_model_config,
        ),
    )

    draft_model_config.architectures = ["Qwen4ExpMTP"]
    target_model_config.max_model_len = 4096
    upstream_config = SimpleNamespace(quant_config=None)
    monkeypatch.setattr(mtp, "_upstream_make_draft_vllm_config", lambda *_: upstream_config)
    assert mtp._make_draft_vllm_config(config, 48, 1) is upstream_config

    assert draft_model_config.hf_text_config.rope_parameters == {
        "mrope_section": [24, 20, 20],
        "mrope_interleaved": True,
    }


def test_draft_config_reattaches_shared_cache_config_under_replayssm(monkeypatch) -> None:
    for use_replayssm, use_kda_recoverssm in ((True, False), (False, True)):
        target_cache_config = SimpleNamespace(
            use_replayssm=use_replayssm,
            use_kda_recoverssm=use_kda_recoverssm,
            block_size=64,
        )
        target_config = SimpleNamespace(
            cache_config=target_cache_config,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(mtp_num_hidden_layers=1),
            ),
            speculative_config=None,
        )
        seen_validation_flags: list[tuple[bool, bool]] = []

        def fake_upstream(cfg, _start, _num_mtp_layers=None, _seen=seen_validation_flags):
            _seen.append((cfg.cache_config.use_replayssm, cfg.cache_config.use_kda_recoverssm))
            return SimpleNamespace(cache_config=cfg.cache_config, quant_config=None)

        monkeypatch.setattr(mtp, "_upstream_make_draft_vllm_config", fake_upstream)

        draft_config = mtp._make_draft_vllm_config(target_config, mtp_start_layer_idx=40, num_mtp_layers=1)

        assert seen_validation_flags == [(False, False)]
        assert target_cache_config.use_replayssm is use_replayssm
        assert target_cache_config.use_kda_recoverssm is use_kda_recoverssm
        assert draft_config.cache_config is target_cache_config

        # Simulate update_hybrid_kv_cache_config() resizing block_size after model construction.
        target_cache_config.block_size = 640
        assert draft_config.cache_config.block_size == 640
