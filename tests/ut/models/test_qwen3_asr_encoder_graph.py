# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph

from vllm_ascend import models
from vllm_ascend.models.qwen3_asr import (
    AscendQwen3ASRForConditionalGeneration,
    _CHUNK_AFTERCNN,
    _CU_BUF_CAPACITY,
    _CU_SEQLENS_BUFFER,
    _INPUT_BUFFER,
)


def test_qwen3_asr_model_is_registered():
    registered: list[str] = []
    with patch.object(
        models.ModelRegistry,
        "register_model",
        side_effect=lambda name, _: registered.append(name),
    ):
        models.register_model()
    assert "Qwen3ASRForConditionalGeneration" in registered


def test_encoder_graph_protocol():
    assert supports_encoder_cudagraph(AscendQwen3ASRForConditionalGeneration)


def _make_model(n_window=50, n_window_infer=800, d_model=32, output_dim=48, dtype=torch.float32):
    """Minimal stand-in exposing the shape helpers the hooks rely on."""
    model = AscendQwen3ASRForConditionalGeneration.__new__(AscendQwen3ASRForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.audio_tower = SimpleNamespace(n_window=n_window, n_window_infer=n_window_infer)
    model.config = SimpleNamespace(
        audio_config=SimpleNamespace(d_model=d_model, output_dim=output_dim)
    )
    model._capture_dtype = dtype
    return model


def test_encoder_graph_config_and_budget_range():
    model = _make_model(n_window=50, n_window_infer=800)
    cfg = model.get_encoder_cudagraph_config()
    assert cfg.modalities == ["audio"]
    assert set(cfg.buffer_keys) == {_INPUT_BUFFER, _CU_SEQLENS_BUFFER}
    assert cfg.out_hidden_size == 48
    assert model.get_input_modality({}) == "audio"
    assert model.get_max_frames_per_video() == 1

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.scheduler_config.max_num_batched_tokens = 4096
    vllm_config.model_config.max_model_len = 16384
    window = _CHUNK_AFTERCNN * (800 // (50 * 2))  # 104
    assert model._window_aftercnn() == window
    assert model.get_encoder_cudagraph_budget_range(vllm_config) == (window, 4096)
    assert cfg.paths["default"].min_token_budget == window


def test_cu_seqlens_split_full_windows_then_remainder():
    model = _make_model()
    window = model._window_aftercnn()  # 104
    # 105 -> window + remainder 1; 3 -> remainder; 208 -> two windows. Real
    # total 316, envelope rounds the whole batch to 4 windows (416).
    assert model._graph_cu_seqlens([105, 3, 2 * window]) == [
        0,
        window,
        window + 1,
        window + 4,
        2 * window + 4,
        3 * window + 4,
        4 * window,
    ]


def test_host_cu_seqlens_is_unpadded_for_eager():
    model = _make_model()
    window = model._window_aftercnn()
    assert model._host_cu_seqlens([105, 3, 2 * window]) == [
        0, window, window + 1, window + 4, 2 * window + 4, 3 * window + 4
    ]
    assert model._host_cu_seqlens([79]) == [0, 79]


def test_item_specs_and_select_items():
    model = _make_model()
    feats = torch.arange(2 * 10, dtype=torch.float32).reshape(2, 10)
    mm_kwargs = {
        "input_audio_features": feats,
        "audio_feature_lengths": torch.tensor([4, 6]),
    }
    specs = model.get_encoder_cudagraph_item_specs(mm_kwargs)
    assert [s.input_size for s in specs] == [4, 6]
    # _get_feat_extract_output_lengths([4, 6]) -> [1, 1].
    assert [s.output_tokens for s in specs] == [1, 1]

    selected = model.select_encoder_cudagraph_items(mm_kwargs, [1])
    assert selected["audio_feature_lengths"].tolist() == [6]
    torch.testing.assert_close(selected["input_audio_features"], feats[:, 4:10])

    reordered = model.select_encoder_cudagraph_items(mm_kwargs, [1, 0])
    torch.testing.assert_close(reordered["input_audio_features"], feats[:, [4, 5, 6, 7, 8, 9, 0, 1, 2, 3]])
    assert reordered["audio_feature_lengths"].tolist() == [6, 4]

    empty = model.select_encoder_cudagraph_items(mm_kwargs, [])
    assert empty["input_audio_features"].shape == (2, 0)


def test_flat_features_supports_all_upstream_layouts():
    # The same data in the three upstream layouts (flat / padded batch /
    # ragged list from the rust frontend) must flatten identically, and item
    # selection must slice the flat result on every layout.
    model = _make_model()
    n_mels, lens = 8, [4, 6]
    total = sum(lens)
    flat = torch.arange(n_mels * total, dtype=torch.float32).reshape(n_mels, total)
    pad = torch.zeros(n_mels, max(lens) - lens[0])
    padded = torch.stack(
        [torch.cat([flat[:, : lens[0]], pad], dim=1), flat[:, lens[0] :]], dim=0
    )
    ragged = [flat[:, : lens[0]], flat[:, lens[0] :]]
    lens_t = torch.tensor(lens)

    for kwargs in (
        {"input_audio_features": flat, "audio_feature_lengths": lens_t},
        {"input_audio_features": padded, "audio_feature_lengths": lens_t},
        {"input_audio_features": ragged, "audio_feature_lengths": lens_t},
    ):
        torch.testing.assert_close(model._flat_features(kwargs), flat)
        selected = model.select_encoder_cudagraph_items(kwargs, [1])
        torch.testing.assert_close(
            selected["input_audio_features"], flat[:, lens[0] :]
        )


def test_capture_inputs_fill_budget_envelope():
    model = _make_model(d_model=32)
    window = model._window_aftercnn()  # 104
    n_windows = 3
    frames = n_windows * window  # token_budget is in after-CNN frames
    inputs = model.prepare_encoder_cudagraph_capture_inputs(
        frames, max_batch_size=4, max_frames_per_batch=4,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert inputs.values[_INPUT_BUFFER].shape == (frames, 32)
    assert inputs.values[_INPUT_BUFFER].dtype == torch.float32
    cu = inputs.values[_CU_SEQLENS_BUFFER]
    assert cu.dtype == torch.int32 and cu.device.type == "cpu"
    endpoints = cu.tolist()
    # Real endpoints first, envelope endpoint repeated as inert padding.
    assert cu.numel() == _CU_BUF_CAPACITY
    assert endpoints[: n_windows + 1] == [i * window for i in range(n_windows + 1)]
    assert set(endpoints[n_windows + 1:]) == {frames}
    assert max(endpoints) == frames


def test_replay_buffers_match_capture_shape_prefix():
    model = _make_model(d_model=32)
    budget = 64
    inputs = model.prepare_encoder_cudagraph_capture_inputs(
        budget, 4, budget, torch.device("cpu"), torch.float32
    )

    tower = MagicMock()
    tower.n_window = 50
    tower.n_window_infer = 800
    tower.dtype = torch.float32
    tower.device = torch.device("cpu")
    model.audio_tower = tower
    feats = torch.randn(128, 80)
    seen: dict[str, int] = {}

    def fake_conv(_feats, _lens, n_windows=None):
        seen["n_windows"] = n_windows
        return torch.randn(n_windows * model._window_aftercnn(), 32)

    with patch.object(model, "_conv_forward", side_effect=fake_conv):
        replay = model.prepare_encoder_cudagraph_replay_buffers(
            {
                "input_audio_features": feats,
                "audio_feature_lengths": torch.tensor([80]),
            },
            4,
            budget,
        )
    # 80 mel frames -> _get_feat_extract_output_lengths -> 10 aftercnn, one window.
    assert seen["n_windows"] == 1
    assert replay.values[_INPUT_BUFFER].shape[1:] == inputs.values[_INPUT_BUFFER].shape[1:]
    cu = replay.values[_CU_SEQLENS_BUFFER]
    assert cu.dtype == torch.int32 and cu.device.type == "cpu"
    endpoints = cu.tolist()
    # 10 real aftercnn frames; one isolated segment pads to the window.
    window = model._window_aftercnn()
    assert endpoints[:3] == [0, 10, window]
    assert max(endpoints) == window
