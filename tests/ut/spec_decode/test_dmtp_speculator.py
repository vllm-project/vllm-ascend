# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.dmtp import speculator as upstream  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP  # noqa: E402

from vllm_ascend.worker.v2.spec_decode.dmtp import speculator as dmtp  # noqa: E402


def _spec_and_batch():
    spec = dmtp.AscendDMTPSpeculator.__new__(dmtp.AscendDMTPSpeculator)
    spec.num_speculative_steps = 7
    spec.num_query_per_req = 8
    model = torch.nn.Linear(1, 1, bias=False)
    model.config = SimpleNamespace(hidden_size=1)
    spec.native_mtp = NativeMTP(model, {"native.attn"}, 4, 32)
    spec.native_cudagraph_manager = Mock()
    spec.native_cudagraph_manager.dispatch.return_value = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_reqs=2, num_tokens=16
    )
    offsets = np.array([0, 8], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=2,
        num_tokens=8,
        num_tokens_after_padding=16,
        idx_mapping=torch.tensor([1]),
        input_ids=torch.arange(40, 48),
        positions=torch.arange(3, 11),
        query_start_loc_np=offsets,
        query_start_loc=torch.from_numpy(offsets),
    )
    return spec, batch


@pytest.mark.parametrize("rejected", range(8))
def test_native_replay_selects_verified_rows_and_clears_padding(rejected):
    spec, batch = _spec_and_batch()
    native = spec.native_mtp
    # Simulate a request slot retained from a larger graph bucket.
    native.last_indices[1] = 31
    width = 8 - rejected
    spec._advance_native(
        batch,
        torch.arange(8)[:, None].float(),
        torch.tensor([width]),
        torch.tensor([rejected]),
        torch.tensor([[22], [77]]),
        torch.tensor([[0, 0]]),
    )
    manager = spec.native_cudagraph_manager
    manager.dispatch.assert_called_once_with(1, 8, uniform_token_count=8, num_active_loras=0)
    manager.run_fullgraph.assert_called_once_with(manager.dispatch.return_value)
    assert native.input_ids[:width].tolist() == list(range(41, 40 + width)) + [77]
    assert native.positions[:width].tolist() == list(range(4, 4 + width))
    assert native.last_indices[:2].tolist() == [width - 1, 0]


@pytest.mark.parametrize(
    "mode, padded_reqs, padded_tokens",
    [
        (CUDAGraphMode.NONE, 2, 16),
        (CUDAGraphMode.FULL, 1, 16),
        (CUDAGraphMode.FULL, 2, 8),
    ],
)
def test_native_uses_managed_eager_path_for_unmatched_layout(monkeypatch, mode, padded_reqs, padded_tokens):
    spec, batch = _spec_and_batch()
    batch.num_reqs_after_padding = padded_reqs
    batch.num_tokens_after_padding = padded_tokens
    spec.native_cudagraph_manager.dispatch.return_value.cg_mode = mode
    eager = Mock()
    monkeypatch.setattr(upstream.DMTPSpeculator, "_advance_native", eager)
    args = (batch, torch.zeros(8, 1), torch.ones(1), torch.zeros(1), torch.ones(2, 1), torch.zeros(1, 2))
    spec._advance_native(*args)
    eager.assert_called_once_with(*args)
    spec.native_cudagraph_manager.run_fullgraph.assert_not_called()


@pytest.mark.parametrize("k", [1, 3, 5])
def test_native_replay_uses_verification_width_for_partial_drafts(k):
    spec, batch = _spec_and_batch()
    spec.num_speculative_steps = k
    batch.num_tokens = k + 1
    batch.input_ids = batch.input_ids[: k + 1]
    batch.positions = batch.positions[: k + 1]
    batch.query_start_loc_np[1] = k + 1
    batch.num_tokens_after_padding = 2 * (k + 1)
    manager = spec.native_cudagraph_manager
    manager.dispatch.return_value.num_tokens = batch.num_tokens_after_padding
    spec._advance_native(
        batch,
        torch.arange(k + 1)[:, None].float(),
        torch.tensor([k + 1]),
        torch.tensor([0]),
        torch.tensor([[22], [77]]),
        torch.tensor([[0, 0]]),
    )
    manager.dispatch.assert_called_once_with(1, k + 1, uniform_token_count=k + 1, num_active_loras=0)
    manager.run_fullgraph.assert_called_once_with(manager.dispatch.return_value)
    assert spec.native_mtp.last_indices[:2].tolist() == [k, 0]


@pytest.mark.parametrize("start", [1, 2])
@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_generation_preserves_the_full_block_and_returns_its_prefix(monkeypatch, start, k):
    spec = dmtp.AscendDMTPSpeculator.__new__(dmtp.AscendDMTPSpeculator)
    spec.num_query_per_req = 8
    spec.first_score_slot = start
    spec.num_speculative_steps = k
    spec.hidden_size = 1
    spec.top_k = 2
    spec._t1 = torch.tensor([55, 66])
    spec._t1_hidden = torch.tensor([[10.0], [20.0]])
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.tensor([12] + [999] * 7 + [34] + [999] * 7),
        positions=torch.arange(16),
        is_padding=torch.zeros(16, dtype=torch.bool),
    )
    spec.draft_tokens = torch.empty(2, k, dtype=torch.long)
    spec.vllm_config = None
    monkeypatch.setattr(upstream, "set_forward_context", lambda *args, **kwargs: nullcontext())

    class Draft:
        def embed_dmtp_inputs(self, ids, mtp_hidden):
            assert ids.tolist() == [12, 55] + [999] * 6 + [34, 66] + [999] * 6
            assert torch.equal(mtp_hidden, spec._t1_hidden)
            return torch.arange(16).reshape(16, 1).float()

        def __call__(self, input_ids, positions, inputs_embeds):
            return inputs_embeds

        def compute_candidates(self, hidden):
            assert hidden[:, 0].tolist() == [base + start + i for base in (0, 8) for i in range(6)]
            ids = hidden.long() * 10 + torch.tensor([0, 1])
            return ids, torch.zeros_like(ids).float()

        def candidate_selector(self, ids, unary, hidden, anchors):
            assert anchors.tolist() == [55, 66]
            # After predecessor rank 0 choose rank 1, and vice versa.
            return torch.tensor([[1.0, 2.0], [2.0, 1.0]]).expand(2, 6, 2, 2)

    spec.model = Draft()
    spec.model.model = spec.model
    spec._generate_draft(2, 16, {}, {}, None, None)
    if start == 1:
        expected = [[55, 11, 20, 31, 40, 51, 60], [66, 91, 100, 111, 120, 131, 140]]
    else:
        expected = [[55, 21, 30, 41, 50, 61, 70], [66, 101, 110, 121, 130, 141, 150]]
    assert spec.draft_tokens.tolist() == [row[:k] for row in expected]


def test_qwen4_native_mtp_mixed_rows():
    from vllm_ascend.worker.v2.spec_decode.dmtp.qwen4 import Qwen4NativeMTP

    class Predictor(torch.nn.Linear):
        hc_count = 4
        config = SimpleNamespace(hidden_size=2)

        def forward(self, ids, positions, hidden):
            assert ids.tolist() == [11, 99, 20, 21, 88]
            assert positions.tolist() == [3, 4, 5, 0, 1]
            return hidden[:, :2], hidden

    native = Qwen4NativeMTP(Predictor(8, 2), {"native"}, 2, 5)
    hidden = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    native.prepare(
        torch.tensor([10, 11, 12, 20, 21]),
        torch.tensor([3, 4, 5, 0, 1]),
        hidden,
        torch.tensor([0, 3, 5]),
        torch.tensor([1, 0]),
        2,
        5,
        torch.tensor([2, 0]),
        torch.tensor([1, 0]),
        torch.tensor([0, 99]),
        torch.tensor([88, 0]),
    )
    torch.testing.assert_close(native.forward(2, 5), hidden[[1, 4], :2])


@pytest.mark.parametrize("eager", [True, False])
def test_qwen4_native_config_isolated(eager):
    from transformers import PretrainedConfig

    from vllm_ascend.worker.v2.spec_decode.dmtp.qwen4 import native_config

    hf = PretrainedConfig(architectures=["Qwen4ExpForConditionalGeneration"])
    hf.model_type = "qwen4_exp_text"
    hf.hc_count = 4
    hf.mtp_num_hidden_layers = 1
    target = SimpleNamespace(hf_config=hf, model="target", enforce_eager=eager)
    spec = SimpleNamespace(
        method="dflash",
        custom_method="dmtp",
        draft_model_config=object(),
        update_arch_=Mock(),
        num_speculative_tokens=7,
    )
    compilation = SimpleNamespace(
        static_forward_context={},
        decode_cudagraph_capture_request_sizes=[1, 2],
        cudagraph_capture_sizes=[8, 16],
        max_cudagraph_capture_size=16,
    )
    cfg = SimpleNamespace(speculative_config=spec, model_config=target, compilation_config=compilation)
    native = native_config(cfg)
    assert native.compilation_config.static_forward_context is compilation.static_forward_context
    if eager:
        assert native.compilation_config is compilation
    else:
        assert native.compilation_config.cudagraph_capture_sizes is None
        assert native.compilation_config.max_cudagraph_capture_size is None
        assert native.compilation_config.decode_cudagraph_capture_request_sizes == [1, 2]
        assert compilation.cudagraph_capture_sizes == [8, 16]
        assert compilation.max_cudagraph_capture_size == 16
    assert native.speculative_config.draft_model_config.hf_config.architectures == ["Qwen4ExpMTP"]
    assert native.speculative_config.num_speculative_tokens == (1 if eager else 7)
    assert hf.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert spec.custom_method == "dmtp" and spec.num_speculative_tokens == 7


def test_modelslim_predictor_loads_only_native_weights_and_scales(tmp_path):
    import json

    from safetensors.torch import save_file

    from vllm_ascend.worker.v2.spec_decode.dmtp.native_mtp import _predictor_weights

    shard = "quant_model_weights-00001.safetensors"
    state = {
        "mtp.fc.weight": torch.tensor([[1, 3]], dtype=torch.int8),
        "mtp.fc.weight_scale": torch.tensor([0.5]),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2),
    }
    save_file(state, str(tmp_path / shard))
    index = dict.fromkeys(state, shard)
    index["lm_head.weight"] = "unrelated.safetensors"
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    config = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path), quantization="ascend"))
    weights = dict(_predictor_weights(config))
    assert weights.keys() == {"fc.weight", "fc.weight_scale"}
    for key, tensor in weights.items():
        torch.testing.assert_close(tensor, state[f"mtp.{key}"])
