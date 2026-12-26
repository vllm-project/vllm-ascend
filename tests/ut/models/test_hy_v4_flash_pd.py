# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm import envs

from vllm_ascend.models.hy_v4_flash import native_model as model
from vllm_ascend.models.hy_v4_flash.dfly_config import AscendFlashDFlyConfig


@pytest.mark.parametrize(
    "pp,partition,index_layers,kv_layers,missing",
    [
        (1, None, 1, [3], None),
        (2, None, None, [25, 29], None),
        (2, None, [25, 29, 33, 37, 41], [25, 29, 33, 37, 41], None),
        (2, "25,17", 25, [29, 41], None),
        (3, "12,13,17", [25, 29], [33, 41], None),
        (2, "26,16", 25, [29], [25]),
        (2, "26,16", [29], [25], [25]),
        (3, None, [21, 25], [25, 29], [21, 25]),
    ],
)
def test_dfly_sources_must_be_on_last_stage(monkeypatch, pp, partition, index_layers, kv_layers, missing):
    monkeypatch.setattr(envs, "VLLM_PP_LAYER_PARTITION", partition)
    target = SimpleNamespace(num_hidden_layers=42, verify_parallel_config=lambda parallel: None)
    draft = SimpleNamespace(target_index_layer=index_layers, target_kv_layers=kv_layers)
    spec = SimpleNamespace(
        target_model_config=SimpleNamespace(hf_text_config=target),
        draft_model_config=SimpleNamespace(hf_config=draft),
        target_parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
    )
    if index_layers is None:
        with pytest.raises(ValueError, match="target_index_layer"):
            AscendFlashDFlyConfig.verify_target_parallel_config(spec)
    elif missing is None:
        AscendFlashDFlyConfig.verify_target_parallel_config(spec)
    else:
        with pytest.raises(ValueError, match="last PP stage") as exc:
            AscendFlashDFlyConfig.verify_target_parallel_config(spec)
        assert f"Off-stage layers: {missing}" in str(exc.value)


@pytest.mark.parametrize("index,input_sharded,output_sharded", [(1, True, False), (2, False, True)])
def test_flashcomm_gathers_at_pp_boundary_without_engram(monkeypatch, index, input_sharded, output_sharded):
    layer = model.AscendHYV4FlashDecoderLayer.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = index
    layer.block_type = "moe"
    layer.enable_ihc = True
    layer.self_attn = SimpleNamespace(o_proj=SimpleNamespace())
    layer.hc_attn_layer = SimpleNamespace(hc_pre=SimpleNamespace())
    layer.hc_mlp_layer = SimpleNamespace(hc_pre=SimpleNamespace())
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(rank_in_group=index // 2, world_size=2))
    config = SimpleNamespace(mlp_layer_types=["sparse"] * 4, engram_layer_ids=[])
    runtime = SimpleNamespace(kv_transfer_config=None, parallel_config=SimpleNamespace(use_sequence_parallel_moe=True))
    layer._configure_sequence_parallel(runtime, config)
    assert layer.hc_attn_layer.hc_pre.sequence_parallel_input is input_sharded
    assert layer.keep_output_sharded is output_sharded
    assert layer.self_attn.sequence_parallel_output
    assert not layer.self_attn.o_proj.reduce_results


@pytest.mark.parametrize("with_engram", [False, True])
def test_nonfirst_stage_uses_its_own_layers_without_input_ids(monkeypatch, with_engram):
    received = torch.tensor([[1.0, 2.0]])
    hashes = torch.tensor([[-1], [7]])
    captured = []

    def apply_engram(hidden, layer_hashes, embedding_rows):
        captured.append((layer_hashes, embedding_rows))
        return hidden + 3

    class StageLayer:
        hc_attn_layer = SimpleNamespace(prepare_input=lambda hidden: hidden)
        engram_layer = staticmethod(apply_engram) if with_engram else None

        def __call__(self, positions, hidden, residual):
            return hidden * 2, None

    stage = SimpleNamespace(
        pipeline_parallel=True,
        start_layer=1,
        end_layer=2,
        layers=[None, StageLayer(), None],
        engram_hash=SimpleNamespace() if with_engram else None,
        engram_hash_indices={1: 1} if with_engram else {},
        pp_buffers={},
        finish_hidden_states=lambda hidden: hidden - 1,
    )
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True))
    monkeypatch.setattr(model, "copy_pp_buffers", lambda source, buffers: None)
    result = model.AscendHYV4FlashModel._forward_stage_with_engram(
        stage,
        None,
        None,
        {"hidden_states": received},
        None,
        None,
        (hashes, {1: "stage rows"}) if with_engram else None,
        False,
    )
    if not with_engram:
        assert not captured
        torch.testing.assert_close(result, received * 2 - 1)
        return
    torch.testing.assert_close(result, (received + 3) * 2 - 1)
    assert len(captured) == 1 and captured[0][1] == "stage rows"
    torch.testing.assert_close(captured[0][0], hashes[1])
