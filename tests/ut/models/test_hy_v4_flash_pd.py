# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig

from vllm_ascend.models.hy_v4_flash import model


@pytest.mark.parametrize(
    "tp,pp,dp,sp",
    [(4, 1, 1, False), (1, 1, 4, False), (2, 2, 1, False), (2, 2, 1, True), (4, 2, 1, False), (2, 4, 1, True)],
)
@pytest.mark.parametrize(
    "connector,layerwise", [("MooncakeConnectorV2", False), ("MooncakeConnectorV2", True), ("Other", False)]
)
def test_flash_pd_accepts_only_whole_request_pull(monkeypatch, tp, pp, dp, sp, connector, layerwise):
    text = SimpleNamespace(
        validate_flash_config=lambda: None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        engram_layer_ids=[],
        enable_ihc=True,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        swa_qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16, quantization=None, enforce_eager=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            use_sequence_parallel_moe=sp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
        ),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        speculative_config=None,
        kv_transfer_config=KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_producer" if dp == 1 else "kv_consumer",
            kv_connector_extra_config={"use_layerwise": layerwise},
        ),
        lora_config=None,
    )
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    if connector == "MooncakeConnectorV2" and not layerwise:
        model.validate_runtime(config)
    else:
        with pytest.raises(ValueError, match="pull mode"):
            model.validate_runtime(config)


@pytest.mark.parametrize("unsupported", ["graph", "decode", "speculative", "no_ihc"])
def test_pipeline_rejects_unsupported_execution_modes(unsupported):
    text = SimpleNamespace(validate_flash_config=lambda: None, enable_ihc=unsupported != "no_ihc")
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, enforce_eager=unsupported != "graph"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, use_sequence_parallel_moe=True),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer" if unsupported == "decode" else "kv_producer"),
        speculative_config=object() if unsupported == "speculative" else None,
    )
    with pytest.raises(ValueError, match="eager iHC prefill"):
        model.validate_runtime(config)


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


def test_nonfirst_stage_uses_global_engram_index_and_its_own_layers(monkeypatch):
    received = torch.tensor([[1.0, 2.0]])
    hashes = torch.tensor([[-1], [7]])
    captured = []

    def apply_engram(hidden, layer_hashes, embedding_rows):
        captured.append((layer_hashes, embedding_rows))
        return hidden + 3

    class StageLayer:
        hc_attn_layer = SimpleNamespace(prepare_input=lambda hidden: hidden)
        engram_layer = staticmethod(apply_engram)

        def __call__(self, positions, hidden, residual):
            return hidden * 2, None

    stage = SimpleNamespace(
        pipeline_parallel=True,
        start_layer=1,
        end_layer=2,
        layers=[None, StageLayer(), None],
        engram_hash_indices={1: 1},
        pp_buffers={},
        finish_hidden_states=lambda hidden: hidden - 1,
    )
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True))
    monkeypatch.setattr(model, "copy_pp_buffers", lambda source, buffers: None)
    result = model.AscendHYV4FlashModel._forward_stage_with_engram(
        stage, None, None, {"hidden_states": received}, None, None, (hashes, {1: "stage rows"}), False
    )
    torch.testing.assert_close(result, (received + 3) * 2 - 1)
    assert len(captured) == 1 and captured[0][1] == "stage rows"
    torch.testing.assert_close(captured[0][0], hashes[1])


@pytest.mark.parametrize("handoff", [True, False])
def test_flash_pd_prefix_hit_requires_complete_handoff(handoff):
    from unittest.mock import Mock

    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

    from vllm_ascend.models.hy_v4_flash.scheduler import FlashPDScheduler

    coordinator = Mock(spec=HybridKVCacheCoordinator)
    coordinator.scheduler_block_size = 16
    coordinator.find_longest_cache_hit_per_group.return_value = (([1, 2, 3], [4, 5], [6]), (48, 32, 16))
    groups = [
        SimpleNamespace(manager_cls=cls, block_size=16)
        for cls in (FullAttentionManager, FullAttentionManager, SlidingWindowManager)
    ]
    scheduler = FlashPDScheduler.__new__(FlashPDScheduler)
    scheduler.kv_cache_manager = SimpleNamespace(
        coordinator=coordinator,
        prefix_cache_lookup_enabled=lambda request: True,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        create_kv_cache_blocks=lambda blocks: blocks,
    )
    scheduler.connector = SimpleNamespace(
        can_restore_sliding_window=lambda request: handoff, supports_divergent_local_hybrid_hits=True
    )
    request = SimpleNamespace(block_hashes=[1, 2, 3], get_max_cache_hit_length=lambda limit: limit, num_tokens=49)
    original = (None, 16, 0, False)
    scheduler.kv_cache_manager.get_computed_blocks_for_connector = Mock(return_value=original)
    result = scheduler._get_local_prefix_cache_hit(request, 48)
    if handoff:
        assert result == (([1, 2], [4, 5], []), 32, 0, True)
        coordinator.find_longest_cache_hit_per_group.assert_called_once_with(request.block_hashes, 48, 49)
    else:
        assert result is original
        scheduler.kv_cache_manager.get_computed_blocks_for_connector.assert_called_once_with(request, 48)
        coordinator.find_longest_cache_hit_per_group.assert_not_called()
