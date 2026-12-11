# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.hy_v4_flash import native_model as model
from vllm_ascend.models.hy_v4_flash.config import PACKED_CACHE_FORMAT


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


@pytest.mark.parametrize("prompt_tokens", [1, 17, 64, 65, 512, 513, 705])
@pytest.mark.parametrize("cached_pages", [0, 1, 8])
def test_packed_swa_uses_public_pd_tail_and_mapping(prompt_tokens, cached_pages):
    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=1000,
        dtype=torch.uint8,
        cache_dtype_str=PACKED_CACHE_FORMAT,
        sliding_window=512,
        extra_retained_tokens=1,
    )
    group = KVCacheGroup.from_layers({"attn": SlidingWindowManager.layer_config(spec, sliding_window=512)})
    producer = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    producer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="hy_v4_flash"))
    )
    producer.kv_cache_groups = [group]
    producer.group_unique_specs = [[spec]]
    producer.group_block_size = [64]
    producer.dcp_size = 1
    producer.kv_cache_config = SimpleNamespace(hash_block_size=64)
    producer.vllm_config.num_hash_lookahead_tokens = 0
    producer._heartbeat_thread = None
    producer.need_truncate = producer._needs_prefill_token_truncation()
    request = Request(
        "request",
        list(range(prompt_tokens)),
        SamplingParams(max_tokens=10, extra_args={"kv_transfer_params": {"do_remote_decode": True}}),
        None,
    )
    producer.on_new_request(request)
    transferred_tokens = max(1, prompt_tokens - 1)
    assert request.num_prompt_tokens == transferred_tokens
    assert list(request.prompt_token_ids) == list(range(transferred_tokens))
    assert producer._state_prefill_token_count(prompt_tokens) == transferred_tokens
    producer.on_new_request(request)
    assert request.num_prompt_tokens == transferred_tokens

    pages = (transferred_tokens + 63) // 64
    first_required = max(0, transferred_tokens - 512) // 64
    remote_full = [0] * first_required + list(range(200 + first_required, 200 + pages))
    remote_suffix = producer._get_transfer_block_ids((remote_full,), transferred_tokens)[0]
    local_pages = (prompt_tokens + 63) // 64 + 1  # Include Decode lookahead allocation.
    start = min(pages, max(first_required, cached_pages))
    local_full = list(range(100, 100 + local_pages))
    consumer = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    consumer.dcp_size = 1
    consumer.dcp_rank = 0
    result = consumer._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        64,
        64,
        local_full[start:],
        local_full,
        remote_suffix,
        prompt_tokens,
        transferred_tokens,
        start * 64,
        1,
        1,
        spec,
        0,
        remote_interleave_size=64,
    )
    assert result == [(0, list(range(100 + start, 100 + pages)), list(range(200 + start, 200 + pages)))]
