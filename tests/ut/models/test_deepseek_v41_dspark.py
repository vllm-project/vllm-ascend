# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Deferred torch checks for DeepSeek V4.1 DSpark model/cache integration."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.models.common.ops import sequence_parallel as sp
from vllm_ascend.models.deepseek_v41 import dspark as deepseek_v41_dspark_module
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.dspark import (
    DeepseekV41DSparkAttention,
    DeepseekV41DSparkDecoderLayer,
    DeepseekV41DSparkModel,
    DeepseekV41DSparkSWACache,
    DSparkDeepseekV41ForCausalLM,
)
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41Model,
)
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


@pytest.mark.parametrize(
    ("deepgemm", "mode", "is_draft", "replicas"),
    [
        (False, "static", True, 16),
        (False, "dynamic", True, 16),
        (True, "static", True, 16),
        (True, "dynamic", True, 0),
        (True, "dynamic", False, 16),
    ],
)
def test_v41_draft_keeps_static_eplb_placement(monkeypatch, deepgemm, mode, is_draft, replicas):
    from vllm_ascend.distributed.eplb.placement import slice_static_role_rows

    module = deepseek_v41_module
    group = SimpleNamespace(size=lambda: 16)
    monkeypatch.setattr(module, "get_ep_group", lambda: SimpleNamespace(device_group=group, rank_in_group=0))
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_ascend_config", lambda: SimpleNamespace(eplb_config=SimpleNamespace(mode=mode)))
    monkeypatch.setattr(module, "is_deepgemm_mega_moe_requested", lambda: deepgemm)
    monkeypatch.setattr(module, "GateLinear", lambda **_: torch.nn.Module())
    make_experts = MagicMock(return_value=torch.nn.Module())
    monkeypatch.setattr(module, "FusedMoEFactory", make_experts)
    config = SimpleNamespace(
        n_routed_experts=384,
        n_shared_experts=None,
        num_hash_layers=0,
        hidden_size=16,
        moe_intermediate_size=16,
        num_experts_per_tok=6,
        norm_topk_prob=True,
    )
    parallel = SimpleNamespace(
        use_sequence_parallel_moe=False,
        enable_eplb=True,
        eplb_config=SimpleNamespace(num_redundant_experts=16),
    )

    layer = module.DeepseekV41MoE(config, parallel, prefix="mtp.0.mlp", is_draft_layer=is_draft)

    assert layer.enable_eplb is bool(replicas)
    assert layer.n_physical_experts == 384 + replicas
    assert make_experts.call_args.kwargs["enable_eplb"] is bool(replicas)
    assert make_experts.call_args.kwargs["num_redundant_experts"] == replicas
    if mode == "static":
        row = list(range(384)) + list(range(16))
        snapshot = {
            "ep_size": 16,
            "draft": {"num_logical_experts": 384, "num_redundant_experts": 16, "physical_to_logical_map": [row]},
        }
        moe_model = SimpleNamespace(
            moe_layers=[layer],
            num_logical_experts=layer.n_logical_experts,
            num_redundant_experts=layer.n_redundant_experts,
        )
        assert slice_static_role_rows(snapshot, "draft", moe_model, group) == [row]


def test_draft_cache_uses_v41_backend_and_explicit_deepseek_v41_spec(monkeypatch):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    monkeypatch.setattr(deepseek_v41_module, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: False)
    cache = DeepseekV41DSparkSWACache(
        head_dim=512,
        window_size=128,
        dtype=torch.bfloat16,
        prefix="mtp.0.self_attn.swa_cache",
        cache_config=SimpleNamespace(block_size=128, cache_dtype="bfloat16"),
    )
    draft = cache.get_kv_cache_config(vllm_config)

    assert cache.get_attn_backend() is DeepseekV41CacheBackend
    assert draft.manager_cls is SlidingWindowManager
    assert draft.manager_config.params == SlidingWindowManager.Params(sliding_window=128)
    assert type(draft.spec) is AscendMLAAttentionSpec
    assert draft.spec.model_version == "deepseek_v41"
    assert draft.spec.page_size_bytes == 131072
    assert DeepseekV41DSparkDecoderLayer.attention_cls is DeepseekV41DSparkAttention
    assert DeepseekV41DSparkAttention.swa_cache_cls is DeepseekV41DSparkSWACache


@pytest.mark.parametrize(
    "num_layers,selected",
    [(3, ()), (3, (0,)), (3, (1,)), (3, (2,)), (3, (0, 2)), (40, (37, 38, 39))],
)
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_target_exports_residual_entering_selected_layers(monkeypatch, num_layers, selected, sequence_parallel):
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

    monkeypatch.setattr("vllm.distributed.parallel_state.model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(
        deepseek_v41_module, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True)
    )
    monkeypatch.setattr(deepseek_v41_module.envs, "VLLM_MOE_SKIP_PADDING", False)
    # Simulate two ranks with identical local input rows; only collectives are
    # replaced. Exercise the real SP capture and output-gather branches.
    monkeypatch.setattr(deepseek_v41_module, "sp_shard", lambda tensor: tensor[: tensor.shape[0] // 2])
    monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", lambda tensor: torch.cat([tensor, tensor], dim=0))

    layer_masks = []
    prepare_image_mask = MagicMock(wraps=deepseek_v41_module.prepare_mega_gate_image_mask)
    monkeypatch.setattr(deepseek_v41_module, "prepare_mega_gate_image_mask", prepare_image_mask)
    monkeypatch.setattr(deepseek_v41_module, "is_deepgemm_mega_moe_requested", lambda: True)

    class Layer:
        def __init__(self, index):
            self.layer_idx = index
            self.engram = None

        def __call__(self, positions, hidden, pre_mix, unused, input_ids, **kwargs):
            layer_masks.append(kwargs["mhc_state"].image_token_mask)
            return hidden + self.layer_idx + 1, pre_mix

        @staticmethod
        def hc_collapse(hidden, pre_mix):
            return hidden.mean(dim=1)

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_n_layers=1)
    model.hc_mult = 4
    model.use_sequence_parallel = sequence_parallel
    model.decoder_replay_layers = None
    model.needs_moe_input_ids = False
    model._mtp_hidden_buffer = None
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.layers = [Layer(i) for i in range(num_layers)]
    model.start_layer, model.end_layer = 0, num_layers
    model.norm = lambda hidden: hidden
    target = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(target)
    target.model = model
    hf_config = SimpleNamespace(model_type="deepseek_v41", dspark_target_layer_ids=list(selected))
    spec = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf_config))
    resolved = get_eagle3_aux_layers_from_config(spec) or ()
    assert resolved == selected
    target.set_aux_hidden_state_layers(resolved)
    assert model.aux_hidden_state_layers == selected
    assert hf_config.dspark_target_layer_ids == list(selected)
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4).repeat(2, 1)
    result = model.forward(
        torch.tensor([19, 129257, 21, 129258]),
        torch.arange(4),
        None,
        inputs_embeds=hidden,
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )
    prepare_image_mask.assert_called_once()
    assert len(layer_masks) == num_layers
    assert all(mask is layer_masks[0] for mask in layer_masks)
    torch.testing.assert_close(layer_masks[0], torch.tensor([False, True] * (1 if sequence_parallel else 2)))
    output, aux = result if selected else (result, [])
    assert len(aux) == len(selected)
    for actual, index in zip(aux, selected):
        # Capture before layer index; preceding layers add 1 through index.
        torch.testing.assert_close(actual, hidden + index * (index + 1) // 2)
    torch.testing.assert_close(output, hidden + num_layers * (num_layers + 1) // 2)


def test_v41_draft_routes_to_v41():
    from vllm.compilation.backends import set_model_tag

    from vllm_ascend.models.deepseek_v41.model import DeepseekV41SWAAttention

    draft_backend = SimpleNamespace()

    def initialize_base(instance, **kwargs):
        torch.nn.Module.__init__(instance)
        instance.compress_ratio = 0
        instance.scale = 512**-0.5
        instance.dsa_attn = SimpleNamespace(dsa_attn=SimpleNamespace(impl=draft_backend))

    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
    )
    with (
        patch.object(DeepseekV41SWAAttention, "__init__", initialize_base),
        set_model_tag("dspark_head"),
        patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=config),
        # AscendDSAV41Impl.__init__ reads the global AscendConfig, which is not
        # initialized on fresh xdist workers.
        patch(
            "vllm_ascend.attention.dsa_v41.get_ascend_config",
            return_value=SimpleNamespace(multistream_dsv4_dsa_overlap=False),
        ),
        patch.object(
            deepseek_v41_dspark_module.DeviceOperator,
            "get_dsv41_packed_cache_ops",
            return_value=draft_backend,
        ),
    ):
        draft = DeepseekV41DSparkAttention(vllm_config=config, prefix="mtp.0.self_attn")
    assert type(draft.v41_impl) is AscendDSAV41Impl
    assert config.compilation_config.static_forward_context[draft.v41_layer_name] is draft
    assert draft.packed_cache_ops is draft_backend
    assert draft.softmax_scale == 512**-0.5


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
def test_v41_public_setter_preserves_checkpoint_aux_layer_ids(multimodal, adaptive):
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

    setter = MagicMock()
    text_target = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(text_target)
    text_target.model = SimpleNamespace(_set_aux_hidden_state_layers=setter)
    if multimodal:
        target = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
        torch.nn.Module.__init__(target)
        target.language_model = text_target
    else:
        target = text_target
    hf_config = SimpleNamespace(model_type="deepseek_v41", dspark_target_layer_ids=[0, 37, 38, 39])
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config), enable_adaptive_verification=adaptive
    )
    resolved = get_eagle3_aux_layers_from_config(spec)
    assert resolved == (0, 37, 38, 39)
    target.set_aux_hidden_state_layers(resolved)
    setter.assert_called_once_with((0, 37, 38, 39))
    assert hf_config.dspark_target_layer_ids == [0, 37, 38, 39]


@pytest.mark.parametrize("skip_padding,context_available", [(True, True), (False, True), (True, False)])
def test_v41_draft_sequence_parallel_shards_inputs_and_restores_output(monkeypatch, skip_padding, context_available):
    class Layer:
        @staticmethod
        def hc_collapse(hidden, pre_mix):
            return hidden.mean(dim=1)

        def __call__(self, positions, hidden, pre_mix, llama_4_scaling, input_ids, **kwargs):
            return hidden, pre_mix

    hidden = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    input_ids = torch.tensor([11, 12, 13, 14])
    padding = torch.tensor([False, True, False, False])
    forward_context = SimpleNamespace(is_padding=padding)
    sharded_hidden = hidden[:2]
    sharded_ids = input_ids[:2]
    gathered = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    sp_shard = MagicMock(side_effect=[sharded_hidden, sharded_ids])
    sp_all_gather = MagicMock(return_value=gathered)
    padding_mask = MagicMock(return_value=torch.tensor([False, True]))
    monkeypatch.setattr(deepseek_v41_dspark_module, "sp_shard", sp_shard)
    monkeypatch.setattr(deepseek_v41_dspark_module, "sp_all_gather", sp_all_gather)
    monkeypatch.setattr(deepseek_v41_dspark_module, "sp_padding_mask", padding_mask)
    monkeypatch.setattr(deepseek_v41_dspark_module, "is_forward_context_available", lambda: context_available)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(deepseek_v41_dspark_module.envs, "VLLM_MOE_SKIP_PADDING", skip_padding)

    model = SimpleNamespace(
        config=SimpleNamespace(),
        embed_tokens=MagicMock(return_value=hidden),
        hc_mult=4,
        use_sequence_parallel_moe=True,
        needs_moe_input_ids=False,
        layers={"40": Layer()},
    )

    output = DeepseekV41DSparkModel.forward(model, input_ids, torch.arange(4))

    if skip_padding and context_available:
        padding_mask.assert_called_once()
        assert forward_context.is_padding.tolist() == [False, True]
    else:
        padding_mask.assert_not_called()
        assert forward_context.is_padding is padding
    assert sp_shard.call_args_list[0].args[0] is hidden
    assert sp_shard.call_args_list[1].args[0] is input_ids
    sp_all_gather.assert_called_once()
    torch.testing.assert_close(output, gathered[:4])


# The original suite cross-multiplied sequence_parallel (2) x
# (num_tokens, tp_size) x every rank (31 pairs) x hc_mult (2) x dtype (2) x
# padding (3) into 744 identical-body cases. The shard math is rank-generic,
# so each axis now gets its own sweep over a fixed baseline instead of the
# full cross product: shape edges, the full rank mapping of one topology,
# hc/padding interactions, and the flag/dtype flips.
_BASE_SHAPE = (8, 4, 1)


def _run_shard_before_hc_expansion(
    monkeypatch, sequence_parallel, num_tokens, tp_size, rank, hc_mult, dtype, padding_kind
):
    hidden_size = 8
    hidden = torch.arange(num_tokens * hidden_size, dtype=dtype).reshape(num_tokens, hidden_size)
    input_ids = torch.arange(num_tokens, dtype=torch.int64) + 11
    positions = torch.arange(num_tokens, dtype=torch.int64) + 7
    padding = None
    if padding_kind != "none":
        padding = torch.ones(num_tokens, dtype=torch.bool)
        if padding_kind == "mixed":
            padding[::2] = False
    module = deepseek_v41_dspark_module
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(module.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(module, "is_forward_context_available", lambda: True)

    monkeypatch.setattr(sp, "get_tensor_model_parallel_rank", lambda: rank)
    context = SimpleNamespace(is_padding=padding)
    monkeypatch.setattr(module, "get_forward_context", lambda: context)
    expanded = hidden.unsqueeze(-2).repeat(1, hc_mult, 1)
    expected_hidden = sp._ascend_sp_shard_impl(expanded) if sequence_parallel else expanded
    expected_ids = sp._ascend_sp_shard_impl(input_ids) if sequence_parallel else input_ids
    image_mask = expected_ids.remainder(2) == 0
    prepare_image_mask = MagicMock(return_value=image_mask)
    monkeypatch.setattr(module, "prepare_mega_gate_image_mask", prepare_image_mask)
    expected_padding = padding
    if sequence_parallel:
        expected_padding = sp._ascend_sp_padding_mask_impl(
            torch.zeros(num_tokens, dtype=torch.bool) if padding is None else padding
        )
    expected_mix = torch.zeros(expected_hidden.shape[0], hc_mult, dtype=torch.float32)
    expected_mix[:, 0] = 1.0

    def assert_bits(actual, expected):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))

    class Layer:
        def __call__(self, actual_positions, actual_hidden, pre_mix, llama_4_scaling, input_ids, **kwargs):
            assert actual_positions is positions
            assert llama_4_scaling is None
            assert_bits(actual_hidden, expected_hidden)
            assert actual_hidden.is_contiguous()
            assert_bits(input_ids, expected_ids)
            assert kwargs["mhc_state"].image_token_mask is image_mask
            assert_bits(pre_mix, expected_mix)
            if expected_padding is None:
                assert context.is_padding is None
            else:
                assert_bits(context.is_padding, expected_padding)
            return actual_hidden, pre_mix

        @staticmethod
        def hc_collapse(actual_hidden, pre_mix):
            assert_bits(pre_mix, expected_mix)
            return actual_hidden[:, 0]

    def shard(value):
        # Guard the optimization itself, beyond numerical equivalence.
        assert value.ndim <= 2
        return sp._ascend_sp_shard_impl(value)

    def padding_mask(is_padding, embeddings):
        assert embeddings is hidden
        return sp._ascend_sp_padding_mask_impl(
            embeddings.new_zeros(num_tokens, dtype=torch.bool) if is_padding is None else is_padding
        )

    def gather(value):
        assert_bits(value, expected_hidden[:, 0])
        # Reconstruct rank-order output using the original full-HC path.
        shards = []
        for gather_rank in range(tp_size):
            with patch.object(sp, "get_tensor_model_parallel_rank", return_value=gather_rank):
                shards.append(sp._ascend_sp_shard_impl(expanded)[:, 0])
        return torch.cat(shards, dim=0)

    shard_mock = MagicMock(side_effect=shard)
    gather_mock = MagicMock(side_effect=gather)
    mask_mock = MagicMock(side_effect=padding_mask)
    monkeypatch.setattr(module, "sp_shard", shard_mock)
    monkeypatch.setattr(module, "sp_all_gather", gather_mock)
    monkeypatch.setattr(module, "sp_padding_mask", mask_mock)
    model = SimpleNamespace(
        config=SimpleNamespace(),
        embed_tokens=MagicMock(return_value=hidden),
        hc_mult=hc_mult,
        use_sequence_parallel_moe=sequence_parallel,
        layers={"40": Layer(), "41": Layer()},
    )
    output = DeepseekV41DSparkModel.forward(model, input_ids, positions)
    assert_bits(output, hidden)
    model.embed_tokens.assert_called_once_with(input_ids)
    prepare_image_mask.assert_called_once()
    actual_ids, config = prepare_image_mask.call_args.args
    assert_bits(actual_ids, expected_ids)
    assert config is model.config
    assert shard_mock.call_count == (2 if sequence_parallel else 0)
    assert gather_mock.call_count == int(sequence_parallel)
    assert mask_mock.call_count == int(sequence_parallel)


@pytest.mark.parametrize(
    "num_tokens,tp_size,rank",
    [(8, 4, 1), (0, 4, 0), (1, 8, 0), (3, 4, 0), (8, 1, 0), (8, 8, 0), (10, 4, 0)],
)
def test_v41_draft_shard_shape_edges(monkeypatch, num_tokens, tp_size, rank):
    _run_shard_before_hc_expansion(monkeypatch, True, num_tokens, tp_size, rank, 4, torch.bfloat16, "mixed")


@pytest.mark.parametrize("rank", range(8))
def test_v41_draft_shard_covers_every_rank_of_one_topology(monkeypatch, rank):
    _run_shard_before_hc_expansion(monkeypatch, True, 8, 8, rank, 4, torch.bfloat16, "mixed")


@pytest.mark.parametrize("padding_kind", ["none", "mixed", "all"])
@pytest.mark.parametrize("hc_mult", [1, 4])
def test_v41_draft_shard_hc_and_padding_matrix(monkeypatch, hc_mult, padding_kind):
    num_tokens, tp_size, rank = _BASE_SHAPE
    _run_shard_before_hc_expansion(monkeypatch, True, num_tokens, tp_size, rank, hc_mult, torch.bfloat16, padding_kind)


def test_v41_draft_shard_without_sequence_parallel(monkeypatch):
    num_tokens, tp_size, rank = _BASE_SHAPE
    _run_shard_before_hc_expansion(monkeypatch, False, num_tokens, tp_size, rank, 4, torch.bfloat16, "mixed")


def test_v41_draft_shard_keeps_fp32_bits(monkeypatch):
    num_tokens, tp_size, rank = _BASE_SHAPE
    _run_shard_before_hc_expansion(monkeypatch, True, num_tokens, tp_size, rank, 4, torch.float32, "mixed")


def test_v41_draft_context_store_uses_physical_pairs_and_preserves_padding():
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    cache = torch.empty(3, 128, 1, 8)
    attn = SimpleNamespace(
        packed_cache_ops=None,
        dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(block_size=128, kv_cache=cache)),
    )
    values = torch.randn(3, 1, 8)
    with patch("vllm_ascend.models.deepseek_v41.dspark.scatter_cache_sk") as store:
        DeepseekV41DSparkModel._store_standard_swa_kv(None, values, torch.tensor([129, -1, 258]), attn)
    actual_cache, slots, updates = store.call_args.args
    assert actual_cache is cache
    assert slots.tolist() == [[1, 1], [-1, -1], [2, 2]]
    torch.testing.assert_close(updates, values.squeeze(1))


def test_v41_draft_context_store_routes_packed_a5_cache_to_device_writer():
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    cache = torch.empty(3, 128, 1, 8)
    writer = MagicMock()
    attn = SimpleNamespace(
        packed_cache_ops=SimpleNamespace(write_attention_cache=writer),
        dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(block_size=128, kv_cache=cache)),
    )
    slots = torch.tensor([129, -1, 258])
    values = torch.randn(3, 1, 8)

    DeepseekV41DSparkModel._store_standard_swa_kv(None, values, slots, attn)

    actual_cache, actual_slots, updates = writer.call_args.args
    assert actual_cache is cache
    assert actual_slots is slots
    assert writer.call_args.kwargs == {"kind": "win"}
    torch.testing.assert_close(updates, values.squeeze(1))


@pytest.mark.parametrize("draft_vocab_size", [None, 16])
def test_draft_constructor_uses_upstream_head_contracts(monkeypatch, draft_vocab_size):
    config = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        head_dim=4,
        vocab_size=32,
        draft_vocab_size=draft_vocab_size,
        dspark_block_size=6,
        dspark_target_layer_ids=[37, 38, 39],
        dspark_markov_rank=4,
        num_hidden_layers=40,
        rms_norm_eps=1e-6,
    )
    quant_config = object()
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=False,
            draft_model_config=SimpleNamespace(
                hf_text_config=config,
                hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            ),
        ),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        model_config=SimpleNamespace(dtype=torch.float16),
        quant_config=quant_config,
    )
    module = deepseek_v41_dspark_module
    draft_impls = []

    def layer(*args, **kwargs):
        result = torch.nn.Module()
        result.mlp = SimpleNamespace(gate=SimpleNamespace(tid2eid=None, bias_vl=None))
        impl = MagicMock(spec=AscendDSAImpl)
        draft_impls.append(impl)
        result.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=impl)))
        return result

    monkeypatch.setattr(module, "DeepseekV41DSparkDecoderLayer", layer)
    monkeypatch.setattr(module, "VocabParallelEmbedding", lambda *a, **kw: torch.nn.Identity())
    linear = MagicMock(return_value=torch.nn.Identity())
    monkeypatch.setattr(module, "ColumnParallelLinear", linear)
    monkeypatch.setattr(
        module,
        "MergedColumnParallelLinear",
        MagicMock(return_value=torch.nn.Identity()),
    )
    monkeypatch.setattr(module, "RMSNorm", lambda *a, **kw: torch.nn.Identity())
    with (
        patch.object(
            module.DeviceOperator,
            "get_dsv41_packed_cache_ops",
            return_value=object(),
        ),
        patch.object(module, "DSparkMarkovHead", autospec=True, return_value=torch.nn.Identity()) as markov,
        patch.object(module, "DSparkConfidenceHead", autospec=True, return_value=torch.nn.Identity()) as confidence,
    ):
        model = DeepseekV41DSparkModel(vllm_config=vllm_config, prefix="model")
    markov.assert_called_once_with(32, draft_vocab_size or 32, 4, prefix="model.layers.42.markov_head")
    confidence.assert_called_once_with(input_dim=12, prefix="model.confidence_head", bias=False, with_markov=True)
    assert linear.call_args.kwargs["quant_config"] is quant_config
    assert linear.call_args.kwargs["prefix"] == "mtp.0.main_proj"
    assert model.layers["42"].markov_head is model.markov_head
    assert len(draft_impls) == 3
    for impl in draft_impls:
        assert impl._oproj_buffer_pool is model._oproj_buffer_pool
        impl.reserve_oproj_buffers.assert_called_once_with(torch.device(current_platform.device_type), torch.float16)


@pytest.mark.parametrize(
    "checkpoint_quant_method,runtime_quant_method",
    [("ascend", None), (None, "ascend")],
)
def test_draft_main_proj_keeps_modelslim_quant_contract(monkeypatch, checkpoint_quant_method, runtime_quant_method):
    config = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        head_dim=4,
        vocab_size=32,
        draft_vocab_size=None,
        dspark_block_size=6,
        dspark_target_layer_ids=[37, 38, 39],
        dspark_markov_rank=4,
        num_hidden_layers=40,
        rms_norm_eps=1e-6,
    )
    quantization_config = None if checkpoint_quant_method is None else {"quant_method": checkpoint_quant_method}
    quant_config = SimpleNamespace(get_name=lambda: runtime_quant_method)
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=False,
            draft_model_config=SimpleNamespace(
                hf_text_config=config,
                hf_config=SimpleNamespace(quantization_config=quantization_config),
            ),
        ),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        model_config=SimpleNamespace(dtype=torch.float16),
        quant_config=quant_config,
    )
    module = deepseek_v41_dspark_module

    def layer(*args, **kwargs):
        result = torch.nn.Module()
        result.mlp = SimpleNamespace(gate=SimpleNamespace(tid2eid=None, bias_vl=None))
        impl = MagicMock(spec=AscendDSAImpl)
        result.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=impl)))
        return result

    monkeypatch.setattr(module, "DeepseekV41DSparkDecoderLayer", layer)
    monkeypatch.setattr(module, "VocabParallelEmbedding", lambda *a, **kw: torch.nn.Identity())
    linear = MagicMock(return_value=torch.nn.Identity())
    monkeypatch.setattr(module, "ColumnParallelLinear", linear)
    monkeypatch.setattr(module, "MergedColumnParallelLinear", MagicMock(return_value=torch.nn.Identity()))
    monkeypatch.setattr(module, "RMSNorm", lambda *a, **kw: torch.nn.Identity())
    with (
        patch.object(module.DeviceOperator, "get_dsv41_packed_cache_ops", return_value=object()),
        patch.object(module, "DSparkMarkovHead", autospec=True, return_value=torch.nn.Identity()),
        patch.object(module, "DSparkConfidenceHead", autospec=True, return_value=torch.nn.Identity()),
    ):
        DeepseekV41DSparkModel(vllm_config=vllm_config, prefix="model")

    assert linear.call_args.kwargs["quant_config"] is quant_config
    assert linear.call_args.kwargs["prefix"] == "mtp.0.main_proj"


@pytest.mark.parametrize("native_flashmla", [True, False])
def test_context_wkv_weights_load_into_the_matching_merged_shard(monkeypatch, native_flashmla):
    """The shard loader also owns the packed Q-A/WKV hand-off on the FlashMLA lane."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_ascend.models.deepseek_v41 import input_projections

    load_calls = []

    def weight_loader(param, loaded_weight, shard_id=None):
        load_calls.append((param, loaded_weight, shard_id))

    original_param = torch.nn.Parameter(torch.empty(4))
    original_param.weight_loader = weight_loader
    merged_param = torch.nn.Parameter(torch.empty(4))
    merged_param.weight_loader = weight_loader
    params = {
        "model.layers.40.self_attn.wkv.weight": original_param,
        "model.context_wkv_proj.weight": merged_param,
    }
    layers = torch.nn.ModuleDict({"40": torch.nn.Module()})
    backend = AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41 if native_flashmla else None
    model = SimpleNamespace(
        model=SimpleNamespace(
            num_dspark_layers=1,
            get_expert_mapping=lambda: [],
            layers=layers,
            vllm_config=SimpleNamespace(attention_config=SimpleNamespace(backend=backend)),
        ),
        config=SimpleNamespace(num_attention_heads=1),
        rotation_path=None,
        named_parameters=lambda: params.items(),
    )

    def remap(name):
        if name.startswith("context_wkv_proj."):
            return f"model.{name}"
        return "model.layers.40.self_attn.wkv.weight"

    model._remap_dspark_name = remap
    module = deepseek_v41_dspark_module
    monkeypatch.setattr(module, "process_eagle_weight", lambda *_: None)
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    packed = []
    monkeypatch.setattr(
        input_projections,
        "prepare_flashmla_input_projections",
        lambda collected: packed.append(list(collected)),
    )

    loaded_weight = torch.arange(4)
    loaded_params = DSparkDeepseekV41ForCausalLM.load_weights(
        model,
        [("mtp.0.attn.wkv.weight", loaded_weight)],
    )

    assert loaded_params == set(params)
    assert [call[2] for call in load_calls] == [None, 0]
    assert load_calls[0][0] is original_param
    assert load_calls[1][0] is merged_param
    assert load_calls[1][1].data_ptr() == loaded_weight.data_ptr()
    # The draft keeps its layers in a ModuleDict, so the packing helper must get
    # the modules themselves; only the FlashMLA lane may pack at all.
    assert packed == ([list(layers.values())] if native_flashmla else [])


@pytest.mark.parametrize("native_flashmla", [True, False])
def test_context_kv_uses_one_stacked_wkv_projection(monkeypatch, native_flashmla):
    from vllm_ascend.models.deepseek_v41 import flashmla_kv

    projection_calls = []
    rope_calls = []
    fused = []
    standard = []
    rope = object()
    cache = torch.empty(3, 128, 1, 528, dtype=torch.uint8)
    rope_table = torch.zeros(16, 64)
    stacked_output = torch.arange(24, dtype=torch.float32).view(2, 12)

    class StackedProjection:
        def __call__(self, context_states):
            projection_calls.append(context_states)
            return stacked_output

    def make_attn(layer_idx):
        attn = SimpleNamespace(
            is_native_flashmla_draft=native_flashmla,
            rotary_emb=SimpleNamespace(layername=f"layer-{layer_idx}", flashmla_rope_table=rope_table),
        )
        if native_flashmla:
            attn.dsa_attn = SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=cache))
            attn.kv_norm = SimpleNamespace(weight=torch.ones(4))
        return attn

    attns = [make_attn(layer_idx) for layer_idx in range(3)]
    layers = {str(layer_idx + 40): SimpleNamespace(self_attn=attn) for layer_idx, attn in enumerate(attns)}

    def get_rope(positions, layer_names):
        rope_calls.append((positions, layer_names))
        return rope

    monkeypatch.setattr(deepseek_v41_dspark_module, "get_cos_and_sin_dsa", get_rope)
    if native_flashmla:
        monkeypatch.setattr(
            flashmla_kv,
            "cache",
            SimpleNamespace(fused_norm_rope_write=lambda *args: fused.append(args)),
            raising=False,
        )

    projected = []

    def project_shared_kv(kv, positions, attn, rope=None):
        projected.append((kv.clone(), positions, attn, rope))
        return kv.unsqueeze(1)

    def store_standard_swa_kv(shared_kv, slot_mapping, attn):
        standard.append((shared_kv.clone(), slot_mapping, attn))

    model = SimpleNamespace(
        context_wkv_proj=StackedProjection(),
        num_dspark_layers=3,
        config=SimpleNamespace(head_dim=4),
        layers=layers,
        _project_shared_kv=project_shared_kv,
        _store_standard_swa_kv=store_standard_swa_kv,
    )
    if native_flashmla:
        # Bind the real writer so the native branch runs to its kernel hand-off.
        model._store_flashmla_context_kv = DeepseekV41DSparkModel._store_flashmla_context_kv.__get__(model)

    context_states = torch.zeros(2, 5)
    positions = torch.tensor([7, 8])
    slot_mappings = [torch.tensor([0, 1]), None, torch.tensor([4, 5])]

    DeepseekV41DSparkModel.precompute_and_store_context_kv(
        model,
        context_states,
        positions,
        slot_mappings,
    )

    assert len(projection_calls) == 1
    assert projection_calls[0] is context_states
    expected = stacked_output.view(2, 3, 4)

    if native_flashmla:
        # Both live layers hand their raw projection to the fused writer; no
        # materialized KV is built and no RoPE table is assembled.
        # fused_norm_rope_write(cache, slots, kv, norm, positions, rope_table)
        assert len(fused) == 2
        assert [call[0] for call in fused] == [cache, cache]
        assert [call[1] for call in fused] == [slot_mappings[0], slot_mappings[2]]
        assert [call[3] for call in fused] == [attns[0].kv_norm, attns[2].kv_norm]
        assert [call[4] for call in fused] == [positions, positions]
        assert [call[5] for call in fused] == [rope_table, rope_table]
        torch.testing.assert_close(fused[0][2], expected[:, 0])
        torch.testing.assert_close(fused[1][2], expected[:, 2])
        assert projected == [] and standard == [] and rope_calls == []

        # Layers without a live slot mapping hand nothing to the writer.
        DeepseekV41DSparkModel.precompute_and_store_context_kv(model, context_states, positions, [None, None, None])
        assert len(fused) == 2
    else:
        assert fused == []
        assert len(rope_calls) == 1
        assert rope_calls[0][0] is positions
        assert rope_calls[0][1] == ["layer-0", "layer-1", "layer-2"]
        torch.testing.assert_close(projected[0][0], expected[:, 0])
        torch.testing.assert_close(projected[1][0], expected[:, 2])
        assert [call[3] for call in projected] == [rope, rope]
        assert standard[0][1] is slot_mappings[0]
        assert standard[1][1] is slot_mappings[2]


def _make_bare_dspark(monkeypatch):
    draft = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model = torch.nn.Module()
    draft.model.config = SimpleNamespace(vocab_size=4, hidden_size=2)
    draft.model.embed_tokens = torch.nn.Embedding(4, 2)
    draft.model.get_expert_mapping = MagicMock(return_value=[])
    draft.model.num_dspark_layers = 1
    draft.model.vllm_config = SimpleNamespace(attention_config=SimpleNamespace(backend=None))
    draft.config = SimpleNamespace(num_attention_heads=1)
    draft.has_own_embed_tokens = False
    draft.rotation_path = None
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_tensor_model_parallel_rank", lambda: 0)
    return draft


def _make_load_config(target_format, draft_format):
    return SimpleNamespace(
        load_config=SimpleNamespace(load_format=target_format),
        speculative_config=SimpleNamespace(
            draft_load_config=SimpleNamespace(load_format=draft_format) if draft_format is not None else None
        ),
        model_config=SimpleNamespace(model="/target", hf_text_config=SimpleNamespace(vocab_size=4, hidden_size=2)),
    )


@pytest.mark.parametrize(
    "pp_size,first,target_format,draft_format,owns,rotated,needs_load",
    [
        (1, True, "dummy", None, False, False, False),
        (2, True, "safetensors", None, False, False, False),
        (2, False, "dummy", None, False, True, False),
        (2, False, "safetensors", "dummy", False, False, False),
        (2, False, "dummy", "safetensors", False, False, True),
        (2, False, "safetensors", None, True, False, False),
        (2, False, "safetensors", None, True, True, True),
    ],
)
def test_pp_draft_embedding_load_policy(
    monkeypatch, pp_size, first, target_format, draft_format, owns, rotated, needs_load
):
    draft = _make_bare_dspark(monkeypatch)
    original = draft.model.embed_tokens
    draft.has_own_embed_tokens = owns
    draft.rotation_path = "/rotation" if rotated else None
    group = SimpleNamespace(world_size=pp_size, is_first_rank=first)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_pp_group", lambda: group)
    load = MagicMock(return_value=torch.nn.Embedding(4, 2))
    rotate = MagicMock()
    monkeypatch.setattr(deepseek_v41_dspark_module, "create_and_load_vocab_layer", load)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_rotation_matrix", rotate)

    draft.post_process(_make_load_config(target_format, draft_format))

    assert draft.has_own_embed_tokens is (pp_size > 1 and not first)
    assert load.call_count == int(needs_load)
    assert rotate.call_count == int(needs_load and rotated)
    assert draft.model.embed_tokens is (load.return_value if needs_load else original)


def test_dummy_draft_defers_missing_pp_embedding(monkeypatch):
    from vllm.model_executor.models.utils import PPMissingLayer

    from vllm_ascend.patch.worker import patch_dspark

    draft = _make_bare_dspark(monkeypatch)
    original = draft.model.embed_tokens
    group = SimpleNamespace(world_size=2, is_first_rank=False)
    monkeypatch.setattr(patch_dspark, "get_pp_group", lambda: group)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_pp_group", lambda: group)
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    patch_dspark._pp_safe_maybe_share_target_embed(draft, draft.model, target)
    draft.post_process(_make_load_config("dummy", None))
    assert draft.has_own_embed_tokens
    assert draft.model.embed_tokens is original


@pytest.mark.parametrize("checkpoint_key", [None, "embed.weight", "mtp.0.embed.weight"])
@pytest.mark.parametrize("rotated", [False, True])
def test_load_weights_tracks_draft_embedding_ownership(monkeypatch, checkpoint_key, rotated):
    draft = _make_bare_dspark(monkeypatch)
    draft.rotation_path = "/rotation" if rotated else None
    original_weight = draft.model.embed_tokens.weight.detach().clone()
    real_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    weights = [(checkpoint_key, real_weight)] if checkpoint_key is not None else []
    with patch.object(deepseek_v41_dspark_module, "process_eagle_weight", lambda *_: None):
        loaded = DSparkDeepseekV41ForCausalLM.load_weights(draft, iter(weights))

    # A top-level target embedding is intentionally deferred to post_process
    # when rotation is required; an MTP-owned embedding is a real draft weight.
    has_embed = checkpoint_key is not None and (checkpoint_key.startswith("mtp.") or not rotated)
    assert ("model.embed_tokens.weight" in loaded) is has_embed
    assert draft.has_own_embed_tokens is has_embed
    expected_weight = real_weight if has_embed else original_weight
    torch.testing.assert_close(draft.model.embed_tokens.weight, expected_weight)


@pytest.mark.parametrize("checkpoint_key", ("embed.weight", *deepseek_v41_dspark_module.TARGET_EMBED_WEIGHT_NAMES))
@pytest.mark.parametrize("rotated", [False, True])
def test_post_process_loads_real_target_embedding_shard(monkeypatch, tmp_path, checkpoint_key, rotated):
    from safetensors.torch import save_file

    target_weight = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    save_file({checkpoint_key: target_weight}, str(tmp_path / "model.safetensors"))

    draft = _make_bare_dspark(monkeypatch)
    original_embed = torch.nn.Embedding(4, 2, dtype=torch.float64)
    original_embed.prefix = "model.embed_tokens"
    draft.model.embed_tokens = original_embed
    original_weight = original_embed.weight.detach().clone()
    pp_group = SimpleNamespace(world_size=2, is_first_rank=False)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_pp_group", lambda: pp_group)

    replacement = torch.nn.Embedding(4, 2, dtype=original_embed.weight.dtype)
    replacement.weight.data.fill_(99)
    replacement.shard_indices = SimpleNamespace(org_vocab_start_index=2, org_vocab_end_index=5)
    replacement.quant_method = SimpleNamespace(process_weights_after_loading=MagicMock())
    constructor = MagicMock(return_value=replacement)
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    monkeypatch.setattr(deepseek_v41_dspark_module, "VocabParallelEmbedding", constructor)
    monkeypatch.setattr(deepseek_v41_dspark_module, "get_rotation_matrix", MagicMock(return_value=rotation))
    draft.rotation_path = "/rotation" if rotated else None
    config = _make_load_config("safetensors", "safetensors")
    config.model_config.model = str(tmp_path)

    # Keep the real safetensors lookup, TP shard slicing and rotation loader.
    draft.post_process(config)

    constructor.assert_called_once_with(
        4,
        2,
        params_dtype=torch.float64,
        prefix="model.embed_tokens",
    )
    expected = torch.zeros(4, 2, dtype=torch.float64)
    target_shard = target_weight[2:5]
    if rotated:
        target_shard = target_shard @ rotation.T
    expected[:3] = target_shard.to(torch.float64)
    assert draft.model.embed_tokens is replacement
    torch.testing.assert_close(replacement.weight, expected)
    torch.testing.assert_close(original_embed.weight, original_weight)
    replacement.quant_method.process_weights_after_loading.assert_called_once_with(replacement)
    assert draft.has_own_embed_tokens
