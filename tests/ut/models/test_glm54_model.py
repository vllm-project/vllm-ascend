# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CUDAGraphMode
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54 import model as glm54_model
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.loop import DampGate, LoopKVCache
from vllm_ascend.models.glm54.model import Glm54Model, expand_loop_moe_calls


@pytest.fixture(autouse=True)
def standard_device_profile(monkeypatch):
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="glm_loop_text",
                loop_prelude_layers=2,
                loop_layers=2,
                loop_coda_layers=2,
                loop_cycles=2,
                loop_swa_window=128,
                num_hidden_layers=6,
                q_lora_rank=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_attention_heads=16,
            ),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={},
    )


@pytest.mark.parametrize(
    "method,architecture",
    [
        ("dflash", "DFlash2DraftModel"),
        ("dspark", "Qwen3DSparkModel"),
        ("dspark", "Glm5DSparkForCausalLM"),
    ],
)
def test_glm54_draft_capture_after_gates(method, architecture):
    value = config()
    text = value.model_config.hf_text_config = value.model_config.hf_config
    text.hidden_size = 128
    draft = SimpleNamespace(
        architectures=[architecture],
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        kv_lora_rank=64,
        q_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=32,
        eagle_aux_hidden_state_layer_ids=[0, 2, 3, 4, 5, 6, 8],
    )
    value.speculative_config = SimpleNamespace(method=method, draft_model_config=SimpleNamespace(hf_config=draft))
    validate_glm54_config(value)
    value.parallel_config.pipeline_parallel_size = 4
    value.parallel_config.prefill_context_parallel_size = 2
    value.parallel_config.decode_context_parallel_size = 2
    value.speculative_config.draft_decode_context_parallel_size = 1
    validate_glm54_config(value)
    value.parallel_config.enable_expert_parallel = True
    with pytest.raises(ValueError, match="EP disabled"):
        validate_glm54_config(value)

    def layer(positions, hidden, residual, extra):
        return hidden + 1, residual

    layer.use_sequence_parallel_moe = False

    def gate(inputs, candidate):
        return inputs + candidate

    decoder = SimpleNamespace(
        loop_layout=Glm54Layout.from_config(text),
        end_layer=8,
        layers=[layer] * 8,
        _finish_region=Glm54Model._finish_region,
        damp_gates=[gate, gate],
        norm=lambda x: x * 2,
    )
    decoder._run_layers = Glm54Model._run_layers.__get__(decoder)
    glm54_model.Glm54ForCausalLM.set_aux_hidden_state_layers(
        SimpleNamespace(model=decoder), draft.eagle_aux_hidden_state_layer_ids
    )
    x = torch.zeros(3, 128)
    output, features = Glm54Model.forward(decoder, None, torch.arange(3), inputs_embeds=x)
    torch.testing.assert_close(output, torch.full_like(x, 32))
    assert len(features) == 7
    for actual, expected in zip(features, (0, 2, 3, 6, 7, 14, 16)):
        torch.testing.assert_close(actual, torch.full_like(x, expected))


@pytest.mark.parametrize("field", ["enforce_eager", "pp", "tp_heads", "quant", "mtp", "pd", "dtype", "cache", "dbo"])
def test_unsupported_execution_is_rejected(field):
    value = config()
    if field == "enforce_eager":
        value.model_config.enforce_eager = False
    elif field == "pp":
        value.parallel_config.pipeline_parallel_size = 2
    elif field == "tp_heads":
        value.parallel_config.tensor_parallel_size = 3
    elif field == "quant":
        value.quant_config = object()
    elif field == "mtp":
        value.speculative_config = object()
    elif field == "pd":
        value.kv_transfer_config = SimpleNamespace(kv_connector="OtherConnector")
    elif field == "cache":
        value.cache_config.cache_dtype = "turboquant_4bit_nc"
    elif field == "dbo":
        value.parallel_config.enable_dbo = True
    else:
        value.model_config.dtype = torch.float16
    with pytest.raises(ValueError):
        validate_glm54_config(value)


@pytest.mark.parametrize("mode", ["hisparse", "pcp", "dcp", "eplb", "mtp", "pd"])
def test_text_model_rejects_unsupported_runtime_modes(mode):
    value = config()
    if mode == "hisparse":
        value.attention_config = SimpleNamespace(hisparse_config=object())
    elif mode == "pcp":
        value.parallel_config.prefill_context_parallel_size = 0
    elif mode == "dcp":
        value.parallel_config.decode_context_parallel_size = 2
    elif mode == "eplb":
        value.parallel_config.enable_eplb = True
    elif mode == "mtp":
        value.speculative_config = SimpleNamespace(method="mtp")
    else:
        value.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    with pytest.raises(ValueError, match="GLM-5.4"):
        validate_glm54_config(value)


@pytest.mark.parametrize(("tp_size", "dp_size"), [(1, 1), (8, 1), (4, 2), (8, 2)])
def test_supported_config(tp_size, dp_size):
    value = config()
    value.parallel_config.tensor_parallel_size = tp_size
    value.parallel_config.data_parallel_size = dp_size
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = False
    value.cache_config.enable_prefix_caching = True
    value.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_moe_dispatcher_tracks_invocations_without_duplicating_physical_layers():
    names = [f"model.layers.{index}.mlp.experts" for index in range(1, 6)]
    compilation = SimpleNamespace(static_all_moe_layers=["other.model.layers.0.mlp.experts", *names])
    expand_loop_moe_calls(compilation, 1, LoopConfig(2, 4, 128))
    assert compilation.static_all_moe_layers == [
        "other.model.layers.0.mlp.experts",
        names[0],
        names[1],
        names[2],
        names[1],
        names[2],
        names[3],
        names[4],
    ]
    assert len(set(compilation.static_all_moe_layers[1:])) == 5


def test_loop_cache_owns_no_weights_and_has_a_separate_allocation_identity():
    class Source(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.impl = SimpleNamespace()
            self.qk_rope_head_dim = 64
            self.layer_name = "model.layers.2.attn"

        def get_kv_cache_spec(self, config):
            return AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)

        def get_attn_backend(self):
            return "physical-backend"

    source = Source()
    value = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = LoopKVCache(source, "model.layers.2.loop_kv", 128, value)
    cache.process_weights_after_loading()
    cache.process_weights_after_loading(torch.bfloat16)
    assert list(cache.parameters()) == []
    spec = cache.get_kv_cache_spec(value)
    assert isinstance(spec, Glm54WindowCacheSpec)
    assert spec.sliding_window == 128
    assert spec.page_size_bytes == 128 * 576 * 2
    assert cache.qk_rope_head_dim == 64
    assert value.compilation_config.static_forward_context[cache.layer_name] is cache
    work_buffer = torch.tensor([[1, 7]])
    source.impl.topk_indices_buffer = work_buffer
    assert cache.impl.topk_indices_buffer is work_buffer
    assert spec.source_layer_index == 2


def test_existing_sfa_routes_reuse_with_model_rope_without_overwriting_metadata():
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    cos, sin = torch.arange(4), torch.arange(4) + 10
    impl.position_rope = (cos, sin)
    metadata = SimpleNamespace(num_input_tokens=2, cos=None, sin=None)
    hidden = torch.ones(2, 3)
    cache = (torch.empty(4),)
    output = torch.empty_like(hidden)

    def attend(layer_name, actual_hidden, actual_cache, actual_metadata, result):
        assert actual_hidden is hidden and actual_cache is cache
        torch.testing.assert_close(actual_metadata.cos, cos[:2])
        torch.testing.assert_close(actual_metadata.sin, sin[:2])
        return result.copy_(actual_hidden)

    impl._forward_impl = attend
    assert impl.forward("layer", hidden, cache, metadata, output) is output
    torch.testing.assert_close(output, hidden)
    assert metadata.cos is None and metadata.sin is None


def test_single_token_sequence_parallel_restores_live_row_between_layers(monkeypatch):
    live_hidden = torch.tensor([[2.0, 3.0]])
    live_residual = torch.tensor([[5.0, 7.0]])
    padding = torch.zeros_like(live_hidden)

    class ShardedLayer(nn.Module):
        use_sequence_parallel_moe = True

        def forward(self, positions, hidden, residual, scaling):
            return padding, padding

    class NextLayer(nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            torch.testing.assert_close(hidden, live_hidden)
            torch.testing.assert_close(residual, live_residual)
            return hidden, residual

    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([ShardedLayer(), NextLayer()])
    gathered = torch.cat((torch.cat((live_hidden, live_residual), dim=-1), torch.zeros(1, 4)))
    all_gather = Mock(return_value=gathered)
    monkeypatch.setattr(glm54_model, "tensor_model_parallel_all_gather", all_gather)

    model._run_layers(torch.arange(1), live_hidden, None, 0, 2)

    states, dim = all_gather.call_args.args
    assert dim == 0
    torch.testing.assert_close(states, torch.zeros(1, 4))


def test_expanded_slots_share_weights_and_keep_one_topk_buffer_per_anchor(monkeypatch):
    value = config()
    text = value.model_config.hf_config
    text.hidden_size, text.vocab_size, text.index_topk = 4, 8, 2
    text.rms_norm_eps = 1e-5
    text.indexer_types = ["full", "shared"] * 3
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2)
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.static_forward_context = {}
    value.compilation_config.static_all_moe_layers = []

    class PhysicalLayer(nn.Module):
        def __init__(self, *, vllm_config, prefix, topk_indices_buffer, index_group_builder):
            super().__init__()
            self.hidden_size, self.use_mha, self.use_sequence_parallel_moe = 4, False, False
            self.routed_scaling_factor = 1.0
            self.mlp = nn.Linear(4, 4, bias=False)
            self.input_layernorm = nn.Identity()
            self.post_attention_layernorm = nn.Identity()
            self.self_attn = nn.Module()
            wrapper = nn.Module()
            wrapper.hidden_size, wrapper.output_token_shard_size = 4, 1
            attention = nn.Module()
            attention.layer_name = f"{prefix}.self_attn.attn"
            attention.impl = AscendSFAImpl.__new__(AscendSFAImpl)
            attention.impl.topk_indices_buffer = topk_indices_buffer
            attention.impl.index_group_builder = index_group_builder
            wrapper.mla_attn = attention
            self.self_attn.mla_attn = wrapper
            vllm_config.compilation_config.static_forward_context[attention.layer_name] = attention
            vllm_config.compilation_config.static_all_moe_layers.append(f"{prefix}.mlp.experts")

    monkeypatch.setattr(glm54_model, "DeepseekV2DecoderLayer", PhysicalLayer)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(offloader, "get_offloader", lambda: SimpleNamespace(wrap_modules=list))
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    model = Glm54Model(vllm_config=value, prefix="model")
    assert len(model.layers) == 8
    assert model.layers[4].mlp is model.layers[2].mlp
    assert model.layers[5].mlp is model.layers[3].mlp
    assert model.layers[4].input_layernorm is model.layers[2].input_layernorm
    assert len(list(model.layers.parameters())) == 6
    implementations = model.attention_impls
    assert implementations[2] is not implementations[4]
    assert model.layers[4].self_attn.mla_attn.skip_topk
    assert implementations[4].skip_topk and not implementations[4].has_indexer
    assert implementations[2].topk_indices_buffer is implementations[3].topk_indices_buffer
    assert implementations[4].topk_indices_buffer is implementations[2].topk_indices_buffer
    assert implementations[5].topk_indices_buffer is implementations[2].topk_indices_buffer
    implementations[2].topk_indices_buffer.fill_(2)
    implementations[6].topk_indices_buffer.fill_(9)
    assert torch.all(implementations[4].topk_indices_buffer == 2)
    assert value.compilation_config.static_all_moe_layers == [
        f"model.layers.{index}.mlp.experts" for index in (0, 1, 2, 3, 2, 3, 6, 7)
    ]


@pytest.mark.parametrize("fail_second_pass", [False, True])
def test_loop_reuses_layers_materializes_residuals_and_clears_step_state(fail_second_pass):
    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.loop_config = LoopConfig(2, 4, 128)
    model.loop_layout = Glm54Layout(2, 2, 2, 6)
    model.end_layer = 8
    model.attention_impls = [SimpleNamespace(position_rope=None) for _ in range(8)]
    model.rope_axes = torch.tensor([0, 1])
    model.rope_frequency = torch.tensor([1.0, 0.01])
    calls = []

    class Layer(nn.Module):
        def __init__(self, index, slot):
            super().__init__()
            self.index = index
            self.slot = slot
            self.use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            assert model.attention_impls[self.slot].position_rope is not None
            calls.append((self.index, id(self)))
            if fail_second_pass and self.slot == 5:
                raise RuntimeError("interrupted loop")
            inputs = hidden if residual is None else hidden + residual
            return torch.full_like(inputs, self.index + 1), inputs

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden + residual, residual)

    model.layers = nn.ModuleList(Layer(index, slot) for slot, index in enumerate([0, 1, 2, 3, 2, 3, 4, 5]))
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        with torch.no_grad():
            gate.proj.weight.zero_()
            gate.proj.bias.zero_()
    model.norm = Norm()
    inputs = torch.randn(3, 4)
    if fail_second_pass:
        with pytest.raises(RuntimeError, match="interrupted loop"):
            model.forward(None, torch.arange(3), inputs_embeds=inputs)
    else:
        output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
        assert [index for index, _ in calls] == [0, 1, 2, 3, 2, 3, 4, 5]
        assert calls[2] != calls[4] and calls[3] != calls[5]
        torch.testing.assert_close(output, inputs + 21)
    assert all(impl.position_rope is None for impl in model.attention_impls)


def test_cycle_input_is_preserved_when_decoder_updates_its_input_in_place():
    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.loop_config = LoopConfig(0, 1, 128)
    model.loop_layout = Glm54Layout(0, 1, 2, 1)
    model.end_layer = 2

    class Layer(nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            return hidden.add_(2), None

    model.layers = nn.ModuleList([Layer(), Layer()])
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        nn.init.zeros_(gate.proj.weight)
        nn.init.zeros_(gate.proj.bias)
    model.norm = nn.Identity()
    inputs = torch.randn(3, 4)
    saved = inputs.clone()
    output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
    torch.testing.assert_close(output, saved + 2)
    torch.testing.assert_close(inputs, saved)


def test_decode_graph_preserves_python_loop_execution(monkeypatch):
    value = config()
    text = value.model_config.hf_config
    text.hidden_size = 4
    text.vocab_size = 8
    text.model_type = "glm_loop"
    text.rms_norm_eps = 1e-5
    text.index_topk = 2
    text.indexer_types = ["full"] * text.num_hidden_layers
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=16)
    value.model_config.enforce_eager = False
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.mode = CompilationMode.VLLM_COMPILE
    value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    value.compilation_config.static_all_moe_layers = []
    value.speculative_config = SimpleNamespace(method="mtp")

    # Keep construction on CPU while exercising the inherited compile wrapper.
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "make_layers", lambda *args, **kwargs: (0, 0, nn.ModuleList()))
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(glm54_model, "validate_glm54_config", lambda _: LoopConfig(0, 0, 128))
    compile_init = Mock(side_effect=AssertionError("Python attention state must not be traced by Dynamo"))
    monkeypatch.setattr(TorchCompileWithNoGuardsWrapper, "__init__", compile_init)

    model = Glm54Model(vllm_config=value)
    model.loop_layout = Glm54Layout(0, 0, 2, 0)
    compile_init.assert_not_called()
    inputs = torch.randn(6, 4)
    positions = torch.arange(6).repeat(3, 1)
    torch.testing.assert_close(model(None, positions, inputs_embeds=inputs), inputs)
    assert value.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
