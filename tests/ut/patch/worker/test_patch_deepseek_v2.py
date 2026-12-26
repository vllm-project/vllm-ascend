# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM, DeepseekV2Model
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PPHandler

import vllm_ascend.patch.worker.patch_deepseek_v2 as patch_deepseek_v2
import vllm_ascend.worker.v2.pp_transport as pp_transport
from vllm_ascend.patch.worker.patch_deepseek_v2 import (
    _patched_deepseek_v2_model_init,
    _patched_forward,
    _should_skip_indexer_init,
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.pp_transport import (
    PPTransportDataType,
    add_pp_transport_tensors,
    configure_pp_topk_transport,
    get_pp_transport_tensors,
    make_empty_intermediate_tensors,
)


def _config(**overrides) -> SimpleNamespace:
    values = {"num_hidden_layers": 80}
    values.update(overrides)
    return SimpleNamespace(**values)


def test_native_causal_lm_factory_uses_registered_decoder():
    from vllm.model_executor.models import deepseek_v2 as native
    from vllm.model_executor.models.interfaces import EagleModelMixin

    assert native.DeepseekV2ForCausalLM.model_cls is native.DeepseekV2Model
    assert issubclass(native.DeepseekV2ForCausalLM.model_cls, EagleModelMixin)


def _aux_handler_fixture(model, last_rank):
    handler = SimpleNamespace()
    PPHandler.configure_aux_hidden_state_relay(handler, SimpleNamespace(model=model))
    # Keep the existing count assertion as an alias of main's actual receive
    # keys. This diagnostic exists only on the test instance, not production.
    model._aux_upstream_total_cached = len(handler.upstream_aux_keys) if last_rank else 0
    return handler


@pytest.mark.parametrize("non_causal", [None, False, True])
def test_mla_constructor_preserves_decode_mask_flag(monkeypatch, non_causal):
    for name in ("DeepSeekV2FusedQkvAProjLinear", "ColumnParallelLinear", "RowParallelLinear", "RMSNorm"):
        monkeypatch.setattr(patch_deepseek_v2, name, lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(patch_deepseek_v2, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(patch_deepseek_v2, "get_rope", lambda *args, **kwargs: torch.nn.Identity())
    wrapper = Mock(return_value=torch.nn.Identity())
    monkeypatch.setattr(patch_deepseek_v2, "MultiHeadLatentAttentionWrapper", wrapper)
    options = {} if non_causal is None else {"non_causal_multi_token_decode": non_causal}
    attention = torch.nn.Module()
    patch_deepseek_v2._deepseek_v2_mla_attention_init(
        attention,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1)),
        config=_config(rms_norm_eps=1e-5, rope_parameters={"rope_type": "default"}),
        hidden_size=32,
        num_heads=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=8,
        prefix="model.layers.0.self_attn",
        **options,
    )
    assert wrapper.call_args.kwargs["non_causal_multi_token_decode"] is (non_causal is True)


def test_glm51_skip_topk_keeps_per_layer_indexer():
    assert not _should_skip_indexer_init(
        _config(),
        "model.layers.2.self_attn",
        skip_topk=True,
    )


def test_glm52_shared_layer_skips_indexer_init():
    assert _should_skip_indexer_init(
        _config(indexer_types=["full", "full", "shared"]),
        "model.layers.2.self_attn",
        skip_topk=True,
    )


def test_mtp_layer_keeps_indexer():
    indexer_types = ["full"] * 80 + ["shared"]
    assert not _should_skip_indexer_init(
        _config(indexer_types=indexer_types),
        "model.layers.80.self_attn",
        skip_topk=True,
    )


@pytest.mark.parametrize("last_rank", [False, True])
@pytest.mark.parametrize("send_topk", [False, True])
def test_forward_compilation_does_not_trigger_buffer_mutation_guard(monkeypatch, last_rank, send_topk):
    # CPU UTs mock the NPU backend, but Dynamo's stream tracking calls the
    # real accelerator API. This test only compiles CPU tensor operations.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=last_rank)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: group)
    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[lambda positions, hidden, residual, scaling: (hidden + 1, hidden)],
        start_layer=0,
        end_layer=1,
        use_sequence_parallel_moe=False,
        aux_hidden_state_layers=(0,),
        send_pp_topk_indices=send_topk,
        topk_indices_buffer=torch.arange(8, dtype=torch.int32).reshape(4, 2),
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1),
        norm=lambda hidden, residual: (hidden + residual, None),
        pack_local_aux_hidden_states=lambda states: {"aux_hidden_states_0": states[0]},
    )
    ids = torch.arange(4)
    compiled_codes = []

    def capture_bytecode(old_code, new_code):
        if old_code is _patched_forward.__code__:
            compiled_codes.append(new_code)

    torch._dynamo.reset()
    handle = torch._dynamo.convert_frame.register_bytecode_hook(capture_bytecode)
    try:
        with torch.inference_mode():
            expected = _patched_forward(model, ids, ids, None)
            actual = torch.compile(_patched_forward, backend="eager", fullgraph=True)(model, ids, ids, None)
        assert compiled_codes
        # vLLM checks co_names, including names retained from traced-out branches.
        assert all("update" not in code.co_names for code in compiled_codes)
        if last_rank:
            torch.testing.assert_close(actual, expected)
        else:
            torch.testing.assert_close(actual.tensors, expected.tensors)
    finally:
        handle.remove()
        torch._dynamo.reset()


@pytest.mark.parametrize("with_topk", [False, True])
@pytest.mark.parametrize("boundaries", [(0, 78), (0, 38, 78), (0, 42, 78), (0, 20, 40, 59, 78)])
@pytest.mark.parametrize("aux_layers", [(0, 2, 20, 39, 58, 75, 78), (2, 22, 38, 58, 74), (0, 78), ()])
def test_aux_relay_matches_unpartitioned_forward(monkeypatch, with_topk, boundaries, aux_layers):
    import vllm.distributed.parallel_state as parallel_state
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    ids = torch.zeros(4, dtype=torch.long)
    expected_topk = torch.arange(8, dtype=torch.int32).reshape(4, 2)

    def layer(positions, hidden, residual, scaling):
        residual = torch.zeros_like(hidden) if residual is None else residual
        return hidden + 1, residual + 1

    def run(split):
        incoming = None
        for start, end in zip(split, split[1:]):
            first, last = start == 0, end == 78
            group = SimpleNamespace(is_first_rank=first, is_last_rank=last, world_size=len(split) - 1)
            monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda group=group: group)
            model = DeepseekV2Model.__new__(DeepseekV2Model)
            torch.nn.Module.__init__(model)
            model.config = SimpleNamespace(hidden_size=2)
            model.hidden_size = 2
            model.start_layer, model.end_layer = start, end
            model.layers = [layer] * 78
            model.use_sequence_parallel_moe = False
            model.send_pp_topk_indices = with_topk
            if with_topk:
                # Receive buffers alias the model's shared indexer buffer.
                model.topk_indices_buffer = (
                    expected_topk.clone()
                    if first
                    else get_pp_transport_tensors(incoming, PPTransportDataType.TOPK_INDICES)[0]
                )
            model.embed_input_ids = lambda ids: torch.zeros(len(ids), 2)
            model.norm = lambda hidden, residual: (hidden + residual, None)
            monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
            monkeypatch.setattr(parallel_state, "get_pp_group", lambda group=group: group)
            DeepseekV2ForCausalLM.set_aux_hidden_state_layers(SimpleNamespace(model=model), aux_layers)
            handler = _aux_handler_fixture(model, last)
            # IDs are boundaries after a target layer. The state at a
            # PP cut belongs to the upstream stage, including boundary38.
            expected_incoming = 0 if first else sum(idx <= start for idx in aux_layers)
            assert model._aux_slot_base_cached == expected_incoming
            assert model._aux_upstream_total_cached == (expected_incoming if last else 0)
            output = patch_deepseek_v2._patched_forward(model, ids if first else None, ids, incoming)
            if not last:
                # Use the actual upstream relay, without creating streams or process groups.
                output = PPHandler.relay_aux_hidden_states(handler, incoming, output)
                expected_keys = {"hidden_states", "residual"} | {
                    f"aux_hidden_states_{idx}" for idx in range(sum(idx <= end for idx in aux_layers))
                }
                if with_topk:
                    expected_keys.add("pp_transport_topk_indices_0")
                    transported = get_pp_transport_tensors(output, PPTransportDataType.TOPK_INDICES)
                    assert len(transported) == 1
                    torch.testing.assert_close(transported[0], expected_topk)
                    assert transported[0].data_ptr() == model.topk_indices_buffer.data_ptr()
                assert set(output.tensors) == expected_keys
            else:
                output = PPHandler.add_upstream_aux_hidden_states(handler, incoming, output)
            incoming = output
        return output

    expected_hidden, expected_aux = run((0, 78))
    actual_hidden, actual_aux = run(boundaries)
    torch.testing.assert_close(actual_hidden, expected_hidden)
    torch.testing.assert_close(actual_hidden, torch.full((4, 2), 156.0))
    assert len(actual_aux) == len(expected_aux) == len(aux_layers)
    for layer_id, actual, expected in zip(aux_layers, actual_aux, expected_aux):
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, torch.full((4, 2), float(2 * layer_id)))


@pytest.mark.parametrize("with_residual", [False, True])
def test_aux_capture_gathers_and_trims_sequence_parallel_states(monkeypatch, with_residual):
    hidden = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    residual = hidden + 10 if with_residual else None
    combined = hidden if residual is None else hidden + residual
    gather = Mock(side_effect=lambda states, dim: torch.cat([states, states + 100], dim=dim))
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", gather)
    captured: list[torch.Tensor] = []
    patch_deepseek_v2._capture_aux_hidden_state(
        SimpleNamespace(aux_hidden_state_layers=(2,)), captured, 2, hidden, residual, torch.arange(3)
    )
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], torch.cat([combined, combined + 100])[:3])
    gather.assert_called_once()
    torch.testing.assert_close(gather.call_args.args[0], combined)
    assert gather.call_args.args[1] == 0


def test_aux_capture_clones_contiguous_hidden_when_residual_is_none():
    hidden = torch.ones((4, 4), dtype=torch.float32)
    assert hidden.is_contiguous()

    captured: list[torch.Tensor] = []
    patch_deepseek_v2._capture_aux_hidden_state(
        SimpleNamespace(aux_hidden_state_layers=(0,)),
        captured,
        0,
        hidden,
        None,
        torch.arange(4),
    )
    hidden.mul_(0.5)

    assert len(captured) == 1
    assert captured[0].data_ptr() != hidden.data_ptr()
    assert captured[0].is_contiguous()
    torch.testing.assert_close(captured[0], torch.ones((4, 4), dtype=torch.float32))


def test_layer0_aux_capture_materializes_transposed_embeds_in_pp_output(monkeypatch):
    group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: group)

    def mutating_layer(positions, hidden_states, residual, scaling):
        hidden_states.mul_(0.5)
        next_residual = torch.zeros_like(hidden_states).contiguous() if residual is None else residual
        return hidden_states.contiguous(), next_residual

    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[mutating_layer],
        start_layer=0,
        end_layer=1,
        hidden_size=4,
        use_sequence_parallel_moe=False,
        aux_hidden_state_layers=(0,),
        send_pp_topk_indices=False,
        topk_indices_buffer=None,
        pack_local_aux_hidden_states=lambda states: {"aux_hidden_states_0": states[0]},
    )
    transposed_embeds = torch.ones((4, 4), dtype=torch.float32).t()
    assert not transposed_embeds.is_contiguous()

    pp_output = _patched_forward(
        model,
        input_ids=None,
        positions=torch.arange(4),
        intermediate_tensors=None,
        inputs_embeds=transposed_embeds,
    )
    aux0 = pp_output["aux_hidden_states_0"]
    assert aux0.data_ptr() != transposed_embeds.data_ptr()
    assert aux0.is_contiguous()
    assert pp_output["hidden_states"].is_contiguous()
    torch.testing.assert_close(aux0, torch.ones((4, 4), dtype=torch.float32))


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="vLLM main tracks the intermediate tensor layout explicitly")
def test_forward_tracks_sequence_parallel_layout_for_a_single_token(monkeypatch):
    group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: group)
    gather = Mock(side_effect=lambda states, dim: torch.cat([states, states], dim=dim))
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", gather)
    chunk = Mock(side_effect=lambda states: states)
    monkeypatch.setattr(patch_deepseek_v2, "sequence_parallel_chunk", chunk)

    def echo(positions, hidden, residual, scaling, *, input_is_sequence_parallel):
        return hidden, residual

    moe_layer = Mock(side_effect=echo, use_sequence_parallel_moe=True)
    dense_layer = Mock(side_effect=echo, use_sequence_parallel_moe=False)
    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[moe_layer, dense_layer],
        start_layer=0,
        end_layer=2,
        hidden_size=2,
        use_sequence_parallel_moe=True,
        aux_hidden_state_layers=(1,),
        send_pp_topk_indices=False,
        collect_remote_aux_hidden_states=lambda intermediate: [],
        pack_local_aux_hidden_states=lambda states: {"aux_hidden_states_0": states[0]},
    )
    hidden, residual = torch.ones((1, 2)), torch.full((1, 2), 2.0)
    incoming = IntermediateTensors({"hidden_states": hidden, "residual": residual})

    outgoing = _patched_forward(model, None, torch.arange(1), incoming)

    assert moe_layer.call_args.kwargs["input_is_sequence_parallel"] is True
    assert dense_layer.call_args.kwargs["input_is_sequence_parallel"] is False
    assert gather.call_count == 2  # Aux capture and the transition to the dense layer.
    assert chunk.call_count == 2  # Hidden and residual for the next PP stage.
    torch.testing.assert_close(outgoing["aux_hidden_states_0"], hidden + residual)
    torch.testing.assert_close(outgoing["hidden_states"], hidden)
    torch.testing.assert_close(outgoing["residual"], residual)


def test_aux_buffer_factory_uses_upstream_slots(monkeypatch):
    factory = object()
    model = SimpleNamespace(layers=[], embed_tokens=torch.nn.Identity(), make_empty_intermediate_tensors=factory)
    monkeypatch.setattr(patch_deepseek_v2, "_original_deepseek_v2_model_init", lambda *args, **kwargs: None)
    wrapped = object()
    wrap_factory = Mock(return_value=wrapped)
    monkeypatch.setattr(patch_deepseek_v2.pp_transport, "make_empty_intermediate_tensors", wrap_factory)
    patch_deepseek_v2._patched_deepseek_v2_model_init(model, vllm_config=SimpleNamespace())
    assert not hasattr(model, "_use_upstream_aux_relay")
    wrap_factory.assert_called_once_with(model, factory, (PPTransportDataType.TOPK_INDICES,))
    assert model.make_empty_intermediate_tensors is wrapped


def test_aux_setter_uses_upstream_layout():
    model = SimpleNamespace(_set_aux_hidden_state_layers=Mock())
    layers = (2, 20, 39, 58, 75)
    DeepseekV2ForCausalLM.set_aux_hidden_state_layers(SimpleNamespace(model=model), layers)
    model._set_aux_hidden_state_layers.assert_called_once_with(layers)


def test_model_init_adds_pp_topk_receive_buffer(monkeypatch):
    topk_indices_buffer = torch.zeros((8, 2), dtype=torch.int32)

    def original_init(model, *, vllm_config, prefix):
        model.embed_tokens = torch.nn.Identity()
        model.layers = [SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=topk_indices_buffer))]
        model.config = _config(
            num_hidden_layers=8,
            indexer_types=["full", "shared", "shared", "shared"] * 2,
        )
        model.start_layer = 2
        model.end_layer = 4
        model.make_empty_intermediate_tensors = lambda batch_size, dtype, device: IntermediateTensors(
            {"hidden_states": torch.zeros((batch_size, 4), dtype=dtype, device=device)}
        )

    monkeypatch.setattr(
        patch_deepseek_v2,
        "_original_deepseek_v2_model_init",
        original_init,
    )
    model = SimpleNamespace()

    _patched_deepseek_v2_model_init(
        model,
        vllm_config=SimpleNamespace(),
        prefix="",
    )
    intermediate_tensors = model.make_empty_intermediate_tensors(
        3,
        torch.bfloat16,
        torch.device("cpu"),
    )

    receive_buffers = get_pp_transport_tensors(
        intermediate_tensors,
        PPTransportDataType.TOPK_INDICES,
    )
    assert len(receive_buffers) == 1
    assert receive_buffers[0].shape == (3, 2)
    assert receive_buffers[0].dtype == torch.int32
    assert receive_buffers[0].data_ptr() == topk_indices_buffer.data_ptr()


def test_pp_forward_propagates_aliased_topk_indices(monkeypatch):
    pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: pp_group)
    topk_indices_buffer = torch.zeros((4, 2), dtype=torch.int32)
    received_topk_indices = topk_indices_buffer[:2]
    received_topk_indices.copy_(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
    model = SimpleNamespace(
        collect_remote_aux_hidden_states=lambda intermediate: [],
        pack_local_aux_hidden_states=lambda states: {},
        receive_pp_topk_indices=True,
        send_pp_topk_indices=True,
        topk_indices_buffer=topk_indices_buffer,
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[lambda positions, hidden_states, residual, scaling: (hidden_states, residual)],
        start_layer=0,
        end_layer=1,
        use_sequence_parallel_moe=False,
        aux_hidden_state_layers=(),
    )
    intermediate_tensors = add_pp_transport_tensors(
        IntermediateTensors(
            {
                "hidden_states": torch.ones((2, 4)),
                "residual": torch.zeros((2, 4)),
            }
        ),
        PPTransportDataType.TOPK_INDICES,
        [received_topk_indices],
    )

    output = _patched_forward(
        model,
        input_ids=None,
        positions=torch.arange(2),
        intermediate_tensors=intermediate_tensors,
    )

    assert isinstance(output, IntermediateTensors)
    torch.testing.assert_close(
        model.topk_indices_buffer[:2],
        received_topk_indices,
    )
    transported = get_pp_transport_tensors(
        output,
        PPTransportDataType.TOPK_INDICES,
    )
    assert len(transported) == 1
    torch.testing.assert_close(transported[0], received_topk_indices)


def _empty_tensor_factory(batch_size, dtype, device):
    return IntermediateTensors({"hidden_states": torch.zeros((batch_size, 4), dtype=dtype, device=device)})


def test_make_empty_intermediate_tensors_aux_only():
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        start_layer=2,
        aux_hidden_state_layers=(1, 2, 5),
    )
    factory = make_empty_intermediate_tensors(model, _empty_tensor_factory)
    result = factory(3, torch.bfloat16, torch.device("cpu"))
    buffers = get_pp_transport_tensors(result, PPTransportDataType.AUX_HIDDEN_STATES)
    assert len(buffers) == 2
    assert all(buffer.shape == (3, 4) for buffer in buffers)


def test_make_empty_intermediate_tensors_indexcache_only(monkeypatch):
    monkeypatch.setattr(pp_transport, "should_reuse_topk", lambda config, layer_idx: layer_idx in {2, 4})
    topk_buffer = torch.zeros((8, 2), dtype=torch.int32)
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=8, use_index_cache=True),
        start_layer=2,
        end_layer=4,
        topk_indices_buffer=topk_buffer,
    )
    transport_data_types = (PPTransportDataType.TOPK_INDICES,)
    configure_pp_topk_transport(model, transport_data_types)
    factory = make_empty_intermediate_tensors(model, _empty_tensor_factory, transport_data_types)
    result = factory(3, torch.bfloat16, torch.device("cpu"))
    assert model.receive_pp_topk_indices and model.send_pp_topk_indices
    buffers = get_pp_transport_tensors(result, PPTransportDataType.TOPK_INDICES)
    assert len(buffers) == 1
    assert buffers[0].data_ptr() == topk_buffer.data_ptr()


@pytest.mark.parametrize("topk_mode", ["indexshare", "indexcache", "indexshare_with_indexcache"])
def test_make_empty_intermediate_tensors_aux_and_topk(monkeypatch, topk_mode):
    topk_buffer = torch.zeros((8, 2), dtype=torch.int32)
    config = SimpleNamespace(num_hidden_layers=8, hidden_size=4)
    if topk_mode == "indexshare":
        config.indexer_types = ["full", "full", "shared", "full", "shared", "full", "full", "full"]
    elif topk_mode == "indexcache":
        config.use_index_cache = True
        monkeypatch.setattr(pp_transport, "should_reuse_topk", lambda config, layer_idx: layer_idx in {2, 4})
    else:
        config.indexer_types = ["full", "shared", "full", "shared", "full", "shared", "full", "shared"]
        config.use_index_cache = True
        config.index_topk_pattern = "FFSFSFSF"
    model = SimpleNamespace(
        config=config,
        start_layer=2,
        end_layer=4,
        aux_hidden_state_layers=(1, 2, 5),
        topk_indices_buffer=topk_buffer,
    )
    transport_data_types = (
        PPTransportDataType.AUX_HIDDEN_STATES,
        PPTransportDataType.TOPK_INDICES,
    )
    configure_pp_topk_transport(model, transport_data_types)
    factory = make_empty_intermediate_tensors(
        model,
        _empty_tensor_factory,
        transport_data_types,
    )
    result = factory(3, torch.bfloat16, torch.device("cpu"))
    assert model.receive_pp_topk_indices and model.send_pp_topk_indices
    aux = get_pp_transport_tensors(result, PPTransportDataType.AUX_HIDDEN_STATES)
    topk = get_pp_transport_tensors(result, PPTransportDataType.TOPK_INDICES)
    assert len(aux) == 2 and len(topk) == 1
    assert topk[0].data_ptr() == topk_buffer.data_ptr()
