# SPDX-License-Identifier: Apache-2.0

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.models import deepseek_v2 as native_deepseek_v2
from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2ForCausalLM, DeepseekV2Model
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

    def layer(positions, hidden, residual, scaling):
        return (hidden + 1, hidden)

    monkeypatch.setattr(layer, "use_sequence_parallel_moe", False, raising=False)
    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[layer],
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

    monkeypatch.setattr(layer, "use_sequence_parallel_moe", False, raising=False)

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

    def layer(positions, hidden_states, residual, scaling):
        return (hidden_states, residual)

    monkeypatch.setattr(layer, "use_sequence_parallel_moe", False, raising=False)
    model = SimpleNamespace(
        collect_remote_aux_hidden_states=lambda intermediate: [],
        pack_local_aux_hidden_states=lambda states: {},
        receive_pp_topk_indices=True,
        send_pp_topk_indices=True,
        topk_indices_buffer=topk_indices_buffer,
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[layer],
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


class _SimulatedTPCollective:
    """In-process multi-rank TP collective simulator for CPU SP regression tests."""

    def __init__(self, tp_size: int):
        self.tp_size = tp_size
        self.barrier = threading.Barrier(tp_size, timeout=5.0)
        self.rank_local = threading.local()
        self._buf: list[torch.Tensor | None] = [None] * tp_size
        self.all_gather_calls = [0] * tp_size
        self.model_all_gather_calls = [0] * tp_size
        self.layer_all_gather_calls = [0] * tp_size

    def _exchange(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        rank = self.rank_local.rank
        self._buf[rank] = tensor.clone()
        self.barrier.wait()
        vals = [t for t in self._buf if t is not None]
        self.barrier.wait()
        return vals

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        vals = self._exchange(tensor)
        return sum(vals[1:], vals[0]).clone()

    def all_gather(self, tensor: torch.Tensor, dim: int = -1, *, source: str | None = None) -> torch.Tensor:
        rank = self.rank_local.rank
        self.all_gather_calls[rank] += 1
        if source == "model":
            self.model_all_gather_calls[rank] += 1
        elif source == "layer":
            self.layer_all_gather_calls[rank] += 1
        return torch.cat(self._exchange(tensor), dim=dim).clone()

    def reduce_scatter(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        vals = self._exchange(tensor)
        total = sum(vals[1:], vals[0])
        return torch.chunk(total, self.tp_size, dim=dim)[self.rank_local.rank].contiguous().clone()

    def sequence_parallel_chunk(self, tensor: torch.Tensor) -> torch.Tensor:
        pad = (-tensor.shape[0]) % self.tp_size
        if pad > 0:
            tensor = F.pad(tensor, (0, 0, 0, pad))
        return torch.chunk(tensor, self.tp_size, dim=0)[self.rank_local.rank].contiguous()


class _TestRMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("weight", weight.clone())
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is not None:
            hidden_states = residual = hidden_states + residual
        out = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight
        return (out, residual) if residual is not None else out


def _build_sp_test_model(
    layer_is_moe: tuple[bool, ...],
    *,
    enable_sp: bool,
    tp_rank: int,
    tp_size: int,
    all_reduce: Callable[[torch.Tensor], torch.Tensor],
    aux_layers: tuple[int, ...] = (),
    hidden_size: int = 8,
):
    gen = torch.Generator().manual_seed(12345)
    embed_w = torch.randn(32, hidden_size, generator=gen) * 0.5
    norm_w = 1.0 + 0.1 * torch.randn(hidden_size, generator=gen)
    shard = hidden_size // tp_size
    s = slice(tp_rank * shard, (tp_rank + 1) * shard)

    model = DeepseekV2Model.__new__(DeepseekV2Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size, llama_4_scaling=None)
    model.hidden_size = hidden_size
    model.use_sequence_parallel_moe = enable_sp and not vllm_version_is("0.35.0")
    model.start_layer, model.end_layer = 0, len(layer_is_moe)
    model.send_pp_topk_indices, model.topk_indices_buffer = False, None
    model.aux_hidden_state_layers = aux_layers
    model.embed_input_ids = lambda ids: F.embedding(ids, embed_w)
    model.norm = _TestRMSNorm(norm_w)
    model.layers = torch.nn.ModuleList()

    for idx, is_moe in enumerate(layer_is_moe):
        in_norm = 1.0 + 0.1 * torch.randn(hidden_size, generator=gen)
        post_norm = 1.0 + 0.1 * torch.randn(hidden_size, generator=gen)
        w_in = torch.randn(hidden_size, hidden_size, generator=gen) * 0.25
        w_out = torch.randn(hidden_size, hidden_size, generator=gen) * 0.25
        w_mlp_in = torch.randn(hidden_size, hidden_size, generator=gen) * 0.25
        w_mlp_out = torch.randn(hidden_size, hidden_size, generator=gen) * 0.25

        layer = DeepseekV2DecoderLayer.__new__(DeepseekV2DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.layer_idx, layer.hidden_size = idx, hidden_size
        layer.use_mha, layer.routed_scaling_factor = False, 1.0
        layer.use_sequence_parallel_moe = bool(enable_sp and is_moe)
        layer.input_layernorm = _TestRMSNorm(in_norm)
        layer.post_attention_layernorm = _TestRMSNorm(post_norm)

        def attn(pos, h, _scaling=None, w1=w_in[:, s], w2=w_out[s, :], red=not layer.use_sequence_parallel_moe):
            scale = (1.0 + 0.05 * pos.to(h.dtype)).unsqueeze(-1)
            out = (F.silu(h @ w1) * scale) @ w2
            return all_reduce(out) if red else out

        layer.self_attn = attn
        if is_moe:
            layer.mlp = lambda h, already_sequence_parallel=False, w1=w_mlp_in, w2=w_mlp_out: F.silu(h @ w1) @ w2
        else:
            layer.mlp = lambda h, w1=w_mlp_in[:, s], w2=w_mlp_out[s, :]: all_reduce(F.silu(h @ w1) @ w2)
        model.layers.append(layer)
    return model


def _patch_tp_collectives(monkeypatch, tp_sim: _SimulatedTPCollective):
    for module, source in ((patch_deepseek_v2, "model"), (native_deepseek_v2, "layer")):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp_sim.tp_size, raising=False)
        monkeypatch.setattr(
            module,
            "tensor_model_parallel_all_gather",
            lambda t, dim=-1, source=source: tp_sim.all_gather(t, dim=dim, source=source),
            raising=False,
        )
        monkeypatch.setattr(module, "tensor_model_parallel_reduce_scatter", tp_sim.reduce_scatter, raising=False)
        monkeypatch.setattr(module, "sequence_parallel_chunk", tp_sim.sequence_parallel_chunk, raising=False)


@pytest.mark.parametrize("tp_size,num_tokens", [(2, 1), (2, 2), (2, 3), (4, 1), (4, 3)])
def test_sequence_parallel_forward_matches_dense_reference(monkeypatch, tp_size, num_tokens):
    # Real DeepSeek-V3 / GLM-5.3 layout: leading Dense layer(s) followed by SP-MoE layers.
    # The 0.35.0 decoder needs a pre-gather at T=1 because it infers layout from shape.
    assert DeepseekV2DecoderLayer.forward.__module__ == native_deepseek_v2.__name__
    layer_is_moe = (False, True, True, True)
    aux_layers = (0, 2, 4)
    expected_all_gathers = 5
    monkeypatch.setattr(
        patch_deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True)
    )
    input_ids = torch.arange(num_tokens, dtype=torch.long) + 3
    positions = torch.arange(num_tokens, dtype=torch.long) + 7

    def run_all_ranks(sim: _SimulatedTPCollective, *, enable_sp: bool):
        _patch_tp_collectives(monkeypatch, sim)

        def run_rank(rank: int):
            sim.rank_local.rank = rank
            model = _build_sp_test_model(
                layer_is_moe,
                enable_sp=enable_sp,
                tp_rank=rank,
                tp_size=tp_size,
                all_reduce=sim.all_reduce,
                aux_layers=aux_layers,
            )
            with torch.inference_mode():
                return _patched_forward(model, input_ids, positions, None)

        with ThreadPoolExecutor(max_workers=tp_size) as pool:
            return list(pool.map(run_rank, range(tp_size)))

    ref_results = run_all_ranks(_SimulatedTPCollective(tp_size), enable_sp=False)
    sp_sim = _SimulatedTPCollective(tp_size)
    sp_results = run_all_ranks(sp_sim, enable_sp=True)

    assert sp_sim.all_gather_calls == [expected_all_gathers] * tp_size
    if num_tokens == 1 and vllm_version_is("0.35.0"):
        assert sp_sim.model_all_gather_calls == [5] * tp_size
        assert sp_sim.layer_all_gather_calls == [0] * tp_size
    else:
        # The decoder gathers directly when its input layout is unambiguous.
        assert sp_sim.model_all_gather_calls == [3] * tp_size
        assert sp_sim.layer_all_gather_calls == [2] * tp_size
    for rank in range(tp_size):
        assert sp_results[rank][0].is_contiguous()
        torch.testing.assert_close(sp_results[rank][0], ref_results[rank][0], atol=1e-5, rtol=1e-5)
        for sp_a, ref_a in zip(sp_results[rank][1], ref_results[rank][1]):
            torch.testing.assert_close(sp_a, ref_a, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_tokens", [1, 3])
def test_gather_sequence_parallel_states_preserves_hidden_view(monkeypatch, num_tokens):
    hidden = torch.arange((num_tokens + 1) // 2 * 4, dtype=torch.float32).reshape(-1, 4)
    residual = hidden + 100.0
    monkeypatch.setattr(
        patch_deepseek_v2,
        "tensor_model_parallel_all_gather",
        lambda x, dim: torch.cat([x, x + 10.0], dim=dim),
    )
    out_hidden, out_residual = patch_deepseek_v2._gather_sequence_parallel_states(hidden, residual, num_tokens, 4)
    torch.testing.assert_close(out_hidden, torch.cat([hidden, hidden + 10.0])[:num_tokens])
    torch.testing.assert_close(out_residual, torch.cat([residual, residual + 10.0])[:num_tokens])
    assert out_residual.is_contiguous()
    if num_tokens > 1:
        assert not out_hidden.is_contiguous()


@pytest.mark.parametrize("is_sp", [False, True])
def test_aux_capture_explicit_sp_flag_handles_single_token(monkeypatch, is_sp):
    gather = Mock(return_value=torch.tensor([[4.0, 6.0], [0.0, 0.0]]))
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", gather)
    captured: list[torch.Tensor] = []
    patch_deepseek_v2._capture_aux_hidden_state(
        SimpleNamespace(aux_hidden_state_layers=(4,)),
        captured,
        4,
        torch.tensor([[3.0, 4.0]]),
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([10]),
        is_sequence_parallel=is_sp,
    )
    torch.testing.assert_close(captured[0], torch.tensor([[4.0, 6.0]]))
    assert gather.call_count == int(is_sp)


@pytest.mark.parametrize("num_tokens", [1, 3])
def test_forward_compilation_with_sequence_parallel_single_token(monkeypatch, num_tokens):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: pp_group)

    gather_count = 0

    def fake_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        nonlocal gather_count
        gather_count += 1
        return torch.cat([tensor, torch.zeros_like(tensor)], dim=dim)

    for module in (patch_deepseek_v2, native_deepseek_v2):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
        monkeypatch.setattr(module, "tensor_model_parallel_all_gather", fake_all_gather, raising=False)
        monkeypatch.setattr(
            module,
            "tensor_model_parallel_reduce_scatter",
            lambda t, dim=0: torch.chunk(t, 2, dim=dim)[0].contiguous(),
            raising=False,
        )
        monkeypatch.setattr(
            module,
            "sequence_parallel_chunk",
            lambda t: torch.chunk(F.pad(t, (0, 0, 0, (-t.shape[0]) % 2)), 2, dim=0)[0].contiguous(),
            raising=False,
        )

    model = _build_sp_test_model(
        (False, True, True), enable_sp=True, tp_rank=0, tp_size=1, all_reduce=lambda tensor: tensor, aux_layers=(2,)
    )
    ids = torch.arange(num_tokens, dtype=torch.long)
    compiled_codes = []
    torch._dynamo.reset()
    handle = torch._dynamo.convert_frame.register_bytecode_hook(
        lambda old, new: compiled_codes.append(new) if old is _patched_forward.__code__ else None
    )
    try:
        with torch.inference_mode():
            gather_count = 0
            expected = _patched_forward(model, ids, ids, None)
            assert gather_count == 3
            gather_count = 0
            actual = torch.compile(_patched_forward, backend="eager", fullgraph=True)(model, ids, ids, None)
            assert gather_count == 3
        assert compiled_codes and all("update" not in code.co_names for code in compiled_codes)
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1][0], expected[1][0])
    finally:
        handle.remove()
        torch._dynamo.reset()


@pytest.mark.parametrize("num_tokens", [1, 3])
def test_pp_boundary_gathers_sequence_parallel_states_before_send(monkeypatch, num_tokens):
    monkeypatch.setattr(
        patch_deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False)
    )
    gather = Mock(side_effect=lambda x, dim: torch.cat([x, torch.zeros_like(x)], dim=dim))
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", gather)

    class _SPLayer:
        use_sequence_parallel_moe = True

        def __call__(self, positions, hidden_states, residual, scaling):
            shard = hidden_states[: (num_tokens + 1) // 2]
            return shard + 1.0, shard + 2.0

    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        hidden_size=4,
        use_sequence_parallel_moe=False,
        layers=[_SPLayer()],
        start_layer=0,
        end_layer=1,
        aux_hidden_state_layers=(),
        send_pp_topk_indices=False,
        topk_indices_buffer=None,
        embed_input_ids=lambda ids: torch.ones((len(ids), 4)),
        pack_local_aux_hidden_states=lambda states: {},
    )
    out = _patched_forward(model, torch.arange(num_tokens), torch.arange(num_tokens), None)
    assert isinstance(out, IntermediateTensors)
    assert out["hidden_states"].shape == (num_tokens, 4)
    assert out["residual"].shape == (num_tokens, 4)
    assert out["hidden_states"].is_contiguous()
    assert out["residual"].is_contiguous()
    torch.testing.assert_close(out["hidden_states"][0], torch.full((4,), 2.0))
    torch.testing.assert_close(out["residual"][0], torch.full((4,), 3.0))
    gather.assert_called_once()


def _make_distinct_sentinel_all_gather(
    tp_size: int, tp_rank: int, num_tokens: int, *, hidden_val: float = 2.0, residual_val: float = 5.0
):
    calls: list[tuple[int, ...]] = []

    def fake_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        calls.append(tuple(tensor.shape))
        chunks = []
        for rank in range(tp_size):
            if rank == tp_rank:
                chunks.append(tensor)
            elif rank * tensor.shape[0] < num_tokens:
                hidden = torch.full((tensor.shape[0], 4), hidden_val, dtype=tensor.dtype)
                residual = torch.full((tensor.shape[0], 4), residual_val, dtype=tensor.dtype)
                chunks.append(torch.cat([hidden, residual], dim=-1))
            else:
                chunks.append(torch.zeros_like(tensor))
        return torch.cat(chunks, dim=0)

    return fake_all_gather, calls


@pytest.mark.parametrize("tp_size,num_tokens,tp_rank", [(2, 1, 1), (16, 5, 0), (16, 5, 7)])
@pytest.mark.parametrize("is_first_rank", [True, False])
@pytest.mark.parametrize("sharded_pp", [False, True])
def test_pp_boundary_non_zero_tp_rank_and_intermediate_stage(
    monkeypatch, tp_size, num_tokens, tp_rank, is_first_rank, sharded_pp
):
    """Cover non-zero TP rank T=1 send, 2<=T<=TP single-row shard, and middle PP stages."""
    monkeypatch.setattr(
        patch_deepseek_v2,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=is_first_rank, is_last_rank=False),
    )
    fake_gather, calls = _make_distinct_sentinel_all_gather(
        tp_size, tp_rank, num_tokens, hidden_val=2.0, residual_val=5.0
    )
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", fake_gather)

    class _SentinelSPLayer:
        use_sequence_parallel_moe = True

        def __call__(self, positions, hidden_states, residual, scaling, *, input_is_sequence_parallel=None):
            expected = not is_first_rank if sharded_pp else None
            assert input_is_sequence_parallel is expected
            shard = (positions.shape[0] + tp_size - 1) // tp_size
            is_valid = tp_rank * shard < positions.shape[0]
            h_val = 2.0 if is_valid else 0.0
            r_val = 5.0 if is_valid else 0.0
            return torch.full((shard, 4), h_val), torch.full((shard, 4), r_val)

    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        hidden_size=4,
        use_sequence_parallel_moe=sharded_pp,
        layers=[_SentinelSPLayer()],
        start_layer=0,
        end_layer=1,
        aux_hidden_state_layers=(),
        send_pp_topk_indices=False,
        topk_indices_buffer=None,
        embed_input_ids=lambda ids: torch.ones((len(ids), 4)),
        collect_remote_aux_hidden_states=lambda intermediate: [],
        pack_local_aux_hidden_states=lambda states: {},
    )
    positions = torch.arange(num_tokens)
    rows = 1 if sharded_pp else num_tokens
    incoming = (
        None
        if is_first_rank
        else IntermediateTensors({"hidden_states": torch.ones((rows, 4)), "residual": torch.ones((rows, 4))})
    )
    out = _patched_forward(model, positions if is_first_rank else None, positions, incoming)
    assert isinstance(out, IntermediateTensors)
    padded = sharded_pp and tp_rank >= num_tokens
    torch.testing.assert_close(out["hidden_states"], torch.full((rows, 4), 0.0 if padded else 2.0))
    torch.testing.assert_close(out["residual"], torch.full((rows, 4), 0.0 if padded else 5.0))
    assert out["hidden_states"].is_contiguous()
    assert out["residual"].is_contiguous()
    assert len(calls) == (0 if sharded_pp else 1)


@pytest.mark.parametrize("num_tokens,tp_rank", [(1, 1), (5, 0)])
@pytest.mark.parametrize("sharded_pp", [False, True])
def test_last_pp_stage_gathers_distinct_hidden_and_residual_before_norm(monkeypatch, num_tokens, tp_rank, sharded_pp):
    """Ensure final norm receives restored rank-0 hidden and residual on the last PP stage."""
    monkeypatch.setattr(
        patch_deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True)
    )
    fake_gather, calls = _make_distinct_sentinel_all_gather(2, tp_rank, num_tokens, hidden_val=2.0, residual_val=5.0)
    monkeypatch.setattr(patch_deepseek_v2, "tensor_model_parallel_all_gather", fake_gather)

    norm_inputs: list[tuple[tuple[int, ...], tuple[int, ...] | None, float, float | None]] = []

    def spy_norm(hidden_states: torch.Tensor, residual: torch.Tensor | None):
        r_shape = None if residual is None else tuple(residual.shape)
        r_val = None if residual is None else float(residual[0, 0])
        norm_inputs.append((tuple(hidden_states.shape), r_shape, float(hidden_states[0, 0]), r_val))
        return (hidden_states if residual is None else hidden_states + residual), None

    class _SentinelSPLayer:
        use_sequence_parallel_moe = True

        def __call__(self, positions, hidden_states, residual, scaling, *, input_is_sequence_parallel=None):
            assert input_is_sequence_parallel is (True if sharded_pp else None)
            shard = (positions.shape[0] + 1) // 2
            is_valid = tp_rank * shard < positions.shape[0]
            h_val = 2.0 if is_valid else 0.0
            r_val = 5.0 if is_valid else 0.0
            return torch.full((shard, 4), h_val), torch.full((shard, 4), r_val)

    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        hidden_size=4,
        use_sequence_parallel_moe=sharded_pp,
        layers=[_SentinelSPLayer()],
        start_layer=0,
        end_layer=1,
        aux_hidden_state_layers=(),
        send_pp_topk_indices=False,
        topk_indices_buffer=None,
        collect_remote_aux_hidden_states=lambda intermediate: [],
        norm=spy_norm,
    )
    positions = torch.arange(num_tokens)
    rows = (num_tokens + 1) // 2 if sharded_pp else num_tokens
    incoming = IntermediateTensors({"hidden_states": torch.ones((rows, 4)), "residual": torch.ones((rows, 4))})
    out = _patched_forward(model, None, positions, incoming)
    assert norm_inputs == [((num_tokens, 4), (num_tokens, 4), 2.0, 5.0)]
    torch.testing.assert_close(out, torch.full((num_tokens, 4), 7.0))
    assert len(calls) == 1
