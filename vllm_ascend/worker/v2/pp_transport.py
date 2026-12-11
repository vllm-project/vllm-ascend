# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Common Model Runner V2 pipeline-parallel utilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig

    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

_PP_TRANSPORT_PREFIX = "pp_transport"
PP_SEND_MAX_INFLIGHT_BATCHES = 2
PP_RECV_MAX_INFLIGHT_BATCHES = 2


class _PPTransportModel(Protocol):
    config: PretrainedConfig
    start_layer: int
    end_layer: int
    aux_hidden_state_layers: tuple[int, ...]
    topk_indices_buffer: torch.Tensor | None
    receive_pp_topk_indices: bool
    send_pp_topk_indices: bool


@dataclass(frozen=True)
class SpecPPSupport:
    """Capabilities for one speculative decoding method under PP."""

    architectures: frozenset[str] | None = None
    needs_aux_hidden_states: bool = False


_SPEC_PP_SUPPORT_BY_METHOD: Mapping[str, SpecPPSupport] = MappingProxyType(
    {
        "mtp": SpecPPSupport(),
        "eagle3": SpecPPSupport(
            architectures=frozenset(
                {
                    "MiniMaxM3SparseForCausalLM",
                    "MiniMaxM3SparseForConditionalGeneration",
                }
            ),
            needs_aux_hidden_states=True,
        ),
        "dspark": SpecPPSupport(
            architectures=frozenset(
                {
                    "DeepseekV4ForCausalLM",
                    "DeepseekV41ForCausalLM",
                    "GlmMoeDsaForCausalLM",
                    "KimiLinearForCausalLM",
                    "KimiK3ForCausalLM",
                    "KimiK3ForConditionalGeneration",
                    "KimiK31ForConditionalGeneration",
                }
            ),
            needs_aux_hidden_states=True,
        ),
    }
)


def resolve_spec_pp_support(vllm_config: VllmConfig) -> SpecPPSupport | None:
    """Return the registered Spec+PP capabilities for this configuration."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or vllm_config.parallel_config.pipeline_parallel_size <= 1:
        return None

    support = _SPEC_PP_SUPPORT_BY_METHOD.get(speculative_config.method)
    if support is None:
        return None

    model_config = vllm_config.model_config
    if support.architectures is not None and (
        model_config is None or model_config.architecture not in support.architectures
    ):
        return None
    return support


class PPTransportDataType(str, Enum):
    """Data types carried between PP ranks via ``IntermediateTensors``."""

    AUX_HIDDEN_STATES = "aux_hidden_states"
    TOPK_INDICES = "topk_indices"


_PPTransportBufferFactory = Callable[
    [_PPTransportModel, IntermediateTensors, int, torch.dtype, torch.device, bool],
    IntermediateTensors,
]


def configure_pp_topk_transport(
    model: _PPTransportModel,
    data_types: tuple[PPTransportDataType, ...],
) -> None:
    """Initialize model state required by selected PP transports."""
    if PPTransportDataType.TOPK_INDICES not in data_types:
        return

    topk_indices_buffer = model.topk_indices_buffer
    model.receive_pp_topk_indices = topk_indices_buffer is not None and pp_stage_requires_topk_indices(
        model.config, model.start_layer
    )
    model.send_pp_topk_indices = topk_indices_buffer is not None and pp_stage_requires_topk_indices(
        model.config, model.end_layer
    )


def _add_aux_hidden_state_buffers(
    model: _PPTransportModel,
    intermediate_tensors: IntermediateTensors,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    include_start_layer: bool,
) -> IntermediateTensors:
    num_incoming_aux_layers = sum(
        layer_idx < model.start_layer or (include_start_layer and layer_idx == model.start_layer)
        for layer_idx in model.aux_hidden_state_layers
    )
    return add_pp_transport_buffers(
        intermediate_tensors,
        PPTransportDataType.AUX_HIDDEN_STATES,
        num_incoming_aux_layers,
        (batch_size, model.config.hidden_size),
        dtype,
        device,
    )


def _add_topk_indices_buffer(
    model: _PPTransportModel,
    intermediate_tensors: IntermediateTensors,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    include_start_layer: bool,
) -> IntermediateTensors:
    del dtype, device, include_start_layer
    if not model.receive_pp_topk_indices:
        return intermediate_tensors

    topk_indices_buffer = model.topk_indices_buffer
    assert topk_indices_buffer is not None
    if batch_size > topk_indices_buffer.shape[0]:
        raise ValueError(
            "PP Top-K receive buffer exceeds the model buffer capacity: "
            f"requested {batch_size} tokens, capacity {topk_indices_buffer.shape[0]}."
        )
    return add_pp_transport_tensors(
        intermediate_tensors,
        PPTransportDataType.TOPK_INDICES,
        [topk_indices_buffer[:batch_size]],
    )


_PP_TRANSPORT_BUFFER_FACTORIES: Mapping[PPTransportDataType, _PPTransportBufferFactory] = MappingProxyType(
    {
        PPTransportDataType.AUX_HIDDEN_STATES: _add_aux_hidden_state_buffers,
        PPTransportDataType.TOPK_INDICES: _add_topk_indices_buffer,
    }
)


def make_empty_intermediate_tensors(
    model: _PPTransportModel,
    tensor_factory: Callable[[int, torch.dtype, torch.device], IntermediateTensors],
    data_types: tuple[PPTransportDataType, ...] = (PPTransportDataType.AUX_HIDDEN_STATES,),
    *,
    include_start_layer: bool = True,
) -> Callable[[int, torch.dtype, torch.device], IntermediateTensors]:
    """Wrap a model's PP tensor factory with typed receive buffers."""
    if len(set(data_types)) != len(data_types):
        raise ValueError(f"Duplicate PP transport data types: {data_types}.")
    unsupported_data_types = set(data_types) - _PP_TRANSPORT_BUFFER_FACTORIES.keys()
    if unsupported_data_types:
        raise ValueError(f"Unsupported PP transport data types: {unsupported_data_types}.")

    def wrapped_tensor_factory(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        intermediate_tensors = tensor_factory(batch_size, dtype, device)
        for data_type in data_types:
            intermediate_tensors = _PP_TRANSPORT_BUFFER_FACTORIES[data_type](
                model,
                intermediate_tensors,
                batch_size,
                dtype,
                device,
                include_start_layer,
            )
        return intermediate_tensors

    return wrapped_tensor_factory


def _get_transport_key_prefix(data_type: PPTransportDataType) -> str:
    return f"{_PP_TRANSPORT_PREFIX}_{data_type.value}_"


def get_pp_transport_tensors(
    intermediate_tensors: IntermediateTensors | None,
    data_type: PPTransportDataType,
) -> list[torch.Tensor]:
    """Return tensors of one transport type in their original order."""
    if intermediate_tensors is None:
        return []

    key_prefix = _get_transport_key_prefix(data_type)
    indexed_tensors = [
        (int(key.removeprefix(key_prefix)), tensor)
        for key, tensor in intermediate_tensors.tensors.items()
        if key.startswith(key_prefix)
    ]
    indexed_tensors.sort(key=lambda item: item[0])
    return [tensor for _, tensor in indexed_tensors]


def add_pp_transport_tensors(
    intermediate_tensors: IntermediateTensors,
    data_type: PPTransportDataType,
    tensors: Sequence[torch.Tensor],
) -> IntermediateTensors:
    """Add tensors of one transport type to a PP payload."""
    key_prefix = _get_transport_key_prefix(data_type)
    for index, tensor in enumerate(tensors):
        intermediate_tensors.tensors[f"{key_prefix}{index}"] = tensor
    return intermediate_tensors


def add_pp_transport_buffers(
    intermediate_tensors: IntermediateTensors,
    data_type: PPTransportDataType,
    count: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> IntermediateTensors:
    """Add empty receive buffers for one PP transport data type."""
    tensors = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(count)]
    return add_pp_transport_tensors(intermediate_tensors, data_type, tensors)


def pp_stage_requires_topk_indices(config: object, start_layer: int) -> bool:
    """Return whether a PP stage needs Top-K indices from its predecessor."""
    from vllm_ascend.utils import should_reuse_topk

    num_hidden_layers = getattr(config, "num_hidden_layers", 0)
    if start_layer <= 0 or start_layer >= num_hidden_layers:
        return False

    indexer_types = getattr(config, "indexer_types", None)
    uses_shared_indexer = (
        indexer_types is not None
        and start_layer < len(indexer_types)
        and indexer_types[start_layer].lower() == "shared"
    )
    uses_index_cache = bool(getattr(config, "use_index_cache", False)) and should_reuse_topk(config, start_layer)
    return uses_shared_indexer or uses_index_cache


@dataclass(frozen=True)
class PPTransportTensorSpec:
    """A token-major wire buffer; the token count is supplied per forward."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    cache: tuple[str, int | None] | None = None

    def allocate(self, num_tokens: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((num_tokens, *self.shape), dtype=self.dtype, device=device)


def gather_pp_cache_rows(cache: torch.Tensor, slots: torch.Tensor, output: torch.Tensor) -> None:
    """Gather one native cache plane directly into its PP wire buffer."""
    # Load Triton helpers only when a worker actually exports cache rows.
    from vllm.triton_utils import triton

    from vllm_ascend.ops.triton.pcp_kv_cache import _copy_pcp_kv_cache_kernel, _get_pcp_kv_cache_rows
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    if cache.ndim == 3:
        cache = cache.unsqueeze(2)
    assert cache.ndim == 4 and cache.shape[2] == 1
    assert output.shape == (slots.numel(), cache.shape[-1])
    assert output.dtype == cache.dtype
    slots = slots.contiguous()
    if not slots.numel():
        return

    init_device_properties_triton()
    num_cores = get_vectorcore_num()
    block_cols = triton.next_power_of_2(cache.shape[-1])
    rows = _get_pcp_kv_cache_rows(slots.numel(), num_cores, block_cols, cache.element_size(), 1)
    _copy_pcp_kv_cache_kernel[(min(triton.cdiv(slots.numel(), rows), num_cores),)](
        cache,
        cache,  # Unused RoPE pointer: this transfer copies one complete plane.
        slots,
        output,
        slots.numel(),
        cache.shape[1],
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        cache.shape[-1],
        0,
        block_cols,
        rows,
    )


def pp_cache_write_metadata(metadata):
    """PCP queries are local, but replicated cache writes use global slots."""
    global_metadata = getattr(metadata, "global_metadata", None)
    return global_metadata if global_metadata is not None else metadata


def _export_dependencies(
    hidden_states: torch.Tensor,
    cache_rows: list[torch.Tensor],
    state_inputs: list[torch.Tensor],
    state_outputs: list[torch.Tensor],
    transport_name: str,
) -> None:
    # Dummy/profile traces have no metadata. Resolve the actual cache and
    # slots at execution time, so compilation cannot erase the transfer.
    context = get_forward_context()
    if cache_rows and context.attn_metadata is not None:
        context.no_compile_layers[transport_name].copy_cache_rows(context, cache_rows, receive=False)
    n = hidden_states.shape[0]
    for source, output in zip(state_inputs, state_outputs):
        output.copy_(source[:n])


def _import_dependencies(
    hidden_states: torch.Tensor,
    cache_rows: list[torch.Tensor],
    state_inputs: list[torch.Tensor],
    state_outputs: list[torch.Tensor],
    transport_name: str,
) -> None:
    context = get_forward_context()
    if cache_rows and context.attn_metadata is not None:
        context.no_compile_layers[transport_name].copy_cache_rows(context, cache_rows, receive=True)
    n = hidden_states.shape[0]
    for source, output in zip(state_inputs, state_outputs):
        output[:n].copy_(source)


def _dependency_fake(*args, **kwargs) -> None:
    return None


# hidden_states is an explicit producer/consumer ordering edge. Cache writes
# live behind the operator, as attention's own cache updates do. Marking the
# incoming activation as mutated orders downstream attention after import;
# its values are unchanged. Tensor lists carry the exact boundary manifest.
direct_register_custom_op(
    op_name="pp_dependency_export",
    op_func=_export_dependencies,
    mutates_args=["cache_rows", "state_outputs"],
    fake_impl=_dependency_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="pp_dependency_import",
    op_func=_import_dependencies,
    mutates_args=["hidden_states", "state_outputs"],
    fake_impl=_dependency_fake,
    dispatch_key="PrivateUse1",
)


class PPDependencyTransport(torch.nn.Module):
    """PP cache/state copies for model-declared incoming/outgoing manifests.

    The model owns the manifests, cache mirrors and native scatter operation;
    the same object is registered in static_forward_context for the custom ops.
    """

    def copy_cache_rows(self, context, rows: Sequence[torch.Tensor], *, receive: bool) -> None:
        specs = self.incoming_caches if receive else self.outgoing_caches
        for spec, values in zip(specs, rows):
            prefix, plane = spec.cache
            cache = context.no_compile_layers[prefix].kv_cache
            if plane is not None:
                cache = cache[plane]
            metadata = pp_cache_write_metadata(context.attn_metadata[prefix])
            slots = metadata.slot_mapping if receive else metadata.flat_slot_mapping
            values = values.view(-1, values.shape[-1])
            assert slots.shape[0] <= values.shape[0], "PP cache payload cannot hold all cache writes"
            if receive:
                self.scatter_cache_rows(cache, slots, values[: slots.shape[0]])
            else:
                gather_pp_cache_rows(cache, slots, values[: slots.shape[0]])

    def add_receive_buffers(self, intermediate: IntermediateTensors, num_tokens: int, device: torch.device):
        for spec in self.incoming_specs:
            intermediate.tensors[spec.name] = spec.allocate(num_tokens, device)
        return intermediate

    def receive(self, intermediate: IntermediateTensors, num_tokens: int) -> None:
        specs = self.incoming_specs
        if not specs:
            return
        for spec in specs:
            value = intermediate[spec.name]
            if value.shape != (num_tokens, *spec.shape) or value.dtype != spec.dtype:
                raise ValueError(f"Invalid PP dependency tensor {spec.name}: {value.shape}, {value.dtype}")
        torch.ops.vllm.pp_dependency_import(
            intermediate["hidden_states"],
            [intermediate[spec.name] for spec in self.incoming_caches],
            [intermediate[name] for name in self.incoming_states],
            list(self.incoming_states.values()),
            self.name,
        )

    def send(self, intermediate: IntermediateTensors, num_tokens: int):
        specs = self.outgoing_specs
        if not specs:
            return intermediate
        device = intermediate["hidden_states"].device
        payload = {spec.name: spec.allocate(num_tokens, device) for spec in specs}
        torch.ops.vllm.pp_dependency_export(
            intermediate["hidden_states"],
            [payload[spec.name] for spec in self.outgoing_caches],
            list(self.outgoing_states.values()),
            [payload[name] for name in self.outgoing_states],
            self.name,
        )
        intermediate.tensors.update(payload)
        return intermediate


def supports_pp_send_overlap(graph_manager: ModelAclGraphManager | None, model: Any) -> bool:
    """Select eager PP stages eligible for asynchronous output sends.

    Graph replay, microbatch execution, and shared Top-K buffers need separate
    synchronization before output storage is overwritten. The last stage has
    no intermediate outputs to send to a downstream PP stage.
    """
    if graph_manager is None:
        return False

    return (
        not getattr(getattr(model, "model", model), "send_pp_topk_indices", False)
        and not graph_manager.is_last_pp_rank
        and graph_manager.ubatch_runner is None
        and graph_manager.cudagraph_mode == CUDAGraphMode.NONE
    )


class PPSendRuntime:
    """Submit eager PP sends with at most two in-flight batches.

    Call wait_for_slot() before computing the next batch. Completion events
    bound queued sends; the coordinator retains the payload tensors.
    """

    def __init__(self, device: torch.device) -> None:
        self._stream = torch.npu.Stream(device=device)
        self._pending: deque[Any] = deque()

    def wait_for_slot(self) -> None:
        """Leave one slot for the batch about to compute."""
        while self._pending and self._pending[0].query():
            self._pending.popleft()
        if len(self._pending) == PP_SEND_MAX_INFLIGHT_BATCHES:
            self._pending[0].synchronize()
            self._pending.popleft()

    def send(self, tensors: Mapping[str, Any], submit) -> None:
        """Submit a tensor dictionary after its producer.

        Args:
            tensors: Payload retained by the coordinator until transfer completion.
            submit: Tensor-dict send callable returning the metadata handle
                first, followed by device transfer handles.
        """
        self._stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self._stream):
            # Skip CPU metadata; order the completion event after device transfers.
            for work in submit(tensors)[1:]:
                work.wait()
            done = torch.npu.Event()
            done.record(self._stream)
        self._pending.append(done)

    def drain(self) -> None:
        """Wait for all work on the send stream."""
        self._stream.synchronize()
        self._pending.clear()


class _PendingReceive:
    """Hold one batch's receive work until the runner consumes its inputs.

    Expose wait() as the handle used by AsyncIntermediateTensors. The first
    wait establishes transport dependencies, records consumer-stream usage,
    and runs reconstruction callbacks; subsequent waits do nothing.
    The done event tracks compute-stream input reads for receive backpressure.
    """

    def __init__(self, device_module, tensors, handles, postprocess):
        self.device_module = device_module
        self.tensors = tensors
        self.handles = handles
        self.postprocess = postprocess
        self.transport_waited = False
        self.consumed = False
        self.failure = None
        self.done = device_module.Event()

    def wait_transport(self):
        """Wait on transport handles once, without running reconstruction."""
        if self.failure is not None:
            raise RuntimeError("A PP receive previously failed") from self.failure
        if not self.transport_waited:
            try:
                for handle in self.handles:
                    handle.wait()
            except Exception as error:
                self.failure = error
                raise
            self.transport_waited = True

    def wait(self):
        """Make received tensors ready for use on the current compute stream."""
        if self.consumed:
            return
        self.wait_transport()
        try:
            consumer = self.device_module.current_stream()
            for tensor in self.tensors.values():
                if hasattr(tensor, "device") and tensor.device.type == "npu":
                    tensor.record_stream(consumer)
            for callback in self.postprocess:
                callback()
        except Exception as error:
            self.failure = error
            raise
        self.handles = ()
        self.postprocess = ()
        self.consumed = True


class PPRecvRuntime:
    """Submit PP receives on a dedicated stream with at most two live batches.

    Receive storage is allocated from transport metadata. The limit includes
    the active batch and earlier batches still used by device computation.
    Call mark_consumed() after submitting each batch's input reads.
    """

    def __init__(
        self,
        device_module: Any,
        pp_group: Any,
    ):
        self._device_module = device_module
        self._pp = pp_group
        self._comm_stream = device_module.Stream()
        self._pending: deque[Any] = deque()
        self._active: _PendingReceive | None = None

    def receive(self, all_gather_group):
        """Reclaim finished batches and submit this batch's receive.

        The returned handle waits for transport and reconstruction when
        AsyncIntermediateTensors is consumed on the compute stream.
        """
        if self._active is not None:
            raise RuntimeError("Mark the preceding PP input consumed before receiving again")
        while self._pending and self._pending[0].query():
            self._pending.popleft()
        if len(self._pending) == PP_RECV_MAX_INFLIGHT_BATCHES:
            self._pending[0].synchronize()
            self._pending.popleft()
        # Allocation and HCCL submission must not inherit the compute stream tail.
        with self._device_module.stream(self._comm_stream):
            tensors, handles, postprocess = self._pp.irecv_tensor_dict(all_gather_group=all_gather_group)
        assert tensors is not None
        self._active = _PendingReceive(self._device_module, tensors, handles, postprocess)
        return tensors, [self._active], []

    def mark_consumed(self):
        """Track input-read completion without retaining the consumed batch.

        The caller must have waited for the active receive before submitting
        computation. record_stream() protects input storage after references
        are released; completion events bound the number of live batches.
        """
        if self._active is None:
            return
        if not self._active.consumed:
            raise RuntimeError("Wait for the PP receive before marking it consumed")
        self._active.done.record(self._device_module.current_stream())
        self._pending.append(self._active.done)
        self._active = None

    def drain(self):
        """Finish active transport and device work before releasing inputs."""
        if self._active is not None:
            self._active.wait_transport()
        self._device_module.synchronize()
        self._active = None
        self._pending.clear()
