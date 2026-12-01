"""kt-kernel shared NZ backend for CPU routed experts.

This adapter reuses ktransformers' pinned buffers, CPUInfer worker pool, and
shared NZ MoE implementation.  Two execution modes are supported:

* **eager** -- the compute stream stages the active rows and publishes a
  sequence to a reusable native channel. CPU and DMA completion are joined
  on-device at their respective consumers.
* **graph** -- a shared communication stream waits for inputs, records D2H,
  and notifies a CPU worker through an ordered D2H sequence flag. An independent
  completion thread waits for CPU computation and records an ExternalEvent.
  The compute stream waits for that event and combines results directly from
  mapped pinned host memory. No CPU result H2D staging copy is submitted.

The mode is chosen per call from whether the current stream is being captured,
so one backend serves a warmup, a capture, and every replay without being told
which is which.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable

import torch


@dataclass(frozen=True, slots=True)
class KtKernelBackendConfig:
    """Immutable construction parameters for one CPU MoE layer."""

    layer_idx: int
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    cpuinfer_threads: int = 32
    threadpool_count: int = 1
    max_num_tokens: int = 1
    numa_nodes: tuple[int, ...] | None = None
    compute_cpus: tuple[tuple[int, ...], ...] = ()
    poll_cpu: int | None = None
    completion_cpu: int | None = None

    def __post_init__(self) -> None:
        if self.threadpool_count != 1:
            raise ValueError("Native MXFP4 currently requires one NUMA pool")
        positive_fields = {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "cpuinfer_threads": self.cpuinfer_threads,
            "threadpool_count": self.threadpool_count,
            "max_num_tokens": self.max_num_tokens,
        }
        if self.layer_idx < 0:
            raise ValueError("layer_idx must be non-negative")
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value}")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        if self.numa_nodes is not None and len(
                self.numa_nodes) != self.threadpool_count:
            raise ValueError(
                "numa_nodes must contain one node per thread pool; "
                f"got nodes={len(self.numa_nodes)}, "
                f"threadpool_count={self.threadpool_count}")


# Batch sizes whose pinned buffers a captured graph has already baked in.
#
# ``KExpertsCPUBuffer`` keeps a strong reference only to buffers registered
# through ``set_capture_batch_sizes``; every other batch size lives in a
# single-slot temp buffer that a later call at a different batch size replaces.
# A captured graph has the pinned *addresses* baked in, so dropping that
# reference would leave replay writing into freed host memory -- a corruption
# that shows up as garbage output, not as an error.  Module-level because the
# cache it protects (``KExpertsCPUBuffer.capture_buffers``) is class-level and
# therefore process-wide.
_GRAPH_PINNED_BATCH_SIZES: set[int] = set()

# The kt-kernel cache is keyed only by token count. Keep the shape contract
# beside the process-wide batch registry so incompatible wrappers cannot
# silently reuse a captured buffer with the wrong shape or dtype.
_GRAPH_BATCH_SIGNATURES: dict[int, tuple[int, int, torch.dtype, str, int | None]] = {}

# One CPU communication stream per process/device, shared by all layer backends.
# Each layer still owns its capture events and task/buffer references.
_CPU_GRAPH_STREAMS: dict[int, Any] = {}
_CPU_GRAPH_STREAMS_LOCK = threading.Lock()


def _shared_cpu_graph_stream(device: torch.device):
    if device.type != "npu":
        raise ValueError("CPU graph communication requires an NPU device")
    device_index = device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    with _CPU_GRAPH_STREAMS_LOCK:
        stream = _CPU_GRAPH_STREAMS.get(device_index)
        if stream is None:
            stream = torch.npu.Stream(device=device_index)
            _CPU_GRAPH_STREAMS[device_index] = stream
        return stream


# Methods the wrapper must expose for the graph path.  Checked when a capture
# first asks for them rather than at construction, so an older kt-kernel build
# keeps working for eager decode.
_GRAPH_REQUIRED_METHODS = (
    "copy_inputs_to_cpu_buffers",
    "set_capture_batch_sizes",
)


def _graph_capture_active() -> bool:
    """Whether this forward is being recorded into an ACL graph.

    vLLM-Ascend sets ``_EXTRA_CTX.capturing`` from this exact stream query
    (``worker/v2/aclgraph_utils.ModelWithContext.forward``), so the two agree
    by construction.  The flag is read first because it is cheaper; the stream
    query is the fallback for a forward that runs while a capture is in
    progress but outside that wrapper -- taking the eager path there would
    submit the CPU MoE at capture time only, so every replay would run the
    layer with no CPU half at all and silently produce a wrong result.
    """
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        if bool(getattr(_EXTRA_CTX, "capturing", False)):
            return True
    except Exception:
        pass
    try:
        import torch_npu  # noqa: F401  -- registers the torch.npu namespace

        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _current_stream(device: torch.device):
    """The stream device work is currently being issued on."""
    if device.type == "npu":
        import torch_npu  # noqa: F401  -- registers the torch.npu namespace

        return torch.npu.current_stream(device)
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    raise TypeError(
        "kt-kernel hybrid execution expects NPU or CUDA input; "
        f"got device={device}")


class _KtKernelGraphExpertTask:
    """Join polled CPU work at the weight and output consumers on the NPU stream."""

    host_mapped_result = True

    def __init__(self, backend: "KtKernelCPUExpertBackend",
                 hidden_states: torch.Tensor, stream, output_ready,
                 result: torch.Tensor, inputs_ready, context,
                 input_published_event=None) -> None:
        self._backend = backend
        self._hidden_states = hidden_states
        self._stream = stream
        # Retain events and buffers for the capture/replay lifetime.
        self._output_ready = output_ready
        self._inputs_ready = inputs_ready
        self._host_context = context
        self._input_published_event = input_published_event
        self._inputs_joined = False
        self._weight_wait_enqueued = False
        self._result: torch.Tensor | None = result
        self._error: BaseException | None = None
        self._finished = False

    def join_input_stream(self):
        if not self._inputs_joined and self._input_published_event is not None:
            # External readiness alone does not join a captured side stream.
            self._stream.wait_event(self._input_published_event)
            self._inputs_joined = True

    def wait_for_weights(self):
        if self._weight_wait_enqueued:
            return
        self.join_input_stream()
        self._host_context.ready.wait(self._stream)
        self._weight_wait_enqueued = True

    def wait(self) -> torch.Tensor:
        if not self._finished:
            try:
                self.join_input_stream()
                # A graph device dependency, not a host-side synchronize.
                # CPU result writes must finish before mapped-host reads.
                # 不是让当前 Python 线程同步等待计算。
                self._output_ready.wait(self._stream)
            except BaseException as exc:
                self._error = exc
                raise
            finally:
                self._finished = True
                self._backend._task_finished(self)
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError(
                "kt-kernel graph task completed without an output tensor")
        return self._result


def _default_wrapper_factory(native_weights, **kwargs: Any) -> Any:
    from kt_kernel.utils.nz_mxfp4 import NZMoEWrapper

    return NZMoEWrapper(native_weights=native_weights, **kwargs)


class KtKernelCPUExpertBackend:
    """Adapt the kt-kernel shared NZ wrapper to vLLM-Ascend.

    The host planner masks CPU routes in pinned storage and publishes the
    updated slot mapping for the NPU expert operator after DMA completes.
    """

    def __init__(
        self,
        config: KtKernelBackendConfig,
        *,
        wrapper_factory: Callable[..., Any] = _default_wrapper_factory,
        native_weights=None,
    ) -> None:
        self.config = config
        self._in_flight: _KtKernelGraphExpertTask | None = None
        self._graph_methods_checked = False
        self._graph_tasks: list[_KtKernelGraphExpertTask] = []
        # Set by ``_submit_graph`` at capture and read by the join half, which
        # has no task object of its own to carry the timestamp.

        if native_weights is None:
            raise RuntimeError("NZ CPU must borrow finalized DMA source owners")
        self._wrapper = wrapper_factory(
            native_weights=native_weights,
            layer_idx=config.layer_idx,
            num_experts=config.num_experts,
            num_experts_per_tok=config.top_k,
            hidden_size=config.hidden_size,
            moe_intermediate_size=config.intermediate_size,
            cpuinfer_threads=config.cpuinfer_threads,
            threadpool_count=config.threadpool_count,
            chunked_prefill_size=config.max_num_tokens,
            numa_nodes=(list(config.numa_nodes)
                        if config.numa_nodes is not None else None),
            compute_cpus=config.compute_cpus,
        )
        self._host_transfer = None
        self._eager_submission = None
        from . import poll_submission

        poll_submission.prepare(self)

    @property
    def max_num_tokens(self) -> int:
        """Capacity of kt-kernel's per-layer pinned token buffers."""
        return self.config.max_num_tokens

    def submit(
        self,
        *,
        layer_idx: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        if layer_idx != self.config.layer_idx:
            raise ValueError(
                f"backend belongs to layer {self.config.layer_idx}, "
                f"got submit for layer {layer_idx}")
        if self._in_flight is not None:
            raise RuntimeError(
                "kt-kernel backend received overlapping work for one layer; "
                "wait for the previous task before reusing its pinned buffers")
        if topk_ids.shape != topk_weights.shape:
            raise ValueError("topk ids and weights must have identical shapes")
        if topk_ids.ndim != 2 or topk_ids.shape[1] != self.config.top_k:
            raise ValueError(
                f"routing must have shape [T, {self.config.top_k}]; "
                f"got {tuple(topk_ids.shape)}")
        num_tokens = hidden_states.reshape(-1,
                                           hidden_states.shape[-1]).shape[0]
        if topk_ids.shape[0] != num_tokens:
            raise ValueError(
                "routing token count must match hidden states; "
                f"routes={topk_ids.shape[0]}, hidden={num_tokens}")
        if num_tokens > self.config.max_num_tokens:
            raise ValueError(
                f"token count {num_tokens} exceeds configured kt-kernel buffer "
                f"capacity {self.config.max_num_tokens}")
        if hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError(
                f"hidden size {hidden_states.shape[-1]} does not match backend "
                f"configuration {self.config.hidden_size}")
        if topk_ids.device != hidden_states.device:
            raise ValueError(
                "topk ids and hidden states must be on the same device; "
                f"ids={topk_ids.device}, hidden={hidden_states.device}")
        if topk_weights.device != hidden_states.device:
            raise ValueError(
                "topk weights and hidden states must be on the same device; "
                f"weights={topk_weights.device}, hidden={hidden_states.device}")
        if topk_ids.dtype not in (torch.int8, torch.int16, torch.int32,
                                  torch.int64):
            raise TypeError(
                "topk ids must use a signed integer dtype; "
                f"got {topk_ids.dtype}")
        if not topk_weights.dtype.is_floating_point:
            raise TypeError(
                "topk weights must use a floating-point dtype; "
                f"got {topk_weights.dtype}")

        if self._host_transfer is None:
            raise RuntimeError("CPU MoE requires an initialized expert transfer planner")
        hidden_states = hidden_states.contiguous()
        if _graph_capture_active():
            return self._submit_graph(hidden_states, topk_ids, topk_weights)

        return self._submit_host_eager(hidden_states, topk_ids, topk_weights)

    def _submit_host_eager(self, hidden_states, topk_ids, topk_weights):
        from .native_submission import EagerSubmission
        from .poll_submission import _WORKER

        stream = _current_stream(hidden_states.device)
        if self._eager_submission is None:
            self._eager_submission = EagerSubmission(_WORKER, self, hidden_states, stream)
        site = self._eager_submission
        result = site.publish(stream, hidden_states, topk_ids, topk_weights)
        task = _KtKernelGraphExpertTask(self, hidden_states, stream, site.output_ready, result, None, site)
        self._in_flight = task
        return task

    def _submit_graph(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> _KtKernelGraphExpertTask:
        """Record this layer's CPU MoE into the graph being captured.

        The device publishes a new input sequence on each replay.
        """
        self._require_graph_methods()
        if not hasattr(self, "_poll_sequence_slots"):
            raise RuntimeError("Graph CPU MoE requires the shared NZ native dispatcher")
        self._pin_graph_batch_size(hidden_states)

        import torch_npu

        # 主流计算 NPU 专家；通信流 D2H 后只提交 CPU 工作。
        # CPU completion signals readiness for direct mapped-host combine.
        # 此处捕获图；序号轮询在每次 replay 时通知 CPU。
        stream = _current_stream(hidden_states.device)
        cpu_stream = _shared_cpu_graph_stream(hidden_states.device)
        inputs_ready = torch.npu.Event()
        output_ready = torch_npu.npu.ExternalEvent()
        if not output_ready.npu_event:
            raise RuntimeError("CPU completion requires value-based ExternalEvent support")
        context = self._host_transfer.context()
        input_published_event = torch.npu.Event()
        # 输入及路由就绪后记录事件，通信流等此事件才开始拷贝。
        # with 切换后续设备操作的入队流，本身不会新建 Python 线程。
        stream.record_event(inputs_ready)
        with torch.npu.stream(cpu_stream):
            # Fork after routing/input production; compute stream can proceed
            # to the independent weight-ready boundary without waiting for CPU results.
            cpu_stream.wait_event(inputs_ready)
            output_ready.reset(cpu_stream)
            context.stage(cpu_stream)
            # D2H：把 hidden states、专家 ID 和权重拷到 CPU 缓冲区。
            self._wrapper.copy_inputs_to_cpu_buffers(hidden_states, topk_ids,
                                                     topk_weights)
            from . import poll_submission
            # Sequence publication follows EVERY input/mapping copy. The CPU
            # planner masks pinned routes and queues DMA before compute submit;
            # neither the input producer nor submit worker waits for that DMA.
            result = poll_submission.record_submission(
                self, hidden_states, output_ready, context)
            # Join the captured submission branch for graph validity. CPU
            # completion only signals readiness; the compute-stream combine
            # kernel reads the mapped host result directly.
            cpu_stream.record_event(input_published_event)
        task = _KtKernelGraphExpertTask(
            self, hidden_states, stream, output_ready, result, inputs_ready, context,
            input_published_event=input_published_event)
        self._in_flight = task
        self._graph_tasks.append(task)
        return task

    def _pin_graph_batch_size(self, hidden_states: torch.Tensor) -> None:
        """Register this batch size so its pinned buffers are never freed.

        Must run *before* the D2H, because registration only makes
        ``KExpertsCPUBuffer.get_buffer`` store the tuple it hands out -- the
        buffer the D2H writes into has to be the one that gets cached.
        """
        batch_size = int(
            hidden_states.view(-1, hidden_states.shape[-1]).shape[0])
        device_index = (hidden_states.device.index
                         if hidden_states.device.type != "cpu" else None)
        signature = (int(hidden_states.shape[-1]), self.config.top_k,
                     hidden_states.dtype, hidden_states.device.type,
                     device_index)
        previous = _GRAPH_BATCH_SIGNATURES.get(batch_size)
        if previous is not None and previous != signature:
            raise RuntimeError(
                "incompatible graph-captured CPU MoE buffer for token batch "
                f"{batch_size}: existing={previous}, requested={signature}")
        _GRAPH_PINNED_BATCH_SIZES.add(batch_size)
        _GRAPH_BATCH_SIGNATURES[batch_size] = signature
        # Reapply on every capture in case the process-wide cache was cleared.
        self._wrapper.set_capture_batch_sizes(sorted(_GRAPH_PINNED_BATCH_SIZES))
        # Warmup may already have allocated this size as the temporary buffer.
        # get_buffer() returns that allocation before checking capture_bs, so
        # registration alone does not retain it. Keep the exact D2H/H2D storage
        # alive across later captures and make callbacks retrieve the same tuple.
        from kt_kernel.experts_base import KExpertsCPUBuffer

        if (KExpertsCPUBuffer.temp_bs == batch_size
                and batch_size not in KExpertsCPUBuffer.capture_buffers):
            KExpertsCPUBuffer.capture_buffers[batch_size] = KExpertsCPUBuffer.temp_buffer

    def _require_graph_methods(self) -> None:
        """Fail loudly if this kt-kernel build cannot support graph capture."""
        if self._graph_methods_checked:
            return
        missing = [
            name for name in _GRAPH_REQUIRED_METHODS
            if not callable(getattr(self._wrapper, name, None))
        ]
        if missing:
            raise TypeError(
                "kt-kernel wrapper cannot run the CPU MoE inside a graph; "
                "missing methods: " + ", ".join(missing)
                + ". Rebuild kt-kernel with pinned-buffer graph support, "
                "or run this configuration with --enforce-eager.")
        self._graph_methods_checked = True

    def _task_finished(
            self, task: "_KtKernelGraphExpertTask") -> None:
        if self._in_flight is task:
            self._in_flight = None


__all__ = ["KtKernelBackendConfig", "KtKernelCPUExpertBackend"]
