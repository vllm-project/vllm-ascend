"""Register pinned tasks once; native poll/compute/completion never enter Python."""

import atexit
import logging
import platform
import threading

import torch
import torch_npu

_LOG = logging.getLogger(__name__)


class NativePollWorker:
    def __init__(self, device, poll_cpu, completion_cpu):
        from _vllm_ascend_lrc import NativeCpuDispatcher
        from kt_kernel import kt_kernel_ext

        api = kt_kernel_ext.native_dispatch_api()
        self.device = device
        self._arm_host = platform.machine() == "aarch64"
        self.stream = torch_npu.npu.SyncLaunchStream(device=device)
        self.weight_stream = torch_npu.npu.SyncLaunchStream(device=device)
        self.engine = NativeCpuDispatcher(
            api, int(self.stream.npu_stream), int(self.weight_stream.npu_stream), poll_cpu, completion_cpu
        )
        self._dma_layers = {}
        self._dma_stream = None
        self.channels = []
        self._closed = False
        self._close_lock = threading.Lock()
        atexit.register(self.close)
        _LOG.info("MoE native dispatch: C++ expert planning, DMA and CPU computation")

    def _register_dma_layer(self, transfer):
        if not transfer.log2phy.is_contiguous():
            raise ValueError("Native DMA requires a contiguous device slot mapping")
        plan = transfer.plan
        if plan is None:
            raise RuntimeError("Native DMA requires prepared physical expert buffers")
        if self._dma_stream is None:
            self.engine.configure_dma(transfer.native_dma_cpu, int(transfer.stream.npu_stream))
            self._dma_stream = transfer.stream
        elif int(self._dma_stream.npu_stream) != int(transfer.stream.npu_stream):
            raise RuntimeError("A native dispatcher must use one shared weight DMA stream")
        key = transfer.layer_idx
        cached = self._dma_layers.get(key)
        if cached is None:
            index = self.engine.add_dma_layer(*plan.native_dma_table())
            # Keep Python owners until the C++ queue and DMA stream are drained.
            # Registration is cold; the native consumer stores only raw bytes.
            self._dma_layers[key] = (index, plan)
        else:
            index, previous = cached
            if previous is not plan:
                raise RuntimeError("Close native DMA before replacing expert buffers")
        return index

    def register(self, backend, hidden, ready, hostflag, context):
        from kt_kernel.experts_base import KExpertsCPUBuffer

        if context is None or context.transfer.native_planner is None:
            raise RuntimeError("Native dispatch requires a registered native host admission context")
        wrapper = backend._wrapper
        flat = hidden.view(-1, hidden.shape[-1])
        inputs, ids, _, weights, outputs, batches, _ = KExpertsCPUBuffer.get_buffer(flat, backend.config.top_k)
        slot = wrapper.layer_idx % KExpertsCPUBuffer.buffer_depth
        result = outputs[slot]
        if self._arm_host:
            from .mapped_combine import arm_graph_result

            result = arm_graph_result(self.device, result.shape, slot)
        self.register_cpu_buffers(
            backend, context, ready, hostflag, inputs[slot], ids[slot], weights[slot], result, batches[slot]
        )
        return result

    def register_cpu_buffers(
        self, backend, context, ready, hostflag, inputs, ids, weights, result, batch, *, variable_batch=False
    ):
        from kt_kernel import kt_kernel_ext

        wrapper = backend._wrapper
        if weights.dtype != torch.float32 or not ids.is_contiguous() or not context.mapping.is_contiguous():
            raise ValueError("Native dispatch requires contiguous IDs/mapping and float32 route weights")
        task = wrapper.moe.forward_task(
            batch.data_ptr(),
            ids.size(-1),
            ids.data_ptr(),
            weights.data_ptr(),
            inputs.data_ptr(),
            result.data_ptr(),
            False,
        )
        # Owners remain alive until graphs have retired and native threads joined.
        dma_layer = self._register_dma_layer(context.transfer)
        plan = self._dma_layers[context.transfer.layer_idx][1]
        sources, _, _, _, _ = plan.native_dma_table()
        fields = {field[3]: source for field, source in zip(plan.fields, sources)}
        expected = [fields[name] for name in ("w13", "w2", "w13_weight_scale", "w2_weight_scale")]
        if wrapper.moe.weight_pointers() != expected:
            raise RuntimeError("NZ CPU and native DMA must read the exact same source bytes")
        index = len(self.channels)
        row_count = (batch.data_ptr(),) if variable_batch else ()
        native = self.engine.add(
            hostflag.data_ptr(),
            kt_kernel_ext.native_cpu_handle(wrapper.cpu_infer),
            task,
            ids.data_ptr(),
            weights.data_ptr(),
            context.mapping.data_ptr(),
            int(ready.npu_event),
            int(context.ready.npu_event),
            ids.size(0),
            ids.size(1),
            backend.config.layer_idx,
            ids.element_size(),
            context.mapping.element_size(),
            context.transfer.native_planner,
            *row_count,
        )
        self.channels.append((backend, ready, hostflag, context, task, inputs, ids, weights, result, batch))
        if native != index:
            raise RuntimeError("Native task registration mismatch")
        self.engine.bind_dma_channel(
            index,
            dma_layer,
            context.transfer.log2phy.data_ptr(),
            context.mapping.numel() * context.mapping.element_size(),
        )
        context.native_channel = index

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            torch.npu.synchronize(self.device)
            self.engine.close()
            self.channels.clear()
            self._dma_layers.clear()
            _LOG.info("CPU MoE native dispatcher retired: submitted=%d completed=%d", *self.engine.stats())
            self._closed = True
            atexit.unregister(self.close)


class EagerSubmission:
    """One reusable native channel per layer. Only active rows cross the bus."""

    def __init__(self, worker, backend, hidden, stream):
        from .ready_event import NativeReadyEvent

        self.transfer = backend._host_transfer
        self.stream = stream
        self.ready = NativeReadyEvent()
        self.output_ready = NativeReadyEvent()
        self.device_flag = torch.zeros(1, dtype=torch.int32, device=hidden.device)
        self.device_rows = torch.empty_like(self.device_flag)
        self.host_flag = torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True)
        self.rows = torch.empty_like(self.host_flag, pin_memory=True)
        self.mapping = torch.empty_like(self.transfer.log2phy, device="cpu", pin_memory=True)
        shape = (backend.max_num_tokens, backend.config.hidden_size)
        routes = (backend.max_num_tokens, backend.config.top_k)
        self.inputs = torch.empty(shape, dtype=torch.bfloat16, device="cpu", pin_memory=True)
        self.ids = torch.empty(routes, dtype=torch.int64, device="cpu", pin_memory=True)
        self.weights = torch.empty(routes, dtype=torch.float32, device="cpu", pin_memory=True)
        if worker._arm_host:
            from .mapped_combine import arm_graph_result

            # Non-negative slots belong to kt-kernel's graph buffer ring.
            self.result = arm_graph_result(worker.device, shape, -1 - len(worker.channels))
        else:
            self.result = torch.empty_like(self.inputs, pin_memory=True)
        worker.register_cpu_buffers(
            backend,
            self,
            self.output_ready,
            self.host_flag,
            self.inputs,
            self.ids,
            self.weights,
            self.result,
            self.rows,
            variable_batch=True,
        )

    def publish(self, stream, hidden, ids, weights):
        # Earlier consumers (including mapped combine) precede the next reset
        # on the same stream. Carry that dependency over a compute-stream change.
        if stream != self.stream:
            stream.wait_stream(self.stream)
            self.stream = stream
        count = ids.size(0)
        self.ready.reset(stream)
        self.output_ready.reset(stream)
        self.mapping.copy_(self.transfer.log2phy, non_blocking=True)
        self.inputs[:count].copy_(hidden.reshape(count, self.inputs.size(1)).to(self.inputs.dtype), non_blocking=True)
        self.ids[:count].copy_(ids.to(self.ids.dtype), non_blocking=True)
        self.weights[:count].copy_(weights.to(self.weights.dtype), non_blocking=True)
        self.rows.copy_(self.device_rows.fill_(count), non_blocking=True)
        self.device_flag.add_(1)
        self.host_flag.copy_(self.device_flag, non_blocking=True)
        return self.result[:count]
