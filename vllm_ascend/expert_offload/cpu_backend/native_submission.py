"""Register pinned tasks once; native poll/compute/completion never enter Python."""

import atexit
import json
import logging
import os
import platform
import threading
import time
from pathlib import Path

import torch
import torch_npu


_LOG = logging.getLogger(__name__)


class NativePollWorker:
    def __init__(self, device, poll_cpu=None, completion_cpu=None):
        from _vllm_ascend_lrc import NativeCpuDispatcher

        from kt_kernel import kt_kernel_ext

        api = kt_kernel_ext.native_dispatch_api()
        self.device = device
        self._arm_host = platform.machine() == "aarch64"
        self.stream = torch_npu.npu.SyncLaunchStream(device=device)
        self.weight_stream = torch_npu.npu.SyncLaunchStream(device=device)
        self.engine = NativeCpuDispatcher(
            api, int(self.stream.npu_stream), int(self.weight_stream.npu_stream),
            poll_cpu if poll_cpu is not None else int(os.environ.get("KT_MOE_POLL_CPU", "6")),
            completion_cpu if completion_cpu is not None else int(os.environ.get("KT_MOE_COMPLETION_CPU", "7")))
        self._dma_layers = {}
        self._dma_stream = None
        self._dma_capture_directory = None
        self._dma_clock = None
        self.channels = []
        self._closed = False
        self._close_lock = threading.Lock()
        atexit.register(self.close)
        _LOG.info("MoE native dispatch: C++ expert planning, DMA and CPU computation")

    def _register_dma_layer(self, transfer):
        if not transfer.layer.log2phy.is_contiguous():
            raise ValueError("Native DMA requires a contiguous device slot mapping")
        manager = transfer.manager
        plan = getattr(manager, "_prepared_expert_h2d", {}).get(transfer.layer_idx)
        if plan is None:
            raise RuntimeError("Native DMA requires prepared physical expert buffers")
        if self._dma_stream is None:
            self.engine.configure_dma(transfer.native_dma_cpu, int(manager._expert_dma_stream.npu_stream))
            self._dma_stream = manager._expert_dma_stream
        elif int(self._dma_stream.npu_stream) != int(manager._expert_dma_stream.npu_stream):
            raise RuntimeError("A native dispatcher must use one shared weight DMA stream")
        key = (id(manager), transfer.layer_idx)
        cached = self._dma_layers.get(key)
        if cached is None:
            index = self.engine.add_dma_layer(*plan.native_dma_table())
            # Keep Python owners until the C++ queue and DMA stream are drained.
            # Registration is cold; the native consumer stores only raw bytes.
            plan.native_dma_live = True
            self._dma_layers[key] = (index, plan)
            manager._native_dma_worker = self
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
        self.register_cpu_buffers(backend, context, ready, hostflag, inputs[slot], ids[slot],
                                  weights[slot], result, batches[slot])
        return result

    def register_cpu_buffers(self, backend, context, ready, hostflag, inputs, ids, weights, result, batch,
                             *, variable_batch=False):
        from kt_kernel import kt_kernel_ext

        wrapper = backend._wrapper
        if weights.dtype != torch.float32 or not ids.is_contiguous() or not context.mapping.is_contiguous():
            raise ValueError("Native dispatch requires contiguous IDs/mapping and float32 route weights")
        task = wrapper.moe.forward_task(batch.data_ptr(), ids.size(-1), ids.data_ptr(), weights.data_ptr(),
                                        inputs.data_ptr(), result.data_ptr(), False)
        # Owners remain alive until graphs have retired and native threads joined.
        dma_layer = self._register_dma_layer(context.transfer)
        manager = context.transfer.manager
        plan = self._dma_layers[(id(manager), context.transfer.layer_idx)][1]
        sources, _, _, _, _ = plan.native_dma_table()
        fields = {field[3]: source for field, source in zip(plan.fields, sources)}
        expected = [fields[name] for name in ("w13", "w2", "w13_weight_scale", "w2_weight_scale")]
        if wrapper.moe.weight_pointers() != expected:
            raise RuntimeError("NZ CPU and native DMA must read the exact same source bytes")
        index = len(self.channels)
        row_count = (batch.data_ptr(),) if variable_batch else ()
        native = self.engine.add(
            hostflag.data_ptr(), kt_kernel_ext.native_cpu_handle(wrapper.cpu_infer), task,
            ids.data_ptr(), weights.data_ptr(), context.mapping.data_ptr(),
            int(ready.npu_event), int(context.ready.npu_event), ids.size(0), ids.size(1), backend.config.layer_idx,
            ids.element_size(), context.mapping.element_size(), context.transfer.native_planner, *row_count)
        self.channels.append((backend, ready, hostflag, context, task, inputs, ids, weights, result, batch))
        if native != index:
            raise RuntimeError("Native task registration mismatch")
        self.engine.bind_dma_channel(index, dma_layer, context.transfer.layer.log2phy.data_ptr(),
                                     context.mapping.numel() * context.mapping.element_size())
        context.native_channel = index

    def register_prefetch(self, site, cap):
        dma_layer = self._register_dma_layer(site.transfer)
        index = len(self.channels)
        self.channels.append((None, None, site.ready, site.host_flag, site, None))
        register = self.engine.add_prefetch_after if site.dependency is not None else self.engine.add_prefetch
        dependency = (site.dependency,) if site.dependency is not None else ()
        if getattr(site, "demand_generation", None) is not None:
            register = self.engine.add_prefetch_for_generation
            dependency = (site.dependency, site.demand_generation.data_ptr())
        native = register(
            site.host_flag.data_ptr(), site.ids.data_ptr(), site.weights.data_ptr(), site.mapping.data_ptr(),
            int(site.ready.npu_event), site.ids.shape[0], site.ids.shape[1], site.transfer.layer_idx,
            site.ids.element_size(), site.mapping.element_size(), cap, site.transfer.native_planner, *dependency)
        if native != index:
            raise RuntimeError("Native prefetch registration mismatch")
        self.engine.bind_dma_channel(index, dma_layer, site.transfer.layer.log2phy.data_ptr(),
                                     site.mapping.numel() * site.mapping.element_size())
        return native

    def set_dma_capture(self, enabled, directory):
        if enabled:
            if not directory:
                raise ValueError("Native DMA capture requires an output directory")
            self._dma_capture_directory = Path(directory)
            self._dma_clock = {"reference_mono_ns": time.monotonic_ns(), "wall_ns": time.time_ns()}
        self.engine.set_dma_capture(enabled)
        if not enabled and self._dma_capture_directory is not None:
            records = self.engine.dma_timings()
            self._dma_capture_directory.mkdir(parents=True, exist_ok=True)
            path = self._dma_capture_directory / f"cpu_native_dma_submit_{os.getpid()}.jsonl"
            with path.open("a") as output:
                for record in records:
                    record["event"] = "cpu_moe.native_dma_submit" if "channel" in record else "cpu_moe.native_dma_flush"
                    record["pid"] = os.getpid()
                    record.update(self._dma_clock)
                    output.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._dma_capture_directory = None
            self._dma_clock = None

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            torch.npu.synchronize(self.device)
            self.engine.close()
            for _, plan in self._dma_layers.values():
                plan.native_dma_live = False
            _LOG.info("CPU MoE native dispatcher retired: submitted=%d completed=%d", *self.engine.stats())
            self._closed = True
            atexit.unregister(self.close)


class EagerSubmission:
    """One reusable native channel per layer. Only active rows cross the bus."""

    def __init__(self, worker, backend, hidden, stream):
        from ..native_prefetch import NativePrefetchReadyEvent

        self.transfer = backend._host_transfer
        self.stream = stream
        self.ready = NativePrefetchReadyEvent()
        self.output_ready = NativePrefetchReadyEvent()
        self.device_flag = torch.zeros(1, dtype=torch.int32, device=hidden.device)
        self.device_rows = torch.empty_like(self.device_flag)
        self.host_flag = torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True)
        self.rows = torch.empty_like(self.host_flag, pin_memory=True)
        self.mapping = torch.empty_like(self.transfer.layer.log2phy, device="cpu", pin_memory=True)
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
        worker.register_cpu_buffers(backend, self, self.output_ready, self.host_flag, self.inputs,
                                     self.ids, self.weights, self.result, self.rows, variable_batch=True)

    def publish(self, stream, hidden, ids, weights):
        # Earlier consumers (including mapped combine) precede the next reset
        # on the same stream. Carry that dependency over a compute-stream change.
        if stream != self.stream:
            stream.wait_stream(self.stream)
            self.stream = stream
        count = ids.size(0)
        self.ready.reset(stream)
        self.output_ready.reset(stream)
        self.mapping.copy_(self.transfer.layer.log2phy, non_blocking=True)
        self.inputs[:count].copy_(hidden.reshape(count, self.inputs.size(1)).to(self.inputs.dtype), non_blocking=True)
        self.ids[:count].copy_(ids.to(self.ids.dtype), non_blocking=True)
        self.weights[:count].copy_(weights.to(self.weights.dtype), non_blocking=True)
        self.rows.copy_(self.device_rows.fill_(count), non_blocking=True)
        self.device_flag.add_(1)
        self.host_flag.copy_(self.device_flag, non_blocking=True)
        return self.result[:count]
