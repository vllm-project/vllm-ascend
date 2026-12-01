"""Pinned demand and prefetch channels sharing the native dispatcher's monitor.

Each capture site owns its input, mapping, sequence and completion event.
Only actual demand routes update LRC; speculative work reads target history.
"""

import torch
import torch_npu

_MAX_SITES = 64


_NATIVE_WAIT_OPS = None


def _load_native_wait():
    global _NATIVE_WAIT_OPS
    if _NATIVE_WAIT_OPS is None:
        import importlib
        import importlib.util
        import sys
        import sysconfig
        from pathlib import Path
        try:
            _NATIVE_WAIT_OPS = importlib.import_module("_vllm_ascend_prefetch_wait")
        except ModuleNotFoundError as error:
            if error.name != "_vllm_ascend_prefetch_wait":
                raise
            import _vllm_ascend_lrc
            path = Path(_vllm_ascend_lrc.__file__).with_name(
                "_vllm_ascend_prefetch_wait" + sysconfig.get_config_var("EXT_SUFFIX"))
            if not path.is_file():
                raise ImportError("Build native prefetch wait with: cd csrc/lrc_policy && "
                                  "python setup_npu_wait.py build_ext --inplace") from error
            spec = importlib.util.spec_from_file_location("_vllm_ascend_prefetch_wait", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[spec.name] = module
            _NATIVE_WAIT_OPS = module
    return _NATIVE_WAIT_OPS


class NativePrefetchReadyEvent:
    """Owned device flag using one native protocol for reset, signal and wait."""

    def __init__(self):
        self._ops = _load_native_wait()
        self._flag = torch.zeros(32, dtype=torch.uint8, device="npu")

    @property
    def npu_event(self):
        return self._flag.data_ptr()

    def _write(self, value, stream):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.write_value(self.npu_event, value, stream.stream_id, stream.device_index, stream.device_type)

    def reset(self, stream=None):
        self._write(0, stream)

    def record(self, stream=None):
        self._write(1, stream)

    def wait(self, stream=None):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.wait_value(int(self.npu_event), stream.stream_id, stream.device_index, stream.device_type)


class NativeRouteState:
    def __init__(self, transfer):
        self.transfer = transfer
        self.device_flags = torch.zeros((_MAX_SITES, 16), dtype=torch.int32, device=transfer.layer.log2phy.device)
        self.host_flags = torch.zeros((_MAX_SITES, 16), dtype=torch.int32, pin_memory=True)
        self.flags = [(self.device_flags[i, :1], self.host_flags[i, :1]) for i in range(_MAX_SITES)]
        self.sites = []
        self.eager = {}

    def stage(self, predicted, capturing, dependency=None):
        # npugraph_ex can capture outside the Python context wrapper. Each
        # real capture site must own its event even when that flag is false.
        capturing = capturing or torch.npu.is_current_stream_capturing()
        weights, ids = predicted
        key = (tuple(ids.shape), dependency)
        site = None if capturing else self.eager.get(key)
        if site is None:
            if len(self.sites) >= _MAX_SITES:
                raise RuntimeError("Native MoE capture-site limit reached")
            site = NativeRouteSite(self.transfer, ids.shape, self.flags[len(self.sites)])
            site.dependency = dependency
            self.sites.append(site)
            if not capturing:
                self.eager[key] = site
        stream = torch_npu.npu.current_stream()
        site.ready.reset(stream)
        site.ids.copy_(ids.to(torch.int32), non_blocking=True)
        if weights is None:
            site.weights.fill_(1.0)
        else:
            site.weights.copy_(weights.to(torch.float32), non_blocking=True)
        site.mapping.copy_(self.transfer.layer.log2phy, non_blocking=True)
        return site


class NativeRouteSite:
    def __init__(self, transfer, shape, flags):
        self.transfer = transfer
        self.ids = torch.empty(shape, dtype=torch.int32, pin_memory=True)
        self.weights = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        self.mapping = torch.empty(tuple(transfer.layer.log2phy.shape), dtype=transfer.layer.log2phy.dtype,
                                   pin_memory=True)
        self.ready = NativePrefetchReadyEvent()
        if not self.ready.npu_event:
            raise RuntimeError("Native MoE requires value-based readiness support")
        self.device_flag, self.host_flag = flags
        self.native_channel = None
        self.dependency = None
        self.demand_generation = None

    def publish(self):
        # Reset and route/mapping D2H are already queued on this stream.
        self.device_flag.add_(1)
        self.host_flag.copy_(self.device_flag, non_blocking=True)

    def dispatch_prefetch(self, manager):
        worker = getattr(manager, "_native_dma_worker", None)
        if worker is None and manager._host_hybrid_enabled:
            from .cpu_backend import poll_submission

            worker = poll_submission._WORKER
        if worker is None:
            raise RuntimeError("Native prefetch requires an initialized DMA dispatcher")
        if self.native_channel is None:
            self.native_channel = worker.register_prefetch(self, manager.prefetch_topk)
        self.publish()
        with manager._prefetch_state_lock:
            manager._prefetch_layer_npu_event[self.transfer.layer_idx] = self.ready


def native_prefetch_state(layer):
    executor = getattr(layer, "_hybrid_expert_executor", None)
    transfer = getattr(getattr(executor, "backend", None), "_host_transfer", None)
    return getattr(transfer, "native_prefetch", None)


def stage_native_prefetch(manager, next_idx, predicted, capturing):
    layer = manager.moe_layers[next_idx]
    state = native_prefetch_state(layer)
    if state is None:
        return None
    context = getattr(manager, "_prefetch_demand_context", None)
    site = state.stage(predicted, capturing, getattr(context, "native_channel", None))
    if getattr(context, "device_flag", None) is not None:
        # A demand may have skipped prediction. Snapshot its device sequence
        # before publishing this site's independent, contiguous notification.
        if site.demand_generation is None:
            site.demand_generation = torch.empty_like(site.host_flag, pin_memory=True)
        site.demand_generation.copy_(context.device_flag, non_blocking=True)
    return site


def prefetch_after_demand(manager, layer, hidden_states, demand):
    previous = getattr(manager, "_prefetch_demand_context", None)
    manager._prefetch_demand_context = demand
    try:
        manager.trigger_next_layer_prefetch(layer, hidden_states)
    finally:
        manager._prefetch_demand_context = previous
