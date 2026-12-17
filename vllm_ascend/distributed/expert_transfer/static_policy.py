# SPDX-License-Identifier: Apache-2.0
"""Fixed EP placement. FullExpertPool owns scheduling and device buffers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch

from vllm_ascend.quantization.quant_type import QuantType

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_manager import HostExpertStore, MXFPExpertAdapter
from .expert_offload_utils import ExpertWeightView
from .expert_weight_transfer import (
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MEMCPY_HOST_TO_DEVICE,
    TorchExpertTransfer,
    submit_acl,
)

VERIFY_CHUNK_BYTES = 16 << 20
WEIGHT_NAMES = {
    QuantType.NONE: ("w13_weight", "w2_weight"),
    QuantType.W4A4MXFP: MXFPExpertAdapter.tensor_names,
    QuantType.W4A8MXFP: MXFPExpertAdapter.tensor_names,
    QuantType.W4A8: MXFPExpertAdapter.tensor_names,
    QuantType.W8A8: ("w13_weight", "w2_weight", "w13_weight_scale_fp32", "w2_weight_scale"),
}


@dataclass
class _SlotState:
    copy_done: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())
    slot_free: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())
    d2d_done: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())


class StaticLayerBinding:
    """Fixed EP mapping. Only local experts [S, E) have host addresses."""

    def __init__(self, policy, index):
        self.static_policy = policy
        self.moe_instance_id = index
        self.manager = None
        self._staging_params = {}

    def create_staging(self, layer, native):
        policy = self.static_policy
        moe_config = layer.moe_config
        self.native = native
        self.quant_type = layer.quant_method.quant_method.quant_type
        if self.quant_type not in WEIGHT_NAMES:
            raise ValueError(f"unsupported static offload quantization: {self.quant_type}")
        if policy.mega_mode and self.quant_type != QuantType.W4A8MXFP:
            raise ValueError("static CANN MegaMoE requires W4A8 MXFP weights")
        num_experts = moe_config.num_local_experts
        global_num_experts = moe_config.num_experts
        weight_loader = layer.weight_loader
        self.layer_name = layer.layer_name
        self.num_experts = num_experts
        self.num_static = policy.options.num_device_experts
        self.num_rotating = num_experts - self.num_static
        self.slot_to_expert = tuple(range(self.num_static))
        policy.configure(self)
        # The native loader maps global ids itself. Redirect a suffix expert
        # through the global id whose local row is (local_id - S).
        local_ids = [int(layer._map_global_expert_id_to_local_expert_id(i)) for i in range(global_num_experts)]
        inverse = {local: i for i, local in enumerate(local_ids) if local >= 0}
        if set(inverse) != set(range(num_experts)):
            raise ValueError("incomplete local expert map for static staging")

        def load(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs):
            if policy.memfabric is not None and policy._reuse is None:
                policy.bind_staging()
            local = local_ids[expert_id] if 0 <= expert_id < len(local_ids) else -1
            if local >= self.num_static:
                param = self._staging_params[id(param)]
                expert_id = inverse[local - self.num_static]
            return weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs)

        staging = torch.nn.Module()
        layer._stacked_moe_weights = staging._stacked_moe_weights = policy.mega_mode
        with torch.device("cpu"):
            native.create_weights(
                layer=staging,
                num_experts=self.num_rotating,
                hidden_size=layer.hidden_size,
                unpadded_hidden_size=moe_config.hidden_dim_unpadded,
                intermediate_size_per_partition=moe_config.intermediate_size_per_partition,
                params_dtype=layer.params_dtype,
                weight_loader=load,
                global_num_experts=global_num_experts,
            )
        layer.weight_loader = load
        for name, param in staging.named_parameters(recurse=False):
            prefix = getattr(layer, name)
            if prefix.shape[0] != self.num_static:
                raise ValueError(f"invalid resident expert count for {name}")
            prefix.weight_loader = load
            self._staging_params[id(prefix)] = param
        policy._staging_modules[self.moe_instance_id] = staging

    def initialize_storage(self, layer):
        policy = self.static_policy
        index = self.moe_instance_id
        if index not in policy._staging_modules:
            raise RuntimeError("static expert weights cannot be reloaded in place")
        if policy.memfabric is not None and policy._reuse is None:
            raise RuntimeError("memfabric staging was never bound before checkpoint loading")
        staging = policy._staging_modules.pop(index)
        self._staging_params.clear()
        self.adapter = MXFPExpertAdapter(layer, layer.quant_method.quant_method)
        self.host_store = HostExpertStore(layer, WEIGHT_NAMES[self.quant_type])
        self.host_store.remember_layout(staging.named_parameters())
        for key, value in self.adapter.metadata.items():
            setattr(staging, key, value)
        self.native.process_weights_after_loading(layer)
        if policy.mega_mode and not self.native.quant_method.use_expert_weight_list:
            raise ValueError("static CANN MegaMoE is unavailable for this EP configuration")
        for param in staging.parameters():
            param.data = param.data.npu(non_blocking=False)
        self.native.process_weights_after_loading(staging)
        if self.quant_type == QuantType.W4A8 and any(
            getattr(staging, key, None) is not None for key in ("w13_scale_bias", "w2_scale_bias")
        ):
            self.host_store.names += ("w13_scale_bias", "w2_scale_bias")
        # Finish the NZ casts before copying back into the original host allocations.
        torch.npu.current_stream().synchronize()
        self.resident = self.host_store.prepare_suffix(
            layer,
            staging,
            self.num_static,
            allocate=policy.allocate,
            reuse=policy._reuse.pop(index) if policy._reuse is not None else None,
            scratch=policy._verify_scratch,
        )
        self.device = next(iter(self.resident.values())).device

    @property
    def pool(self):
        if self.manager is None:
            raise RuntimeError("static expert pool is unavailable")
        return self.manager.full_pool

    def prefetch(self):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

        if _EXTRA_CTX.capturing or torch.npu.is_current_stream_capturing():
            raise RuntimeError("static expert offload requires eager execution")
        fused = _EXTRA_CTX.moe_comm_type == MoECommType.FUSED_MC2
        if fused != self.static_policy.mega_mode or (fused and not _EXTRA_CTX.use_mega_moe):
            raise RuntimeError("MoE communication method does not match the static weight layout")
        self.pool.load_layer(self)

    def prepare(self, layer, topk_ids, topk_weights):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        pool = self.pool
        slot = self.moe_instance_id % len(pool.buffers)
        if pool.owners[slot] is not self:
            self.prefetch()
        torch.npu.current_stream(self.device).wait_event(self.static_policy.slot_states[slot].copy_done)
        tensors = pool.buffers[slot]
        if self.static_policy.mega_mode:
            # CANN takes a singleton sequence containing the full expert-major tensor.
            tensors = {**tensors, **{name + "_list": [value] for name, value in tensors.items()}}
        view = ExpertWeightView(layer, tensors, preserve_expert_map=True)
        return view, topk_ids, topk_weights, _EXTRA_CTX.moe_comm_method

    def release(self):
        states = self.static_policy.slot_states
        states[self.moe_instance_id % len(states)].slot_free.record()


class StaticExpertPolicy:
    """Model-local staging and stream dependencies for FullExpertPool."""

    def __init__(self, ascend_config):
        self.options = ascend_config.expert_offload_config
        self.mega_mode = bool(ascend_config.enable_fused_mc2)
        self._registered = 0
        self._staging_modules = {}
        self._verify_scratch = None
        self._reuse = None
        self.num_rotating = None
        self.memfabric = None
        self.allocate = None
        if self.options.host_allocator == "memfabric":
            from .memfabric import MemfabricPool

            self.memfabric = MemfabricPool(self.options.memfabric_pool_size_gb)
            self.allocate = self.memfabric.allocate
        elif self.options.host_allocator == "linux_hugetlb_2m":
            from .hugetlb_host import allocate_buffer

            nodes = self.options.host_numa_nodes
            index = torch.npu.current_device()
            if nodes is None or not 0 <= index < len(nodes):
                raise ValueError(f"missing host_numa_nodes entry for logical NPU {index}")
            self.allocate = partial(allocate_buffer, node=nodes[index])
        elif self.options.host_allocator == "va0":
            from .va0_pinned import empty_registered

            self.allocate = empty_registered
        self.pool = None
        self.d2d_stream = None
        self.plans = {}
        self.slot_states = []
        self.acl_submit = submit_acl

    @contextmanager
    def resident_rows(self, moe_config):
        # RoutedExperts gets its EP map and logical count from ExpertMapManager.
        # Its first create_weights call takes the row count from this layer's config.
        count = moe_config.num_local_experts
        validate_expert_offload_layer(self.options, count, moe_config.experts_per_token)
        if moe_config.has_bias or getattr(moe_config, "deepgemm_mega_moe", False):
            raise ValueError("static expert offload requires unbiased GMM or CANN MegaMoE")
        try:
            moe_config.num_local_experts = self.options.num_device_experts
            yield
        finally:
            moe_config.num_local_experts = count

    def bind_layer(self):
        binding = StaticLayerBinding(self, self._registered)
        self._registered += 1
        return binding

    def configure(self, binding):
        if self._reuse is not None:
            raise RuntimeError("cannot register a new expert layer after memfabric staging is bound")
        if self.num_rotating is not None and self.num_rotating != binding.num_rotating:
            raise ValueError("static expert offload requires identical local expert counts")
        self.num_rotating = binding.num_rotating
        if self.memfabric is not None and binding.quant_type != QuantType.W4A8MXFP:
            raise ValueError("memfabric direct staging requires W4A8 MXFP weights")
        if self.options.verify_split and self.memfabric is None and self._verify_scratch is None:
            self._verify_scratch = torch.empty(VERIFY_CHUNK_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)

    def bind_staging(self):
        if self.memfabric is not None and self._reuse is None:
            if self.options.verify_split:
                self._verify_scratch = self.memfabric.allocate(VERIFY_CHUNK_BYTES)
            self._reuse = self.memfabric.bind_staging(self._staging_modules, self.num_rotating)

    def initialize_pool(self, pool):
        self._verify_scratch = None
        if len(pool.bindings) != self._registered or any(
            binding.moe_instance_id != i for i, binding in enumerate(pool.bindings)
        ):
            raise ValueError("missing or duplicate expert layer in the static pool")
        self.pool = pool
        self.slot_states = [_SlotState() for _ in pool.buffers]
        if pool.load_stream is not None:
            self.d2d_stream = torch.npu.Stream(device=pool.bindings[0].device)
        for binding in pool.bindings:
            slot = binding.moe_instance_id % len(pool.buffers)
            host, resident = pool.expert_loads(binding)
            records = TorchExpertTransfer._copy_parameters(
                binding.host_store, pool.buffers[slot], host, binding.resident, resident
            )
            h2d = [row for row in records if row[3] == ACL_MEMCPY_HOST_TO_DEVICE]
            d2d = [row for row in records if row[3] == ACL_MEMCPY_DEVICE_TO_DEVICE]
            if self.memfabric is not None:
                h2d = self.memfabric.prepare(h2d, binding.device, sparse=self.options.transfer_backend == "memfabric")
            self.plans[binding.moe_instance_id] = (h2d, d2d)
        # Fence slot allocation, initial NZ casts and sparse-copy descriptors.
        for state in self.slot_states:
            state.slot_free.record()

    def submit(self, binding, slot_idx, stream):
        state = self.slot_states[slot_idx]
        h2d, d2d = self.plans[binding.moe_instance_id]
        upload = stream if stream is not None else torch.npu.current_stream(binding.device)
        gather = self.d2d_stream if self.d2d_stream is not None else upload
        try:
            with torch.npu.stream(upload):
                upload.wait_event(state.slot_free)
                if self.options.transfer_backend == "memfabric":
                    if self.memfabric is None:
                        raise RuntimeError("memfabric transfer requires an initialized pool")
                    self.memfabric.submit(h2d, binding.device)
                else:
                    self.acl_submit(h2d, upload)
            if d2d:
                with torch.npu.stream(gather):
                    if gather is not upload:
                        gather.wait_event(state.slot_free)
                    self.acl_submit(d2d, gather)
                    if gather is not upload:
                        state.d2d_done.record(gather)
                if gather is not upload:
                    upload.wait_event(state.d2d_done)
            state.copy_done.record(upload)
        except BaseException:
            # Both streams can have accepted part of this plan. The pool
            # invalidates the old owner before entering this method.
            try:
                upload.synchronize()
            finally:
                if gather is not upload:
                    gather.synchronize()
            raise

    def drain(self):
        try:
            if self.pool is not None and self.pool.load_stream is not None:
                self.pool.load_stream.synchronize()
        finally:
            if self.d2d_stream is not None:
                self.d2d_stream.synchronize()

    def close(self):
        self.plans.clear()
        self._staging_modules.clear()
        self._verify_scratch = None
        self._reuse = None
        if self.pool is not None:
            for binding in self.pool.bindings:
                binding.host_store.prepared.clear()
        if self.memfabric is not None:
            self.memfabric.close()
        self.slot_states.clear()
        self.pool = None
