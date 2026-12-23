# SPDX-License-Identifier: Apache-2.0
"""Fixed EP placement. FullExpertPool schedules the two shared VMM suffixes."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

import torch
from vllm.config import get_current_vllm_config

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.models.host_offload import _ACTIVE_HOST_OFFLOAD_OWNERS, register_host_offload_owner
from vllm_ascend.quantization.quant_type import QuantType

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_manager import HostExpertStore, MXFPExpertAdapter
from .expert_offload_utils import ExpertWeightView
from .expert_weight_transfer import TorchExpertTransfer, submit_acl
from .vmm import VMMExpertStorage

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


class StaticLayerBinding:
    """Fixed EP mapping. Only local experts [S, E) have host addresses."""

    def __init__(self, policy, index):
        self.static_policy = policy
        self.moe_instance_id = index
        self.manager = None
        self._staging_params = {}
        self.weights: tuple[dict, ...] = ()
        self.plans: list = []

    def _check_loading(self):
        if self.moe_instance_id not in self.static_policy._staging_modules:
            raise RuntimeError("static expert weights cannot be reloaded in place")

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
        policy.configure(self)
        # The native loader maps global ids itself. Redirect a suffix expert
        # through the global id whose local row is (local_id - S).
        local_ids = [int(layer._map_global_expert_id_to_local_expert_id(i)) for i in range(global_num_experts)]
        inverse = {local: i for i, local in enumerate(local_ids) if local >= 0}
        if set(inverse) != set(range(num_experts)):
            raise ValueError("incomplete local expert map for static staging")

        def load(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs):
            self._check_loading()
            if policy.memfabric is not None and policy._reuse is None:
                policy.bind_staging()
            local = local_ids[expert_id] if 0 <= expert_id < len(local_ids) else -1
            if local >= self.num_static:
                param = self._staging_params[id(param)]
                expert_id = inverse[local - self.num_static]
            return weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs)

        staging = torch.nn.Module()
        # W4A4 uses moe_config.swiglu_limit to select the same fused layout on both sides.
        staging.moe_config = moe_config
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
        self._check_loading()
        if policy.memfabric is not None and policy._reuse is None:
            raise RuntimeError("memfabric staging was never bound before checkpoint loading")
        staging = policy._staging_modules.pop(index)
        self._staging_params.clear()
        adapter = MXFPExpertAdapter(layer, layer.quant_method.quant_method)
        self.host_store = HostExpertStore(layer, WEIGHT_NAMES[self.quant_type])
        for key, value in adapter.metadata.items():
            setattr(staging, key, value)
        prepare = self.native.process_weights_after_loading
        if policy.mega_mode:
            if not use_cann_megamoe(get_current_vllm_config()):
                raise ValueError("static CANN MegaMoE is unavailable for this EP configuration")
            adapter.quant_scheme.use_expert_weight_list = True
            prepare = adapter.prepare_mega_weights
        prepare(layer)
        for param in staging.parameters():
            param.data = param.data.npu(non_blocking=False)
        prepare(staging)
        if self.quant_type == QuantType.W4A8 and any(
            getattr(staging, key, None) is not None for key in ("w13_scale_bias", "w2_scale_bias")
        ):
            self.host_store.names += ("w13_scale_bias", "w2_scale_bias")
        # Finish the NZ casts before copying back into the original host allocations.
        torch.npu.current_stream().synchronize()
        resident = self.host_store.prepare_suffix(
            layer,
            staging,
            self.num_static,
            reuse=policy._reuse.pop(index) if policy._reuse is not None else None,
            scratch=policy._verify_scratch,
        )
        del staging
        self.device = next(iter(resident.values())).device
        if policy.storage is None:
            policy.storage = VMMExpertStorage(self.device)
        self.weights = policy.storage.bind(layer, resident, self.num_experts)

    @property
    def pool(self):
        if self.manager is None:
            raise RuntimeError("static expert pool is unavailable")
        return self.manager.full_pool

    def prepare(self, layer, topk_ids, topk_weights):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

        # Batch prefetch runs before the forward context exists. Check even on a hit.
        if _EXTRA_CTX.capturing or torch.npu.is_current_stream_capturing():
            raise RuntimeError("static expert offload requires eager execution")
        fused = _EXTRA_CTX.moe_comm_type == MoECommType.FUSED_MC2
        if fused != self.static_policy.mega_mode or (fused and not _EXTRA_CTX.use_mega_moe):
            raise RuntimeError("MoE communication method does not match the static weight layout")

        pool = self.pool
        tensors, _ = pool.load_layer(self)
        slot = pool.owners.index(self)
        torch.npu.current_stream(self.device).wait_event(self.static_policy.slot_states[slot].copy_done)
        if self.static_policy.mega_mode:
            # CANN takes a singleton sequence containing the full expert-major tensor.
            tensors = {**tensors, **{name + "_list": [value] for name, value in tensors.items()}}
        view = ExpertWeightView(layer, tensors, preserve_expert_map=True)
        return view, topk_ids, topk_weights, _EXTRA_CTX.moe_comm_method


class StaticExpertPolicy:
    """Model-local staging and stream dependencies for FullExpertPool."""

    def __init__(self, ascend_config):
        self.options = ascend_config.expert_offload_config
        self.mega_mode = bool(ascend_config.enable_fused_mc2)
        self.bindings: list[StaticLayerBinding] = []
        self.storage: VMMExpertStorage | None = None
        self._staging_modules = {}
        self._verify_scratch = None
        self._reuse = None
        self.num_rotating = None
        self.memfabric = None
        if self.options.host_allocator == "memfabric":
            from .memfabric import MemfabricPool

            self.memfabric = MemfabricPool(self.options.memfabric_pool_size_gb)
        self.slot_states = []
        self.acl_submit = submit_acl

    @classmethod
    def for_current_load(cls, ascend_config) -> StaticExpertPolicy:
        """Share one policy across layers in the V2 runner's host-offload scope."""
        owners = _ACTIVE_HOST_OFFLOAD_OWNERS.get()
        if owners is None:
            raise RuntimeError("static expert offload requires the V2 model loading context")
        for owner in owners:
            if isinstance(owner, cls):
                return owner
        policy = cls(ascend_config)
        register_host_offload_owner(policy)
        return policy

    @contextmanager
    def resident_rows(self, layer):
        # RoutedExperts resolves the method between EP map setup and create_weights.
        resolve = layer._get_quant_method

        def select(*args, **kwargs):
            moe_config = layer.moe_config
            count = moe_config.num_local_experts
            validate_expert_offload_layer(self.options, count, moe_config.experts_per_token)
            if moe_config.has_bias or getattr(moe_config, "deepgemm_mega_moe", False):
                raise ValueError("static expert offload requires unbiased GMM or CANN MegaMoE")
            stack.callback(setattr, moe_config, "num_local_experts", count)
            moe_config.num_local_experts = self.options.num_device_experts
            return resolve(*args, **kwargs)

        with ExitStack() as stack:
            layer._get_quant_method = select
            # nn.Module.__delattr__ needs the registries created by super().__init__.
            stack.callback(vars(layer).pop, "_get_quant_method", None)
            yield

    def bind_layer(self):
        binding = StaticLayerBinding(self, len(self.bindings))
        self.bindings.append(binding)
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
        if pool.bindings != self.bindings:
            raise ValueError("missing or duplicate expert layer in the static pool")
        self.slot_states = [_SlotState() for _ in pool.owners]
        for binding in self.bindings:
            host = tuple((i, i) for i in range(binding.num_static, binding.num_experts))
            for weights in binding.weights:
                plan = TorchExpertTransfer._copy_parameters(binding.host_store, weights, host, None, ())
                if self.memfabric is not None:
                    plan = self.memfabric.prepare(
                        plan, binding.device, sparse=self.options.transfer_backend == "memfabric"
                    )
                binding.plans.append(plan)
        # Fence initial NZ casts and sparse-copy descriptors.
        for state in self.slot_states:
            state.slot_free.record()

    def submit(self, binding, slot, stream):
        state = self.slot_states[slot]
        upload = stream if stream is not None else torch.npu.current_stream(binding.device)
        try:
            with torch.npu.stream(upload):
                upload.wait_event(state.slot_free)
                if self.options.transfer_backend == "memfabric":
                    if self.memfabric is None:
                        raise RuntimeError("memfabric transfer requires an initialized pool")
                    self.memfabric.submit(binding.plans[slot], binding.device)
                else:
                    self.acl_submit(binding.plans[slot], upload)
                state.copy_done.record(upload)
        except BaseException:
            upload.synchronize()
            raise

    def close_host_offload(self) -> None:
        self._staging_modules.clear()
        self._verify_scratch = None
        self._reuse = None
        for binding in self.bindings:
            binding._staging_params.clear()
            binding.plans.clear()
            binding.weights = ()
            if hasattr(binding, "host_store"):
                binding.host_store.prepared.clear()
        self.bindings.clear()
        self.slot_states.clear()
        if self.storage is not None:
            self.storage.close()
        if self.memfabric is not None:
            self.memfabric.close()
