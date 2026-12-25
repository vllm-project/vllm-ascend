# SPDX-License-Identifier: Apache-2.0
"""Fixed EP placement. FullExpertPool schedules the two shared VMM suffixes."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import torch
from vllm.config import get_current_vllm_config

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.models.host_offload import _ACTIVE_HOST_OFFLOAD_OWNERS, register_host_offload_owner
from vllm_ascend.quantization.quant_type import QuantType

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_manager import FullExpertPool, HostExpertStore, MXFPExpertAdapter
from .expert_offload_method import ExpertOffloadMoEMethod
from .expert_offload_utils import ExpertWeightView
from .expert_weight_transfer import TorchExpertTransfer, submit_acl
from .memfabric import MemfabricPool
from .vmm import VMMExpertStorage

VERIFY_CHUNK_BYTES = 16 << 20
WEIGHT_NAMES = {
    QuantType.NONE: ("w13_weight", "w2_weight"),
    QuantType.W4A4MXFP: MXFPExpertAdapter.tensor_names,
    QuantType.W4A8MXFP: MXFPExpertAdapter.tensor_names,
    QuantType.W4A8: MXFPExpertAdapter.tensor_names,
    QuantType.W8A8: ("w13_weight", "w2_weight", "w13_weight_scale_fp32", "w2_weight_scale"),
}


class StaticLayerBinding:
    """Fixed EP mapping. Only local experts [S, E) have host addresses."""

    def __init__(self, policy, layer, native):
        self.static_policy = policy
        self.pool: FullExpertPool
        self.moe_instance_id = len(policy.bindings)
        policy.bindings.append(self)
        self.weights: tuple[dict, ...] = ()
        self.plans: list = []
        moe_config = layer.moe_config
        self.native = native
        self.quant_type = layer.quant_method.quant_method.quant_type
        if self.quant_type not in WEIGHT_NAMES:
            raise ValueError(f"unsupported static offload quantization: {self.quant_type}")
        if (policy.mega_mode or policy.memfabric) and self.quant_type != QuantType.W4A8MXFP:
            raise ValueError("CANN MegaMoE and memfabric require W4A8 MXFP weights")
        weight_loader = layer.weight_loader
        self.layer_name = layer.layer_name
        self.num_experts = moe_config.num_local_experts
        self.num_static = policy.options.num_device_experts
        self.num_rotating = self.num_experts - self.num_static
        policy.num_rotating = self.num_rotating
        if policy._reuse is not None:
            raise RuntimeError("cannot register a layer after memfabric staging is bound")
        # The native loader remaps global ids, so redirect through the global id of row (local - S).
        local_ids = [int(layer._map_global_expert_id_to_local_expert_id(i)) for i in range(moe_config.num_experts)]
        inverse = {local: i for i, local in enumerate(local_ids) if local >= 0}
        names: dict[int, str] = {}

        def load(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs):
            if self.moe_instance_id not in policy._staging_modules:
                raise RuntimeError("static expert weights cannot be reloaded in place")
            if policy.memfabric and policy._reuse is None:
                policy.bind_staging()
            local = local_ids[expert_id] if 0 <= expert_id < len(local_ids) else -1
            if local >= self.num_static:
                param = getattr(policy._staging_modules[self.moe_instance_id], names[id(param)])
                expert_id = inverse[local - self.num_static]
            return weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **attrs)

        staging = torch.nn.Module()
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
                global_num_experts=moe_config.num_experts,
            )
        layer.weight_loader = load
        for name, _ in staging.named_parameters(recurse=False):
            prefix = getattr(layer, name)
            prefix.weight_loader = load
            names[id(prefix)] = name
        policy._staging_modules[self.moe_instance_id] = staging

    @staticmethod
    def prepare_mega_weights(layer):
        """Keep the expert axis intact for VMM. CANN consumes one packed NZ tensor per role."""
        from vllm_ascend.quantization.nz import fp4_packed_nz

        down = layer.w2_weight_scale
        if down.shape[-1] % 2:
            down.data = torch.nn.functional.pad(down.data, (0, 1))
        for scale in (layer.w13_weight_scale, down):
            scale.data = scale.data.reshape(*scale.shape[:-1], -1, 2)
        for weight in (layer.w13_weight, layer.w2_weight):
            weight.data = fp4_packed_nz().cast(weight.data)

    def initialize_storage(self, layer):
        policy = self.static_policy
        index = self.moe_instance_id
        staging = policy._staging_modules.pop(index)
        if policy.memfabric and policy._reuse is None:
            raise RuntimeError("memfabric staging must be bound before loading the checkpoint")
        self.host_store = HostExpertStore(layer, WEIGHT_NAMES[self.quant_type])
        for key in ("activation", "activation_situ_beta", "activation_situ_linear_beta"):
            if hasattr(layer, key):
                setattr(staging, key, getattr(layer, key))
        prepare = self.native.process_weights_after_loading
        if policy.mega_mode:
            if not use_cann_megamoe(get_current_vllm_config()):
                raise ValueError("static CANN MegaMoE is unavailable for this EP configuration")
            layer.quant_method.quant_method.use_expert_weight_list = True
            prepare = self.prepare_mega_weights
        prepare(layer)
        for param in staging.parameters():
            param.data = param.data.npu()
        prepare(staging)
        if self.quant_type == QuantType.W4A8 and getattr(staging, "w13_scale_bias", None) is not None:
            self.host_store.names += ("w13_scale_bias", "w2_scale_bias")
        torch.npu.current_stream().synchronize()  # Finish NZ conversions before D2H.
        reuse = policy._reuse.pop(index) if policy.memfabric else None
        resident = self.host_store.prepare_suffix(
            layer, staging, self.num_static, reuse=reuse, scratch=policy._verify_scratch
        )
        del staging
        self.device = next(iter(resident.values())).device
        policy.storage = policy.storage or VMMExpertStorage(self.device)
        self.weights = policy.storage.bind(layer, resident, self.num_experts)

    def prepare(self, layer, topk_ids, topk_weights):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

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
            tensors = {**tensors, **{name + "_list": [value] for name, value in tensors.items()}}
        view = ExpertWeightView(layer, tensors)
        view.ascend_expert_map = getattr(layer, "ascend_expert_map", None)
        return view, topk_ids, topk_weights, _EXTRA_CTX.moe_comm_method


class StaticExpertPolicy:
    """Model-local staging and stream dependencies for FullExpertPool."""

    def __init__(self, ascend_config):
        self.options = cfg = ascend_config.expert_offload_config
        self.mega_mode = bool(ascend_config.enable_fused_mc2)
        self.bindings: list[StaticLayerBinding] = []
        self.storage: VMMExpertStorage | None = None
        self._staging_modules: dict[int, torch.nn.Module] = {}
        self._reuse = self._verify_scratch = None
        self.memfabric = MemfabricPool(cfg.memfabric_pool_size_gb) if cfg.host_allocator == "memfabric" else None
        self.transfer = self.memfabric if cfg.transfer_backend == "memfabric" else None
        if cfg.verify_split and not self.memfabric:
            self._verify_scratch = torch.empty(VERIFY_CHUNK_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.slot_states = []
        self.num_rotating = 0

    @classmethod
    def for_current_load(cls, ascend_config):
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

        def attach(native):
            if layer.quant_config is None:
                # Ascend installs the final BF16 CustomOp just after the context exits.
                del layer._replace_quant_method
                layer._replace_quant_method(native)
                del layer.quant_method
            layer.quant_method = ExpertOffloadMoEMethod(native, layer.moe_config, self.options)
            layer._expert_offload_binding = StaticLayerBinding(self, layer, native)

        if layer.quant_config is None:
            layer._replace_quant_method = attach
        else:
            attach(layer.quant_method)

    def bind_staging(self):
        if self.memfabric is None or self._reuse is not None:
            return
        if self.options.verify_split:
            self._verify_scratch = self.memfabric.allocate(VERIFY_CHUNK_BYTES)
        self._reuse = self.memfabric.bind_staging(self._staging_modules, self.num_rotating)

    def initialize_pool(self, pool):
        self._verify_scratch = None
        pool.wrap_prefetch = self.options.wrap_prefetch
        pool.bindings.sort(key=lambda b: b.moe_instance_id)
        if pool.bindings != self.bindings:
            raise ValueError("missing or duplicate expert layer in the static pool")
        for binding in self.bindings:
            binding.pool = pool
            host = tuple((i, i) for i in range(binding.num_static, binding.num_experts))
            for weights in binding.weights:
                plan = TorchExpertTransfer._copy_parameters(binding.host_store, weights, host, None, ())
                if self.memfabric:
                    plan = self.memfabric.prepare(plan, binding.device, sparse=self.transfer is not None)
                binding.plans.append(plan)
        # Fence initial NZ casts and sparse-copy descriptors.
        for _ in pool.owners:
            state = SimpleNamespace(slot_free=torch.npu.Event(), copy_done=torch.npu.Event())
            state.slot_free.record()
            self.slot_states.append(state)

    def submit(self, binding, slot, stream):
        state = self.slot_states[slot]
        upload = stream if stream is not None else torch.npu.current_stream(binding.device)
        try:
            with torch.npu.stream(upload):
                upload.wait_event(state.slot_free)
                if self.transfer:
                    self.transfer.submit(binding.plans[slot], binding.device)
                else:
                    submit_acl(binding.plans[slot], upload)
                state.copy_done.record(upload)
        except BaseException:
            upload.synchronize()
            raise

    def close_host_offload(self) -> None:
        self._staging_modules.clear()
        self._verify_scratch = self._reuse = None
        for binding in self.bindings:
            binding.plans.clear()
            binding.weights = ()
            if hasattr(binding, "host_store"):
                binding.host_store.prepared.clear()
        self.bindings.clear()
        self.slot_states.clear()
        if self.storage:
            self.storage.close()
        if self.memfabric:
            self.memfabric.close()
