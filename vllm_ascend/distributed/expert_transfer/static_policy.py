#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Fixed EP placement. FullExpertPool owns scheduling and device buffers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.expert_rotation.config import ExpertRotationConfig
from vllm_ascend.quantization.quant_type import QuantType

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_manager import HostExpertStore
from .expert_weight_transfer import (
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MEMCPY_HOST_TO_DEVICE,
    TorchExpertTransfer,
    submit_acl,
)
from .weight_layout import (
    VERIFY_CHUNK_BYTES,
    allocate_rows,
    bytes_per_expert,
    prepare_fixed_weights,
    supported_quant_type,
)


@dataclass
class RotationCtx:
    """Per-forward handed to the MLP split point via ``_EXTRA_CTX.rotation_ctx``."""

    manager: StaticExpertPolicy
    moe_instance_id: int
    slot_idx: int
    num_static: int
    num_rotating: int
    # filled lazily by mark_slot_consumed bookkeeping
    consumed: bool = False


@dataclass
class _SlotState:
    copy_done: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())
    slot_free: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())
    d2d_done: torch.npu.Event = field(default_factory=lambda: torch.npu.Event())


class StaticLayerBinding:
    """Logical local ids stay in [0, E). Only [S, E) has a CPU address."""

    def __init__(self, policy, runner, resident, host, layouts):
        layer = runner.routed_experts
        self.layer_name = layer.layer_name
        self.static_policy = policy
        self.moe_instance_id = runner.moe_instance_id
        self.num_experts = runner.moe_config.num_local_experts
        self.num_rotating = policy.config.num_rotating_experts
        self.num_static = self.num_experts - self.num_rotating
        self.device = resident["w1"].device
        self.slot_to_expert = tuple(range(self.num_static))
        self.resident = resident
        self.host_store = HostExpertStore(layer, tuple(host))
        self.host_store.prepared = host
        self.adapter = StaticLayoutAdapter(runner, self, layouts)
        self.manager = None


class StaticLayoutAdapter:
    """Allocate slots from the actual converted layout, including NZ and scale strides."""

    def __init__(self, runner, binding, layouts):
        self.quant_type = runner.quant_type
        self.layouts = layouts
        self.resident = binding.resident
        self.rows = binding.num_experts if binding.static_policy.combined else binding.num_rotating

    def allocate_weights(self, host_store, num_experts, device):
        return {
            role: allocate_rows(t, self.rows, self.layouts[role], self.quant_type) for role, t in self.resident.items()
        }


class StaticExpertPolicy:
    """Model-local EP loading, native payloads and per-slot stream dependencies."""

    def __init__(self, ascend_config):
        self.config = ascend_config.expert_rotation_config
        self.options = ascend_config.expert_offload_config
        self._registered = 0
        layout = self.config if self.config.enabled else self.options
        self.merged_gmm = layout.merged_gmm
        self.mega_mode = False
        self.list_layout = layout.list_layout
        self._mega_expert_lists = {}
        self.layers: dict[int, StaticLayerBinding] = {}
        self._staging_modules = {}
        self._staging_params = {}
        self._orig_process_weights = {}
        self._verify_scratch = None
        self._reuse = None
        self.memfabric = None
        self.pool = None
        self.d2d_stream = None
        self.plans = {}
        self.slot_views = {}
        self.slot_states = []
        self.acl_submit = submit_acl

    @property
    def combined(self):
        return not self.list_layout if self.mega_mode else self.merged_gmm

    def initial_device_rows(self, local_count: int) -> int:
        """Keep the logical expert count intact while allocating only the fixed prefix."""
        if self.config.enabled:
            if not self.config.pre_sized:
                return local_count
            count = local_count - self.config.num_rotating_experts
        else:
            count = self.options.num_device_experts
        if count is None or not 0 < count < local_count:
            raise ValueError("static offload requires a nonempty local prefix and suffix")
        return count

    def configure(self, runner):
        local_count = runner.moe_config.num_local_experts
        if not self._registered and self.config.enabled:
            self.options = self.config.as_offload_config(local_count)
        options = self.options
        validate_expert_offload_layer(options, local_count, runner.routed_experts.top_k)
        rotating = local_count - options.num_device_experts
        if not self.config.enabled:
            self.config = ExpertRotationConfig(
                enabled=True,
                num_rotating_experts=rotating,
                num_slots=options.num_layer_buffers,
                pre_sized=True,
                verify_split=options.verify_split,
                prefetch_enabled=options.prefetch_enabled,
            )
        if getattr(runner.moe_config, "has_bias", False) or getattr(runner.moe_config, "deepgemm_mega_moe", False):
            raise ValueError("static expert offload requires unbiased GMM or CANN MegaMoE")
        if self.config.num_rotating_experts != rotating:
            raise ValueError("static expert offload requires identical local expert counts")
        if options.host_allocator == "memfabric":
            from .memfabric import MemfabricPool

            if not self.config.pre_sized or runner.quant_type != QuantType.W4A8MXFP:
                raise ValueError("memfabric direct staging requires pre-sized W4A8 MXFP weights")
            if self.memfabric is None:
                self.memfabric = MemfabricPool(options.memfabric_pool_size_gb)

    def bind_staging(self):
        if self.memfabric is not None and self._reuse is None:
            self._reuse = self.memfabric.bind_staging(self._staging_modules, self.config.num_rotating_experts)

            if self.options.verify_split:
                # A pool sized exactly for the weights can still use the bounded Torch check.
                staged = sum(buf.numel() for group in self._reuse.values() for buf in group.values())
                if self.memfabric.capacity - staged >= VERIFY_CHUNK_BYTES:
                    self._verify_scratch = self.memfabric.allocate(VERIFY_CHUNK_BYTES)

    def _allocate(self, size):
        if self.memfabric is not None:
            return self.memfabric.allocate(size)
        if self.options.host_allocator == "linux_hugetlb_2m":
            from .hugetlb_host import allocate_buffer

            nodes = self.options.host_numa_nodes
            index = torch.npu.current_device()
            if nodes is None or not 0 <= index < len(nodes):
                raise ValueError(f"missing host_numa_nodes entry for logical NPU {index}")
            return allocate_buffer(size, nodes[index])
        from .va0_pinned import empty_registered

        return empty_registered(size)

    def register_runner(self, runner) -> None:
        """Called from AscendMoERunner.__init__; validates the layer early."""

        runner.moe_instance_id = self._registered
        quant_type = runner.quant_type
        if not supported_quant_type(quant_type):
            raise ValueError(
                f"[expert_rotation] moe layer {runner.moe_instance_id} uses unsupported "
                f"quant_type={quant_type}; disable expert_rotation_config or use a "
                "supported quantization (NONE / W8A8 / W4A8 / W4A8MXFP / W4A4MXFP)."
            )
        self._registered += 1

    # ------------------------------------------------------------------
    # pre-sized allocation (single-card / tight-HBM deployments)
    # ------------------------------------------------------------------

    def pre_create_layer(self, runner) -> None:
        """Called from AscendMoERunner.__init__ BEFORE checkpoint loading.

        The checkpoint loader redirects suffix experts to an R-row staging
        module. Quantized parameters can already have their final prefix size.
        """
        S = self._static_size(runner)
        R = self.config.num_rotating_experts
        runner_ref = runner
        re = runner.routed_experts
        orig_wl = re.weight_loader

        # global -> local map (forward) and local -> global (reverse), built
        # once from the routed_experts module's OWN map — the exact map
        # orig_wl applies internally (expert_map_manager), so the rev[]
        # lookup in _rotation_weight_loader stays its precise inverse.
        # Identity is only valid when experts are not EP-sharded; under
        # DP+EP a runner-level mirror attr may be absent, and an identity
        # fallback would misroute foreign experts into staging (OOB on the
        # start=0 rank, silent skip/wrong-rows on the others).
        n_global = runner.moe_config.num_experts
        if runner.moe_config.num_local_experts == n_global:
            # ep_size == 1: identity mapping over the full expert set
            fwd = list(range(n_global))
        else:
            map_fn = getattr(re, "_map_global_expert_id_to_local_expert_id", None)
            if map_fn is None:
                raise RuntimeError(
                    "[expert_rotation] EP sharding active (num_local_experts="
                    f"{runner.moe_config.num_local_experts} < {n_global}) but "
                    "routed_experts exposes no global->local expert map; "
                    "refusing identity fallback"
                )
            fwd = [int(map_fn(g)) for g in range(n_global)]
        rev = {}
        for global_id, local_id in enumerate(fwd):
            if local_id >= 0 and local_id not in rev:
                rev[local_id] = global_id

        # Keep the UNWRAPPED process_weights: fused_moe installs the
        # rotation wrap right after pre_create_layer returns, and the staging
        # transform must not re-enter split_layer through that wrap.
        self._orig_process_weights[runner.moe_instance_id] = runner._quant_method.process_weights_after_loading
        staging_holder = torch.nn.Module()
        staging_holder._expert_rotation_enabled = True
        # SiTU uses semantic FP4 weight metadata during its format transform.
        # The CPU staging twin must take the same activation-dependent path.
        for attr in ("activation", "activation_situ_beta", "activation_situ_linear_beta"):
            if hasattr(re, attr):
                setattr(staging_holder, attr, getattr(re, attr))

        def _rotation_weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, **kwargs):
            if getattr(self, "memfabric", None) is not None and self._reuse is None:
                self.bind_staging()
            local = fwd[expert_id] if 0 <= expert_id < len(fwd) else -1
            if local >= S:
                stage = self._staging_params.get(runner_ref.moe_instance_id, {}).get(id(param))
                if stage is None:
                    # fallback: this param has no staging twin (unexpected);
                    # refuse rather than silently writing OOB rows.
                    raise RuntimeError(
                        f"[expert_rotation] pre_sized: no staging param for "
                        f"{weight_name} (shard {shard_id}, expert {expert_id})"
                    )
                shifted_global = rev.get(local - S)
                if shifted_global is None:
                    raise RuntimeError("incomplete local expert map for static staging")
                return orig_wl(stage, loaded_weight, weight_name, shard_id, shifted_global, **kwargs)
            return orig_wl(param, loaded_weight, weight_name, shard_id, expert_id, **kwargs)

        re.weight_loader = _rotation_weight_loader

        allocated = getattr(re, "_allocated_expert_rows", None)
        if allocated is None:
            # Native unquantized methods create weights before the Ascend
            # execution method is installed. Resize that legacy layout here.
            self._quant_create(runner, re, S)
        elif allocated != S:
            raise ValueError("initial static expert count disagrees with the EP layout")
        else:
            for name in self._moe_param_names(re):
                getattr(re, name).weight_loader = _rotation_weight_loader
        # Staging params at R on a scratch module, allocated on CPU: staging
        # lives from here until split_layer (i.e. through the whole checkpoint
        # load), so keeping it on device would defeat the pre-sizing entirely
        # (sum over layers of S+R == full size). The wrapped loader writes
        # rotating shards here CPU->CPU; split_layer moves it to device just
        # for the format transform, then absorbs to pinned and frees.
        with torch.device("cpu"):
            self._quant_create(runner, staging_holder, R)
        self._staging_modules[runner.moe_instance_id] = staging_holder
        self._staging_params[runner.moe_instance_id] = {
            id(getattr(re, name)): getattr(staging_holder, name) for name in self._moe_param_names(re)
        }
        if allocated is None:
            torch.npu.empty_cache()

    def _quant_create(self, runner, holder, num_experts: int) -> None:
        re = runner.routed_experts
        runner._quant_method.create_weights(
            layer=holder,
            num_experts=num_experts,
            hidden_size=runner.hidden_size,
            intermediate_size_per_partition=runner.moe_config.intermediate_size_per_partition,
            params_dtype=re.params_dtype,
            weight_loader=re.weight_loader,
        )

    @staticmethod
    def _moe_param_names(re) -> list[str]:
        names = []
        for w in ("w13_weight_packed", "w13_weight", "w2_weight_packed", "w2_weight"):
            if getattr(re, w, None) is not None:
                names.append(w)
        for s in (
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_fp32",
            "w13_weight_offset",
            "w2_weight_offset",
            "w13_scale_bias",
            "w2_scale_bias",
        ):
            if getattr(re, s, None) is not None:
                names.append(s)
        return names

    def _static_size(self, runner) -> int:
        return runner.moe_config.num_local_experts - self.config.num_rotating_experts

    def split_layer(self, runner):
        """Convert one staging module through the same native method as the prefix."""
        from vllm.config import get_current_vllm_config

        from vllm_ascend.ascend_forward_context import use_cann_megamoe

        mid = runner.moe_instance_id
        if mid in self.layers:
            raise RuntimeError("static expert weights cannot be reloaded in place")
        mega = use_cann_megamoe(get_current_vllm_config())
        if mega and runner.quant_type != QuantType.W4A8MXFP:
            raise ValueError("static CANN MegaMoE requires W4A8 MXFP weights")
        if self.layers and self.mega_mode != mega:
            raise ValueError("mixing GMM and MegaMoE in the same expert pool is unsupported")
        self.mega_mode = mega
        layer = runner.routed_experts
        staging = None
        if self.config.pre_sized:
            if self.memfabric is not None and self._reuse is None:
                raise RuntimeError("memfabric staging was never bound before checkpoint loading")
            staging = self._staging_modules.pop(mid)
            self._staging_params.pop(mid)
            for param in staging.parameters():
                param.data = param.data.npu(non_blocking=False)
            self._orig_process_weights.pop(mid)(staging)
        # The source for ACL D2H may still be produced by an asynchronous NZ cast.
        # It is now safe to reuse the original CPU staging storage as the destination.
        torch.npu.current_stream().synchronize()
        resident, host, layouts = prepare_fixed_weights(
            layer,
            staging,
            runner.quant_type,
            mega=mega,
            static=self._static_size(runner),
            rotating=self.config.num_rotating_experts,
            allocate=None if self.options.host_allocator == "torch" else self._allocate,
            reuse=self._reuse.pop(mid) if self._reuse is not None else None,
            verify=self.options.verify_split,
            scratch=self._verify_scratch,
        )
        binding = StaticLayerBinding(self, runner, resident, host, layouts)
        self.layers[mid] = layer._expert_offload_binding = binding
        layer._rotation_full_local = binding.num_experts

    def initialize_pool(self, pool):
        self._verify_scratch = None
        if len(pool.bindings) != self._registered or any(
            binding.moe_instance_id != i for i, binding in enumerate(pool.bindings)
        ):
            raise ValueError("missing or duplicate expert layer in the static pool")
        self.pool = pool
        self.slot_views = {role: [buf[role] for buf in pool.buffers] for role in pool.tensors}
        self.slot_states = [_SlotState() for _ in pool.buffers]
        if self.combined and pool.load_stream is not None:
            self.d2d_stream = torch.npu.Stream(device=pool.bindings[0].device)
        for binding in pool.bindings:
            slot = binding.moe_instance_id % len(pool.buffers)
            host, resident = pool.expert_loads(binding, combined=self.combined)
            records = TorchExpertTransfer._copy_parameters(
                binding.host_store, pool.buffers[slot], host, binding.resident, resident
            )
            h2d = [row for row in records if row[3] == ACL_MEMCPY_HOST_TO_DEVICE]
            d2d = [row for row in records if row[3] == ACL_MEMCPY_DEVICE_TO_DEVICE]
            if self.options.transfer_backend == "memfabric":
                if self.memfabric is None:
                    raise RuntimeError("memfabric transfer requires an initialized pool")
                h2d = self.memfabric.prepare(h2d, binding.device)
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
        self._mega_expert_lists.clear()
        self._staging_modules.clear()
        self._staging_params.clear()
        self._orig_process_weights.clear()
        self._verify_scratch = None
        self._reuse = None
        for binding in self.layers.values():
            binding.host_store.prepared.clear()
        if self.memfabric is not None:
            self.memfabric.close()
        self.slot_views.clear()
        self.layers.clear()
        self.slot_states.clear()
        self.pool = None

    def make_runtime_ctx(self, moe_instance_id: int) -> RotationCtx | None:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

        state = self.layers.get(moe_instance_id)
        if state is None:
            # Layer never split (feature enabled after its load?) - must not
            # happen; the caller checks manager presence, we fail loudly here.
            raise RuntimeError(f"[expert_rotation] layer {moe_instance_id} was never split")
        if _EXTRA_CTX.capturing or torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "[expert_rotation] graph capture reached a rotation layer; expert rotation "
                "requires eager execution (cudagraph_mode=NONE / --enforce-eager)."
            )
        if _EXTRA_CTX.moe_comm_type == MoECommType.FUSED_MC2:
            if not _EXTRA_CTX.use_mega_moe:
                raise RuntimeError(
                    "[expert_rotation] the dispatch_ffn_combine variant of FUSED_MC2 "
                    "cannot receive rotating slot weights; use the MegaMoe variant "
                    "(additional_config enable_fused_mc2=2) or disable one of "
                    "enable_fused_mc2 / expert_rotation_config."
                )
            if not self.mega_mode:
                raise RuntimeError(
                    "[expert_rotation] FUSED_MC2+MegaMoe forward but the weights were "
                    "split with the tensor layout (not in mega list mode); the fused "
                    "path cannot consume them."
                )
            # mega fused path: the slot fill / prefetch chain below proceeds
            # exactly as on the split paths; the rotating experts enter the
            # fused op through build_mega_weights at the call site.
        elif self.mega_mode:
            raise RuntimeError(
                "[expert_rotation] weights were split in MegaMoe list mode but this "
                "forward selected a non-fused comm method; the GMM split path "
                "cannot consume list-split weights."
            )

        if self.pool is None:
            raise RuntimeError("static expert pool is unavailable")
        self.pool.load_layer(state)
        return RotationCtx(
            self, moe_instance_id, moe_instance_id % len(self.pool.buffers), state.num_static, state.num_rotating
        )

    def wait_slot_ready(self, ctx: RotationCtx):
        torch.npu.current_stream().wait_event(self.slot_states[ctx.slot_idx].copy_done)

    def mark_slot_consumed(self, ctx: RotationCtx, *, completed=True):
        if not ctx.consumed:
            self.slot_states[ctx.slot_idx].slot_free.record()
            ctx.consumed = True
            if completed:
                if self.pool is None:
                    raise RuntimeError("static expert pool is unavailable")
                self.pool.finish_layer(self.layers[ctx.moe_instance_id])

    def build_rot_weights(self, weights, slot_idx: int):
        """Swap the static MoEWeights payload for the slot views of ``slot_idx``.

        Preserves the list-vs-tensor convention each quant method used for the
        static side (e.g. W8A8 passes ``[tensor]`` single-element lists).
        """
        from dataclasses import replace

        def pick(role: str, cur: Any) -> Any:
            views = self.slot_views.get(role)
            if cur is None:
                return None
            if views is None:
                raise RuntimeError(f"[expert_rotation] no slot view for role {role}")
            slot_t = views[slot_idx]
            if isinstance(cur, list):
                return [slot_t] if len(cur) == 1 else [slot_t] * len(cur)
            return slot_t

        for bias_role in ("w1_bias", "w2_bias", "w1_offset", "w2_offset"):
            if getattr(weights, bias_role, None) is not None:
                raise RuntimeError(
                    f"[expert_rotation] {bias_role} is set; per-expert biases/offsets are "
                    "not supported by expert rotation yet."
                )

        return replace(
            weights,
            w1=pick("w1", weights.w1),
            w2=pick("w2", weights.w2),
            w1_scale=pick("w1_scale", weights.w1_scale),
            w2_scale=pick("w2_scale", weights.w2_scale),
            w1_scale_bias=pick("w1_scale_bias", weights.w1_scale_bias),
            w2_scale_bias=pick("w2_scale_bias", weights.w2_scale_bias),
        )

    def build_mega_weights(self, weights, slot_idx: int, moe_instance_id: int):
        """Swap the MegaMoe payload for this slot's weight tensors.

        Stacked form (default): CANN 9.2.0's MegaMoe consumes ONE tensor per
        rank per role (list of exactly one element, dim 0 = local experts);
        the combined (S+R)-row slot IS that tensor — static prefix and
        rotating suffix were fused at fill time.

        LIST_LAYOUT form: the op's per-expert TensorList (weight 2-D, scale
        3-D; supported on 950PR MXFP alongside the stacked form). The list
        splices S zero-copy views of the resident payload with R unbind views
        of the rotating slot — order is expert id order because EP sharding
        keeps static ids first, so no topk remapping is needed either way.
        """
        from dataclasses import replace

        static_srcs = self.layers[moe_instance_id].resident if self.list_layout else None

        def pick(role: str, cur: Any) -> Any:
            if cur is None:
                return None
            views = self.slot_views.get(role)
            if views is None:
                raise RuntimeError(f"[expert_rotation] no slot view for role {role}")
            slot_t = views[slot_idx]
            if static_srcs is not None:
                key = (moe_instance_id, slot_idx, role)
                entries = self._mega_expert_lists.get(key)
                if entries is None:
                    entries = []
                    for source in (static_srcs[role], slot_t):
                        stride = bytes_per_expert(source)
                        base = source.data_ptr()
                        storage = source.untyped_storage().data_ptr()
                        rows = source.unbind(0)
                        if any(
                            row.untyped_storage().data_ptr() != storage or row.data_ptr() != base + index * stride
                            for index, row in enumerate(rows)
                        ):
                            raise RuntimeError(f"MegaMoE {role} did not produce zero-copy expert rows")
                        entries.extend(rows)
                    self._mega_expert_lists[key] = entries
                    logger.info_once(
                        "[expert_rotation] verified list aliases role=%s static=%d rotating=%d",
                        role,
                        static_srcs[role].shape[0],
                        slot_t.shape[0],
                        scope="process",
                    )
                return entries
            return [slot_t]

        for bias_role in ("w1_bias", "w2_bias", "w1_offset", "w2_offset"):
            if getattr(weights, bias_role, None) is not None:
                raise RuntimeError(
                    f"[expert_rotation] {bias_role} is set; per-expert biases/offsets are "
                    "not supported by expert rotation yet."
                )

        return replace(
            weights,
            w1=pick("w1", weights.w1),
            w2=pick("w2", weights.w2),
            w1_scale=pick("w1_scale", weights.w1_scale),
            w2_scale=pick("w2_scale", weights.w2_scale),
        )
