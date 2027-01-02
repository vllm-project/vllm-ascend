# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_runner.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

import inspect
import logging
from collections.abc import Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from vllm import envs as envs_vllm
from vllm.compilation import breakable_cudagraph
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import CacheConfig, VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.parallel_state import get_pp_group
from vllm.distributed.utils import get_distributed_timeout_or_none
from vllm.logger import logger
from vllm.model_executor.offloader.base import set_offloader
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu import model_runner as vllm_model_runner
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.eplb_utils import step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)
from vllm.v1.worker.gpu.kv_connector import KVConnector
from vllm.v1.worker.gpu.model_runner import (
    BatchReqState,
    ExecuteModelState,
    GPUModelRunner,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import KVBlockZeroer, get_uniform_decode_token_count

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import (
    MoECommType,
    get_mc2_tokens_capacity,
    override_mrv2_in_profile_run,
    select_moe_comm_method,
    set_mc2_mask,
    set_mc2_tokens_capacity,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.backend_selector import QWEN_FA3_TARGETS
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.flashmla import prepare_flashmla_batch_req_state, target_attn_groups_without_draft_flashmla
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    bind_dspark_context_receiver,
    configure_dspark_kv_transfer,
    find_dspark_context_connector,
    find_dspark_prefix_connector,
    get_pd_dspark_aux_layer_ids,
    send_dspark_prefill_kv,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_kv import (
    apply_dspark_resident_kv_specs,
    get_resident_dspark_layer_names,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    aligned_hisparse_allocation_config,
    is_hisparse_ascendstore_enabled,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    allocate_kv_offload_topk_profile_buffers,
    d2h_record_source_ready,
    d2h_retire,
    init_sparse_kv_offload_manager,
    make_d2h_plan_launch_hook,
)
from vllm_ascend.hisparse.host_mirror import HostMirrorConnector, overlap_target_host_mirror
from vllm_ascend.hisparse.pcp import adapt_pcp_hisparse_connector
from vllm_ascend.model_executor.offloader import create_offloader
from vllm_ascend.models.deepseek_v41.cache_config import uses_a5_packed_cache
from vllm_ascend.models.host_offload import track_host_offload_owners
from vllm_ascend.observability.msprobe_dumper import MsProbeDumper
from vllm_ascend.observability.runtime_guard.hooks import (
    runtime_guard_sample_tokens,
    runtime_guard_step,
)
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
from vllm_ascend.ops.rotary_embedding import set_cos_and_sin, update_cos_sin
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.utils import (
    create_hccl_pg_options,
    enable_sfa_dcp_replicated_indexer,
    enable_sfa_dcp_sharded_indexer,
    get_mamba_cache_mode,
    get_pcp_profile_num_tokens,
    is_deepseek_v41,
    is_pd_decode_recompute_scheduler_enabled,
    lmhead_tp_enable,
    lmhead_tp_max_num_logits,
    lmhead_tp_pad_rows,
    requires_collective_draft_step,
    requires_lmhead_dp_sync,
    should_skip_allreduce_across_dp_group,
    vllm_version_is,
)
from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
from vllm_ascend.worker.utils import defer_grouped_kv_cache_copies, disable_compilation
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_state,
    get_kv_cache_layer_configs,
    initialize_kernel_block_table_buffers,
)
from vllm_ascend.worker.v2.eplb import AscendEPLBController
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers, mamba_prefill_checkpoint_fields
from vllm_ascend.worker.v2.kv_connector import MambaCopyKVConnector, needs_mamba_state_copy_after_load
from vllm_ascend.worker.v2.kvpp import KVPPRuntime
from vllm_ascend.worker.v2.model_states import get_runner_model_state_cls
from vllm_ascend.worker.v2.pcp_manager import AscendPCPDecodeBalanceManager, AscendPCPManager
from vllm_ascend.worker.v2.pp_transport import resolve_spec_pp_support
from vllm_ascend.worker.v2.spec_decode import can_reuse_speculator, init_speculator
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs
from vllm_ascend.worker.v2.utils import (
    AscendV2KVBlockZeroer,
    MXFPVScaleBlockZeroer,
    communicator_switch,
    prepare_v41_source_rope,
    torch_cuda_wrapper,
)

if TYPE_CHECKING:
    from vllm.v1.worker.utils import AttentionGroup


def _should_skip_dp_metadata_sync(config: VllmConfig, collective_draft: bool) -> bool:
    if collective_draft:
        spec = config.speculative_config
        assert spec is not None
        if spec.method != "dspark" or spec.uses_dynamic_speculative_decoding():
            return False
        if not should_skip_allreduce_across_dp_group(config, is_draft_model=True, require_fused_mc2_for_decode=True):
            return False
    if not should_skip_allreduce_across_dp_group(config, require_fused_mc2_for_decode=collective_draft):
        return False
    return not requires_lmhead_dp_sync(config)


# The within-block token axis of the per-K/V views ([num_blocks, ...]) this
# runner binds, by canonical KVCacheLayout name (NHD is vLLM's legacy alias of
# LBNHC). The base release admits only the token-major family here:
# [num_blocks, block_size, num_kv_heads, head_dim]. The head-major family
# (LBHNC/HND) is refused by the repair policy gate because the head-major
# attention read (#22649) and its FULL-graph compatibility guard (#23065) are
# not integrated in this release; valid buffer geometry alone is not proof of
# a valid attention read. BLHNC is also not a key, as a validation restriction
# and not as a demonstrated repair failure: its storage family depends on the
# attention backend, so the layout name alone cannot tell which token axis the
# bound views carry. The layout name is the only provenance of the token axis
# (the shape cannot be: the two families coincide when num_kv_heads ==
# block_size), so a name without one convention cannot be bound.
_PER_KV_TOKEN_AXES = {
    KVCacheLayout.LBNHC.name: 1,
}


def _canonical_kv_cache_layout_name(cache_config: CacheConfig) -> str | None:
    """The canonical KV cache layout the runner binds views for, or `None`.

    The layout comes from the `CacheConfig` the engine core resolved; every
    worker adopts it before the KV cache is allocated. Before that step (a
    worker constructed directly, as in tests) the requested layout is read
    from `VLLM_KV_CACHE_LAYOUT`. Either way the legacy `NHD`/`HND` aliases are
    reported as their canonical `LBNHC`/`LBHNC` names, so callers compare
    canonical names only.

    vLLM canonicalizes through `CacheConfig.get_resolved_kv_cache_layout` (a
    config without the accessor falls back to the name canonicalizer) and,
    for a layout that is not recorded on the config yet, through the same
    canonicalizer the engine core applies to the environment variable.
    """
    layout_name = getattr(cache_config, "kv_cache_layout", None)
    resolver = getattr(cache_config, "get_resolved_kv_cache_layout", None)
    if layout_name is not None and callable(resolver):
        return resolver().name
    if layout_name is None:
        layout_name = envs_vllm.VLLM_KV_CACHE_LAYOUT
    if layout_name is None:
        return None
    try:
        from vllm.config.cache import _layout_from_name
    except ImportError:
        # A vLLM without the canonicalizer keeps the name as requested; an
        # alias it cannot normalize is then refused as an unknown layout.
        return layout_name
    return _layout_from_name(layout_name).name


def _repair_layout_refusal(layout_name: str | None) -> str | None:
    """Why the base-release repair path refuses this KV cache layout, or None.

    Only the token-major LBNHC/NHD family is qualified for the repair policy in
    this release. Head-major LBHNC/HND is refused explicitly: its buffer views
    can match a geometry binding while the actual head-major attention read
    (#22649) and its FULL-graph compatibility guard (#23065) are absent, so a
    geometry-only pass would overclaim support.
    """
    if layout_name == KVCacheLayout.LBNHC.name:
        return None
    if layout_name == KVCacheLayout.LBHNC.name:
        return (
            "the head-major KV cache layout (HND/LBHNC) is not "
            "supported by the Ascend repair path in this release: the head-major "
            "attention read (#22649) and its FULL-graph compatibility guard "
            "(#23065) are not integrated; use the token-major LBNHC/NHD layout "
            "or switch the policy to 'fail' or 'recompute'"
        )
    if layout_name is None:
        return (
            "an unresolved KV cache layout has no per-K/V repair view convention "
            "on Ascend; only the token-major LBNHC/NHD layout is supported"
        )
    if layout_name == KVCacheLayout.BLHNC.name:
        return (
            "the KV cache layout 'BLHNC' has no per-K/V view convention on Ascend: "
            "its storage family depends on the attention backend, so no single "
            "view binding follows from the layout name. This is a validation "
            "restriction, not a demonstrated repair failure; only the token-major "
            "LBNHC/NHD layout is supported by the Ascend repair path in this "
            "release"
        )
    return (
        f"the KV cache layout '{layout_name}' has no per-K/V repair view "
        "convention on Ascend; only the token-major LBNHC/NHD layout is "
        "supported by the Ascend repair path in this release"
    )


def _repair_binding_contract() -> tuple[Any, Any, Any] | None:
    """Core's repair view-binding contract, or `None` on a vLLM build without it.

    The validators are the ones the repair-time fence uses: the bound views
    of a layer, the geometry validated from a binding against those views,
    and the per-layer confirmation of that geometry.
    """
    try:
        from vllm.v1.worker.gpu.repair_executor import (  # type: ignore[import-not-found]
            _repair_cache_views,
            _repair_geometry_from_binding,
            _verify_repair_layer_geometry,
        )
    except ImportError:
        return None
    return _repair_cache_views, _repair_geometry_from_binding, _verify_repair_layer_geometry


def _glm_dcp_uses_device_lengths(runner: "NPUModelRunner") -> bool:
    # GLM SFA reads rank-local device lengths and its replicated indexer reads global device lengths.
    return enable_sfa_dcp_replicated_indexer(runner.vllm_config) and runner.model_config.use_mla


def _kimi_k31_uses_device_lengths(runner: "NPUModelRunner") -> bool:
    # Sharded SFA needs its device metadata producer.
    if getattr(runner.model_state, "device_metadata", None) is not None:
        return True
    # In local-TP decode, FP8 SFA/LI and KDA read corrected lengths directly on device.
    return (
        runner.parallel_config.decode_context_parallel_size == 1
        and runner._finegrained_tp_requires_graph
        and runner.cache_config.cache_dtype == "fp8"
        and runner.ascend_config.enable_sparse_li_c8
        and runner.vllm_config.attention_config.indexer_kv_dtype == "fp8"
        and runner.vllm_config.attention_config.hisparse_config is None
    )


class NPUModelRunner(GPUModelRunner):
    """Model runner for Ascend NPUs."""

    # The base runner initializes this using self.pcp_manager_cls.
    pcp_manager: AscendPCPManager | None

    execute_model_state: ExecuteModelState | None
    attn_groups: list[list["AttentionGroup"]]
    kv_block_zeroer: KVBlockZeroer | None
    kv_connector: KVConnector
    max_num_reqs: int
    max_num_tokens: int

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        # Ascend-specific configurations
        self.ascend_config = get_ascend_config()
        # MegaTree can verify more nodes than DFlash2 predicts positions.
        # TODO(vllm-project/vllm): [PATCH] Keep both widths until GPUModelRunner supports a distinct tree budget.
        draft_config = vllm_config
        if self.ascend_config.tree_spec_config is not None:
            vllm_config = self.ascend_config.tree_spec_config.target_config(draft_config)
        state_cls = get_runner_model_state_cls(vllm_config)
        self.sparse_kv_offload_manager = None
        self.kvpp = KVPPRuntime()
        self._cow_page_views: dict[int, tuple[tuple[int, ...], list[torch.Tensor]]] = {}
        # Adaptive verification uses this flag to apply FIA-specific query
        # boundary and sequence length padding during FULL graph execution.
        self.use_fia = False
        self._target_uses_flashmla = False
        # #56492: inherited dummy runs inspect this even on non-VMM platforms.
        self.extensible_kv_cache = None
        parallel_config = vllm_config.parallel_config

        spec_pp_support = resolve_spec_pp_support(vllm_config)
        with torch_cuda_wrapper():
            super().__init__(vllm_config, device)
            offload_config = vllm_config.offload_config
            # FIXME: Enable NZ weight prefetch in graph mode once ND-to-NZ copies
            # support ACL Graph capture. These copies can currently invoke ACLop,
            # which torch_npu rejects during capture.
            if self.model_config.enforce_eager and offload_config.offload_backend == "prefetch":
                set_offloader(create_offloader(offload_config))
        # v0.36.0 builds pp_broadcast through a raw sibling process group in
        # vllm/v1/worker/gpu/pp_utils.py, which bypasses the Ascend
        # GroupCoordinator patch that applies the HCCL options on main. Recreate
        # that group with the Ascend options and rebind the handler's broadcasts.
        if self.use_pp and vllm_version_is("0.36.0"):
            assert self.pp_handler is not None
            broadcasts = self.pp_handler.broadcasts  # type: ignore[attr-defined]
            old_broadcast_group = next(iter(broadcasts.values())).group  # type: ignore[attr-defined]
            if torch.distributed.get_backend(old_broadcast_group) == "hccl":
                broadcast_group, _ = torch.distributed.new_subgroups_by_enumeration(
                    get_pp_group().group_ranks,
                    timeout=get_distributed_timeout_or_none(),
                    backend="hccl",
                    pg_options=create_hccl_pg_options("pp_broadcast"),
                    group_desc="pp_broadcast",
                )
                assert broadcast_group is not None
                for broadcast in broadcasts.values():
                    broadcast.group = broadcast_group  # type: ignore[attr-defined]
                torch.distributed.destroy_process_group(old_broadcast_group)
        # These FIA models need post-rejection host counts on every PP stage.
        # TODO: Remove this extra PP sync when FIA and its metadata builders
        # use device lengths instead of exact CPU lengths.
        self.sync_spec_pp_cpu_counts = (
            self.use_pp
            and vllm_config.num_scheduled_spec_tokens > 0
            and self.model_config.architecture
            in (
                "KimiLinearForCausalLM",
                "KimiK3ForCausalLM",
                "KimiK3ForConditionalGeneration",
                "Qwen3_5ForConditionalGeneration",
            )
        )
        # These draft heads consume target aux states collected across PP ranks.
        if spec_pp_support is not None and spec_pp_support.needs_aux_hidden_states:
            self.use_aux_hidden_state_outputs = True

        # Only a real split (size > 1) exchanges across ranks, and graph dispatch keeps it aligned.
        ftpc = self.ascend_config.finegrained_tp_config
        self._finegrained_tp_requires_graph = ftpc.requires_graph(vllm_config) and self.dp_size > 1

        self.use_aclgraph = (
            self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and (
                self.compilation_config.mode == CompilationMode.VLLM_COMPILE
                or breakable_cudagraph.is_breakable_cudagraph_enabled(self.compilation_config)
            )
            and not self.model_config.enforce_eager
        )
        self.eplb = AscendEPLBController(
            parallel_config,
            device,
            self.ascend_config.eplb_config if parallel_config.enable_eplb else None,
        )

        self.update_stream = None
        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.update_stream = torch.npu.Stream()

        del self.input_buffers

        self.pd_dspark_aux_layer_ids: tuple[int, ...] = ()
        self._dspark_prefill_progress: dict[str, tuple[str, int]] = {}

        # TODO(vllm-project/vllm#71940): [PATCH] Remove this field once GPUModelRunner owns spec_tree.
        self.spec_tree: AscendSpecTreeInputs | None = None
        self.speculator: Any
        if self.speculator is not None:
            # vLLM already constructed the speculator with this request state.
            if not can_reuse_speculator(draft_config):
                del self.speculator
                self.speculator = init_speculator(draft_config, self.device, self.req_states)
            # Share the update stream between the target and draft graph managers.
            self.speculator.update_stream = self.update_stream
        # AscendInputBuffers has extra `seq_lens_cpu` attribute.
        # so reinitialize input_buffers here.
        self.input_buffers: AscendInputBuffers = AscendInputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
            use_upstream_inputs=getattr(state_cls, "use_upstream_inputs", False),
        )

        # Pinned D2H staging for corrected device state after spec rejection.
        # RequestState.num_computed_tokens_np holds the host counts used by PCP.
        self.num_computed_tokens_event = torch.npu.Event()
        self.num_computed_tokens_stream = torch.npu.Stream()
        self.num_computed_tokens_cpu = torch.empty(
            self.max_num_reqs,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        # Ascend initializes MC2 before the upstream load_model sets decode_query_len.
        verification_width = vllm_config.num_spec_tokens_for_verification
        self.decode_query_len = verification_width + state_cls.num_new_sampled_tokens_per_step
        # Set _mc2_tokens_capacity and _reserved_mc2_mask for MoE communication optimization.
        # TODO: remove set_cos_and_sin (together with update_cos_sin) when mla can properly handle cos/sin internally
        set_cos_and_sin(vllm_config, self.max_num_reqs, self.decode_query_len, self.dtype, self.device)
        set_mc2_tokens_capacity(vllm_config, self.max_num_reqs, self.decode_query_len)
        set_mc2_mask(vllm_config, self.device)

        # msprobe dump (same as v1 NPUModelRunner; not via DFX).
        self._msprobe = MsProbeDumper.bind(
            self.ascend_config,
            cudagraph_mode=self.compilation_config.cudagraph_mode,
        )
        self.runtime_guard = RuntimeGuardProcessor.bind(self)

    @property
    def pcp_manager_cls(self) -> type[AscendPCPManager]:
        if (
            self.ascend_config.pcp_decode_balance_policy == "load_balance"
            and self.vllm_config.parallel_config.pcp_shard_decode_requests
        ):
            return AscendPCPDecodeBalanceManager
        return AscendPCPManager

    def load_lora_model(self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device) -> torch.nn.Module:
        from vllm_ascend.lora.utils import finalize_mla_lora, prepare_model_for_lora

        prepare_model_for_lora(model)
        model = super().load_lora_model(model, vllm_config, device)
        finalize_mla_lora(model, pp_group=get_pp_group() if self.use_pp else None, lora_manager=self.lora_manager)
        return model

    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        expert_offload.validate_loading(self, load_dummy_weights)
        from vllm_ascend.model_executor.warmup.nz_warmup import (
            join_nz_warm_thread,
            start_nz_warm_thread,
        )

        # Overlap the one-off NZ cast with weight I/O. Every model goes
        # through here.
        start_nz_warm_thread("thread")
        try:
            aux_layers = get_pd_dspark_aux_layer_ids(self.vllm_config)
            with track_host_offload_owners() as owners:
                try:
                    super().load_model(load_dummy_weights, *args, **kwargs)
                except BaseException:
                    # self.model may not exist yet. Close every recorded owner
                    # without collectives and retain failures for shutdown retry.
                    pending = getattr(self, "_shared_engram_shutdown_pending", [])
                    for owner in owners:
                        try:
                            owner.close_host_offload()
                        except Exception:
                            pending.append(owner)
                            logger.exception("Failed to release host offload after model loading failed")
                    self._shared_engram_shutdown_pending = pending
                    raise
            self.pd_dspark_aux_layer_ids = aux_layers
        finally:
            # Join even when weight loading fails: these threads touch the NPU
            # device and must not outlive this call. Joining here is also before
            # memory profiling.
            join_nz_warm_thread()

        if self.is_pooling_model:
            from vllm.model_executor.models.transformers.pooling import (
                ClassifierWithReshape,
                SequenceClassificationMixin,
            )

            if isinstance(self.model, SequenceClassificationMixin):
                classifier = self.model.classifier
                if isinstance(classifier, torch.nn.Linear) and not isinstance(classifier, ClassifierWithReshape):
                    # vLLM #69196 bypasses the reshape for linear heads. Keep
                    # Ascend's verified GEMM input rank and the new 2D logits.
                    classifier.__class__ = type("ClassifierWithReshape", (ClassifierWithReshape, type(classifier)), {})

        expert_offload.initialize(self)

        # In cudagraph modes the dumper must be started before graph capture so
        # that aclgraph capture/replay is instrumented (v1 parity: v1 starts
        # the dumper at the end of load_model).
        if self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
            self._start_dump_data()
        self.model_state.prompt_logprobs_worker = self.prompt_logprobs_worker
        # TODO(vllm-project/vllm#71940): [PATCH] Drop when vLLM installs NPU-compatible tree inputs and sampler.
        # Non-tree speculators may also define spec_tree_parents with value None.
        if getattr(self.speculator, "spec_tree_parents", None) is not None:
            from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler

            self.spec_tree = AscendSpecTreeInputs(self.speculator.spec_tree_parents, self.input_buffers)
            self.rejection_sampler = TreeRejectionSampler(
                self.sampler, self.max_num_reqs, self.spec_tree.parents.shape[1], self.device
            )
        if HAS_TILELANG:
            layers = [
                layer
                for layer in getattr(self.compilation_config, "static_forward_context", {}).values()
                if getattr(layer, "_requires_kda_state_copy", False)
            ]
            if layers:
                from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import prepare_kda_verify

                # Parent loading has finished its model-memory measurement. Count
                # newly reserved persistent storage before activation profiling.
                before_verify = torch.npu.memory_allocated(self.device)
                prepare_kda_verify(layers)
                self.model_memory_usage += torch.npu.memory_allocated(self.device) - before_verify

    @runtime_guard_sample_tokens
    def sample_tokens(self, grammar_output):
        if (
            lmhead_tp_enable()
            and self.prompt_logprobs_worker is not None
            and (
                self.prompt_logprobs_worker.uses_prompt_logprobs.any()
                or getattr(self.prompt_logprobs_worker, "token_id_scores", {})
            )
        ):
            # The prompt-logprobs worker issues a second compute_logits with
            # unpadded rows that desyncs the LM-head collectives and hangs.
            # vLLM #54335 adds fixed-token scoring through the same unpadded
            # compute_logits path, so it has the same collective restriction.
            raise NotImplementedError(
                "prompt logprobs and fixed-token prompt scoring are not supported with lmhead TP."
            )

        state = self.execute_model_state
        self._lmhead_pad_size = self._get_lmhead_pad_size(state) if state is not None and lmhead_tp_enable() else None
        output = super().sample_tokens(grammar_output)
        d2h_record_source_ready(self)
        self._lmhead_pad_size = None
        # Close the per-step msprobe dump cycle on the normal last-PP-rank
        # path (v1 parity: v1 finalizes at the end of sample_tokens).
        self._finalize_dump_data()
        if isinstance(mirror := getattr(self, "kv_connector", None), HostMirrorConnector):
            mirror.join_pending()
        return output

    @torch.inference_mode()
    def pool(self):
        state = self.execute_model_state
        if state is not None and self.pcp_manager is not None:
            # TODO: Remove this adaptation when upstream pool() handles PCP.
            # It counts local rows, so supply the global batch on every stage
            # and restore token order only where the pooler runs.
            hidden_states = state.hidden_states
            if self.is_last_pp_rank:
                assert hidden_states is not None
                hidden_states = self.pcp_manager.restore_hidden_states(hidden_states)
            self.execute_model_state = state._replace(
                input_batch=self.pcp_manager.global_batch, hidden_states=hidden_states
            )

        output = super().pool()
        # Pooling models never go through sample_tokens() in the v2
        # architecture: the worker calls pool() directly, and the engine skips
        # sampling whenever execute_model()/pool() returns a non-None output.
        # Close the dump cycle here, mirroring v1 which finalizes after
        # _pool() on the pooling path.
        self._finalize_dump_data()
        return output

    def get_kv_cache_layer_configs(self):
        configs = get_kv_cache_layer_configs(self.vllm_config)
        draft_names = getattr(self.speculator, "draft_attn_layer_names", None)
        if draft_names and getattr(self.speculator, "dcp_size", None) == 1 and self.dcp_size > 1:
            for name in configs.keys() & draft_names:
                config = configs[name]
                configs[name] = replace(config, spec=replace(config.spec, dcp_sharded=False))
        specs = apply_dspark_resident_kv_specs(
            {name: config.spec for name, config in configs.items()},
            self.vllm_config,
            self.speculator,
            sparse_offload_enabled=self.ascend_config.sparse_kv_offload_config.enabled,
            is_last_pp_rank=self.is_last_pp_rank,
            shared_kv_cache_layers=getattr(self, "shared_kv_cache_layers", None),
        )
        return {name: replace(configs[name], spec=spec) for name, spec in specs.items()}

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {name: config.spec for name, config in self.get_kv_cache_layer_configs().items()}

    def _zero_null_block(self) -> None:
        # Dummy GDN state writes can alias the reserved attention block.
        if self.kv_block_zeroer is not None:
            self.kv_block_zeroer.zero_block_ids([0])

    def _init_kv_zero_meta(self) -> None:
        """Use a tuple-aware zeroer for Ascend V1-compatible cache protocols."""
        offload_manager = getattr(self, "sparse_kv_offload_manager", None)
        excluded_cache_components = (
            offload_manager.get_topk_cache_components() if offload_manager is not None else set()
        )
        all_groups = (*self.attn_groups, *(getattr(self.speculator, "attn_groups", None) or ()))
        layers = self.compilation_config.static_forward_context
        num_blocks = self.kv_cache_config.num_blocks
        groups = [g for batch in all_groups for g in batch]
        if getattr(self.kv_cache_config, "hisparse_host_num_blocks", None) is not None:
            from vllm_ascend.hisparse.binding import prepare_hisparse_zero_views

            groups, layers = prepare_hisparse_zero_views(groups, layers)
        zeroer = AscendV2KVBlockZeroer(
            self.device,
            attn_groups_iter=groups,
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=layers,
            num_blocks=num_blocks,
            excluded_cache_components=excluded_cache_components,
        )
        scale_pages = MXFPScalePages(layers.values(), num_blocks)
        self.kv_block_zeroer = MXFPVScaleBlockZeroer(zeroer, scale_pages) if scale_pages.layouts else zeroer

    def _initialize_kv_cache_upstream(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_allocation_context: AbstractContextManager | None,
    ) -> None:
        # Upstream initialize_kv_cache builds the attention metadata builders
        # via init_attn_backend; the DSA builder registers its fused Q-RMS
        # JIT kernel during construction, so hold a registry window open
        # around the super() call (v1 parity; the v1 runner wraps its
        # initialize_metadata_builders instead). Runners built without the
        # upstream __init__ (tests, partial mocks) have no registry; the
        # window is optional for them.
        registry = getattr(self, "jit_warmup_registry", None)
        window = registry.activate() if registry is not None else nullcontext()
        with window:
            super().initialize_kv_cache(
                kv_cache_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
            )

    def _has_target_flashmla_attention(self) -> bool:
        # Draft attention has its own graph dispatch. Only target layers may
        # restrict target batches containing decode-like PD prompt tails.
        draft_layer_names = getattr(self.speculator, "draft_attn_layer_names", ())
        return any(
            any(layer_name not in draft_layer_names for layer_name in group.layer_names)
            and getattr(group.get_metadata_builder(0), "flashmla_state", None) is not None
            for groups in self.attn_groups
            for group in groups
        )

    def _check_repair_kv_layout_capability(self) -> None:
        """Refuse kv_load_failure_policy='repair' on what the repair path cannot handle.

        Fail-closed checks at engine init for the base-release scope:
        (1) SCOPE: only the token-major LBNHC/NHD KV cache layout is qualified
        for the repair policy. Head-major LBHNC/HND is refused explicitly (its
        attention read #22649 and FULL-graph guard #23065 are not integrated);
        unknown layouts, BLHNC and unresolved layouts are refused too. Only
        the qualified graph modes (NONE/eager and FULL) are admitted; other
        graph modes fail closed. Missing binding contract or repair executor
        also refuses the policy instead of silently skipping the check.
        (2) BINDING-CONTRACT VERIFICATION: on a vLLM build carrying the repair
        view-binding contract (vllm-project/vllm#68377), this runner's own
        repair view binding (_repair_view_binding: dim-1 token axis of the
        token-major family and the KV cache spec's block size) is validated
        against the fence layer's ACTUAL bound views with the same executor
        API the repair-time fence uses -- one contract shared by the init
        check and the runtime fence. Views whose shape or strides contradict
        the binding are refused.

        The repair executor only exists in vLLM builds carrying the repair
        stack; on builds without it the repair policy is refused at init.
        """
        kv_transfer_config = self.vllm_config.kv_transfer_config
        policy = (
            getattr(kv_transfer_config, "kv_load_failure_policy", "fail") if kv_transfer_config is not None else "fail"
        )
        if policy != "repair":
            return
        # Base-release scope: token-major LBNHC/NHD only. Refuse head-major
        # (LBHNC/HND) explicitly because a geometry-only check would admit a
        # path whose attention read (#22649) and FULL-graph guard (#23065) are
        # not integrated.
        layout_name = _canonical_kv_cache_layout_name(self.vllm_config.cache_config)
        layout_refusal = _repair_layout_refusal(layout_name)
        if layout_refusal is not None:
            raise RuntimeError(f"kv_load_failure_policy='repair': {layout_refusal}")
        # FULL graph repair is not assumed by the release: only the two modes
        # actually exercised by qualification (NONE/eager and FULL) are
        # admitted for the repair policy. Any other graph mode fails closed at
        # init rather than silently running an unverified path.
        compilation_config = getattr(self.vllm_config, "compilation_config", None)
        cgraph_mode = getattr(compilation_config, "cudagraph_mode", None)
        mode_name = getattr(cgraph_mode, "name", None)
        if isinstance(mode_name, str) and mode_name not in ("NONE", "FULL"):
            raise RuntimeError(
                "kv_load_failure_policy='repair': cudagraph_mode="
                f"{mode_name} is not qualified with the Ascend repair path; "
                "only NONE (eager) and FULL are validated in this release "
                "(PIECEWISE, FULL_DECODE_ONLY and FULL_AND_PIECEWISE remain "
                "outside the release claim). Use a qualified graph mode or "
                "switch the policy to 'fail' or 'recompute'."
            )
        binding_contract = _repair_binding_contract()
        if binding_contract is None:
            raise RuntimeError(
                "kv_load_failure_policy='repair': this vLLM build does not "
                "expose the repair view-binding contract (#68377); the Ascend "
                "repair path requires the linked Core repair stack to verify "
                "the token-major KV cache views. Use a compatible Core "
                "revision or switch the policy to 'fail' or 'recompute'."
            )
        try:
            from vllm.v1.worker.gpu.repair_executor import (  # type: ignore[import-not-found]
                find_repair_fence_layer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "kv_load_failure_policy='repair': this vLLM build carries "
                "no repair executor module; the Ascend repair path cannot "
                "run. Use a compatible Core revision or switch the policy "
                "to 'fail' or 'recompute'."
            ) from exc
        layer, layer_path = find_repair_fence_layer(self.model)
        if layer is None:
            raise RuntimeError(
                "kv_load_failure_policy='repair': no decoder layer with the "
                "repair fence's KV cache seam (self_attn.attn) was found on "
                "this model; the hole-repair policy is unsupported for it. "
                "Switch the policy to 'fail' or 'recompute'."
            )
        # The binding-contract verification: this runner's binding (the
        # same one the repair-time fence receives through
        # _repair_view_binding) validated against the fence layer's
        # actual bound views -- one contract with the runtime fence.
        cache_views, geometry_from_binding, verify_layer_geometry = binding_contract
        try:
            binding = self._repair_view_binding()
            geometry = geometry_from_binding(binding, cache_views(layer))
            verify_layer_geometry(layer, geometry, binding)
        except Exception as exc:
            raise RuntimeError(
                f"kv_load_failure_policy='repair': the KV cache geometry of "
                f"the first decoder layer ({layer_path}) is not "
                f"repair-fence compatible ({exc}). The Ascend repair path "
                "supports the token-major (VLLM_KV_CACHE_LAYOUT=NHD or LBNHC) "
                "layout with matching KV cache views; check the KV cache layout "
                "and block size, or switch the policy to 'fail' or 'recompute'."
            ) from exc

    def _repair_view_binding(self):
        """The Ascend V2 binding contract for the repair executor.

        This runner binds SEPARATE per-K/V views (K and V sliced from the
        [2, num_blocks, ...] allocation of get_kv_cache_shape); the
        within-block token axis follows the backend's own convention by
        the resolved layout: head-major LBHNC/HND views carry it at dim
        2, token-major LBNHC/NHD views and flat views at dim 1. A layout
        outside these two families has no per-K/V view convention here and
        is refused. The base runner's core-logical binding describes Core's
        shared [B, H, N, C] views, not these -- overriding it keeps the
        executor's geometry truthful for the views this stack binds.
        """
        from vllm.v1.worker.gpu.repair_executor import (  # type: ignore[import-not-found]
            per_kv_repair_binding,
        )

        group = (
            self.kv_cache_config.kv_cache_groups[0]
            if self.kv_cache_config is not None and self.kv_cache_config.kv_cache_groups
            else None
        )
        # An older vLLM keeps the block size on the group itself; the verified
        # pin keeps it in the group's KV cache spec.
        spec_block_size = getattr(group, "block_size", None)
        if spec_block_size is None and group is not None:
            spec_block_size = getattr(group.kv_cache_spec, "block_size", None)
        if spec_block_size is None:
            spec_block_size = self.vllm_config.cache_config.block_size
        layout_name = _canonical_kv_cache_layout_name(self.vllm_config.cache_config)
        layout_refusal = _repair_layout_refusal(layout_name)
        if layout_refusal is not None:
            raise ValueError(f"per-K/V repair view binding: {layout_refusal}")
        return per_kv_repair_binding(spec_block_size, _PER_KV_TOKEN_AXES[layout_name], layout_name)

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        self._cow_page_views = {}
        # Match V1's physical buffer plan without mutating the scheduler's
        # logical cache configuration. Allocation must honor zero-stride aliases.
        kv_cache_config = deepcopy(kv_cache_config)
        sparse_cfg = self.ascend_config.sparse_kv_offload_config
        configure_dspark_kv_transfer(
            self.vllm_config, self.speculator, kv_cache_config, is_last_pp_rank=self.is_last_pp_rank
        )
        resident_draft_names = get_resident_dspark_layer_names(
            self.vllm_config,
            self.speculator,
            sparse_offload_enabled=sparse_cfg.enabled,
            is_last_pp_rank=self.is_last_pp_rank,
            shared_kv_cache_layers=getattr(self, "shared_kv_cache_layers", None),
        )
        reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
        if reuse_layout is not None:
            persistent_draft_names = resident_draft_names.union(
                getattr(kv_cache_config, "dspark_draft_layer_names", ()),
                getattr(kv_cache_config, "dflash_draft_layer_names", ()),
            )
            if not reuse_layout.reused_cache_names.isdisjoint(persistent_draft_names):
                raise ValueError("Persistent draft caches cannot rotate through target layerwise slots.")
        if sparse_cfg.enabled:
            self.sparse_kv_offload_manager = init_sparse_kv_offload_manager(
                self.vllm_config, kv_cache_config, sparse_cfg
            )
            self.model_state.runner_plan_launch_d2h = make_d2h_plan_launch_hook(self)
            self.model_state._offload_live_req_ids = self.req_states.req_id_to_index
            self.model_state._offload_draft_layer_names = (
                getattr(self.speculator, "draft_attn_layer_names", set[str]()) - resident_draft_names
                if sparse_cfg.use_fused_copy_sfa
                else set()
            )
        allocation_config = kv_cache_config
        if is_hisparse_ascendstore_enabled(self.vllm_config, kv_cache_config):
            allocation_config = aligned_hisparse_allocation_config(kv_cache_config)
        with graph_manager_wrapper(self):
            self._initialize_kv_cache_upstream(allocation_config, kv_cache_allocation_context)
            # PCP owns the local-row capacity; FIA may append one padding
            # request for either target or draft metadata.
            max_metadata_reqs = (
                self.pcp_manager.input_buffers.max_num_reqs if self.pcp_manager is not None else self.max_num_reqs
            ) + 1
            metadata_groups = [*self.attn_groups, *getattr(self.speculator, "attn_groups", [])]
            initialize_kernel_block_table_buffers(
                (group for groups in metadata_groups for group in groups),
                max_metadata_reqs,
                [table.gpu.shape[1] for table in self.block_tables.block_tables],
            )
            self._target_uses_flashmla = self._has_target_flashmla_attention()
            if self.pcp_manager is not None:
                assert isinstance(self.pcp_manager, AscendPCPManager)
                self.pcp_manager.set_runner_state(
                    self.vllm_config,
                    kv_cache_config,
                    self.input_buffers,
                    self.ascend_config,
                )
                if isinstance(self.speculator, DraftModelSpeculator):
                    self.pcp_manager.set_speculator(self.speculator)
                self.model_state.pcp_manager = self.pcp_manager
        self._check_repair_kv_layout_capability()
        bind_dspark_context_receiver(
            self.vllm_config,
            sparse_offload_enabled=sparse_cfg.enabled,
            is_last_pp_rank=self.is_last_pp_rank,
            max_requests=self.max_num_reqs,
        )
        if sparse_cfg.enabled and self.speculator is not None:
            # Resident MLA DSpark has no host-pool LRU or LIM tail state.
            self.model_state._offload_draft_attn_groups = (
                [] if resident_draft_names else getattr(self.speculator, "attn_groups", [])
            )
        if any(issubclass(group.manager_cls, CircularBufferManager) for group in self.kv_cache_config.kv_cache_groups):
            from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor

            for module in self.model.modules():
                if isinstance(module, DeepseekV41Compressor) and module.ratio == 2:
                    module.prepare_ring_compressor(self.max_num_tokens, self.device)
        prepare_v41_source_rope(self)
        # Recreate along with KV initialization: profiling capture owns a
        # throwaway model state and must not leak event/buffer bindings.
        self.model_state.device_metadata = (
            TargetDeviceMetadata()
            if uses_a5_packed_cache()
            and (
                self.model_config.architecture == "DeepseekV41ForCausalLM"
                or (
                    self.model_config.architecture == "KimiK31ForConditionalGeneration"
                    and enable_sfa_dcp_sharded_indexer(self.vllm_config)
                    and self.vllm_config.attention_config.indexer_kv_dtype == "fp8"
                )
            )
            else None
        )

        # Register the exact bound state-copy layouts; kernel_warmup owns
        # compilation before model dummy runs and graph capture.
        from vllm_ascend.ops.kda_state_copy_plan import initialize_kda_state_copy

        registry = getattr(self, "jit_warmup_registry", None)
        with registry.activate() if registry is not None else nullcontext():
            initialize_kda_state_copy(
                self.vllm_config.compilation_config.static_forward_context,
                self.vllm_config.scheduler_config.max_num_seqs,
            )
            layers = self.vllm_config.compilation_config.static_forward_context
            kernel_config = getattr(self.vllm_config, "kernel_config", None)
            if HAS_TILELANG and any(getattr(layer, "_requires_kda_state_copy", False) for layer in layers.values()):
                from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import register_kda_verify

                register_kda_verify(
                    layers, warmup=registry is not None and getattr(kernel_config, "enable_jit_warmup", True)
                )

        copy_mamba_state = getattr(self.model_state, "copy_state_after_kv_load", None)
        if (
            callable(copy_mamba_state)
            and has_kv_transfer_group()
            and needs_mamba_state_copy_after_load(get_kv_transfer_group())
        ):
            self.kv_connector = MambaCopyKVConnector(self.kv_connector, copy_mamba_state)

        self.initialize_spec_cpu_length_sync()

        # Only target-model layers determine whether FIA is in use. This flag
        # is used for adaptive verification handling.
        draft_layer_names: set[str] = getattr(self.speculator, "draft_attn_layer_names", set())
        # The speculator owns separate builders and graph buffers for these
        # layers. Building them with target lengths submits unused schedules.
        if draft_layer_names:
            self.attn_groups = target_attn_groups_without_draft_flashmla(self.attn_groups, draft_layer_names)
        self.use_fia = any(
            (group.backend is AscendAttentionBackend or group.backend is AscendMLABackend)
            and any(layer_name not in draft_layer_names for layer_name in group.layer_names)
            for groups in self.attn_groups
            for group in groups
        )

        self.kvpp = KVPPRuntime.create_from_kv_cache(
            vllm_config=self.vllm_config,
            kv_cache_config=self.kv_cache_config,
            static_forward_context=self.compilation_config.static_forward_context,
        )
        self.model_state.kvpp_runtime = self.kvpp

        if self.vllm_config.attention_config.hisparse_config is not None:
            self.kv_connector = adapt_pcp_hisparse_connector(self)
            self.kv_connector = overlap_target_host_mirror(self)

    def shutdown(self) -> None:
        from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload

        expert_offload.shutdown(self)
        cow_page_views = getattr(self, "_cow_page_views", None)
        if cow_page_views is not None:
            cow_page_views.clear()

        model = getattr(self, "model", None)
        # Include private/shared UVA owners, which have no MemFabric client.
        shared_embeddings = list(getattr(self, "_shared_engram_shutdown_pending", None) or [])
        if model is not None:
            owner_ids = {id(owner) for owner in shared_embeddings}
            shared_embeddings.extend(
                module
                for module in model.modules()
                if id(module) not in owner_ids and callable(getattr(module, "close_host_offload", None))
            )
        config = self.ascend_config.ascend_compilation_config
        if config.enable_static_kernel and not config.enable_npugraph_ex:
            torch.npu.synchronize()
            breakable_cudagraph.BreakableCUDAGraphWrapper.clear_all_graphs()
            CUDAGraphWrapper.clear_all_graphs()
        self._shared_engram_shutdown_pending = shared_embeddings
        if not getattr(self, "_shared_engram_parent_stopped", False):
            super().shutdown()
            self._shared_engram_parent_stopped = True
        first_error = None
        for embedding in shared_embeddings:
            if getattr(embedding, "local_vmm", False) is True:
                continue
            try:
                embedding.close_host_offload()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        pending = [owner for owner in shared_embeddings if getattr(owner, "local_vmm", False) is True]
        self._shared_engram_shutdown_pending = pending
        if pending:
            from vllm_ascend.models.deepseek_v41.engram.local_shared_vmm import EngramSharedReleaseError

            errors = []
            for index in range(len(pending) - 1, -1, -1):
                try:
                    pending[index].close_host_offload()
                except EngramSharedReleaseError as exc:
                    errors.append(str(exc))
                else:
                    del pending[index]
            if errors:
                raise EngramSharedReleaseError("; ".join(errors))

    def _register_sparse_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Bind host pools before the V2 KV connector registers its destinations."""
        manager = self.sparse_kv_offload_manager
        if manager is None:
            return
        manager.register_kv_caches(kv_caches)
        if not self.ascend_config.sparse_kv_offload_config.use_fused_copy_sfa:
            return

        from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl

        owners: dict[int, AscendSFAKVOffloadImpl] = {}
        for layer in self.compilation_config.static_forward_context.values():
            impl = getattr(layer, "impl", None)
            if not isinstance(impl, AscendSFAKVOffloadImpl):
                continue
            shared = impl.topk_indices_buffer
            if shared is None:
                continue
            key = shared.data_ptr()
            if impl.skip_topk:
                if key not in owners:
                    raise RuntimeError("fused_copy_sfa shared attention precedes its indexer owner")
                impl.lim_indexer_owner = owners[key]
            else:
                owners[key] = impl
        for layer_name in manager.offload_layer_names:
            layer = self.compilation_config.static_forward_context[layer_name]
            layer.impl.bind_copy_sfa_kv_cache(manager, layer_name)

    def profile_adaptive_verification(self) -> None:
        # Scope writable state to Core's timing loop, after graph capture.
        from vllm_ascend.models.deepseek_v41.calibration import C2Calibration

        calibration = C2Calibration.for_runner(self)
        if calibration is None:
            return super().profile_adaptive_verification()

        manager = self.adaptive_verification
        assert manager is not None and self.cudagraph_manager is not None
        self.model_state.c2_calibration = calibration
        try:
            # Run every step on every rank. Only filter once Core resolves
            # timings with the actual (unpadded) request count for each step.
            with self.step_timing.collect() as timings:
                for batch in manager.batches_to_profile(self.cudagraph_manager.captured_token_counts()):
                    self._dummy_run(**batch, skip_eplb=True)
        finally:
            self.model_state.c2_calibration = None
        manager.set_initial_cost_curves([sample for sample in timings if calibration.fits(sample.num_reqs)])

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        """Capture decoder and multimodal encoder graphs on Ascend."""
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            encoder_runner = getattr(self.model_state, "encoder_runner", None)
            encoder_manager = getattr(encoder_runner, "cudagraph_manager", None)
            if encoder_manager is not None and self.update_stream is not None:
                encoder_manager.update_stream = self.update_stream

        # EncoderRunner uses vLLM's generic graph_capture(), whose communicator
        # type check expects the CUDA symbol. Temporarily bind that symbol to
        # NPUCommunicator, as is already done for decoder ACL graph capture.
        with torch_cuda_wrapper(), communicator_switch():
            if "profile_only" not in inspect.signature(GPUModelRunner.capture_model).parameters:
                if profile_only:
                    raise NotImplementedError("Graph memory profiling is unavailable in this vLLM version.")
                size = super().capture_model()
            else:
                size = super().capture_model(profile_only=profile_only)
        if not profile_only:
            self._zero_null_block()
        return size

    # runtime_guard_step must stay INNER (below @torch.inference_mode()) so the
    # wave sync keeps running inside the inference-mode context.
    @torch.inference_mode()
    @runtime_guard_step
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        num_dummy_reqs: int | None = None,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ):
        if isinstance(mirror := getattr(self, "kv_connector", None), HostMirrorConnector):
            mirror.begin_execution(not dummy_run and not is_profile)

        # Preemption stores must complete before the parent updates states and
        # reuses or zeroes the preempted requests' physical KV cache blocks.
        if has_kv_transfer_group():
            kv_connector_metadata = scheduler_output.kv_connector_metadata
            assert kv_connector_metadata is not None
            get_kv_transfer_group().handle_preemptions(kv_connector_metadata)

        dump_forward = dummy_run or scheduler_output.total_num_scheduled_tokens > 0
        # Eager PrecisionDebugger is started only for real scheduler steps.
        # Graph dumping is already active from load_model(), so dummy forwards
        # only need to flush the graph dumper below without writing a step.
        if dump_forward and not dummy_run:
            self._start_dump_data(scheduled_tokens=scheduler_output.num_scheduled_tokens)

        self.model_state.kvpp_is_dummy_run = dummy_run or is_profile
        collective_draft = requires_collective_draft_step(self.vllm_config)
        skip_dp_metadata_sync = _should_skip_dp_metadata_sync(self.vllm_config, collective_draft)
        self.model_state.force_draft = collective_draft and skip_dp_metadata_sync and not is_profile
        if dummy_run and self.model_state.force_draft:
            scheduler_output.skip_drafts = False
        dp_coordination_context = skip_dp_coordination() if skip_dp_metadata_sync else nullcontext()
        profile_kwargs: dict[str, Any] = {"randomize_inputs": randomize_inputs}
        # v0.36.0's execute_model has no `num_dummy_reqs` parameter.
        if not vllm_version_is("0.36.0"):
            profile_kwargs["num_dummy_reqs"] = num_dummy_reqs
        forward_failed = True
        with dp_coordination_context:
            d2h_retire(self, getattr(scheduler_output, "preempted_req_ids", None))
            buffers = getattr(self, "input_buffers", None)
            dummy_buffers = buffers if dummy_run and hasattr(buffers, "dummy_batch_shape") else None
            previous_dummy_shape = dummy_buffers.dummy_batch_shape if dummy_buffers is not None else None
            try:
                if dummy_buffers is not None:
                    # Nested dummy forwards outside this path must not inherit a logical shape.
                    if self.pcp_manager is None and self.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE:
                        dummy_buffers.dummy_batch_shape = (
                            len(scheduler_output.num_scheduled_tokens),
                            scheduler_output.total_num_scheduled_tokens,
                        )
                    else:
                        dummy_buffers.dummy_batch_shape = None
                output = super().execute_model(
                    scheduler_output,
                    intermediate_tensors=intermediate_tensors,
                    dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    is_profile=is_profile,
                    context_len=context_len,
                    valid_dummy_state_slots=valid_dummy_state_slots,
                    **profile_kwargs,
                )
                forward_failed = False
            finally:
                if dummy_buffers is not None:
                    dummy_buffers.dummy_batch_shape = previous_dummy_shape
                finish_execution = getattr(self.model_state, "finish_execution", None)
                if finish_execution is not None:
                    finish_execution(failed=forward_failed)
        if not dummy_run and not is_profile:
            self._maybe_send_draft_kv(scheduler_output)
        self.model_state.kvpp_is_dummy_run = False
        if dummy_run and lmhead_tp_enable() and not is_profile and self.is_last_pp_rank:
            # Idle ranks join the same LMHead collective size as active ranks.
            if self.execute_model_state is None:
                raise RuntimeError(
                    "lmhead TP dummy join expects execute_model_state published by the upstream dummy execute_model."
                )
            dummy_indices = torch.zeros(
                self._get_lmhead_pad_size(self.execute_model_state),
                dtype=torch.int64,
                device=self.device,
            )
            self.model.compute_logits(self.execute_model_state.hidden_states[dummy_indices])
        self.kvpp.complete_forward()

        if dump_forward and dummy_run:
            self._finalize_dump_data(dump=False)

        return output

    def _maybe_send_draft_kv(self, scheduler_output: SchedulerOutput) -> None:
        """Write draft KV on P, then let D pull the exact allocated cache pages."""
        if not getattr(self, "pd_dspark_aux_layer_ids", ()) or not self.is_last_pp_rank:
            return
        connector, metadata = find_dspark_context_connector(
            get_kv_transfer_group(), scheduler_output.kv_connector_metadata
        )
        requests = getattr(metadata, "requests", {})
        if not any(getattr(req_meta, "dspark_context_generation", None) for req_meta in requests.values()):
            return
        state = self.execute_model_state
        if state is None or state.aux_hidden_states is None:
            if scheduler_output.total_num_scheduled_tokens:
                raise RuntimeError("P produced no target auxiliary states for an active remote DSpark request")
            return
        prefix_store = find_dspark_prefix_connector(get_kv_transfer_group(), scheduler_output.kv_connector_metadata)
        send_dspark_prefill_kv(
            self.speculator,
            state.input_batch,
            state.aux_hidden_states,
            requests,
            connector,
            self._dspark_prefill_progress,
            getattr(scheduler_output, "finished_req_ids", ()) or (),
            prefix_connector=prefix_store[0] if prefix_store is not None else None,
            prefix_metadata=prefix_store[1] if prefix_store is not None else None,
        )

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        """Override GPUModelRunner.profile_run for Ascend NPUs.
        When running moe models, we need an extra dummy run with mc2_tokens_capacity tokens to reserve
        necessary HCCL buffer for the MC2 operator before standard `profile_run`. Additionally, we set
        override_mrv2_in_profile_run to True to force moe load to be balanced when executing `profile_run`
        """
        sparse_cfg = self.ascend_config.sparse_kv_offload_config
        if sparse_cfg.enabled:
            allocate_kv_offload_topk_profile_buffers(self.get_kv_cache_spec(), self.vllm_config, sparse_cfg)
        profile_kwargs = {"randomize_inputs": randomize_inputs}
        mc2_tokens_capacity = get_mc2_tokens_capacity()
        global_tokens = self.max_num_tokens
        profile_tokens = get_pcp_profile_num_tokens(self.vllm_config, self.max_num_tokens, self.max_num_reqs)
        with override_mrv2_in_profile_run(True):
            if (
                mc2_tokens_capacity is not None
                and profile_tokens > mc2_tokens_capacity
                and select_moe_comm_method(mc2_tokens_capacity, self.vllm_config)
                in {MoECommType.MC2, MoECommType.FUSED_MC2}
            ):
                # Use a call-scoped bypass because skip_compiled would require runner-specific ForwardContext plumbing.
                with disable_compilation(self.get_model()):
                    self._dummy_run(
                        mc2_tokens_capacity,
                        skip_attn=True,
                        skip_eplb=True,
                        is_profile=True,
                        **profile_kwargs,
                    )
            self.max_num_tokens = profile_tokens
            try:
                super().profile_run(**profile_kwargs)
            finally:
                self.max_num_tokens = global_tokens

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        if not scheduler_output.kv_cache_block_copies:
            return super().update_requests(scheduler_output)
        with defer_grouped_kv_cache_copies(
            scheduler_output,
            getattr(self, "kv_cache_config", None),
            getattr(self, "kv_caches_by_layer", None),
            getattr(self, "replayssm_block_copy_tensors", None),
            getattr(self, "_cow_page_views", None),
        ):
            super().update_requests(scheduler_output)

    def gather_batch_req_state(self, scheduler_output: SchedulerOutput, dummy_run: bool):
        batch_state, uniform_token_count = super().gather_batch_req_state(scheduler_output, dummy_run)
        if self.pcp_manager is not None:
            batch_state = self.pcp_manager.prepare_pcp_batch_req_state(batch_state)

            if batch_state is not None and batch_state.prefill_runs_as_decode_np is not None:
                max_query_len = int(batch_state.num_scheduled_tokens.max())
                uniform_token_count = get_uniform_decode_token_count(
                    len(batch_state.req_ids),
                    batch_state.num_tokens,
                    max_query_len,
                    batch_state.decode_graph_eligible,
                )
        # The PD consumer recomputes the last prompt token as decode. A one-token
        # prompt has no computed prefix, so the upstream tail mask misses it.
        # Mark it before FlashMLA orders the batch so decode-only fused WoA/WoB can handle it.
        if (
            batch_state is not None
            and batch_state.has_prefill
            and getattr(getattr(self.vllm_config, "attention_config", None), "backend", None)
            is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
            and is_pd_decode_recompute_scheduler_enabled(self.vllm_config)
        ):
            new_tokens = batch_state.num_scheduled_tokens
            if batch_state.num_draft_tokens_np is not None:
                new_tokens = new_tokens - batch_state.num_draft_tokens_np
            single_token_prompt = (
                batch_state.is_prefilling_np
                & (batch_state.prefill_len_np == 1)
                & (batch_state.num_computed_prefill_tokens_np == 0)
                & (new_tokens == 1)
            )
            tail_mask = batch_state.prefill_runs_as_decode_np
            if single_token_prompt.any():
                batch_state = batch_state._replace(
                    prefill_runs_as_decode_np=(
                        single_token_prompt if tail_mask is None else tail_mask | single_token_prompt
                    ),
                )
        if self._target_uses_flashmla and batch_state is not None:
            # The backend order must precede derived inputs and graph dispatch.
            req_ids = batch_state.req_ids
            batch_state, uniform_token_count = prepare_flashmla_batch_req_state(batch_state, uniform_token_count)
            if (
                self.adaptive_verification is not None
                and batch_state.num_draft_tokens_np is not None
                and batch_state.req_ids != req_ids
            ):
                # Main's adaptive allocator keeps per-request arrays in batch order.
                manager = self.adaptive_verification
                _, _, budget = manager._batch_budget
                drafts = batch_state.num_draft_tokens_np
                manager._batch_budget = (drafts, batch_state.num_scheduled_tokens - drafts, budget)
        if self.pcp_manager is not None:
            cost_context_lens = None
            if (
                batch_state is not None
                and not dummy_run
                and self.pcp_manager.decode_balance_enabled
                and not (self.adaptive_verification is not None and scheduler_output.scheduled_spec_decode_tokens)
            ):
                # Read scheduler CPU counts in the final batch order. Async
                # speculation may make them optimistic, so they are used only
                # for planning cost. Input preparation keeps corrected device
                # lengths.
                cost_context_lens = self.req_states.num_computed_tokens_np[batch_state.idx_mapping_np]
            self.pcp_manager.set_dispatch_batch_req_state(batch_state, cost_context_lens)
        expert_offload.prepare_batch(self, batch_state)
        return batch_state, uniform_token_count

    def _check_finegrained_tp_graph_step(self, cg_mode: CUDAGraphMode) -> None:
        # Eager dispatch keeps per-rank token counts; the cross-DP o_proj/MLP exchanges would desync.
        if self._finegrained_tp_requires_graph and cg_mode == CUDAGraphMode.NONE:
            raise RuntimeError(
                "Fine-grained projection / MLP TP require every step on a captured graph: this step dispatched "
                "to eager, which desyncs the cross-DP HCCL collectives (mixed or oversized "
                "batch, a request-arrival step misclassified as prefill, or a full prefill "
                "scheduled locally — a request sent directly to the decode node)."
            )

    def supports_v2_triton_warmup(self) -> bool:
        """Whether the upstream generic Triton warmup can run on this runner.

        Upstream warmup requests prompt_logprobs=1, which lmhead TP cannot
        serve, and fine-grained TP must dispatch through a captured graph, so a
        plain dummy forward would not exercise the same path.

        LoRA is excluded for the same prompt-logprob reason: computing them runs
        a second compute_logits over every scheduled token, and the punica
        wrapper chooses the LoRA path from state cached by the previous step
        instead of the current batch. With adapters loaded only for the dummy
        runs, that second pass faults the device (ERR00100 on A2) inside the
        prompt-logprob chunking and aborts engine startup.
        """
        if getattr(self, "lora_config", None) is not None:
            return False
        if lmhead_tp_enable():
            return False
        return not self._finegrained_tp_requires_graph

    def prepare_padding_mask(self, num_tokens: int, num_tokens_after_padding: int) -> torch.Tensor:
        # EPLB and decoder replay also consume validity when MoE padding skipping is off.
        mask = self.input_buffers.is_padding[:num_tokens_after_padding]
        mask[:num_tokens].fill_(False)
        mask[num_tokens:].fill_(True)
        return mask

    def _prepare_inputs_impl(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
        """Shared implementation for GPUModelRunner.prepare_inputs on Ascend.

        npu attention backends need seq_lens_cpu to work, so we prepare
        seq_lens_cpu here.
        """
        self._check_finegrained_tp_graph_step(batch_desc.cg_mode)
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        graph_num_reqs = batch_desc.num_reqs
        global_graph_num_reqs = (
            self.pcp_manager.get_global_graph_num_reqs(batch_desc) if self.pcp_manager is not None else None
        )
        if global_graph_num_reqs is not None:
            graph_num_reqs = global_graph_num_reqs
            num_tokens_after_padding = global_graph_num_reqs * batch_desc.uniform_token_count
        assert num_tokens > 0

        req_ids = batch_req_state.req_ids

        self._update_seq_lens_cpu(scheduler_output, batch_req_state)

        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_copy_to_gpu(idx_mapping_np, device=self.device)
        num_reqs = len(req_ids)

        # The batch state already assembled the per-request draft counts in
        # batch order; reuse them for both build_attn_state and the logits path.
        num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
        num_valid_tokens = num_scheduled_tokens_np
        if num_draft_tokens_per_req is not None:
            num_valid_tokens = (num_scheduled_tokens_np - num_draft_tokens_per_req).astype(np.int32, copy=False)
        attn_state = build_attn_state(
            self.vllm_config,
            self.input_buffers.seq_lens_np,
            num_reqs,
            num_scheduled_tokens_np,
            num_valid_tokens,
            kv_cache_config=self.kv_cache_config,
        )

        if num_draft_tokens_per_req is None:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np: npt.NDArray[np.int32] = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(num_reqs + 1, device=self.device, dtype=torch.int32)
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
        else:
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_copy_to_gpu(cu_num_logits_np, device=self.device)

        adaptive_verification_manager = self.adaptive_verification
        adaptive_verification_active = (
            adaptive_verification_manager is not None and num_draft_tokens_per_req is not None
        )
        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        num_admitted_draft_tokens = None
        if adaptive_verification_active:
            num_scheduled_tokens_np, cu_num_logits_np = adaptive_verification_manager.compact_batch(
                num_draft_tokens_per_req, num_scheduled_tokens_np, cu_num_logits_np
            )
        # Get query_start_loc.
        # NOTE: For FULL mode we change +1 to +2 to reserve extra space for padding.
        # See _pad_query_start_loc_for_fia.
        # Inputs are still global here; eager PCP descriptors carry local counts.
        num_reqs_padded = max(num_reqs, graph_num_reqs or 0)
        query_start_loc_np: npt.NDArray[np.int32] = np.empty(self.max_num_reqs + 2, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
        # Pad for full CUDA graph mode.
        # Some attention backends like FA3 require query_start_loc to be non-decreasing.
        query_start_loc_np[num_reqs + 1 :] = num_tokens

        if batch_desc.cg_mode == CUDAGraphMode.FULL and not adaptive_verification_manager:
            # This is only required for vllm-ascend.
            query_start_loc_np, num_reqs_padded = self._pad_query_start_loc_for_fia(
                num_tokens_after_padding,
                num_reqs_padded,
                num_reqs,
                query_start_loc_np,
                batch_desc.cg_mode,
                graph_num_reqs,
                uniform_query_len=batch_desc.uniform_token_count,
            )

        query_start_loc = self.input_buffers.query_start_loc
        async_copy_to_gpu(query_start_loc_np, out=query_start_loc)

        if adaptive_verification_active:
            num_scheduled_draft_tokens = total_num_draft_tokens
            self._log_adaptive_verification_costs(adaptive_verification_manager, idx_mapping_np)
            reallocated = adaptive_verification_manager.reallocate_drafts(idx_mapping)
            cu_num_logits, query_start_loc, total_num_draft_tokens, num_admitted_draft_tokens = reallocated
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            logger.debug(
                "Adaptive verification budget: requests=%d, scheduled_drafts=%d, admitted_drafts=%d, "
                "padded_tokens=%d, graph_mode=%s",
                num_reqs,
                num_scheduled_draft_tokens,
                total_num_draft_tokens,
                num_tokens_after_padding,
                batch_desc.cg_mode,
            )

            # Non-fia backends skip padding query boundary when using adaptive verification
            if self.use_fia:
                self._sync_adaptive_fia_query_start_loc(
                    query_start_loc_np,
                    query_start_loc,
                    num_reqs,
                    num_scheduled_draft_tokens,
                    total_num_draft_tokens,
                )

        if self.use_fia and adaptive_verification_manager:
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                query_start_loc_np, num_reqs_padded = self._pad_adaptive_query_start_loc_for_fia(
                    num_tokens_after_padding,
                    num_reqs_padded,
                    num_reqs,
                    query_start_loc_np,
                )

            query_start_loc = self.input_buffers.query_start_loc
            async_copy_to_gpu(query_start_loc_np, out=query_start_loc)

        if num_draft_tokens_per_req is not None:
            expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                idx_mapping, total_num_logits, cu_num_logits, self.decode_query_len
            )

        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = query_start_loc[: num_reqs_padded + 1]
        self.eplb.set_batch_phase(batch_req_state.has_prefill)

        # Graph dispatch may classify a PD prompt-tail step as decode, but
        # its input still comes from all_token_ids rather than sampled tokens.
        # Keep input preparation tied to the actual prefill progress so the
        # prompt tail and MTP lookahead are populated even on a decode graph.
        if np.any(batch_req_state.num_computed_prefill_tokens_np < batch_req_state.prefill_len_np):
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
        if adaptive_verification_active and self.use_fia:
            self.input_buffers.seq_lens_np[:num_reqs] = seq_lens[:num_reqs].cpu().numpy()

        # Pad for full CUDA graph mode.
        self.input_buffers.seq_lens_np[num_reqs:] = 0

        dcp_local_seq_lens = None
        # Main computes DCP lengths in the inherited execute_model after PCP
        # partitioning (vLLM #55212).

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
        )

        # CPU upper bound on seq_lens (num_computed_tokens + num_scheduled_tokens).
        # Added by vLLM PR #40654 to avoid GPU->CPU sync for seq_lens.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np: npt.NDArray[np.int32] = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        if num_tokens_after_padding > num_tokens:
            self.input_buffers.input_ids[num_tokens:num_tokens_after_padding].zero_()
            self.input_buffers.positions[num_tokens:num_tokens_after_padding].zero_()
        input_batch = AscendInputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=num_admitted_draft_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=dcp_local_seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=self.prepare_padding_mask(num_tokens, num_tokens_after_padding),
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            # TODO: only populated for R-SWA (not supported yet).
            prompt_lens=prompt_lens,
            # extra attributes for ascend npus.
            seq_lens_np=self.input_buffers.seq_lens_np,
            attn_state=attn_state,
            **mamba_prefill_checkpoint_fields(scheduler_output, req_ids),
        )
        # vLLM main (#57980) dropped the module-level maybe_partition_pcp_batch
        # helper; PCPManager.partition_batch now takes the batch descriptor.
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)

        return input_batch

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> AscendInputBatch | InputBatch:
        # vLLM #56456 added num_active_loras to prepare_inputs on main; it
        # only feeds FastPrefillHelper, which this Ascend path does not use.
        if self.input_buffers.use_upstream_inputs:
            return super().prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
        return self._prepare_inputs_impl(scheduler_output, batch_req_state, batch_desc)

    def prepare_attn(self, input_batch):
        # Siblings share a RoPE position but need distinct KV slots. Apply any
        # tree position remapping first, then update RoPE exactly once from the
        # final positions for both tree and non-tree batches.
        result = super().prepare_attn(input_batch)
        # TODO(vllm-project/vllm#71940): [PATCH] Drop apply once execute_model does it. Update RoPE after remapping.
        if self.spec_tree is not None:
            self.spec_tree.apply(input_batch, dummy_run=False)
        update_cos_sin(input_batch.positions)
        return result

    def _lmhead_tp_max_num_logits(self) -> int:
        """Logits row capacity every rank agrees on (config-derived:
        ``max_num_reqs * decode_query_len``); drift desyncs and hangs."""
        return lmhead_tp_max_num_logits(self.max_num_reqs, self.decode_query_len)

    def _get_lmhead_pad_size(self, execute_model_state) -> int:
        pad_size = self._lmhead_tp_max_num_logits()
        if self.dcp_size == 1 and execute_model_state is not None:
            dp_sync = execute_model_state.dp_sync_state
            if dp_sync is not None:
                pad_size = min(pad_size, int(dp_sync.num_tokens_across_dp.max().item()))
        return pad_size

    def sample(self, hidden_states, input_batch, grammar_output):
        result = self._sample_impl(hidden_states, input_batch, grammar_output)
        # TODO(vllm-project/vllm#71940): [PATCH] Remove this wrapper when sample_tokens calls commit_spec_tree directly.
        if self.spec_tree is not None:
            self.speculator.commit_spec_tree(input_batch, result[1])
        return result

    def _sample_impl(self, hidden_states, input_batch, grammar_output):
        """Override GPUModelRunner.sample for lmhead TP: every rank must feed
        compute_logits the same row count — pad up to ``_lmhead_tp_max_num_logits()``
        and trim back; prompt_logprobs stays unsupported (same as V1)."""
        if not lmhead_tp_enable():
            return super().sample(hidden_states, input_batch, grammar_output)

        num_logits = input_batch.logits_indices.shape[0]
        capacity = getattr(self, "_lmhead_pad_size", None) or self._lmhead_tp_max_num_logits()
        # V1-style index pad: pad a private copy of the indices (input_batch keeps
        # the real ones; the V2 sampler gathers penalties by them) so one gather
        # feeds compute_logits the capacity rows; zero entries gather row 0.
        sample_indices = lmhead_tp_pad_rows(
            input_batch.logits_indices,
            capacity,
            "max_num_reqs * decode_query_len",
        )
        logits = self.model.compute_logits(hidden_states[sample_indices])
        logits = logits[:num_logits]
        if self.masked_token_ids is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))

        # A diffusion prefill has no logit rows even when a bitmask row arrived.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                # v0.36.0's rejection sampler takes no `num_drafts` argument.
                **({} if vllm_version_is("0.36.0") else {"num_drafts": None}),
            )

        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    @contextmanager
    def _runtime_idle_dp_context(self, enabled: bool):
        model_state = getattr(self, "model_state", None)
        if model_state is None:
            yield
            return
        previous = getattr(model_state, "is_runtime_idle_dp_run", False)
        model_state.is_runtime_idle_dp_run = enabled
        try:
            yield
        finally:
            model_state.is_runtime_idle_dp_run = previous

    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        is_idle_dp: bool = False,
        **kwargs,
    ):
        """Balanced dummy routing for adaptive-verification profiling; EPLB
        steps via ``step_eplb_after`` (#17233). The lmhead TP join lives in the
        ``execute_model`` tail — joining after ``super()._dummy_run`` deadlocks."""
        # An idle DP lockstep forward must keep recording: its experts
        # execute the tokens the other ranks dispatched, and gate-clearing
        # the forward would drop exactly that load from the rearrangement.
        recording_ctx = self.eplb.idle_dummy_recording() if is_idle_dp else nullcontext()
        # Adaptive verification profiles eager tail sizes after graph capture.
        # Use balanced dummy routing, as the initial memory profile does, so a
        # synthetic router hotspot cannot exhaust one EP rank during startup.
        profile_adaptive_tail = self.adaptive_verification is not None and context_len > 0
        if profile_adaptive_tail and self.ascend_config.xlite_graph_config.enabled:
            logger.warning_once(
                "Adaptive verification cost profiling with XLite enabled may "
                "produce inaccurate costs because balanced MoE profiling sets "
                "the profile-run marker, which makes XLite bypass its graph path."
            )
        load_balance_ctx = override_mrv2_in_profile_run(True) if profile_adaptive_tail else nullcontext()
        with (
            self._runtime_idle_dp_context(is_idle_dp),
            load_balance_ctx,
            recording_ctx,
        ):
            output = super()._dummy_run(
                num_tokens,
                *args,
                skip_attn=skip_attn,
                uniform_decode=uniform_decode,
                context_len=context_len,
                skip_eplb=True,
                is_profile=is_profile,
                **kwargs,
            )
        # Flush the dump window opened across dummy forwards without writing
        # data, so capture/profiling forwards do not leak into the first real
        # step (v1 parity: v1 finalizes with dump=False at the end of
        # _dummy_run).
        self._finalize_dump_data(dump=False)
        if not is_profile and not torch.npu.is_current_stream_capturing():
            self._zero_null_block()
        return output

    def initialize_spec_cpu_length_sync(self) -> None:
        """Initialize model-specific and draft length policies after attention setup."""
        initialize_cpu_lengths = getattr(self.model_state, "initialize_spec_cpu_length_sync", None)
        if callable(initialize_cpu_lengths):
            initialize_cpu_lengths(self)

        draft_backends = [group.backend for groups in getattr(self.speculator, "attn_groups", []) for group in groups]
        # FA3 consumes corrected device lengths. The full class name distinguishes
        # it from fa_v1 without importing the optional FA3 package.
        self._skip_fa3_cpu_length_sync = bool(draft_backends) and all(
            backend.full_cls_name() == ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")
            for backend in draft_backends
        )

    def _can_skip_spec_cpu_length_sync(self) -> bool:
        """Allow device lengths for supported speculative-decoding paths."""
        if self.sync_spec_pp_cpu_counts:
            return False

        if is_deepseek_v41(self.model_config.hf_config):
            spec = self.speculative_config
            transfer = self.vllm_config.kv_transfer_config
            colocated = transfer is None or (
                getattr(transfer, "kv_connector", None) == "AscendStoreConnector" and transfer.kv_role == "kv_both"
            )
            # Mixed colocated batches build FlashMLA Prefill gather ranges
            # on the host, including decode rows after draft rejection.
            return not (
                getattr(getattr(self.vllm_config, "attention_config", None), "backend", None)
                is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
                and spec is not None
                and spec.method == "dspark"
                and self.vllm_config.scheduler_config.async_scheduling
                and colocated
            )

        model_can_skip = getattr(getattr(self, "model_state", None), "can_skip_spec_cpu_length_sync", None)
        if callable(model_can_skip) and model_can_skip() is True:
            return True

        spec = self.speculative_config
        if (  # noqa: SIM103
            spec is not None
            and self.speculator is not None
            and spec.method == "dflash"
            and self.model_config.hf_text_config.model_type in ("glm_moe_dsa", "glm5_next_text")
            and spec.draft_model_config is not None
            and "DFlash2DraftModel" in (spec.draft_model_config.architectures or [])
        ):
            return True

        if (
            spec is not None
            and self.speculator is not None
            and spec.method == "dspark"
            and spec.draft_model_config is not None
            and {"MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"}.intersection(
                spec.draft_model_config.architectures or ()
            )
            and self.model_config.hf_text_config.model_type in ("minimax_m3_text", "minimax_m3_vl_text")
        ):
            # Flash's sparse target uses device lengths, but a mixed target
            # GQA backend still consumes the shared CPU length mirror.
            backends = [group.backend for groups in self.attn_groups for group in groups]
            return AscendFlashAttentionBackend in backends and all(
                backend is AscendFlashAttentionBackend
                or backend.get_name() in ("ASCEND_MINIMAX_M3_SPARSE", "ASCEND_MINIMAX_M3_SPARSE_INDEXER")
                for backend in backends
            )

        if getattr(self, "_skip_fa3_cpu_length_sync", False):
            architecture = getattr(self.model_config, "architecture", None)
            if architecture in QWEN_FA3_TARGETS:
                # Only this Qwen hybrid has been validated without the runner's CPU length snapshot.
                return (
                    architecture == "Qwen3_5ForConditionalGeneration"
                    and spec is not None
                    and spec.method == "dflash"
                    and spec.draft_model_config is not None
                    and bool(
                        {"DFlash2DraftModel", "LiLiCorrDraftModel"}.intersection(
                            spec.draft_model_config.architectures or ()
                        )
                    )
                    and isinstance(getattr(self, "model_state", None), MambaHybridModelState)
                    and self.vllm_config.kv_transfer_config is None
                )
            return True

        if spec is None or self.speculator is None or spec.method != "dspark" or spec.draft_model_config is None:
            return False

        parallel_config = self.parallel_config
        target = self.model_config.architecture
        draft_architectures = spec.draft_model_config.architectures or ()
        use_flashmla = getattr(self.speculator, "use_flashmla", False)
        glm_mla_draft = "Glm5DSparkForCausalLM" in draft_architectures and use_flashmla
        local_pair = (
            parallel_config.decode_context_parallel_size == 1
            and target
            in (
                "MiniMaxM3SparseForCausalLM",
                "MiniMaxM3SparseForConditionalGeneration",
                "GlmMoeDsaForCausalLM",
            )
            and ("Qwen3DSparkModel" in draft_architectures or glm_mla_draft)
        )
        supported_pair = (
            local_pair
            or (target == "GlmMoeDsaForCausalLM" and glm_mla_draft and _glm_dcp_uses_device_lengths(self))
            or (
                target == "KimiK31ForConditionalGeneration"
                and "K3DSparkModel" in draft_architectures
                and use_flashmla
                and _kimi_k31_uses_device_lengths(self)
            )
        )
        if not supported_pair:
            return False

        # Inspect the initialized draft backends instead of repeating selection
        # rules for hardware, Q dtype and KV dtype. Before set_attn, keep syncing.
        draft_backends = getattr(self.speculator, "attn_backends", {})
        # Keep unverified parallel, offload and adaptive paths on host counts.
        return (
            bool(draft_backends)
            and (all(backend is AscendFlashAttentionBackend for backend in draft_backends.values()) or use_flashmla)
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and not self.ascend_config.sparse_kv_offload_config.enabled
            and not spec.enable_adaptive_verification
        )

    def postprocess_sampled(
        self,
        idx_mapping,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc=None,
        draft_tokens=None,
    ):
        """Update device state and refresh exact CPU counts when required."""
        if (
            self.use_pp
            and not self.is_last_pp_rank
            and isinstance(self.model_state, MambaHybridModelState)
            and get_mamba_cache_mode(self.cache_config) == "align"
        ):
            # Deferred PP results belong to an older batch than input_block_tables.
            # Restore its rows before Mamba aligns the accepted recurrent state.
            # Postprocess skips -1 (freed/unsampled) rows; gather needs valid indices.
            self.block_tables.gather_block_tables(idx_mapping.clamp_min(0), idx_mapping.shape[0])
        with early_num_computed_tokens_copy(self):
            super().postprocess_sampled(
                idx_mapping,
                sampled_tokens,
                num_sampled,
                num_rejected,
                query_start_loc,
                draft_tokens,  # type: ignore[call-arg]
            )

    def postprocess_num_computed_tokens(self, input_batch: AscendInputBatch) -> None:
        super().postprocess_num_computed_tokens(input_batch)
        # Unsampled prefill chunks must also refresh the next step's snapshot.
        if self.sync_spec_pp_cpu_counts:
            self._copy_num_computed_tokens_to_cpu()

    def _copy_num_computed_tokens_to_cpu(self):
        if self._can_skip_spec_cpu_length_sync():
            return

        # Match this D2H and event with the consumer in _update_seq_lens_cpu.
        default_stream = torch.cuda.current_stream()
        assert self.num_computed_tokens_stream is not None
        assert self.num_computed_tokens_cpu is not None
        with torch.npu.stream(self.num_computed_tokens_stream):
            self.num_computed_tokens_stream.wait_stream(default_stream)
            self.num_computed_tokens_cpu.copy_(
                self.req_states.num_computed_tokens.gpu,
                non_blocking=True,
            )
            self.num_computed_tokens_event.record()

    def _sync_num_computed_tokens(self):
        """Block until the num_computed_tokens D2H copy has landed.

        Stable symbol contract: ``async_scheduling_metrics.yaml`` mounts
        ``async_scheduling_d2h_sync_handler`` on this method by qualified
        name, so renaming or inlining it silently drops the
        ``async_scheduling:d2h_sync_ms`` metric. Keep the yaml entry in
        sync when refactoring (``test_symbols_resolve`` in
        ``tests/ut/observability/test_ms_metrics_hook_specs.py`` fails
        first). Retire the method together with its yaml entry once the v2
        model runner pipeline is stable.
        """
        self.num_computed_tokens_event.synchronize()

    def _update_seq_lens_cpu(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
    ):
        req_ids = batch_req_state.req_ids
        req_id_to_index = self.req_states.req_id_to_index
        # PCP already consumes this NumPy counter, so update it in place.
        num_computed_tokens_cpu = self.req_states.num_computed_tokens_np

        # Wait for and consume the snapshot only when its producer runs.
        if (self.speculator is not None or self.sync_spec_pp_cpu_counts) and not self._can_skip_spec_cpu_length_sync():
            # Blocks CPU submission until D2H completes; may stall the async pipeline.
            self._sync_num_computed_tokens()
            cached_req_ids = scheduler_output.scheduled_cached_reqs.req_ids
            if cached_req_ids:
                cached_indices = np.fromiter(
                    (req_id_to_index[req_id] for req_id in cached_req_ids),
                    dtype=np.int64,
                    count=len(cached_req_ids),
                )
                d2h_num_computed_tokens_cpu = self.num_computed_tokens_cpu.numpy()
                num_computed_tokens_cpu[cached_indices] = d2h_num_computed_tokens_cpu[cached_indices]

        # Without a CPU consumer, retain the upstream optimistic upper bound.
        # prepare_pos_seq_lens still reads exact rejection-corrected NPU state.
        self.input_buffers.seq_lens_np[: len(req_ids)] = (
            num_computed_tokens_cpu[batch_req_state.idx_mapping_np] + batch_req_state.num_scheduled_tokens
        )

    def _pad_query_start_loc_for_fia(
        self,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        query_start_loc_np: np.ndarray,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_desc_num_reqs: int | None = None,
        uniform_query_len: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """
        This function is only designed to satisfied the constraint that when the layout is TND,
        the first dimension of `hidden_states` must equal the last element of `actual_seq_lengths_q`.
        """
        # TODO: need refactor later, related to vllm PR #34043 this pr delete func
        # relax_for_mixed_batch_cudagraphs, num_reqs no longer equals the actual number of requests.
        descriptor_num_reqs = batch_desc_num_reqs if batch_desc_num_reqs is not None else num_reqs_padded
        query_len = uniform_query_len or self.decode_query_len
        # This checks query lengths, not request phase: short prefills can also
        # match. Graph dispatch is responsible for excluding incompatible prefills.
        has_uniform_decode_query_lens = np.all(np.diff(query_start_loc_np[: num_reqs + 1]) == query_len)
        matches_uniform_decode_graph_shape = (
            has_uniform_decode_query_lens and num_tokens_padded == descriptor_num_reqs * query_len
        )
        if (
            cudagraph_runtime_mode == CUDAGraphMode.FULL
            and self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
            and not matches_uniform_decode_graph_shape
        ):
            num_reqs_padded = num_reqs
        else:
            # Preserve the captured request shape for uniform decode graphs.
            # GDN full graphs capture metadata at request granularity, so
            # collapsing all padded tokens into one request changes the graph
            # topology between capture and replay.
            num_reqs_padded = descriptor_num_reqs

        if has_uniform_decode_query_lens and num_tokens_padded == num_reqs_padded * query_len:
            # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
            assert num_reqs <= num_reqs_padded

            last_loc = query_start_loc_np[num_reqs]
            query_start_loc_np[num_reqs + 1 : num_reqs_padded + 1] = (
                np.arange(1, num_reqs_padded + 1 - num_reqs) * query_len + last_loc
            )
        else:
            # Mixed-batch case: num_reqs must equal num_reqs_padded
            assert num_reqs == num_reqs_padded

            # Insert a dummy request instead of setting query_start_loc[num_reqs] = num_tokens_padded directly
            query_start_loc_np[num_reqs_padded + 1] = num_tokens_padded
            num_reqs_padded = num_reqs_padded + 1

        return query_start_loc_np, num_reqs_padded

    def _start_dump_data(self, **kwargs) -> None:
        if self._msprobe is not None:
            self._msprobe.start(self.model, **kwargs)

    def _finalize_dump_data(self, **kwargs) -> None:
        if self._msprobe is not None:
            self._msprobe.finalize(**kwargs)

    @staticmethod
    def _log_adaptive_verification_costs(manager: Any, slots: np.ndarray) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        scheduled, non_draft, budget = manager._batch_budget
        capacities = scheduled
        base_tokens = int(non_draft.sum())
        confidence = manager._stale_confidences[manager._stale_idx].np[slots].astype(np.float64)
        num_reqs = len(capacities)
        valid = np.arange(manager.num_speculative_steps)[None, :] < capacities[:, None]
        scores = np.sort(np.cumprod(confidence, axis=1)[valid])[::-1]
        max_budget = min(len(scores), max(0, manager._max_total_logits - num_reqs * manager.num_bonus_tokens))
        accepted = np.concatenate(([0.0], np.cumsum(scores[:max_budget])))
        draft_cost, verify_cost = manager.cost_tables
        confidence_by_step = [
            float(confidence[valid[:, i], i].mean()) for i in range(confidence.shape[1]) if valid[:, i].any()
        ]
        logger.debug(
            "Adaptive verification costs: budget=%d/%d, base_tokens=%d, draft_ms=%.6f, "
            "verify_ms(zero/chosen/full)=%s, expected_accepted_drafts(chosen/full)=%s, "
            "mean_confidence_by_step=%s",
            budget,
            max_budget,
            base_tokens,
            float(draft_cost[num_reqs]),
            [float(verify_cost[base_tokens + n]) for n in (0, budget, max_budget)],
            [float(accepted[n]) for n in (budget, max_budget)],
            confidence_by_step,
        )

    @staticmethod
    def _sync_adaptive_fia_query_start_loc(
        query_start_loc_np: np.ndarray,
        query_start_loc: torch.Tensor,
        num_reqs: int,
        num_scheduled_draft_tokens: int,
        num_admitted_draft_tokens: int,
    ) -> None:
        # compact_batch already gives exact host boundaries for full and zero
        # budgets. Partial budgets may redistribute them on device.
        if 0 < num_admitted_draft_tokens < num_scheduled_draft_tokens:
            query_start_loc_np[: num_reqs + 1] = query_start_loc[: num_reqs + 1].cpu().numpy()
        query_start_loc_np[num_reqs + 1 :] = int(query_start_loc_np[num_reqs])

    def _pad_adaptive_query_start_loc_for_fia(
        self,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        query_start_loc_np: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Pad adaptive query boundary to the captured FULL graph request shape."""
        last_loc = int(query_start_loc_np[num_reqs])
        num_padding_tokens = num_tokens_padded - last_loc
        num_padding_reqs = num_reqs_padded - num_reqs
        assert num_padding_tokens >= 0 and num_padding_reqs >= 0

        if num_padding_reqs == 0:
            if num_padding_tokens > 0:
                query_start_loc_np[num_reqs + 1] = num_tokens_padded
                num_reqs_padded += 1
            return query_start_loc_np, num_reqs_padded

        cumulative_padding: npt.NDArray[np.int32] = (
            np.arange(1, num_padding_reqs + 1, dtype=np.int32) * num_padding_tokens // num_padding_reqs
        )
        query_start_loc_np[num_reqs + 1 : num_reqs_padded + 1] = last_loc + cumulative_padding
        return query_start_loc_np, num_reqs_padded


@contextmanager
def graph_manager_wrapper(model_runner):
    """Context manager to override graph manager."""
    original_graph_manager = vllm_model_runner.ModelCudaGraphManager

    def factory(  # type: ignore[misc]
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: Any = None,
        *,
        decode_query_lens: Mapping[int, int] | None = None,
    ):
        assert decode_query_lens is not None
        return ModelAclGraphManager(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            model_runner,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )

    try:
        vllm_model_runner.ModelCudaGraphManager = factory
        yield
    finally:
        vllm_model_runner.ModelCudaGraphManager = original_graph_manager


@contextmanager
def early_num_computed_tokens_copy(model_runner):
    # TODO: delete this context manager and its call site once device-side
    # tiling is integrated and all affected target/draft consumers can use
    # device-resident sequence lengths; the CPU snapshot is then unneeded.
    issue_copy = model_runner.speculator is not None or model_runner.sync_spec_pp_cpu_counts
    model_state = model_runner.model_state
    orig_postprocess_state = model_state.postprocess_state

    def _postprocess_state_after_early_copy(*args, **kwargs):
        nonlocal issue_copy
        if issue_copy:
            model_runner._copy_num_computed_tokens_to_cpu()
            issue_copy = False
        return orig_postprocess_state(*args, **kwargs)

    try:
        model_state.postprocess_state = _postprocess_state_after_early_copy
        yield
    finally:
        model_state.postprocess_state = orig_postprocess_state

    # Non-last PP stages receive rejections without owning a speculator.
    if issue_copy:
        model_runner._copy_num_computed_tokens_to_cpu()
