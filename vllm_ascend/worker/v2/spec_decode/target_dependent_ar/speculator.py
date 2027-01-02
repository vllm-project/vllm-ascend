# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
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
import logging
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_dcp_group
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import (
    draft_config_context,
    get_ascend_config,
    xlite_draft_aclgraph_enabled,
)
from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import CPKVScope
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadata
from vllm_ascend.attention.dsa_v1 import AscendDSABackend, AscendDSAMetadata
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.compilation.updatable_graph import ContextSource, SharedSource
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.ops.linear_op import OProjRowParallelOp
from vllm_ascend.utils import model_supports_dcp
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.sparse_kv_offload import SparseKVOffloadMetadata

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

logger = logging.getLogger(__name__)


class AscendTargetDependentARSpeculator(LmheadTPDraftSamplingMixin, TargetDependentARSpeculator):
    """Shared Ascend spec-decode loop for AscendEagle/AscendMTPSpeculator.

    GQA, MLA, DSA, and SFA draft decode state share one path. The current MTP path
    uses the draft attention backend recorded by ``set_attn``.

    MLA DCP supplies per-step graph lengths through the parameter source
    and forwards rotary ``positions`` into build_attn_metadata. GQA drafts
    retain TP head sharding and a complete sequence cache under target DCP.
    DSA and SFA manage their draft state in their metadata builders.
    """

    model_state: "AscendModelState"
    # Cache builder metadata for FIA parameter updates during UpdatableGraph replay.
    draft_graph_replay_metadata: dict[str, Any] | None = None

    def supports_batch_sharded_draft_logits(self) -> bool:
        # NPU draft-logits kernels index the cache by request state.
        return False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        """Override the upstream __init__ for Ascend NPUs.

        Ascend attention-metadata building needs more information (e.g.
        seq_lens_cpu from input_batch), so we replace input_buffers with
        AscendInputBuffers after super().__init__.
        """
        super().__init__(vllm_config, device)
        self._lmhead_tp_validate_draft_sampling()

        self.attn_architecture: str | None = None
        self.attn_backend: type[AttentionBackend] | None = None
        self.draft_vllm_config = self._create_draft_vllm_config()
        self._init_dcp()

        del self.input_buffers
        # AscendInputBuffers has extra `seq_lens_cpu` attribute.
        # so reinitialize input_buffers here.
        self.input_buffers: AscendInputBuffers = AscendInputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )

        # when in decode phase of eagle speculator, we need some value in
        # draft model's input_batch. so we keep a reference here.
        self.input_batch: InputBatch | None = None
        self._eplb_source_is_padding: torch.Tensor | None = None
        self._eplb_dummy_run = False
        self._sparse_kv_offload_metadata = SparseKVOffloadMetadata(
            enabled=get_ascend_config().sparse_kv_offload_config.enabled,
            num_steps=self.num_speculative_steps,
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )

    def _init_dcp(self) -> None:
        self.dcp_size = self.draft_vllm_config.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_manager: DCPManager | None = None
        if not self.use_dcp:
            return
        self.dcp_manager = DCPManager(
            dcp_world_size=self.draft_vllm_config.parallel_config.decode_context_parallel_size,
            dcp_rank=get_dcp_group().rank_in_group,
            vllm_config=self.draft_vllm_config,
        )

    @draft_config_context()
    def _create_draft_vllm_config(self) -> VllmConfig:
        """Build the runtime config the way V1's proposer does: validate the
        target-derived config, then swap in the draft model config without
        re-validating it."""
        self._xlite_draft_aclgraph = xlite_draft_aclgraph_enabled(self.vllm_config)
        source_parallel_config = self.vllm_config.parallel_config
        parallel_config = replace(
            source_parallel_config,
            pipeline_parallel_size=1,
            decode_context_parallel_size=(
                source_parallel_config.decode_context_parallel_size
                if model_supports_dcp(self.draft_model_config)
                else 1
            ),
        )
        draft_config = replace(
            self.vllm_config,
            parallel_config=parallel_config,
            cache_config=replace(self.vllm_config.cache_config),
        )
        # V1 parity: swap in the draft model config after validation —
        # re-validating would reject the dense head (fine-grained TP is MoE-only).
        draft_config.model_config = self.draft_model_config
        # replace() used to re-run post_init's is_moe_model recompute; mirror it.
        draft_config.parallel_config.is_moe_model = self.draft_model_config.is_moe
        if self._xlite_draft_aclgraph:
            draft_config.compilation_config = self._build_draft_compilation_config()
        return draft_config

    def _build_draft_compilation_config(self):
        """Draft-only graph capture policy for xlite full mode.

        In full mode the xlite target is eager (``cudagraph_mode=NONE`` and
        ``model_config.enforce_eager=True``), which also zeroes the global graph
        capture sizes. The draft model is an ordinary AR speculator and runs
        compiled with ``FULL_AND_PIECEWISE``: decode passes plus the captured
        draft prompt-prefill graph (query length ``num_spec+1`` for the draft
        prefill step), avoiding eager draft prefill on long prompts. The target
        keeps its eager execution because its graph manager is built with the
        target's ``NONE`` mode. This policy is automatic; no user switch is added.
        """
        from copy import copy as shallow_copy

        from vllm.config.compilation import decode_cudagraph_capture_grid

        target_comp = self.vllm_config.compilation_config
        draft_comp = shallow_copy(target_comp)
        scheduler_config = self.vllm_config.scheduler_config
        max_num_seqs = scheduler_config.max_num_seqs
        query_lens = self.vllm_config.get_decode_cudagraph_query_lens(self.num_speculative_steps + 1)
        decode_sizes = list(target_comp.decode_cudagraph_capture_request_sizes or [])
        if not decode_sizes:
            decode_sizes = decode_cudagraph_capture_grid(max_num_seqs)
        # One-token draft decodes use the request-count grid up to max_num_seqs.
        draft_req_sizes = decode_cudagraph_capture_grid(max_num_seqs)
        prefill_sizes = list(target_comp.prefill_cudagraph_capture_token_sizes or [])
        token_sizes = {n * q for q, max_reqs in query_lens.items() for n in decode_sizes if n <= max_reqs}
        token_sizes.update(draft_req_sizes)
        token_sizes.update(prefill_sizes)
        max_tokens = min(max(token_sizes, default=1), scheduler_config.max_num_batched_tokens)
        draft_comp.mode = CompilationMode.VLLM_COMPILE
        draft_comp.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        draft_comp.cudagraph_capture_sizes = sorted(token_sizes)
        draft_comp.max_cudagraph_capture_size = max_tokens
        draft_comp.decode_cudagraph_capture_request_sizes = decode_sizes
        draft_comp.max_decode_cudagraph_capture_requests = max(decode_sizes, default=0)
        draft_comp.max_decode_cudagraph_capture_tokens = max_tokens
        draft_comp.prefill_cudagraph_capture_token_sizes = prefill_sizes
        draft_comp.max_prefill_cudagraph_capture_tokens = max(prefill_sizes, default=0)
        # Mirror Ascend's PIECEWISE FX splits (see platform._setup_compile_backend):
        # split at attention ops so compiled pieces can be replayed per batch.
        draft_comp.use_breakable_cudagraph = False
        draft_comp.splitting_ops = None
        parallel_config = self.vllm_config.parallel_config
        draft_comp.set_splitting_ops_for_v1(
            all2all_backend=parallel_config.all2all_backend,
            data_parallel_size=parallel_config.data_parallel_size,
        )
        draft_comp.splitting_ops = list(draft_comp.splitting_ops or []) + [
            "vllm::mla_forward",
            "vllm::dsa_forward",
            "vllm::dsa_v41_forward",
            "vllm::minimax_m3_sparse_forward",
            "vllm::minimax_m3_fused_sparse_forward",
            "vllm::glm5next_kda_forward_with_output",
            "vllm::step5_sparse_attention_forward",
        ]
        draft_comp.__dict__.setdefault("_xlite_draft_aclgraph", True)
        logger.info(
            "xlite full: draft ACL graph capture enabled (mode=%s, decode_req_sizes=%d, max_tokens=%d)",
            draft_comp.cudagraph_mode.name,
            len(decode_sizes),
            max_tokens,
        )
        return draft_comp

    @property
    def attn_vllm_config(self) -> VllmConfig:
        # Preserve upstream attention settings without mutating shared config.
        attn_config = copy(super().attn_vllm_config)
        attn_config.parallel_config = self.draft_vllm_config.parallel_config
        return attn_config

    # TODO: Remove this method once vllm-project/vllm#53458 or an
    # equivalent upstream fix is merged.
    def _maybe_remove_d2t(self, draft_model: torch.nn.Module) -> None:
        """Drop the identity d2t mapping of a full-vocab EAGLE3 draft."""
        if self.method != "eagle3":
            return
        target_vocab_size = self.draft_model_config.get_vocab_size()
        draft_vocab_size = draft_model.config.draft_vocab_size
        if draft_vocab_size == target_vocab_size:
            draft_model.draft_id_to_target_id = None

    @staticmethod
    def _restore_draft_attention_output_width(model: torch.nn.Module) -> None:
        """Restore full attention output width for drafts using OProj TP.

        Upstream derives Attention.num_output_heads from o_proj.tp_size for
        replicated-Q support. OProjRowParallelOp still expects all local heads and
        shards them across the OTP group itself.
        """
        for module in model.modules():
            o_proj = getattr(module, "o_proj", None)
            attn = getattr(module, "attn", None)
            if o_proj is None or attn is None:
                continue
            if not isinstance(getattr(o_proj, "custom_op", None), OProjRowParallelOp):
                continue
            if not hasattr(attn, "num_output_heads") or not hasattr(attn, "num_heads"):
                continue
            head_size = getattr(attn, "head_size_v", getattr(attn, "head_size", None))
            if head_size is None:
                continue
            if attn.num_heads * head_size != o_proj.input_size:
                continue
            attn.num_output_heads = attn.num_heads

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        if self.vllm_config.parallel_config.pipeline_parallel_size > 1:
            # The draft runs on the last PP stage without an encoder cache.
            # Set this before profiling so compiled inputs stay consistent.
            self.supports_mm_inputs = False

    @draft_config_context()
    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        target_config = self.vllm_config
        loading_config = copy(target_config)
        loading_config.parallel_config = self.draft_vllm_config.parallel_config
        if getattr(self, "_xlite_draft_aclgraph", False):
            # Model construction (and @support_torch_compile) must see the draft
            # model config (enforce_eager=False) and the draft compilation policy.
            loading_config.model_config = self.draft_vllm_config.model_config
            loading_config.compilation_config = self.draft_vllm_config.compilation_config
        self.vllm_config = loading_config
        try:
            # Upstream passes the draft ModelConfig separately to the loader,
            # so the active VllmConfig can still identify the target runner.
            with mrv2_draft_routing_context(self.draft_vllm_config):
                draft_model = super().load_draft_model(
                    target_model,
                    target_attn_layer_names,
                )
        finally:
            self.vllm_config = target_config
        if getattr(self, "method", None) in ("eagle", "eagle3"):
            self._restore_draft_attention_output_width(draft_model)
        # Weight post-processing can determine the final quantization type.
        self.draft_vllm_config.model_config.__dict__["draft_moe_quant_types"] = {
            layer.layer_name: layer.quant_type
            for layer in draft_model.modules()
            if isinstance(layer, AscendRoutedExperts)
        }
        self._maybe_remove_d2t(draft_model)
        return draft_model

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        draft_config = getattr(self, "draft_vllm_config", None)
        draft_graph_mode = getattr(
            getattr(draft_config, "compilation_config", None), "cudagraph_mode", CUDAGraphMode.NONE
        )
        if self.speculative_config.enforce_eager:
            cudagraph_mode = CUDAGraphMode.NONE
        elif getattr(self, "_xlite_draft_aclgraph", False) and draft_graph_mode != CUDAGraphMode.NONE:
            # xlite full mode: the target manager stays NONE (eager xlite model),
            # the draft managers use the draft's own capture policy/config.
            cudagraph_mode = draft_graph_mode
        saved_config = getattr(self, "vllm_config", None)
        swap_config = (
            saved_config is not None
            and getattr(self, "_xlite_draft_aclgraph", False)
            and cudagraph_mode != CUDAGraphMode.NONE
            and draft_graph_mode != CUDAGraphMode.NONE
        )
        if swap_config:
            self.vllm_config = draft_config
        try:
            with mrv2_draft_routing_context(self.draft_vllm_config):
                super().init_cudagraph_manager(cudagraph_mode)
        finally:
            if swap_config:
                self.vllm_config = saved_config
        assert self.prefill_cudagraph_manager is not None
        assert self.decode_cudagraph_manager is not None
        # The Ascend graph managers are patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # They need this speculator to update full-graph params, so set it here.
        self.prefill_cudagraph_manager.speculator = self
        self.decode_cudagraph_manager.speculator = self
        self.prefill_cudagraph_manager.update_stream = self.update_stream
        self.decode_cudagraph_manager.update_stream = self.update_stream

    def set_eplb_state(self, eplb_state: Any) -> None:
        super().set_eplb_state(eplb_state)
        if eplb_state.allgather_record_tensor is None:
            return
        # Only graph-external phase hooks update draft source validity.
        if self._eplb_source_is_padding is None:
            self._eplb_source_is_padding = torch.ones_like(self.input_buffers.is_padding)
        model_state = eplb_state.model_states[hash_config_cached(self.speculative_config.draft_model_config)]
        for layer in model_state.model.moe_layers:
            layer.eplb_state.allgather_source_is_padding = self._eplb_source_is_padding

    def on_prefill_begin(self, num_reqs: int) -> None:
        super().on_prefill_begin(num_reqs)
        hisparse_pcp = getattr(self, "hisparse_pcp_connector", None)
        if hisparse_pcp is not None:
            hisparse_pcp.prepare_draft_prefill()
        source_mask = getattr(self, "_eplb_source_is_padding", None)
        if source_mask is not None:
            source_mask.fill_(True)
            if not self._eplb_dummy_run and self.input_batch is not None:
                num_tokens = self.input_batch.num_tokens_after_padding
                source_mask[:num_tokens].copy_(self.input_batch.is_padding[:num_tokens])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        super().on_multi_step_decode_begin(num_reqs)
        hisparse_pcp = getattr(self, "hisparse_pcp_connector", None)
        if hisparse_pcp is not None:
            hisparse_pcp.prepare_draft_decode()
        source_mask = getattr(self, "_eplb_source_is_padding", None)
        if source_mask is not None:
            source_mask.fill_(True)
            if not self._eplb_dummy_run:
                source_mask[:num_reqs].fill_(False)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: Any = None,
        num_speculative_tokens: int | None = None,
    ):
        """Override GPU EagleSpeculator.propose for Ascend NPUs,
        because npu attention metadata needs more information,
        we need to cache input_batch, so we can use it later in
        generate_draft.
        """
        self.input_batch = input_batch
        if self.enable_adaptive_verification and dummy_run and input_batch.num_computed_tokens_np.any():
            # Only adaptive cost profiling supplies a nonzero context_len on
            # this dummy propose path. Core's set_dummy_context() clamps it and
            # stores the applied context in num_computed_tokens_np (otherwise
            # all zeros). It updates the batch lengths, but not Ascend's CPU
            # buffer, which still holds query lengths; add the missing context.
            # TODO: Remove this workaround once FIA tiling is lowered and no
            # longer needs host-side sequence lengths.
            assert isinstance(self.target_input_buffers, AscendInputBuffers)
            self.target_input_buffers.seq_lens_cpu[: input_batch.num_reqs].add_(
                torch.from_numpy(input_batch.num_computed_tokens_np[: input_batch.num_reqs])
            )
        self._eplb_dummy_run = dummy_run
        # PCP can change the draft prefill token layout and uniform decode
        # shape. Negotiate its DP agreement instead of reusing the target's.
        sync_state = None if self.pcp_manager is not None else dp_sync_state
        # TODO: Remove this workaround once the supported vLLM version preserves
        # uniform query lengths when rebuilding idle DP dummy batches:
        # https://github.com/vllm-project/vllm/pull/64878.
        # Graphs can be disabled without setting enforce_eager on the drafter.
        # Eager dispatch only needs the agreed padded token count.
        if (
            dummy_run
            and sync_state is not None
            and sync_state.uniform_token_count is not None
            and (
                self.enable_adaptive_verification
                or self.speculative_config.enforce_eager
                or self.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            )
        ):
            sync_state = replace(sync_state, uniform_token_count=None)
        self.draft_graph_replay_metadata = None
        with (
            torch_gather_wrapper(),
            self._lmhead_pad_size_context(
                sync_state,
                capture_num_reqs=input_batch.num_reqs if self.dp_size == 1 else None,
            ),
        ):
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                sync_state,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

    @staticmethod
    def _get_draft_prefill_metadata(attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """Keep draft MLA and DSA queries within the target's real decode rows.

        FULL target graphs include query offsets for padded requests. Outside
        FULL graphs, draft attention slices its query to the real token count,
        so padding requests must have zero query length.
        Copy only the changed metadata: target graph updates still need the
        original padded offsets, while KV slots and sequence lengths stay shared.
        """
        draft_metadata = attn_metadata.copy()
        for name, metadata in attn_metadata.items():
            if isinstance(metadata, AscendDSAMetadata):
                # FULL target padding can give an empty PCP rank nonzero offsets and valid req_metadata.
                if metadata.num_prefills or metadata.num_actual_tokens == 0:
                    continue
                # A local decode shard can still belong to a global prefill.
                if isinstance(metadata, AscendDSAPCPMetadata) and metadata.pcp_has_global_prefill:
                    continue
                req = metadata.req_metadata
                # In decode-only batches, num_decodes includes padding. Compare host counts to avoid an NPU sync.
                if req is None or req.num_actual_reqs == metadata.num_decodes:
                    continue
                # DSA MTP uses SWA only. Padded requests have zero KV length, so
                # keep the SAS tiling and prevent zeroing beyond the real Q rows.
                draft_metadata[name] = copy(metadata)
                draft_metadata[name].req_metadata = copy(req)
                draft_metadata[name].req_metadata.query_start_loc = req.query_start_loc.clamp(
                    max=metadata.num_actual_tokens
                )
                continue

            if not isinstance(metadata, AscendMLAMetadata) or metadata.decode is None:
                continue
            query_ends = metadata.decode.actual_seq_lengths_q
            if not query_ends or query_ends[-1] <= metadata.num_decode_tokens:
                continue
            draft_metadata[name] = copy(metadata)
            draft_metadata[name].decode = copy(metadata.decode)
            draft_metadata[name].decode.actual_seq_lengths_q = [
                min(end, metadata.num_decode_tokens) for end in query_ends
            ]
        return draft_metadata

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        # Use the draft attention config while retaining the target's physical PCP size.
        with set_current_vllm_config(self.attn_vllm_config):
            super().set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes=kernel_block_sizes,
            )
            # Share the stable buffer updated in place for each proposal, including graph padding.
            model_state.draft_idx_mapping = self.idx_mapping

            # Use the first executable draft attention layer as the architecture
            # discriminator and cache it for ACL graph parameter updates.
            self.attn_backend = _get_graph_update_backend(self.attn_groups)
        from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend

        if issubclass(self.attn_backend, AscendDSABackend):
            self.attn_architecture = "DSA"
        elif issubclass(self.attn_backend, AscendMLABackend):
            self.attn_architecture = "MLA"
        elif issubclass(self.attn_backend, (AscendSFABackend, AscendSFAIndexerBackend)):
            self.attn_architecture = "SFA"
        elif issubclass(self.attn_backend, AscendQSABackend):
            self.attn_architecture = "QSA"
        elif self.attn_backend is AscendFlashAttentionBackend:
            self.attn_architecture = "CANN_FLASH_ATTN"
        elif issubclass(self.attn_backend, AscendAttentionBackend):
            self.attn_architecture = "GQA"
        elif self.attn_backend.full_cls_name() == (
            "vllm_ascend.attention.flash_attention_v3",
            "AscendFlashAttentionBackend",
        ):
            self.attn_architecture = "FA3"
        else:
            raise ValueError(f"Unsupported attention backend: {self.attn_backend}")

    def capture(self) -> None:
        self._eplb_dummy_run = True
        logger.info("Capturing model for speculator...")
        # Keep dummy hidden-state indexing in bounds.
        self.last_token_indices.zero_()
        # Dummy draft steps must not write KV through stale request block IDs.
        self.idx_mapping.fill_(-1)

        # Capture the prefill routine (model forward + compute_logits +
        # sample).
        # For FULL graphs, the entire routine is recorded as one graph.
        # For PIECEWISE, only the model's compiled regions are captured
        # and the rest (compute_logits, gumbel_sample) runs eagerly.
        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)
        self.on_prefill_begin(self.max_num_reqs)
        with (
            build_attn_metadata_wrapper(),
        ):
            self.prefill_cudagraph_manager.capture(
                self._prefill,
                self.model_state,
                self.target_input_buffers,
                self.block_tables,
                self.target_attn_groups,
                self.kv_cache_config,
                progress_bar_desc="Capturing prefill CUDA graphs",
                pcp_manager=self.pcp_manager,
            )
        self.on_prefill_end(self.max_num_reqs)

        # A prefill producer can keep a multi-step drafter but verify no drafts.
        verification_width = self.vllm_config.num_spec_tokens_for_verification
        if verification_width <= 1:
            return

        # Match runtime dispatch: fused graph for in-place metadata updates,
        # otherwise keep the existing merged multi-step decode graph.
        assert self.decode_cudagraph_manager is not None
        self.on_multi_step_decode_begin(self.max_num_reqs)
        decode_fn = self._fused_multi_step_decode if self.supports_decode_metadata_update else self._multi_step_decode
        with (
            build_attn_metadata_wrapper(),
        ):
            self.decode_cudagraph_manager.capture(
                decode_fn,
                self.model_state,
                self.input_buffers,
                self.block_tables,
                self.attn_groups,
                self.kv_cache_config,
                progress_bar_desc="Capturing decode CUDA graphs",
            )
        self.on_multi_step_decode_end(self.max_num_reqs)

    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Upstream uses the target config to build its forward context, including
        # during graph capture. Supply the draft config to the routing hook only.
        with mrv2_draft_routing_context(self.draft_vllm_config):
            return super()._run_model(
                num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode, mm_inputs
            )

    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        num_speculative_steps: int | None = None,
    ) -> None:
        """Run upstream decode with the Ascend LM head padding context."""
        with self._lmhead_pad_size_context(capture_num_reqs=num_reqs):
            super()._decode(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor | None = None,
        num_speculative_steps: int | None = None,
    ) -> None:
        """Minimal override to handle the merged multi-step graph in FULL mode.

        In FULL mode the captured graph already contains all speculative
        steps, so ``run_fullgraph`` is called once instead of once per
        step. GQA/MLA build the shared first-step layout before replay.
        PIECEWISE / NONE retain the complete upstream decode loop.
        """
        self.draft_graph_replay_metadata = None
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert self.decode_cudagraph_manager is not None
            if self.attn_architecture in ("GQA", "MLA"):
                # The merged graph contains the decode loop. Prepare its
                # host metadata once, without executing an upstream step.
                # The build hook applies Ascend updates and caches the result.
                self._build_uniform_attn_metadata(
                    batch_desc=batch_desc,
                    num_reqs=num_reqs,
                    num_query_per_req=1,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=1,
                )
            self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            return
        # vLLM #60335 added `num_speculative_steps` on main.
        super()._multi_step_decode(
            num_reqs,
            skip_attn,
            batch_desc,
            num_tokens_across_dp,
            seq_lens_cpu_upper_bound,
            num_speculative_steps,
        )

    def _build_drafter_attn_metadata(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        for_capture: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        attn_metadata, slot_mappings = super()._build_drafter_attn_metadata(
            input_batch, attn_metadata, slot_mappings, cg_mode, for_capture
        )
        # Avoid clamping offsets for target-only DSA layers.
        draft_metadata = {
            name: metadata for name, metadata in attn_metadata.items() if name in self.draft_attn_layer_names
        }
        if cg_mode == CUDAGraphMode.FULL:
            # Preserve the target's padded query offsets for FULL replay.
            self.draft_graph_replay_metadata = draft_metadata
        else:
            attn_metadata = self._get_draft_prefill_metadata(draft_metadata)
        return attn_metadata, slot_mappings

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
    ) -> None:
        # Draft prefill reuses target metadata, but the target metadata may
        # also contain target-only attention layers (e.g. GDN layers).
        if attn_metadata is not None and self.draft_attn_layer_names is not None:
            attn_metadata = {
                name: metadata for name, metadata in attn_metadata.items() if name in self.draft_attn_layer_names
            }

        # Runtime dummy sampling must fit the outer DP bound; keep the padded
        # forward token count and capture descriptor's request count unchanged.
        pad_size = getattr(self, "_lmhead_pad_size", None)
        if pad_size is not None and self._eplb_dummy_run:
            num_reqs = min(num_reqs, pad_size)
        with self._lmhead_pad_size_context(capture_num_reqs=num_reqs):
            # vLLM main forwards `skip_sample` so the drafter KV stays in sync
            # without sampling when num_speculative_tokens == 0.
            super()._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )

    def _build_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        query_start_loc_np: np.ndarray,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
        slot_mappings: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Build Ascend draft metadata for uniform and explicit query layouts."""
        assert self.input_batch is not None
        seq_lens_cpu = None
        if self.use_dcp:
            num_reqs_padded = batch_desc.num_reqs or num_reqs
            seq_lens_cpu = self._calc_next_seq_lens_cpu(
                self._get_seq_lens_cpu(num_reqs_padded), num_reqs, num_reqs_padded, step
            )

        # Upstream's uniform builder calls self._build_attn_metadata, so this
        # single hook also covers graph capture and eager draft decode.
        offload_kwargs = self._sparse_kv_offload_metadata.build_kwargs(
            self.input_batch, self.model_state, num_reqs, batch_desc, query_start_loc_np, step
        )
        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                batch_desc.num_tokens,
                seq_lens_cpu=seq_lens_cpu,
                draft_index=step,
                parallel_config=self.draft_vllm_config.parallel_config,
                offload_kwargs=offload_kwargs,
            ),
        ):
            attn_metadata = super()._build_attn_metadata(
                num_reqs,
                batch_desc,
                query_start_loc_np,
                seq_lens_cpu_upper_bound,
                step,
                causal,
                dcp_local_seq_lens,
                slot_mappings,
            )
        if attn_metadata is not None:
            for metadata in attn_metadata.values():
                if metadata is None:
                    continue
                metadata.attn_state = AscendAttentionState.DecodeOnly
            # Only draft decode steps (step > 0) update CPU-side lengths.
            # Step 0 is draft prefill and skips this decode update.
            if step > 0 and not self.supports_decode_metadata_update:
                self._update_decode_attn_metadata(attn_metadata, step, num_reqs)
        if step > 0 and batch_desc.cg_mode == CUDAGraphMode.FULL:
            self.draft_graph_replay_metadata = attn_metadata
        return attn_metadata

    def _update_decode_attn_metadata(
        self, attn_metadata: dict[str, Any] | None, step: int, num_reqs: int | None = None
    ):
        """Update per-step decode attention metadata on Ascend."""
        if attn_metadata is None:
            return

        # These backends have no host-side FIA lengths to patch.
        if self.attn_architecture in ("DSA", "SFA", "QSA", "FA3", "CANN_FLASH_ATTN"):
            return

        attn_meta = next(iter(attn_metadata.values()))
        num_reqs_padded = attn_meta.seq_lens_cpu.shape[0]
        seq_lens_cpu = self._get_seq_lens_cpu(num_reqs_padded)
        if num_reqs is None:
            num_reqs = num_reqs_padded
        next_seq_lens_cpu = self._calc_next_seq_lens_cpu(seq_lens_cpu, num_reqs, num_reqs_padded, step)

        dcp_local_seq_lens_cpu = None
        if self.use_dcp:
            assert self.dcp_manager is not None
            dcp_local_seq_lens_cpu = self.dcp_manager.prepare_dcp_local_seq_lens_cpu(next_seq_lens_cpu)

        query_lens_list = [i for i in range(1, num_reqs_padded + 1)]
        seq_lens_list = next_seq_lens_cpu.tolist()
        for metadata in attn_metadata.values():
            if hasattr(metadata, "decode"):
                decode_metadata = metadata.decode
            else:
                decode_metadata = metadata
            decode_metadata.seq_lens_list = seq_lens_list
            decode_metadata.actual_seq_lengths_q = query_lens_list
            if dcp_local_seq_lens_cpu is not None:
                assert self.dcp_manager is not None
                parallel_config = self.draft_vllm_config.parallel_config
                decode_metadata.update_dcp_seq_lens_cpu(
                    next_seq_lens_cpu,
                    dcp_local_seq_lens_cpu,
                    torch.ones_like(next_seq_lens_cpu),
                    dcp_size=parallel_config.decode_context_parallel_size,
                    dcp_rank=self.dcp_manager.dcp_world_rank,
                    cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
                )

            metadata.seq_lens_cpu.copy_(next_seq_lens_cpu)

    def build_param_source(
        self,
        num_reqs_padded: int,
        draft_attn_metadata: dict[str, Any],
        is_draft_model_prefill: bool,
        *,
        num_tokens: int | None = None,
    ) -> ContextSource | SharedSource:
        if self.use_dcp and self.attn_architecture == "MLA" and is_draft_model_prefill:
            return ContextSource(draft_attn_metadata)
        return SharedSource(
            self.build_fia_params(num_reqs_padded, draft_attn_metadata, is_draft_model_prefill, num_tokens=num_tokens)
        )

    # TODO: Move build_fia_params and build_fia_params_dcp out of the
    # speculator into the attention backend's graph-parameter helpers.
    def build_fia_params(
        self,
        num_reqs_padded: int,
        draft_attn_metadata: dict[str, Any],
        is_draft_model_prefill: bool,
        *,
        num_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Build all draft steps' FIA parameters for a single graph update."""
        if self.use_dcp and self.attn_architecture == "MLA":
            return self.build_fia_params_dcp(num_reqs_padded, draft_attn_metadata, is_draft_model_prefill)
        if is_draft_model_prefill:
            prefill_fia_params: list[dict[str, Any]] = []
            for layer_name, metadata in draft_attn_metadata.items():
                is_mla = isinstance(metadata, AscendMLAMetadata)
                prefill_metadata = metadata.decode if is_mla else metadata
                assert prefill_metadata is not None

                prefill_fia_params.append(
                    {
                        "layer_name": layer_name,
                        "actual_seq_lengths": prefill_metadata.actual_seq_lengths_q,
                        "actual_seq_lengths_kv": prefill_metadata.seq_lens_list,
                        "actual_seq_qlen": prefill_metadata.actual_seq_lengths_q,
                        "actual_seq_kvlen": prefill_metadata.seq_lens_list,
                        "block_table": prefill_metadata.block_table if is_mla else metadata.block_tables,
                    }
                )
            return prefill_fia_params
        # The cached first-step metadata already has zeroed padding rows.
        # Active lengths include step 1, so later steps add only step - 1.
        first_step_seq_lens = next(iter(draft_attn_metadata.values())).seq_lens_cpu.tolist()
        query_start_loc = list(range(1, num_reqs_padded + 1))
        fia_params: list[dict[str, Any]] = []
        for step in range(1, self.num_speculative_steps):
            seq_lens = [
                min(seq_len + step - 1, self.max_model_len) if seq_len > 0 else 0 for seq_len in first_step_seq_lens
            ]
            for layer_name in self.draft_attn_layer_names:
                fia_params.append(
                    {
                        "layer_name": layer_name,
                        "actual_seq_lengths": query_start_loc,
                        "actual_seq_lengths_kv": seq_lens,
                        "actual_seq_qlen": query_start_loc,
                        "actual_seq_kvlen": seq_lens,
                        "block_table": draft_attn_metadata[layer_name].block_tables,
                    }
                )
        return fia_params

    def build_fia_params_dcp(
        self,
        num_reqs_padded: int,
        draft_attn_metadata: dict[str, Any],
        is_draft_model_prefill: bool,
    ) -> list[dict[str, Any]]:
        """Build MLA DCP draft decode attention parameters."""
        assert self.dcp_manager is not None
        assert not is_draft_model_prefill
        parallel_config = self.draft_vllm_config.parallel_config
        # Keep global lengths until each step has been advanced, then partition.
        first_step_seq_lens = next(iter(draft_attn_metadata.values())).seq_lens_cpu.tolist()
        fia_params: list[dict[str, Any]] = []
        for step in range(1, self.num_speculative_steps):
            seq_lens = [
                min(seq_len + step - 1, self.max_model_len) if seq_len > 0 else 0 for seq_len in first_step_seq_lens
            ]
            kv_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
            local_kv_lens = get_dcp_local_seq_lens(
                kv_lens_cpu,
                dcp_size=parallel_config.decode_context_parallel_size,
                dcp_rank=self.dcp_manager.dcp_world_rank,
                cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
            ).tolist()
            for layer_name in self.draft_attn_layer_names:
                metadata = draft_attn_metadata[layer_name]
                if metadata.decode is None or metadata.external_flashmla is not None:
                    continue
                params = {
                    "layer_name": (layer_name, CPKVScope.FULL),
                    "actual_seq_kvlen": local_kv_lens,
                }
                fia_params.append(params)
        return fia_params

    def _calc_next_seq_lens_cpu(self, seq_lens_cpu, num_reqs, num_reqs_padded, step):
        # NOTE(drslark) to achieve fully alignment with vllm, `num_rejected` should be subtracted from `seq_lens`
        # to avoid extra sync overhead, `v2` is currently aligned with NPU `v1` only

        # follows the logic in `prepare_eagle_decode` and `update_eagle_inputs`
        next_seqs_cpu = torch.clamp(seq_lens_cpu[:num_reqs_padded] + step, max=self.max_model_len)
        next_seqs_cpu[num_reqs:].fill_(0)
        return next_seqs_cpu

    def _get_seq_lens_cpu(self, num_reqs_padded: int) -> torch.Tensor:
        """Return the target sequence lengths for the padded graph batch.

        ``input_batch.seq_lens_np`` can contain only the active requests.
        During full-graph capture the draft batch can be padded to a larger
        graph batch, so using that compact view produces a tensor that is too
        short for ``num_reqs_padded``. The target input buffer owns the same
        sequence lengths and retains the storage required by the padded graph
        batch.
        """
        assert isinstance(self.target_input_buffers, AscendInputBuffers)
        return self.target_input_buffers.seq_lens_cpu[:num_reqs_padded]


# TODO Remove this patch when cann fix the gather bug.
# NOTE(Ronald1995): torch.gather will pollute the cache such as self.input_buffers.positions
# the bug is reported to huawei CANN team, but not fixed yet.
# NOTE(drslark): make a temporary patch only for `torch.gather`
_original_gather = torch.gather


def gather(input, dim, index, *, sparse_grad=False, out=None):
    if out is None:
        return _original_gather(input, dim, index, sparse_grad=sparse_grad)
    out[:] = _original_gather(input, dim, index, sparse_grad=sparse_grad)
    return out


@contextmanager
def torch_gather_wrapper():
    """Context manager to override torch.gather for Ascend NPUs."""
    original_gather = torch.gather
    try:
        torch.gather = gather
        yield
    finally:
        torch.gather = original_gather
