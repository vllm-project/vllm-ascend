#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
    DSparkSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend
from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    DSparkContextChunk,
    initialize_draft_context_chunk,
)
from vllm_ascend.utils import embedding_tp_enable, lmhead_tp_enable, lmhead_tp_max_num_logits, vllm_version_is
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    detect_draft_attn_architecture,
    install_ascend_dflash_input_preparation,
    prepare_draft_fia_lengths,
)
from vllm_ascend.worker.v2.spec_decode.draft_metadata import (
    active_draft_request_count,
    draft_metadata_request_count,
)
from vllm_ascend.worker.v2.spec_decode.dspark.aux_states import ProjectedDraftAuxStates
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.pcp_utils import (
    build_dspark_draft_config,
    prepare_replicated_draft_profile_inputs,
)


class AscendDSparkSpeculator(LmheadTPDraftSamplingMixin, DSparkSpeculator):
    _speculator_name = "DSpark"
    context_kv_only = False
    # DSpark samples via compute_draft_logits and never calls sample_draft, so
    # the mixin's speculator-level logits hook is not used; load_draft_model
    # wraps the draft model's compute_draft_logits to pad the LM-head input to
    # the group-agreed capacity and trim the logits back (no _sample_sequential
    # override, upstream sampling logic untouched).
    _lmhead_tp_sample_draft_supported = True

    def supports_batch_sharded_draft_logits(self) -> bool:
        # NPU draft-logits kernels index the cache by request state.
        return False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        vllm_config = build_dspark_draft_config(vllm_config)
        super().__init__(vllm_config, device)
        self._lmhead_tp_validate_draft_sampling()
        self.input_batch: InputBatch | None = None
        self._draft_metadata_num_reqs: int | None = None
        self.attn_architecture: str | None = None
        self.use_flashmla: bool = False
        self.use_a3_mla_sink: bool = False
        self._init_dcp()

    def _init_dcp(self) -> None:
        self.use_dcp = self.attn_vllm_config.parallel_config.decode_context_parallel_size > 1
        self.dcp_manager: DCPManager | None = None
        if not self.use_dcp:
            return
        self.dcp_manager = DCPManager(
            dcp_world_size=self.attn_vllm_config.parallel_config.decode_context_parallel_size,
            dcp_rank=get_dcp_group().rank_in_group,
            vllm_config=self.attn_vllm_config,
        )

    def configure_pcp_aux_projection(self) -> bool:
        """Called after model loading/set_attn and before any draft capture.
        The model checks its loaded projection method and weights. A quantized
        target can still use an unquantized auxiliary projection; the global
        quant_config does not describe the quantization of this particular layer.
        """
        if not getattr(self.model, "supports_pcp_local_aux_projection", False):
            return False
        self._pcp_aux_projection_enabled = True
        # Newer upstream FULL graphs read raw aux from this buffer and combine
        # them inside replay. PCP now stages combined states in hidden_states,
        # so freeze that graph branch off before capture. Raw/dummy fallbacks
        # still combine eagerly through the original _store_hidden_states.
        if hasattr(self, "_aux_staging"):
            self._aux_staging = None
        return True

    @torch.inference_mode()
    def project_pcp_aux_states(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        if not getattr(self, "_pcp_aux_projection_enabled", False):
            raise RuntimeError("PCP auxiliary projection was not configured before capture.")
        if isinstance(aux_hidden_states, ProjectedDraftAuxStates) or not aux_hidden_states:
            raise ValueError("Expected nonempty raw PCP auxiliary states.")
        shape = aux_hidden_states[0].shape
        if len(shape) != 2 or any(states.shape != shape for states in aux_hidden_states):
            raise ValueError("PCP auxiliary states must have the same padded [tokens, hidden] shape.")
        num_layers = len(self.model.model.target_layer_ids)
        if len(aux_hidden_states) != num_layers:
            raise ValueError("PCP auxiliary layer count does not match the draft projection.")
        with set_current_vllm_config(self.attn_vllm_config):
            # Preserve rank-local padding and the existing TP output gather.
            # TP peers must describe the SAME token rows, as in target PCP.
            result = self.model.combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))
        expected = (shape[0], self.hidden_states.shape[-1])
        if result.shape != expected:
            raise ValueError("Draft projection must return complete features for the same token rows.")
        return result.contiguous()

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        if isinstance(aux_hidden_states, ProjectedDraftAuxStates):
            if not getattr(self, "_pcp_aux_projection_enabled", False):
                raise RuntimeError("Received projected states without PCP projection configuration.")
            if getattr(self, "_aux_staging", None) is not None:
                raise RuntimeError("Raw auxiliary graph staging is still enabled.")
            context_states = aux_hidden_states.context_states
            if context_states.shape[0] < num_tokens or context_states.shape[1:] != self.hidden_states.shape[1:]:
                raise ValueError("Projected draft context has an invalid shape.")
            self.hidden_states[:num_tokens].copy_(context_states[:num_tokens])
            # Padded graph context slots never write KV, but initialize their
            # features as well instead of exposing stale rows to graph kernels.
            if num_graph_tokens > num_tokens:
                self.hidden_states[num_tokens:num_graph_tokens].zero_()
            return
        if num_graph_tokens:
            super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)
        else:
            # Older paired vLLM versions expose the original three-arg hook.
            super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states)

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        from vllm_ascend.ops.fused_moe.mega_moe_context import try_share_dspark_mega_moe_buffer

        try_share_dspark_mega_moe_buffer(
            target_model,
            model,
            self.vllm_config,
            getattr(self, "draft_model_config", None),
            context_kv_only=getattr(self, "context_kv_only", False),
        )
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        if hasattr(model, "configure_target_aux_hidden_capture"):
            model.configure_target_aux_hidden_capture(target_model)

        self._lmhead_tp_wrap_draft_logits(model)

        return model

    def _lmhead_tp_wrap_draft_logits(self, model: torch.nn.Module) -> None:
        """Pad/trim the DSpark draft LM head around its collectives.

        DSpark feeds its vocab-sharded draft LM head directly through
        ``compute_draft_logits`` (inside upstream ``_sample_sequential`` /
        ``_sample_sequential_topk``), which bypasses the mixin's
        speculator-level logits hook. Wrap the method instead of overriding the
        sampling loop: every rank feeds the group-agreed capacity
        (``max_num_reqs * num_speculative_steps``) into the LM-head
        collectives, then the logits are trimmed back to the real rows.
        """
        if not lmhead_tp_enable():
            return

        original = model.compute_draft_logits
        capacity = lmhead_tp_max_num_logits(self.max_num_reqs, self.num_speculative_steps)

        def aligned(hidden_states: torch.Tensor) -> torch.Tensor:
            num_logits = hidden_states.shape[0]
            if num_logits > capacity:
                raise ValueError(
                    f"lmhead TP DSpark draft rows ({num_logits}) exceed the group-agreed "
                    f"capacity ({capacity} = max_num_reqs * num_speculative_steps)."
                )
            padded = hidden_states
            if num_logits < capacity:
                # Zero rows carry no draft token; they are trimmed back off.
                padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, capacity - num_logits))
            return original(padded)[:num_logits]

        model.compute_draft_logits = aligned

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if self.speculative_config.enforce_eager:
            cudagraph_mode = CUDAGraphMode.NONE
        super().init_cudagraph_manager(cudagraph_mode)
        # The Ascend graph manager is patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # It needs this speculator to update full-graph params, so set it here.
        self.query_cudagraph_manager.speculator = self
        self.query_cudagraph_manager.update_stream = self.update_stream

    @torch.inference_mode()
    def get_draft_context_group_layout(self) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
        """Return the loaded draft's actual layer-to-cache-group mapping."""
        layer_names = self.model.get_draft_kv_cache_layer_names()
        group_ids = tuple(self.draft_kv_cache_group_ids)
        if self._layer_group_idx is None:
            if len(group_ids) != 1:
                raise ValueError("DSpark requires an explicit cache-group map for multiple draft KV groups")
            layer_group_ids = (group_ids[0],) * len(layer_names)
        else:
            if len(self._layer_group_idx) != len(layer_names):
                raise ValueError("DSpark cache-group map does not match the loaded draft layers")
            layer_group_ids = tuple(group_ids[index] for index in self._layer_group_idx)
        if not group_ids or not layer_group_ids:
            raise ValueError("DSpark context initialization requires loaded draft attention layers")
        block_sizes = {
            group_id: get_group_layout(self.kv_cache_config.kv_cache_groups[group_id]).block_size
            for group_id in group_ids
        }
        return group_ids, layer_group_ids, block_sizes

    @torch.inference_mode()
    def initialize_local_context(
        self,
        chunk: DSparkContextChunk,
        aux_hidden_states: torch.Tensor,
        draft_block_ids_by_group: Mapping[int, Sequence[int]],
    ) -> None:
        """Write this P worker's draft KV for a chunk of prompt auxiliary states.

        The feature tensor never leaves P. Run between the target prefill and
        MemFabric read notification, then synchronize before the draft pages
        may be read or reused.
        """
        if self.attn_architecture != "MLA" or self.use_dcp:
            raise ValueError("P-side DSpark prompt initialization requires MLA without DCP")
        parallel = self.attn_vllm_config.parallel_config
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise ValueError("P-side DSpark prompt initialization does not support context parallelism")
        expected_layers = get_eagle3_aux_layers_from_config(self.speculative_config)
        descriptor = chunk.descriptor
        if (
            not expected_layers
            or descriptor.aux_layer_ids != tuple(expected_layers)
            or descriptor.hidden_size != self.vllm_config.model_config.get_hidden_size()
            or descriptor.prompt_tokens > self.max_model_len
        ):
            raise ValueError("P-side DSpark context does not match the loaded target/draft schema")
        if aux_hidden_states.dtype != torch.bfloat16 or tuple(aux_hidden_states.shape) != (
            chunk.num_tokens,
            descriptor.feature_width,
        ):
            raise ValueError("P-side DSpark context must contain ordered BF16 auxiliary features")
        group_ids, layer_group_ids, block_sizes_by_group = self.get_draft_context_group_layout()
        block_ids = {group_id: tuple(draft_block_ids_by_group[group_id]) for group_id in group_ids}
        with set_current_vllm_config(self.attn_vllm_config):
            initialize_draft_context_chunk(
                self.model,
                chunk,
                aux_hidden_states.to(device=self.device),
                draft_group_ids=group_ids,
                draft_block_ids_by_group=block_ids,
                block_sizes_by_group=block_sizes_by_group,
                layer_group_ids=layer_group_ids,
                device=self.device,
            )

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        # Initialize the draft attention backend with its PCP=1 config.
        with set_current_vllm_config(self.attn_vllm_config):
            assert kernel_block_sizes is not None or vllm_version_is("0.34.0"), (
                "kernel_block_sizes is required by vLLM main"
            )
            super().set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                **({} if vllm_version_is("0.34.0") else {"kernel_block_sizes": kernel_block_sizes}),
            )
            self._context_slot_mappings = self._context_slot_mappings.to(torch.int32)  # type: ignore[has-type]
            # npu needs attn_backends to update full graph params in run_fullgraph.
            attn_backends: dict[str, type[AttentionBackend]] = {}
            active_layer_names = self.draft_attn_layer_names
            for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
                layer_names = kv_cache_group_spec.layer_names
                if active_layer_names is not None:
                    # Preserve cache-group order so captured graph tasks and
                    # runtime metadata stay aligned.
                    layer_names = [name for name in layer_names if name in active_layer_names]

                layer_type = cast(type[Any], AttentionLayerBase)
                attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)

                for layer_name in layer_names:
                    attn_backends[layer_name] = attn_layers[layer_name].get_attn_backend()

            self.attn_backends = attn_backends
            self.attn_architecture, self.use_flashmla, self.use_a3_mla_sink = detect_draft_attn_architecture(
                self.attn_groups, inspect_mla_builders=vllm_version_is("0.34.0") or not self.context_kv_only
            )
            install_ascend_dflash_input_preparation()

    def _prepare_draft_dcp_metadata_inputs(
        self, num_reqs: int, num_reqs_padded: int, step: int
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        is_prefilling = torch.zeros(num_reqs_padded, dtype=torch.bool, device="cpu")
        needs_host_lengths = not self.use_flashmla if self.attn_architecture == "MLA" else self.use_dcp
        if getattr(self, "use_a3_mla_sink", False) or not needs_host_lengths:
            return None, is_prefilling

        seq_lens_cpu, _ = prepare_draft_fia_lengths(self, num_reqs, num_reqs_padded)
        return seq_lens_cpu, is_prefilling

    # Graph capture builds metadata from the padded request shape.
    def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
        assert self.input_batch is not None
        num_reqs = active_draft_request_count(self)
        assert 0 <= num_reqs <= num_reqs_padded, "draft requests exceed graph capacity"
        num_tokens_padded = num_reqs_padded * self.num_query_per_req
        # GQA and MLA supply both values inside _build_attn_metadata.
        seq_lens_cpu, is_prefilling = None, None
        if self.attn_architecture not in ("GQA", "MLA"):
            seq_lens_cpu, is_prefilling = self._prepare_draft_dcp_metadata_inputs(
                num_reqs, num_reqs_padded, self.num_query_per_req
            )
        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                num_tokens_padded,
                is_prefilling=is_prefilling,
                seq_lens_cpu=seq_lens_cpu,
                attn_state=AscendAttentionState.ChunkedPrefill,
                parallel_config=self.attn_vllm_config.parallel_config,
            ),
        ):
            # vLLM main (#56181) replaced _build_draft_attn_metadata with
            # _build_uniform_attn_metadata (BatchExecutionDescriptor).
            batch_desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens_padded,
                num_reqs=num_reqs_padded,
            )
            attn_metadata = super()._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=self.num_query_per_req,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=self.num_query_per_req,
                causal=self._group_causal,
            )

        return [attn_metadata]

    def _build_uniform_attn_metadata(
        self,
        batch_desc: BatchExecutionDescriptor,
        num_reqs: int,
        num_query_per_req: int,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        # propose() discards this result for FULL replay. The graph manager
        # refreshes A3 schedules through build_draft_attn_metadatas instead.
        if batch_desc.cg_mode == CUDAGraphMode.FULL and getattr(self, "use_a3_mla_sink", False):
            return None

        if (
            batch_desc.cg_mode == CUDAGraphMode.FULL
            and num_reqs == getattr(self, "_draft_metadata_num_reqs", None)
            and isinstance(getattr(self, "query_cudagraph_manager", None), DFlashAclGraphManager)
        ):
            if self.attn_backends and all(
                backend is DeepseekV41CacheBackend for backend in self.attn_backends.values()
            ):
                # FULL replay builds the metadata it consumes using the padded graph shape.
                return None
        return super()._build_uniform_attn_metadata(
            batch_desc=batch_desc,
            num_reqs=num_reqs,
            num_query_per_req=num_query_per_req,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=step,
            causal=causal,
            dcp_local_seq_lens=dcp_local_seq_lens,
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
    ) -> dict[str, Any] | None:
        """Build Ascend draft metadata through the upstream attention hook."""
        if self.attn_architecture not in ("GQA", "MLA"):
            # Non-MLA/GQA (e.g. SFA) delegates straight to upstream without
            # Ascend CPU-side DCP preparation.
            return super()._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=query_start_loc_np,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=step,
                causal=causal,
                dcp_local_seq_lens=dcp_local_seq_lens,
            )

        num_reqs_padded = batch_desc.num_reqs or num_reqs
        # The draft forward may process padded inputs outside FULL graphs, but
        # attention only consumes the tokens owned by real requests there.
        num_tokens = batch_desc.num_tokens if batch_desc.cg_mode == CUDAGraphMode.FULL else int(query_start_loc_np[-1])
        seq_lens_cpu, is_prefilling = self._prepare_draft_dcp_metadata_inputs(num_reqs, num_reqs_padded, step)
        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                num_tokens,
                is_prefilling=is_prefilling,
                seq_lens_cpu=seq_lens_cpu,
                attn_state=AscendAttentionState.ChunkedPrefill,
                parallel_config=self.attn_vllm_config.parallel_config,
            ),
        ):
            attn_metadata = super()._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=query_start_loc_np,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=step,
                causal=causal,
                dcp_local_seq_lens=dcp_local_seq_lens,
            )
        if batch_desc.cg_mode == CUDAGraphMode.FULL and attn_metadata is not None:
            # FULL replay uses the captured padded Q, so FIA needs cumulative
            # query lengths through every padded request slot.
            self._update_draft_attn_metadata(attn_metadata, num_reqs_padded)
        return attn_metadata

    def _update_draft_attn_metadata(self, attn_metadata, num_reqs_padded):
        """Match padded Q lengths and align KV rows only for the FIA backend."""
        query_lens_list = [(i + 1) * self.num_query_per_req for i in range(num_reqs_padded)]
        for layer_name, metadata in attn_metadata.items():
            if getattr(metadata, "external_flashmla", None) is not None:
                continue
            decode_metadata = metadata.decode if self.attn_architecture == "MLA" else metadata
            decode_metadata.actual_seq_lengths_q = query_lens_list
            # Backend subclasses can use different metadata contracts (e.g.
            # device-length CANN FlashAttn). Restrict KV trimming to FIA itself.
            if self.attn_backends[layer_name] is not AscendAttentionBackend:
                continue
            # The builder may append a synthetic request for the padded Q tail.
            # Uniform Q already covers that tail, so discard its extra KV row.
            decode_metadata.seq_lens_list = decode_metadata.seq_lens_list[:num_reqs_padded]
            decode_metadata.seq_lens = decode_metadata.seq_lens[:num_reqs_padded]
            decode_metadata.seq_lens_cpu = decode_metadata.seq_lens_cpu[:num_reqs_padded]
            if decode_metadata.block_tables is not None:
                decode_metadata.block_tables = decode_metadata.block_tables[:num_reqs_padded]
        return attn_metadata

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
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        # PCP restores global requests for the replicated draft, whereas the
        # target DP sync describes its rank-local batch. Negotiate draft
        # capacity independently for PCP.
        sync_state = None if self.pcp_manager is not None else dp_sync_state
        if dummy_run and skip_attn_for_dummy_run:
            # Profiling runs the draft with its own query token count, which
            # can differ from the target batch. Let forward_context coordinate
            # the actual draft counts instead of reusing the target DP state.
            # TODO: Drop the sync_state reset once main2main includes upstream vLLM
            # #54856 (facd9a74a1), which resets the profiling DP counts.
            sync_state = None
            input_batch, last_hidden_states, aux_hidden_states = prepare_replicated_draft_profile_inputs(
                input_batch, last_hidden_states, aux_hidden_states, self.input_buffers
            )
        if sync_state is not None and not is_profile and (lmhead_tp_enable() or embedding_tp_enable()):
            # Fine-grained vocabulary collectives need the same query pass on
            # active and idle DP peers. The runner discards local K=0 drafts.
            if getattr(sync_state, "skip_drafts", False):
                num_speculative_tokens = 0
            elif num_speculative_tokens == 0:
                num_speculative_tokens = None
        self.input_batch = input_batch
        assert self.input_batch is not None
        # Upstream trims DP dummy draft requests before selecting its graph,
        # while input_batch still describes the padded target batch. Replay
        # metadata must use the same count without mutating the target batch.
        num_draft_reqs = input_batch.num_reqs
        if dummy_run and sync_state is not None:
            num_draft_reqs = min(num_draft_reqs, sync_state.num_reqs)
        is_prefilling = torch.from_numpy(self.input_batch.is_prefilling_np)
        with (
            draft_metadata_request_count(self, num_draft_reqs),
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                self.max_num_tokens,
                is_prefilling,
                parallel_config=self.attn_vllm_config.parallel_config,
            ),
        ):
            draft_tokens = super().propose(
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
        return draft_tokens
