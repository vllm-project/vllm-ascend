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
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_dcp_group
from vllm.logger import logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
    DSparkSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    DSparkContextChunk,
    initialize_draft_context_chunk,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import lmhead_tp_enable, lmhead_tp_max_num_logits
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    detect_draft_attn_architecture,
    install_ascend_dflash_input_preparation,
)
from vllm_ascend.worker.v2.spec_decode.draft_metadata import prepare_draft_fia_lengths, update_draft_attn_metadata
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.pcp_utils import prepare_replicated_draft_profile_inputs


class AscendDSparkSpeculator(LmheadTPDraftSamplingMixin, DSparkSpeculator):
    # Cache builder metadata for FIA parameter updates during UpdatableGraph replay.
    draft_graph_replay_metadata: dict[str, Any] | None = None
    _eplb_source_is_padding: torch.Tensor | None = None
    _eplb_dummy_run = False

    _speculator_name = "DSpark"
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
        super().__init__(vllm_config, device)
        if not self.context_kv_only:
            self._lmhead_tp_validate_draft_sampling()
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
            self.draft_model_config,
            context_kv_only=self.context_kv_only,
        )
        self._warn_on_fused_mc2_draft_eplb(target_model, model)
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        if hasattr(model, "configure_target_aux_hidden_capture"):
            model.configure_target_aux_hidden_capture(target_model)

        self._lmhead_tp_wrap_draft_logits(model)

        return model

    def _warn_on_fused_mc2_draft_eplb(self, target: torch.nn.Module, draft: torch.nn.Module) -> None:
        # TODO: Remove once #27565 fixes stacked NZ writeback during expert migration.
        draft_hf = getattr(self.draft_model_config, "hf_config", None)
        if self.context_kv_only or getattr(draft_hf, "architectures", None) != ["DeepseekV41DSparkModel"]:
            return
        layers = getattr(draft, "moe_mlp_layers", ())
        if not layers or not self.vllm_config.speculative_config.draft_enable_eplb:
            return
        config = get_ascend_config()
        if (
            config.eplb_config.mode != "dynamic"
            or config.enable_fused_mc2 != 1
            or get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.FUSED_OR_CAPACITY
        ):
            return
        # CANN MegaMoE can already store each expert separately on A3.
        for layer in layers:
            if not layer.enable_eplb:
                continue
            routed = getattr(layer.experts, "routed_experts", layer.experts)
            weight = getattr(routed, "w13_weight", None)
            if (
                isinstance(weight, torch.Tensor)
                and weight.ndim == 3
                and weight.dtype in (torch.bfloat16, torch.float16)
            ):
                break
        else:
            return
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

        if any(isinstance(m, AscendRoutedExperts) and m.quant_type == QuantType.W4A8 for m in target.modules()):
            logger.warning_once(
                "DeepSeek V4.1 DSpark on A3 with a W4A8 target and dynamic draft EPLB: "
                "without the fix in https://github.com/vllm-project/vllm-ascend/pull/27565, "
                "expert migration with enable_fused_mc2=1 may reduce draft token acceptance. "
                "Set enable_fused_mc2 to 0 in --additional-config if your build lacks the fix. "
                "If your build includes the fix, you can keep enable_fused_mc2=1."
            )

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
        if not lmhead_tp_enable() or self.context_kv_only:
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
        block_sizes = {group_id: self.kv_cache_config.kv_cache_groups[group_id].block_size for group_id in group_ids}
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
        kernel_block_sizes: list[int],
    ) -> None:
        with set_current_vllm_config(self.attn_vllm_config):
            # Model loading has already restored the backbone tag. Reapply the draft
            # tag so builder selection accounts for replicated queries even when PCP > 1.
            with set_model_tag("dspark_head"):
                super().set_attn(
                    model_state,
                    kv_cache_config,
                    block_tables,
                    target_input_buffers,
                    target_attn_groups,
                    kernel_block_sizes=kernel_block_sizes,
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
                self.attn_groups
            )
            install_ascend_dflash_input_preparation()

    def _prepare_draft_dcp_metadata_inputs(self, num_reqs: int, num_reqs_padded: int) -> torch.Tensor | None:
        needs_host_lengths = not self.use_flashmla if self.attn_architecture == "MLA" else self.use_dcp
        if getattr(self, "use_a3_mla_sink", False) or not needs_host_lengths:
            return None
        seq_lens_cpu, _ = prepare_draft_fia_lengths(self, num_reqs, num_reqs_padded)
        return seq_lens_cpu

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
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        # The draft forward may process padded inputs outside FULL graphs, but
        # attention only consumes the tokens owned by real requests there.
        num_tokens = batch_desc.num_tokens if batch_desc.cg_mode == CUDAGraphMode.FULL else int(query_start_loc_np[-1])
        # Preserve pre-refactor behavior: prepare draft lengths and attention state
        # in every mode for GQA and MLA, but only for FULL replay on sparse backends.
        if self.attn_architecture in ("GQA", "MLA") or batch_desc.cg_mode == CUDAGraphMode.FULL:
            seq_lens_cpu = self._prepare_draft_dcp_metadata_inputs(num_reqs, num_reqs_padded)
            attn_state = AscendAttentionState.ChunkedPrefill
        else:
            # Keep the upstream length bound and leave the attention state unset.
            seq_lens_cpu = None
            attn_state = None
        transform_model_metadata = getattr(getattr(self, "model_state", None), "with_idle_dp_attn_metadata", None)
        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                num_tokens,
                seq_lens_cpu=seq_lens_cpu,
                attn_state=attn_state,
                parallel_config=self.attn_vllm_config.parallel_config,
                transform_model_metadata=transform_model_metadata,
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
        if self.attn_architecture not in ("GQA", "MLA"):
            return attn_metadata
        if batch_desc.cg_mode == CUDAGraphMode.FULL and attn_metadata is not None:
            # FULL replay uses the captured padded Q, so FIA needs cumulative
            # query lengths through every padded request slot.
            self._update_draft_attn_metadata(attn_metadata, num_reqs_padded)
            self.draft_graph_replay_metadata = attn_metadata
        return attn_metadata

    _update_draft_attn_metadata = update_draft_attn_metadata

    def set_eplb_state(self, eplb_state: Any) -> None:
        super().set_eplb_state(eplb_state)
        if eplb_state.allgather_record_tensor is None:
            return
        # The captured graph reads this address. Keep it separate from attention padding.
        if self._eplb_source_is_padding is None:
            self._eplb_source_is_padding = torch.ones_like(self.input_buffers.is_padding)
        draft = eplb_state.model_states[hash_config_cached(self.speculative_config.draft_model_config)]
        for layer in draft.model.moe_layers:
            layer.eplb_state.allgather_source_is_padding = self._eplb_source_is_padding

    def _prepare_eplb_forward(self, num_unpadded_tokens: int) -> None:
        super()._prepare_eplb_forward(num_unpadded_tokens)
        mask = self._eplb_source_is_padding
        if mask is None:
            return
        # Idle ranks can have nonempty DSpark queries. Exclude only their source
        # rows before replay so local experts still count real routes from peers.
        if self._eplb_dummy_run:
            mask.fill_(True)
        else:
            mask[:num_unpadded_tokens].copy_(self.input_buffers.is_padding[:num_unpadded_tokens])
            mask[num_unpadded_tokens:].fill_(True)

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
        # Profiling can call propose before set_attn binds the shared model state.
        if not is_profile and self.model_state.force_draft:
            # The runner still masks drafts using the local K.
            num_speculative_tokens = None
        self.draft_graph_replay_metadata = None
        self._eplb_dummy_run = dummy_run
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
