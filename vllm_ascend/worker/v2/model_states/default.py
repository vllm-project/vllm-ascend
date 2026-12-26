# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_states/default.py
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

from collections.abc import Callable, Collection
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dp_group
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata, ModelState
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import get_prebound_copy_sfa_slots
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import CopySfaRequestStates
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.request_identity import RequestIdentityRegistry
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    get_sparse_kv_offload_manager,
    reset_sparse_kv_offload_request_owners,
    update_sparse_kv_offload_metadata,
)
from vllm_ascend.utils import embedding_tp_enable, should_skip_allreduce_across_dp_group
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

_SLOT_MAPPING_ROW_CACHE_SIZE = 32


class _IdleDPAttnMetadata(ModelSpecificAttnMetadata):
    """Add the idle DP marker for builders that consume it."""

    def __init__(self, base: ModelSpecificAttnMetadata | None):
        self.base = base

    def get_extra_common_attn_kwargs(self, cache_group_idx: int, num_reqs: int) -> dict[str, Any]:
        if self.base is not None:
            return self.base.get_extra_common_attn_kwargs(cache_group_idx, num_reqs)
        return {}

    def get_extra_attn_kwargs(self, attn_metadata_builder: Any, num_reqs: int) -> dict[str, Any]:
        kwargs = self.base.get_extra_attn_kwargs(attn_metadata_builder, num_reqs) if self.base is not None else {}
        if getattr(attn_metadata_builder, "supports_idle_dp_metadata", False):
            return {**kwargs, "is_runtime_idle_dp": True}
        return kwargs


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Pass V4.1 replay boundaries to the SWA metadata builder."""

    def __init__(self, replay_start: torch.Tensor):
        self.replay_start = replay_start

    def get_extra_common_attn_kwargs(self, cache_group_idx: int, num_reqs: int) -> dict[str, Any]:
        del cache_group_idx
        return {"replay_start": self.replay_start[:num_reqs]}


if TYPE_CHECKING:
    from vllm_ascend.ascend_config import XliteGraphConfig
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata, AscendDSAV41MetadataBuilder
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.models.deepseek_v41.calibration import C2Calibration
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
    from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
    from vllm_ascend.worker.v2.kvpp import KVPPRuntime
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager


class AscendModelState(DefaultModelState):
    """Model state for Ascend NPUs."""

    pcp_manager: "AscendPCPManager | None" = None
    pcp_context: "AscendPCPAttentionContext | None" = None
    kvpp_runtime: "KVPPRuntime | None" = None
    kvpp_is_dummy_run: bool = False
    is_runtime_idle_dp_run: bool = False
    force_draft: bool = False
    # TODO(vllm-project/vllm): Remove with C2Calibration once upstream supports isolated
    # non-zero calibration state pages and excludes oversized calibration batches.
    c2_calibration: "C2Calibration | None" = None
    device_metadata: "TargetDeviceMetadata | None" = None
    _slot_mapping_rows: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] | None = None
    # Annotated locally because mypy (``--follow-imports skip``) may analyze
    # earlier methods before prepare_attn() or skip upstream DefaultModelState.
    attn_metadata: dict[str, Any]
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor

    def runner_plan_launch_d2h(self, **kwargs) -> None:
        """Runner-assigned hook: plan and launch the delayed D2H batch."""

    def finish_execution(self, *, failed: bool) -> None:
        """Join auxiliary metadata work even if input preparation failed."""
        if self.device_metadata is not None:
            self.device_metadata.finish()

    # TODO(vllm-project/vllm#74277): Remove local slot-mapping row caching
    # (_SLOT_MAPPING_ROW_CACHE_SIZE / _slot_mapping_rows / _get_slot_mapping_rows)
    # and inherit DefaultModelState._get_slot_mapping_rows once the upstream vLLM PR is merged.
    def _get_slot_mapping_rows(self, slot_mappings: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cache = self._slot_mapping_rows
        if cache is None:
            cache = {}
            self._slot_mapping_rows = cache
        slot_id = id(slot_mappings)
        entry = cache.get(slot_id)
        if entry is not None and entry[0] is slot_mappings:
            return entry[1]
        if len(cache) >= _SLOT_MAPPING_ROW_CACHE_SIZE:
            cache.pop(next(iter(cache)))
        rows = tuple(slot_mappings[i] for i in range(slot_mappings.shape[0]))
        cache[slot_id] = (slot_mappings, rows)
        return rows

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._offload_req_ids: CpuGpuBuffer | None = None
        self._offload_token_to_req: CpuGpuBuffer | None = None
        self._offload_pool_slots: CpuGpuBuffer | None = None
        self._offload_pool_active: CpuGpuBuffer | None = None
        self._offload_pool_generations: CpuGpuBuffer | None = None
        self._offload_stable_prefixes: CpuGpuBuffer | None = None
        self._offload_request_states: CopySfaRequestStates | None = None
        self._offload_request_identity: RequestIdentityRegistry | None = None
        self._offload_live_req_ids: Collection[str] = ()
        self._offload_draft_attn_groups: list[list[AttentionGroup]] = []
        self._offload_draft_layer_names: set[str] = set()
        sparse_cfg = get_ascend_config().sparse_kv_offload_config
        if sparse_cfg.enabled:
            self._offload_request_identity = RequestIdentityRegistry(
                on_wrap=lambda: reset_sparse_kv_offload_request_owners(self.vllm_config)
            )
            pin_memory = is_pin_memory_available()
            self._offload_req_ids = CpuGpuBuffer(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int64,
                device=device,
                pin_memory=pin_memory,
            )
            self._offload_token_to_req = CpuGpuBuffer(
                vllm_config.scheduler_config.max_num_batched_tokens,
                dtype=torch.int32,
                device=device,
                pin_memory=pin_memory,
            )
            if sparse_cfg.use_fused_copy_sfa:
                pool_capacity = vllm_config.scheduler_config.max_num_seqs + 2
                self._offload_pool_slots = CpuGpuBuffer(
                    pool_capacity, dtype=torch.int32, device=device, pin_memory=pin_memory
                )
                self._offload_pool_active = CpuGpuBuffer(
                    pool_capacity, dtype=torch.bool, device=device, pin_memory=pin_memory
                )
                self._offload_pool_generations = CpuGpuBuffer(
                    pool_capacity, dtype=torch.int64, device=device, pin_memory=pin_memory
                )
                self._offload_stable_prefixes = CpuGpuBuffer(
                    pool_capacity, dtype=torch.int32, device=device, pin_memory=pin_memory
                )
                self._offload_request_states = CopySfaRequestStates()
        self._initialize_decoder_replay()

    def _initialize_decoder_replay(self) -> None:
        self.decoder_replay: AscendDecoderReplayLayers | None = getattr(self.model, "decoder_replay_layers", None)
        if self.decoder_replay is None:
            return
        self._initialize_replay_trim_threshold(self.decoder_replay)
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        max_capture = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
        capacity = max(self.max_num_tokens, max_capture)
        capacity = ((capacity + tp_size - 1) // tp_size) * tp_size
        self._decoder_replay_rows = torch.empty(capacity, dtype=torch.int64, device=self.device)
        self._decoder_replay_positions = torch.empty_like(self._decoder_replay_rows)
        self._decoder_replay_offsets = CpuGpuBuffer(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device, pin_memory=is_pin_memory_available()
        )
        self._decoder_replay_dropped_before = CpuGpuBuffer(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device, pin_memory=is_pin_memory_available()
        )
        self._decoder_replay_start = torch.empty(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._decoder_replay_zero_start = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._decoder_replay_slot_mappings: torch.Tensor | None = None
        self._decoder_replay_source_slot_mappings: torch.Tensor | None = None
        self._decoder_replay_builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]] = []
        self._decoder_replay_common_metadata: dict[int, AscendCommonAttentionMetadata] = {}
        self._decoder_replay_metadata: dict[str, AscendDSAV41Metadata] | None = None
        self._decoder_replay_num_tokens = 0
        self._decoder_replay_num_actual_tokens = 0
        self._decoder_replay_counts: torch.Tensor | None = None
        self._decoder_replay_counts_device: torch.Tensor | None = None
        self.prompt_logprobs_worker = None

    def _initialize_replay_trim_threshold(self, layers: "AscendDecoderReplayLayers") -> None:
        """Let PIECEWISE model graphs this wide break out to the replay batch.

        Only breakable capture has a graph break, and only a break lets the tail
        run at a token count the graph was not captured at. The threshold has to
        clear the replay window, or the replay batch is the batch it trims.

        Prefill context parallelism is excluded: it rewrites
        `num_tokens_after_padding` from the global request count and the
        uniform token count, so it no longer follows the graph's
        `batch_descriptor.num_tokens`. The break decision reads that descriptor
        at capture and the padded count at run time, so under PCP the two could
        disagree about breaking out.

        Data parallelism is excluded too: a replay graph is captured at its
        bucket width, while the token counts shared across DP ranks still hold
        the unpadded replay width. Agreeing on a bucket across ranks is not
        implemented, so DP keeps the pre-existing eager replay behavior.

        Expert parallel MoE is gated when the MoE communication selector would
        pick AlltoAllV for the widest captured width: its dynamic dispatch
        synchronizes on the host and cannot run inside an ACL graph replay.
        Asking `select_moe_comm_method` for that width uses the real MC2
        capacity and the current hardware policy, rather than a bare
        `512 * tp` ceiling; MC2, Fused MC2 and AllGather remain graph-safe.
        `enable_expert_parallel` is checked on its own because DP=1 does not
        mean there is no EP MoE.

        An Engram lookup producer that cannot be captured would be read stale by
        a PIECEWISE replay, so those configurations are excluded too.

        The replay graph captures an `input_ids` buffer; a None input id is not
        equivalent to a zero-filled one for token-id based routing. The runner
        only keeps raw input ids on non-first PP ranks (and when inputs_embeds
        are supplied) when the model declares `requires_raw_input_tokens`, so
        require that declaration instead of restricting PP to the first rank.

        Vision models on MegaMoE pass an extra per-token image token mask to the
        replay layers, so their steps have five inputs and the four-input replay
        graphs never run. PIECEWISE trimming and the dedicated replay graphs are
        disabled for those configurations, while the existing eager bounded
        replay path is preserved.
        """
        from vllm_ascend.ascend_forward_context import MoECommType, select_moe_comm_method
        from vllm_ascend.models.deepseek_v41.decoder_replay_layers import supports_replay_graph_mode

        compilation = self.vllm_config.compilation_config
        parallel = self.vllm_config.parallel_config
        model = getattr(self, "model", None)
        if (
            not compilation.cudagraph_decoder_replay
            or not compilation.cudagraph_mode.has_piecewise_cudagraphs()
            or not supports_replay_graph_mode(compilation)
            or parallel.prefill_context_parallel_size > 1
            or parallel.data_parallel_size > 1
            or getattr(layers, "image_token_mask_replay", False)
            or not bool(getattr(model, "requires_raw_input_tokens", False))
            or self.vllm_config.lora_config is not None
            or self.vllm_config.model_config.enable_prompt_embeds
        ):
            return

        # The state holds the outer CausalLM wrapper, whose nesting differs:
        #   plain wrapper:           model.model -> inner model
        #   vision-language wrapper: model.language_model.model -> inner model
        # `has_engram` and `can_capture_engram_producer` live on the inner
        # model; the outer wrapper only exposes `supports_engram_graph_producer`,
        # which is also False when Engram is absent. Resolve both wrapper shapes
        # before reading those attributes.
        language_model = getattr(model, "language_model", model)
        inner_model = getattr(language_model, "model", language_model)
        has_engram = bool(getattr(inner_model, "has_engram", False))
        can_capture_engram = getattr(inner_model, "can_capture_engram_producer", None)
        if can_capture_engram is not None:
            engram_capturable = bool(can_capture_engram())
        else:
            engram_capturable = bool(getattr(model, "supports_engram_graph_producer", False))
        if has_engram and not engram_capturable:
            return
        max_capture = getattr(compilation, "max_cudagraph_capture_size", None) or 0
        configured_replay = getattr(compilation, "decoder_replay_cudagraph_capture_sizes", None)
        if configured_replay:
            max_replay = max(configured_replay)
        else:
            scheduler = getattr(self.vllm_config, "scheduler_config", None)
            max_replay = min(
                max_capture,
                getattr(scheduler, "max_num_batched_tokens", 0),
                getattr(self, "max_num_reqs", 0) * layers.window,
            )
        captured_width = max(max_capture, max_replay)
        if getattr(parallel, "enable_expert_parallel", False):
            comm_type = select_moe_comm_method(captured_width, self.vllm_config)
            if comm_type is None or comm_type == MoECommType.ALLTOALL:
                return
        # TODO(#19286): give the EP MoE custom ops a graph break and choose the
        # communication method from the replay bucket width, then drop the
        # AlltoAllV/None gate.
        # TODO: agree on a replay bucket across DP ranks (upstream's
        # _agree_across_dp flow) before enabling the feature under DP.
        # TODO(#19286): refresh Engram lookup inputs before a PIECEWISE replay so
        # an uncapturable lookup producer does not disable the feature.
        # TODO: measure a per-hardware default for decoder_replay_trim_threshold
        # (A3/A5 and deployment shapes); upstream's default is 768.
        threshold = compilation.decoder_replay_trim_threshold
        if threshold is None:
            return
        if threshold <= layers.window:
            raise ValueError(
                f"decoder_replay_trim_threshold must exceed the replay window of {layers.window} "
                "tokens: smaller graphs have nothing to trim"
            )
        layers.trim_threshold = threshold
        logger.info_once(
            "Decoder bounded replay trims PIECEWISE graphs of %d tokens or more.",
            threshold,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        stream=None,
    ) -> None:
        """Capture the replay tail's per-bucket ACL graphs.

        Runs after the model graphs are captured, on their capture stream, so a
        replay graph shares the graph pool's free blocks the way the break that
        calls it expects.
        """
        from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import (
            DecoderReplayAclGraphManager,
            replay_capture_sizes,
        )
        from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayInputs, replay_tp_pad

        state = getattr(self, "decoder_replay_state", None)
        if state is None or state.layers is None:
            # The base model state replays through `_prepare_decoder_replay`,
            # which has no captured replay batch to record yet.
            return
        layers = state.layers
        if layers.trim_threshold is None:
            return
        if getattr(layers, "image_token_mask_replay", False):
            # The replay layers take a fifth input for these steps, so the
            # four-input replay graphs cannot run. Skip the capture instead of
            # preparing graph buckets the eager break will not replay.
            logger.info_once(
                "Ascend decoder replay graphs are disabled: the model passes an image token mask to the replay layers."
            )
            return
        compilation = self.vllm_config.compilation_config
        sizes = replay_capture_sizes(
            window=layers.window,
            max_num_seqs=self.max_num_reqs,
            max_num_batched_tokens=self.vllm_config.scheduler_config.max_num_batched_tokens,
            max_cudagraph_capture_size=compilation.max_cudagraph_capture_size,
            configured=compilation.decoder_replay_cudagraph_capture_sizes,
            tp_pad=replay_tp_pad(self.vllm_config),
        )
        if not sizes:
            return
        # A PIECEWISE break only happens in token-keyed (prefill/mixed) graphs, so
        # the widest graph that can break is the largest prefill capture size.
        # The global max may belong to the FULL decode graphs when prefill and
        # decode have separate capture ranges.
        max_prefill_capture = getattr(compilation, "max_prefill_cudagraph_capture_tokens", None)
        if max_prefill_capture is None:
            prefill_sizes = getattr(compilation, "prefill_cudagraph_capture_token_sizes", None)
            if prefill_sizes is not None:
                max_prefill_capture = max(prefill_sizes) if prefill_sizes else 0
            else:
                max_prefill_capture = compilation.max_cudagraph_capture_size
        if (
            max_prefill_capture < layers.trim_threshold
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= max_prefill_capture
        ):
            # No PIECEWISE graph reaches the break threshold and every batch that
            # can be trimmed (a prefill or mixed batch) fits a captured graph, so
            # neither a break nor an eager replay batch can select these graphs;
            # skip the capture instead of paying for graphs that are never used.
            # Keep the graphs when eager prefill steps can exceed the prefill
            # capture range: those steps replay them regardless of the threshold,
            # so a threshold-only "off" configuration still uses the inner graphs
            # for eager prefills.
            logger.info_once(
                "Decoder bounded replay: no captured prefill graph (%d tokens) reaches the trim threshold (%d)",
                max_prefill_capture,
                layers.trim_threshold,
            )
            return
        manager = DecoderReplayAclGraphManager(
            self.vllm_config,
            self.device,
            layers,
            sizes,
            ids_dtype=input_buffers.input_ids.dtype,
        )

        def prepare(bucket: int):
            num_reqs = min(bucket, self.max_num_reqs)
            batch = AscendInputBatch.make_dummy(num_reqs, bucket, input_buffers)
            inputs = DecoderReplayInputs(
                batch,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(bucket),
                attn_groups,
                torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
            )
            state.prepare_capture(inputs, bucket)
            return state.forward_context(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)

        try:
            manager.capture(prepare, stream)
        finally:
            layers.rows = None
            layers.context_factory = None
            layers.num_padded_rows = None
        state.graphs = manager
        logger.info_once("Captured decoder replay ACL graphs for buckets %s.", tuple(sizes))

    def _initialize_decoder_replay_metadata(self, attn_groups, kv_cache_config) -> None:
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

        assert self.decoder_replay is not None
        self._decoder_replay_slot_mappings = torch.empty(
            (len(kv_cache_config.kv_cache_groups), self._decoder_replay_rows.numel()),
            dtype=torch.int64,
            device=self.device,
        )
        self._decoder_replay_source_slot_mappings = torch.empty_like(self._decoder_replay_slot_mappings)
        self._decoder_replay_builders.clear()
        for group_id, groups in enumerate(attn_groups):
            if issubclass(kv_cache_config.kv_cache_groups[group_id].manager_cls, CircularBufferManager):
                continue
            for group in groups:
                builder_cls = group.backend.get_builder_cls()
                if issubclass(builder_cls, AscendDSAV41MetadataBuilder):
                    builder = builder_cls(group.kv_cache_spec, group.layer_names, self.vllm_config, self.device)
                    self._decoder_replay_builders.append((group_id, group.layer_names, builder))
        from vllm_ascend.ops.triton.decoder_replay import gather_replay_batch

        gather_replay_batch(
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_dropped_before.gpu,
            torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device),
            self._decoder_replay_zero_start,
            torch.zeros(self._decoder_replay_rows.numel(), dtype=torch.int64, device=self.device),
            self._decoder_replay_source_slot_mappings,
            self._decoder_replay_rows,
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_positions,
            self._decoder_replay_slot_mappings,
            self._decoder_replay_start,
            self._decoder_replay_rows.numel(),
            self.decoder_replay.window,
            warmup=True,
        )

    def _prepare_decoder_replay(self, input_batch, cudagraph_mode, attn_groups, kv_cache_config) -> None:
        layers = self.decoder_replay
        if layers is None:
            return
        layers.rows = layers.context_factory = None
        layers.num_padded_rows = None
        if self.vllm_config.parallel_config.data_parallel_size > 1 and should_skip_allreduce_across_dp_group(
            self.vllm_config
        ):
            return
        if not self._decoder_replay_builders:
            self._initialize_decoder_replay_metadata(attn_groups, kv_cache_config)
        # A PIECEWISE model graph this wide breaks out of its capture to run the
        # layers here, at the trimmed token count. Captures keep the batch whole:
        # the graph is sized on it, and the break runs its eager body at replay.
        force_replay_batch = (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and layers.trim_threshold is not None
            and input_batch.num_tokens_after_padding >= layers.trim_threshold
        )
        if getattr(input_batch, "is_dummy", False) or (not force_replay_batch and cudagraph_mode != CUDAGraphMode.NONE):
            return

        common_by_group = self._decoder_replay_common_metadata
        real_batch = input_batch.num_reqs > 0 and bool(common_by_group)
        trims = force_replay_batch
        kept_lens: npt.NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._decoder_replay_num_actual_tokens = input_batch.num_tokens
        if real_batch:
            num_reqs = input_batch.num_reqs
            offsets = input_batch.query_start_loc_np[: num_reqs + 1]
            query_lens = np.diff(offsets)
            worker = self.prompt_logprobs_worker
            keep_rows = np.zeros(num_reqs, dtype=bool)
            if worker is not None:
                keep_rows = worker.uses_prompt_logprobs[input_batch.idx_mapping_np[:num_reqs]]
            prefills = input_batch.is_prefilling_np[:num_reqs]
            kept_lens = np.where(prefills & ~keep_rows, np.minimum(query_lens, layers.window), query_lens)
            trims = force_replay_batch or bool((kept_lens < query_lens).any())
            self._decoder_replay_num_actual_tokens = int(kept_lens.sum())
            kept_offsets = self._decoder_replay_offsets.np[: num_reqs + 1]
            kept_offsets[0] = 0
            np.cumsum(kept_lens, out=kept_offsets[1:])
            self._decoder_replay_dropped_before.np[: num_reqs + 1] = offsets - kept_offsets

        self._decoder_replay_num_tokens = self._decoder_replay_num_actual_tokens
        self._decoder_replay_counts = None
        self._decoder_replay_counts_device = None
        dp_size = self.vllm_config.parallel_config.data_parallel_size
        if dp_size > 1:
            dp = get_dp_group()
            agreed = torch.zeros((2, dp_size), dtype=torch.int32)
            agreed[:, dp.rank_in_group] = torch.tensor([trims, self._decoder_replay_num_tokens], dtype=torch.int32)
            with skip_dp_coordination() if should_skip_allreduce_across_dp_group(self.vllm_config) else nullcontext():
                if not should_skip_allreduce_across_dp_group(self.vllm_config):
                    dist.all_reduce(agreed, group=dp.cpu_group)
            trims = bool(agreed[0].any())
            self._decoder_replay_counts = agreed[1]
            self._decoder_replay_counts_device = agreed[1].to(self.device, non_blocking=True)
        if not trims:
            return
        if real_batch:
            self._decoder_replay_metadata = self._build_decoder_replay_metadata(input_batch, kept_lens)
        else:
            num_tokens = input_batch.num_tokens_after_padding
            # The padded batch is what this forward runs, so the replay width
            # has to match it, not the unpadded scheduled token count.
            self._decoder_replay_num_tokens = num_tokens
            torch.arange(num_tokens, out=self._decoder_replay_rows[:num_tokens])
            self._decoder_replay_rows[num_tokens : self._decoder_replay_num_tokens].zero_()
            self._decoder_replay_metadata = self.attn_metadata
        layers.rows = self._decoder_replay_rows[: self._decoder_replay_num_tokens]
        layers.num_actual_rows = self._decoder_replay_num_actual_tokens
        layers.context_factory = self._decoder_replay_context

    def _build_decoder_replay_metadata(self, input_batch, kept_lens):
        from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
        from vllm_ascend.ops.triton.decoder_replay import gather_replay_batch

        assert self.decoder_replay is not None
        assert self._decoder_replay_source_slot_mappings is not None
        assert self._decoder_replay_slot_mappings is not None
        num_reqs = len(kept_lens)
        num_tokens = self._decoder_replay_num_tokens
        self._decoder_replay_dropped_before.copy_to_gpu(num_reqs + 1)
        source_slots = self._decoder_replay_source_slot_mappings[:, : input_batch.num_tokens]
        for group_id in range(len(self.block_tables)):
            source_slots[group_id].copy_(self.slot_mappings[group_id][: input_batch.num_tokens])
        slots = self._decoder_replay_slot_mappings[:, :num_tokens]
        original = next(iter(self._decoder_replay_common_metadata.values()))
        gather_replay_batch(
            original.query_start_loc[: num_reqs + 1],
            self._decoder_replay_dropped_before.gpu[: num_reqs + 1],
            original.seq_lens[:num_reqs],
            original.replay_start if original.replay_start is not None else self._decoder_replay_zero_start[:num_reqs],
            original.positions,
            source_slots,
            self._decoder_replay_rows,
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_positions,
            slots,
            self._decoder_replay_start,
            num_tokens,
            self.decoder_replay.window,
        )
        common = original.replace(
            query_start_loc=self._decoder_replay_offsets.gpu[: num_reqs + 1],
            query_start_loc_cpu=self._decoder_replay_offsets.cpu[: num_reqs + 1],
            seq_lens=original.seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=self._decoder_replay_num_actual_tokens,
            num_input_tokens=num_tokens,
            positions=self._decoder_replay_positions[:num_tokens],
            positions_cpu=None,
            max_query_len=int(kept_lens.max()),
            is_prefilling=original.is_prefilling[:num_reqs],
            actual_seq_lengths_q=self._decoder_replay_offsets.np[1 : num_reqs + 1].tolist(),
        )
        rope = get_cos_and_sin_dsa(common.positions, use_cache=False)
        metadata = {}
        batch_shared: dict[str, Any] = {}
        group_shared: dict[int, dict[str, Any]] = {}
        for group_id, layer_names, builder in self._decoder_replay_builders:
            group_common = common.replace(
                block_table_tensor=self.block_tables[group_id][:num_reqs],
                slot_mapping=slots[group_id],
            )
            value = builder.build(
                0,
                group_common,
                num_actual_reqs=num_reqs,
                common_v41_batch_metadata=batch_shared,
                common_v41_metadata=group_shared.setdefault(group_id, {}),
                rope_views=rope,
                replay_start=self._decoder_replay_start[:num_reqs],
                replay_seq_lens=original.seq_lens[:num_reqs],
                replay_max_seq_len=int(kept_lens.max()) + self.decoder_replay.window - 1,
            )
            metadata.update({name: value for name in layer_names})
        return metadata

    @contextmanager
    def _decoder_replay_context(self):
        outer = get_forward_context()
        assert self._decoder_replay_slot_mappings is not None
        slot_mapping = {
            name: self._decoder_replay_slot_mappings[group_id, : self._decoder_replay_num_tokens]
            for group_id, names, _ in self._decoder_replay_builders
            for name in names
        }
        with set_forward_context(
            self._decoder_replay_metadata,
            self.vllm_config,
            num_tokens=self._decoder_replay_num_tokens,
            num_tokens_across_dp=self._decoder_replay_counts_device,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=slot_mapping,
            is_padding=outer.is_padding,
        ):
            # Carry the MoE layer cursor into the new replay context.
            inner = get_forward_context()
            inner.moe_layer_index = outer.moe_layer_index
            yield

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        if self._offload_request_identity is not None:
            self._offload_request_identity.remove(req_id)
        if self._offload_request_states is not None:
            self._offload_request_states.remove_request(req_id)

    def _get_engram_device_inputs(self, input_batch: AscendInputBatch) -> dict[str, torch.Tensor]:
        """Device request coordinates for upstream NgramHashState."""
        layer_name = getattr(self.model, "engram_cache_layer_name", None)
        kv_cache_config = getattr(self, "kv_cache_config", None)
        if layer_name is None or kv_cache_config is None:
            return {}
        if getattr(input_batch, "is_dummy", False) or self.kvpp_is_dummy_run:
            return {}
        group_id = next(
            (
                group_id
                for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
                if layer_name in group.layer_names
            ),
            None,
        )
        if group_id is None:
            return {}
        block_tables: tuple[torch.Tensor, ...] | None
        slot_mappings: torch.Tensor | None
        if self.pcp_context is not None:
            batch = self.pcp_context.global_batch
            block_tables = self.pcp_context.global_block_tables
            slot_mappings = self.pcp_context.global_slot_mappings
        else:
            batch = input_batch
            block_tables = getattr(self, "block_tables", None)
            slot_mappings = getattr(self, "slot_mappings", None)
        if block_tables is None or slot_mappings is None or group_id >= len(block_tables):
            return {}
        return {
            "query_start_loc": batch.query_start_loc,
            "slot_mapping": slot_mappings[group_id],
            "block_table": block_tables[group_id][: batch.num_reqs],
        }

    def dummy_inputs_embeds(self, num_tokens: int, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        if input_ids is not None:
            return super().dummy_inputs_embeds(num_tokens, input_ids)

        if embedding_tp_enable():
            if not hasattr(self, "_embedding_tp_dummy_join"):
                from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding, VocabParallelMode

                self._embedding_tp_dummy_join = None
                for module in self.model.modules():
                    if (
                        isinstance(module, AscendVocabParallelEmbedding)
                        and module.parallel_mode == VocabParallelMode.FINE_GRAINED
                        and module.token_exchange_group is not None
                    ):
                        capacity = module.embedding_tp_capacity
                        assert capacity is not None
                        token_ids = torch.zeros(capacity, dtype=torch.int32, device=self.device)
                        self._embedding_tp_dummy_join = (module, token_ids)
                        break
            if self._embedding_tp_dummy_join is not None:
                module, token_ids = self._embedding_tp_dummy_join
                module(token_ids)

        return super().dummy_inputs_embeds(num_tokens)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states) -> torch.Tensor:
        # MRV2 prepares MM embeddings before entering ForwardContext. Upstream
        # slices input_ids to valid local rows to match the image mask, leaving
        # different input lengths on PCP ranks. Publish the common padded length
        # (including graph padding) before that slice, and overwrite it each batch.
        set_embedding_num_tokens_padded = getattr(self.model, "set_embedding_num_tokens_padded", None)
        if set_embedding_num_tokens_padded is not None:
            set_embedding_num_tokens_padded(input_batch.num_tokens_after_padding)
        if (
            set_embedding_num_tokens_padded is not None or getattr(self, "supports_mm_inputs", False)
        ) and input_batch.num_tokens == 0:
            # vLLM #64435 skips embedding lookup for empty local PCP batches.
            # Ascend must still join the padded token exchange with busy peers.
            empty_ids = input_batch.input_ids[:0]
            if self.supports_mm_inputs:
                self.execute_mm_encoder(scheduled_encoder_inputs)
                mm_embeds, is_mm_embed = ModelState.gather_mm_embeddings(self, input_batch)
                inputs_embeds = self.encoder_runner.get_inputs_embeds(empty_ids, mm_embeds, is_mm_embed)
            else:
                self.model.embed_input_ids(empty_ids)
                inputs_embeds = self.inputs_embeds
            return inputs_embeds[: input_batch.num_tokens_after_padding].zero_()
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

    def preprocess_state(
        self,
        input_batch: AscendInputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
        # Real-batch row order and padding are final before eager/full replay.
        expert_offload.prepare_inputs(self.model, input_batch)

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        model_inputs.update(self.prepare_engram_inputs(input_batch, req_states))
        return model_inputs

    def prepare_engram_inputs(self, input_batch, req_states) -> dict[str, Any]:
        """Model-specific history providers override this single preparation hook."""
        prepare_engram_inputs = getattr(self.model, "prepare_engram_inputs", None)
        if prepare_engram_inputs is None:
            return {}
        num_tokens = input_batch.num_tokens_after_padding
        return prepare_engram_inputs(
            input_batch.input_ids[:num_tokens],
            input_batch.positions[:num_tokens],
            num_tokens,
            **self._get_engram_device_inputs(input_batch),
        )

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs.update(self.prepare_engram_dummy_inputs(num_reqs, num_tokens))
        return model_inputs

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        prepare_engram_graph_inputs = getattr(self.model, "prepare_engram_graph_inputs", None)
        if prepare_engram_graph_inputs is not None:
            return prepare_engram_graph_inputs(num_tokens)
        return {}

    def with_idle_dp_attn_metadata(
        self, metadata: ModelSpecificAttnMetadata | None = None
    ) -> ModelSpecificAttnMetadata | None:
        if getattr(self, "is_runtime_idle_dp_run", False):
            return _IdleDPAttnMetadata(metadata)
        return metadata

    def _check_finegrained_tp_idle_graph_step(self, cudagraph_mode: CUDAGraphMode) -> None:
        if (
            getattr(self, "is_runtime_idle_dp_run", False)
            and cudagraph_mode == CUDAGraphMode.NONE
            and get_ascend_config().finegrained_tp_config.requires_graph(self.vllm_config)
        ):
            raise RuntimeError("Fine-grained projection / MLP TP require every DP rank on a captured graph.")

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        """Override prepare_attn method because `build_attn_metadata` is different from vllm."""
        self._check_finegrained_tp_idle_graph_step(cudagraph_mode)
        if for_capture:
            expert_offload.prepare_capture(self.model, input_batch)
        # vLLM #50945 adds this contract; Ascend still disables DBO.
        assert ubatch_idx == 0, "DBO is not supported on Ascend"
        # Legacy callers (and pre-D2H unit fixtures) build this state via
        # __new__ without the delayed-D2H buffers; read them defensively and
        # bind once for the whole method so every branch can use them.
        pool_generations = getattr(self, "_offload_pool_generations", None)
        stable_prefixes = getattr(self, "_offload_stable_prefixes", None)
        if cudagraph_mode == CUDAGraphMode.FULL:
            # Use padded sizes - padding is handled by model_runner.prepare_attn.
            num_reqs = input_batch.num_reqs_after_padding
        else:
            # Piecewise cudagraphs and eager use the actual request count.
            num_reqs = input_batch.num_reqs

        # A draft-only forward uses the restored batch even when it shares
        # the target's PCP manager. Resolve its layout once, as in hybrid attention.
        pcp_context = None
        if self.pcp_manager is not None and self.pcp_manager.is_target_attn_groups(attn_groups):
            pcp_context = self.pcp_manager.build_attention_context(input_batch, block_tables, slot_mappings)

        # TODO: Remove the PIECEWISE dummy condition once the common metadata
        # path handles padded attention inputs separately from logical queries.
        if (
            cudagraph_mode == CUDAGraphMode.FULL
            or pcp_context is not None
            or (cudagraph_mode == CUDAGraphMode.PIECEWISE and input_batch.is_dummy)
        ):
            # Token-shaped metadata must match the padded model inputs.
            num_input_tokens = input_batch.num_tokens_after_padding
        else:
            num_input_tokens = input_batch.num_tokens

        num_actual_reqs = input_batch.num_reqs
        num_actual_tokens = input_batch.num_tokens
        if self.kvpp_runtime is not None and self.kvpp_runtime.scheduler is not None:
            # PCP-local offsets include earlier chunks of this same forward.
            # Use prior-forward history shared by every PCP x TP group member.
            history_batch = (
                self.pcp_manager.global_batch
                if self.pcp_manager is not None and not self.kvpp_is_dummy_run
                else input_batch
            )
            self.kvpp_runtime.prepare_forward(
                not self.kvpp_is_dummy_run
                and bool(np.any(history_batch.num_computed_tokens_np[: history_batch.num_reqs] > 0))
            )
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        offload_req_ids = getattr(self, "_offload_req_ids", None)
        offload_token_to_req = getattr(self, "_offload_token_to_req", None)
        if offload_req_ids is not None:
            assert offload_token_to_req is not None
            assert self._offload_request_identity is not None
            update_sparse_kv_offload_metadata(
                input_batch.num_tokens,
                input_batch.num_reqs,
                num_input_tokens,
                num_reqs,
                input_batch.req_ids,
                input_batch.query_start_loc_np,
                offload_req_ids,
                offload_token_to_req,
                request_identity=self._offload_request_identity,
                is_dummy=getattr(input_batch, "is_dummy", False),
            )
        pool_slots = getattr(self, "_offload_pool_slots", None)
        pool_active = getattr(self, "_offload_pool_active", None)
        request_states = getattr(self, "_offload_request_states", None)
        restore_copy_sfa_tails = False
        complete_copy_sfa_decode: Callable[[bool], None] | None = None
        if request_states is not None:
            assert pool_slots is not None and pool_active is not None
            offload_dummy = getattr(input_batch, "is_dummy", False)
            histories = [
                history
                for groups in [*attn_groups, *getattr(self, "_offload_draft_attn_groups", [])]
                for group in groups
                for builder in group.metadata_builders
                if (history := getattr(builder, "lim_last_cache", None)) is not None
            ]
            restore_copy_sfa_tails, dense_fills, _ = request_states.prepare(
                req_ids=input_batch.req_ids[: input_batch.num_reqs],
                live_req_ids=self._offload_live_req_ids,
                slots=pool_slots.np,
                active=pool_active.np,
                prebound_slots=get_prebound_copy_sfa_slots() if not offload_dummy else {},
                computed_tokens=input_batch.num_computed_tokens_np if not offload_dummy else None,
                padded_reqs=num_reqs,
                block_size=self.vllm_config.cache_config.block_size,
                hot_tokens=get_ascend_config().sparse_kv_offload_config.topk_buffer_size,
                dummy=offload_dummy,
                lim_cache_histories=histories,
                generations=pool_generations.np if pool_generations is not None else None,
            )
            # Mooncake SFA may need extra hot-row/tail setup on first decode.
            # Prepare before attention metadata; complete the handoff below only after
            # metadata and required copy calls succeed, before delayed D2H.
            if not offload_dummy and has_kv_transfer_group():
                prepare = getattr(get_kv_transfer_group(), "prepare_copy_sfa_decode", None)
                if prepare is not None:
                    restore_copy_sfa_tails, dense_fills, complete_copy_sfa_decode = prepare(
                        input_batch,
                        pool_slots.np,
                        block_tables,
                        dense_fills,
                        restore_tails=restore_copy_sfa_tails,
                    )
            if dense_fills:
                get_sparse_kv_offload_manager().dense_fill_copy_sfa_rows(
                    dense_fills,
                    block_size=self.vllm_config.cache_config.block_size,
                    block_table=block_tables[0],
                )
            manager = get_sparse_kv_offload_manager()
            if manager is not None and pool_generations is not None and stable_prefixes is not None:
                # Newly bound rows adopt the manager's D2H ledger at their
                # aligned computed frontier; every row then publishes its
                # stable prefix for the metadata builder.
                assert pool_slots is not None
                num_real_reqs = input_batch.num_reqs
                if offload_dummy:
                    stable_prefixes.np[:num_reqs] = 0
                else:
                    active_slots = pool_slots.np[:num_real_reqs].astype(np.int64, copy=False)
                    active_generations = pool_generations.np[:num_real_reqs]
                    owner_generations = manager.d2h_owner_generations_cpu[active_slots]
                    newly_bound = owner_generations != active_generations
                    if np.any(newly_bound):
                        computed = input_batch.num_computed_tokens_np[:num_real_reqs]
                        initial_prefixes = (
                            computed[newly_bound]
                            // self.vllm_config.cache_config.block_size
                            * self.vllm_config.cache_config.block_size
                        )
                        manager.initialize_d2h_slots(
                            active_slots[newly_bound],
                            active_generations[newly_bound],
                            initial_prefixes,
                        )
                    stable_prefixes.np[:num_real_reqs] = manager.d2h_stable_prefixes_cpu[active_slots]
                pool_generations.copy_to_gpu(num_reqs)
                stable_prefixes.copy_to_gpu(num_reqs)
        is_prefilling = torch.from_numpy(
            apply_prefill_as_decode_mask(input_batch.is_prefilling_np, input_batch.prefill_runs_as_decode_np)
        )
        # Varlen graphs capture one-token dummy requests but may replay wider
        # verification rows. Preserve the descriptor's promised bound for C2
        # compressor launch grids and attention/indexer tiling.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        # FULL dummy replays also set for_capture. Only the profiling loop
        # installs C2 calibration state, never capture or runtime dummy runs.
        if self.c2_calibration is not None and input_batch.is_dummy and not self.is_runtime_idle_dp_run:
            self.c2_calibration.prepare(block_tables, num_actual_reqs)
        # Retain this forward's inputs for UpdatableGraph task resolution.
        self.block_tables = block_tables
        self.slot_mappings = slot_mappings
        self.kv_cache_config = kv_cache_config
        self.pcp_context = pcp_context
        build_metadata: Callable[..., Any] = build_attn_metadata
        if self.device_metadata is not None:
            build_metadata = partial(self.device_metadata.run_build, build_attn_metadata)
        self._decoder_replay_common_metadata = {}
        xlite_cfg: XliteGraphConfig | None = getattr(get_ascend_config(), "xlite_graph_config", None)
        slot_mapping_rows = (
            self._get_slot_mapping_rows(slot_mappings)
            if cudagraph_mode == CUDAGraphMode.FULL
            and not for_capture
            and pcp_context is None
            and isinstance(slot_mappings, torch.Tensor)
            else None
        )
        self.attn_metadata = build_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_actual_reqs=num_actual_reqs,
            num_tokens=num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            num_input_tokens=num_input_tokens,
            is_prefilling=is_prefilling,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            slot_mapping_rows=slot_mapping_rows,
            kv_cache_config=kv_cache_config,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            parallel_config=self.vllm_config.parallel_config,
            # extra attributes for ascend npus.
            seq_lens_np=input_batch.seq_lens_np,
            positions=input_batch.positions,
            attn_state=input_batch.attn_state,
            pcp_context=pcp_context,
            for_cudagraph_capture=for_capture,
            # Same wiring as model_runner_v1
            full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
            model_specific_attn_metadata=self.with_idle_dp_attn_metadata(model_specific_attn_metadata),
            req_ids_tensor=offload_req_ids.gpu[:num_reqs] if offload_req_ids is not None else None,
            token_to_req=offload_token_to_req.gpu[:num_input_tokens] if offload_token_to_req is not None else None,
            offload_dummy=getattr(input_batch, "is_dummy", False),
            req_topk_buffer_slots=pool_slots.cpu[:num_reqs] if pool_slots is not None else None,
            req_topk_buffer_active=pool_active.cpu[:num_reqs] if pool_active is not None else None,
            req_topk_buffer_stable_prefixes=(stable_prefixes.gpu[:num_reqs] if stable_prefixes is not None else None),
            copy_sfa_restore_tails=restore_copy_sfa_tails,
            draft_layer_names=getattr(self, "_offload_draft_layer_names", None),
            common_metadata_callback=(
                lambda group_id, common: self._decoder_replay_common_metadata.__setitem__(group_id, common)
            )
            if self.decoder_replay is not None or (xlite_cfg is not None and xlite_cfg.enabled)
            else None,
        )
        self._prepare_decoder_replay(input_batch, cudagraph_mode, attn_groups, kv_cache_config)
        restored = False
        if restore_copy_sfa_tails:
            manager = get_sparse_kv_offload_manager()
            for metadata in self.attn_metadata.values():
                if getattr(metadata, "copy_sfa_copy_src_offsets", None) is not None:
                    manager.restore_copy_sfa_tails(metadata)
                    restored = True
                    break
        # Validate the first-decode PD handoff before D2H can consume its rows.
        if complete_copy_sfa_decode is not None:
            complete_copy_sfa_decode(restored)
        # Delayed D2H planning and launching moved to the runner's step
        # boundary (model_runner._sparse_kv_offload_d2h_plan_launch): the
        # builder only settles offload state and consumes it here.
        # Delayed D2H: plan and launch via the runner hook.
        if request_states is not None and not getattr(input_batch, "is_dummy", False) and pool_generations is not None:
            manager = get_sparse_kv_offload_manager()
            assert pool_slots is not None
            num_real_reqs = input_batch.num_reqs
            self.runner_plan_launch_d2h(
                computed_tokens=input_batch.num_computed_tokens_np[:num_real_reqs],
                pool_slots=pool_slots.np[:num_real_reqs],
                pool_generations=pool_generations.np[:num_real_reqs],
                block_table=block_tables[manager.d2h_host_kv_cache_group_id][:num_real_reqs].cpu().numpy(),
                num_real_reqs=num_real_reqs,
            )

        return self.attn_metadata
