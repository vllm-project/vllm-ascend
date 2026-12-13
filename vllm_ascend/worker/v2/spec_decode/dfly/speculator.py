# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_draft_load_config, process_weights_after_loading
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlyQueryModel, HYV4DFlySpeculator
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.dfly import (
    CHECKPOINT_PREFIX,
    MODEL_PREFIX,
    FlashDFlyDraft,
    FlashDFlyQueryAdapter,
)
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin

from .aclgraph import DFlyAclGraphManager
from .target_reuse import AscendDFlyTargetReuse

logger = init_logger_ascend(__name__)


def draft_quant_config(config):
    """Load checkpoint quantization metadata before mapping the draft namespace."""
    quant = VllmConfig.get_quantization_config(config.model_config, config.load_config)
    if quant is not None:
        overrides = {
            f"{CHECKPOINT_PREFIX}{i}.": f"{MODEL_PREFIX}.layers.{i}."
            for i in range(config.model_config.hf_text_config.num_hidden_layers)
        }
        overrides[CHECKPOINT_PREFIX] = f"{MODEL_PREFIX}."
        quant.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=overrides))
        quant.packed_modules_mapping = FlashDFlyDraft.packed_modules_mapping.copy()
    return quant


class AscendFlashDFlySpeculator(LmheadTPDraftSamplingMixin, HYV4DFlySpeculator):
    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config, device):
        # Upstream __init__ hard-codes CUDA KV dtype/connector validation,
        # rejecting Ascend's `fp8` name. Keep backend construction local;
        # propose, query preparation and the sampling loop use upstream methods.
        DraftModelSpeculator.__init__(self, vllm_config, device)
        self._lmhead_tp_validate_draft_sampling()
        self.num_query_per_req = self.num_speculative_steps + 1
        self.offsets = torch.arange(self.num_query_per_req, device=device)
        self._step_cols = self.offsets[:-1].to(torch.int32)
        self.cudagraph_manager = None
        self._draft_vllm_config = copy(vllm_config)
        self._draft_vllm_config.model_config = self.draft_model_config
        self._draft_vllm_config.parallel_config = copy(self.speculative_config.draft_parallel_config)
        self._draft_vllm_config.parallel_config.enable_expert_parallel = False
        self._draft_vllm_config.parallel_config.is_moe_model = False
        self._init_query_buffers()
        self.reuse = None
        self._storage_validated = False
        self._real_num_reqs = None
        self.query_model = None

    def _init_query_buffers(self):
        self.query_capacity = min(self.max_num_reqs, self.max_num_tokens // self.num_query_per_req)
        # C8 metadata uses device-side lengths. Upstream still expects a host input.
        self._proposal_seq_lens = torch.zeros(self.query_capacity, dtype=torch.int32, device="cpu")
        self.target_hidden_states = torch.zeros(
            (self.query_capacity, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.active_requests = torch.zeros(self.query_capacity, dtype=torch.bool, device=self.device)
        self.source_rows = torch.zeros(self.query_capacity, dtype=torch.long, device=self.device)
        self.anchors = torch.zeros_like(self.source_rows)
        self.mrope_positions = None

    def load_draft_model(self, target_model, target_attn_layer_names):
        config = copy(self._draft_vllm_config)
        config.load_config = get_draft_load_config(config)
        # The target loader has already mapped checkpoint prefixes into the
        # language-model wrapper. Resolve the draft's exclusions from HF again.
        config.quant_config = draft_quant_config(config)

        if config.load_config.load_format not in ("auto", "safetensors", "fastsafetensors"):
            raise ValueError("DFly draft loading requires safetensors")
        loader = DefaultModelLoader(config.load_config)
        with set_current_vllm_config(config), set_default_torch_dtype(self.dtype):
            with torch.device(self.device):
                draft = FlashDFlyDraft(config)
            loader.load_weights(draft, self.draft_model_config)
            process_weights_after_loading(draft, self.draft_model_config, self.device)
        self._draft_vllm_config = config
        self.reuse = AscendDFlyTargetReuse(
            target_model, draft, self.vllm_config, self.max_num_tokens, self.query_capacity, self.device
        )
        self.target = self.reuse.target
        draft.bind_lm_head(self.target.lm_head)
        self.query_model = HYV4DFlyQueryModel(
            FlashDFlyQueryAdapter(draft, self.target), self.draft_tokens, self._sample_step
        )
        logger.info(
            "HYV4 Flash DFly loaded %d layers (FFN width %d), proposing %d tokens per step.",
            len(draft.layers),
            draft.ffn_width,
            self.num_speculative_steps,
        )
        return draft

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes=None,
    ):
        self.model_state = model_state
        rope = getattr(model_state, "rope_state", None)
        if rope is not None:
            if rope.num_dims <= 0 or rope.prefill_delta.gpu.ndim != 1:
                raise ValueError("HYV4 DFly requires a one-dimensional per-request RoPE delta")
            self.mrope_positions = torch.zeros(
                (rope.num_dims, self.max_num_tokens), dtype=torch.long, device=self.device
            )

    def init_cudagraph_manager(self, cudagraph_mode):
        if not cudagraph_mode.has_full_cudagraphs() or self.speculative_config.enforce_eager:
            return
        if self.dp_size > 1 and not self._supports_dp_graph():
            logger.warning_once(
                "HYV4 DFly DP ACLGraph requires a local TP1 draft; keeping eager drafting for this layout."
            )
            return
        compilation = self.vllm_config.compilation_config
        width = self.num_query_per_req
        max_reqs = self.query_capacity
        graph_batches = sorted(
            {size for size in compilation.decode_cudagraph_capture_request_sizes or () if 0 < size <= max_reqs}
        )
        if not graph_batches:
            return
        self.cudagraph_manager = DFlyAclGraphManager(
            self._draft_vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {width: max_reqs},
            self,
            decode_request_sizes=graph_batches,
        )
        if self.dp_size > 1:
            logger.info(
                "HYV4 DFly DP ACLGraph enabled for %d replicas; capture request sizes: %s.",
                self.dp_size,
                graph_batches,
            )

    def _supports_dp_graph(self):
        for parallel in (self.vllm_config.parallel_config, self.speculative_config.draft_parallel_config):
            if any(
                getattr(parallel, field) != 1
                for field in (
                    "tensor_parallel_size",
                    "pipeline_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            ):
                return False
        embedding = self.target.model.embed_tokens
        head = self.target.lm_head
        if head.tp_size > 1 and getattr(head, "parallel_mode", None) is not VocabParallelMode.FINE_GRAINED:
            return False
        if embedding.tp_size > 1 and getattr(embedding, "token_exchange_group", None) is None:
            return False
        reduce_group = getattr(embedding, "output_reduce_group", None)
        if reduce_group is not None and reduce_group.world_size > 1:
            return False
        return all(getattr(module, "tp_size", 1) == 1 for module in self.model.modules())

    def _requires_dp_vocab_sync(self):
        """Inspect the shared target modules, rather than global TP settings."""
        if self.dp_size <= 1:
            return False
        head = self.target.lm_head
        exchange = getattr(self.target.model.embed_tokens, "token_exchange_group", None)
        return (getattr(head, "parallel_mode", None) is VocabParallelMode.FINE_GRAINED and head.tp_size > 1) or (
            exchange is not None and exchange.world_size > 1
        )

    @torch.inference_mode()
    def capture(self):
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return

        def create_forward_fn(desc):
            batch = desc.num_tokens // self.num_query_per_req
            # Follow upstream HYV4 DFly: prepare an all-padding query and its
            # attention state OUTSIDE the graph. Only the query model is captured.
            self._prepare_query(None, 0, batch)
            metadata, slots = self._query_attention_state(desc, None)
            return lambda mode: self._run_query_model(desc.num_tokens, metadata, slots, mode)

        manager.capture(create_forward_fn)

    def _prepare_query(self, inputs, num_reqs, padded_batch, write_slots=False):
        # C8 draft queries have no writable target KV slots. The reuse adapter
        # builds C8/Top-K metadata after upstream has filled accepted query rows.
        real = getattr(self, "_real_num_reqs", None)
        num_reqs = num_reqs if real is None else min(num_reqs, real)
        self.reuse.prepare_query(num_reqs, self.input_buffers.positions)
        super()._prepare_query(
            self._dummy_propose_inputs() if inputs is None else inputs,
            num_reqs,
            padded_batch,
            write_slots=False,
        )

    def _query_attention_state(self, desc, seq_lens_cpu_upper_bound):
        return self.reuse.metadata, None

    @contextmanager
    def _proposal_context(
        self, input_batch, attn_metadata, *, dp_sync_state, dummy_run, is_profile, num_speculative_tokens, **inputs
    ):
        result = self.draft_tokens[: input_batch.num_reqs]
        participation = self._draft_participation(
            input_batch.num_reqs,
            self.query_capacity,
            dp_sync_state,
            num_speculative_tokens,
            dummy_run=dummy_run,
            is_profile=is_profile,
        )
        if participation.skip_drafts:
            yield result.fill_(-1), None
            return
        if dummy_run and is_profile:
            # Target KV is not allocated during memory profiling.
            self._profile_query_model(participation.num_reqs)
            yield result.fill_(-1), None
            return

        previous = self._real_num_reqs, self.cudagraph_manager
        self._real_num_reqs = participation.local_num_reqs
        try:
            if self._requires_dp_vocab_sync():
                if dp_sync_state is None or dp_sync_state is not self._coordinated_draft_dp_sync:
                    # The fallback vote agreed on participation and rows, but
                    # did not negotiate a graph mode.
                    dp_sync_state = None
                    self.cudagraph_manager = None
                query_inputs = input_batch
                if not participation.local_num_reqs:
                    query_inputs = self._dummy_propose_inputs()
                    inputs.update(
                        num_sampled=query_inputs.num_sampled,
                        num_rejected=query_inputs.num_rejected,
                        last_sampled=query_inputs.last_sampled,
                        last_hidden_states=query_inputs.last_hidden_states,
                        temperature=query_inputs.temperature,
                        seeds=query_inputs.seeds,
                    )
                input_batch = SimpleNamespace(
                    num_reqs=participation.num_reqs,
                    query_start_loc=query_inputs.query_start_loc,
                    positions=query_inputs.positions,
                    idx_mapping=query_inputs.idx_mapping,
                    seq_lens_cpu_upper_bound=self._proposal_seq_lens[: participation.num_reqs],
                )
                dummy_run, num_speculative_tokens = False, None

            with self.reuse.use_target_metadata(attn_metadata):
                yield (
                    result,
                    dict(
                        inputs,
                        input_batch=input_batch,
                        attn_metadata=attn_metadata,
                        dp_sync_state=dp_sync_state,
                        dummy_run=dummy_run,
                        skip_attn_for_dummy_run=False,
                        is_profile=is_profile,
                        num_speculative_tokens=num_speculative_tokens,
                    ),
                )
            if not participation.local_num_reqs:
                result.fill_(-1)
        finally:
            self._real_num_reqs, self.cudagraph_manager = previous

    def _profile_query_model(self, batch):
        if batch == 0:
            return
        positions = self.offsets.repeat(batch)
        if self.vllm_config.model_config.uses_mrope:
            positions = positions.expand(self.vllm_config.model_config.mrope_num_dims, -1)
        token_ids = positions[0] if positions.ndim == 2 else positions
        self.model(self.target.embed_input_ids(token_ids), positions)

    @contextmanager
    def _query_context(self, count, metadata):
        previous_pad = getattr(self, "_lmhead_pad_size", None)
        contexts = [(layer.self_attn, layer.self_attn.context) for layer in self.model.layers]
        self._lmhead_pad_size = count // self.num_query_per_req
        try:
            for attention, _ in contexts:
                attention.context = metadata[attention.layer_name]
            yield
        finally:
            self._lmhead_pad_size = previous_pad
            for attention, previous in contexts:
                attention.context = previous

    def _run_query_model(self, count, metadata, slots, cg_mode):
        with self._query_context(count, metadata):
            # The per-layer adapter consumes metadata through its context.
            super()._run_query_model(count, None, None, cg_mode)

    def _sample_step(self, step, hidden):
        batch = hidden.shape[0]
        return self.sample_draft(
            hidden,
            self.anchors[:batch] + step,
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            self._step_cols[step],
            self.draft_logits,
            spec_step_idx=step,
        )

    def propose(
        self,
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
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        with self._proposal_context(
            input_batch,
            attn_metadata,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
            last_hidden_states=last_hidden_states,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            last_sampled=last_sampled,
            temperature=temperature,
            seeds=seeds,
            slot_mappings=slot_mappings,
            aux_hidden_states=aux_hidden_states,
            next_prefill_tokens=next_prefill_tokens,
            mm_inputs=mm_inputs,
        ) as (result, prepared):
            if prepared is not None:
                super().propose(**prepared)
        return result
