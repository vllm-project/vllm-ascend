# SPDX-License-Identifier: Apache-2.0
"""DSpark decode graphs with independent context and query capacities."""

import copy

import torch
from vllm_ascend._310p.idle_graph_310 import DSparkDevicePreparation310
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import set_ascend_forward_context


class DSparkGraph310:
    """Capture KV projection, draft backbone, LM head and Markov sampling.

    The target supplies up to B*(K+1) context states, while DSpark queries
    B*K positions. Each capacity owns its graph and attention metadata.
    Dummy rows never write the cache (slot=-1); all lengths
    and block tables consumed during replay reside in persistent device buffers.
    Prefill and mixed batches keep the eager path.
    """

    def __init__(self, proposer, batch_size=None):
        self.proposer = proposer
        self.batch_size = proposer.max_batch_size if batch_size is None else batch_size
        self.query_tokens = self.batch_size * proposer.num_query_per_req
        self.context_tokens = self.batch_size * (proposer.num_speculative_tokens + 1)
        self.graph = None
        self.output = None
        self.metadata = {}
        self.group_metadata = {}
        self.indices = None

    def can_run(self, kwargs):
        if hasattr(self, "_idle_preparation") and getattr(self, "_idle_pending", None) is None:
            return False
        return (
            bool(kwargs["multi_steps_attn_metadata"])
            and not kwargs.get("is_prefill")
            and self.proposer._dflash_num_context
            == (kwargs["num_input_tokens"] // self.proposer.num_query_per_req)
            * (self.proposer.num_speculative_tokens + 1)
        )

    def _prepare(self, kwargs):
        p = self.proposer
        batch_size = kwargs["num_input_tokens"] // p.num_query_per_req
        num_queries = kwargs["num_input_tokens"]
        num_context = p._dflash_num_context
        if batch_size < self.batch_size:
            p.input_ids[num_queries : self.query_tokens].fill_(p.parallel_drafting_token_id)
            p.positions[num_queries : self.query_tokens].zero_()
            p._dflash_hidden_states[num_context : self.context_tokens].zero_()
            p._context_positions_buffer[num_context : self.context_tokens].zero_()
            p._dspark_seed_buffer[batch_size : self.batch_size].zero_()
        if self.indices is None:
            indices = torch.arange(self.query_tokens, device=p.device, dtype=torch.int32)
            indices = indices.view(self.batch_size, p.num_query_per_req)
            self.indices = (
                (indices[:, : p.num_speculative_tokens] if p.sample_from_anchor else indices[:, 1:])
                .contiguous()
                .flatten()
            )
        sources = kwargs["multi_steps_attn_metadata"][0]
        for group in p.draft_attn_groups:
            gid = group.kv_cache_group_id
            source = sources[group.layer_names[0]]
            if batch_size < self.batch_size:
                p._per_group_query_slot_mapping_buffers[gid][num_queries : self.query_tokens].fill_(-1)
                p._per_group_context_slot_mapping_buffers[gid][num_context : self.context_tokens].fill_(-1)
            if gid not in self.group_metadata:
                meta = copy.copy(source)
                meta.num_actual_tokens = self.query_tokens
                meta.num_decode_tokens = self.query_tokens
                meta.num_decodes = self.batch_size
                meta.num_prefills = 0
                meta.max_query_len = p.num_query_per_req
                meta.query_lens_cpu = torch.full(
                    (self.batch_size,), p.num_query_per_req, dtype=torch.int32, pin_memory=True
                )
                meta.query_start_loc = (
                    torch.arange(self.batch_size + 1, dtype=torch.int32, device=p.device) * p.num_query_per_req
                )
                meta.actual_seq_lengths_q = [(i + 1) * p.num_query_per_req for i in range(self.batch_size)]
                meta.seq_lens = torch.empty(self.batch_size, dtype=source.seq_lens.dtype, device=p.device)
                meta.block_tables = source.block_tables.new_zeros((self.batch_size, source.block_tables.shape[1]))
                meta.slot_mapping = p._per_group_query_slot_mapping_buffers[gid][: self.query_tokens]
                self.group_metadata[gid] = meta
                for name in group.layer_names:
                    self.metadata[name] = meta
            meta = self.group_metadata[gid]
            meta.seq_lens[:batch_size].copy_(source.seq_lens[:batch_size])
            meta.block_tables[:batch_size].copy_(source.block_tables[:batch_size])
            if batch_size < self.batch_size:
                meta.seq_lens[batch_size:].fill_(p.num_query_per_req)
                meta.block_tables[batch_size:].zero_()

    def run(self, runnable, kwargs):
        self._prepare(kwargs)
        pending = getattr(self, "_idle_pending", None)
        if self.graph is None and pending is not None and not hasattr(self, "_idle_preparation"):
            self._idle_preparation = DSparkDevicePreparation310(self, pending)
        p = self.proposer
        original_context_tokens = p._dflash_num_context
        p._dflash_num_context = self.context_tokens
        graph_kwargs = dict(kwargs)
        graph_kwargs.update(
            num_input_tokens=self.query_tokens,
            batch_size=self.batch_size,
            token_indices_to_sample=self.indices,
            multi_steps_attn_metadata=[self.metadata],
            num_tokens=self.query_tokens,
        )
        try:
            with set_ascend_forward_context(
                self.metadata,
                p.vllm_config,
                num_tokens=self.query_tokens,
                num_actual_tokens=self.query_tokens,
                is_draft_model=True,
                aclgraph_runtime_mode=CUDAGraphMode.NONE,
                draft_attn_metadatas=[self.metadata],
                skip_compiled=True,
            ):
                if self.graph is None:
                    # KV inserts are idempotent here: no recurrent draft state.
                    if pending is not None:
                        self._idle_preparation.run()
                    runnable(**graph_kwargs)
                    torch.npu.synchronize()
                    graph = torch.npu.NPUGraph()
                    ctx = get_forward_context()
                    ctx.capturing = True
                    try:
                        with torch.npu.graph(graph):
                            if pending is not None:
                                self._idle_preparation.run()
                            self.output = runnable(**graph_kwargs)
                    finally:
                        ctx.capturing = False
                    self.graph = graph
                    if pending is not None:
                        logger.info("DSpark 310P graph includes FC and input preparation: batch=%d", self.batch_size)
                    logger.info(
                        "DSpark 310P graph captured: batch=%d query=%d context=%d; backbone+KV+LM+Markov",
                        self.batch_size,
                        self.query_tokens,
                        self.context_tokens,
                    )
                # Capture records work without producing a real request result.
                if hasattr(self, "_idle_preparation"):
                    assert pending is not None, "Expanded draft graph needs current preparation inputs"
                    self._idle_preparation.stage(pending)
                self.graph.replay()
                self._idle_pending = None
        finally:
            p._dflash_num_context = original_context_tokens
        return self.output[: kwargs["num_input_tokens"] // p.num_query_per_req]


class DSparkGraphPool310:
    """Use the smallest configured target batch capacity that fits the draft.

    Target capture sizes count K+1 tokens per request. The corresponding
    draft graph uses num_query_per_req tokens and keeps its own output and
    attention buffers, while input staging buffers belong to the proposer.
    """

    def __init__(self, proposer):
        self.proposer = proposer
        stride = proposer.num_speculative_tokens + 1
        sizes = proposer.vllm_config.compilation_config.cudagraph_capture_sizes or []
        capacities = sorted(
            {size // stride for size in sizes if size % stride == 0 and 0 < size // stride <= proposer.max_batch_size}
        )
        if not capacities:
            capacities = [proposer.max_batch_size]
        self.graphs = {batch: DSparkGraph310(proposer, batch) for batch in capacities}

    def _select(self, kwargs):
        batch = kwargs["num_input_tokens"] // self.proposer.num_query_per_req
        return next((graph for capacity, graph in self.graphs.items() if batch <= capacity), None)

    def can_run(self, kwargs):
        graph = self._select(kwargs)
        return graph is not None and graph.can_run(kwargs)

    def run(self, runnable, kwargs):
        graph = self._select(kwargs)
        assert graph is not None
        return graph.run(runnable, kwargs)
