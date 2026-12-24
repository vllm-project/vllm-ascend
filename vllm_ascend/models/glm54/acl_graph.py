# SPDX-License-Identifier: Apache-2.0
"""Stable inputs for GLM Loop decode graphs. Called outside stream capture."""

import torch


class DecodeBuffers:
    """One owner per SFA builder, shared across all its decode buckets.

    Builders can return fresh tensors (notably PCP slot permutations). Graph
    replay reads the capture addresses even after the Python metadata changes.
    Keep history, window and DCP-local coordinates in separate storage.
    """

    def __init__(self, config):
        self.tokens = max(
            config.scheduler_config.max_num_batched_tokens,
            getattr(config.compilation_config, "max_cudagraph_capture_size", None) or 0,
        )
        self.requests = config.scheduler_config.max_num_seqs + 1
        self.pcp = config.parallel_config.prefill_context_parallel_size
        self.buffers = {}
        self.extents = {}

    def _stage(self, obj, name, capacity, pad, *, prefix="", live=None):
        value = getattr(obj, name, None)
        if value is None:
            return
        key = prefix + name
        rows = value.shape[0]
        valid = rows if live is None else min(live, rows)
        if rows > capacity:
            raise ValueError(f"GLM-5.4 graph {key} exceeds capacity {capacity}")
        buf = self.buffers.get(key)
        if buf is None:
            buf = value.new_empty((capacity, *value.shape[1:]))
            self.buffers[key] = buf
        if buf.shape[1:] != value.shape[1:] or buf.dtype != value.dtype or buf.device != value.device:
            raise ValueError(f"GLM-5.4 graph {key} layout changed after capture")
        # A smaller replay can follow a larger graph. Clear stale rows without
        # reading any device length or synchronizing the stream with the host.
        end = max(self.extents.get(key, 0), rows)
        self.extents[key] = end
        buf[:valid].copy_(value[:valid])
        if valid < end:
            if pad is None and valid:
                buf[valid:end].copy_(value[valid - 1 : valid].expand_as(buf[valid:end]))
            else:
                buf[valid:end].fill_(pad or 0)
        setattr(obj, name, buf[:rows])

    def refresh(self, metadata):
        context = getattr(metadata, "dcp_context", None)
        if metadata.pcp_has_global_prefill or (context is not None and context.kv_gather_block_ids is not None):
            raise ValueError("GLM-5.4 history gathering requires eager prefill")
        live = metadata.num_actual_tokens
        self._stage(metadata, "positions", self.tokens, -1, live=live)
        # A gathered mapping contains peer rows beyond the local live prefix.
        expanded = metadata.pcp_partitioned and metadata.slot_mapping.shape[0] > metadata.num_input_tokens
        self._stage(metadata, "slot_mapping", self.tokens * self.pcp, -1, live=None if expanded else live)
        self._stage(metadata, "query_start_loc", self.requests + 1, None)
        metadata.cum_query_lens = metadata.query_start_loc[1:]
        self._stage(metadata, "seq_lens", self.requests, 0)
        self._stage(metadata, "block_table", self.requests, 0)
        if metadata.pcp_partitioned:
            # Rank-major slots include remote live tokens even on idle ranks.
            for name in ("pcp_slot_mapping", "pcp_prolog_global_slots", "pcp_prolog_local_slots"):
                self._stage(metadata, name, self.tokens * self.pcp, -1)
        if context is not None:
            self._stage(
                context,
                "slot_mapping",
                self.tokens * self.pcp,
                -1,
                prefix="dcp.",
                live=None if metadata.pcp_partitioned else live,
            )
            self._stage(context, "block_table", self.requests, 0, prefix="dcp.")
            self._stage(context, "seq_lens", self.requests, 0, prefix="dcp.")
        metadata.glm54_decode_graph = True


def refresh_decode_buffers(builder, metadata):
    buffers = getattr(builder, "_glm54_decode_buffers", None)
    if buffers is None:
        buffers = builder._glm54_decode_buffers = DecodeBuffers(builder.vllm_config)
    buffers.refresh(metadata)


def init_replicated_draft_graph(speculator, mode):
    """Provide global aux staging when upstream disables replicated PCP graphs."""
    if not getattr(speculator, "_replicated_pcp_draft", False) or speculator.context_kv_only:
        return False
    config = speculator.vllm_config
    if getattr(config.model_config.hf_text_config, "model_type", None) != "glm_loop_text":
        return False

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

    from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager

    if mode.decode_mode() != CUDAGraphMode.FULL or (
        speculator.attn_cg_support.min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value
    ):
        return False
    layers = get_eagle3_aux_layers_from_config(speculator.speculative_config)
    if not layers:
        return False
    # PCPManager restores the full token order before propose(). Never
    # capture a reference to rank-local outputs or to a temporary torch.cat.
    if speculator._aux_staging is None:
        speculator._aux_staging = torch.zeros(
            speculator._num_graph_context_tokens(speculator.max_num_reqs),
            len(layers) * config.model_config.get_hidden_size(),
            dtype=config.model_config.dtype,
            device=speculator.device,
        )
    speculator.query_cudagraph_manager = DFlashAclGraphManager(
        config,
        speculator.device,
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={speculator.num_query_per_req: speculator.max_num_reqs},
        speculator=speculator,
    )
    return True
