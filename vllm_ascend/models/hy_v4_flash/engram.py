# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse upstream Engram storage/loading and the public Ascend lookback hook."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce
from vllm.models.hy_v4_flash.common.engram import FlashEmbedding, loads_dummy_weights
from vllm.models.hy_v4_flash.common.engram import FlashEngram as UpstreamFlashEngram
from vllm.models.hy_v4_flash.common.engram import FlashNgramHashState as UpstreamFlashNgramHashState
from vllm.triton_utils import triton

from vllm_ascend.ops.hy_v4_flash import gated_engram_update, hash_ngrams, lookup_norm
from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel
from vllm_ascend.worker.v2.model_states.default import AscendModelState


class FlashNgramHashState(UpstreamFlashNgramHashState):
    def prepare_hashes(self, input_ids, lookback, metadata, output):
        output.fill_(-1)
        if metadata is None or metadata.num_actual_tokens == 0:
            return
        if self.layout.lookup_table is None:
            raise ValueError("Missing checkpoint Engram token map")
        if lookback is None or lookback.shape[1] != self.lookback_depth:
            raise ValueError("HY4 Flash requires Model Runner V2 lookback tokens")
        starts = metadata.query_start_loc_cpu[: metadata.num_reqs + 1].tolist()
        for request, (start, stop) in enumerate(zip(starts, starts[1:])):
            output[:, start:stop] = hash_ngrams(input_ids[start:stop], lookback[request], self)


class _FlashEmbedding(FlashEmbedding):
    def __init__(self, sizes, dim, dtype, cpu_offload):
        # This implementation performs an ordinary CPU gather followed by H2D,
        # so it does not require CUDA UVA registration from the upstream ctor.
        with torch.device("cpu") if cpu_offload else nullcontext():
            super().__init__(sizes, dim, dtype, cpu_offload=False)
        self.cpu_offload = cpu_offload

    def tables(self):
        return self.embedding.weight, self.embedding.weight_scale_inv


class FlashEngram(UpstreamFlashEngram):
    def __init__(self, vllm_config, layout, layer_id, prefix):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        sizes = [size for order in layout.primes[layout.layer_ids.index(layer_id)] for size in order]
        dtype = None
        if loads_dummy_weights(vllm_config):
            dtype = torch.float8_e4m3fn if config.engram_fp8_embedding else torch.bfloat16
        self.multi_head_embedding = _FlashEmbedding(
            sizes, layout.head_dim, dtype, vllm_config.engram_config.cpu_offload
        )
        local = self.multi_head_embedding
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        self.total_width = len(sizes) * layout.head_dim
        self.start, self.stop = local.head_start * layout.head_dim, local.head_end * layout.head_dim
        self.rank = get_tensor_model_parallel_rank()
        shapes = {
            "proj_weight": (self.hc_mult + 1, self.hidden_size, self.stop - self.start),
            "proj_bias": (self.hc_mult + 1, self.hidden_size),
            "lookup_norm_weight": (local.head_end - local.head_start, layout.head_dim),
            "key_norm_weight": (self.hc_mult, self.hidden_size),
            "query_norm_weight": (self.hc_mult, self.hidden_size),
            "hc_scale_weight": (self.hc_mult, self.hidden_size),
            "unified_pre_gamma": (self.hidden_size,),
        }
        for name, shape in shapes.items():
            setattr(self, name, nn.Parameter(torch.empty(shape), requires_grad=False))

    def forward(self, hidden, hashes):
        local = self.multi_head_embedding
        table, scales = local.tables()
        rows = lookup_norm(
            table,
            scales,
            hashes[:, local.head_start : local.head_end],
            local.vocab_start,
            local.vocab_end,
            self.lookup_norm_weight,
            hidden.dtype,
        )
        projections = F.linear(rows, self.proj_weight.flatten(0, 1), self.proj_bias.flatten())
        if local.tp_size > 1:
            projections = tensor_model_parallel_all_reduce(projections)
        return gated_engram_update(hidden, projections, hashes, self)


class FlashModelState(AscendModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.lookback = torch.full(
            (self.max_num_reqs, model.token_lookback_depth), -1, dtype=torch.int32, device=device
        )

    def prepare_engram_inputs(self, input_batch, req_states):
        if self.lookback.shape[1] == 0:
            return {}
        if input_batch.is_dummy:
            self.lookback.fill_(-1)
        else:
            history = req_states.all_token_ids.gpu
            depth = self.lookback.shape[1]
            _gather_lookback_kernel[(self.lookback.shape[0],)](
                self.lookback,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                history,
                history.stride(0),
                input_batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        return {"lookback_token_ids": self.lookback}

    def prepare_engram_dummy_inputs(self, num_reqs, num_tokens):
        self.lookback.fill_(-1)
        return {"lookback_token_ids": self.lookback} if self.lookback.shape[1] else {}
