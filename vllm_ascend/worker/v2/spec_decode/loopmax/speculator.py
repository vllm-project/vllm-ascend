# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""LoopMax proposals on top of MRV2's native target verification."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch.nn import functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.models.huginn import RavenAttention, RavenForCausalLM
from vllm_ascend.models.huginn_c220 import load_kernels
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p
from vllm_ascend.worker.v2.sample.gumbel import gumbel_sample

from .config import (
    BLOCK_SIZE,
    FULL_DEPTH,
    MAX_DRAFT_TOKENS,
    MIN_MATCH,
    SHALLOW_DEPTH,
    use_batch_invariant_verification,
    validate_loopmax_runner,
)
from .graph import (
    LoopMaxConditionalProposalGraph,
    LoopMaxExtendedBlockGraph,
    LoopMaxExtendedPrefix,
    LoopMaxProposalGraph,
)
from .verification import shallow_extension

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch

MAX_GRAPH_STOP_TOKENS = 32
TARGET_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
# Independent streams for block tokens, shallow acceptance, and the shallow anchor.
SHALLOW_ACCEPTANCE_SALT = 0x36D65B11
SHALLOW_ANCHOR_SALT = 0x5A92873D
ROUND_SEED_STRIDE = 0x9E3779B1


@dataclass(frozen=True)
class LoopMaxRequest:
    req_id: str
    stops: tuple[int, ...] | None
    token_limit: int | None
    sampled: bool = False
    top_p: float = 1.0


def _nucleus_logits(logits: torch.Tensor, temperature: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    scaled = logits.float() / temperature
    filtered = apply_top_k_top_p(scaled, k=None, p=top_p.expand(logits.shape[0]).contiguous())
    cutoff = logits.masked_fill(torch.isneginf(filtered), torch.inf).amin(dim=-1, keepdim=True)
    # Huginn includes every token tied at the cutoff. Keep raw logits for the
    # sampler and verifier, which both apply the draft temperature themselves.
    return logits.masked_fill(logits < cutoff, -torch.inf)


def load_drafter(
    path: str, config, device: torch.device, *, revision: str | None = None
) -> tuple[list[RavenAttention], int]:
    directory = Path(path)
    required = ("metadata.json", "draft_config.json", "drafter.safetensors")
    if not directory.is_dir():
        directory = Path(snapshot_download(path, revision=revision, allow_patterns=list(required)))
    metadata = json.loads((directory / "metadata.json").read_text())
    architecture = json.loads((directory / "draft_config.json").read_text())
    loops = architecture.get("draft_loops")
    expected = {
        "target_model": "tomg-group-umd/huginn-0125",
        "target_revision": TARGET_REVISION,
        "memory_loop": FULL_DEPTH,
        "block_size": BLOCK_SIZE,
        "mask_token_id": 0,
        "dtype": "bfloat16",
        "drafter_architecture": "huginn_attention",
        "draft_loops": loops,
    }
    expected_layout = {
        "draft_arch": "huginn_attention",
        "block_size": BLOCK_SIZE,
        "memory_loop": FULL_DEPTH,
        "prelude_layers": 2,
        "core_layers": 4,
        "coda_layers": 2,
        "mask_token_id": 0,
        "per_loop_kv": "full",
        "prefix_kv": "native_post_rope",
        "prefix_visibility": "strict_before_anchor",
        "in_block_attention": "bidirectional",
        "latent_init": "position_matched_truncated_normal_v1",
        "latent_seed": 0,
        "tail_latent_seed": 1,
        "tail_rope": "native_extrapolation",
        "hidden_size": config.hidden_size,
        "head_dim": config.head_dim,
        "num_attention_heads": config.num_attention_heads,
        "trainable": ["Wqkv.weight", "proj.weight", "qk_bias"],
        "draft_loops": loops,
    }
    contract = metadata.get("contract", {})
    if (
        metadata.get("format_version") != 2
        or metadata.get("smoke_test_only")
        or contract.get("mask_embedding") != "frozen_target_lookup"
        or contract.get("memory_prefix") != "position < anchor"
        or contract.get("label_alignment") != "same_position"
        or any(contract.get("config", {}).get(k) != v for k, v in expected.items())
        or loops not in (1, 2, 4, 8)
        or architecture != expected_layout
        or architecture != metadata.get("drafter_architecture_config")
    ):
        raise ValueError("Incompatible Huginn-0125 LoopMax drafter export")
    with torch.device("meta"):
        attentions = [RavenAttention(config) for _ in range(8)]
    with safe_open(directory / "drafter.safetensors", framework="pt", device="cpu") as weights:
        expected_keys = {
            f"attentions.{i}.{name}"
            for i, attention in enumerate(attentions)
            for name, _ in attention.named_parameters()
        }
        if set(weights.keys()) != expected_keys:
            raise ValueError("Unexpected Huginn LoopMax drafter weights")
        for i, attention in enumerate(attentions):
            state = {}
            for name, parameter in attention.named_parameters():
                tensor = weights.get_tensor(f"attentions.{i}.{name}")
                if name == "qk_bias" and tensor.ndim == 4:
                    tensor = tensor.squeeze(1)
                if tensor.dtype != torch.bfloat16 or tensor.shape != parameter.shape:
                    raise ValueError(f"Invalid Huginn LoopMax tensor attentions.{i}.{name}")
                state[name] = tensor
            attention.load_state_dict(state, assign=True)
            attention.requires_grad_(False).eval().to(device)
    return attentions, loops


class PrefixAttention:
    """Read committed native KV pages and keep proposed KV in tensors local to a draft."""

    def __init__(self, pages: torch.Tensor, prefix_length: torch.Tensor, heads: int, head_dim: int):
        self.pages = pages
        self.prefix_length = prefix_length
        self.heads = heads
        self.head_dim = head_dim

    def apply(
        self,
        layer: "Attention",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        causal: bool,
        staged: tuple[torch.Tensor, torch.Tensor] | None = None,
        staged_rows: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        key_cache, value_cache = layer.kv_cache
        if key_cache.ndim != 4 or key_cache.shape[-2:] != (self.heads, self.head_dim):
            raise ValueError("LoopMax requires native page-major NHD KV")
        key_prefix = key_cache.index_select(0, self.pages).flatten(0, 1)
        value_prefix = value_cache.index_select(0, self.pages).flatten(0, 1)
        key = key.view(-1, self.heads, self.head_dim)
        value = value.view_as(key)
        query = query.view_as(key)
        rows = query.shape[0]
        context = torch.arange(key_prefix.shape[0], device=query.device) < self.prefix_length
        current = torch.ones((rows, rows), dtype=torch.bool, device=query.device)
        if causal:
            current = current.tril()
        keys = [key_prefix, key]
        values = [value_prefix, value]
        mask = [context.expand(rows, -1), current]
        if staged is not None:
            assert staged_rows is not None
            keep = torch.arange(staged[0].shape[0], device=query.device) < staged_rows
            keys.insert(1, staged[0].view(-1, self.heads, self.head_dim))
            values.insert(1, staged[1].view(-1, self.heads, self.head_dim))
            mask.insert(1, keep.expand(rows, -1))
        keys_tensor, values_tensor = torch.cat(keys), torch.cat(values)
        visible = torch.cat(mask, dim=1)

        if query.device.type == "npu":
            # Draft and shallow checks only propose tokens. Use the regular
            # masked BSND operator even when the full-depth target runs with
            # batch-invariant attention.
            output, _ = torch.ops.npu.npu_fused_infer_attention_score(
                query.unsqueeze(0),
                keys_tensor.unsqueeze(0),
                values_tensor.unsqueeze(0),
                num_heads=self.heads,
                num_key_value_heads=self.heads,
                input_layout="BSND",
                atten_mask=~visible,
                scale=self.head_dim**-0.5,
                sparse_mode=0,
                pre_tokens=2147483647,
                next_tokens=2147483647,
            )
            return output.reshape(rows, -1)
        output = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            keys_tensor.transpose(0, 1).unsqueeze(0),
            values_tensor.transpose(0, 1).unsqueeze(0),
            attn_mask=visible,
        )
        return output.squeeze(0).transpose(0, 1).reshape(rows, -1)


class LoopMaxSpeculator(BaseSpeculator):
    def __init__(self, vllm_config: "VllmConfig", device: torch.device):
        validate_loopmax_runner(vllm_config)
        self.vllm_config = vllm_config
        self.device = device
        self.greedy_draft = vllm_config.speculative_config.draft_sample_method == "greedy"
        self.max_context = vllm_config.model_config.max_model_len
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.model: RavenForCausalLM | None = None
        self.proposal_rms_ops = None
        self.requests: dict[int, LoopMaxRequest] = {}
        self.draft_token_limits: dict[str, int] = {}
        self.offsets = torch.arange(BLOCK_SIZE, device=device)
        self.window_offsets = torch.arange(vllm_config.speculative_config.num_speculative_tokens, device=device)
        self.proposal_graphs: dict[int, LoopMaxProposalGraph] = {}
        self.sampled_proposal_graphs: dict[int, LoopMaxProposalGraph] = {}
        self.nucleus_proposal_graphs: dict[int, LoopMaxProposalGraph] = {}
        self.nucleus_first_block_graphs: dict[int, LoopMaxProposalGraph] = {}
        self.extended_proposal_graphs: dict[tuple[int, bool], LoopMaxExtendedBlockGraph] = {}
        self.extended_prefix: LoopMaxExtendedPrefix | None = None
        self._sampling_cache: DraftLogitsCache | None = None
        self.graph_enabled = False
        self.batch_invariant_verification = use_batch_invariant_verification()
        if self.batch_invariant_verification:
            logger.info("LoopMax uses batched target verification with AscendC batch-invariant kernels.")

    def bind_model(self, model: RavenForCausalLM) -> None:
        if not isinstance(model, RavenForCausalLM) or not model.loopmax:
            raise ValueError("LoopMax requires a registered Huginn-0125 target")
        if model.transformer.wte.weight.dtype != torch.bfloat16:
            raise ValueError("LoopMax requires BF16 Huginn-0125")
        spec = self.vllm_config.speculative_config
        config = self.vllm_config.model_config.hf_config
        self.draft_weights, self.draft_loops = load_drafter(spec.model, config, self.device, revision=spec.revision)
        for attention in self.draft_weights:
            attention.fused_qkv_rope = model.fused_qkv_rope
            attention.loopmax_qkv_ops = model.loopmax_qkv_ops
            attention.loopmax_attn_out_ops = model.loopmax_attn_out_ops
            attention.process_weights_after_loading()
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.proposal_rms_ops = model.loopmax_gate_up_ops or load_kernels(
            config, model.transformer.wte.weight, proposal_rms=True
        )
        self.model = model

    def init_cudagraph_manager(self, cudagraph_mode) -> None:
        self.proposal_graphs.clear()
        self.sampled_proposal_graphs.clear()
        self.nucleus_proposal_graphs.clear()
        self.nucleus_first_block_graphs.clear()
        self.extended_proposal_graphs.clear()
        self.graph_enabled = self.device.type == "npu" and cudagraph_mode in (
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL,
        )

    def capture(self) -> None:
        if not self.graph_enabled:
            return
        assert self.model is not None
        page_counts = self._proposal_page_counts()
        if self.window_offsets.numel() > MAX_DRAFT_TOKENS:
            self._capture_extended_blocks(page_counts)
            return
        pool = torch.npu.graph_pool_handle()
        conditional_refill = self.greedy_draft and self.batch_invariant_verification
        refill_pool = torch.npu.graph_pool_handle() if conditional_refill or not self.greedy_draft else None
        for count in page_counts:
            if conditional_refill:
                self.proposal_graphs[count] = LoopMaxConditionalProposalGraph(
                    self._prepare_draft_window,
                    self._refill_draft_window,
                    count,
                    MAX_GRAPH_STOP_TOKENS,
                    self.device,
                    pool,
                    refill_pool,
                )
            else:
                self.proposal_graphs[count] = LoopMaxProposalGraph(
                    self._draft_window, count, MAX_GRAPH_STOP_TOKENS, self.device, pool
                )
            if not self.greedy_draft:
                self.sampled_proposal_graphs[count] = LoopMaxProposalGraph(
                    self._sampled_window, count, MAX_GRAPH_STOP_TOKENS, self.device, pool, sampling=True
                )
                self.nucleus_first_block_graphs[count] = LoopMaxProposalGraph(
                    self._nucleus_first_block,
                    count,
                    MAX_GRAPH_STOP_TOKENS,
                    self.device,
                    pool,
                    sampling=True,
                    nucleus=True,
                )
                self.nucleus_proposal_graphs[count] = LoopMaxConditionalProposalGraph(
                    self._prepare_nucleus_window,
                    self._refill_nucleus_window,
                    count,
                    MAX_GRAPH_STOP_TOKENS,
                    self.device,
                    pool,
                    refill_pool,
                    nucleus=True,
                )
        logger.info("Captured Huginn LoopMax proposal ACLGraphs for page counts %s", page_counts)

    def _proposal_page_counts(self) -> list[int]:
        assert self.model is not None
        page_size = self.model.cache_layers[0].kv_cache[0].shape[1]
        max_pages = ceil(self.max_context / page_size)
        return [*(1 << index for index in range((max_pages - 1).bit_length())), max_pages]

    def _get_extended_prefix(self) -> LoopMaxExtendedPrefix:
        if self.extended_prefix is not None:
            return self.extended_prefix
        assert self.model is not None
        stage_shape = (self.window_offsets.numel() + 1 - BLOCK_SIZE, self.heads, self.head_dim)
        dtype = self.model.transformer.wte.weight.dtype
        shallow_layers = [*range(2 + 4 * SHALLOW_DEPTH), self.model.shallow_coda, self.model.shallow_coda + 1]
        shallow_prefix = {
            index: (
                torch.zeros(stage_shape, dtype=dtype, device=self.device),
                torch.zeros(stage_shape, dtype=dtype, device=self.device),
            )
            for index in shallow_layers
        }
        draft_prefix = shallow_prefix.copy()
        self._stage_shallow_prefix(draft_prefix)
        self.extended_prefix = LoopMaxExtendedPrefix(shallow_prefix, draft_prefix)
        return self.extended_prefix

    def _capture_extended_blocks(self, page_counts: list[int]) -> None:
        draft_pool = torch.npu.graph_pool_handle()
        shallow_pool = torch.npu.graph_pool_handle()
        prefix = self._get_extended_prefix()

        def make_attention(pages, prefix_length):
            return PrefixAttention(pages, prefix_length, self.heads, self.head_dim)

        for count in page_counts:
            for sampled in (False,) if self.greedy_draft else (False, True):
                self.extended_proposal_graphs[count, sampled] = LoopMaxExtendedBlockGraph(
                    self._run_blocks,
                    make_attention,
                    count,
                    self.device,
                    prefix,
                    draft_pool,
                    shallow_pool,
                    sampled=sampled,
                )
        logger.info("Captured Huginn LoopMax extended draft and shallow ACLGraphs for page counts %s", page_counts)

    def _propose_window(
        self,
        anchor,
        prefix_length,
        pages,
        stops,
        *sampling_inputs,
        nucleus=False,
        first_block_only=False,
        req_id=None,
        expect_refill=False,
    ):
        if first_block_only:
            self.draft_token_limits[req_id] = BLOCK_SIZE - 1
            graphs = self.nucleus_first_block_graphs
            proposal_kind = "sampled nucleus "
        elif nucleus:
            graphs = self.nucleus_proposal_graphs
            proposal_kind = "sampled nucleus "
        elif sampling_inputs:
            graphs = self.sampled_proposal_graphs
            proposal_kind = "sampled "
        else:
            graphs = self.proposal_graphs
            proposal_kind = ""
        if graphs and stops.numel() <= MAX_GRAPH_STOP_TOKENS:
            for count, graph in graphs.items():
                if count >= pages.numel():
                    logger.info_once(
                        "Replaying Huginn LoopMax %sproposal ACLGraph with %d KV pages%s",
                        proposal_kind,
                        count,
                        " (first block only)" if first_block_only else "",
                    )
                    if isinstance(graph, LoopMaxConditionalProposalGraph):
                        tokens, refilled = graph.replay(
                            anchor, prefix_length, pages, stops, *sampling_inputs, expect_refill=expect_refill
                        )
                        if not refilled:
                            self.draft_token_limits[req_id] = BLOCK_SIZE - 1
                        return tokens
                    return graph.replay(anchor, prefix_length, pages, stops, *sampling_inputs)
        if first_block_only:
            return self._nucleus_first_block(anchor, prefix_length, pages, stops, *sampling_inputs)
        if nucleus:
            first, extend, refill_inputs = self._prepare_nucleus_window(
                anchor, prefix_length, pages, stops, *sampling_inputs
            )
            if bool(extend):
                return self._refill_nucleus_window(prefix_length, pages, *refill_inputs)
            self.draft_token_limits[req_id] = BLOCK_SIZE - 1
            return first
        if sampling_inputs:
            return self._sampled_window(anchor, prefix_length, pages, stops, *sampling_inputs)
        return self._draft_window(anchor, prefix_length, pages, stops)

    def reset_state(self) -> None:
        self.requests.clear()
        self.draft_logits = None
        self.draft_token_limits.clear()

    def update_max_model_len(self, max_model_len: int) -> None:
        if self.max_context != max_model_len:
            # A proposal graph captured the previous context limit and page sizes.
            self.proposal_graphs.clear()
            self.sampled_proposal_graphs.clear()
            self.nucleus_proposal_graphs.clear()
            self.nucleus_first_block_graphs.clear()
            self.extended_proposal_graphs.clear()
            self.max_context = max_model_len

    def add_request(self, req_index: int, new_req_data: "NewRequestData") -> None:
        params = new_req_data.sampling_params
        stops = None
        token_limit = None
        if (
            params is not None
            and new_req_data.lora_request is None
            and not params.structured_outputs
            and params.presence_penalty == params.frequency_penalty == 0
            and params.repetition_penalty == 1
            and params.min_tokens == 0
            and params.logprobs is None
            and getattr(params, "thinking_token_budget", None) is None
            and not (params.logit_bias or params.allowed_token_ids or params.bad_words)
        ):
            stop_tokens = set(params.stop_token_ids)
            if not params.ignore_eos:
                stop_tokens.update(params.all_stop_token_ids)
            stops = tuple(sorted(stop_tokens))
            if params.max_tokens is not None:
                token_limit = new_req_data.prompt_len + params.max_tokens
        self.requests[req_index] = LoopMaxRequest(
            new_req_data.req_id,
            stops,
            token_limit,
            sampled=params is not None and params.temperature > 0,
            top_p=params.top_p if params is not None else 1.0,
        )

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        self.requests = {i: request for i, request in self.requests.items() if request.req_id not in finished_req_ids}
        for req_id in finished_req_ids:
            self.draft_token_limits.pop(req_id, None)

    def _run_blocks(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        attention: PrefixAttention,
        *,
        draft: bool,
        staged: dict[int, tuple[torch.Tensor, torch.Tensor]],
        staged_rows: torch.Tensor | int | None = None,
        shallow_prefix: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        # Target and draft reuse the same MLPs, adapter, and coda weights. Only
        # the eight attention modules and the logical cache layers differ.
        model = self.model
        assert model is not None and model.initial_states is not None
        layers = model.transformer
        rotation = model.rotation(positions)
        weights: Sequence[RavenAttention | None]
        if draft:
            weights = self.draft_weights
        else:
            weights = [None] * 8
        # Pass the optional kernel only through proposal calls. These blocks
        # share weights with the full-depth verifier.
        rms_ops = self.proposal_rms_ops
        prefix = staged if draft else shallow_prefix

        def block(layer, index, weight, hidden, save=False):
            def attend(q, k, v):
                if save and not draft:
                    staged[index] = k, v
                return attention.apply(
                    model.cache_layers[index],
                    q,
                    k,
                    v,
                    causal=not draft,
                    staged=prefix.get(index) if prefix is not None else None,
                    staged_rows=staged_rows,
                )

            result, _ = layer(hidden, *rotation, attend, None, draft_attention=weight, rms_ops=rms_ops)
            return result

        embedded = model.embed_input_ids(ids) * model.embed_scale
        for i, layer in enumerate(layers.prelude):
            embedded = block(layer, i, weights[i], embedded, save=True)
        hidden = model.initial_states.index_select(0, positions)
        for depth in range(self.draft_loops if draft else SHALLOW_DEPTH):
            hidden = model.project_adapter(hidden, embedded)
            logical_depth = FULL_DEPTH - 1 if draft else depth
            for i, layer in enumerate(layers.core_block):
                hidden = block(
                    layer,
                    2 + 4 * logical_depth + i,
                    weights[2 + i],
                    hidden,
                    save=depth == SHALLOW_DEPTH - 1 or shallow_prefix is not None,
                )
        hidden = layers.ln_f(hidden, rms_ops=rms_ops)
        first = model.final_coda if draft else model.shallow_coda
        for i, layer in enumerate(layers.coda):
            hidden = block(layer, first + i, weights[6 + i], hidden, save=True)
        hidden = layers.ln_f(hidden, rms_ops=rms_ops)
        if return_logits:
            return model.compute_logits(hidden[1:] if draft else hidden)
        return model.compute_proposal_token_ids(hidden, skip_first=draft)

    def _stage_shallow_prefix(self, staged: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> None:
        for i in range(4):
            staged[2 + 4 * (FULL_DEPTH - 1) + i] = staged[2 + 4 * (SHALLOW_DEPTH - 1) + i]
        assert self.model is not None
        for i in range(2):
            staged[self.model.final_coda + i] = staged[self.model.shallow_coda + i]

    def _prepare_draft_window(
        self, anchor: torch.Tensor, prefix_length: torch.Tensor, pages: torch.Tensor, stops: torch.Tensor
    ):
        attention = PrefixAttention(pages, prefix_length, self.heads, self.head_dim)
        mask_ids = torch.zeros(BLOCK_SIZE - 1, dtype=torch.long, device=self.device)
        positions = (prefix_length + self.offsets).clamp(max=self.max_context - 1)
        first = self._run_blocks(torch.cat((anchor, mask_ids)), positions, attention, draft=True, staged={})
        staged: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        ids = torch.cat((anchor, first))
        predictions = self._run_blocks(ids, positions, attention, draft=False, staged=staged)
        rows, bonus, extend = shallow_extension(ids, predictions, stops, MIN_MATCH)
        valid = prefix_length + BLOCK_SIZE <= self.max_context
        extend = extend & valid & (prefix_length + rows + BLOCK_SIZE <= self.max_context)

        # Map the verified shallow tail to the final-loop layers the drafter reads.
        self._stage_shallow_prefix(staged)
        first_padded = torch.where(valid, F.pad(first, (0, BLOCK_SIZE), value=-1), -1)
        return first_padded, extend, (first, rows, bonus, staged)

    def _refill_draft_window(self, prefix_length, pages, first, rows, bonus, staged):
        attention = PrefixAttention(pages, prefix_length, self.heads, self.head_dim)
        mask_ids = torch.zeros_like(self.offsets[1:])
        next_positions = (prefix_length + rows + self.offsets).clamp(max=self.max_context - 1)
        second = self._run_blocks(
            torch.cat((bonus, mask_ids)), next_positions, attention, draft=True, staged=staged, staged_rows=rows
        )

        suffix = torch.cat((bonus, second))
        prefix_count = rows - 1
        offsets = self.window_offsets
        extended = torch.where(
            offsets < prefix_count,
            first[offsets.clamp(max=BLOCK_SIZE - 2)],
            suffix[(offsets - prefix_count).clamp(0, BLOCK_SIZE - 1)],
        )
        return torch.where(offsets < prefix_count + BLOCK_SIZE, extended, -1)

    def _draft_window(
        self, anchor: torch.Tensor, prefix_length: torch.Tensor, pages: torch.Tensor, stops: torch.Tensor
    ) -> torch.Tensor:
        first, extend, inputs = self._prepare_draft_window(anchor, prefix_length, pages, stops)
        extended = self._refill_draft_window(prefix_length, pages, *inputs)
        return torch.where(extend, extended, first)

    def _draw(self, logits, positions, temperature, seed, *, apply_temperature=True, is_drafting=True):
        # Ascend's ordinary target sampler draws one categorical threshold.
        # Using Gumbels here would consume the same seed differently.
        sample = gumbel_sample if is_drafting else categorical_sample
        return sample(
            logits,
            torch.zeros_like(positions),
            temperature,
            seed,
            positions,
            apply_temperature=apply_temperature,
            is_drafting=is_drafting,
        )

    def _draw_nucleus(self, logits, positions, temperature, filter_temperature, seed, top_p):
        filtered = _nucleus_logits(logits, filter_temperature, top_p)
        # The target keys the draw by the preceding input token's position.
        return self._draw(filtered, positions, temperature, seed, is_drafting=False)

    def _first_nucleus_tokens(self, anchor, prefix_length, pages, temperature, seed, top_p):
        filter_temperature = temperature.masked_fill(temperature == 0, 1.0)
        attention = PrefixAttention(pages, prefix_length, self.heads, self.head_dim)
        mask_ids = torch.zeros_like(self.offsets[1:])
        positions = (prefix_length + self.offsets).clamp(max=self.max_context - 1)
        first_logits = self._run_blocks(
            torch.cat((anchor, mask_ids)), positions, attention, draft=True, staged={}, return_logits=True
        )
        first = self._draw_nucleus(first_logits, positions[:-1], temperature, filter_temperature, seed, top_p)
        return first, attention, positions, filter_temperature

    def _pad_nucleus_first_block(self, first, prefix_length, stops):
        stop = (first[:, None] == stops).any(dim=-1)
        valid = (prefix_length + BLOCK_SIZE <= self.max_context) & (stop.cumsum(0) - stop.to(torch.long) == 0)
        return F.pad(torch.where(valid, first, -1), (0, BLOCK_SIZE), value=-1), stop

    def _nucleus_first_block(self, anchor, prefix_length, pages, stops, temperature, seed, top_p):
        first, _, _, _ = self._first_nucleus_tokens(anchor, prefix_length, pages, temperature, seed, top_p)
        first_window, _ = self._pad_nucleus_first_block(first, prefix_length, stops)
        return first_window

    def _prepare_nucleus_window(self, anchor, prefix_length, pages, stops, temperature, seed, top_p):
        first, attention, positions, filter_temperature = self._first_nucleus_tokens(
            anchor, prefix_length, pages, temperature, seed, top_p
        )
        staged: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        shallow_logits = self._run_blocks(
            torch.cat((anchor, first)), positions, attention, draft=False, staged=staged, return_logits=True
        )
        shallow = self._draw_nucleus(shallow_logits, positions, temperature, filter_temperature, seed, top_p)
        self._stage_shallow_prefix(staged)

        first_window, stop = self._pad_nucleus_first_block(first, prefix_length, stops)
        extend = (shallow[:-1] == first).all() & ~stop.any() & (prefix_length + 2 * BLOCK_SIZE <= self.max_context)
        return first_window, extend, (first, shallow[-1:], staged, stops, temperature, filter_temperature, seed, top_p)

    def _refill_nucleus_window(
        self, prefix_length, pages, first, bonus, staged, stops, temperature, filter_temperature, seed, top_p
    ):
        attention = PrefixAttention(pages, prefix_length, self.heads, self.head_dim)
        mask_ids = torch.zeros_like(self.offsets[1:])
        rows = prefix_length.new_full((), BLOCK_SIZE)
        next_positions = (prefix_length + rows + self.offsets).clamp(max=self.max_context - 1)
        second_logits = self._run_blocks(
            torch.cat((bonus, mask_ids)),
            next_positions,
            attention,
            draft=True,
            staged=staged,
            staged_rows=rows,
            return_logits=True,
        )
        second = self._draw_nucleus(second_logits, next_positions[:-1], temperature, filter_temperature, seed, top_p)
        tokens = torch.cat((first, bonus, second))
        stop = (tokens[:, None] == stops).any(dim=-1)
        return torch.where(stop.cumsum(0) - stop.to(torch.long) == 0, tokens, -1)

    def _sampled_extension(self, draft, draft_logits, shallow_logits, positions, temperature, seed) -> torch.Tensor:
        draft_log_probs = (draft_logits.float() / temperature).log_softmax(-1).gather(1, draft[:, None])
        shallow_log_probs = (shallow_logits[:-1].float() / temperature).log_softmax(-1).gather(1, draft[:, None])
        log_accept = (shallow_log_probs - draft_log_probs).clamp_max(0)
        accept_logits = torch.cat((torch.log1p(-log_accept.exp()), log_accept), dim=1)
        return (
            self._draw(
                accept_logits, positions[1:], temperature, seed ^ SHALLOW_ACCEPTANCE_SALT, apply_temperature=False
            )
            .bool()
            .all()
        )

    def _propose_extended_window(
        self,
        anchor: torch.Tensor,
        prefix_length: torch.Tensor,
        pages: torch.Tensor,
        stops: torch.Tensor,
        request: LoopMaxRequest,
        *,
        temperature: torch.Tensor | None = None,
        seed: torch.Tensor | None = None,
        first_block_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Retain shallow KV for each refill and return proposals to the native verifier."""
        width = self.window_offsets.numel()
        start = int(prefix_length)
        limit = width if request.token_limit is None else min(width, request.token_limit - start - 1)
        if limit <= 0 or start + BLOCK_SIZE > self.max_context:
            return anchor[:0], None

        top_p = None if temperature is None or request.top_p >= 1 else temperature.new_full((1,), request.top_p)
        probabilistic = temperature is not None and top_p is None
        if probabilistic:
            assert seed is not None
            seed = seed ^ ((prefix_length + 1) * ROUND_SEED_STRIDE)

        graph = next(
            (
                candidate
                for (page_count, sampled), candidate in self.extended_proposal_graphs.items()
                if page_count >= pages.numel() and sampled == (temperature is not None)
            ),
            None,
        )
        if graph is not None:
            graph.begin(pages, prefix_length)
            logger.info_once("Replaying Huginn LoopMax extended draft and shallow ACLGraphs")
        else:
            # Replay buckets add masked pages. Match their layout in eager mode
            # so the drafter uses identical arithmetic for seeded sampling.
            page_count = next(
                (count for count in self._proposal_page_counts() if count >= pages.numel()), pages.numel()
            )
            padded_pages = F.pad(pages, (0, page_count - pages.numel()))
            attention = PrefixAttention(padded_pages, prefix_length, self.heads, self.head_dim)
        prefix = self._get_extended_prefix()
        mask_ids = torch.zeros_like(self.offsets[1:])
        blocks = 1 if first_block_only else (width + 1) // BLOCK_SIZE
        retained = 0
        tokens = []
        logits = []
        for block in range(blocks):
            positions = prefix_length + retained + self.offsets
            masked_ids = torch.cat((anchor, mask_ids))
            if graph is not None:
                draft_output = graph.draft(masked_ids, positions, retained)
            else:
                draft_output = self._run_blocks(
                    masked_ids,
                    positions,
                    attention,
                    draft=True,
                    staged=prefix.draft,
                    staged_rows=retained,
                    return_logits=temperature is not None,
                )
            if temperature is None:
                draft = draft_output
            elif top_p is None:
                draft = self._draw(draft_output, positions[1:], temperature, seed)
            else:
                draft = self._draw_nucleus(draft_output, positions[:-1], temperature, temperature, seed, top_p)

            rows_to_keep = 0
            if block + 1 < blocks and retained + BLOCK_SIZE - 1 < limit:
                ids = torch.cat((anchor, draft))
                if graph is not None:
                    shallow = graph.shallow(ids)
                else:
                    current_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    shallow = self._run_blocks(
                        ids,
                        positions,
                        attention,
                        draft=False,
                        staged=current_kv,
                        staged_rows=retained,
                        shallow_prefix=prefix.shallow,
                        return_logits=temperature is not None,
                    )
                if temperature is None:
                    rows, next_anchor, extend = shallow_extension(ids, shallow, stops, MIN_MATCH)
                elif top_p is None:
                    assert seed is not None
                    rows = positions.new_full((), BLOCK_SIZE)
                    extend = self._sampled_extension(draft, draft_output, shallow, positions, temperature, seed)
                    next_anchor = self._draw(shallow[-1:], positions[-1:] + 1, temperature, seed ^ SHALLOW_ANCHOR_SALT)
                else:
                    rows = positions.new_full((), BLOCK_SIZE)
                    predictions = self._draw_nucleus(shallow, positions, temperature, temperature, seed, top_p)
                    extend = (predictions[:-1] == draft).all()
                    next_anchor = predictions[-1:]

                stop = (draft[:, None] == stops).any() | (next_anchor == stops).any()
                extend = extend & ~stop & (start + retained + rows + BLOCK_SIZE <= self.max_context)
                rows_to_keep = int(torch.where(extend, rows, 0))

            if not rows_to_keep:
                tokens.append(draft)
                if probabilistic:
                    logits.append(draft_output)
                break

            # Copy block outputs before the next replay reuses its buffers.
            tokens.append(torch.cat((draft[: rows_to_keep - 1], next_anchor)))
            if probabilistic:
                # Each proposal and the refill anchor keep their own distributions.
                logits.append(torch.cat((draft_output, shallow[-1:])))
            if graph is not None:
                graph.retain_shallow_kv(retained, rows_to_keep)
            else:
                prefix.retain(current_kv, retained, rows_to_keep)
            retained += rows_to_keep
            anchor = next_anchor

        output = torch.cat(tokens)[:limit]
        if stops.numel():
            stop = (output[:, None] == stops).any(dim=-1)
            valid = stop.cumsum(0) - stop.to(torch.long) == 0
            output = output[: int(valid.sum())]
        return output, torch.cat(logits)[: output.numel()] if logits else None

    def _sampled_window(self, anchor, prefix_length, pages, stops, temperature, seed):
        """Sample a draft window, with cached logits for probability-ratio verification."""
        # A discarded suffix may be drafted again from a later anchor.
        seed = seed ^ ((prefix_length + 1) * ROUND_SEED_STRIDE)
        attention = PrefixAttention(pages, prefix_length, self.heads, self.head_dim)
        mask_ids = torch.zeros_like(self.offsets[1:])
        positions = (prefix_length + self.offsets).clamp(max=self.max_context - 1)
        first_logits = self._run_blocks(
            torch.cat((anchor, mask_ids)), positions, attention, draft=True, staged={}, return_logits=True
        )
        first = self._draw(first_logits, positions[1:], temperature, seed)
        staged: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        shallow_logits = self._run_blocks(
            torch.cat((anchor, first)), positions, attention, draft=False, staged=staged, return_logits=True
        )
        accepted = self._sampled_extension(first, first_logits, shallow_logits, positions, temperature, seed)

        # Preserve the first block regardless of the shallow decisions. Conditional
        # correction inside that block would change the cached proposal distributions.
        row_count = prefix_length.new_full((), BLOCK_SIZE)
        next_positions = (prefix_length + row_count + self.offsets).clamp(max=self.max_context - 1)
        anchor_logits = shallow_logits[-1:]
        bonus = self._draw(anchor_logits, next_positions[:1], temperature, seed ^ SHALLOW_ANCHOR_SALT)
        self._stage_shallow_prefix(staged)
        second_logits = self._run_blocks(
            torch.cat((bonus, mask_ids)),
            next_positions,
            attention,
            draft=True,
            staged=staged,
            staged_rows=row_count,
            return_logits=True,
        )
        second = self._draw(second_logits, next_positions[1:], temperature, seed)
        tokens = torch.cat((first, bonus, second))
        stop = (tokens[:, None] == stops).any(dim=-1)
        extend = accepted & (prefix_length + 2 * BLOCK_SIZE <= self.max_context)
        valid = (prefix_length + BLOCK_SIZE <= self.max_context) & ((self.window_offsets < BLOCK_SIZE - 1) | extend)
        # A rejected stop can still be corrected by the target. The token itself
        # is a proposal; positions after a proposed stop are unnecessary.
        valid = valid & (stop.cumsum(0) - stop.to(torch.long) == 0)
        return torch.where(valid, tokens, -1), torch.cat((first_logits, anchor_logits, second_logits))

    def can_verify(self, input_batch: "InputBatch") -> bool:
        if input_batch.num_reqs != 1 or not input_batch.num_draft_tokens:
            return False
        request = self.requests.get(int(input_batch.idx_mapping_np[0]))
        return request is not None and request.stops is not None

    def _pages(self, input_batch: "InputBatch", attn_metadata, row: int) -> torch.Tensor:
        assert self.model is not None
        layer = self.model.cache_layers[0]
        page_size = layer.kv_cache[0].shape[1]
        # The host upper bound is computed by MRV2 before the device rejection
        # count is known. The actual prefix is masked by its device length.
        prefix_upper = int(input_batch.seq_lens_cpu_upper_bound[row])
        page_count = (prefix_upper + page_size - 1) // page_size
        return attn_metadata[layer.layer_name].block_tables[row, :page_count].long()

    def _single_token_logits(
        self,
        token: torch.Tensor,
        position: torch.Tensor,
        position_index: int,
        row: torch.Tensor,
        attn_metadata,
    ) -> torch.Tensor:
        assert self.model is not None
        layer = self.model.cache_layers[0]
        metadata = attn_metadata[layer.layer_name]
        # Reuse the ordinary decode path for both the KV write and attention.
        decode_metadata = replace(
            metadata,
            attn_state=AscendAttentionState.DecodeOnly,
            num_actual_tokens=1,
            num_decode_tokens=1,
            num_prefills=0,
            num_decodes=1,
            seq_lens_list=[position_index + 1],
            actual_seq_lengths_q=[1],
            max_query_len=1,
            block_tables=metadata.block_tables[:1],
            slot_mapping=metadata.slot_mapping[row],
        )
        with set_forward_context(decode_metadata, self.vllm_config, num_tokens=1):
            hidden = self.model(token, position)
        return self.model.compute_logits(hidden)

    def verify(self, input_batch: "InputBatch", attn_metadata) -> torch.Tensor:
        """Use native single-token arithmetic for target logits and the corresponding KV."""
        rows = input_batch.logits_indices
        tokens = input_batch.input_ids[rows]
        positions = input_batch.positions[rows]
        start_position = int(positions[0])
        request = self.requests[int(input_batch.idx_mapping_np[0])]
        assert request.stops is not None
        drafts = [] if request.sampled else tokens[1:].tolist()
        verified_logits = None
        for index, row in enumerate(rows.split(1)):
            logits = self._single_token_logits(
                tokens[index : index + 1],
                positions[index : index + 1],
                start_position + index,
                row,
                attn_metadata,
            )
            if verified_logits is None:
                verified_logits = logits.new_zeros((rows.numel(), logits.shape[-1]))
            verified_logits[index : index + 1].copy_(logits)
            if request.sampled:
                continue
            if index == len(drafts):
                break
            predicted = int(logits.argmax())
            if predicted != drafts[index]:
                break
            if predicted in request.stops:
                # Commit the terminal token as a correction and leave its
                # speculative suffix for the runner to roll back.
                input_batch.input_ids.index_fill_(0, rows[index + 1 : index + 2], -1)
                break
        assert verified_logits is not None
        return verified_logits

    def propose(
        self,
        input_batch: "InputBatch",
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
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        width = self.window_offsets.numel()
        if dummy_run or is_profile or not num_speculative_tokens:
            return self.window_offsets.new_full((input_batch.num_reqs, width), -1)
        assert self.model is not None
        # Draft distributions and logical widths survive scheduler steps
        # that skip their request.
        self.draft_logits = self._sampling_cache if self.max_num_reqs > 1 else None
        if input_batch.num_reqs == 1:
            tokens = self._propose_request(
                input_batch, attn_metadata, 0, num_sampled, num_rejected, last_sampled, temperature, seeds
            )
            if tokens is not None:
                return tokens.unsqueeze(0)
            return self.window_offsets.new_full((1, width), -1)

        result = self.window_offsets.new_empty((input_batch.num_reqs, width))
        for row in range(input_batch.num_reqs):
            tokens = self._propose_request(
                input_batch, attn_metadata, row, num_sampled, num_rejected, last_sampled, temperature, seeds
            )
            if tokens is None:
                result[row].fill_(-1)
            else:
                # Consume the proposal before another request replays the
                # graph and overwrites its scratch buffers.
                result[row].copy_(tokens)
        return result

    def _propose_request(
        self, input_batch: "InputBatch", attn_metadata, row, num_sampled, num_rejected, last_sampled, temperature, seeds
    ) -> torch.Tensor | None:
        req_id = input_batch.req_ids[row]
        slot = int(input_batch.idx_mapping_np[row])
        request = self.requests.get(slot)
        self.draft_token_limits[req_id] = 0
        if request is None or request.stops is None:
            return None
        scheduled = int(input_batch.num_scheduled_tokens[row])
        computed = int(input_batch.num_computed_prefill_tokens_np[row])
        if computed + scheduled < input_batch.prefill_len_np[row]:
            # There is no sampled anchor until the final prefill chunk.
            return None
        draft_counts = input_batch.num_draft_tokens_per_req
        drafts = int(draft_counts[row]) if draft_counts is not None else 0
        if request.token_limit is not None:
            committed = int(input_batch.num_computed_tokens_np[row]) + scheduled - drafts
            remaining = request.token_limit - committed
            if remaining <= 1 or (remaining <= drafts + 1 and int(num_sampled[row]) >= remaining):
                # Only an uncertain terminal step needs the device sampled count.
                return None
        self.draft_token_limits.pop(req_id)
        stops = torch.tensor(request.stops, dtype=torch.long, device=self.device)
        prefix_length = input_batch.seq_lens[row] - num_rejected[row]
        anchor = last_sampled[slot].reshape(1).long().clamp_min(0)
        pages = self._pages(input_batch, attn_metadata, row)
        sampled = request.sampled and not self.greedy_draft
        nucleus = sampled and request.top_p < 1.0
        # Shallow verification only helps decide a refill. Probe again
        # once this request's last draft reached the extension threshold.
        first_block_only = nucleus and drafts > 0 and int(num_sampled[row]) <= MIN_MATCH
        width = self.window_offsets.numel()
        logits = None
        if width > MAX_DRAFT_TOKENS:
            tokens, logits = self._propose_extended_window(
                anchor,
                prefix_length,
                pages,
                stops,
                request,
                temperature=temperature[slot : slot + 1] if sampled else None,
                seed=seeds[slot : slot + 1] if sampled else None,
                first_block_only=first_block_only,
            )
            self.draft_token_limits[req_id] = tokens.numel()
            tokens = F.pad(tokens, (0, width - tokens.numel()), value=-1)
        elif sampled and not nucleus:
            tokens, logits = self._propose_window(
                anchor, prefix_length, pages, stops, temperature[slot : slot + 1], seeds[slot : slot + 1]
            )
        else:
            sampling_inputs = (
                (temperature[slot : slot + 1], seeds[slot : slot + 1], temperature.new_full((1,), request.top_p))
                if nucleus
                else ()
            )
            tokens = self._propose_window(
                anchor,
                prefix_length,
                pages,
                stops,
                *sampling_inputs,
                nucleus=nucleus,
                first_block_only=first_block_only,
                req_id=request.req_id,
                expect_refill=drafts > BLOCK_SIZE - 1,
            )
        if logits is not None:
            if self._sampling_cache is None:
                self._sampling_cache = DraftLogitsCache(
                    self.max_num_reqs, width, logits.shape[-1], dtype=logits.dtype, fill=0.0, device=self.device
                )
            self._sampling_cache.values[slot, : logits.shape[0]].copy_(logits)
            self.draft_logits = self._sampling_cache
        return torch.where(num_sampled[row] > 0, tokens, -1)
