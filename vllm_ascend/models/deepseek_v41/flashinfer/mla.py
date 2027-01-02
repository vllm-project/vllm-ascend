# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer-Ascend paged sparse MLA for DeepSeek V4.1 on Ascend 950."""

from typing import TYPE_CHECKING, ClassVar

import torch
import torch_npu

from ..cache_config import MLA_HEAD_DIM, MX_1B_SCALE_KV
from ..operator_backend import BackendCapabilities, DSV41OperatorBackend, PrologResult
from .runtime import MAX_QUERY_ROWS, load_sparse_mla

if TYPE_CHECKING:
    from .prolog_epilogue import FlashInferProjections


def _check_cache(cache: torch.Tensor, width: int) -> None:
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[1] == 0 or cache.shape[2:] != (1, width):
        raise ValueError(f"FlashInfer requires uint8 KV pages with shape [pages, rows, 1, {width}]")


def write_attention_cache(cache: torch.Tensor, flat_slots: torch.Tensor, values: torch.Tensor, *, kind: str) -> None:
    """Write MXFP8/E8M0 windows or FP4/E4M3 compressed rows without loading FlashMLA."""
    from vllm_ascend.hisparse.cache_ops import scatter_packed_kv

    if kind not in ("win", "cmp"):
        raise ValueError(f"Unsupported FlashInfer cache kind: {kind}")
    window = kind == "win"
    _check_cache(cache, MX_1B_SCALE_KV.swa_bytes if window else MX_1B_SCALE_KV.long_bytes)
    if flat_slots.ndim != 1 or values.shape != (flat_slots.numel(), MLA_HEAD_DIM):
        raise ValueError("FlashInfer needs one physical slot per 512-element KV row")
    if not flat_slots.numel():
        return
    # DynamicMxQuantV3 scale_alg=1 rounds MXFP8 scales up to powers of two.
    # Its NVFP4 mode (3) stores one E4M3 scale per group of sixteen values.
    data, scales = torch_npu.npu_dynamic_mx_quant(
        values.contiguous(),
        dst_type=torch.float8_e4m3fn if window else torch_npu.float4_e2m1fn_x2,
        block_size=32 if window else 16,
        scale_alg=1 if window else 3,
    )
    payload = data.view(torch.uint8)
    scale_bytes = scales.view(torch.uint8).reshape(values.shape[0], -1)
    if payload.shape[1] + scale_bytes.shape[1] != cache.shape[-1]:
        raise RuntimeError("DynamicMxQuant returned an incompatible FlashInfer KV record width")
    # TODO(#28718): Keep int64 page offsets until scatter_cache_sk supports
    # byte caches spanning 2 GiB without losing the row offset.
    scatter_packed_kv(payload, scale_bytes, cache.squeeze(-2), flat_slots.contiguous())


def _cumulative(lengths: torch.Tensor) -> torch.Tensor:
    offsets = lengths.new_zeros(lengths.numel() + 1)
    torch.cumsum(lengths, 0, dtype=torch.int32, out=offsets[1:])
    return offsets


class FlashInferPackedCacheOps(DSV41OperatorBackend):
    kv_format = MX_1B_SCALE_KV
    # Keep C2 native until the FI wheel fixes signed state-page offset overflow (#28718).
    capabilities = BackendCapabilities(mla=True, prolog=True, epilogue=True)
    uses_a5_smla_metadata: ClassVar[bool] = False
    needs_graph_replay_window_buffer: ClassVar[bool] = True
    write_attention_cache = staticmethod(write_attention_cache)

    def __init__(self, config=None):
        self._use_lora = getattr(config, "lora_config", None) is not None
        self.projections: FlashInferProjections | None = None

    def prepare_weights(self, module) -> None:
        # LoRA wrappers are installed after loading. Raw FI weights would bypass their deltas.
        if self._use_lora:
            return
        if self.projections is None:
            from .prolog_epilogue import FlashInferProjections

            self.projections = FlashInferProjections(module.role, enable_c2=self.capabilities.compressor)
        self.projections.process_weights_after_loading(module)

    def run_prolog(self, attn, hidden_states, positions, kv_cache, metadata) -> PrologResult | None:
        if self.projections is None:
            return None
        return self.projections.run_prolog(attn, hidden_states, positions, kv_cache, metadata)

    def run_epilogue(self, attn, attn_out, positions, metadata) -> torch.Tensor | None:
        if self.projections is None:
            return None
        return self.projections.run_epilogue(attn, attn_out, positions, metadata)

    def run_compressor(self, attn, hidden_states, state_metadata) -> torch.Tensor | None:
        if self.projections is None:
            return None
        return self.projections.run_compressor(attn, hidden_states, state_metadata)

    def run_sparse_mla(
        self,
        q: torch.Tensor,
        ori_kv: torch.Tensor,
        cmp_kv: torch.Tensor | None,
        metadata,
        compressed_indices: torch.Tensor | None,
        *,
        window_size: int,
        sinks: torch.Tensor,
        softmax_scale: float,
        compressed_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        swa = metadata.swa
        tokens, requests = q.shape[0], swa.num_reqs
        # The CATLASS TND range applies to this call, including padding, not context length.
        if not 1 <= tokens <= MAX_QUERY_ROWS:
            raise ValueError(
                f"FlashInfer sparse MLA requires 1..{MAX_QUERY_ROWS} query rows per batch, got {tokens}. "
                "Check --max-num-batched-tokens and graph padding."
            )
        draft = swa.ori_mask_mode == 0
        visible = None if draft else swa.ori_topk_length
        if draft and cmp_kv is not None:
            raise ValueError("FlashInfer DSpark only supports the sliding window cache")
        _check_cache(ori_kv, MX_1B_SCALE_KV.swa_bytes)
        op = load_sparse_mla()

        # Use device offsets on each invocation so mixed batches and replay use
        # the current per-request query lengths, including padded requests.
        # Keep padded dummy requests (seq_lens == 0) at 0 even if cu_q has a dummy span.
        cu_q = swa.query_start_loc[: requests + 1].to(device=q.device).int().contiguous()
        raw_ori_lens = swa.seq_lens[:requests].to(device=q.device).int()
        ori_lens = torch.where(raw_ori_lens > 0, torch.maximum(raw_ori_lens, cu_q[1:] - cu_q[:-1]), 0)
        cmp_table = cu_cmp = cmp_lens = indices = topk = None
        ratio = 1
        if cmp_kv is not None:
            _check_cache(cmp_kv, MX_1B_SCALE_KV.long_bytes)
            if compressed_indices is None:
                raise ValueError("FlashInfer compressed KV requires sparse indices")
            meta = metadata.attention
            ratio = meta.compress_ratio
            cmp_table = meta.block_table[:requests].to(device=q.device).int().contiguous()
            cmp_lens = meta.cache_seq_lens[:requests].to(device=q.device).int().contiguous()
            cu_cmp = _cumulative(cmp_lens)
            # The indexer compacts valid entries first. Never modify its shared
            # output buffer or send padding sentinels as physical cache accesses.
            indices = compressed_indices[:tokens].reshape(tokens, -1).to(device=q.device).int()
            limit = (metadata.positions[:tokens].to(device=q.device).reshape(tokens, 1) + 1) // ratio
            if compressed_lengths is None:
                # Without compacted counts a padded C1 row at position zero
                # could admit stale index 0 despite having no compressed KV.
                rows = torch.arange(tokens, device=q.device, dtype=cu_q.dtype)
                owners = torch.searchsorted(cu_q[1:], rows, right=True)
                used = cmp_lens[owners.clamp_max(requests - 1)]
                limit = torch.minimum(limit, torch.where(owners < requests, used, 0)[:, None])
            indices = indices.masked_fill((indices < 0) | (indices >= limit), -1).contiguous()
            if compressed_lengths is not None:
                topk = compressed_lengths[:tokens].reshape(tokens).to(device=q.device).int().clamp(0, indices.shape[1])

        extra = {}
        if visible is not None:
            extra["ori_topk_length"] = visible[:tokens].reshape(tokens, 1).to(device=q.device).int().contiguous()
        output, _ = op(
            q.contiguous(),
            ori_kv,
            cmp_kv,
            indices,
            swa.block_table[:requests].to(device=q.device).int().contiguous(),
            cmp_table,
            cu_q,
            _cumulative(ori_lens),
            cu_cmp,
            None,
            ori_lens,
            cmp_lens,
            topk,
            sinks.detach().float().contiguous(),
            cmp_ratio=ratio,
            ori_mask_mode=5 if draft else 4,
            cmp_mask_mode=3 if cmp_kv is not None and topk is None else 0,
            ori_win_left=window_size if draft else window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=softmax_scale,
            backend="catlass_dsl",
            return_softmax_lse=False,
            **extra,
        )
        return output
