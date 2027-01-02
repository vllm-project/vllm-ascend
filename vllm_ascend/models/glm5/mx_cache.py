# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 shared P/D indexer cache. Keep physical pages in MXFP8 end to end."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from inspect import Parameter, signature

import torch
from vllm.logger import logger

from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

FP8 = torch.float8_e4m3fn
MX = torch.float8_e8m0fnu
_CANN_QLI = QLIMetadataConfig(32, 128, quant_mode=3, topk=2048)
_KERNEL = "catlass_dsl/attention/quant_lightning_indexer/Ascend950"


def load_qli(*, graph: bool):
    """Choose the kernel before any layer writes its cache or enters capture."""
    try:
        from flashinfer import quant_lightning_indexer
        from flashinfer.config import jit_disabled

        if jit_disabled() or not callable(quant_lightning_indexer):
            return None
        import_module("catlass.tla")
        if graph:
            from flashinfer.npu import GraphCapability, graph_requirements

            capability, updates = graph_requirements(_KERNEL)
            if capability != GraphCapability.CAPTURE_SAFE or updates:
                return None
    except (ImportError, AttributeError, OSError, KeyError, ValueError, RuntimeError) as exc:
        logger.warning_once("GLM-5.3 FlashInfer QLI unavailable, using CANN MXFP8 QLI (%s).", exc)
        return None
    return quant_lightning_indexer


def supports_max_kv_len(qli) -> bool:
    """Older FlashInfer builds only support dispatch by physical table width."""
    try:
        param = signature(qli).parameters.get("max_kv_len")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)


def _short_kv_bound(upper: torch.Tensor | None, offsets: torch.Tensor, columns: int) -> int | None:
    # PCP's local segment ends include cached prefixes and the mirrored tail.
    # Query lengths alone would underestimate the visible history.
    batch = offsets.numel() - 1
    if (
        not isinstance(upper, torch.Tensor)
        or upper.device.type != "cpu"
        or upper.dtype not in (torch.int32, torch.int64)
        or upper.ndim != 1
        or upper.numel() < batch
    ):
        return None
    lengths = upper[:batch].numpy()
    cu = offsets.numpy()
    bound = int(lengths.max())
    # Use the tested short-KV range only. Leave longer contexts and
    # inconsistent CPU metadata on the original capacity-based dispatch.
    if not 0 < bound <= min(65536, columns * 128) or (lengths < cu[1:] - cu[:-1]).any():
        return None
    return bound


def store_mx(cache, k, scale, slots):
    """Write all four E8M0 bytes together. Strides of the Triton op are in elements."""
    n = slots.numel()
    if not n:
        return
    key, sk = cache
    if key.dtype != FP8 or sk.dtype != MX or k.dtype != FP8 or scale is None or scale.dtype != MX:
        raise RuntimeError("MX indexer writes require E4M3 keys and E8M0 scales")

    # The int32 view checks four-byte alignment and preserves the slab pitch.
    # Triton addresses tokens densely within each page and trusts both pitches.
    dst = sk.view(torch.uint8).view(torch.int32)
    pages = key.shape[0]
    key_pitch = key.stride(0)
    scale_pitch = dst.stride(0)
    if (
        not pages
        or key.shape != (pages, 128, 1, 128)
        or dst.shape != (pages, 128, 1, 1)
        or key_pitch < 128 * 128
        or key_pitch % 4
        or scale_pitch < 128
        or key.stride(-1) != 1
        or key.stride(1) != 128
        or dst.stride(1) != 1
    ):
        raise RuntimeError("MX indexer requires non-overlapping PA128 key and scale pages")
    store_indexer_key_scale(
        k.view(torch.uint8).contiguous().view(n, 128),
        scale.view(torch.uint8).contiguous().view(n, 4).view(torch.int32),
        slots.contiguous(),
        key.view(torch.uint8),
        dst,
        block_size=128,
        key_block_stride=key_pitch,
        scale_block_stride=scale_pitch,
    )


@dataclass(frozen=True)
class MXPlan:
    cu: torch.Tensor
    used: torch.Tensor
    table: torch.Tensor
    live: int
    # Only needed for eager PCP batches exceeding the FI request/token limit.
    boundaries: tuple[int, ...] | None = None
    max_kv_len: int | None = None
    pcp_prefill: bool = False
    qli: Callable | None = None
    cann_metadata: torch.Tensor | None = None

    def __call__(self, query, weights, indexer, metadata, scale):
        """Use the native indexer's topk_selector contract for either projection path."""
        query = query.view(-1, indexer.n_head, indexer.head_dim)
        return select_mx(self, query, scale, weights, indexer.k_cache.kv_cache)


class MXPlans:
    """Keep replay addresses stable across steps, independently per draft slot."""

    def __init__(self, vc, max_reqs):
        self.max_reqs = max_reqs
        self.buffers = {}
        self.decode = not vc.model_config.enforce_eager or bool(
            getattr(getattr(vc, "kv_transfer_config", None), "is_kv_consumer", False)
        )
        self.qli = load_qli(graph=not vc.model_config.enforce_eager)
        self.cann_buffers = QLIMetadataBuffers(_CANN_QLI, max_reqs)

    def build(self, key, common, metadata, *, pcp_prefill=False, short_kv=False):
        cu, used, table = metadata.query_start_loc, metadata.actual_seq_lengths_key, metadata.block_table
        b = used.numel()
        if (
            not 0 < b <= self.max_reqs
            or cu.shape != (b + 1,)
            or used.shape != (b,)
            or table.ndim != 2
            or table.shape[0] != b
            or table.shape[1] < 1
        ):
            raise RuntimeError("Bad MX indexer metadata geometry")
        # CANN consumes the same MX pages. Produce its mode-3 metadata once
        # per group and step, including when a graph exceeds the FI limits.
        use_cann = (
            self.qli is None or table.shape[1] > 32768 or (self.decode and (b > 256 or common.num_input_tokens > 4096))
        )
        # Decode always captures the full table width. A host-derived short
        # bound must never be frozen into a graph that replays longer contexts.
        if self.decode:
            if key not in self.buffers:
                opts = dict(device=table.device, dtype=torch.int32)
                self.buffers[key] = (
                    torch.empty(self.max_reqs + 1, **opts),
                    torch.empty(self.max_reqs, **opts),
                    torch.empty((self.max_reqs, table.shape[1]), **opts),
                )
            q, k, pages = self.buffers[key]
            if pages.shape[1] != table.shape[1]:
                raise RuntimeError("Decode block table width changed after allocation")
            q[: b + 1].copy_(cu)
            k[:b].copy_(used)
            pages[:b].copy_(table)
            if b < self.max_reqs:
                q[b + 1 :].copy_(cu[-1:].expand(self.max_reqs - b))
                k[b:].zero_()
                pages[b:].zero_()
            cu, used, table = q[: b + 1], k[:b], pages[:b]
            if not use_cann:
                return MXPlan(cu, used, table, common.num_input_tokens, qli=self.qli)

        if use_cann:
            from cann_ops_transformer import ops

            inputs = self.cann_buffers.build(key, cu, used, ops.quant_lightning_indexer_metadata)
            return MXPlan(
                inputs.query_start_loc,
                inputs.seq_lens,
                table.int().contiguous(),
                common.num_input_tokens if self.decode else metadata.num_actual_tokens,
                pcp_prefill=pcp_prefill,
                qli=ops.quant_lightning_indexer,
                cann_metadata=inputs.metadata,
            )

        live = metadata.num_actual_tokens
        host = common.query_start_loc_cpu
        if (
            not 0 <= live <= common.num_input_tokens
            or host is None
            or host.device.type != "cpu"
            or host.numel() < b + 1
            or int(host[0]) != 0
            or int(host[b]) != live
        ):
            raise RuntimeError("Invalid PCP query boundaries for MX QLI")
        cuts = tuple(host[: b + 1].tolist()) if b > 256 or live > 4096 else None
        bound = None
        if pcp_prefill and short_kv:
            bound = _short_kv_bound(getattr(common, "seq_lens_cpu_upper_bound", None), host[: b + 1], table.shape[1])
        return MXPlan(
            cu.int().contiguous(),
            used.int().contiguous(),
            table.int().contiguous(),
            live,
            cuts,
            max_kv_len=bound,
            pcp_prefill=pcp_prefill,
            qli=self.qli,
        )


def select_mx(plan: MXPlan, query, sq, weights, cache):
    key, sk = cache
    rows = query.shape[0]
    if plan.qli is None:
        raise RuntimeError("MX selection requires a prepared QLI operator")
    if not 0 < plan.live <= rows:
        raise RuntimeError(f"Invalid MX indexer live token count {plan.live} for {rows} query rows")
    if (
        query.dtype != FP8
        or query.shape != (rows, 32, 128)
        or sq is None
        or sq.dtype != MX
        or sq.shape != (rows, 32, 2, 2)
        or key.dtype != FP8
        or key.shape[1:] != (128, 1, 128)
        or sk.dtype != MX
        or sk.shape != (*key.shape[:-1], 4)
        or weights.shape != (rows, 32)
    ):
        raise ValueError("GLM-5.3 QLI requires E4M3 Q/K, four E8M0 scale bytes and 128-token pages")

    # The worker owns a flat four-byte scale component. Only the kernel needs pairs.
    sk = sk.unflatten(-1, (2, 2))

    def run(start, end, cu, used, table):
        indices, _ = plan.qli(
            query[start:end].contiguous(),
            key,
            weights[start:end].float().contiguous(),
            sq[start:end].contiguous(),
            sk,
            cu,
            used,
            table,
            topk=2048,
            backend="catlass_dsl",
            **({"max_kv_len": plan.max_kv_len} if plan.max_kv_len is not None else {}),
        )
        return indices

    if plan.boundaries is None:
        if plan.cann_metadata is None:
            indices = run(0, plan.live, plan.cu, plan.used, plan.table)
            logger.info_once(
                "GLM53 FI QLI hit: direct physical MXFP8 pages, bounded KV=%s",
                plan.max_kv_len is not None,
                scope="process",
            )
        else:
            indices, _ = plan.qli(
                query[: plan.live].contiguous(),
                key,
                weights[: plan.live].float().contiguous(),
                sq[: plan.live].contiguous(),
                sk,
                topk=_CANN_QLI.topk,
                quant_mode=_CANN_QLI.quant_mode,
                cu_seqlens_q=plan.cu,
                seqused_k=plan.used,
                block_table=plan.table,
                metadata=plan.cann_metadata,
                max_seqlen_q=-1,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=1,
                return_value=0,
            )
            logger.info_once("GLM-5.3 CANN MXFP8 QLI (quant_mode=3).")
        if plan.live == rows:
            return indices
        out = indices.new_full((rows, 1, 2048), -1)
        out[: plan.live].copy_(indices)
        return out

    # TODO: Remove chunking when FI supports larger eager batches. Keep
    # right-aligned causal visibility, original page IDs and a single K write.
    out = torch.full((rows, 1, 2048), -1, device=query.device, dtype=torch.int32)
    cuts = plan.boundaries
    i = 0
    while i < len(cuts) - 1:
        j = i + 1
        start = cuts[i]
        if cuts[j] - start > 4096:
            for lo in range(start, cuts[j], 4096):
                hi = min(lo + 4096, cuts[j])
                cu = torch.arange(2, dtype=torch.int32, device=query.device) * (hi - lo)
                out[lo:hi].copy_(run(lo, hi, cu, plan.used[i:j] - (cuts[j] - hi), plan.table[i:j]))
        else:
            while j + 1 < len(cuts) and j - i < 256 and cuts[j + 1] - start <= 4096:
                j += 1
            if cuts[j] > start:
                out[start : cuts[j]].copy_(
                    run(start, cuts[j], plan.cu[i : j + 1] - start, plan.used[i:j], plan.table[i:j])
                )
        i = j
    return out
