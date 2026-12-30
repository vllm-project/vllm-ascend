# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 shared P/D indexer cache. Keep physical pages in MXFP8 end to end."""

from dataclasses import dataclass

import torch
from vllm.logger import logger

from vllm_ascend.attention.flashinfer_qli import is_glm53, short_kv_bound
from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

FP8 = torch.float8_e4m3fn
MX = torch.float8_e8m0fnu


def matches_qli_model(vc) -> bool:
    target = getattr(getattr(vc, "speculative_config", None), "target_model_config", None)
    return is_glm53(getattr(vc.model_config, "hf_text_config", None)) or is_glm53(
        getattr(target, "hf_text_config", None)
    )


def use_mx_cache(vc, fusion) -> bool:
    """Ignore a shared GLM preset on unrelated indexers before validating the cache ABI."""
    return getattr(fusion, "fusion_ops_flashinfer_qli_mx_cache", False) is True and matches_qli_model(vc)


def check_config(vc, fusion):
    pc, mc = vc.parallel_config, vc.model_config
    if not matches_qli_model(vc):
        raise ValueError("MX indexer cache requires GLM-5.3 or its MTP draft")
    if fusion.fusion_ops_flashinfer_qli_prolog is not True or fusion.fusion_ops_flashinfer_qli is not True:
        raise ValueError("MX indexer cache requires both QLIProlog and QLI")
    if (
        pc.decode_context_parallel_size != 1
        or pc.tensor_parallel_size != 1
        or pc.prefill_context_parallel_size not in (1, 8)
        or getattr(vc.attention_config, "hisparse_config", None) is not None
    ):
        raise ValueError("MX indexer cache requires TP1, DCP1, PCP1/8 without HiSparse")
    if not mc.enforce_eager and getattr(vc.compilation_config.cudagraph_mode, "name", "") != "FULL_DECODE_ONLY":
        raise ValueError("Use eager or FULL_DECODE_ONLY for the MX indexer cache")


def store_mx(cache, k, scale, slots):
    """Write all four E8M0 bytes together. Strides of the Triton op are in elements."""
    key, sk = cache
    n = slots.numel()
    if (
        key.dtype != FP8
        or key.shape[1:] != (128, 1, 128)
        or sk.dtype != MX
        or sk.shape != (*key.shape[:3], 2, 2)
        or key.stride(-1) != 1
        or key.stride(1) != 128
        or sk.stride()[-2:] != (2, 1)
        or sk.stride(1) != 4
        or sk.stride(0) % 4
        or sk.storage_offset() % 4
        or k.dtype != FP8
        or k.numel() != n * 128
        or scale is None
        or scale.dtype != MX
        or scale.numel() != n * 4
    ):
        raise RuntimeError("Indexer cache must contain one E4M3[128] and four E8M0 bytes per slot")
    if not n:
        return
    # These are bitwise int32 views, never FP32 scale values. Preserve page
    # strides even when a shared slab backs both component planes.
    dst = sk.view(torch.uint8).view(*sk.shape[:3], 4).view(torch.int32)
    src = scale.view(torch.uint8).contiguous().view(n, 4).view(torch.int32)
    store_indexer_key_scale(
        k.view(torch.uint8).contiguous().view(n, 128),
        src,
        slots.contiguous(),
        key.view(torch.uint8),
        dst,
        block_size=128,
        key_block_stride=key.stride(0),
        scale_block_stride=dst.stride(0),
    )


@dataclass(frozen=True)
class MXPlan:
    cu: torch.Tensor
    used: torch.Tensor
    table: torch.Tensor
    bound: int | None
    live: int
    # Only needed for eager PCP batches exceeding the FI request/token limit.
    boundaries: tuple[int, ...] | None = None


class MXPlans:
    """Keep replay addresses stable across steps, independently per draft slot."""

    def __init__(self, vc, max_reqs, *, shorten=False):
        self.shorten = shorten
        self.max_reqs = max_reqs
        self.buffers = {}
        self.decode = not vc.model_config.enforce_eager or bool(
            getattr(getattr(vc, "kv_transfer_config", None), "is_kv_consumer", False)
        )

    def build(self, key, common, metadata, short_prefill):
        cu, used, table = metadata.query_start_loc, metadata.actual_seq_lengths_key, metadata.block_table
        b = used.numel()
        if (
            not 0 < b <= self.max_reqs
            or cu.shape != (b + 1,)
            or used.shape != (b,)
            or table.ndim != 2
            or table.shape[0] != b
            or not 1 <= table.shape[1] <= 32768
        ):
            raise RuntimeError("Bad MX indexer metadata geometry")
        # Decode always captures the full table width. A host-derived short
        # bound must never be frozen into a graph that replays longer contexts.
        if self.decode:
            if b > 256 or common.num_input_tokens > 4096:
                raise RuntimeError("MX decode graph exceeds FI limits")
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
            return MXPlan(q[: b + 1], k[:b], pages[:b], None, common.num_input_tokens)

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
        bound = None
        if self.shorten and short_prefill:
            bound = short_kv_bound(getattr(common, "seq_lens_cpu_upper_bound", None), b, table.shape[1])
        cuts = tuple(host[: b + 1].tolist()) if b > 256 or live > 4096 else None
        return MXPlan(cu.int().contiguous(), used.int().contiguous(), table.int().contiguous(), bound, live, cuts)


def select_mx(plan, query, sq, weights, cache):
    from flashinfer import quant_lightning_indexer

    key, sk = cache
    rows = query.shape[0]
    if (
        not isinstance(plan, MXPlan)
        or not 0 < plan.live <= rows
        or query.shape != (rows, 32, 128)
        or query.dtype != FP8
        or sq is None
        or sq.dtype != MX
        or sq.shape != (rows, 32, 2, 2)
        or key.dtype != FP8
        or sk.dtype != MX
        or sk.shape != (*key.shape[:3], 2, 2)
    ):
        raise RuntimeError("Cannot dispatch a non-MX tensor with the MX indexer ABI")

    def run(start, end, cu, used, table):
        indices, _ = quant_lightning_indexer(
            query[start:end].contiguous(),
            key,
            weights[start:end].float().contiguous(),
            sq[start:end].contiguous(),
            sk,
            cu,
            used,
            table,
            topk=2048,
            **({"max_kv_len": plan.bound} if plan.bound is not None else {}),
        )
        return indices

    if plan.boundaries is None:
        indices = run(0, plan.live, plan.cu, plan.used, plan.table)
        logger.info_once("GLM53 FI QLI hit: direct physical MXFP8 pages", scope="process")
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
